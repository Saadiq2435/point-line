"""Show lily_bouquet.py on localhost. No video file is written.

The original file is only imported, never edited. Keep both in the same folder.

    pip install numpy pygame opencv-python
    python bouquet_web.py               # 1.3x speed, 60 fps
    python bouquet_web.py --speed 1.6   # faster
    python bouquet_web.py --width 1080  # renders quicker, uses less RAM
"""
import argparse
import http.server
import json
import threading
import time
import webbrowser

PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Letter bouquet</title>
<style>
  html,body{margin:0;height:100%;background:#050505;color:#aaa;font:14px system-ui}
  body{display:flex;align-items:center;justify-content:center}
  canvas{max-width:100vw;max-height:100vh;cursor:pointer}
  p{position:fixed;bottom:8px;margin:0;opacity:.7}
</style>
<canvas id="c"></canvas>
<p id="m">Starting...</p>
<script>
const c = document.getElementById("c"), m = document.getElementById("m"), g = c.getContext("2d");
const frames = [], ready = new Map();   // compressed frames, decoded look-ahead
let info, rate = 1, pos = 0, last = null, paused = false;
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function load() {
  info = await (await fetch("/info")).json();
  c.width = info.width; c.height = info.height;
  while (frames.length < info.total) {
    const r = await fetch("/frame/" + frames.length);
    if (r.status !== 200) { await sleep(150); continue; }
    frames.push(await r.blob());
    m.textContent = "Rendering " + frames.length + " / " + info.total;
    if (frames.length % 10 === 1) {             // preview while waiting
      const b = await createImageBitmap(frames[frames.length - 1]);
      g.drawImage(b, 0, 0); b.close();
    }
  }
  requestAnimationFrame(play);
}

function decode(i) {
  if (ready.has(i)) return;
  ready.set(i, null);
  createImageBitmap(frames[i]).then(b => ready.has(i) ? ready.set(i, b) : b.close());
}

function play(now) {
  const n = frames.length;
  if (last !== null && !paused) pos = (pos + Math.min(now - last, 100) / 1000 * info.fps * rate) % n;
  last = now;
  const i = Math.floor(pos);
  const keep = new Set();
  for (let k = 0; k < 24; k++) { keep.add((i + k) % n); decode((i + k) % n); }
  for (const [k, b] of ready) if (!keep.has(k)) { if (b) b.close(); ready.delete(k); }
  if (ready.get(i)) g.drawImage(ready.get(i), 0, 0);
  m.textContent = (info.speed * rate).toFixed(1) + "x  |  Up/Down: speed  |  Space: pause  |  F: fullscreen";
  requestAnimationFrame(play);
}

c.onclick = () => paused = !paused;
addEventListener("keydown", e => {
  if (e.key === "ArrowUp") rate *= 1.1;
  else if (e.key === "ArrowDown") rate /= 1.1;
  else if (e.key === " ") paused = !paused;
  else if (e.key.toLowerCase() === "f") c.requestFullscreen();
  else return;
  e.preventDefault();
});
load();
</script>
"""

FRAMES: list[bytes] = []          # JPEG frames, kept in memory only
INFO: dict = {}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.reply(PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/info":
            self.reply(json.dumps(INFO).encode(), "application/json")
        elif self.path.startswith("/frame/"):
            number = self.path[len("/frame/"):]
            if number.isdecimal() and int(number) < len(FRAMES):
                self.reply(FRAMES[int(number)], "image/jpeg")
            else:
                self.send_response(204)          # not rendered yet
                self.end_headers()
        else:
            self.send_error(404)

    def reply(self, body: bytes, kind: str):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--speed", type=float, default=1.3, help="1 = original pace")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--width", type=int, default=1440)
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    import cv2
    import pygame
    import lily_bouquet as art

    height = round(art.HEIGHT * args.width / art.WIDTH)
    total = round(art.DURATION / args.speed * args.fps)
    INFO.update(width=args.width, height=height, total=total, fps=args.fps, speed=args.speed)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://localhost:{args.port}/"
    print(f"Open {url}  (Ctrl+C to stop)")
    webbrowser.open(url)

    quality = [cv2.IMWRITE_JPEG_QUALITY, 92]
    if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR"):     # keeps coloured letters sharp
        quality += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    try:
        pygame.init()
        painter = art.Painter(args.width, height)
        for i in range(total):
            image = painter.draw(i * args.speed / args.fps)
            pixels = pygame.surfarray.array3d(image).transpose(1, 0, 2)
            FRAMES.append(cv2.imencode(".jpg", pixels[:, :, ::-1], quality)[1].tobytes())
            print(f"\rRendering {i + 1}/{total}", end="", flush=True)
        print(f"\nReady, playing at {url}")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.shutdown()
        pygame.quit()


if __name__ == "__main__":
    main()
