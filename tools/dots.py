#!/usr/bin/env python3
"""Dot-matrix variant of engine.py (experimental, ep 37 onward).

Same episode contract as engine.py (setup(cols, rows), frame(t) ->
lum, rgb, hud), but the art is drawn as a square grid of round LED
dots instead of glyphs: rgb gives the dot colour, lum its size.

Extras an episode may define:
    PITCH  int    dot spacing in px at 1080 wide (default 8)
    FOCUS  list   [(t, "func"), ...]: the code panel arrives at
                  `def func` exactly at time t (event-synced scroll)

Usage:
    python tools/dots.py episodes/ep37_x.py --out out/ep37.mp4
    python tools/dots.py episodes/ep37_x.py --still 12 --out out/s.png
"""
import argparse
import os
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import engine  # noqa: E402


class DotRenderer:
    def __init__(self, ep_path, size):
        self.ep_path = ep_path
        self.ep = ep = engine.load_episode(ep_path)
        W, H = size
        self.L = L = engine.Layout(W, H)     # bar + code geometry
        p = max(3, round(getattr(ep, "PITCH", 8) * W / 1080))
        self.p = p
        self.cols = W // p
        self.rows = L.art_h // p
        self.aw, self.ah = self.cols * p, self.rows * p
        self.ax = (W - self.aw) // 2
        self.ay = (L.art_h - self.ah) // 2
        # anti-aliased dot masks, K sizes
        K = 16
        yy, xx = np.mgrid[0:p, 0:p] + 0.5 - p / 2
        rr = np.hypot(xx, yy)
        self.K = K
        rad = (0.16 + 0.84 * np.sqrt(np.linspace(0, 1, K))) * p * 0.47
        rad[0] = 0
        self.masks = np.clip(rad[:, None, None] - rr + 0.5, 0, 1).astype(
            np.float32)
        self.accent = np.array(getattr(ep, "ACCENT", (255, 80, 100)),
                               np.float32)
        self.bloom = getattr(ep, "GLOW", 0.55)
        self.fps = getattr(ep, "FPS", 30)
        self.duration = float(ep.DURATION)
        ep.setup(self.cols, self.rows)
        with open(ep_path) as fh:
            src = fh.read()
        self.code = engine.CodePanel(src, L)
        self.focus = self._focus_table(src, getattr(ep, "FOCUS", None))
        self.f_hud = ImageFont.truetype(engine.REG, max(8, round(21 * L.scale)))
        self.f_bar = ImageFont.truetype(engine.BOLD,
                                        max(8, round(22 * L.scale)))
        self.chrome = self._chrome()

    def _focus_table(self, src, focus):
        if not focus:
            return None
        lines = src.expandtabs(4).split("\n")
        ts, ls = [], []
        for t, name in focus:
            pat = re.compile(rf"^\s*def {name}\(")
            hit = [i for i, s in enumerate(lines) if pat.match(s)]
            if not hit:
                raise SystemExit(f"FOCUS: no def {name}()")
            ts.append(float(t))
            ls.append(float(hit[0]))
        return np.array(ts), np.array(ls)

    def _chrome(self):
        L = self.L
        img = Image.new("RGB", (L.W, L.H), (0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, L.art_h, L.W, L.code_y], fill=(16, 16, 22))
        d.rectangle([0, L.code_y, L.W, L.H], fill=engine.BG)
        d.line([0, L.art_h, L.W, L.art_h], fill=(48, 48, 62), width=2)
        ty = L.art_h + L.bar_h // 2
        name = os.path.basename(self.ep_path)
        d.text((16 * L.scale, ty), "py " + name, font=self.f_bar,
               fill=(190, 196, 220), anchor="lm")
        acc = tuple(int(c) for c in self.accent)
        rx = L.W - 16 * L.scale
        d.text((rx, ty), f"running  ·  {self.fps} fps", font=self.f_bar,
               fill=(110, 118, 150), anchor="rm")
        w = d.textlength(f"running  ·  {self.fps} fps", font=self.f_bar)
        cy, r = ty, 6 * L.scale
        d.ellipse([rx - w - 3 * r, cy - r, rx - w - r, cy + r], fill=acc)
        return np.asarray(img).copy()

    def code_line(self, t):
        if self.focus is None:
            p = np.clip((t - 1.0) / max(1.0, self.duration - 3.5), 0, 1)
            return p * (self.code.n - 1)
        ts, ls = self.focus
        return float(np.interp(t, ts, ls))

    def raster(self, lum, rgb):
        p, K = self.p, self.K
        k = np.clip((lum * (K - 1) + 0.5).astype(np.int32), 0, K - 1)
        tiles = self.masks[k].transpose(0, 2, 1, 3)     # R, p, C, p
        R, C = lum.shape
        m = tiles.reshape(R * p, C * p, 1)
        col = np.repeat(np.repeat(rgb, p, 0), p, 1)
        return m * col

    def frame(self, t):
        L = self.L
        lum, rgb, hud = self.ep.frame(t)[:3]
        art = self.raster(np.asarray(lum, np.float32),
                          np.asarray(rgb, np.float32))
        art = engine.add_bloom(art, self.bloom)
        out = self.chrome.copy()
        out[self.ay:self.ay + self.ah, self.ax:self.ax + self.aw] = np.clip(
            art, 0, 255).astype(np.uint8)
        out[L.code_y:] = self.code.crop(self.code_line(t), self.accent)
        im = Image.fromarray(out)
        d = ImageDraw.Draw(im)
        # HUD: one row of counters along the bottom of the art
        x = L.x0 + 18 * L.scale
        y = L.art_h - 16 * L.scale
        for item in hud:
            d.text((x + 1, y + 1), item, font=self.f_hud, fill=(0, 0, 0),
                   anchor="ls")
            d.text((x, y), item, font=self.f_hud, fill=(200, 204, 222),
                   anchor="ls")
            x += d.textlength(item, font=self.f_hud) + 44 * L.scale
        d.text((L.W - 16 * L.scale, 18 * L.scale), f"t {t:05.2f}s",
               font=self.f_hud, fill=tuple(int(c) for c in self.accent),
               anchor="ra")
        return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--still", type=float)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.lower().split("x"))
    r = DotRenderer(a.episode, size)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.still is not None:
        Image.fromarray(r.frame(a.still)).save(a.out)
        print("saved", a.out)
        return
    dur = min(r.duration, a.seconds) if a.seconds else r.duration
    n = int(dur * r.fps)
    wav = os.path.abspath(a.out) + ".wav"
    music = getattr(r.ep, "MUSIC", {})
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(r.fps), "-i", "-"]
    if not a.no_audio:
        engine.synth_ambient(dur, wav, seed=music.get("seed", 7),
                             mode=music.get("mode", "minor"),
                             pulse=music.get("pulse"))
        cmd += ["-i", wav, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(n):
        proc.stdin.write(r.frame(i / r.fps).tobytes())
        if i % 90 == 0:
            print(f"frame {i}/{n}  {time.time() - t0:.0f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    if os.path.exists(wav):
        os.remove(wav)
    print(f"done {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
