#!/usr/bin/env python3
"""ASCII scene renderer (ep 38 onward): full-colour scenes drawn in letters.

Same episode contract as engine.py (setup(cols, rows), frame(t) ->
lum, rgb, hud). Every cell is one ASCII character: rgb is its colour,
lum picks how much ink it carries (LEVELS, dark -> bright). A faint wash
of the same colour sits behind each letter so big detailed scenes stay
readable on a phone, while every shape is still made of characters.

Layout follows the reference reels: art fills the top ~2/3, a file bar,
then the episode's own code scrolling underneath in a smaller font.

Optional episode settings:
    CELL    (w, h)  character cell in px at 1080 wide (default (9, 12))
    WASH    float   strength of the colour wash behind letters (0.2)
    FOCUS   list    [(t, "func"), ...] code arrives at `def func` at t
    HANDLE  str     signature above the HUD (default "@python.animate")
    ZOOM    dict    {"cell": (row, col), "end": s}: the video opens on that
                    one letter filling the art panel and pulls back to the
                    whole grid by `end` seconds (letters redrawn at every
                    size, never an upscaled bitmap)
The renderer sets ep.ASPECT = art height / art width before setup().

    python tools/ascii_scene.py episodes/ep38_x.py --out out/ep38.mp4
    python tools/ascii_scene.py episodes/ep38_x.py --still 12 --out s.png
"""
import argparse
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import engine  # noqa: E402

ART_FRAC = 0.665


class AsciiSceneRenderer:
    def __init__(self, ep_path, size):
        self.ep_path = ep_path
        self.ep = ep = engine.load_episode(ep_path)
        W, H = size
        s = W / 1080
        cw, ch = getattr(ep, "CELL", (9, 12))
        self.cw, self.ch = max(4, round(cw * s)), max(6, round(ch * s))
        self.cols = W // self.cw
        self.rows = int(H * ART_FRAC) // self.ch
        self.aw, self.ah = self.cols * self.cw, self.rows * self.ch
        self.ax = (W - self.aw) // 2
        bar = round(44 * s)
        self.L = SimpleNamespace(W=W, H=H, scale=0.84 * s, art_h=self.ah,
                                 bar_h=bar, code_y=self.ah + bar,
                                 code_h=H - self.ah - bar, s=s)
        self.wash = getattr(ep, "WASH", 0.28)
        self._atlas(getattr(ep, "LEVELS", engine.DEFAULT_LEVELS))
        self.accent = np.array(getattr(ep, "ACCENT", (255, 80, 100)),
                               np.float32)
        self.bloom = getattr(ep, "GLOW", 0.35)
        self.fps = getattr(ep, "FPS", 30)
        self.duration = float(ep.DURATION)
        self.handle = getattr(ep, "HANDLE", "@python.animate")
        ep.ASPECT = self.ah / self.aw
        ep.setup(self.cols, self.rows)
        with open(ep_path) as fh:
            src = fh.read()
        self.code = engine.CodePanel(src, self.L)
        self.focus = self._focus_table(src, getattr(ep, "FOCUS", None))
        self.f_hud = ImageFont.truetype(engine.REG, max(8, round(20 * s)))
        self.f_bar = ImageFont.truetype(engine.BOLD, max(8, round(21 * s)))
        self.chrome = self._chrome()
        self.zoom = getattr(ep, "ZOOM", None)
        self._fonts = {}

    def _atlas(self, levels):
        cw, ch = self.cw, self.ch
        font = ImageFont.truetype(engine.BOLD, max(6, round(ch * 1.02)))
        asc, desc = font.getmetrics()
        chars, off, cnt = [], [], []
        for g in levels:
            off.append(len(chars))
            cnt.append(len(g))
            chars.extend(g)
        self.chars = chars
        self.glyphs = np.zeros((len(chars), ch, cw), np.float32)
        for i, c in enumerate(chars):
            im = Image.new("L", (cw, ch), 0)
            ImageDraw.Draw(im).text((cw / 2, ch / 2 + (asc - desc) / 2), c,
                                    font=font, fill=255, anchor="ms")
            self.glyphs[i] = np.asarray(im, np.float32) / 255
        self.off, self.cnt, self.nlev = np.array(off), np.array(cnt), len(levels)
        rng = np.random.default_rng(5)
        self.var = rng.integers(0, 10_000, (self.rows, self.cols))
        self.shimmer = rng.random((self.rows, self.cols)) < 0.1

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
        d.text((16 * L.s, ty), os.path.basename(self.ep_path),
               font=self.f_bar, fill=(190, 196, 220), anchor="lm")
        acc = tuple(int(c) for c in self.accent)
        rx = L.W - 16 * L.s
        label = f"running  ·  {self.fps} fps"
        d.text((rx, ty), label, font=self.f_bar, fill=(110, 118, 150),
               anchor="rm")
        w = d.textlength(label, font=self.f_bar)
        r = 6 * L.s
        d.ellipse([rx - w - 3 * r, ty - r, rx - w - r, ty + r], fill=acc)
        return np.asarray(img).copy()

    def code_line(self, t):
        if self.focus is None:
            q = np.clip((t - 1.0) / max(1.0, self.duration - 3.5), 0, 1)
            return q * (self.code.n - 1)
        ts, ls = self.focus
        return float(np.interp(t, ts, ls))

    def raster(self, lum, rgb, t):
        lvl = np.clip((lum * self.nlev).astype(np.int32), 0, self.nlev - 1)
        v = self.var + self.shimmer * int(t * 4)
        idx = self.off[lvl] + v % self.cnt[lvl]
        g = self.glyphs[idx].transpose(0, 2, 1, 3)         # R, ch, C, cw
        R, C = lum.shape
        g = g.reshape(R * self.ch, C * self.cw, 1)
        col = np.repeat(np.repeat(rgb, self.ch, 0), self.cw, 1)
        ink = np.minimum(col * 1.45 + 16, 255)
        return col * self.wash * (1 - g) + ink * g

    def _font(self, px):
        if px not in self._fonts:
            self._fonts[px] = ImageFont.truetype(engine.BOLD, px)
        return self._fonts[px]

    def zoomed(self, lum, rgb, t):
        """the art panel seen through a camera that starts on one letter
        and pulls back; each visible letter is drawn at its zoomed size"""
        cw, ch, aw, ah = self.cw, self.ch, self.aw, self.ah
        r0, c0 = self.zoom["cell"]
        end = float(self.zoom["end"])
        z0 = ah / ch                                   # one letter = panel
        u = np.clip((t - 0.15) / (end - 0.15), 0, 1)
        u = u * u * (3 - 2 * u)
        z = z0 ** (1 - u)
        if z <= 1.0005:
            return self.raster(lum, rgb, t)
        w = (1 / z - 1 / z0) / (1 - 1 / z0)            # 0 -> 1
        cx = (c0 + 0.5) * cw + (aw / 2 - (c0 + 0.5) * cw) * w
        cy = (r0 + 0.5) * ch + (ah / 2 - (r0 + 0.5) * ch) * w
        vw, vh = aw / z, ah / z
        x0 = float(np.clip(cx - vw / 2, 0, aw - vw))
        y0 = float(np.clip(cy - vh / 2, 0, ah - vh))
        R, C = lum.shape
        ci = np.clip(((x0 + (np.arange(aw) + 0.5) / z) // cw).astype(int),
                     0, C - 1)
        ri = np.clip(((y0 + (np.arange(ah) + 0.5) / z) // ch).astype(int),
                     0, R - 1)
        col = rgb[ri][:, ci]
        lvl = np.clip((lum * self.nlev).astype(np.int32), 0, self.nlev - 1)
        v = self.var + self.shimmer * int(t * 4)
        idx = self.off[lvl] + v % self.cnt[lvl]
        size = max(6, round(ch * z * 1.02))
        font = self._font(size)
        asc, desc = font.getmetrics()
        mask = Image.new("L", (aw, ah), 0)
        d = ImageDraw.Draw(mask)
        for r in range(ri[0], ri[-1] + 1):
            py = (r * ch - y0) * z + ch * z / 2 + (asc - desc) / 2
            for c in range(ci[0], ci[-1] + 1):
                chr_ = self.chars[idx[r, c]]
                if chr_ == " ":
                    continue
                px = (c * cw - x0) * z + cw * z / 2
                d.text((px, py), chr_, font=font, fill=255, anchor="ms")
        g = (np.asarray(mask, np.float32) / 255)[..., None]
        ink = np.minimum(col * 1.45 + 16, 255)
        return col * self.wash * (1 - g) + ink * g

    def frame(self, t):
        L = self.L
        lum, rgb, hud = self.ep.frame(t)[:3]
        lum = np.asarray(lum, np.float32)
        rgb = np.asarray(rgb, np.float32)
        if self.zoom and t < float(self.zoom["end"]):
            art = self.zoomed(lum, rgb, t)
        else:
            art = self.raster(lum, rgb, t)
        art = engine.add_bloom(art, self.bloom)
        out = self.chrome.copy()
        out[:self.ah, self.ax:self.ax + self.aw] = np.clip(art, 0, 255).astype(
            np.uint8)
        out[L.code_y:] = self.code.crop(self.code_line(t), self.accent)
        im = Image.fromarray(out)
        d = ImageDraw.Draw(im)

        def shadowed(x, y, s, fill):
            d.text((x + 2, y + 2), s, font=self.f_hud, fill=(0, 0, 0),
                   anchor="ls")
            d.text((x, y), s, font=self.f_hud, fill=fill, anchor="ls")

        x0, y = 18 * L.s, L.art_h - 16 * L.s
        shadowed(x0, y - self.f_hud.size - 10, self.handle, (225, 228, 240))
        x = x0
        for item in hud:
            shadowed(x, y, item, (196, 200, 220))
            x += d.textlength(item, font=self.f_hud) + 40 * L.s
        d.text((L.W - 16 * L.s, 18 * L.s), f"t {t:05.2f}s", font=self.f_hud,
               fill=tuple(int(c) for c in self.accent), anchor="ra")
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
    r = AsciiSceneRenderer(a.episode, size)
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
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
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
