#!/usr/bin/env python3
"""Creative-coding video engine.

Top of the frame: an ASCII-art animation produced by an episode file.
Bottom of the frame: that same episode file, syntax-highlighted and scrolling.
Audio: original ambient music synthesised with numpy (no copyright issues).

Usage:
    python engine.py episodes/ep01_rose.py --out out/ep01.mp4
    python engine.py episodes/ep01_rose.py --still 12.5 --out out/still.png
    python engine.py episodes/ep01_rose.py --size 720x1280 --out out/preview.mp4

An episode is a .py file that defines:
    TITLE, DURATION, FPS            (metadata)
    LEVELS   list[str]  glyph groups, dark -> bright (optional)
    ACCENT   (r, g, b)  highlight colour (optional)
    GLOW     float      glow strength (optional)
    MUSIC    dict       {"seed": int, "mode": "minor"|"bright"|"space"|"dark",
                         "pulse": bpm}   (pulse = heartbeat, optional)
    setup(cols, rows)   called once with the character-grid size
    frame(t) -> (lum, rgb, hud)
        lum  float32 (rows, cols)    0..1, picks which glyph is drawn
        rgb  float32 (rows, cols, 3) 0..255, glyph colour
        hud  list[str]               small status lines, bottom-left
        special (optional 4th value) int (rows, cols): -1 = normal glyph,
                 k >= 0 = draw SPECIAL[k] in that cell (hearts, letters...)
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token
from scipy.signal import fftconvolve

FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
REG = FONT_DIR + "DejaVuSansMono.ttf"
BOLD = FONT_DIR + "DejaVuSansMono-Bold.ttf"
if not os.path.exists(BOLD):
    BOLD = REG

DEFAULT_LEVELS = [" ", ".'`", ":;,-~", "=+*^", "ijltrxz/\\|",
                  "oecnuv()", "0O8B&%", "#@$QW"]

# ----------------------------------------------------------------- layout


class Layout:
    """Vertical 9:16 by default: art on top, status bar, code below."""

    def __init__(self, width, height, art_frac=0.585):
        self.W, self.H = width, height
        self.scale = width / 1080.0
        self.glyph_px = max(6, round(15 * self.scale))
        font = ImageFont.truetype(REG, self.glyph_px)
        self.cw = int(round(font.getlength("M")))
        self.ch = self.cw * 2
        self.cols = width // self.cw
        self.rows = int(height * art_frac) // self.ch
        self.art_w = self.cols * self.cw
        self.art_h = self.rows * self.ch
        self.x0 = (width - self.art_w) // 2
        self.bar_h = round(46 * self.scale)
        self.code_y = self.art_h + self.bar_h
        self.code_h = height - self.code_y


# ------------------------------------------------------------ glyph atlas


class Atlas:
    """Pre-rendered glyph bitmaps so a whole frame is one numpy gather."""

    def __init__(self, levels, L, seed=1, special=""):
        font = ImageFont.truetype(REG, L.glyph_px)
        asc, _ = font.getmetrics()
        chars, self.offsets, self.counts = [], [], []
        for group in levels:
            self.offsets.append(len(chars))
            self.counts.append(len(group))
            chars.extend(group)
        self.special_base = len(chars)
        chars.extend(special)
        self.offsets = np.array(self.offsets)
        self.counts = np.array(self.counts)
        self.nlev = len(levels)
        self.bitmaps = np.zeros((len(chars), L.ch, L.cw), np.float32)
        for i, c in enumerate(chars):
            im = Image.new("L", (L.cw, L.ch), 0)
            ImageDraw.Draw(im).text((L.cw / 2, asc), c, font=font,
                                    fill=255, anchor="ms")
            self.bitmaps[i] = np.asarray(im, np.float32) / 255.0
        rng = np.random.default_rng(seed)
        self.var = rng.integers(0, 10_000, (L.rows, L.cols))
        self.shimmer = rng.random((L.rows, L.cols)) < 0.18

    def raster(self, lum, rgb, t, special=None):
        lvl = np.clip((lum * self.nlev).astype(np.int32), 0, self.nlev - 1)
        v = self.var + self.shimmer * int(t * 5)
        idx = self.offsets[lvl] + v % self.counts[lvl]
        if special is not None:                       # per-cell override
            idx = np.where(special >= 0, self.special_base + special, idx)
        tiles = self.bitmaps[idx]                      # (R, C, h, w)
        tiles = tiles.transpose(0, 2, 1, 3)            # (R, h, C, w)
        out = tiles[..., None] * rgb[:, None, :, None, :]
        R, h, C, w, _ = out.shape
        return out.reshape(R * h, C * w, 3)


# --------------------------------------------------------------- code panel

BG = (10, 10, 14)


def token_color(tt):
    if tt in Token.Comment:
        return (92, 102, 140)
    if tt in Token.Keyword:
        return (187, 154, 247)
    if tt in Token.Name.Function or tt in Token.Name.Class:
        return (122, 162, 247)
    if tt in Token.Name.Builtin or tt in Token.Name.Builtin.Pseudo:
        return (125, 207, 255)
    if tt in Token.Literal.String:
        return (158, 206, 106)
    if tt in Token.Literal.Number:
        return (255, 158, 100)
    if tt in Token.Operator:
        return (137, 221, 255)
    return (192, 202, 245)


class CodePanel:
    def __init__(self, source, L):
        self.L = L
        px = max(10, round(25 * L.scale))
        font = ImageFont.truetype(REG, px)
        self.cw = font.getlength("M")
        self.lh = round(px * 1.5)
        source = source.expandtabs(4).rstrip("\n") + "\n"
        n = source.count("\n")
        self.n = n
        self.pad = L.code_h
        gut = self.cw * 4.4
        img = Image.new("RGB", (L.W, n * self.lh + 2 * self.pad), BG)
        d = ImageDraw.Draw(img)
        for i in range(n):
            d.text((gut - self.cw, self.pad + i * self.lh), str(i + 1),
                   font=font, fill=(70, 75, 100), anchor="ra")
        line = col = 0
        for tt, val in lex(source, PythonLexer(stripnl=False)):
            color = token_color(tt)
            for k, part in enumerate(val.split("\n")):
                if k:
                    line += 1
                    col = 0
                if part:
                    d.text((gut + col * self.cw, self.pad + line * self.lh),
                           part, font=font, fill=color)
                    col += len(part)
        self.img = np.asarray(img)
        self.focus = int(0.40 * L.code_h)
        fade = np.ones(L.code_h, np.float32)
        k = int(70 * L.scale)
        fade[:k] = np.linspace(0.15, 1, k)
        fade[-k:] = np.linspace(1, 0.15, k)
        self.fade = fade[:, None, None]

    def crop(self, f, accent):
        L = self.L
        top = int(self.pad + f * self.lh - self.focus)
        c = self.img[top:top + L.code_h].astype(np.float32)
        y = self.focus - 2
        c[y:y + self.lh] = c[y:y + self.lh] * 0.8 + 255 * 0.07
        c[y:y + self.lh, :int(5 * L.scale)] = accent
        return (c * self.fade).astype(np.uint8)


# ----------------------------------------------------------------- bloom


def add_bloom(art, strength):
    h, w, _ = art.shape
    small = cv2.resize(art, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    glow = cv2.GaussianBlur(small, (0, 0), 5)
    glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
    return art + glow * strength


# ----------------------------------------------------------------- audio


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


CHORDS = {
    "minor": [[45, 57, 60, 64, 67], [41, 53, 57, 60, 64],
              [48, 55, 59, 64, 67], [43, 55, 59, 62, 64]],
    "bright": [[48, 55, 59, 64, 67], [43, 55, 59, 62, 66],
               [45, 57, 60, 64, 67], [41, 53, 57, 60, 64]],
}
CHORDS["space"] = [[48, 55, 59, 64, 66], [50, 57, 64, 66, 69],
                    [52, 59, 62, 66, 67], [47, 54, 57, 62, 64]]
CHORDS["dark"] = [[38, 50, 57, 60, 64], [46, 53, 57, 62, 65],
                   [43, 55, 58, 62, 65], [45, 52, 57, 62, 64]]
SPARK = {"minor": [69, 72, 74, 76, 79, 81, 84, 86],
         "bright": [67, 71, 74, 76, 79, 83, 86, 88],
         "space": [72, 74, 76, 79, 83, 84, 86, 88],
         "dark": [74, 77, 79, 81, 84, 86, 89, 91]}


def reverb(x, sr, seed, rt=2.4):
    rng = np.random.default_rng(seed)
    n = int(sr * rt)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    on = int(0.03 * sr)
    ir[:on] *= np.linspace(0, 1, on)
    ir /= np.sqrt((ir ** 2).sum())
    return fftconvolve(x, ir)[:len(x)]


def heartbeat(n, sr, bpm, level):
    """lub-dub thumps: a short pitch-dropping sine, twice per beat"""
    out = np.zeros(n)
    beat = 60.0 / bpm
    k = 0
    while k * beat < n / sr:
        for off, amp in ((0.0, 1.0), (0.30 * beat, 0.65)):
            i0 = int((k * beat + off) * sr)
            i1 = min(n, i0 + int(0.6 * sr))
            if i1 <= i0:
                continue
            tt = np.arange(i1 - i0) / sr
            ph = 2 * np.pi * (46 * tt + 52 * 0.03 * (1 - np.exp(-tt / 0.03)))
            env = np.exp(-tt / 0.10) * (1 - np.exp(-tt / 0.004))
            out[i0:i1] += amp * env * (np.sin(ph) + 0.5 * np.sin(2 * ph))
        k += 1
    return out * level


def synth_ambient(duration, path, sr=44100, seed=7, mode="minor", pulse=None):
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    t = np.arange(n) / sr
    chords = CHORDS[mode]
    step = 5.0
    pad = np.zeros(n)
    wsum = np.zeros(n)
    for k in range(int(duration / step) + 2):
        c0 = k * step - step / 2
        c1 = c0 + 2 * step
        i0, i1 = max(0, int(c0 * sr)), min(n, int(c1 * sr))
        if i1 <= i0:
            continue
        tt = t[i0:i1]
        w = np.sin(np.pi * (tt - c0) / (c1 - c0)) ** 2
        wsum[i0:i1] += w
        sig = np.zeros_like(tt)
        for m in chords[k % len(chords)]:
            f = midi(m)
            for det in (-0.0012, 0.0012):
                for h, a in ((1, 1.0), (2, 0.32), (3, 0.1)):
                    sig += a * np.sin(2 * np.pi * f * (1 + det) * h * tt
                                      + rng.uniform(0, 6.28))
        pad[i0:i1] += sig * w
    pad /= np.maximum(wsum, 0.5)
    pad *= 0.5 + 0.5 * np.sin(2 * np.pi * t / 11.0 + 1.0) ** 2 * 0.6
    sparkle_l = np.zeros(n)
    sparkle_r = np.zeros(n)
    tn = 2.0
    while tn < duration - 1:
        m = int(rng.choice(SPARK[mode]))
        i0 = int(tn * sr)
        i1 = min(n, i0 + int(3.2 * sr))
        tt = np.arange(i1 - i0) / sr
        env = np.exp(-tt / 0.55) * (1 - np.exp(-tt / 0.004))
        f = midi(m)
        tone = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)
                + 0.08 * np.sin(6 * np.pi * f * tt)) * env * 0.16
        pan = rng.uniform(0.25, 0.75)
        sparkle_l[i0:i1] += tone * (1 - pan)
        sparkle_r[i0:i1] += tone * pan
        tn += rng.uniform(0.7, 2.0)
    dry_l, dry_r = pad + sparkle_l, pad + sparkle_r
    left = 0.65 * dry_l + 0.9 * reverb(dry_l, sr, seed + 1)
    right = 0.65 * dry_r + 0.9 * reverb(dry_r, sr, seed + 2)
    y = np.stack([left, right], 1)
    if pulse:
        hb = heartbeat(n, sr, pulse, 0.55 * np.abs(y).max())
        y += hb[:, None]
    fade_in = np.clip(t / 1.0, 0, 1)
    fade_out = np.clip((duration - t) / 2.2, 0, 1)
    y *= (fade_in * fade_out)[:, None]
    y *= 0.82 / np.abs(y).max()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((y * 32767).astype(np.int16).tobytes())


# ------------------------------------------------------------------ main


def load_episode(path):
    spec = importlib.util.spec_from_file_location("episode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Renderer:
    def __init__(self, ep_path, size):
        self.ep_path = ep_path
        self.ep = load_episode(ep_path)
        ep = self.ep
        self.L = L = Layout(*size)
        self.atlas = Atlas(getattr(ep, "LEVELS", DEFAULT_LEVELS), L,
                           special=getattr(ep, "SPECIAL", ""))
        self.accent = np.array(getattr(ep, "ACCENT", (255, 80, 100)),
                               np.float32)
        self.bloom = getattr(ep, "GLOW", 0.55)
        self.fps = getattr(ep, "FPS", 30)
        self.duration = float(ep.DURATION)
        ep.setup(L.cols, L.rows)
        with open(ep_path) as fh:
            self.code = CodePanel(fh.read(), L)
        self.f_hud = ImageFont.truetype(REG, max(8, round(20 * L.scale)))
        self.f_bar = ImageFont.truetype(BOLD, max(8, round(22 * L.scale)))
        self.chrome = self._chrome()

    def _chrome(self):
        L = self.L
        img = Image.new("RGB", (L.W, L.H), (0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, L.art_h, L.W, L.code_y], fill=(16, 16, 22))
        d.rectangle([0, L.code_y, L.W, L.H], fill=BG)
        d.line([0, L.art_h, L.W, L.art_h], fill=(48, 48, 62), width=2)
        ty = L.art_h + L.bar_h // 2
        name = os.path.basename(self.ep_path)
        d.text((16 * L.scale, ty), "py " + name, font=self.f_bar,
               fill=(190, 196, 220), anchor="lm")
        d.text((L.W - 16 * L.scale, ty), f"running  ·  {self.fps} fps",
               font=self.f_bar, fill=(110, 118, 150), anchor="rm")
        return np.asarray(img).copy()

    def frame(self, t):
        L = self.L
        res = self.ep.frame(t)
        lum, rgb, hud = res[:3]
        special = res[3] if len(res) > 3 else None
        art = self.atlas.raster(lum.astype(np.float32),
                                rgb.astype(np.float32), t, special)
        art = add_bloom(art, self.bloom)
        out = self.chrome.copy()
        out[:L.art_h, L.x0:L.x0 + L.art_w] = np.clip(art, 0, 255).astype(
            np.uint8)
        p = np.clip((t - 1.0) / max(1.0, self.duration - 3.5), 0, 1)
        f = p * (self.code.n - 1)
        out[L.code_y:] = self.code.crop(f, self.accent)
        im = Image.fromarray(out)
        d = ImageDraw.Draw(im)
        lh = self.f_hud.size + 4
        for i, line in enumerate(reversed(hud)):
            d.text((L.x0 + 14 * L.scale, L.art_h - 14 * L.scale - i * lh),
                   line, font=self.f_hud, fill=(150, 154, 170), anchor="ls")
        d.text((L.W - 16 * L.scale, 18 * L.scale), f"t {t:05.2f}s",
               font=self.f_hud, fill=tuple(int(c) for c in self.accent),
               anchor="ra")
        return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--still", type=float, help="save one PNG at this time")
    ap.add_argument("--seconds", type=float, help="render only the first N s")
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()
    size = tuple(int(v) for v in a.size.lower().split("x"))
    r = Renderer(a.episode, size)

    if a.still is not None:
        Image.fromarray(r.frame(a.still)).save(a.out)
        print("saved", a.out)
        return

    dur = min(r.duration, a.seconds) if a.seconds else r.duration
    nframes = int(dur * r.fps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    wav = os.path.abspath(a.out) + ".wav"
    music = getattr(r.ep, "MUSIC", {})
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(r.fps), "-i", "-"]
    if not a.no_audio:
        synth_ambient(dur, wav, seed=music.get("seed", 7),
                      mode=music.get("mode", "minor"),
                      pulse=music.get("pulse"))
        cmd += ["-i", wav, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for i in range(nframes):
        proc.stdin.write(r.frame(i / r.fps).tobytes())
        if i % 60 == 0:
            print(f"frame {i}/{nframes}  {time.time() - t0:.0f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    if os.path.exists(wav):
        os.remove(wav)
    print(f"done {a.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
