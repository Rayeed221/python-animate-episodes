#!/usr/bin/env python3
"""Episode gates. Run before every render and after every revision.

    python tools/check.py episodes/ep06_x.py              # source + frames
    python tools/check.py --video-only out/ep06_ascii_x.mp4
    python tools/check.py --same old_episode.py new_episode.py

Every rule prints PASS, WARN or FAIL. Exit code 1 if anything FAILs
(for --same: if the pictures differ). The numbers in this file are the
gate values listed in BIBLE.md section 8: change both together.

Two styles (BIBLE 2): an episode with STYLE = "scene" is a Series 2
full-colour ASCII scene rendered by tools/ascii_scene.py and judged by
the scene profile (SCENE below). Anything else is a Series 1 "classic"
episode rendered by engine.py, judged exactly as before.
"""
import argparse
import ast
import colorsys
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import engine  # noqa: E402

MAX_LINE = 67                 # longer lines are cut off in the video
LINES_WARN, LINES_FAIL = (80, 200), (40, 260)
MODES = ("minor", "bright", "space", "dark")
TIMES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 23.5]
FLICKER_AT = [2, 5, 8, 11, 14, 17, 20, 23]
FG = 0.5                      # lum above this counts as "the picture"
SLUG = re.compile(r"ep(\d\d)_([a-z0-9]+)\.py")

# Series 2 scene profile (BIBLE 2b and 8b)
SCENE = {
    "max_line": 78,                       # code font is 21 px: 81 fit
    "lines_warn": (200, 650), "lines_fail": (120, 900),
    "glow": (0.15, 0.7),
    "hud_items": 4, "hud_len": 24,        # one row of counters
    "story": 0.06,                        # S1 change, see D9s
}


def style_of(c):
    return "scene" if c.get("STYLE") == "scene" else "classic"


class Report:
    def __init__(self):
        self.fails = self.warns = 0

    def say(self, level, code, msg):
        print(f"{level:4}  {code:4} {msg}")
        self.fails += level == "FAIL"
        self.warns += level == "WARN"

    def rule(self, ok, code, good, bad, level="FAIL"):
        self.say("PASS" if ok else level, code, good if ok else bad)
        return bool(ok)

    def summary(self):
        verdict = "FAIL" if self.fails else "PASS"
        print(f"RESULT: {verdict}  ({self.fails} fail, {self.warns} warn)")
        return 1 if self.fails else 0


# ---------------------------------------------------------------- source

def consts_of(text):
    """module-level constants that can be evaluated without running it"""
    ns = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            try:
                code = compile(ast.Expression(node.value), "<c>", "eval")
                ns[node.targets[0].id] = eval(code, {"__builtins__": {}}, ns)
            except Exception:
                pass
    return ns


def hue(rgb):
    return colorsys.rgb_to_hsv(*(v / 255 for v in rgb))[0]


def sibling(path, num):
    for p in sorted(path.parent.glob(f"ep{num:02d}_*.py")):
        if SLUG.fullmatch(p.name):
            return p
    return None


def check_source(path, r):
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    n = len(text.rstrip("\n").split("\n"))
    c = consts_of(text)
    scene = style_of(c) == "scene"
    print(f"style: {'scene (Series 2)' if scene else 'classic (Series 1)'}")
    max_line = SCENE["max_line"] if scene else MAX_LINE
    m = SLUG.fullmatch(path.name)
    template = path.name.startswith("_")
    r.rule(m or template, "S1", f"file name {path.name}",
           f"{path.name}: name it epNN_slug.py (2 digits, lower-case slug)")
    num = m.group(1) if m else "00"
    doc = re.fullmatch(r'"""ep (\d\d) - .+\."""', lines[0])
    r.rule(doc and doc.group(1) == num, "S2", "line 1 is the docstring",
           'line 1 must be """ep NN - hook. one fact.""" (NN = file number)')
    long = [(i + 1, len(s)) for i, s in enumerate(lines) if len(s) > max_line]
    r.rule(not long, "S3", f"every line <= {max_line} chars",
           f"{len(long)} lines are cut off in the video, e.g. line "
           f"{long[0][0]} has {long[0][1]} chars" if long else "")
    ws = [i + 1 for i, s in enumerate(lines) if "\t" in s or s != s.rstrip()]
    r.rule(not ws, "S4", "no tabs or trailing spaces",
           f"tabs/trailing spaces on lines {ws[:6]}")
    r.rule(text.endswith("\n") and not text.endswith("\n\n"), "S5",
           "ends with exactly one newline", "end the file with one newline")
    tree = ast.parse(text)
    funcs = {f.name: [a.arg for a in f.args.args]
             for f in tree.body if isinstance(f, ast.FunctionDef)}
    r.rule(funcs.get("setup") == ["cols", "rows"] and
           funcs.get("frame") == ["t"], "S6", "setup(cols, rows), frame(t)",
           f"need def setup(cols, rows) and def frame(t), found {funcs}")
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    r.rule(mods <= {"numpy"}, "S7", "imports: numpy only",
           f"imports {sorted(mods - {'numpy'})}: the code on screen is "
           "the whole script, numpy only")
    calls = {x.func.id for x in ast.walk(tree)
             if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)}
    bad = sorted(calls & {"open", "print", "input", "exec", "eval",
                          "compile", "__import__"})
    r.rule(not bad, "S8", "no file/print/dynamic code",
           f"remove calls to {bad}")

    need = ["TITLE", "DURATION", "FPS", "ACCENT", "GLOW", "MUSIC", "LEVELS"]
    if scene:
        need.append("FOCUS")
    missing = [k for k in need if k not in c]
    if not r.rule(not missing, "S9", "metadata constants present",
                  f"missing or not literal: {missing}"):
        return c
    r.rule(c["DURATION"] == 24 and c["FPS"] == 30, "S10",
           "24 s at 30 fps",
           f"DURATION {c['DURATION']}, FPS {c['FPS']}: series is 24 s, 30 fps")
    acc = c["ACCENT"]
    r.rule(len(acc) == 3 and all(isinstance(v, int) and 0 <= v <= 255
                                 for v in acc), "S11", "ACCENT is (r, g, b)",
           f"ACCENT {acc} must be three ints 0..255")
    glo, ghi = SCENE["glow"] if scene else (0.4, 1.2)
    r.rule(glo <= c["GLOW"] <= ghi, "S12", f"GLOW {c['GLOW']}",
           f"GLOW {c['GLOW']} outside {glo}..{ghi}", level="WARN")
    mus = c["MUSIC"]
    r.rule(isinstance(mus, dict) and isinstance(mus.get("seed"), int)
           and mus.get("mode") in MODES, "S13",
           f"MUSIC seed {mus.get('seed')}, mode {mus.get('mode')}",
           f"MUSIC needs int seed and mode in {MODES}")
    lv = c["LEVELS"]
    std = engine.DEFAULT_LEVELS
    r.rule(len(lv) == 8 and lv[0] == " ", "S14", "LEVELS: 8 groups, dark first",
           "LEVELS needs 8 glyph groups, first group a single space")
    if not scene:
        r.rule(len(lv) == 8 and all(set(a) == set(b) for a, b in zip(lv, std)),
               "S15", "LEVELS = the series glyph set",
               "LEVELS differs from the series glyph set (BIBLE 3)",
               level="WARN")

    speed = n / (c["DURATION"] - 3.5)
    lo, hi = SCENE["lines_warn"] if scene else LINES_WARN
    flo, fhi = SCENE["lines_fail"] if scene else LINES_FAIL
    level = "FAIL" if not flo <= n <= fhi else "WARN"
    r.rule(lo <= n <= hi or template, "S16",
           f"{n} lines, scrolls {speed:.1f} lines/s",
           f"{n} lines scroll at {speed:.1f} lines/s; aim for {lo}-{hi}",
           level=level)
    if scene:
        defs = set(funcs)
        bad_f = [nm for _, nm in c["FOCUS"] if nm not in defs]
        ts = [t for t, _ in c["FOCUS"]]
        r.rule(not bad_f and ts == sorted(ts) and len(ts) >= 6, "S19",
               f"FOCUS: {len(ts)} beats, all defs exist",
               f"FOCUS needs >= 6 beats in time order naming real defs "
               f"(missing {bad_f})")

    others = {}
    for p in sorted(path.parent.glob("ep[0-9][0-9]_*.py")):
        if p != path and SLUG.fullmatch(p.name):
            others[p.name] = consts_of(p.read_text(encoding="utf-8"))
    clash = [k for k, o in others.items()
             if o.get("MUSIC", {}).get("seed") == mus.get("seed")
             and o.get("MUSIC", {}).get("mode") == mus.get("mode")]
    r.rule(not clash, "S17", "music seed is new", f"same music as {clash}",
           level="WARN")
    prev = sibling(path, int(num) - 1) if m else None
    if prev and not scene:
        pc = consts_of(prev.read_text(encoding="utf-8"))
        same_hue = abs(hue(acc) - hue(pc["ACCENT"])) < 0.08
        same_mode = pc["MUSIC"]["mode"] == mus.get("mode")
        r.rule(not (same_hue and same_mode), "S18",
               f"differs from {prev.name} (hue or music mood)",
               f"same hue family and music mood as {prev.name}",
               level="WARN")
    return c


# ---------------------------------------------------------------- frames

def check_frames(path, r, c):
    scene = style_of(c) == "scene"
    ep = None
    try:
        if scene:
            sys.path.insert(0, str(ROOT / "tools"))
            from ascii_scene import AsciiSceneRenderer
            t0 = time.time()
            rend = AsciiSceneRenderer(str(path), (1080, 1920))
            setup_s = time.time() - t0
            ep, R, C = rend.ep, rend.rows, rend.cols
        else:
            L = engine.Layout(1080, 1920)
            R, C = L.rows, L.cols
            ep = engine.load_episode(str(path))
            t0 = time.time()
            ep.setup(C, R)
            setup_s = time.time() - t0
    except Exception as e:
        r.say("FAIL", "D1", f"import/setup crashed: {type(e).__name__}: {e}")
        return
    r.rule(setup_s <= 10, "D1", f"setup {setup_s:.1f}s",
           f"setup took {setup_s:.1f}s", level="WARN")
    res, secs = {}, []
    try:
        for t in TIMES:
            t0 = time.time()
            res[t] = ep.frame(t)
            secs.append(time.time() - t0)
    except Exception as e:
        r.say("FAIL", "D2", f"frame({t}) crashed: {type(e).__name__}: {e}")
        return

    bad = []
    for t, out in res.items():
        if len(out) not in (3, 4):
            bad.append(f"t={t}: returns {len(out)} values")
            continue
        lum, rgb = np.asarray(out[0]), np.asarray(out[1])
        if lum.shape != (R, C) or rgb.shape != (R, C, 3):
            bad.append(f"t={t}: lum {lum.shape}, rgb {rgb.shape}")
        elif not (np.isfinite(lum).all() and np.isfinite(rgb).all()):
            bad.append(f"t={t}: NaN or inf")
    if not r.rule(not bad, "D2", f"frame() shapes ok on a {R}x{C} grid",
                  "; ".join(bad[:3])):
        return
    lum = {t: np.asarray(res[t][0], float) for t in TIMES}
    rgb = {t: np.asarray(res[t][1], float) for t in TIMES}
    lo = min(v.min() for v in lum.values())
    hi = max(v.max() for v in lum.values())
    r.rule(lo >= -1e-3 and hi <= 1 + 1e-3, "D3", "lum stays in 0..1",
           f"lum range {lo:.2f}..{hi:.2f}", level="WARN")
    rlo = min(v.min() for v in rgb.values())
    rhi = max(v.max() for v in rgb.values())
    r.rule(rlo >= -1 and rhi <= 255.5, "D4", "rgb stays in 0..255",
           f"rgb range {rlo:.0f}..{rhi:.0f}", level="WARN")

    a = ep.frame(12.0)
    ep.frame(3.0)
    b = ep.frame(12.0)
    same = all(np.array_equal(np.asarray(x), np.asarray(y))
               for x, y in zip(a[:2], b[:2])) and list(a[2]) == list(b[2])
    r.rule(same, "D5", "frame(t) is stateless and deterministic",
           "frame(12) changed after frame(3): state leaks between frames "
           "(in-place edit of S[...]? unseeded random?)")

    if scene:
        check_scene_frames(r, lum, rgb)
    else:
        check_classic_frames(r, lum, R, C)

    rel = mad = 0.0
    for t in FLICKER_AT:
        x = np.asarray(ep.frame(t)[0], float)
        y = np.asarray(ep.frame(t + 1 / 30)[0], float)
        top = max(x.mean(), y.mean(), 0.02)
        rel = max(rel, abs(x.mean() - y.mean()) / top)
        mad = max(mad, float(np.abs(x - y).mean()))
    lvl = "FAIL" if rel > 0.60 or mad > 0.15 else "WARN"
    r.rule(rel <= 0.30 and mad <= 0.08, "D11",
           f"no strobing (step {rel:.0%}, noise {mad:.3f})",
           f"flicker: brightness jumps {rel:.0%} in one frame, "
           f"per-cell change {mad:.3f}", level=lvl)

    huds = [list(res[t][2]) for t in TIMES]
    longest = max(len(s) for h in huds for s in h)
    if scene:
        n_max, l_max = SCENE["hud_items"], SCENE["hud_len"]
        ok = all(len(h) <= n_max for h in huds) and longest <= l_max
        r.rule(ok, "D13", f"HUD: <= {n_max} counters, longest {longest}",
               f"HUD must be <= {n_max} counters of <= {l_max} chars "
               f"(longest {longest})")
    else:
        r.rule(all(len(h) <= 3 for h in huds) and longest <= 30, "D13",
               f"HUD: <= 3 lines, longest {longest}",
               f"HUD must be <= 3 lines of <= 30 chars (longest {longest})",
               level="FAIL" if longest > 40 or any(len(h) > 3 for h in huds)
               else "WARN")
    if any(len(res[t]) == 4 for t in TIMES):
        k = c.get("SPECIAL", "")
        sp = [np.asarray(res[t][3]) for t in TIMES if len(res[t]) == 4]
        ok = (isinstance(k, str) and all(s.shape == (R, C) for s in sp)
              and min(s.min() for s in sp) >= -1
              and max(s.max() for s in sp) < max(len(k), 1))
        r.rule(ok, "D14", f"special glyph map ok ({len(k)} glyphs)",
               "4th return value must be an int (rows, cols) array in "
               "-1..len(SPECIAL)-1, with SPECIAL defined")
    avg = float(np.mean(secs))
    r.rule(avg <= 0.15, "D15", f"frame() {avg * 1000:.0f} ms avg",
           f"frame() takes {avg * 1000:.0f} ms: vectorise (target <= 150)",
           level="WARN" if avg <= 0.4 else "FAIL")
    try:
        if scene:
            img = rend.frame(12.0)
        else:
            img = engine.Renderer(str(path), (1080, 1920)).frame(12.0)
        r.rule(img.shape == (1920, 1080, 3) and img.dtype == np.uint8, "D16",
               "renderer makes a full frame", f"renderer output {img.shape}")
    except Exception as e:
        r.say("FAIL", "D16", f"renderer failed: {type(e).__name__}: {e}")


def check_classic_frames(r, lum, R, C):
    cov = {t: float((lum[t] > FG).mean()) for t in TIMES}
    r.rule(cov[2.0] >= 0.0025, "D6", f"hook: picture at 2 s ({cov[2.0]:.1%})",
           f"screen is nearly empty at 2 s ({cov[2.0]:.2%}): viewers swipe")
    r.rule(cov[1.0] >= 0.003, "D7", f"fast start ({cov[1.0]:.1%} at 1 s)",
           f"slow start: only {cov[1.0]:.2%} at 1 s (ok if the reveal is "
           "the hook)", level="WARN")
    r.rule(cov[3.0] >= 0.01, "D8", f"{cov[3.0]:.1%} at 3 s",
           f"only {cov[3.0]:.2%} at 3 s: build the scene faster",
           level="WARN")
    mx = max(cov.values())
    r.rule(mx <= 0.38, "D9", f"peak coverage {mx:.0%}",
           f"peak coverage {mx:.0%}: too filled, no contrast"
           if mx <= 0.45 else f"peak coverage {mx:.0%}: screen is a blob",
           level="WARN" if mx <= 0.45 else "FAIL")
    late = np.median([cov[t] for t in TIMES if t >= 5])
    r.rule(late >= 0.02, "D10", f"median coverage after 5 s {late:.1%}",
           f"mostly empty after 5 s ({late:.1%})", level="WARN")
    ring = np.zeros((R, C), bool)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    edge = max(((lum[t] > FG) & ring).sum() / max((lum[t] > FG).sum(), 1)
               for t in TIMES)
    r.rule(edge <= 0.05, "D12", f"subject inside the frame ({edge:.1%} edge)",
           f"{edge:.1%} of the picture touches the frame edge (cropped?)",
           level="WARN")


def check_scene_frames(r, lum, rgb):
    """Series 2: a full scene that builds or transforms (BIBLE 8b)"""
    bright = {t: float(rgb[t].mean()) for t in TIMES}
    r.rule(bright[1.0] >= 12, "D6", f"something visible at 1 s "
           f"(mean {bright[1.0]:.0f})",
           f"frame is near black at 1 s (mean {bright[1.0]:.0f}): viewers "
           "swipe")
    fill = float((lum[12.0] > 0.15).mean())
    r.rule(fill >= 0.35, "D7", f"scene fills the frame ({fill:.0%} inked)",
           f"only {fill:.0%} of cells carry ink at 12 s: a scene should "
           "fill the frame", level="WARN")
    sat = rgb[12.0].max(-1) - rgb[12.0].min(-1)
    colour = float((sat > 40).mean())
    r.rule(colour >= 0.15, "D8", f"full colour ({colour:.0%} saturated)",
           f"only {colour:.0%} of cells are coloured: Series 2 is "
           "full colour", level="WARN")
    story = float(np.abs(rgb[16.0] - rgb[1.5]).mean() / 255)
    r.rule(story >= SCENE["story"], "D9", f"the scene changes "
           f"between 1.5 s and 16 s ({story:.3f})",
           f"1.5 s and 16 s look almost the same ({story:.3f}): build "
           "or transform the scene (BIBLE 4b)", level="WARN")
    beats = sum(float(np.abs(rgb[b] - rgb[a]).mean()) > 2.0
                for a, b in zip(TIMES[2:-1], TIMES[3:]))
    r.rule(beats >= 5, "D10", f"{beats} visible beats over the video",
           f"only {beats} of the checkpoints show change: add beats",
           level="WARN")


# ----------------------------------------------------------------- video

def atoms(path):
    out, pos, size = [], 0, path.stat().st_size
    with open(path, "rb") as f:
        while pos < size and len(out) < 16:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            n = int.from_bytes(hdr[:4], "big")
            if n == 1:
                n = int.from_bytes(f.read(8), "big")
            out.append(hdr[4:8].decode("latin1"))
            if n == 0:
                break
            pos += n
    return out


def check_video(mp4, r):
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format",
         "-of", "json", str(mp4)]))
    v = next((s for s in probe["streams"] if s["codec_type"] == "video"), {})
    a = next((s for s in probe["streams"] if s["codec_type"] == "audio"), {})
    fmt = (v.get("codec_name"), v.get("width"), v.get("height"),
           v.get("pix_fmt"), v.get("avg_frame_rate"))
    r.rule(fmt == ("h264", 1080, 1920, "yuv420p", "30/1"), "V1",
           "video: h264 1080x1920 yuv420p 30 fps", f"video is {fmt}")
    dur = float(probe["format"]["duration"])
    r.rule(abs(dur - 24) <= 0.1, "V2", f"duration {dur:.2f} s",
           f"duration {dur:.2f} s, expected 24.00")
    nb = v.get("nb_frames")
    r.rule(nb in (None, "720"), "V3", f"{nb or '?'} frames",
           f"{nb} frames, expected 720")
    afmt = (a.get("codec_name"), a.get("channels"), a.get("sample_rate"))
    r.rule(afmt == ("aac", 2, "44100"), "V4", "audio: aac stereo 44.1 kHz",
           f"audio is {afmt}")
    order = atoms(mp4)
    r.rule("moov" in order and "mdat" in order
           and order.index("moov") < order.index("mdat"), "V5",
           "faststart (plays before it finishes loading)",
           f"moov must come before mdat, found {order}", level="WARN")
    p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(mp4), "-af",
                        "volumedetect", "-vn", "-f", "null", "-"],
                       capture_output=True, text=True)
    mean = re.search(r"mean_volume: (-?[\d.]+) dB", p.stderr)
    peak = re.search(r"max_volume: (-?[\d.]+) dB", p.stderr)
    if mean and peak:
        mean, peak = float(mean.group(1)), float(peak.group(1))
        r.rule(-23 <= mean <= -14, "V6", f"loudness mean {mean} dB",
               f"mean volume {mean} dB, target -23..-14", level="WARN")
        r.rule(-6 <= peak <= -1, "V7", f"peak {peak} dB",
               f"peak {peak} dB, target -6..-1 (no clipping, not quiet)")
    else:
        r.say("FAIL", "V6", "could not measure audio level")


# ------------------------------------------------------------------ same

def check_same(old, new, r):
    c = consts_of(Path(new).read_text(encoding="utf-8"))
    if style_of(c) == "scene":
        sys.path.insert(0, str(ROOT / "tools"))
        from ascii_scene import AsciiSceneRenderer
        a = AsciiSceneRenderer(old, (1080, 1920)).ep
        b = AsciiSceneRenderer(new, (1080, 1920)).ep
    else:
        L = engine.Layout(1080, 1920)
        a, b = engine.load_episode(old), engine.load_episode(new)
        a.setup(L.cols, L.rows)
        b.setup(L.cols, L.rows)
    worst = 0.0
    for t in TIMES:
        x, y = a.frame(t), b.frame(t)
        for i in (0, 1):
            worst = max(worst, float(np.abs(np.asarray(x[i], float)
                                            - np.asarray(y[i], float)).max()))
        if list(x[2]) != list(y[2]):
            worst = max(worst, 1.0)
    r.rule(worst == 0, "X1", f"pictures identical at {len(TIMES)} times",
           f"pictures differ (max abs diff {worst:.3g})")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("episode", nargs="?")
    ap.add_argument("--video-only", metavar="MP4")
    ap.add_argument("--same", nargs=2, metavar=("OLD", "NEW"))
    a = ap.parse_args()
    r = Report()
    if a.same:
        check_same(*a.same, r)
    elif a.video_only:
        check_video(Path(a.video_only), r)
    elif a.episode:
        path = Path(a.episode)
        c = check_source(path, r)
        if all(k in c for k in ("DURATION", "MUSIC", "LEVELS")):
            check_frames(path, r, c)
    else:
        ap.error("give an episode file, --video-only MP4 or --same OLD NEW")
    return r.summary()


if __name__ == "__main__":
    sys.exit(main())
