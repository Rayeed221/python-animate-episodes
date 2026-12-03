#!/usr/bin/env python3
"""One command from episode file to delivery set. Uploads nothing.

    python tools/produce.py episodes/ep38_x.py            # full run
    python tools/produce.py episodes/ep38_x.py --tag v2   # a revision
    python tools/produce.py episodes/ep38_x.py --preview  # 3 s, 720x1280

Steps: 1 gates on source + frames (stops on FAIL) -> 2 render ->
3 gates on the video -> 4 QA pack (two contact sheets) + thumbnail ->
5 prints the files to deliver.

The renderer follows the episode's style (BIBLE 2): STYLE = "scene"
uses tools/ascii_scene.py (Series 2), anything else engine.py.
"""
import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import engine  # noqa: E402
from check import consts_of, style_of  # noqa: E402

ART_TIMES = [0.5, 1.5, 3, 6, 10, 15, 20, 23.5]     # the QA contact sheet
CODE_TIMES = [1.0, 12.0, 22.0]                     # start, middle, end


def run(cmd, label):
    print(f"\n== {label}", flush=True)
    return subprocess.run([str(c) for c in cmd]).returncode


def grid(images, cols, gap=6):
    rows = [images[i:i + cols] for i in range(0, len(images), cols)]
    w = max(sum(im.width for im in r) + gap * (len(r) - 1) for r in rows)
    h = sum(max(im.height for im in r) for r in rows) + gap * (len(rows) - 1)
    out = Image.new("RGB", (w, h), (30, 30, 40))
    y = 0
    for r in rows:
        x = 0
        for im in r:
            out.paste(im, (x, y))
            x += im.width + gap
        y += max(im.height for im in r) + gap
    return out


def small(frame, scale, label):
    im = Image.fromarray(frame)
    im = im.resize((int(im.width * scale), int(im.height * scale)))
    ImageDraw.Draw(im).text((6, 4), label, fill=(255, 255, 0))
    return im


def cover_score(res, scene):
    """best thumbnail: a lot of picture, but not a blob, and colourful"""
    lum, rgb = np.asarray(res[0], float), np.asarray(res[1], float)
    if scene:                     # full scenes: bright, colourful, varied
        sat = (rgb.max(-1) - rgb.min(-1)).mean() / 255
        return rgb.mean() / 255 + sat + 0.5 * rgb.std() / 255
    fg = lum > 0.5
    if not fg.any():
        return 0.0
    sat = (rgb.max(-1) - rgb.min(-1))[fg].mean() / 255
    return min(fg.mean(), 0.22) + 0.3 * sat


def renderer(ep_path, scene):
    if scene:
        from ascii_scene import AsciiSceneRenderer
        r = AsciiSceneRenderer(str(ep_path), (1080, 1920))
        return r, r.L.art_h, r.L.code_y
    r = engine.Renderer(str(ep_path), (1080, 1920))
    return r, r.L.art_h, r.L.code_y


def qa_pack(ep_path, qa_dir, thumb, scene):
    r, art_h, code_y = renderer(ep_path, scene)
    qa_dir.mkdir(parents=True, exist_ok=True)
    art = [small(r.frame(t)[:art_h], 0.33, f"{t}s") for t in ART_TIMES]
    grid(art, 4).save(qa_dir / "montage_art.png")
    code = [small(r.frame(t)[code_y:], 0.42, f"{t}s") for t in CODE_TIMES]
    grid(code, 3).save(qa_dir / "montage_code.png")
    times = np.arange(4, 22.01, 0.5)
    best = max(times, key=lambda t: cover_score(r.ep.frame(float(t)), scene))
    Image.fromarray(r.frame(float(best))).save(thumb)
    return best


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("episode")
    ap.add_argument("--tag", default="", help="revision tag, e.g. v2")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    ep = Path(a.episode).resolve()
    m = re.fullmatch(r"ep(\d\d)_([a-z0-9]+)\.py", ep.name)
    if ep.name.startswith("_template"):
        nn, slug = "00", "template"
    elif m:
        nn, slug = m.groups()
    else:
        sys.exit(f"{ep.name}: name it epNN_slug.py")
    scene = style_of(consts_of(ep.read_text(encoding="utf-8"))) == "scene"
    draw = ROOT / ("tools/ascii_scene.py" if scene else "engine.py")
    tag = f"_{a.tag}" if a.tag else ""
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    mp4 = out / f"ep{nn}_ascii_{slug}{tag}.mp4"
    py = sys.executable

    if run([py, ROOT / "tools/check.py", ep], "1/5 gates: source + frames"):
        sys.exit("STOP: fix the FAIL lines above, then run again")
    if a.preview:
        prev = out / "preview.mp4"
        run([py, draw, ep, "--out", prev, "--size", "720x1280",
             "--seconds", "3", "--no-audio"], "preview render")
        print(f"\npreview: {prev}")
        return
    if run([py, draw, ep, "--out", mp4], "2/5 render"):
        sys.exit("STOP: render failed")
    if run([py, ROOT / "tools/check.py", "--video-only", mp4],
           "3/5 gates: video"):
        sys.exit("STOP: fix the FAIL lines above, then run again")

    print("\n== 4/5 QA pack + thumbnail", flush=True)
    qa = out / f"ep{nn}_qa{tag}"
    thumb = out / f"ep{nn}_thumb{tag}.png"
    best = qa_pack(ep, qa, thumb, scene)
    code = out / f"ep{nn}_{slug}{tag}.py"      # a revision never overwrites
    code.write_bytes(ep.read_bytes())

    print("\n== 5/5 deliver")
    print("SendUserFile:")
    for f in (mp4, code, thumb):
        print(f"  {f}")
    print("QA reviewer looks at:")
    for f in (qa / "montage_art.png", qa / "montage_code.png"):
        print(f"  {f}")
    print(f"thumbnail frame: t = {best:.1f} s")
    print(f"source sha1: {hashlib.sha1(ep.read_bytes()).hexdigest()[:10]}")
    print("then: archive (AGENTS.md 6): save the episode to the Project, "
          "run tools/registry.py, update EPISODES.md")


if __name__ == "__main__":
    main()
