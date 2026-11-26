#!/usr/bin/env python3
"""Contact sheet of stills, made with the real engine at 720x1280.

    python tools/sheet.py episodes/ep06_x.py 2 8 20 [--code] [--out f.png]

Shows the art panel (--code: the whole frame). Default output is
out/sheet.png and it is overwritten every run: use --out to keep one.
Judge the look here, but judge geometry (edges, clipping) in a 1080x1920
render: the 720x1280 preview rounds the fonts differently.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import engine  # noqa: E402

argv = sys.argv[1:]
out = ROOT / "out" / "sheet.png"
if "--out" in argv:
    i = argv.index("--out")
    out = Path(argv[i + 1])
    del argv[i:i + 2]
full = "--code" in argv
args = [a for a in argv if not a.startswith("--")]
r = engine.Renderer(args[0], (720, 1280))
ims = []
for t in map(float, args[1:]):
    f = r.frame(t)
    ims.append(f if full else f[:r.L.art_h + 3])
out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(out), np.hstack(ims)[:, :, ::-1])
print("sheet", len(ims), "frames ->", out)
