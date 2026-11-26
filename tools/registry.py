#!/usr/bin/env python3
"""Episode registry: a table made from the episode files themselves.

    python tools/registry.py          # markdown table + what to avoid next
    python tools/registry.py --json   # the same data as JSON

Paste the table into EPISODES.md after every delivery. The files are the
source of truth, so never type seeds, colours or line counts by hand.
"""
import colorsys
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check import SLUG, consts_of  # noqa: E402

ROOT = HERE.parent
BINS = [(15, "red"), (45, "orange"), (70, "yellow"), (165, "green"),
        (200, "cyan"), (255, "blue"), (300, "purple"), (345, "pink")]


def hue_name(rgb):
    h = colorsys.rgb_to_hsv(*(v / 255 for v in rgb))[0] * 360
    return next((name for top, name in BINS if h < top), "red")


def rows():
    out = []
    for p in sorted((ROOT / "episodes").glob("ep[0-9][0-9]_*.py")):
        m = SLUG.fullmatch(p.name)
        if not m:
            continue
        data = p.read_bytes()
        text = data.decode("utf-8")
        c = consts_of(text)
        acc = tuple(int(v) for v in c.get("ACCENT", (0, 0, 0)))
        mus = c.get("MUSIC", {})
        out.append({
            "n": int(m.group(1)), "file": p.name,
            "title": c.get("TITLE", "?"),
            "hue": hue_name(acc), "accent": "#%02x%02x%02x" % acc,
            "mood": mus.get("mode"), "seed": mus.get("seed"),
            "pulse": mus.get("pulse"),
            "lines": len(text.rstrip("\n").split("\n")),
            "sha1": hashlib.sha1(data).hexdigest()[:10]})
    return out


def table(rs):
    lines = ["| # | file | title | accent | music | lines | sha1 |",
             "|---|------|-------|--------|-------|-------|------|"]
    for r in rs:
        music = f"{r['mood']} / {r['seed']}"
        if r["pulse"]:
            music += f" / {r['pulse']} bpm"
        lines.append(f"| {r['n']} | {r['file']} | {r['title']} | "
                     f"{r['hue']} {r['accent']} | {music} | "
                     f"{r['lines']} | {r['sha1']} |")
    return "\n".join(lines)


def main():
    rs = rows()
    if "--json" in sys.argv:
        print(json.dumps(rs, indent=1))
        return
    if not rs:
        print("no episodes yet: next number 01")
        return
    print(table(rs))
    last = rs[-1]
    print()
    print(f"next number: {last['n'] + 1:02d}")
    print(f"last: {last['file']} ({last['hue']}, {last['mood']}): "
          "pick a different hue family or music mood")
    print("music seeds in use: " + ", ".join(str(r["seed"]) for r in rs))


if __name__ == "__main__":
    main()
