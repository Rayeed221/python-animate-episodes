"""ep 36 - iron filings draw a magnet. Each one obeys the field."""
import numpy as np

TITLE = "ASCII Iron Filings"
DURATION = 24.0
FPS = 30
ACCENT = (90, 235, 160)       # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 491, "mode": "dark"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]
SPECIAL = "-/|\\NS"  # a filing at 4 angles, and the pole labels

FILINGS = 2600       # filings scattered on the paper
HALF = 0.32          # half the length of a bar magnet
THICK = 0.07         # half the thickness of a bar magnet
SOFT = 0.004         # keeps the field finite at a pole
TAP = 0.3            # when the paper is tapped
SCALE = 40.0         # columns per world unit
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep green -> mint -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(6, 36, 22), (30, 130, 80), (90, 235, 160),
            (235, 255, 242)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# where the magnets are: A moves left, B slides in, then turns

def magnets(t):
    come = smooth((t - 6.0) / 4.0)
    ax = -0.55 * come
    bx = 2.6 - 2.0 * come
    turn = np.pi * smooth((t - 14.0) / 3.5)   # B turns half round
    return ax, bx, turn


# the field: N poles push outwards, S poles pull in, 1/r^2 each

def field(x, y, t):
    ax, bx, turn = magnets(t)
    ux, uy = np.cos(turn), np.sin(turn)
    poles = [(ax + HALF, 0 * ax, 1), (ax - HALF, 0 * ax, -1),
             (bx + HALF * ux, HALF * uy, 1),
             (bx - HALF * ux, -HALF * uy, -1)]
    fx, fy = 0.0, 0.0
    for px, py, q in poles:
        dx, dy = x - px, y - py
        r3 = (dx * dx + dy * dy + SOFT) ** 1.5
        fx, fy = fx + q * dx / r3, fy + q * dy / r3
    return fx, fy


def strength(fx, fy):
    b = np.log10(np.hypot(fx, fy) + 1e-9)
    return np.clip((b + 1.0) / 2.8, 0.0, 1.0)


# setup: scatter the filings once, each at a random angle

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE)    # cells are 1:2
    rng = np.random.default_rng(36)
    inner = (i > 1) & (i < rows - 2) & (j > 1) & (j < cols - 2)
    cells = rng.choice(np.flatnonzero(inner), FILINGS, False)
    S["fr"], S["fc"] = np.unravel_index(cells, (rows, cols))
    S["fx"] = S["x"][S["fr"], S["fc"]]
    S["fy"] = S["y"][S["fr"], S["fc"]]
    S["a0"] = rng.uniform(0, np.pi, FILINGS)  # before the tap
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# draw one bar magnet: bright north half, darker south half

def bar(lum, spec, cx, cy, turn):
    ux, uy = np.cos(turn), np.sin(turn)
    dx, dy = S["x"] - cx, S["y"] - cy
    u = dx * ux + dy * uy                    # along the bar
    v = -dx * uy + dy * ux                   # across the bar
    body = (np.abs(u) < HALF + 0.03) & (np.abs(v) < THICK)
    lum = np.where(body, np.where(u > 0, 0.95, 0.72), lum)
    spec = np.where(body, -1, spec)
    for side, mark in ((1, 4), (-1, 5)):
        px = cx + side * (HALF + 0.08) * ux
        py = cy + side * (HALF + 0.08) * uy
        r = int(round(S["rows"] / 2 - py * SCALE / 2))
        c = int(round(S["cols"] / 2 + px * SCALE))
        if 0 <= r < S["rows"] and 0 <= c < S["cols"]:
            spec[r, c], lum[r, c] = mark, 1.0
    return lum, spec, body


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = smooth(t / 1.2)                      # the scene fades in
    fx, fy = S["fx"], S["fy"]
    w = strength(*field(fx, fy, t))
    # weak field, slow filing: far ones turn late and lag behind
    lag = 0.1 + 0.9 * (1 - w)
    bx, by = field(fx, fy, t - lag)
    want = np.arctan2(by, bx) % np.pi        # no head or tail
    turn = smooth((t - TAP - 1.6 * (1 - w)) / 0.7)
    d = (want - S["a0"] + np.pi / 2) % np.pi - np.pi / 2
    ang = np.degrees(S["a0"] + turn * d) % 180
    kind = np.digitize(ang, [30, 75, 105, 150]) % 4

    lum = np.zeros((R, C))
    spec = np.full((R, C), -1)
    lum[S["fr"], S["fc"]] = (0.08 + 0.9 * w ** 1.5) * k
    spec[S["fr"], S["fc"]] = kind
    ax, bxc, rot = magnets(t)
    lum, spec, body = bar(lum, spec, ax, 0.0, 0.0)
    lum, spec, body2 = bar(lum, spec, bxc, 0.0, rot)
    lum = lum * np.where(body | body2, k, 1.0)
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    sky[r_, c_] = np.array([120, 200, 160]) * (0.3 + 0.7 * tw)[
        :, None]
    empty = (lum < 0.12) & (spec < 0)
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    # field strength halfway between the two magnets
    mx = (ax + HALF + bxc - HALF * abs(np.cos(rot))) / 2
    mid = np.hypot(*field(np.array(mx), np.array(0.0), t))
    if t < 7.5:
        poles = "one bar magnet"
    elif rot < 0.3:
        poles = "N faces S: attract"
    elif rot > 2.8:
        poles = "N faces N: repel"
    else:
        poles = "turning magnet B"
    hud = [f"filings {FILINGS:,}", poles,
           f"field midway {min(mid, 99.9):5.1f}"]
    return lum, rgb, hud, spec
