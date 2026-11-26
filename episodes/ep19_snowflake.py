"""ep 19 - a snowflake. Six arms, because ice is a hexagon."""
import numpy as np

TITLE = "ASCII Snowflake"
DURATION = 24.0
FPS = 30
ACCENT = (120, 220, 255)      # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 211, "mode": "minor"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

REACH = 1.15      # full length of an arm, world units
GROW = 17.0       # seconds for the arm to reach full length
SPIN = 0.10       # the flake turns slowly (rad/s)
SCALE = 46.0      # columns per world unit
FLAKES = 70       # loose snow falling past
SIDES = 7         # side branches on each arm
S = {}            # scene data, built once in setup()

SIXTY = np.pi / 3
DIR = (0.5, np.sqrt(3) / 2)    # a branch leaves the arm at 60 deg


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep ice blue -> cyan -> white

def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(6, 30, 70), (50, 150, 225), (120, 220, 255),
            (245, 252, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def seg(px, py, a, b):
    """distance from every point to the segment a -> b"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    h = ((px - a[0]) * dx + (py - a[1]) * dy) / (dx * dx + dy * dy
                                                 + 1e-9)
    h = np.clip(h, 0, 1)
    return np.hypot(px - a[0] - h * dx, py - a[1] - h * dy)


# setup: the grid and the loose snow, fixed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(19)
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE,      # cells are 1:2
             snow=(rng.uniform(-1.3, 1.3, FLAKES),
                   rng.uniform(0, 2.6, FLAKES),
                   rng.uniform(0.05, 0.16, FLAKES),
                   rng.uniform(0, 6.3, FLAKES)),
             bg=(rng.integers(0, rows, 80),
                 rng.integers(0, cols, 80),
                 rng.uniform(0, 6.3, 80),
                 rng.uniform(0.8, 2.6, 80)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = smooth(t / 1.2)                      # the scene fades in
    tip = 0.3 + (REACH - 0.3) * smooth(t / GROW)   # arm length now
    # fold the plane into one 30 degree slice: six arms for the
    # price of one, and mirror images keep the arms identical
    r = np.hypot(S["x"], S["y"]) * (1 + 0.03 * np.sin(0.4 * t))
    th = np.arctan2(S["y"], S["x"]) - SPIN * t   # turns counter-cw
    a = np.mod(th, SIXTY)
    f1 = np.minimum(a, SIXTY - a)            # angle from the arm
    f2 = SIXTY - f1                          # the neighbour's side
    u1, w1 = r * np.cos(f1), r * np.sin(f1)
    u2, w2 = r * np.cos(f2), r * np.sin(f2)

    def dist(p, q):
        return np.minimum(seg(u1, w1, p, q), seg(u2, w2, p, q))

    # the main arm, a little thinner toward the tip
    d_arm = dist((0.0, 0.0), (tip, 0.0))
    lum = np.exp(-(d_arm / (0.026 - 0.008 * r / REACH)) ** 2)
    d_side = np.full_like(r, 9.0)
    d_twig = np.full_like(r, 9.0)
    n_seen = 0
    for n in range(SIDES):
        # a side branch grows once the tip has passed its root
        ub = 0.2 + 0.125 * n
        top = 0.34 - 0.2 * n / (SIDES - 1)   # shorter at the tip
        ell = min(top, 0.8 * ub) * smooth((tip - ub) / 0.35)
        if ell < 0.03:
            continue
        n_seen += 1
        root = (ub, 0.0)
        end = (ub + DIR[0] * ell, DIR[1] * ell)
        d_side = np.minimum(d_side, dist(root, end))
        for fr in (0.42, 0.74):              # small twigs
            b = (ub + DIR[0] * ell * fr, DIR[1] * ell * fr)
            tl = 0.36 * ell * (1.1 - fr)
            d_twig = np.minimum(d_twig, dist(b, (b[0] + tl, b[1])))
            d_twig = np.minimum(d_twig, dist(
                b, (b[0] - DIR[0] * tl, b[1] + DIR[1] * tl)))
    lum = np.maximum(lum, 0.85 * np.exp(-(d_side / 0.02) ** 2))
    lum = np.maximum(lum, 0.65 * np.exp(-(d_twig / 0.016) ** 2))

    # a glint runs outward along the arms, like light on ice
    glint = 0.8 + 0.2 * np.sin(14 * r - 3 * t)
    lum = np.clip(1.5 * lum, 0, 1) * glint
    # the hub: two hexagons, the first six water molecules' shape
    hexr = r * np.cos(SIXTY / 2 - f1)
    ring = np.exp(-((hexr - 0.15) / 0.014) ** 2)
    core = 0.3 * (hexr < 0.11) * (0.6 + 0.4 * np.cos(30 * hexr))
    lum = np.maximum(lum, np.maximum(0.8 * ring, core))

    # loose snow falls down and sways
    sx, sy, sv, sp = S["snow"]
    py = 1.3 - (sy + sv * t) % 2.6
    px = sx + 0.07 * np.sin(1.1 * t + sp)
    col = np.round(C / 2 + px * SCALE).astype(int)
    row = np.round(R / 2 - py * SCALE / 2).astype(int)
    ok = (col > 0) & (col < C - 1) & (row > 0) & (row < R - 1)
    lum[row[ok], col[ok]] = np.maximum(lum[row[ok], col[ok]], 0.42)

    lum = np.clip(lum, 0, 1) * (0.5 + 0.5 * k)
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fq = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fq + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.25 * tw ** 2
    sky = np.zeros((R, C, 3))
    dust = np.array([170, 220, 255])
    sky[r_, c_] = dust * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.1) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], sky, rgb)

    hud = [f"growth {100 * (tip - 0.3) / (REACH - 0.3):3.0f} %",
           f"branches {6 * n_seen} + twigs {24 * n_seen}",
           "six arms, 60 deg apart"]
    return lum, rgb, hud
