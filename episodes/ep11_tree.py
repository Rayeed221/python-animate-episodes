"""ep 11 - a tree from one rule. Every branch splits in two."""
import numpy as np

TITLE = "ASCII Fractal Tree"
DURATION = 24.0
FPS = 30
ACCENT = (120, 235, 110)      # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 97, "mode": "minor"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

DEPTH = 10            # levels of splitting: 512 tips at the top
TRUNK = 25.0          # trunk length, in letter widths
RATIO = 0.72          # each child is this much shorter
SPLIT = 0.50          # children turn this far left and right (rad)
JITTER = 0.14         # a little randomness so it looks alive
GROW = 0.75           # seconds for one level to grow
LEAF_T = 7.6          # leaves open after the last level
SWAY = 0.10           # how far the wind bends the tips (rad)
FALLING = 36          # leaves that come loose and drift away
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: shade -> forest green, leaf green, white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(5, 35, 15), (35, 140, 55), (120, 235, 110),
            (240, 255, 225)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def splat(acc, x, y, v):
    """add brightness v to the letters under the points x, y"""
    R, C = acc.shape
    col = np.round(C / 2 + x).astype(int)
    row = np.round(S["ground"] - y / 2).astype(int)   # cells 1:2
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    v = np.broadcast_to(v, col.shape)[ok]
    np.add.at(acc, (row[ok], col[ok]), v)


# setup: the rule's turns and lengths, fixed once

def setup(cols, rows):
    rng = np.random.default_rng(97)
    turn, size = [], []
    for d in range(DEPTH):
        n = 2 ** d
        side = np.where(np.arange(n) % 2, -1.0, 1.0) * (d > 0)
        wiggle = rng.uniform(-1, 1, n) * JITTER * d / 9
        turn.append(side * SPLIT + wiggle)
        size.append(TRUNK * RATIO ** d * rng.uniform(0.9, 1.1, n))
    fall = rng.choice(2 ** (DEPTH - 1), FALLING, replace=False)
    S.update(cols=cols, rows=rows, ground=rows - 3, turn=turn,
             size=size, fall=fall,
             drop=np.sort(rng.uniform(11, 22, FALLING)),
             wob=rng.uniform(0, 6.3, FALLING),
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


def tree(t):
    """every branch as (start x, start y, end x, end y, growth)"""
    wind = 0.5 + 0.5 * np.sin(0.9 * t)
    ang, out = np.array([np.pi / 2]), []         # trunk points up
    x, y = np.zeros(1), np.zeros(1)
    for d in range(DEPTH):
        bend = SWAY * (d + 1) / DEPTH * wind     # tips bend most
        bend = bend * (1 + 0.3 * np.sin(0.9 * t - 0.5 * d))
        a = np.repeat(ang, 2)[:2 ** d] + S["turn"][d] - bend
        x0, y0 = np.repeat(x, 2)[:2 ** d], np.repeat(y, 2)[:2 ** d]
        g = smooth((t - d * GROW + 0.45) / GROW)
        x1 = x0 + g * S["size"][d] * np.cos(a)
        y1 = y0 + g * S["size"][d] * np.sin(a)
        out.append((x0, y0, x1, y1, g))
        ang, x, y = a, x1, y1
    return out


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    acc = np.zeros((R, C))
    parts = tree(t)
    for d, (x0, y0, x1, y1, g) in enumerate(parts):
        if g <= 0:
            break
        u = np.linspace(0, 1, int(S["size"][d].max() * 1.3) + 3)
        px = (x0 + u[:, None] * (x1 - x0)).ravel()
        py = (y0 + u[:, None] * (y1 - y0)).ravel()
        w = 0.55 - 0.045 * d
        for dx in ([-1, 0, 1] if d == 0 else [-.5, .5] if d < 3
                   else [0]):
            splat(acc, px + dx, py, w)
        if g < 1:                                 # the growing tip
            splat(acc, x1, y1, 1.5 * (1 - g) + 0.4)

    # leaves open at the 512 tips and shimmer in the wind
    x1, y1 = parts[-1][2], parts[-1][3]
    bloom = smooth((t - LEAF_T) / 2.5)
    leaf = bloom * (0.8 + 0.2 * np.sin(2 * t + 7 * x1))
    for dx, dy, k in ((0, 0, 0.9), (1, 0, .2), (-1, 0, .2)):
        splat(acc, x1 + dx, y1 + dy, k * leaf)

    # some leaves come loose: the wind carries them right
    for n, (i, t0) in enumerate(zip(S["fall"], S["drop"])):
        age = t - t0
        if age <= 0:
            continue
        lx, ly = tree(t0)[-1][2][i], tree(t0)[-1][3][i]
        fx = lx + 4.0 * age + 1.6 * np.sin(2.2 * age + S["wob"][n])
        fy = ly - 5.5 * age
        if fy > 0:
            splat(acc, np.array([fx]), np.array([fy]), 1.2)

    lum = 1 - np.exp(-1.6 * acc)                 # soft tone map
    gnd = np.abs(np.arange(C) - C / 2) < 34      # the ground
    g_row = S["ground"] + 1
    lum[g_row, gnd] = np.maximum(lum[g_row, gnd], 0.3)
    lum = lum * smooth(t / 1.2)                # the scene fades in
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    dust = np.zeros((R, C, 3))
    pale = np.array([170, 240, 170])
    dust[r_, c_] = pale * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.12) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], dust, rgb)

    level = int(np.clip((t + 0.45) / GROW, 1, DEPTH))
    hud = ["rule: split in two",
           f"depth {level:2d} of {DEPTH}",
           f"branches {2 ** level - 1:5,d}"]
    return lum, rgb, hud
