"""ep 22 - a sunflower. Each seed turns 137.5 degrees."""
import numpy as np

TITLE = "ASCII Sunflower"
DURATION = 24.0
FPS = 30
ACCENT = (255, 205, 60)       # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 281, "mode": "minor"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

GOLDEN = np.pi * (3 - np.sqrt(5))   # 137.5 degrees (radians)
SEEDS = 700           # seeds in the full flower
START = 130           # seeds already there at t = 0
GROW = 14.0           # seconds until the last seed is in
STEP = 2.05           # seed n sits at STEP * sqrt(n), in columns
SPIN = 0.12           # the whole flower turns this fast, rad/s
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep amber -> gold -> pale yellow -> white

def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(40, 26, 2), (200, 130, 14), (255, 215, 90),
            (255, 252, 232)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: seed positions and a few dust specks, fixed once

def setup(cols, rows):
    n = np.arange(SEEDS)
    rng = np.random.default_rng(22)
    S.update(cols=cols, rows=rows, n=n,
             rad=STEP * np.sqrt(n + 0.5),     # equal area per seed
             ang=n * GOLDEN,                  # turn 137.5 each
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


def seeds_in(t):
    """how many seeds have been born by time t"""
    return START + (SEEDS - START) * smooth(t / GROW)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    n = S["n"]
    born = seeds_in(t)
    age = born - n
    live = age > 0
    pop = smooth(age / 30.0)          # a new seed swells in
    zoom = 1 + 0.02 * np.sin(0.4 * t)
    th = S["ang"] + SPIN * t
    px = C / 2 + S["rad"] * np.cos(th) * zoom
    py = R / 2 - S["rad"] * np.sin(th) * zoom / 2   # cells 1:2
    # all arms of one spiral family glow in turn: 21, then 34
    arms = 21 if t < 13.0 else 34
    w = smooth((t - 4.0) / 1.5) * (1 - smooth((t - 21.5) / 1.5))
    sweep = np.cos(np.pi * n / arms - 3.0 * t) ** 2
    edge = S["rad"] / (STEP * np.sqrt(SEEDS))
    glow = 1 - w + w * (0.15 + 1.5 * sweep)
    a = pop * (0.55 + 0.2 * edge) * glow
    a = np.where(live, a, 0.0)
    lum = np.zeros((R, C))
    ci0 = np.round(px).astype(int)
    ri0 = np.round(py).astype(int)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            ci = ci0 + dj
            ri = ri0 + di
            ok = (ci >= 0) & (ci < C) & (ri >= 0) & (ri < R)
            ex = ci - px
            ey = (ri - py) * 2
            w = np.exp(-(ex ** 2 + ey ** 2) / 1.7) * a
            np.add.at(lum, (ri[ok], ci[ok]), w[ok])
    lum = np.clip(lum, 0, 1) ** 0.9 * smooth(t / 1.2)
    rgb = palette(lum)

    # faint drifting pollen fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.25 * tw ** 2
    sky = np.zeros((R, C, 3))
    dust = np.array([230, 190, 90])
    sky[r_, c_] = dust * (0.3 + 0.7 * tw[:, None])
    empty = lum < 0.1
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    hud = [f"seeds {int(born):3d}",
           f"turn {np.degrees(GOLDEN):5.1f} deg each",
           f"spirals {arms}" if t > 5 else "spirals ?"]
    return lum, rgb, hud
