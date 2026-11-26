"""ep 00 - template. Rings from one equation, copy me."""
import numpy as np

TITLE = "ASCII Rings"
DURATION = 24.0
FPS = 30
ACCENT = (90, 220, 255)       # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 99, "mode": "space"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

RINGS = 7.0          # rings across the picture
SPEED = 0.35         # how fast the rings travel
SCALE = 40.0         # columns per world unit
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: brightness -> glow colour

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(10, 40, 90), (40, 140, 230), (120, 220, 255),
            (255, 255, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: everything that never changes between frames

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE)    # cells are 1:2
    rng = np.random.default_rng(1)
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = smooth(t / 1.2)                      # the scene fades in
    # two sources drift round the middle and make ripples
    ax, ay = 0.35 * np.cos(0.4 * t), 0.35 * np.sin(0.4 * t)
    d1 = np.hypot(S["x"] - ax, S["y"] - ay)
    d2 = np.hypot(S["x"] + ax, S["y"] + ay)
    phase = 2 * np.pi * (RINGS * np.stack([d1, d2]) - SPEED * t)
    wave = 0.5 + 0.25 * np.cos(phase).sum(0)
    fade = np.exp(-1.6 * np.hypot(S["x"], S["y"]) ** 2)
    lum = np.clip(wave ** 3 * fade * 1.6, 0, 1) * k
    rgb = palette(lum)

    # twinkling background stars fill the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    star = np.array([170, 190, 255])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = lum < 0.12
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    hud = [f"rings {RINGS:.0f}",
           f"drift {np.degrees(0.4 * t) % 360:5.1f} deg",
           f"cells {int((lum > 0.5).sum()):,}"]
    return lum, rgb, hud
