"""ep 21 - two ripples. Crest meets trough, water stays flat."""
import numpy as np

TITLE = "ASCII Ripples"
DURATION = 24.0
FPS = 30
ACCENT = (70, 235, 150)       # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 263, "mode": "bright"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

GAP = 1.0             # distance between the two sources, metres
LONG = 0.34           # ripple wavelength at the start, metres
SHORT = 0.15          # ripple wavelength at the end, metres
BEAT = 0.9            # each source taps the water this often, Hz
SCALE = 40.0          # columns per metre
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: higher water is brighter: deep green -> mint -> white

def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(4, 36, 24), (30, 150, 90), (110, 240, 170),
            (245, 255, 250)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: the grid and a few dust specks, fixed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(21)
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE,     # cells are 1:2
             bg=(rng.integers(0, rows, 80),
                 rng.integers(0, cols, 80),
                 rng.uniform(0, 6.3, 80),
                 rng.uniform(0.8, 2.6, 80)))


def wavelength(t):
    """the ripples get shorter, so more flat lines appear"""
    return LONG + (SHORT - LONG) * smooth((t - 1.0) / 21.0)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    lam = wavelength(t)
    # the view sways a little, so the picture never sits still
    x = S["x"] - 0.06 * np.sin(0.35 * t)
    y = S["y"] + 0.05 * np.sin(0.27 * t + 1.0)
    # two taps in the water, left and right of the middle
    d1 = np.hypot(x + GAP / 2, y)
    d2 = np.hypot(x - GAP / 2, y)
    k = 2 * np.pi / lam
    beat = 2 * np.pi * BEAT * t
    # a crest moves outward: phase = k * distance - beat * time
    w1 = np.cos(k * d1 - beat) / np.sqrt(d1 + 0.25)
    w2 = np.cos(k * d2 - beat) / np.sqrt(d2 + 0.25)
    # crest + crest doubles, crest + trough cancels
    height = (w1 + w2) / 2.0
    # the steady pattern: where the water always moves, or never
    steady = np.cos(k * (d1 - d2) / 2) ** 2
    reach = np.hypot(x / 1.5, y / 1.55)
    edge = 1 - smooth((reach - 0.62) / 0.34)
    crest = np.clip(height * 1.9, 0, 1) ** 1.3
    lum = np.maximum(crest, 0.22 * steady * edge) * edge
    # the two sources glow and pulse
    for sx in (-GAP / 2, GAP / 2):
        dd = np.hypot(x - sx, y)
        pulse = 0.7 + 0.3 * np.cos(beat)
        lum = np.maximum(lum, pulse * np.exp(-(dd / 0.045) ** 2))
    lum = np.clip(lum, 0, 1) * smooth(t / 1.2)
    rgb = palette(lum)

    # faint drifting spray fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.25 * tw ** 2
    sky = np.zeros((R, C, 3))
    dust = np.array([140, 230, 190])
    sky[r_, c_] = dust * (0.3 + 0.7 * tw[:, None])
    empty = lum < 0.1
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    # flat lines: path difference = half a wavelength, 1.5, 2.5 ...
    flat = 2 * int(GAP / lam + 0.5)
    hud = [f"wavelength {lam * 100:3.0f} cm",
           f"flat lines {flat}",
           f"crest speed {lam * BEAT * 100:3.0f} cm/s"]
    return lum, rgb, hud
