"""ep 26 - the northern lights. The green is glowing oxygen."""
import numpy as np

TITLE = "ASCII Aurora"
DURATION = 24.0
FPS = 30
ACCENT = (50, 235, 210)       # status stripe and time stamp
GLOW = 0.9                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 343, "mode": "space"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

SCALE = 40.0         # columns per world unit
SAMPLES = 900        # points along each curtain
FALL = 0.32          # how fast the glow fades above the lower edge
EDGE = 0.05          # how sharp the lower edge is
GAIN = 1.5           # overall brightness of the light
# each curtain: height, fold size, fold count, fold speed, start
CURTAINS = [(-0.25, 0.30, 2.1, 0.45, -2.0),
            (0.15, 0.22, 3.0, -0.35, 1.2),
            (-0.55, 0.18, 4.2, 0.6, 3.5)]
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: night teal -> oxygen green -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(4, 30, 34), (20, 150, 120), (50, 235, 210),
            (230, 255, 250)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def activity(t):
    """how hard the solar wind is pushing: calm, a surge, calm"""
    rise = 0.6 + 0.4 * smooth((t - 0.3) / 2.2)
    return rise + 0.4 * np.exp(-((t - 12.5) / 3.0) ** 2)


def ridge(x):
    """the mountains on the horizon, as a height for each x"""
    return (-1.12 + 0.30 * np.exp(-((x + 0.75) / 0.38) ** 2)
            + 0.42 * np.exp(-((x - 0.55) / 0.32) ** 2)
            + 0.03 * np.sin(17 * x) + 0.02 * np.sin(31 * x + 1))


# setup: the sky grid and the stars

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE,    # cells are 1:2
             yrow=-(np.arange(rows) - rows / 2) * 2 / SCALE,
             s=np.linspace(-2.4, 2.4, SAMPLES))
    rng = np.random.default_rng(26)
    S["bg"] = (rng.integers(0, rows, 110),
               rng.integers(0, cols, 110),
               rng.uniform(0, 6.3, 110),
               rng.uniform(0.8, 2.6, 110))


# one curtain: a sheet of light hanging along the magnetic field

def curtain(acc, t, k, pan, act):
    y0, fold, n, speed, start = CURTAINS[k]
    on = smooth((t - start) / 1.5) * act
    if on <= 0:
        return 0
    s = S["s"]
    ph = 1.7 * k
    # the sheet folds back and forth, and the folds travel along
    x = s + fold * np.sin(n * s + speed * t + ph) + pan
    base = (y0 + 0.2 * np.sin(1.3 * s - 0.5 * t + ph)
            - 0.10 * s * s - 0.25 * (act - 1))
    # thin bright rays drift along the curtain
    ray = (0.5 + 0.5 * np.sin(23 * s - 1.4 * t + ph)) ** 3
    ray = 0.35 + 0.45 * ray + 0.2 * np.sin(41 * s + 0.9 * t) ** 2
    h = S["yrow"][None, :] - base[:, None]
    glow = np.where(h >= 0, np.exp(-h / FALL)
                    + 0.06 * np.exp(-h / 1.1),
                    np.exp(-(h / EDGE) ** 2))
    j = np.round(x * SCALE + S["cols"] / 2).astype(int)
    ok = (j >= 0) & (j < S["cols"])
    w = ray * on * SCALE * (s[1] - s[0])     # light per column
    np.add.at(acc.T, j[ok], glow[ok] * w[ok, None])
    return 1


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    act = activity(t)
    pan = 0.07 * np.sin(0.22 * t)            # slow camera sway
    acc = np.zeros((R, C))
    shown = sum(curtain(acc, t, k, pan, act) for k in range(3))
    lum = 1 - np.exp(-GAIN * acc)
    lum = lum * (0.6 + 0.4 * smooth(t / 1.2))
    lum = lum * (1 - 0.6 * smooth((abs(S["x"]) - 1.1) / 0.4))
    rgb = palette(lum)

    # mountains hide the light; their tops catch a little of it
    top = ridge(S["x"] - 0.4 * pan)
    land = S["y"] < top
    rim = land & (S["y"] > top - 0.05)
    snow = 0.13 + 0.07 * np.sin(9 * S["x"] + 5 * S["y"]) ** 2
    snow = snow * np.exp(-(top - S["y"]) / 0.2)
    lum = np.where(land, snow * act, lum)
    lum = np.where(rim, 0.3 * act, lum)
    rgb = np.where(land[..., None], palette(lum) * 0.6, rgb)

    # twinkling stars fill the empty sky
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3))
    star = np.array([190, 235, 230])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = (lum < 0.1) & ~land
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    # a harder push drives the electrons deeper: lower edge drops
    edge = 120 - 18 * act
    hud = [f"lower edge {edge:4.0f} km",
           "green 557.7 nm = oxygen",
           f"curtains {shown}  power {int(70 * act):3d} %"]
    return lum, rgb, hud
