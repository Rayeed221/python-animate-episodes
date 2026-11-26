"""ep 09 - circles draw a star. More circles, sharper tips."""
import numpy as np

TITLE = "ASCII Epicycles"
DURATION = 24.0
FPS = 30
ACCENT = (255, 220, 60)       # status stripe and time stamp
GLOW = 0.85                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 72, "mode": "bright"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

POINTS = 5            # tips of the star
INNER = 0.42          # inner corner radius, share of the tips
SAMPLES = 1024        # points along the outline before the FFT
MOST = 41             # circles at the end
FEWEST = 3            # circles at the start
GROW = (1.0, 17.0)    # seconds over which circles are added
LAP = 6.0             # seconds for the pen to go round once
TRAIL = 0.92          # how much of a lap the ink stays visible
SIZE = 36.0           # star tip radius, in letter widths
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: shade -> amber, gold, white-hot pen

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(40, 28, 0), (190, 140, 20), (255, 220, 60),
            (255, 250, 225)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def star(n):
    """n evenly spaced points on a star outline, anticlockwise"""
    k = np.arange(2 * POINTS + 1)
    r = np.where(k % 2 == 0, 1.0, INNER)
    a = np.pi / 2 + k * np.pi / POINTS
    v = r * np.exp(1j * a)                     # the corners
    seg = np.abs(np.diff(v))
    at = np.concatenate([[0], np.cumsum(seg)])
    s = np.linspace(0, at[-1], n, endpoint=False)
    return (np.interp(s, at, v.real)
            + 1j * np.interp(s, at, v.imag))


def count(t):
    """how many circles are spinning at time t (grows smoothly)"""
    g = smooth((t - GROW[0]) / (GROW[1] - GROW[0]))
    return FEWEST * (MOST / FEWEST) ** g


def weights(n):
    """circle r is fully on once n passes r + 1"""
    return np.clip(n - np.arange(MOST), 0, 1)


def splat(lum, z, v):
    """light the letters under the points z with brightness v"""
    R, C = lum.shape
    col = np.round(C / 2 + z.real).astype(int)
    row = np.round(R / 2 - z.imag / 2).astype(int)   # cells 1:2
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    v = np.broadcast_to(v, z.shape)
    np.maximum.at(lum, (row[ok], col[ok]), v[ok])


# setup: the star becomes a list of circles, biggest first

def setup(cols, rows):
    c = np.fft.fft(star(SAMPLES)) / SAMPLES
    f = np.fft.fftfreq(SAMPLES, 1 / SAMPLES)   # whole turns
    order = np.argsort(-np.abs(c))
    order = order[f[order] != 0][:MOST]   # drop the still centre
    rng = np.random.default_rng(72)
    S.update(cols=cols, rows=rows, freq=f[order],
             coef=c[order] * SIZE,
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


def arms(t, n):
    """each circle's arm at time t, one complex number each"""
    spin = np.exp(2j * np.pi * S["freq"] * t / LAP)
    return S["coef"] * spin * weights(n)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    lum = np.zeros((R, C))
    zoom = 1 + 0.04 * np.sin(0.5 * t)           # slow breathing
    n = count(t)

    # the ink: where the pen was over the last lap
    past = t - np.linspace(0, TRAIL * LAP, 1400)
    past = past[past >= 0]
    spin = np.exp(2j * np.pi * np.outer(past, S["freq"]) / LAP)
    w = np.clip(count(past)[:, None] - np.arange(MOST), 0, 1)
    pen = (S["coef"] * spin * w).sum(1) * zoom
    age = np.clip((t - past) / (TRAIL * LAP), 0, 1)
    splat(lum, pen, 0.35 + 0.6 * (1 - age) ** 0.8)

    # the circles: each one rides on the rim of the one before
    a = arms(t, n) * zoom
    tips = np.concatenate([[0], np.cumsum(a)])
    for k in range(MOST):
        rad = abs(a[k])
        if rad < 0.6:
            continue
        ring = np.exp(1j * np.linspace(0, 2 * np.pi,
                                       int(8 * rad) + 12))
        splat(lum, tips[k] + rad * ring, 0.22)
        arm = tips[k] + a[k] * np.linspace(0, 1, int(2 * rad) + 2)
        splat(lum, arm, 0.62)
    # the pen itself, white hot
    nib = tips[-1] + 0.8 * np.exp(1j * np.linspace(0, 6.3, 9))
    splat(lum, nib, 0.85)
    splat(lum, tips[-1:], 1.0)

    lum = lum * smooth(t / 1.2)                # the scene fades in
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    dust = np.zeros((R, C, 3))
    gold = np.array([255, 230, 150])
    dust[r_, c_] = gold * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.12) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], dust, rgb)

    lap = int(t // LAP) + 1
    turn = (360 * t / LAP) % 360
    top = int(abs(S["freq"][:int(n)]).max())
    hud = [f"circles {int(n):2d} of {MOST}",
           f"lap {lap}, pen at {turn:5.1f} deg",
           f"fastest {top} turns per lap"]
    return lum, rgb, hud
