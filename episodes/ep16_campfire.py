"""ep 16 - a campfire. Hot air rises, so flames point up."""
import numpy as np

TITLE = "ASCII Campfire"
DURATION = 24.0
FPS = 30
ACCENT = (255, 140, 40)       # status stripe and time stamp
GLOW = 0.75                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 172, "mode": "dark"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

HEIGHT = 1.2          # tallest flame, metres
WIDTH = 0.34          # half-width of the flames at the logs, m
RISE = 1.1            # hot gas rises this fast, m/s
IGNITE = 2.5          # seconds for the fire to flare up
SPARKS = 70           # glowing bits of wood carried up
SCALE = 56.0          # columns per metre
BASE = 50             # screen row of the fire bed
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: hotter is brighter: dull red -> orange -> white

def palette(lum):
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    cols = [(40, 6, 0), (170, 35, 5), (255, 140, 40),
            (255, 210, 100), (255, 248, 225)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def noise(sx, sy):
    """smooth noise that repeats, read between its pixels"""
    tex = S["tex"]
    h, w = tex.shape
    x0, y0 = np.floor(sx), np.floor(sy)
    fx, fy = sx - x0, sy - y0
    x0, y0 = x0.astype(int) % w, y0.astype(int) % h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    top = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    bot = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return top * (1 - fy) + bot * fy


# setup: the grid, a noise texture and the sparks, fixed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(16)
    # random numbers blurred in frequency space = smooth noise
    k = np.fft.fftfreq(128)
    blur = np.exp(-(k[:, None] ** 2 + k ** 2) / (2 * 0.035 ** 2))
    tex = np.fft.ifft2(np.fft.fft2(rng.normal(size=(128, 128)))
                       * blur).real
    tex = np.clip(0.5 + 0.2 * (tex - tex.mean()) / tex.std(), 0, 1)
    n = SPARKS
    S.update(cols=cols, rows=rows, tex=tex,
             x=(j - cols / 2) / SCALE,
             y=-(i - BASE) * 2 / SCALE,     # cells are 1:2
             spark=(rng.uniform(0, 3, n),      # first birth, s
                    rng.uniform(1.8, 3.2, n),  # life, s
                    rng.normal(0, 0.12, n),    # start x, m
                    rng.uniform(0.5, 1.0, n),  # rise speed, m/s
                    rng.uniform(0, 6.3, n)),   # wobble phase
             bg=(rng.integers(0, BASE - 6, 70),
                 rng.integers(0, cols, 70),
                 rng.uniform(0, 6.3, 70),
                 rng.uniform(0.8, 2.6, 70)))


def logs(x, y, t):
    """two crossed logs with embers glowing in their cracks"""
    out = np.zeros_like(x)
    for a in (0.28, -0.28):
        u = x * np.cos(a) + (y + 0.04) * np.sin(a)
        v = -x * np.sin(a) + (y + 0.04) * np.cos(a)
        wood = (np.abs(u) < 0.55) & (np.abs(v) < 0.055)
        ember = noise(u * 70 + 9, v * 70 + 0.8 * t)
        heat = np.exp(-(x / 0.35) ** 2)    # hottest under the fire
        b = 0.2 + 0.7 * heat * smooth((ember - 0.45) / 0.2)
        out = np.maximum(out, np.where(wood, b, 0))
    return out


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    x, y = S["x"], S["y"]
    grow = 0.35 + 0.65 * smooth(t / IGNITE)   # the fire flares up
    H = HEIGHT * grow * (1 + 0.07 * np.sin(1.3 * t)
                         + 0.04 * np.sin(3.1 * t + 1))
    # a soft breeze: the flames lean more the higher they go
    lean = 0.14 * np.sin(0.45 * t) + 0.05 * np.sin(1.1 * t)
    xs = x - lean * np.clip(y, 0, None)
    # slow side-to-side swirls make the flames wave
    w = noise(x * 50 + 70, (y - 0.8 * RISE * t) * 18)
    xs = xs + 0.3 * np.clip(y, 0, None) * (w - 0.5)

    # the pattern moves up at RISE: hot gas is lighter than air
    n1 = noise(xs * 60, (y - RISE * t) * 24)
    n2 = noise(xs * 85 + 50, (y - 1.5 * RISE * t) * 55 + 30)
    turb = 0.65 * n1 + 0.35 * n2
    h = np.clip(y / H, 0, 2)                 # 0 at logs, 1 at top
    width = WIDTH * np.clip(1 - h, 0.02, 1) * np.sqrt(grow)
    shape = np.exp(-(xs / width) ** 2) * smooth((y + 0.05) / 0.08)
    shape = shape * smooth((1.2 - h) / 0.6)    # nothing above H
    # rising gas cools: tongues break off and fade near the top
    fuel = (2 * turb) ** 3 * (1.4 - h)
    heat = np.clip(shape * fuel - 0.2, 0, None)
    lum = 1 - np.exp(-1.7 * heat)

    # the logs, and the ground lit by the fire
    lum = np.maximum(lum, logs(x, y, t) * (0.6 + 0.4 * grow))
    floor = (y < -0.1) & (y > -0.3)
    glow = np.exp(-(x / 0.5) ** 2 + (y + 0.1) / 0.08)
    lum = np.maximum(lum, 0.3 * grow * floor * glow)

    # sparks: born at the fire, carried up, cooling as they go
    t0, life, sx0, up, ph = S["spark"]
    sparks = 0
    for lag, dim in ((0.0, 1.0), (0.06, 0.55), (0.12, 0.3)):
        age = (t - t0) % life - lag
        sx = sx0 + 0.06 * np.sin(3 * age + ph) + lean * 0.5 * age
        sy = 0.15 + up * age
        b = (1 - age / life) ** 1.5 * smooth(age / 0.25) * dim
        b = b * smooth((t - 0.5) / 1.5) * (age > 0)
        col = np.round(C / 2 + sx * SCALE).astype(int)
        row = np.round(BASE - sy * SCALE / 2).astype(int)
        ok = (col > 0) & (col < C - 1) & (row > 0) & (row < R - 1)
        np.maximum.at(lum, (row[ok], col[ok]), b[ok])
        if lag == 0:
            sparks = int((ok & (b > 0.15)).sum())

    lum = np.clip(lum * (0.95 + 0.05 * np.sin(7.3 * t)), 0, 1)
    lum = lum * (0.5 + 0.5 * smooth(t / 1.2))     # fade in
    rgb = palette(lum)

    # faint drifting ash fills the dark sky
    r_, c_, ph2, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph2)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.25 * tw ** 2
    sky = np.zeros((R, C, 3))
    ash = np.array([200, 120, 70])
    sky[r_, c_] = ash * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.1) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], sky, rgb)

    hud = [f"flames {H:.2f} m tall",
           f"sparks {sparks:2d} in the air",
           f"breeze lean {np.degrees(np.arctan(lean)):+3.0f} deg"]
    return lum, rgb, hud
