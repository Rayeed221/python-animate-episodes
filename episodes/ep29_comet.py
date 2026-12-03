"""ep 29 - a comet swings past the Sun. Its tail points away."""
import numpy as np

TITLE = "ASCII Comet"
DURATION = 24.0
FPS = 30
ACCENT = (110, 240, 130)      # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 389, "mode": "space"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

ECC = 0.8            # orbit shape: 0 circle .. 1 open
SEMI = 0.9           # half the long axis of the orbit
PERI = 12.0          # second when the comet is closest
SWEEP = 0.0642       # mean motion, radians per second
SUN = (-0.25, 0.05)  # where the Sun sits
AU = 1.667           # astronomical units per world unit
LIFE = 3.0           # seconds a grain of tail stays visible
ION = 1.00           # ion tail length at the reference distance
DUST = 0.85          # dust tail length at the reference distance
DRAG = 0.9           # how much the dust falls behind the orbit
REF = 0.25           # reference distance for tail length
SCALE = 60.0         # columns per world unit
GAIN = 1.0           # how bright piled-up tail looks
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep green -> comet green -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(4, 30, 14), (40, 150, 70), (110, 240, 130),
            (235, 255, 235)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def orbit(tt):
    """Kepler's equation: where the comet is at times tt"""
    m = SWEEP * (np.asarray(tt, float) - PERI)
    e = m + ECC * np.sin(m)
    for _ in range(12):                      # Newton steps
        e = e - (e - ECC * np.sin(e) - m) / (1 - ECC * np.cos(e))
    x = SEMI * (np.cos(e) - ECC)
    y = SEMI * np.sqrt(1 - ECC ** 2) * np.sin(e)
    return SUN[0] - x, SUN[1] - y        # perihelion on the left


def away(px, py):
    """distance from the Sun and the unit vector pointing away"""
    dx, dy = px - SUN[0], py - SUN[1]
    r = np.hypot(dx, dy)
    return r, dx / r, dy / r


# setup: every grain gets a birth time, a size and a little spread

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE)    # cells are 1:2
    rng = np.random.default_rng(29)
    n = 40000
    born = np.sort(rng.uniform(-LIFE, DURATION, n))
    kind = rng.uniform(0, 1, n) < 0.35       # True = ion grain
    beta = rng.uniform(0.25, 1.0, n)     # sunlight push / gravity
    bx, by = orbit(born)
    r, ux, uy = away(bx, by)
    S.update(born=born, kind=kind, beta=beta, r=r, ux=ux, uy=uy,
             wob=rng.normal(0, 1, (n, 2)))
    path = orbit(np.linspace(-30, 54, 900))
    S["path"] = path
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# world -> screen cells, with a slow camera sway

def to_cell(px, py, t):
    a = 0.04 * np.sin(0.2 * t)
    zoom = 1.0 + 0.03 * np.sin(0.27 * t)
    u = (np.cos(a) * px - np.sin(a) * py) * zoom
    v = (np.sin(a) * px + np.cos(a) * py) * zoom
    col = np.round(S["cols"] / 2 + u * SCALE).astype(int)
    row = np.round(S["rows"] / 2 - v * SCALE / 2).astype(int)
    return row, col


def splat(img, row, col, w):
    R, C = img.shape
    ok = (row >= 0) & (row < R) & (col >= 0) & (col < C)
    np.add.at(img, (row[ok], col[ok]), w[ok])


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    img = np.zeros((R, C))
    cx, cy = orbit(t)
    rc, ux, uy = away(cx, cy)

    # tail grains alive now: born in the last LIFE seconds
    lo, hi = np.searchsorted(S["born"], [t - LIFE, t])
    sl = slice(lo, hi)
    age = t - S["born"][sl]
    f = age / LIFE
    grow = (REF / S["r"][sl]) ** 0.7     # closer Sun, longer tail
    ion = S["kind"][sl]
    spread = np.where(ion, 0.004, 0.01)[:, None]
    wob = S["wob"][sl] * spread * (1 + 5 * f[:, None])
    # ion grains: blown straight out by the solar wind
    li = ION * grow * f
    # dust grains: pushed gently and left behind on the orbit
    ld = DUST * grow * S["beta"][sl] * f ** 2
    gx, gy = orbit(t - DRAG * S["beta"][sl] * age)
    gx = np.where(ion, cx, gx)
    gy = np.where(ion, cy, gy)
    push = np.where(ion, li, ld)
    px = gx + push * S["ux"][sl] + wob[:, 0]
    py = gy + push * S["uy"][sl] + wob[:, 1]
    w = (1 - f) ** 1.5 * np.clip(grow, 0.5, 1.6)
    w = np.where(ion, 1.3 * w, 0.8 * w)
    row, col = to_cell(px, py, t)
    splat(img, row, col, w)
    lum = 1 - np.exp(-GAIN * img)

    # the glowing head (coma) and the faint orbit path
    hr, hc = to_cell(np.array([cx]), np.array([cy]), t)
    d = np.hypot(S["x"] * SCALE - (hc - C / 2),
                 (S["y"] * SCALE - (R / 2 - hr) * 2) / 2)
    coma = np.exp(-(d / (0.9 + 0.9 * min(REF / rc, 1.6))) ** 2)
    lum = np.maximum(lum, coma * 0.95)
    orow, ocol = to_cell(S["path"][0], S["path"][1], t)
    trace = np.zeros((R, C))
    splat(trace, orow[::3], ocol[::3], np.ones(len(orow[::3])))
    lum = np.maximum(lum, np.minimum(trace, 1) * 0.13)

    # the Sun: a white-hot disc with a soft green halo
    sr, sc = to_cell(np.array([SUN[0]]), np.array([SUN[1]]), t)
    ds = np.hypot(S["x"] * SCALE - (sc - C / 2),
                  (S["y"] * SCALE - (R / 2 - sr) * 2) / 2)
    sun = np.clip(2.0 - ds / 2.0, 0, 1) + 0.4 * np.exp(-ds / 6)
    lum = np.clip(np.maximum(lum, sun), 0, 1)
    lum = lum * (0.55 + 0.45 * smooth(t / 1.2))
    rgb = palette(lum)

    # twinkling background stars fill the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    star = np.array([190, 230, 200])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = lum < 0.08
    lum = np.where(empty, np.maximum(bg, lum), lum)
    rgb = np.where(empty[..., None], sky, rgb)

    au = rc * AU
    kms = 29.78 * np.sqrt(2 / au - 1 / (SEMI * AU))
    hud = [f"distance to Sun {au:4.2f} AU",
           f"speed {kms:4.1f} km/s",
           "tail points away from Sun"]
    return lum, rgb, hud
