"""ep 03 - a heart of letters. One equation, ray-marched."""
import numpy as np

TITLE = "ASCII Heart"
DURATION = 24.0
FPS = 30
ACCENT = (255, 80, 120)
GLOW = 0.8
BPM = 72
MUSIC = {"seed": 5, "mode": "bright", "pulse": BPM}

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]
SPECIAL = "♥♡✦"      # glyphs for the floating bits

SCALE = 36.0         # columns per world unit
STEPS = 80           # ray-march steps per cell
S = {}               # scene data, built once in setup()


def unit(*v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


KEY = unit(-0.4, 0.5, -0.77)      # main light: front-left
FILL = unit(0.8, -0.3, -0.5)      # soft fill: lower right
LOW = unit(0.2, -0.8, -0.5)       # pink bounce from below
BACK = unit(0.7, 0.3, 0.6)        # rim light from behind
HALF = unit(*(KEY + [0, 0, -1]))  # for the shiny highlight


# the heart is one equation: negative inside, positive outside

def heart(x, y, z):
    a = x * x + 2.25 * y * y + z * z - 1
    return a ** 3 - (x * x + 0.1125 * y * y) * z ** 3


def gradient(x, y, z):
    """which way is outwards? the slope of the equation"""
    a = x * x + 2.25 * y * y + z * z - 1
    k = 3 * a * a
    w = x * x + 0.1125 * y * y
    return (2 * x * (k - z ** 3),
            y * (4.5 * k - 0.225 * z ** 3),
            2 * z * k - 3 * z * z * w)


def setup(cols, rows):
    S.update(cols=cols, rows=rows)
    i, j = np.mgrid[0:rows, 0:cols]          # one ray per cell
    S["right"] = ((j - cols / 2) / SCALE).ravel()
    S["up"] = (-(i - rows / 2) * 2 / SCALE).ravel()
    S["tau"] = np.linspace(-2, 2, STEPS)[:, None]

    rng = np.random.default_rng(5)           # the floating hearts
    beat, n = 60 / BPM, 48
    kind = rng.choice(3, n, p=[0.6, 0.25, 0.15])
    tints = np.array([(255, 70, 110), (255, 150, 180),
                      (255, 235, 200)])
    side = rng.choice([-1, 1], n) * rng.uniform(1.0, 1.7, n)
    top = rng.random(n) < 0.25
    above = rng.uniform(-0.8, 0.8, n)
    S["fl"] = dict(t0=rng.integers(2, 26, n) * beat,
                   cycle=rng.integers(6, 10, n) * beat, life=4.5,
                   x0=np.where(top, above, side),
                   y0=np.where(top, rng.uniform(1.0, 1.3, n),
                               rng.uniform(-1.0, 0.8, n)),
                   ph=rng.uniform(0, 6.3, n), kind=kind,
                   tint=tints[kind])
    S["bg"] = (rng.integers(0, rows, 80),
               rng.integers(0, cols, 80),
               rng.uniform(0, 6.3, 80), rng.uniform(0.8, 2.6, 80))


# motion: a double thump, like a real heart

def beat(t):
    ph = (t * BPM / 60) % 1
    lub = np.exp(-((ph - 0.09) / 0.045) ** 2)
    dub = 0.7 * np.exp(-((ph - 0.38) / 0.055) ** 2)
    return lub + dub


def palette(lum):
    xs = [0.0, 0.25, 0.55, 0.8, 1.0]
    out = np.zeros(lum.shape + (3,), np.float32)
    for ch, ys in enumerate(([70, 160, 240, 255, 255],
                             [0, 5, 25, 130, 240],
                             [18, 32, 55, 150, 240])):
        out[..., ch] = np.interp(lum, xs, ys)
    return out


def render_heart(t, b):
    """march every ray until it hits the heart, then light it"""
    k = min(t / 3.0, 1.0)                     # the heart inflates
    grow = 1 + 2.70158 * (k - 1) ** 3 + 1.70158 * (k - 1) ** 2
    size = max(grow * (1 + 0.09 * b), 0.02)
    spin = 0.9 * np.sin(0.4 * t)
    tilt = 0.20 + 0.06 * np.sin(0.3 * t)
    sa, ca = np.sin(spin), np.cos(spin)
    s, c = np.sin(tilt), np.cos(tilt)

    # turn each camera ray into the heart's own coordinates
    x0 = (S["right"] * ca + S["up"] * s * sa) / size
    y0 = (-S["right"] * sa + S["up"] * s * ca) / size
    z0 = S["up"] * c / size
    d = np.array([c * sa, c * ca, -s]) / size

    def at(u):
        return x0 + u * d[0], y0 + u * d[1], z0 + u * d[2]

    tau = S["tau"]
    inside = heart(*at(tau)) <= 0
    hit, first = inside.any(0), inside.argmax(0)
    lo, hi = tau[np.maximum(first - 1, 0), 0], tau[first, 0]
    for _ in range(8):                  # bisect to the surface
        mid = (lo + hi) / 2
        out = heart(*at(mid)) > 0
        lo, hi = np.where(out, mid, lo), np.where(out, hi, mid)

    # surface normal, rotated back into camera space
    gx, gy, gz = gradient(*at(hi))
    n = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
    gx, gy, gz = gx / n, gy / n, gz / n
    xr, yr = gx * ca - gy * sa, gx * sa + gy * ca
    nr, nu, nd = xr, gz * c + yr * s, yr * c - gz * s

    def lit(v):                         # light landing here
        return np.clip(nr * v[0] + nu * v[1] + nd * v[2], 0, 1)

    edge = (1 - np.clip(-nd, 0, 1)) ** 2   # turning away
    lum = (0.16 + 0.68 * lit(KEY) ** 1.2 + 0.12 * lit(FILL)
           + 0.25 * lit(LOW) + 1.00 * lit(HALF) ** 40
           + 0.60 * edge * lit(BACK))
    lum = np.where(hit, np.clip(lum + 0.10 * b, 0, 1), 0.0)
    return lum.reshape(S["rows"], S["cols"])


def floaters(t, lum, rgb, special):
    """little hearts drift up, released on the beat"""
    f, R, C = S["fl"], S["rows"], S["cols"]
    age = (t - f["t0"]) % f["cycle"]
    x = f["x0"] + 0.10 * np.sin(2.0 * age + f["ph"])
    y = f["y0"] + 0.35 * age
    col = np.round(C / 2 + x * SCALE).astype(int)
    row = np.round(R / 2 - y * SCALE * 0.5).astype(int)
    ok = (t >= f["t0"]) & (age < f["life"])
    ok &= (col >= 0) & (col < C) & (row >= 0) & (row < R)
    ok &= lum[row.clip(0, R - 1), col.clip(0, C - 1)] < 0.125
    fade = np.clip(1 - age / f["life"], 0, 1) ** 0.6
    r_, c_ = row[ok], col[ok]
    lum[r_, c_] = 0.5
    rgb[r_, c_] = f["tint"][ok] * fade[ok, None]
    special[r_, c_] = f["kind"][ok]
    return int(ok.sum())


def frame(t):
    R, C = S["rows"], S["cols"]
    b = beat(t)
    lum = render_heart(t, b)
    rgb = palette(lum)

    # twinkling background stars
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    star = np.array([255, 190, 215])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = lum <= 0
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    special = np.full((R, C), -1)
    n = floaters(t, lum, rgb, special)
    hud = [f"bpm {BPM}", f"beat {100 * b:5.1f}%", f"hearts {n}"]
    return lum, rgb, hud, special
