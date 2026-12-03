"""ep 31 - a whirlpool. Half the distance, twice the speed."""
import numpy as np

TITLE = "ASCII Whirlpool"
DURATION = 24.0
FPS = 30
ACCENT = (80, 150, 255)       # status stripe and time stamp
GLOW = 0.75                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 419, "mode": "dark"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

FLECKS = 1300        # bits of foam riding on the water
ARMS = 4             # foam streams that feed in at the rim
CORE = 0.15          # radius of the drain's spinning core
SPIN = 0.55          # turns of the rim, radians per second
PULL = 0.06          # how fast the drain sucks the water in
DEPTH = 1.6          # how deep the funnel dips at the core
HZ = 60              # steps per second worked out in setup
TRAIL = 12           # steps of trail behind every fleck
SCALE = 27.0         # rows per unit of water
GAIN = 0.42          # how bright piled-up foam looks
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def power(t):
    """the whirlpool spins up over the first seconds"""
    return 0.35 + 0.65 * smooth((t + 0.5) / 3.5)


# colour: deep navy -> sea blue -> foam white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(4, 14, 40), (30, 90, 210), (80, 150, 255),
            (235, 245, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def height(r2, t):
    """water surface: it dips like 1/r^2 towards the drain"""
    dip = DEPTH * power(t) * CORE ** 2
    return -dip / np.maximum(r2, CORE ** 2)


def facing(r2, th, t, e):
    """how much the water faces the camera, 0 .. 1"""
    r = np.sqrt(r2)
    dip = DEPTH * power(t) * CORE ** 2
    slope = 2 * dip / np.maximum(r, CORE) ** 3
    dot = slope * np.sin(th) * np.cos(e) + np.sin(e)
    return np.clip(3 * dot / np.sqrt(1 + slope ** 2), 0, 1)


def to_screen(r2, th, t, e):
    r = np.sqrt(r2)
    x, y = r * np.cos(th), r * np.sin(th)    # y points away
    up = height(r2, t) * np.cos(e) + y * np.sin(e)
    col = S["cols"] / 2 + x * SCALE * 2      # cells are 1:2
    row = S["rows"] * 0.40 - up * SCALE
    return np.round(col).astype(int), np.round(row).astype(int)


# setup: let the water swirl once, keep every fleck's path

def setup(cols, rows):
    S.update(cols=cols, rows=rows)
    rng = np.random.default_rng(31)
    r2 = rng.uniform(CORE ** 2, 1, FLECKS)   # even over the area
    arm = rng.integers(0, ARMS, FLECKS) * 2 * np.pi / ARMS
    th = arm + rng.normal(0, 0.18, FLECKS) - 3 * np.log(r2)
    r2[0], th[0] = 1.0, 0.0                  # the fleck we follow
    steps = int((DURATION + 2) * HZ) + 1
    path = np.zeros((steps, 2, FLECKS), np.float32)
    drained = np.zeros(steps, int)
    gone = 0
    for k in range(steps):
        t = k / HZ - 2
        path[k] = r2, th
        drained[k] = gone
        p = power(t)
        # spin is kept, so angular speed grows like 1 / r^2
        th = th + SPIN * p / np.maximum(r2, CORE ** 2) / HZ
        r2 = r2 - PULL * p / HZ              # same area per second
        out = r2 < (CORE * 1.1) ** 2         # down the drain...
        gone += int(out.sum())
        r2 = np.where(out, 1.0, r2)          # ...back at the rim
        new = arm + rng.normal(0, 0.18, FLECKS) + SPIN * t
        th = np.where(out, new, th)
    S["path"], S["drained"] = path, drained
    ring = np.linspace(0, 2 * np.pi, 500)
    S["rings"] = [(np.full(500, rr ** 2), ring)
                  for rr in (0.25, 0.4, 0.6, 0.8, 1.0)]
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


def splat(acc, r2, th, t, e, w):
    col, row = to_screen(r2, th, t, e)
    R, C = acc.shape
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    np.add.at(acc, (row[ok], col[ok]), w[ok])


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    e = 0.62 + 0.06 * np.sin(0.23 * t)       # camera bobs slowly
    k = int(round((t + 2) * HZ))
    foam = np.zeros((R, C))
    for back in range(TRAIL):                # fading streaks
        r2, th = S["path"][max(k - back, 0)].astype(float)
        fast = np.clip(0.18 / np.sqrt(r2), 0, 1)
        edge = smooth((1 - np.sqrt(r2)) / 0.12)
        sink = smooth((np.sqrt(r2) - CORE * 1.1) / 0.08)
        w = 0.25 + 0.75 * fast
        w = w * edge * sink * (1 - back / TRAIL)
        w = w * (0.2 + 0.8 * facing(r2, th, t, e))
        splat(foam, r2, th, t, e, w)
    lum = 1 - np.exp(-GAIN * foam)
    for r2, th in S["rings"]:                # the water's shape
        ring = np.zeros((R, C))
        splat(ring, r2, th, t, e, 0.4 * facing(r2, th, t, e))
        lum = np.maximum(lum, np.minimum(ring, 1) * 0.16)

    # the fleck we follow shines white, with a long tail
    me = np.zeros((R, C))
    for back in range(0, 4 * TRAIL, 2):
        r2, th = S["path"][max(k - back, 0), :, :1].astype(float)
        splat(me, r2, th, t, e, np.array([1 - back / (4 * TRAIL)]))
    lum = np.maximum(lum, np.minimum(me * 1.2, 1))
    lum = lum * (0.45 + 0.55 * smooth(t / 1.2))   # fade in
    rgb = palette(lum)

    # twinkling dust fills the dark around the pool
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.3 * tw ** 2
    empty = lum < 0.1
    lum = np.where(empty, np.maximum(bg, lum), lum)
    rgb = np.where(empty[..., None], palette(lum), rgb)

    r = np.sqrt(S["path"][k, 0, 0])
    hud = [f"fleck r {r:.2f}  speed {1 / r:.1f}x rim",
           "half the distance, 2x speed",
           f"flecks drained {S['drained'][k]:,}"]
    return lum, rgb, hud
