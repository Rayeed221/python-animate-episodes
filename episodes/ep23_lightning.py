"""ep 23 - lightning. A bolt is five times hotter than the Sun."""
import numpy as np

TITLE = "ASCII Lightning"
DURATION = 24.0
FPS = 30
ACCENT = (120, 170, 255)      # status stripe and time stamp
GLOW = 0.85                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 305, "mode": "dark"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

PERIOD = 2.0          # seconds from one strike to the next
LEAD = 0.7            # leader needs this long to reach ground
SHIFT = 0.9           # the clock starts this far into a strike
BOLTS = 13            # different bolts, one per strike
PEAK = 30000          # channel temperature in degrees C
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: night blue -> electric blue -> ice -> white

def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(6, 12, 44), (40, 90, 220), (160, 200, 255),
            (250, 252, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# a crooked path: keep splitting every piece and nudging the middle

def jag(p, levels, rng, amp):
    for _ in range(levels):
        a, b = p[:-1], p[1:]
        d = b - a
        ln = np.hypot(d[:, 0], d[:, 1])[:, None]
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        nrm = nrm / np.maximum(ln, 1e-6)
        kick = rng.normal(0, amp, (len(a), 1)) * ln
        mid = (a + b) / 2 + nrm * kick
        out = np.empty((2 * len(a) + 1, 2))
        out[0:-1:2], out[1::2], out[-1] = a, mid, b[-1]
        p = out
    return p


def dense(p, step=0.5):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.linspace(0, s[-1], int(s[-1] / step) + 1)
    return np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])


def make_bolt(rng):
    """x in columns, y in half-rows (so a unit is square)"""
    x0 = rng.uniform(35, 85)
    x1 = np.clip(x0 + rng.uniform(-25, 25), 18, 102)
    main = jag(np.array([[x0, 3.0], [x1, 113.0]]), 6, rng, 0.07)
    parts = [(main, 1.0)]
    for i in np.sort(rng.integers(10, len(main) - 25, 7)):
        a = main[i]
        b = a + [rng.choice([-1, 1]) * rng.uniform(12, 34),
                 rng.uniform(22, 55)]
        b = np.clip(b, [4, 0], [115, 110])
        br = jag(np.array([a, b]), 5, rng, 0.08)
        parts.append((br, 0.7))
        j = len(br) // 2
        c = br[j] + [rng.choice([-1, 1]) * rng.uniform(8, 18),
                     rng.uniform(12, 26)]
        c = np.clip(c, [4, 0], [115, 110])
        sub = jag(np.array([br[j], c]), 4, rng, 0.09)
        parts.append((sub, 0.45))
    xs, ys, ws = [], [], []
    for p, w in parts:
        x, y = dense(p)
        xs.append(x), ys.append(y), ws.append(np.full(len(x), w))
    cat = np.concatenate
    return cat(xs), cat(ys), cat(ws)


# setup: bolts, ground, rain, all fixed once

def setup(cols, rows):
    rng = np.random.default_rng(23)
    c = np.arange(cols)
    S.update(cols=cols, rows=rows, bolts=[make_bolt(rng)
                                          for _ in range(BOLTS)],
             length=rng.uniform(2400, 3400, BOLTS),
             hill=58.5 + 1.2 * np.sin(0.11 * c) + 0.8 * np.sin(
                 0.31 * c + 1.0),
             rain=(rng.integers(0, rows, 70),
                   rng.integers(0, cols, 70),
                   rng.uniform(5, 11, 70)))


def blur(a):
    k = np.array([1, 2, 3, 4, 3, 2, 1]) / 16.0
    h = sum(w * np.roll(a, s, 1)
            for s, w in zip(range(-9, 10, 3), k))
    v = (1, 2, 3, 2, 1)
    return sum(w * np.roll(h, s, 0)
               for s, w in zip((-2, -1, 0, 1, 2), v))


# one frame: a pure function of time, no state between frames

def strike(k, u):
    """one bolt k, u seconds after its leader left the cloud"""
    X, Y, W = S["bolts"][k % BOLTS]
    g = smooth(u / LEAD)                       # leader goes down
    front = 3 + g * 110
    glow = 0.65 + 0.35 * np.exp((Y - front) / 9)
    head = np.where(Y <= front, glow, 0)
    flash = smooth((u - LEAD) / 0.4) * np.exp(
        -np.maximum(u - LEAD - 0.4, 0) / 0.5)
    tail = 1 - smooth((u - 2.3) / 0.7)         # quiet by the end
    fade = 1 - smooth((u - 0.9) / 0.8)
    amp = W * np.maximum(head * fade, flash) * tail
    return X, Y / 2, amp, flash * tail, g


def frame(t):
    R, C = S["rows"], S["cols"]
    n = int((t + SHIFT) // PERIOD)
    u = (t + SHIFT) % PERIOD                   # time in a strike
    sway = 1.5 * np.sin(0.3 * t)
    lum, F = np.zeros((R, C)), 0.0
    for k, uk in ((n, u), (n - 1, u + PERIOD)):
        X, py, amp, fl, g = strike(k, uk)
        if k == n:
            g0, x_end = g, X[-1]
        F = F + fl
        px = X + sway
        ci0 = np.round(px).astype(int)
        ri0 = np.round(py).astype(int)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                ci, ri = ci0 + dj, ri0 + di
                ok = (ci >= 0) & (ci < C) & (ri >= 0) & (ri < R)
                d2 = (ci - px) ** 2 + ((ri - py) * 2) ** 2
                np.add.at(lum, (ri[ok], ci[ok]),
                          (np.exp(-d2 / 1.1) * amp)[ok])
    F = min(F, 1.0)
    chan = np.clip(lum, 0, 1)
    lit = blur(lum) * (0.1 + 0.8 * F)
    halo = np.clip(lit, 0, 0.3)

    # storm cloud on top, lit from inside by every flash
    r_i, c_i = np.mgrid[0:R, 0:C]
    puff = (0.5 + 0.25 * np.sin(0.17 * c_i + 0.25 * t)
            + 0.25 * np.sin(0.29 * c_i - 0.35 * r_i - 0.18 * t))
    cloud = np.clip(1 - r_i / 11.0, 0, 1) ** 1.2 * puff
    cloud = cloud * (0.12 + 0.55 * F)
    # ground and the white splash where the bolt lands
    hill = S["hill"][None, :]
    ground = (r_i > hill) * (0.1 + 0.22 * F)
    land = np.exp(-(((c_i - x_end - sway) / 4) ** 2
                    + ((r_i - 57) / 1.3) ** 2)) * F
    lum = np.maximum.reduce([chan, halo, cloud, ground, land])
    lum = np.clip(lum, 0, 1) * (0.35 + 0.65 * smooth(t / 1.2))
    rgb = palette(lum)

    # cold rain falls through the empty cells
    rr, rc, sp = S["rain"]
    rr = ((rr + sp * t) % R).astype(int)
    bg = np.zeros((R, C))
    bg[rr, rc] = 0.2
    sky = np.zeros((R, C, 3))
    sky[rr, rc] = (140, 175, 255)
    empty = lum < 0.1
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    temp = 20 + (PEAK - 20) * F
    hud = [f"strike {n + 1}",
           f"leader {int(S['length'][n % BOLTS] * g0):4d} m",
           f"channel {int(temp):5d} C"]
    return lum, rgb, hud
