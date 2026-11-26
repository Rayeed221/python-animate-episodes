"""ep 04 - DNA from scratch. Two helices, forty rungs."""
import numpy as np

TITLE = "ASCII DNA"
DURATION = 24.0
FPS = 30
ACCENT = (90, 220, 255)
GLOW = 0.8
MUSIC = {"seed": 8, "mode": "minor"}

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

BP = 40              # base pairs
TURNS = 4.0          # 10 pairs per turn, like real DNA
LEN, RAD = 5.4, 0.72 # length and radius of the helix
GROOVE = 2.45        # strand 2 lags by this angle (not 180 deg)
SCALE = 20.0         # columns per world unit
SPIN, TILT, ROLL = 0.55, 0.35, -0.80
DRAW = (0.6, 6.0)    # seconds: the helix builds itself
S = {}               # scene data, built once in setup()

BASE = {"A": (110, 235, 130), "T": (255, 100, 100),
        "G": (255, 210, 80), "C": (120, 150, 255)}
PAIR = {"A": "T", "T": "A", "G": "C", "C": "G"}
STRAND = [(150, 215, 255), (255, 150, 205)]    # backbone colours
KEY = np.array([-0.5, 0.6, -0.6])
KEY /= np.linalg.norm(KEY)
BACK = np.array([0.7, 0.3, 0.65])


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# shapes: a helix, and a ring of points around every curve point

def helix(s, phase):
    th = 2 * np.pi * TURNS * s + phase
    z = (s - 0.5) * LEN
    p = np.stack([RAD * np.cos(th), RAD * np.sin(th), z], -1)
    return p, th


def tube(c, n, b, r, k=8):
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    nrm = (np.cos(a)[None, :, None] * n[:, None, :]
           + np.sin(a)[None, :, None] * b[:, None, :])
    pts = c[:, None] + r * nrm
    return pts.reshape(-1, 3), nrm.reshape(-1, 3)


def setup(cols, rows):
    S.update(cols=cols, rows=rows)
    rng = np.random.default_rng(4)
    S["seq"] = seq = rng.choice(list("ATGC"), BP)
    P, N, C, K = [], [], [], []
    w = 2 * np.pi * TURNS
    s = np.linspace(0, 1, 520)
    for strand, phase in enumerate((0.0, GROOVE)):  # backbones
        c, th = helix(s, phase)
        tan = np.stack([-RAD * w * np.sin(th),
                        RAD * w * np.cos(th), 0 * th + LEN], -1)
        n = np.stack([-np.cos(th), -np.sin(th), 0 * th], -1)
        p, nr = tube(c, n, np.cross(unit(tan), n), 0.09)
        P.append(p), N.append(nr)
        C.append(np.tile(STRAND[strand], (len(p), 1)))
        K.append(np.stack([np.full(len(p), strand),
                           np.repeat(s, 8)], -1))
    u = np.linspace(0.05, 0.95, 34)      # one rung per base pair
    for i, a in enumerate(seq):
        si = (i + 0.5) / BP
        pa, pb = helix(si, 0.0)[0], helix(si, GROOVE)[0]
        e = unit(pb - pa)
        p1 = unit(np.cross(e, [0, 0, 1.0]))
        p2 = np.cross(e, p1)
        ones = np.ones((len(u), 1))
        p, nr = tube(pa + u[:, None] * (pb - pa), ones * p1,
                     ones * p2, 0.055, 6)
        half = np.repeat(u < 0.5, 6)[:, None]   # two half-rungs
        C.append(np.where(half, BASE[a], BASE[PAIR[a]]))
        P.append(p), N.append(nr)
        m = len(p)
        K.append(np.stack([np.full(m, 2), np.full(m, si)], -1))
    S.update(P=np.concatenate(P), N=np.concatenate(N),
             col=np.concatenate(C), kind=np.concatenate(K))
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# camera: spin round the axis, look down a little, roll the picture

def to_cam(V, t):
    a = SPIN * t
    x = V[:, 0] * np.cos(a) - V[:, 1] * np.sin(a)
    y = V[:, 0] * np.sin(a) + V[:, 1] * np.cos(a)
    c, s = np.cos(TILT), np.sin(TILT)
    right, up, depth = x, V[:, 2] * c + y * s, y * c - V[:, 2] * s
    cr, sr = np.cos(ROLL), np.sin(ROLL)
    return right * cr - up * sr, right * sr + up * cr, depth


def frame(t):
    R, C = S["rows"], S["cols"]
    P, z = S["P"], S["P"][:, 2]
    k = smooth((t - DRAW[0]) / (DRAW[1] - DRAW[0]))
    head = -LEN / 2 - 0.2 + (LEN + 0.4) * k       # the build light
    swing = LEN / 2 * np.cos(0.55 * (t - DRAW[1]))
    scan = head if t < DRAW[1] else swing         # then it scans

    nr, nu, nd = to_cam(S["N"], t)

    def lit(v):
        return np.clip(nr * v[0] + nu * v[1] + nd * v[2], 0, 1)

    rim = (1 - np.abs(nd)) ** 2 * lit(BACK)
    lum = 0.34 + 0.45 * lit(KEY) + 0.35 * rim

    kind, s = S["kind"][:, 0], S["kind"][:, 1]
    way = np.where(kind == 0, -1.0, 1.0)
    ph = (s * 5 + way * 0.45 * t) % 1             # pulses race
    lum += 0.7 * np.exp(-((ph - 0.5) / 0.07) ** 2) * (kind < 2)
    lum += 0.6 * np.exp(-((z - scan) / 0.22) ** 2)   # scanner glow
    if t < DRAW[1]:
        lum += 0.9 * np.exp(-((z - head) / 0.12) ** 2)
    lum = np.clip(lum, 0, 1)

    x, y, d = to_cam(P, t)
    f = 9.0 / (9.0 + d)
    col = np.round(C / 2 + x * f * SCALE).astype(int)
    row = np.round(R / 2 - y * f * SCALE * 0.5).astype(int)
    ok = (z <= head + 0.05) & (col >= 0) & (col < C) & (row >= 0)
    ok &= row < R
    cell, d, lum = row[ok] * C + col[ok], d[ok], lum[ok]
    tint = S["col"][ok]

    order = np.argsort(-d)                        # far first
    zbuf = np.full(R * C, 1e9)
    zbuf[cell[order]] = d[order]                  # near wins
    near = (d <= zbuf[cell] + 0.12).astype(float)
    cnt = np.maximum(np.bincount(cell, near, R * C), 1)

    def avg(v):
        return np.bincount(cell, v * near, R * C) / cnt

    L = avg(lum).reshape(R, C)
    rgb = np.stack([avg(tint[:, i]) for i in range(3)], -1)
    rgb = rgb.reshape(R, C, 3) * (0.4 + 0.8 * L[..., None])
    rgb += (255 - rgb) * (L ** 4)[..., None] * 0.6  # glints: white

    r_, c_, ph, fr = S["bg"]                      # twinkling stars
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    star = np.array([170, 200, 255])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = L <= 0
    L = np.where(empty, bg, L)
    rgb = np.where(empty[..., None], sky, rgb)

    i = int(np.clip((scan / LEN + 0.5) * BP, 0, BP - 1))
    j = int(np.clip(i - 4, 0, BP - 8))
    hud = [f"read {''.join(S['seq'][j:j + 8])}",
           f"pair {i + 1:02d}/{BP}",
           f"twist {360 * TURNS / BP:.0f} deg per pair"]
    return L, rgb, hud
