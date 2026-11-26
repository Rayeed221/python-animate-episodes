"""ep 01 - a rose made of letters. Just numpy, no 3D engine."""
import numpy as np

TITLE = "ASCII Rose"
DURATION = 24.0
FPS = 30
ACCENT = (255, 70, 95)
GLOW = 0.6
MUSIC = {"seed": 11, "mode": "minor"}

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

DRAW = (0.8, 9.0)    # seconds: a light draws the plant
OPEN = (6.5, 15.0)   # seconds: the bud opens into a flower
SPIN = 0.32          # radians per second
TILT = 0.55          # the camera looks down into the bloom
SCALE = 27.0         # columns per world unit
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# shapes: every part is a grid of 3D points plus surface normals

def normals(P):
    a = np.gradient(P, axis=0)
    b = np.gradient(P, axis=1)
    n = np.cross(a, b)
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def rose_head(nt=520, nu=64):
    """the classic parametric rose: petals spiral round a core"""
    th = np.linspace(-2 * np.pi, 15 * np.pi, nt)[:, None]
    u = np.linspace(0, 1, nu)[None, :]
    phi = (np.pi / 2) * np.exp(-th / (8 * np.pi))
    k = (3.6 * th) % (2 * np.pi)
    petal = 1 - 0.5 * (1.25 * (1 - k / np.pi) ** 2 - 0.25) ** 2
    y = 1.95653 * u ** 2 * (1.27689 * u - 1) ** 2 * np.sin(phi)
    r = petal * (u * np.sin(phi) + y * np.cos(phi))
    z = petal * (u * np.cos(phi) - y * np.sin(phi))
    P = np.stack([r * np.sin(th), r * np.cos(th), z], -1)
    return P, np.broadcast_to(u, (nt, nu))


def stem_x(z):
    return 0.32 * np.sin(1.4 * (z - S["zt"]))


def stem(ns=240, na=12, r=0.11):
    z = np.linspace(S["zb"], S["zt"], ns)[:, None]
    a = np.linspace(0, 2 * np.pi, na, endpoint=False)[None, :]
    P = np.stack([stem_x(z) + r * np.cos(a), r * np.sin(a) + 0 * z,
                  z + 0 * a], -1)
    N = np.stack([np.cos(a) + 0 * z, np.sin(a) + 0 * z,
                  0 * z + 0 * a], -1)
    return P, N


def leaf(z0, azimuth, length, ns=70, nv=28):
    s = np.broadcast_to(np.linspace(0, 1, ns)[:, None], (ns, nv))
    v = np.broadcast_to(np.linspace(-1, 1, nv)[None, :], (ns, nv))
    d = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    side = np.array([-d[1], d[0], 0.0])
    base = np.array([stem_x(z0), 0.0, z0])
    width = 0.42 * np.sin(np.pi * s ** 0.75)
    lift = (length * 0.5 * (0.9 * s - 1.5 * s ** 2)
            + 0.22 * abs(v) * width)
    P = (base + d * (length * s)[..., None]
         + side * (v * width)[..., None]
         + np.array([0, 0, 1.0]) * lift[..., None])
    return P, normals(P)


def setup(cols, rows):
    head, u = rose_head()
    S.update(cols=cols, rows=rows)
    S["zt"] = head[..., 2].min() + 0.25
    S["zb"] = S["zt"] - 2.5
    S["zc"] = (head[..., 2].max() + S["zb"]) / 2
    S["ztop"] = head[..., 2].max() + 0.3
    parts = [(head, normals(head), 0, 0.55 + 0.45 * u),
             (*stem(), 1, 1.35),
             (*leaf(S["zt"] - 0.9, 0.5, 1.4), 1, 0.8),
             (*leaf(S["zt"] - 1.7, 3.5, 1.2), 1, 0.8)]
    S["P"] = np.concatenate([p[0].reshape(-1, 3) for p in parts])
    S["N"] = np.concatenate([p[1].reshape(-1, 3) for p in parts])
    S["mat"] = np.concatenate([np.full(p[0].size // 3, p[2])
                               for p in parts])
    S["ao"] = np.concatenate([np.broadcast_to(p[3], p[0].shape[:2])
                              .reshape(-1) for p in parts])
    S["head"] = S["mat"] == 0
    rng = np.random.default_rng(3)
    S["stars"] = (rng.integers(0, rows, 90),
                  rng.integers(0, cols, 90),
                  rng.uniform(0, 6.3, 90),
                  rng.uniform(0.8, 2.6, 90))
    n = 170
    S["spark"] = dict(life=rng.uniform(0.7, 1.5, n),
                      ph=rng.uniform(0, 1.5, n),
                      v=rng.normal(0, 1, (n, 3)) * [0.7, 0.7, 0.5])


# light and motion

KEY = np.array([-0.5, 0.65, -0.55])
KEY /= np.linalg.norm(KEY)


def draw_z(t):
    k = smooth((t - DRAW[0]) / (DRAW[1] - DRAW[0]))
    return S["zb"] + (S["ztop"] - S["zb"]) * k


def to_cam(V, t, shear=0.0, shift=0.0):
    """spin round the stem, tilt the camera: right, up, depth"""
    x = V[:, 0] + shear * (V[:, 2] - S["zb"])
    a = SPIN * t
    xr = x * np.cos(a) - V[:, 1] * np.sin(a)
    yr = x * np.sin(a) + V[:, 1] * np.cos(a)
    z = V[:, 2] - shift
    c, s = np.cos(TILT), np.sin(TILT)
    return xr, z * c + yr * s, yr * c - z * s


def shade(t):
    nr, nu, nd = to_cam(S["N"], t)
    flip = np.where(nd > 0, -1.0, 1.0)        # two-sided surfaces
    nr, nu, nd = nr * flip, nu * flip, nd * flip
    diff = np.clip(nr * KEY[0] + nu * KEY[1] + nd * KEY[2], 0, 1)
    rim = np.array([np.cos(0.7 * t), 0.35, 0.9])
    rim /= np.linalg.norm(rim)
    edge = np.clip(nr * rim[0] + nu * rim[1] + nd * rim[2], 0, 1)
    edge = edge ** 2 * (1 - np.abs(nd))
    lum = (0.16 + 0.85 * diff + 1.0 * edge) * S["ao"]
    return np.clip(lum, 0, 1) ** 0.95


# colour

def palette(lum, mat):
    xs = [0.0, 0.3, 0.65, 1.0]
    red = [(50, 0, 12), (150, 8, 32),
           (235, 35, 55), (255, 200, 195)]
    grn = [(14, 70, 30), (35, 150, 65),
           (80, 225, 110), (215, 255, 215)]
    out = np.zeros(lum.shape + (3,), np.float32)
    for ch in range(3):
        r = np.interp(lum, xs, [c[ch] for c in red])
        g = np.interp(lum, xs, [c[ch] for c in grn])
        out[..., ch] = np.where(mat == 0, r, g)
    return out


# splat points into the character grid (nearest point wins)

def splat(P, lum, mat, t, shear, keep):
    R, C = S["rows"], S["cols"]
    x, y, d = to_cam(P, t, shear, S["zc"])
    f = 9.0 / (9.0 + d)
    col = np.round(C / 2 + x * f * SCALE).astype(int)
    row = np.round(R / 2 - y * f * SCALE * 0.5).astype(int)
    ok = keep & (col >= 0) & (col < C) & (row >= 0) & (row < R)
    cell = row[ok] * C + col[ok]
    d, lum, mat = d[ok], lum[ok], mat[ok]
    order = np.argsort(-d)             # far first, near last
    zbuf = np.full(R * C, 1e9)
    zbuf[cell[order]] = d[order]
    near = (d <= zbuf[cell] + 0.15).astype(float)
    w = np.bincount(cell, near, R * C)
    s = np.bincount(cell, lum * near, R * C)
    out = np.where(w > 0, s / np.maximum(w, 1), 0.0)
    m = np.zeros(R * C, int)
    m[cell[order]] = mat[order]
    return out.reshape(R, C), m.reshape(R, C)


def sparks(t):
    """gold sparks fly off the tip of the drawing light"""
    sp = S["spark"]
    age = (t - sp["ph"]) % sp["life"]
    born = t - age
    alive = (born > DRAW[0]) & (born < DRAW[1] + 0.2)
    z0 = draw_z(born)
    P = np.stack([stem_x(z0), 0 * z0, z0], -1)
    P = P + sp["v"] * age[:, None]
    P[:, 2] -= 0.8 * age ** 2
    return P, 0.5 * (1 - age / sp["life"]) + 0.1, alive


def frame(t):
    R, C = S["rows"], S["cols"]
    b = smooth((t - OPEN[0]) / (OPEN[1] - OPEN[0]))
    zd = draw_z(t)
    sway = 0.05 * np.sin(0.9 * t) * smooth((t - 4) / 5)

    P = S["P"].copy()
    P[S["head"], :2] *= 0.45 + 0.55 * b          # bud -> flower
    lum = shade(t)
    lum += 0.8 * np.exp(-((P[:, 2] - zd) / 0.16) ** 2)   # hot edge
    lum = np.clip(lum, 0, 1)
    L, M = splat(P, lum, S["mat"], t, sway, P[:, 2] <= zd)
    rgb = palette(L, M)

    # twinkling stars behind the plant
    r, c, ph, fr = S["stars"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r, c] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    star = np.array([170, 185, 255])
    sky[r, c] = star * (0.35 + 0.65 * tw[:, None])
    empty = L <= 0
    lum_out = np.where(empty, bg, L)
    rgb = np.where(empty[..., None], sky, rgb)

    # sparks on top
    sp, sl, alive = sparks(t)
    x, y, d = to_cam(sp, t, sway, S["zc"])
    f = 9.0 / (9.0 + d)
    sc = np.round(C / 2 + x * f * SCALE).astype(int)
    sr = np.round(R / 2 - y * f * SCALE * 0.5).astype(int)
    ok = alive & (sc >= 0) & (sc < C) & (sr >= 0) & (sr < R)
    cur = lum_out[sr[ok], sc[ok]]
    lum_out[sr[ok], sc[ok]] = np.maximum(cur, sl[ok])
    rgb[sr[ok], sc[ok]] = (255, 225, 160)

    hud = [f"bloom {100 * b:5.1f}%",
           f"sway {np.degrees(sway):+06.2f} deg",
           f"letters {int((lum_out >= 0.125).sum()):,}"]
    return lum_out, rgb, hud
