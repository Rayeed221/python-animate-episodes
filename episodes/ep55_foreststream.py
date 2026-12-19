"""ep 55 - a dawn walk along a forest stream. Sunbeams are mist, lit up."""
import numpy as np

# A viewer's idea: a misty pine forest at dawn, beams through the trees,
# slow glassy water and two rocks that stir it. You walk; every letter is
# placed in metres, then seen through a camera.
TITLE = "A dawn walk along a misty forest stream"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 206, 130)      # first light
GLOW = 0.46
MUSIC = {"seed": 881, "mode": "space"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
EYE, WALK, STEP = 1.6, 0.95, 0.95    # eyes (m), m/s, s per step
FOCAL, NEAR = 640.0, 0.35     # px focal length; nothing nearer is drawn
CELL = (9.0, 12.0)            # one letter is 9 x 12 pixels
HORIZON = 47                  # screen row of the horizon
N_PINES, N_ROCKS = 150, 70
STONES = [(3.1, 0.30, 0.34), (5.6, -0.32, 0.40)]
T_SUN = (3.5, 10.0)           # blue hour -> the sun clears the ridge
T_STOP = (11.0, 13.6)         # you slow down and stop
T_LOOK = 14.6                 # the stag lifts its head from the water
T_FACT = 19.4                 # the fact is typed in
SUN_YAW = 0.035               # the sun comes up over the stream
GOLD = np.array([255.0, 198.0, 112.0])
FACT = [(84, "SUNBEAMS ARE"), (91, "MIST, LIT UP")]
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "camera"), (0.6, "birds"), (2.0, "pines"), (3.5, "sky"),
         (6.0, "beams"), (9.0, "stream"), (13.0, "stag"), (16.5, "mist"),
         (19.4, "typed_fact"), (21.5, "frame")]

FONT = {" ": "..... ..... ..... ..... .....",
        ",": "..... ..... ..... ..#.. .#...",
        "A": ".###. #...# ##### #...# #...#",
        "B": "####. #...# ####. #...# ####.",
        "E": "##### #.... ####. #.... #####",
        "I": "##### ..#.. ..#.. ..#.. #####",
        "L": "#.... #.... #.... #.... #####",
        "M": "#...# ##.## #.#.# #...# #...#",
        "N": "#...# ##..# #.#.# #..## #...#",
        "P": "####. #...# ####. #.... #....",
        "R": "####. #...# ####. #..#. #...#",
        "S": ".#### #.... .###. ....# ####.",
        "T": "##### ..#.. ..#.. ..#.. ..#..",
        "U": "#...# #...# #...# #...# .###."}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def mix(img, a, col):
    """lay a colour over the picture; a = how much of it, 0..1"""
    img += (col - img) * np.clip(a, 0, 1)[..., None]


def ink(d, soft=0.9):
    """distance to a shape -> coverage: 1 inside, 0 outside"""
    return np.clip(0.5 - d / soft, 0, 1)


def ball(cx, cy, r, sq=1.0):
    return np.hypot(S["X"] - cx, (S["Y"] - cy) * sq) - r


def box(x0, y0, x1, y1):
    X, Y = S["X"], S["Y"]
    return np.maximum(np.maximum(x0 - X, X - x1), np.maximum(y0 - Y, Y - y1))


def limb(x0, y0, x1, y1, r0, r1=None):
    """a round stroke from one point to another"""
    r1 = r0 if r1 is None else r1
    dx, dy = x1 - x0, y1 - y0
    k = ((S["X"] - x0) * dx + (S["Y"] - y0) * dy) / (dx * dx + dy * dy + 1e-9)
    k = np.clip(k, 0, 1)
    return np.hypot(S["X"] - x0 - k * dx, S["Y"] - y0 - k * dy) - (
        r0 + (r1 - r0) * k)


def poly(pts):
    """distance to a polygon, negative inside"""
    X, Y = S["X"], S["Y"]
    d, odd = np.full(X.shape, 1e9), np.zeros(X.shape, bool)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        d = np.minimum(d, limb(x0, y0, x1, y1, 0.0))
        if y0 != y1:
            odd ^= ((y0 > Y) != (y1 > Y)) & (
                X < (x1 - x0) * (Y - y0) / (y1 - y0) + x0)
    return np.where(odd, -d, d)


def noise(x, y):
    """soft cloudy noise, 0..1, read from a table of random numbers"""
    n, out = S["noise"], 0.0
    for amp, f in ((0.55, 1.0), (0.30, 2.1), (0.15, 4.3)):
        i, j = np.floor(y * f).astype(int), np.floor(x * f).astype(int)
        a, b = smooth(y * f - i), smooth(x * f - j)
        up = n[i % 64, j % 64] * (1 - b) + n[i % 64, (j + 1) % 64] * b
        lo = n[(i + 1) % 64, j % 64] * (1 - b) + n[(i + 1) % 64,
                                                   (j + 1) % 64] * b
        out = out + amp * (up * (1 - a) + lo * a)
    return out


def dots(img, x, y, a, col):
    """one letter per point: snow, sparks, stars"""
    r = np.floor(y / H * S["rows"]).astype(int)
    c = np.floor(x / W * S["cols"]).astype(int)
    ok = (r >= 0) & (r < S["rows"]) & (c >= 0) & (c < S["cols"])
    r, c, a = r[ok], c[ok], np.clip(a * np.ones(len(x)), 0, 1)[ok]
    img[r, c] += (col - img[r, c]) * a[:, None]


def typed_fact(img, t):
    """the one fact, typed on screen letter by letter"""
    n = int((t - T_FACT) / 0.06)
    m = np.zeros((S["rows"], S["cols"]), bool)
    for row, text in FACT:
        c0 = (S["cols"] - 6 * len(text) + 1) // 2
        for k, ch in enumerate(text[:max(n, 0)]):
            g = np.array([list(r) for r in FONT[ch].split()]) == "#"
            m[row:row + 5, c0 + 6 * k:c0 + 6 * k + 5] |= g
        n -= len(text)
    rim = m.copy()
    for a in (-1, 1):
        rim |= np.roll(m, a, 0) | np.roll(m, a, 1)
    img[rim] *= 0.2
    img[m] = C(255, 246, 226)


def letters(img, t):
    """bright colours get dense letters, dark ones get thin letters"""
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190
    lum = 0.14 + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.4 + 0.6 * smooth(t / 0.4)) * smooth((DURATION - t) / 0.8)
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255)


def stream_x(z):
    """where the stream runs, z metres ahead"""
    return 1.15 + 0.95 * np.sin(z / 5.2 + 0.3) * np.exp(-z / 60)


def half_wide(z):
    return 0.80 + 0.16 * np.sin(z / 2.3)


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    rng = np.random.default_rng(881)
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows, noise=rng.random((64, 64)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows,
             U=(j + 0.5) * CELL[0], V=(i + 0.5) * CELL[1], I=i, J=j,
             CX=cols * CELL[0] / 2, HZ=HORIZON * CELL[1])
    ts = np.linspace(0, DURATION, 2401)
    v = WALK * smooth((ts + 0.5) / 1.0) * (1 - smooth(
        (ts - T_STOP[0]) / (T_STOP[1] - T_STOP[0])))
    S["ts"], S["v"], S["z"] = ts, v, np.cumsum(v) * 0.01
    n = N_PINES
    z = np.sort(rng.uniform(2.6, 80, n))[::-1]
    side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    gap = np.where(side < 0, 2.9, 1.7) + 0.02 * z
    x = stream_x(z) + side * (gap + (4 + 0.17 * z) * rng.random(n) ** 1.2)
    thin = (np.arange(n) % 4 == 0) & (z > 20)    # slim ones cut the light
    x = np.where(thin, 0.04 * z + rng.uniform(-5.5, 5.5, n), x)
    S["pine"] = dict(z=z, x=x, h=rng.uniform(15, 24, n),
                     w=np.where(thin, 0.9, rng.uniform(1.5, 2.6, n)),
                     tint=rng.uniform(0.75, 1.25, n),
                     r=np.where(thin, 0.13, rng.uniform(0.16, 0.28, n)))
    S["gap"] = rng.random(256)
    n = N_ROCKS
    z = np.sort(rng.uniform(1.5, 34, n))[::-1]
    side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    S["rock"] = dict(z=z, x=stream_x(z) + side * (
        half_wide(z) + rng.uniform(-0.12, 0.30, n)),
        r=rng.uniform(0.10, 0.30, n), tint=rng.uniform(0.7, 1.2, n))
    end = S["z"][-1]                         # rocks out in the water
    S["stone"] = [(stream_x(end + a) + b, end + a, r) for a, b, r in STONES]
    S["mote"] = (rng.uniform(-4, 5, 170), rng.uniform(0.2, 4, 170),
                 rng.uniform(2, 22, 170), rng.uniform(0, 6.3, 170))


def walked(t):
    return float(np.interp(t, S["ts"], S["z"]))


def sun_up(t):
    return smooth((t - T_SUN[0]) / (T_SUN[1] - T_SUN[0]))


def camera(t):
    """your eyes: on the left bank, bobbing with each step"""
    z = walked(t)
    go = float(np.interp(t, S["ts"], S["v"])) / WALK
    bob = np.abs(np.sin(np.pi * t / STEP)) - 0.64
    x = stream_x(z) - 1.55 + 0.03 * go * np.sin(np.pi * t / STEP)
    return x, EYE + 0.035 * go * bob, z, 0.075


def birds(px, cam, t):
    img, _ = px
    for k in range(3):
        a = t - 0.5 - 0.22 * k
        if not 0 < a < 4.5:
            continue
        u = S["CX"] + (40 + 120 * a) * (1, -0.7, 0.45)[k]
        v = S["HZ"] + 20 - 125 * a + 22 * k
        up = np.sin(17 * a + k)
        for s in (-1, 1):
            for e in (0, 1, 2):
                x = (u / CELL[0] + s * e) * W / S["cols"]
                y = (v / CELL[1] - 0.8 * e * up) * H / S["rows"]
                dots(img, np.array([x]), np.array([y]), 0.95, C(16, 20, 34))


def to_eye(cam, x, y, z):
    dx, dz = x - cam[0], z - cam[2]
    c, s = np.cos(cam[3]), np.sin(cam[3])
    return dx * c - dz * s, y - cam[1], dx * s + dz * c


def to_screen(xr, yr, zr):
    k = FOCAL / np.maximum(zr, 1e-3)
    return S["CX"] + xr * k, S["HZ"] - yr * k


def window(u0, u1, v0, v1):
    """the block of letters a shape can touch"""
    c0, c1 = int(max(u0 // CELL[0], 0)), int(min(u1 // CELL[0] + 2,
                                                 S["cols"]))
    r0, r1 = int(max(v0 // CELL[1], 0)), int(min(v1 // CELL[1] + 2,
                                                 S["rows"]))
    return None if c0 >= c1 or r0 >= r1 else (slice(r0, r1), slice(c0, c1))


def paint(px, sl, m, depth, col):
    img, zb = px
    near = m & (depth < zb[sl])
    img[sl][near] = (col * np.ones(m.shape + (3,)))[near]
    zb[sl][near] = depth


def seg(px, cam, p0, p1, width, col, taper=1.0):
    """a round pole from p0 to p1 (metres)"""
    a, b = to_eye(cam, *p0), to_eye(cam, *p1)
    if a[2] < NEAR or b[2] < NEAR:
        return
    (u0, v0), (u1, v1) = to_screen(*a), to_screen(*b)
    w = max(width * FOCAL / a[2], 4.6)
    sl = window(min(u0, u1) - w, max(u0, u1) + w, min(v0, v1) - w,
                max(v0, v1) + w)
    if sl is None:
        return
    U, V, du, dv = S["U"][sl] - u0, S["V"][sl] - v0, u1 - u0, v1 - v0
    k = np.clip((U * du + V * dv) / max(du * du + dv * dv, 1e-6), 0, 1)
    wide = np.maximum(w * (1 + (taper - 1) * k), 4.6)
    paint(px, sl, np.hypot(U - k * du, V - k * dv) < wide, a[2], col)


def sun_px(cam, t):
    up = -0.035 + 0.115 * sun_up(t) + 0.0012 * max(t - 10, 0)
    return (S["CX"] + FOCAL * np.tan(SUN_YAW - cam[3] + 0.04),
            S["HZ"] - FOCAL * np.tan(up))


def sky(px, cam, t):
    """blue hour, then the sun clears the ridge at the end of the stream"""
    img, zb = px
    k, (us, vs) = sun_up(t), sun_px(cam, t)
    y = np.clip(S["V"] / S["HZ"], 0, 1)[..., None] ** 1.3
    top = C(24, 38, 92) * (1 - k) + C(62, 104, 160) * k
    low = C(132, 130, 178) * (1 - k) + C(236, 176, 116) * k
    img[:] = top * (1 - y) + low * y
    d = np.hypot(S["U"] - us, S["V"] - vs)
    mix(img, (0.30 + 0.65 * k) * np.exp(-d / (110 + 110 * k)), GOLD)
    mix(img, k * np.clip((34 - d) / 14, 0, 1), C(255, 250, 226))
    ridge = S["V"] > S["HZ"] - 22 + 12 * np.sin(S["U"] / 130 + 1.3)
    img[ridge] = img[ridge] * 0.6 + C(92, 108, 140) * 0.4
    zb[ridge] = 140.0


def ground(px, cam, t):
    """moss and frost on both banks; the stream bed is filled in later"""
    img, zb = px
    below = S["V"] > S["HZ"] + 2
    z = FOCAL * cam[1] / np.maximum(S["V"] - S["HZ"], 1e-3)
    x = (S["U"] - S["CX"]) * z / FOCAL
    c, s = np.cos(cam[3]), np.sin(cam[3])
    wx, wz = cam[0] + x * c + z * s, cam[2] - x * s + z * c
    n = noise(wx * 1.7 + 40, wz * 1.1)
    col = C(44, 78, 56) + (C(116, 132, 78) - C(44, 78, 56)) * smooth(
        (n - 0.35) / 0.4)[..., None]
    frost = smooth((noise(wx * 3.1 + 9, wz * 2.3 + 5) - 0.56) / 0.16)
    col = col + (C(186, 204, 220) - col) * (0.75 * frost)[..., None]
    off = np.abs(wx - stream_x(wz)) - half_wide(wz)
    trail = np.abs(wx - stream_x(wz) + 1.62 + 0.1 * np.sin(wz * 2)) - 0.36
    soil = C(104, 78, 62) * (0.6 + 0.8 * n)[..., None]
    end = smooth((wz - S["z"][-1] - 1.9) / 1.0)      # frost hides the end
    k = (smooth((0.45 * (n - 0.5) - trail) / 0.16) * (1 - end))[..., None]
    glade = end * np.exp(-((wx - stream_x(wz) + 1.8) / 1.5) ** 2) * (
        wz < S["z"][-1] + 9)
    col = col + (C(176, 198, 206) - col) * (0.8 * glade)[..., None]
    col = col + (soil - col) * 0.85 * k
    col = np.where((off < 0.08)[..., None], C(44, 50, 46), col)
    img[below] = col[below]
    zb[below] = z[below]
    S["wet"], S["wx"], S["wz"] = below & (off < 0), wx, wz


def bark(px, u, v0, w, depth, tint, t):
    """long cracks in the bark, and a warm edge on the side of the sun"""
    if w < 14:
        return
    sl = window(u - w, u + w, 0, v0)
    if sl is None:
        return
    a = (S["U"][sl] - u) / w                         # -1 .. 1 over the trunk
    crack = np.sin(9 * a + 1.4 * np.sin(S["V"][sl] / 37 + 5 * tint))
    edge = np.clip(a * (1 if u < S["CX"] else -1) - 0.35, 0, 1) * sun_up(t)
    col = C(78, 56, 48) * (tint * (0.85 + 0.35 * crack))[..., None]
    paint(px, sl, np.abs(a) < 1, depth - 0.05,
          col + C(170, 104, 44) * edge[..., None])


def pines(px, cam, t):
    """each pine: a trunk and drooping tiers of needles, far ones first"""
    p = S["pine"]
    for x, z, h, w, tint, r in zip(*(p[k] for k in (
            "x", "z", "h", "w", "tint", "r"))):
        xr, _, zr = to_eye(cam, x, 0, z)
        if zr < 1.2:
            continue
        u, v0 = to_screen(xr, -cam[1], zr)
        k = FOCAL / zr
        seg(px, cam, (x, 0, z), (x, h * 0.9, z), r,
            C(66, 48, 44) * tint)
        bark(px, u, v0, r * k, zr, tint, t)
        lo = 0.27 * h
        sl = window(u - w * k, u + w * k, v0 - h * k, v0 - lo * k)
        if sl is None:
            continue
        out = np.abs(S["U"][sl] - u) / (w * k)           # 0 trunk .. 1 tip
        q = ((v0 - S["V"][sl]) / k - lo) / (h - lo)
        tier = (q * 9 + 0.9 * out) % 1.0                 # branches droop
        wide = np.clip(1.04 - q, 0, 1) ** 0.75 * (1 - 0.55 * tier)
        wide = wide + 0.10 * np.sin(S["U"][sl] * 0.7 + 7 * z)
        m = (out < wide) & (q + 0.1 * out > 0.04) & (q < 1)
        shade = (1.35 - 0.85 * tier)[..., None] * tint
        paint(px, sl, m, zr - 0.2, C(22, 62, 56) * shade)


def rocks(px, cam, t):
    p = S["rock"]
    for x, z, r, tint in zip(p["x"], p["z"], p["r"], p["tint"]):
        xr, yr, zr = to_eye(cam, x, r * 0.35, z)
        if zr < 1.0:
            continue
        (u, v), k = to_screen(xr, yr, zr), FOCAL / zr
        sl = window(u - r * k, u + r * k, v - r * k, v + r * k)
        if sl is None:
            continue
        dv = (S["V"][sl] - v) / (0.72 * r * k)
        m = np.hypot((S["U"][sl] - u) / (r * k), dv) < 1
        col = C(112, 122, 138) * tint * np.clip(0.85 - 0.45 * dv, 0.3, 1.3)[
            ..., None]
        paint(px, sl, m, zr, np.where((dv < -0.45)[..., None],
                                      C(206, 218, 232), col))


def stones(px, cam, t):
    """big wet rocks in the stream: dark below, frost on top"""
    for x, z, r in S["stone"]:
        xr, yr, zr = to_eye(cam, x, r * 0.25, z)
        if zr < 1.0:
            continue
        (u, v), k = to_screen(xr, yr, zr), FOCAL / zr
        sl = window(u - 1.3 * r * k, u + 1.3 * r * k, v - r * k, v + r * k)
        if sl is None:
            continue
        du, dv = (S["U"][sl] - u) / (1.25 * r * k), (S["V"][sl] - v) / (
            0.75 * r * k)
        bump = 0.10 * np.sin(5 * np.arctan2(dv, du) + 9 * x)
        m = (np.hypot(du, dv) < 0.95 + bump) & (dv < 0.35)
        lit = np.clip(0.55 - 0.6 * dv, 0.2, 1.3)[..., None]
        col = C(96, 100, 112) * lit + C(60, 34, 8) * sun_up(t) * lit
        paint(px, sl, m, zr, np.where((dv < -0.55)[..., None],
                                      C(214, 222, 232), col))


def stirred(wx, wz, t):
    """glassy water, except in the lee of each rock"""
    out, foam = 0.0, 0.0
    for x, z, r in S["stone"]:
        dx, down = wx - x, z - wz                # it runs towards us
        arm = np.abs(np.abs(dx) - 0.9 * r - 0.30 * np.maximum(down, 0))
        lee = np.exp(-np.maximum(down, 0) / 1.3) * (down > -0.25)
        out = out + lee * np.exp(-(dx / (1.6 * r)) ** 2)
        foam = foam + lee * np.exp(-(arm / 0.06) ** 2) * (
            0.6 + 0.4 * np.sin(14 * down - 5 * t))
    return np.clip(out, 0, 1), np.clip(foam, 0, 1)


def rings(wx, wz, t):
    """rings spread from its mouth while it drinks, then fade"""
    z = float(S["z"][-1]) + 4.3
    d = np.hypot(wx - stream_x(z) + half_wide(z) - 0.25, wz - z + 0.2)
    still = 1 - smooth((t - T_LOOK - 0.6) / 2.5)
    return still * np.exp(-d / 0.5) * smooth((np.sin(16 * d - 5 * t) - 0.2)
                                             / 0.6)


def breath(px, cam, t):
    """its breath hangs in the cold air and drifts off as it rises"""
    z = float(S["z"][-1]) + 4.25
    x = stream_x(z) - half_wide(z) - 0.28
    age = (t - T_LOOK - 1.2) % 3.0
    if t < T_LOOK + 1.2 or age > 1.8:
        return
    for k in range(3):
        xr, yr, zr = to_eye(cam, x + 0.16 * k + 0.22 * age,
                            1.60 + 0.07 * k + 0.16 * age, z)
        u, v = to_screen(xr, yr, zr)
        size = (9 + 16 * age) * (1 - 0.15 * k)
        puff = np.exp(-((S["U"] - u) ** 2 + (S["V"] - v) ** 2) / size ** 2)
        mix(px[0], 0.42 * puff * smooth(age / 0.3) * (1 - age / 1.8),
            C(255, 236, 212))


def stag(px, cam, t):
    """it drinks from the stream, then lifts its head and looks at you"""
    z = float(S["z"][-1]) + 4.3
    x = stream_x(z) - half_wide(z) - 1.12
    k = smooth((t - T_LOOK) / 1.0)
    coat, rim = C(84, 50, 36), C(255, 204, 130) * (0.3 + 0.7 * sun_up(t))
    hx, hy = x + 1.16 - 0.30 * k, 0.20 + 1.52 * k        # the head
    ear = 0.28 * np.exp(-((t % 3.1 - 1.2) / 0.12) ** 2)  # an ear flicks
    body = [((x - 0.46, 1.08), (x - 0.05, 1.02), 0.25, 0.84),
            ((x - 0.05, 1.02), (x + 0.38, 1.04), 0.21, 1.40),
            ((x + 0.46, 1.14), (hx - 0.02, hy), 0.20, 0.50),
            ((hx, hy), (hx + 0.27 - 0.22 * k, hy - 0.13), 0.115, 0.62)]
    for dx, b, r in ((-0.60, -0.10, 0.12), (-0.42, 0.04, 0.12),
                     (0.36, -0.02, 0.10), (0.55, 0.07, 0.10)):
        body += [((x + dx, 0.95), (x + dx + b, 0.46), r, 0.50)]
        seg(px, cam, (x + dx + b, 0.48, z), (x + dx + 0.3 * b, 0.0, z),
            0.052, coat, 0.8)
    for e in (-1, 1):
        body += [((hx, hy + 0.08), (hx + 0.24 * e, hy + 0.13 + ear * (e > 0) *
                                    0.4), 0.06, 0.5)]
        a, b = (hx + 0.05 * e, hy + 0.10), (hx + 0.32 * e, hy + 0.42)
        c, d = (hx + 0.36 * e, hy + 0.80), (hx + 0.14 * e, hy + 0.56)
        f = (hx + 0.56 * e, hy + 0.62)
        body += [(a, b, 0.052, 0.9), (b, c, 0.045, 0.8), (b, f, 0.042, 0.8),
                 ((hx + 0.18 * e, hy + 0.26), d, 0.040, 0.8)]
    for grow, back, col in ((0.045, 0.06, rim), (0.0, 0.0, coat)):
        for p, q, w, taper in body:
            up = 0.03 if grow else 0.0
            seg(px, cam, (p[0], p[1] + up, z + back), (q[0], q[1] + up,
                z + back), w + grow, col, taper)
    seg(px, cam, (x - 0.72, 1.12, z - 0.02), (x - 0.78, 0.90, z - 0.02),
        0.07, C(240, 228, 206))
    seg(px, cam, (x + 0.62, 1.16, z - 0.02), (x + 0.66, 0.98, z - 0.02),
        0.07, C(206, 170, 132))


def mist(px, cam, t):
    """everything far away fades into the mist; the sun turns it gold"""
    img, zb = px
    us, vs = sun_px(cam, t)
    d = np.hypot(S["U"] - us, (S["V"] - vs) * 0.9)
    w = (np.exp(-d / 300) * (0.12 + 0.88 * sun_up(t)))[..., None]
    tone = C(96, 120, 166) * (1 - w) + C(250, 190, 116) * w
    bank = noise(S["U"] / 260 + 0.10 * t, S["V"] / 70 + 3)
    low = np.exp(-((S["V"] - S["HZ"]) / 120) ** 2)
    dens = 0.026 + 0.045 * low * (0.3 + 1.3 * bank)
    far = np.where(zb > 130, 10.0, zb)
    mix(img, 1 - np.exp(-dens * far), tone)


def beams(px, cam, t):
    """walk from each letter to the sun and count the open sky between"""
    img, zb = px
    on = sun_up(t)
    S["light"] = 0.0
    if on <= 0:
        return
    us, vs = sun_px(cam, t)
    d = np.hypot(S["U"] - us, S["V"] - vs)
    sky_open = (zb > 130) * np.exp(-d / 260)
    light = np.zeros(d.shape)
    for k in np.linspace(0.04, 0.97, 34):
        r = (S["V"] + (vs - S["V"]) * k) // CELL[1]
        c = (S["U"] + (us - S["U"]) * k) // CELL[0]
        light += sky_open[np.clip(r, 0, S["rows"] - 1).astype(int),
                          np.clip(c, 0, S["cols"] - 1).astype(int)]
    a = np.arctan2(S["V"] - vs, S["U"] - us) * 13.0      # gaps in the trees
    a0 = np.floor(a).astype(int)
    g = S["gap"][a0 % 82] * (1 - smooth(a - a0)) + S["gap"][
        (a0 + 1) % 82] * smooth(a - a0)
    light = (1 - np.exp(-light / 34 * 11)) * (
        0.10 + 0.90 * smooth((g - 0.36) / 0.34))
    S["light"] = light * on
    img *= (1 - 0.22 * on * (1 - light))[..., None]      # shade between
    mix(img, 0.74 * light * on * np.clip(zb / 7, 0.22, 1), GOLD)
    mix(img, on * np.exp(-(d / 46) ** 2), C(255, 248, 220))
    mx, my, mz, mp = S["mote"]                   # droplets catch the light
    xr, yr, zr = to_eye(cam, mx, my, mz + cam[2])
    u, v = to_screen(xr + 0.1 * np.sin(0.7 * t + mp), yr, zr)
    tw = 0.5 + 0.5 * np.sin(2.3 * t + 3 * mp)
    dots(img, u / CELL[0] * W / S["cols"], v / CELL[1] * H / S["rows"],
         0.8 * tw * on * (zr > NEAR), C(255, 238, 200))


def stream(px, cam, t):
    """the water mirrors what is above it, broken up by ripples"""
    img, zb = px
    i, j = S["I"], S["J"]
    wet = S["wet"] & (zb > 0) & (np.abs(zb - S["bed"]) < 1e-6)
    wx, wz = S["wx"], S["wz"]
    stir, foam = stirred(wx, wz, t)
    n = noise(wx * 2.2, wz * 1.2 + 0.7 * t)              # slow and glassy
    n = 0.5 + (n - 0.5) * (0.45 + 1.3 * stir)
    r = np.clip(HORIZON - 0.8 * (i - HORIZON) + (n - 0.5) * 10, 0,
                HORIZON - 1).astype(int)
    c = np.clip(j + ((n - 0.5) * 9).astype(int), 0, S["cols"] - 1)
    near = np.clip((i - HORIZON) / 60, 0, 1)[..., None]
    col = img[r, c] * (0.95 - 0.40 * near) + C(14, 44, 62) * (0.1 + 0.5 *
                                                             near)
    us, _ = sun_px(cam, t)
    lane = np.exp(-np.abs(S["U"] - us - 60 * (n - 0.5)) / 210)
    fine = noise(wx * 8.0 + 3, wz * 3.4 + 1.3 * t)
    glint = smooth((fine - 0.64 + 0.10 * lane + 0.08 * stir) / 0.06) * (
        0.22 + 0.78 * sun_up(t)) * (0.30 + 0.70 * lane)
    col = col + (C(255, 236, 184) - col) * np.clip(glint, 0, 1)[..., None]
    col = col + (C(236, 240, 246) * (0.45 + 0.55 * sun_up(t)) - col) * (
        0.85 * foam)[..., None]
    ring = 0.6 * rings(wx, wz, t)[..., None]
    col = col + (C(214, 226, 232) - col) * ring
    img[wet] = col[wet]


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    zb = np.full((S["rows"], S["cols"]), 1e9)
    px, cam = (img, zb), camera(t)
    sky(px, cam, t)
    ground(px, cam, t)
    S["bed"] = zb.copy()
    rocks(px, cam, t)
    stones(px, cam, t)
    pines(px, cam, t)
    stag(px, cam, t)
    mist(px, cam, t)
    beams(px, cam, t)
    stream(px, cam, t)
    breath(px, cam, t)
    birds(px, cam, t)
    img *= 1.22
    if t > T_FACT:
        typed_fact(img, t)
    hud = [f"steps {int(walked(t) / (WALK * STEP))}",
           f"sun {-2.0 + 6.6 * sun_up(t):+.1f}°",
           f"light in the mist {100 * np.mean(S['light']):.0f}%"]
    return (*letters(img, t), hud)
