"""ep 56 - a room inside a bauble. It spins, but its picture stays still."""
import numpy as np

# A round mirror shows the whole room. Every letter on the bauble is a ray
# that bounces off the glass and lands on a wall, the fire or the cat.
TITLE = "A whole Christmas room inside one bauble"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 196, 104)      # fairy-light gold
GLOW = 0.34
MUSIC = {"seed": 907, "mode": "bright"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
BALL = (40.0, 57.0, 37.0)     # the bauble: x, y, radius
WALL, FAR, BACK = 2.4, 1.9, 0.9      # the room, in metres from the bauble
FLOOR, CEIL = 1.15, 1.30
T_FIRE = 0.1                  # the fire catches
T_FAIRY = (0.6, 3.8)          # fairy lights, bulb by bulb
T_LAMP = 5.2                  # the floor lamp, then the candles
T_WALK = (8.6, 12.0)          # a cat crosses the rug
T_FACE = (12.2, 13.6)         # and comes to look
TAPS = ((14.6, 3.4), (17.4, 2.6))    # when a paw taps, how hard (rad/s)
T_FACT = 19.4                 # the fact is typed in
TILT = 0.20                   # the bauble leans a little
FACT = [(86, "THE BAUBLE TURNS"), (93, "THE ROOM DOES NOT")]
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "mirror"), (0.8, "bulbs"), (3.6, "fireplace"), (5.2, "room"),
         (8.6, "cat_walks"), (12.2, "cat_face"), (14.4, "paw"),
         (15.2, "paint"), (19.4, "typed_fact"), (21.5, "frame")]

FONT = {" ": "..... ..... ..... ..... .....",
        "A": ".###. #...# ##### #...# #...#",
        "B": "####. #...# ####. #...# ####.",
        "D": "####. #...# #...# #...# ####.",
        "E": "##### #.... ####. #.... #####",
        "H": "#...# #...# ##### #...# #...#",
        "L": "#.... #.... #.... #.... #####",
        "M": "#...# ##.## #.#.# #...# #...#",
        "N": "#...# ##..# #.#.# #..## #...#",
        "O": ".###. #...# #...# #...# .###.",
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


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(907)
    S.update(cols=cols, rows=rows, noise=rng.random((64, 64)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    n = 34                                   # out-of-focus lights
    S["bokeh"] = [(rng.uniform(0, W), rng.uniform(16, H), rng.uniform(2, 5.5),
                   int(k % 4), rng.uniform(0, 6.3)) for k in range(n)]
    u = np.linspace(0, 1, 46)                # a garland round the ceiling
    a = np.radians(-118 + 236 * u)
    x, z = np.sin(a) * 3.3, np.cos(a) * 3.3
    S["fairy"] = (np.clip(x, -2.3, 2.3), -1.12 + 0.16 * np.abs(
        np.sin(u * 7 * np.pi)), np.clip(z, -0.8, 1.85))
    v = rng.normal(size=(3, 60))             # bulbs on the tree behind it
    v[2] = -0.35 - np.abs(v[2])
    S["tree"] = v / np.hypot(np.hypot(v[0], v[1]), v[2])
    S["flake"] = (rng.uniform(0.0, 1.5, 34), rng.uniform(0, 1.4, 34),
                  rng.uniform(0.14, 0.30, 34))
    S["back"] = fir_branch(rng)


HUES = np.array([[255, 190, 80], [235, 60, 60], [90, 205, 110],
                 [90, 150, 255]], float)


def fir_branch(rng):
    """the tree we hang on: dark, with one branch across the top"""
    img = np.zeros(S["X"].shape + (3,))
    n = noise(S["X"] / 9, S["Y"] / 7)[..., None]
    img[:] = C(10, 32, 30) + C(18, 58, 44) * n
    for k in range(210):
        u = k / 209
        x, y = -2 + 94 * u, 5.5 + 5 * np.sin(u * 3.0)
        s = 1 if k % 2 else -1
        lean = rng.uniform(0.5, 1.1)
        tip = (x + 5.5 * lean,
               y + s * rng.uniform(4.5, 8.5) * (0.7 + 0.3 * s))
        tone = rng.uniform(0.7, 1.35)
        mix(img, ink(limb(x, y, *tip, 0.9, 0.35)), C(44, 128, 76) * tone)
    for k in range(12):
        u = k / 12
        mix(img, ink(limb(-2 + 94 * u, 5.5 + 5 * np.sin(u * 3.0),
                          -2 + 94 * (u + 0.09), 5.5 + 5 * np.sin(
                              (u + 0.09) * 3.0), 0.8)), C(124, 84, 54))
    return img


def glow_in(t, t0, sec):
    return float(smooth((t - t0) / sec))


def flicker(t):
    return 0.90 + 0.10 * np.sin(8.3 * t) * np.sin(5.1 * t + 1)


def where(t):
    """the bauble hangs on a hook, so a tap makes it swing"""
    a = 0.010 * np.sin(0.9 * t)
    for t0, hard in TAPS:
        s = max(t - t0, 0.0)
        a -= 0.020 * hard * np.exp(-s / 2.0) * np.sin(3.0 * s)
    return BALL[0] + 47 * np.sin(a), BALL[1], BALL[2]


def spun(t):
    """how far the bauble has turned since the start (radians)"""
    out = 0.12 * np.sin(0.6 * t)
    for t0, hard in TAPS:
        out -= hard * 2.4 * (1 - np.exp(-max(t - t0, 0.0) / 2.4))
    return out


def mirror(t):
    """which way does each letter on the bauble look into the room?"""
    bx, by, r = where(t)
    nx, ny = (S["X"] - bx) / r, (S["Y"] - by) / r
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 1e-4, 1))
    look = np.stack([2 * nz * nx, 2 * nz * ny, 2 * nz * nz - 1])
    return look, (nx, ny, nz)            # its turning is nowhere in here


def on_ball(x, y, z, t):
    """where on the bauble we see a point of the room (halfway vector)"""
    r = np.sqrt(x * x + y * y + z * z)
    h = np.stack([x / r, y / r, z / r + 1.0])
    h = h / np.sqrt((h * h).sum(0))
    bx, by, rad = where(t)
    return bx + rad * h[0], by + rad * h[1]


def rect(u, v, u0, v0, u1, v1):
    return np.maximum(np.maximum(u0 - u, u - u1), np.maximum(v0 - v, v - v1))


def lay(col, where_, d, foot, rgb, a=1.0):
    """colour a shape on one wall; foot = one letter, in metres"""
    k = np.clip(0.5 - d / foot, 0, 1) * where_ * a
    col += (np.asarray(rgb, float) - col) * k[..., None]


def fireplace(col, wall, x, y, foot, t):
    lay(col, wall, rect(x, y, -0.85, -0.2, 0.85, 2), foot, (168, 74, 54))
    row = (np.floor(y * 9) % 2)[..., None]
    col -= row * 16 * (wall & (np.abs(x) < 0.85) & (y > -0.2))[..., None]
    lay(col, wall, np.maximum(rect(x, y, -0.5, 0.3, 0.5, 2),
                              np.hypot(x, (y - 0.8)) - 0.68), foot,
        (30, 16, 18))
    lay(col, wall, rect(x, y, -1.0, -0.34, 1.0, -0.18), foot, (240, 224, 194))
    for k in range(4):                                   # stockings
        sx = -0.63 + 0.42 * k
        lay(col, wall, rect(x, y, sx - 0.09, -0.1, sx + 0.09, 0.22), foot,
            ((206, 40, 46), (52, 134, 78))[k % 2])
        lay(col, wall, rect(x, y, sx - 0.1, -0.16, sx + 0.1, -0.05), foot,
            (250, 246, 236))
    ring = np.abs(np.hypot(x, y + 0.78) - 0.24) - 0.085
    lay(col, wall, ring, foot, (46, 126, 66))            # a wreath
    lay(col, wall, np.hypot(x, y + 0.53) - 0.10, foot, (220, 44, 50))


def flames(col, wall, x, y, foot, t):
    f = glow_in(t, T_FIRE, 0.5)
    tongues = ((0.40, (255, 96, 30)), (0.30, (255, 168, 50)),
               (0.18, (255, 240, 150)))
    for k, (size, rgb) in enumerate(tongues):
        lick = 0.75 + 0.25 * np.sin(13 * x + 9 * t + k) * np.sin(5.3 * t + k)
        tall = size * 1.7 * f * lick * np.clip(1 - (x / size) ** 2, 0, 1)
        lay(col, wall, np.maximum(1.12 - tall - y, np.abs(x) - size), foot,
            rgb, f)


def window(col, wall, z, y, foot, t):
    """snow at the window on the left wall"""
    pane = rect(z, y, 0.05, -0.95, 1.5, 0.45)
    lay(col, wall, pane - 0.10, foot, (236, 226, 206))
    night = C(40, 66, 150) + C(70, 80, 70) * np.clip(
        (y + 0.9) / 1.3, 0, 1)[..., None]
    k = (np.clip(0.5 - pane / foot, 0, 1) * wall)[..., None]
    col += (night - col) * k
    roof = np.abs((z * 1.6) % 1 - 0.5) * 0.4
    lay(col, wall & (pane < 0), 0.12 + roof - y, foot, (214, 226, 250))
    fz, fy, v = S["flake"]
    for a, b, c in zip(fz, fy, v):
        yy = -0.95 + (b + c * t) % 1.4
        lay(col, wall & (pane < 0), np.hypot(z - a, y - yy) - 0.022, foot,
            (250, 252, 255))
    bars = np.minimum(np.abs(z - 0.78), np.abs(y + 0.25)) - 0.025
    lay(col, wall, np.maximum(bars, pane), foot, (236, 226, 206))
    for z0, z1 in ((-0.25, 0.04), (1.5, 1.78)):
        lay(col, wall, rect(z, y, z0, -1.1, z1, 0.75), foot, (176, 40, 50))


def room(look, t):
    """follow each look until it hits a wall, then paint what is there"""
    rx, ry, rz = look
    tx = WALL / np.maximum(np.abs(rx), 1e-6)
    ty = np.where(ry > 0, FLOOR, CEIL) / np.maximum(np.abs(ry), 1e-6)
    tz = np.where(rz > 0, FAR, BACK) / np.maximum(np.abs(rz), 1e-6)
    s = np.minimum(np.minimum(tx, ty), tz)
    x, y, z = rx * s, ry * s, rz * s
    foot = 0.052 * s
    far = (s == tz) & (rz > 0)
    left, right = (s == tx) & (rx < 0), (s == tx) & (rx > 0)
    floor, ceil = (s == ty) & (ry > 0), (s == ty) & (ry < 0)
    col = np.zeros(rx.shape + (3,)) + C(74, 122, 136)
    col[far & (y > 0.62)] = C(70, 84, 92)
    col[left] = C(84, 128, 140)
    fireplace(col, far, x, y, foot, t)
    lay(col, far, rect(x, y, -2.05, 0.2, -1.2, 1.1), foot, (196, 120, 50))
    lay(col, far, rect(x, y, -1.95, 0.62, -1.3, 0.8), foot, (226, 156, 76))
    lay(col, far, rect(x, y, 1.3, -0.8, 1.85, 1.15), foot, (98, 58, 40))
    lay(col, far, np.hypot(x - 1.57, y + 0.45) - 0.2, foot, (250, 238, 206))
    book = np.floor(z / 0.13) * 7 + np.floor((y + 1.2) / 0.42) * 13
    tint = 0.55 + 0.45 * np.stack([np.sin(book * k + k) for k in
                                   (1.7, 2.9, 4.3)], -1)
    books = C(190, 120, 90) * tint + 34
    shelf = ((y + 1.2) % 0.42) < 0.09
    col[right] = np.where(shelf[..., None], C(96, 58, 38), books)[right]
    plank = 0.82 + 0.18 * (np.sin(x * 21) > -0.75)
    col[floor] = (C(150, 92, 54) * plank[..., None])[floor]
    d = np.hypot(x, z - 0.95)
    lay(col, floor, d - 0.82, foot, (186, 44, 52))
    lay(col, floor, np.abs(d - 0.62) - 0.06, foot, (246, 224, 186))
    col[ceil] = C(150, 118, 92)
    lay(col, ceil, np.abs((z + 0.3) % 0.75 - 0.37) - 0.08, foot, (84, 52, 38))
    for gx, gz, g, a, b in ((-0.72, 0.02, 0.27, (44, 92, 170), (
            236, 240, 250)), (0.02, -0.12, 0.30, (206, 44, 52), (
                255, 206, 96)), (0.74, 0.04, 0.26, (54, 142, 84), (
                    250, 238, 214))):
        e = rect(x, z, gx - g, gz - g, gx + g, gz + g)   # gifts, from above
        lay(col, floor, e - 0.04, foot, (30, 20, 24))
        lay(col, floor, e, foot, a)
        lay(col, floor, np.maximum(e, np.minimum(
            np.abs(x - gx), np.abs(z - gz)) - 0.045), foot, b)
    fire = glow_in(t, T_FIRE, 0.7) * flicker(t)
    lamp = glow_in(t, T_LAMP, 0.5)
    fairy = smooth((t - T_FAIRY[0]) / (T_FAIRY[1] - T_FAIRY[0]))
    near = 1 / (1 + (np.sqrt(x * x + (y - 0.7) ** 2 + (z - 1.6) ** 2)
                     / 1.25) ** 2)
    pool = 1 / (1 + (np.sqrt((x + 1.7) ** 2 + (y + 0.4) ** 2 + (z - 1.5) ** 2)
                     / 0.9) ** 2)
    light = C(0.26, 0.36, 0.66) * (1 - 0.35 * fairy) + fire * C(
        1.25, 0.86, 0.50) * near[..., None] + lamp * C(
            0.8, 0.62, 0.38) * pool[..., None] + fairy * C(0.40, 0.34, 0.26)
    col *= 1.12 * light
    flames(col, far, x, y, foot, t)
    window(col, left, z, y, foot, t)
    shade = np.maximum(np.abs(x + 1.72) - 0.16 - 0.35 * (y + 0.65),
                       np.abs(y + 0.47) - 0.18)
    lay(col, far, shade, foot, C(120, 100, 84) + lamp * C(135, 120, 70))
    tree = np.clip(-(rz + 0.12) / 0.2, 0, 1)             # the tree behind us
    leaf = noise(rx * 9 + 5, ry * 9 + 3)[..., None]
    col += ((C(12, 52, 36) + C(40, 100, 60) * leaf) * (0.5 + 0.5 * fairy) -
            col) * tree[..., None]
    return col


def facing(look, x, y, z):
    """a cut-out at (x, y, z) that faces the bauble: its own coordinates"""
    r = np.sqrt(x * x + y * y + z * z)
    v = np.array([x, y, z]) / r
    s = r / np.maximum(np.tensordot(v, look, 1), 0.12)
    p = look * s - (v * r)[:, None, None]
    e = np.array([v[2], 0, -v[0]]) / np.hypot(v[0], v[2])
    f = np.cross(v, e) * np.sign(np.cross(v, e)[1])
    return np.tensordot(e, p, 1), np.tensordot(f, p, 1), 0.052 * r


def tri(u, v, a, b, c):
    """a triangle, as the furthest of its three edges"""
    out, pts = -1e9, (a, b, c)
    way = np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (
        c[0] - a[0]))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        n = np.hypot(x1 - x0, y1 - y0)
        out = np.maximum(out, way * ((u - x0) * (y1 - y0) - (v - y0) * (
            x1 - x0)) / n)
    return out


def stroke(u, v, x0, y0, x1, y1, r):
    dx, dy = x1 - x0, y1 - y0
    k = np.clip(((u - x0) * dx + (v - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(u - x0 - k * dx, v - y0 - k * dy) - r


ORANGE, CREAM = (244, 150, 66), (255, 240, 214)


def cat_walks(col, look, t):
    """an orange cat crosses the rug, right in front of the fire"""
    k = (t - T_WALK[0]) / (T_WALK[1] - T_WALK[0])
    if not 0 < k < 1:
        return
    x, z = -1.5 + 2.6 * k, 1.15 - 0.45 * k
    u, v, foot = facing(look, x, 0.72, z)
    all_ = np.ones(u.shape, bool) & (look[2] > 0)
    step = np.sin(9 * t)
    parts = [stroke(u, v, -0.17, 0.0, 0.14, -0.02, 0.10)]
    for lx, s in ((-0.2, 1), (-0.13, -1), (0.10, -1), (0.17, 1)):
        parts.append(stroke(u, v, lx, 0.05, lx + 0.06 * s * step,
                            0.27, 0.035))
    parts.append(stroke(u, v, -0.26, -0.04, -0.36 + 0.03 * step, -0.28,
                        0.032))
    parts.append(np.hypot(u - 0.27, v + 0.12) - 0.105)
    parts.append(tri(u, v, (0.18, -0.17), (0.25, -0.20), (0.19, -0.30)))
    parts.append(tri(u, v, (0.28, -0.20), (0.36, -0.17), (0.35, -0.30)))
    d = np.minimum.reduce(parts)
    lay(col, all_, d - 0.04, foot, (56, 24, 20))
    lay(col, all_, d, foot, ORANGE)
    lay(col, all_, np.hypot(u - 0.32, v + 0.09) - 0.045, foot, CREAM)


def cat_face(col, look, t):
    """it comes up close, so close that we only see it in the bauble"""
    k = smooth((t - T_FACE[0]) / (T_FACE[1] - T_FACE[0]))
    if k <= 0:
        return
    u, v, foot = facing(look, 0.066 + 0.16 * (1 - k), 0.018 + 0.20 * (1 - k),
                        0.060 + 0.10 * (1 - k))
    tilt = 0.10 * np.sin(0.9 * t) + 0.12
    u, v = (u * np.cos(tilt) + v * np.sin(tilt)) / 0.062, (
        v * np.cos(tilt) - u * np.sin(tilt)) / 0.062
    foot = foot / 0.062
    here = (look[2] > -0.55) & (np.hypot(u, v) < 4)
    wow = max([np.exp(-max(t - a, 0) / 0.9) * (t > a) for a, _ in TAPS])
    ears = []
    for e in (-1, 1):
        ears.append(tri(u, v, (0.20 * e, -0.62), (0.98 * e, -0.20),
                        (0.88 * e + 0.12 * wow * e, -1.85 + 0.40 * wow)))
    head = np.hypot(u, v / 0.86) - 1.0
    neck = stroke(u, v, 0.1, 0.8, 0.5, 2.2, 0.58)
    d = np.minimum.reduce(ears + [head, neck])
    lay(col, here, d - 0.16, foot, (52, 22, 24))
    lay(col, here, d, foot, ORANGE)
    lay(col, here, stroke(u, v, 0.1, 1.2, 0.3, 1.9, 0.26), foot, CREAM)
    for e in (-1, 1):
        lay(col, here, tri(u, v, (0.44 * e, -0.66), (0.80 * e, -0.48),
                           (0.80 * e, -1.40)), foot, (250, 160, 140))
    for x0 in (-0.3, 0.0, 0.3):                          # stripes
        lay(col, here, stroke(u, v, x0, -0.82 + abs(x0) * 0.3, x0 * 0.8,
                              -0.50, 0.055), foot, (186, 92, 36))
    for e in (-1, 1):
        lay(col, here, stroke(u, v, 0.92 * e, 0.0, 0.66 * e, 0.05, 0.05),
            foot, (186, 92, 36))
        lay(col, here, np.hypot(u - 0.21 * e, v - 0.42) - 0.30, foot, CREAM)
    lay(col, here, np.hypot(u, v - 0.66) - 0.2, foot, CREAM)
    blink = 1 - 0.92 * max(np.exp(-((t - b) / 0.10) ** 2) for b in
                           (13.9, 16.6, 21.0, 22.9))
    chase = 0.09 * np.sin(2.6 * t) * (t > 14.9) - 0.05
    for e in (-1, 1):
        ex, ey = 0.42 * e, -0.10
        lay(col, here, np.hypot(u - ex, (v - ey) / blink) - 0.28, foot,
            (58, 26, 22))
        lay(col, here, np.hypot(u - ex, (v - ey) / blink) - 0.23, foot,
            (126, 222, 112))
        if blink > 0.5:
            wide = 0.085 + 0.07 * wow
            lay(col, here, np.hypot((u - ex - chase) / wide,
                                    (v - ey) / 0.19) * 0.12 - 0.12, foot,
                (12, 16, 20))
            lay(col, here, np.hypot(u - ex - chase + 0.07, v - ey + 0.09)
                - 0.05, foot, (255, 255, 255))
    lay(col, here, tri(u, v, (-0.13, 0.20), (0.13, 0.20), (0.0, 0.36)), foot,
        (236, 110, 118))
    for e in (-1, 1):
        lay(col, here, stroke(u, v, 0, 0.42, 0.15 * e, 0.53, 0.03), foot,
            (120, 60, 50))
        for a in (-0.10, 0.10):
            lay(col, here, stroke(u, v, 0.46 * e, 0.42 + a * 0.5, 1.3 * e,
                                  0.36 + 1.6 * a, 0.018), foot,
                (255, 250, 240), 0.9)


def paint(col, n, t):
    """gold paint sits ON the glass, so it turns with the bauble"""
    nx, ny, nz = n
    c, s, turn = np.cos(TILT), np.sin(TILT), spun(t)
    up, out = ny * c - nz * s, ny * s + nz * c
    gold = C(255, 206, 104) * (0.55 + 0.45 * nz[..., None])
    lat = np.arcsin(np.clip(up, -1, 1))
    for at in (-0.86, -0.47, 0.47, 0.86):
        k = np.clip(0.5 - (np.abs(lat - at) - 0.012) / 0.03, 0, 1)
        col += (gold - col) * (0.85 * k)[..., None]
    for row in (-0.665, 0.665):
        for q in range(9):
            a = turn + q * 2 * np.pi / 9
            dx = nx - np.cos(row) * np.sin(a)
            dy, depth = up - np.sin(row), np.cos(row) * np.cos(a)
            if depth < 0.05:
                continue
            e = dx / max(np.cos(a), 0.2)
            f = dy / np.cos(row)
            ang = np.arctan2(e, -f)
            star = np.hypot(e, f) - 0.095 * (0.66 + 0.34 * np.cos(5 * ang))
            k = np.clip(0.5 - star / 0.03, 0, 1) * np.clip(depth * 3, 0, 1)
            col += (gold * 1.05 - col) * (k * (out > 0))[..., None]


def bulbs(img, t):
    """fairy lights, seen where the bauble bends them to"""
    x, y, z = S["fairy"]
    sx, sy = on_ball(x, y, z, t)
    when = T_FAIRY[0] + (T_FAIRY[1] - T_FAIRY[0]) * np.arange(46) / 46
    for k in range(46):
        a = smooth((t - when[k]) / 0.25)
        if a > 0:
            tw = 0.8 + 0.2 * np.sin(2.4 * t + 2.1 * k)
            d = ball(sx[k], sy[k], 0.0)
            mix(img, 0.5 * a * tw * np.exp(-(d / 1.7) ** 2), HUES[k % 4])
            mix(img, a * ink(d - 0.55), HUES[k % 4] * 0.5 + 128 * tw)
    v = S["tree"]
    sx, sy = on_ball(v[0], v[1], v[2], t)
    tw = 0.35 + 0.65 * smooth((t - 3) / 3) * np.sin(
        1.3 * t + np.arange(60)) ** 2
    for k in range(4):
        dots(img, sx[k::4], sy[k::4], tw[k::4], HUES[k])
    c = glow_in(t, T_LAMP + 0.8, 0.5)                    # candles
    cx = np.array([-0.85, -0.7, 0.7, 0.85])
    sx, sy = on_ball(cx, np.full(4, -0.45), np.full(4, 1.85), t)
    for a, b in zip(sx, sy):
        d = ball(a, b - 0.4 * np.sin(6 * t + a), 0.0)
        mix(img, c * np.exp(-(d / 1.3) ** 2), C(255, 226, 140))


def bauble(img, t):
    """mirror + paint + a ruby rim, hung from its gold cap"""
    bx, by, r = where(t)
    look, n = mirror(t)
    col = room(look, t)
    cat_walks(col, look, t)
    cat_face(col, look, t)
    paint(col, n, t)
    edge = smooth((np.hypot(n[0], n[1]) - 0.70) / 0.30)[..., None]
    col = col * (1 - 0.62 * edge) + C(206, 24, 52) * 0.62 * edge
    on = ink(ball(bx, by, r))
    mix(img, 0.6 * np.exp(-np.maximum(ball(bx, by, r), 0) / 4), C(70, 10, 24))
    mix(img, on, col)
    bulbs(img, t)
    mix(img, 0.75 * on * np.exp(-((ball(bx - 1.5, by - 1.5, r - 2.2) / 0.9)
                                  ** 2)) * (S["X"] + S["Y"] < bx + by - 34),
        C(255, 236, 226))
    x0, y0, gold = bx, by - r, C(232, 176, 78)
    for k in range(-3, 4):
        mix(img, ink(box(x0 + 1.9 * k - 0.95, y0 - 5.5, x0 + 1.9 * k + 0.95,
                         y0 + 1.2)), gold * (1.15 - 0.16 * abs(k + 1)))
    mix(img, ink(np.abs(ball(x0, y0 - 8.0, 2.6)) - 0.55), gold * 1.1)


def bokeh(img, t):
    on = 0.35 + 0.65 * smooth((t - T_FAIRY[0]) / 3)
    for x, y, r, k, ph in S["bokeh"]:
        a = 0.62 * on * (0.75 + 0.25 * np.sin(0.9 * t + ph))
        mix(img, 0.4 * a * np.exp(-np.maximum(ball(x, y, r), 0) / 2.5),
            HUES[k] * 0.8)
        mix(img, a * ink(ball(x, y, r), 1.6), HUES[k] * 0.85 + 20)


def neighbours(img, t):
    """two more baubles on the tree, further back and out of focus"""
    for x, y, r, c in ((81.5, 29, 8.6, (232, 168, 62)),
                       (88, 86, 8.0, (52, 138, 168))):
        x = x + 0.4 * np.sin(0.8 * t + y)
        mix(img, 0.8 * ink(limb(x, 8, x, y - r, 0.18), 1.0), C(150, 120, 80))
        d = ball(x, y, r)
        side = np.clip(0.5 - (S["X"] - x + S["Y"] - y) / (2.6 * r), 0, 1)
        mix(img, 0.9 * ink(d, 1.8), C(*c) * (0.35 + 0.8 * side)[..., None])
        mix(img, 0.7 * ink(ball(x - 0.4 * r, y - 0.45 * r, 0.22 * r), 1.6),
            C(255, 244, 220))


def paw(img, t):
    """the real paw comes in from the right"""
    reach = max(np.exp(-((t - a - 0.04) / 0.34) ** 2) for a, _ in TAPS)
    if reach < 0.01:
        return
    x, y = 99 - 26 * reach, 76 - 6 * reach
    arm = limb(x, y, x + 34, y + 13, 6.4, 8.5)
    mix(img, 0.95 * ink(arm - 1.2), C(54, 22, 20))
    mix(img, ink(arm), C(*ORANGE))
    for k in (10, 17, 24):
        mix(img, ink(np.maximum(arm, limb(x + k, y - 8, x + k - 3, y + 14,
                                          1.1))), C(186, 92, 36))
    mix(img, ink(np.maximum(arm, S["X"] - x - 4.5)), C(*CREAM))
    for k in (-2.6, 1.6):
        mix(img, ink(limb(x - 6, y + k, x - 2.6, y + k, 0.5)),
            C(160, 110, 90))


def frame(t):
    img = S["back"] * (0.75 + 0.45 * smooth((t - 2.6) / 3))
    bokeh(img, t)
    neighbours(img, t)
    bauble(img, t)
    paw(img, t)
    if t > T_FACT:
        typed_fact(img, t)
    lit = int(46 * np.clip((t - T_FAIRY[0]) / 3.2, 0, 1))
    hud = [f"fairy lights {lit}/46",
           f"bauble turned {abs(np.degrees(spun(t))):.0f}°", "room turned 0°"]
    return (*letters(img, t), hud)
