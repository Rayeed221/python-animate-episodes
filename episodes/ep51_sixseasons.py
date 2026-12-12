"""ep 51 - a riverbank turns through a year. Bengal counts six seasons."""
import numpy as np

# Blockout for the 12 Dec board, slot 1 option A: composition, palette,
# focal subject and first beats. The full scene is built after approval.
TITLE = "Six seasons on one riverbank"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (150, 214, 96)       # status dot and time stamp
GLOW = 0.22                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 719, "mode": "minor"}    # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
SEASON = 3.6                  # seconds per ritu: six of them, then rest
NAMES = ["grishmo", "borsha", "shorot", "hemonto", "sheet", "boshonto"]
MONTHS = ["boishakh-joishtho", "asharh-srabon", "bhadro-ashwin",
          "kartik-agrahayan", "poush-magh", "falgun-choitro"]
# one entry per ritu: summer, monsoon, autumn, late autumn, winter, spring
SKY_HI = [(120, 172, 228), (56, 64, 82), (30, 100, 214),
          (140, 166, 202), (188, 196, 206), (78, 148, 228)]
SKY_LO = [(250, 234, 192), (110, 118, 130), (156, 204, 248),
          (246, 212, 156), (226, 228, 226), (204, 228, 246)]
FAR = [(70, 104, 58), (34, 92, 56), (52, 112, 62),
       (118, 112, 56), (150, 156, 160), (84, 136, 72)]
FIELD = [(196, 158, 90), (66, 150, 92), (96, 176, 74),
         (230, 180, 56), (242, 208, 34), (132, 206, 92)]
WATER = [(92, 150, 168), (104, 110, 92), (56, 128, 192),
         (104, 142, 164), (148, 158, 170), (70, 142, 196)]
LEAF = [(44, 128, 52), (30, 142, 60), (52, 148, 64),
        (206, 172, 58), (140, 120, 90), (126, 196, 84)]
LEAVES = [1.0, 1.0, 1.0, 0.7, 0.0, 0.0]   # how full the crown is
RIVER = [0.5, 1.0, 0.72, 0.66, 0.6, 0.56]  # the monsoon swells the river
FOG = [0.04, 0.1, 0.0, 0.2, 0.6, 0.0]
SUN = [(66, 11), (66, 11), (70, 15), (74, 29), (72, 33), (68, 17)]
TRUNK = 25.0                  # the shimul (silk cotton) tree
TIERS = [(16, 9), (26, 14), (36, 18), (46, 21), (56, 17)]  # y, reach
T_COTTON = 1.0                # the cotton pods burst
T_BOLT = 5.6                  # monsoon lightning
T_IN = {"stack0": (11.4, 0.8), "stack1": (12.1, 0.8),
        "stack2": (12.8, 0.8)}
T_DUCKS = (15.0, 16.8)        # winter visitors fly in and land
T_BLOOM = (18.1, 1.6)         # the bare tree bursts into red flowers
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (1.0, "cotton"), (3.6, "rain"), (7.2, "kash"),
         (11.4, "haystack"), (14.4, "fog"), (15.0, "ducks"),
         (18.1, "blossoms"), (21.5, "frame")]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def put(img, lum, mask, col, l):
    img[mask] = col
    lum[mask] = l


def box(x0, y0, x1, y1):
    X, Y = S["X"], S["Y"]
    return (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)


def disc(cx, cy, r):
    return np.hypot(S["X"] - cx, S["Y"] - cy) < r


def oval(cx, cy, rx, ry):
    return np.hypot((S["X"] - cx) / rx, (S["Y"] - cy) / ry) < 1


def line(x0, y0, x1, y1, w):
    """cells within w of the segment from (x0, y0) to (x1, y1)"""
    X, Y = S["X"] - x0, S["Y"] - y0
    dx, dy = x1 - x0, y1 - y0
    k = np.clip((X * dx + Y * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(X - k * dx, Y - k * dy) < w


def bush(cx, cy, rx, ry):
    """an oval with a ragged, leafy edge"""
    X, Y = S["X"], S["Y"]
    wob = 0.18 * np.sin(X * 1.9 + Y * 1.1) * np.sin(X * 0.7 - Y * 1.7)
    return np.hypot((X - cx) / rx, (Y - cy) / ry) < 1 + wob


def spots(img, lum, xs, ys, col, l):
    """single cells at scene points: fluff, rain, petals"""
    c = np.floor(np.asarray(xs) / W * S["cols"]).astype(int)
    r = np.floor(np.asarray(ys) / H * S["rows"]).astype(int)
    ok = (c >= 0) & (c < S["cols"]) & (r >= 0) & (r < S["rows"])
    img[r[ok], c[ok]] = col
    lum[r[ok], c[ok]] = l


def typed_in(img, lum, t, name, draw):
    """draw a part, but only the rows the typing has reached so far"""
    a, b = img.copy(), lum.copy()
    out = draw(a, b, t)
    k = smooth((t - T_IN[name][0]) / T_IN[name][1])
    if k >= 1:
        img[:], lum[:] = a, b
        return out
    new = (np.abs(a - img).sum(-1) > 1) | (b != lum)
    rows = np.nonzero(new.any(1))[0]
    if k <= 0 or not len(rows):
        return out
    cut = rows[-1] + 1 - k * (rows[-1] + 1 - rows[0])   # bottom -> top
    i = np.arange(img.shape[0])[:, None]
    done = new & (i >= cut)
    img[done], lum[done] = a[done], b[done]
    edge = new & (np.abs(i - cut) < 1)       # the cursor line glows
    img[edge], lum[edge] = (255, 240, 200), 1.0
    return out


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(719)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["clouds"] = list(zip(rng.uniform(0, 120, 7), rng.uniform(6, 32, 7),
                           rng.uniform(0.8, 1.4, 7)))
    S["fluff"] = rng.uniform(0, 1, (3, 44))       # x, y, phase
    S["rain"] = rng.uniform(0, 1, (2, 260))
    S["fall"] = rng.uniform(0, 1, (3, 34))        # leaves, then petals
    S["kash"] = rng.uniform(0, 1, (2, 34))
    fl = []
    for n, (y, reach) in enumerate(TIERS):
        for s in (-1, 1):
            for u in np.linspace(0.3, 1.0, 6):
                fl.append((TRUNK + s * reach * u + rng.uniform(-0.8, 0.8),
                           y - 2.4 * u - rng.uniform(0.4, 1.8),
                           T_BLOOM[0] + T_BLOOM[1] * (4 - n) / 4 * 0.8
                           + 0.25 * u))
    S["buds"] = np.array(fl)


def ritu(t):
    """the season now, and how far the change to the next one has got"""
    p = min(max(t, 0.0) / SEASON, 5.999)
    i = int(p)
    return i, (smooth((p - i - 0.72) / 0.28) if i < 5 else 0.0)


def mix(table, t):
    i, k = ritu(t)
    a = np.array(table[i], float)
    return a + (np.array(table[min(i + 1, 5)], float) - a) * k


def only(i, t):
    """1 while season i lasts, easing in and out at the changes"""
    w = [0.0] * 6
    w[i] = 1.0
    return float(mix(w, t))


def sky(img, lum, t):
    X, Y = S["X"], S["Y"]
    y = np.clip(Y / 52, 0, 1)[..., None]
    img[:] = mix(SKY_HI, t) * (1 - y) + mix(SKY_LO, t) * y
    lum[:] = 0.3
    sx, sy = mix(SUN, t)
    hide = only(1, t)                          # monsoon clouds hide it
    glow = np.exp(-np.hypot(X - sx, Y - sy) / 8) * (1 - hide)
    img += glow[..., None] * C(255, 236, 190) * 0.55
    if hide < 0.5:
        put(img, lum, disc(sx, sy, 3.4), C(255, 250, 228), 1.0)
    clouds(img, lum, t)
    flash = np.exp(-((t - T_BOLT) / 0.09) ** 2) * only(1, t)
    img += flash * C(110, 110, 140) * (Y < 57)[..., None]
    if flash > 0.25:
        pts = [(58, 6), (55, 15), (60, 23), (56, 33), (62, 42), (60, 51)]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            put(img, lum, line(x0, y0, x1, y1, 0.45), C(244, 240, 255), 1)


def clouds(img, lum, t):
    """shorot's white cotton clouds and borsha's low grey ones"""
    Y = S["Y"]
    white, grey = only(2, t), only(1, t)
    a = max(white, grey)
    if a < 0.02:
        return
    top = (C(250, 250, 252) * white + C(92, 98, 112) * grey) / (white + grey)
    low = (C(206, 214, 230) * white + C(62, 66, 78) * grey) / (white + grey)
    for cx, cy, s in S["clouds"]:
        x = (cx + 1.3 * t) % 120 - 15
        puff = oval(x, cy, 7 * s, 2.4 * s) | \
            oval(x - 4 * s, cy + 0.8 * s, 4.2 * s, 2 * s) | \
            oval(x + 2.6 * s, cy - 1.4 * s, 4.4 * s, 2.6 * s)
        k = np.clip((Y - (cy - 3 * s)) / (5 * s), 0, 1)[..., None]
        col = top * (1 - k) + low * k
        img[puff] = img[puff] * (1 - a) + col[puff] * a
        lum[puff] = 0.55


def farbank(img, lum, t):
    """the far bank: a line of village groves and two tin roofs"""
    X, Y = S["X"], S["Y"]
    top = 50.5 - 2.2 * np.abs(np.sin(X * 0.33)) - 1.4 * np.sin(X * 0.11 + 1)
    trees = (Y > top) & (Y < 57.5)
    col = mix(FAR, t) * (0.8 + 0.3 * S["grain"])[..., None]
    img[trees], lum[trees] = col[trees], 0.45
    for x in (58, 73):
        put(img, lum, box(x, 52.5, x + 4, 55), C(150, 150, 156), 0.5)
        put(img, lum, box(x + 0.6, 55, x + 3.4, 57.5), C(120, 86, 60), 0.4)


def river(img, lum, t):
    """the river: low in summer, swollen in the monsoon, a char of sand"""
    X, Y = S["X"], S["Y"]
    w = float(mix(RIVER, t))
    bot = 57.5 + 15 * w
    water = (Y >= 57.5) & (Y < bot)
    d = np.clip((Y - 57.5) / 15, 0, 1)[..., None]
    col = mix(WATER, t) * (1.08 - 0.25 * d) + mix(SKY_LO, t) * 0.1 * (1 - d)
    img[water], lum[water] = col[water], 0.45
    shine = water & (np.sin(X * 1.4 - t * 1.6 + np.sin(Y * 2.3) * 2) > 0.8)
    img[shine] = np.minimum(img[shine] * 1.2 + 24, 255)
    low = smooth((0.86 - w) / 0.18)            # the char shows at low water
    sand = oval(70, 57.5 + 5.5 * w, 13, 1.5) & water
    img[sand] = img[sand] * (1 - low) + C(222, 204, 160) * low
    return bot


def boat(img, lum, t):
    """a nouka crosses with the wind in its patched sail"""
    X, Y = S["X"], S["Y"]
    w = float(mix(RIVER, t))
    bx = 46 + 1.4 * t
    by = 57.5 + 9 * w + 0.4 * np.sin(t * 2.1)
    put(img, lum, oval(bx, by, 7.4, 1.4) & (Y > by + 1.2) & (Y < by + 3),
        mix(WATER, t) * 0.6, 0.3)                         # reflection
    put(img, lum, oval(bx, by - 0.6, 8.1, 2.8) & (Y > by - 1.4),
        C(40, 26, 18), 0.3)
    put(img, lum, oval(bx, by - 0.6, 7.5, 2.2) & (Y > by - 0.8),
        C(118, 74, 42), 0.5)                              # hull
    put(img, lum, line(bx + 0.4, by - 1, bx + 0.4, by - 15, 0.35),
        C(70, 50, 34), 0.4)                               # mast
    top = by - 14.6
    v = np.clip((Y - top) / 12.4, 0, 1)
    edge = bx + 0.9 + 8.6 * (0.78 + 0.22 * np.sin(np.pi * v))
    sail = (Y > top) & (Y < by - 2.2) & (X > bx + 0.9) & (X < edge)
    put(img, lum, sail, C(222, 194, 136), 0.7)
    patch = sail & (((X // 3) + (Y // 3.5)) % 5 == 0)
    put(img, lum, patch, C(196, 92, 62), 0.6)
    patch = sail & (((X // 3) + (Y // 3.5)) % 5 == 2)
    put(img, lum, patch, C(96, 126, 156), 0.6)
    put(img, lum, disc(bx - 5.6, by - 4.6, 0.9), C(90, 60, 40), 0.5)
    put(img, lum, line(bx - 5.6, by - 3.8, bx - 5.6, by - 1.2, 0.5),
        C(230, 230, 222), 0.6)                            # the boatman
    put(img, lum, line(bx - 5.2, by - 5, bx - 9.5, by + 2.5, 0.25),
        C(150, 120, 80), 0.5)                             # his pole


def field(img, lum, t, bot):
    """the near field: dry, flooded, green, golden, mustard, new green"""
    X, Y = S["X"], S["Y"]
    land = Y >= bot
    d = np.clip(Y - bot, 0, None)
    rows = 0.86 + 0.14 * np.sin(d ** 0.8 * 2.6)
    col = mix(FIELD, t) * rows[..., None]
    img[land], lum[land] = col[land], 0.5
    a = only(0, t)                                  # summer: dry cracks
    crack = land & (np.abs(np.sin(X * 0.8 + 2 * np.sin(Y * 0.41)) *
                           np.sin(Y * 0.9 + np.sin(X * 0.55))) < 0.06)
    img[crack] = img[crack] * (1 - 0.5 * a)
    m = only(1, t)                                  # monsoon: flooded
    wet = land & (np.sin(d * 2.8 + X * 0.15) > 0.55)
    img[wet] = img[wet] * (1 - 0.45 * m) + mix(WATER, t) * 0.45 * m
    g = only(4, t)                                  # winter: mustard
    dots = land & (S["grain"] > 0.72)
    img[dots] = img[dots] * (1 - g) + C(255, 240, 110) * g
    vx = (X - 45) / np.maximum(Y - 50, 1)           # field bunds, in depth
    bund = land & ((np.abs(np.sin(d ** 0.7 * 1.4)) < 0.1) |
                   (np.abs((vx * 3) % 1 - 0.5) < 0.05))
    img[bund] = img[bund] * 0.72
    path = land & (np.abs(X - 40 - d * 0.5 - 2 * np.sin(d * 0.15)) <
                   0.5 + d * 0.05)
    put(img, lum, path, C(172, 146, 104), 0.45)


def kash(img, lum, t, bot):
    """kash flowers: white plumes on the char and the bank in autumn"""
    a = only(2, t)
    if a < 0.02:
        return
    for n, (u, v) in enumerate(zip(*S["kash"])):
        if n % 2 == 0:                              # on the char
            x, y = 59 + 22 * u, 58.5 + 5.5 * float(mix(RIVER, t))
        else:                                       # on our bank
            x, y = 44 + 44 * u, bot + 1 + 3 * v
        h = (3.4 + 2 * v) * a
        lean = 1.2 + 0.7 * np.sin(t * 1.5 + x * 0.3)
        put(img, lum, line(x, y, x + lean * 0.5, y - h, 0.25),
            C(150, 170, 110), 0.5)
        put(img, lum, oval(x + lean, y - h, 1.6, 0.8), C(246, 246, 240),
            0.85)


def haystack(x, y):
    """a stack of rice straw after the harvest"""
    def draw(img, lum, t):
        Y = S["Y"]
        put(img, lum, oval(x, y, 4.3, 5.3) & (Y < y + 1.8),
            C(110, 78, 36), 0.4)
        stack = oval(x, y, 3.6, 4.6) & (Y < y + 1.2)
        put(img, lum, stack, C(224, 180, 84), 0.7)
        put(img, lum, stack & ((Y - y) % 1.6 < 0.5), C(184, 138, 58), 0.5)
        put(img, lum, line(x, y - 4.6, x, y - 6.6, 0.3), C(110, 80, 40),
            0.4)
    return draw


def fog(img, lum, t):
    """winter fog: thickest over the river, drifting slowly"""
    a = float(mix(FOG, t))
    if a < 0.02:
        return
    X, Y = S["X"], S["Y"]
    band = 0.35 + 0.65 * np.exp(-((Y - 58) / 16) ** 2)
    drift = 0.75 + 0.25 * np.sin(X * 0.09 + t * 0.4 + np.sin(Y * 0.15) * 2)
    k = np.clip(a * band * drift, 0, 0.9)[..., None]
    img[:] = img * (1 - k) + C(232, 234, 236) * k


def ducks(img, lum, t):
    """winter visitors: a V of ducks glides in and lands on the river"""
    a = only(4, t)
    if a < 0.05 or t < T_DUCKS[0]:
        return
    k = smooth((t - T_DUCKS[0]) / (T_DUCKS[1] - T_DUCKS[0]))
    after = max(t - T_DUCKS[1], 0)
    for j in range(9):
        r, side = (j + 1) // 2, (1 if j % 2 else -1)
        x0, y0 = -6 - 2.6 * r, 18 + side * 1.5 * r
        x1, y1 = 50 + 3.1 * j + 0.5 * after, 61.5 + (j % 3) * 1.3
        x, y = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k ** 1.5
        if k < 1:
            flap = 0.7 * np.abs(np.sin(t * 15 + j))
            spots(img, lum, [x - 0.8, x + 0.8], [y - flap, y - flap],
                  C(90, 80, 70), 0.5)
        spots(img, lum, [x], [y], C(70, 60, 52), 0.5)
        spots(img, lum, [x + 0.8], [y - 0.6], C(40, 110, 70), 0.6)


def tree(img, lum, t):
    """the shimul: a straight trunk and flat tiers of branches"""
    X, Y = S["X"], S["Y"]
    bark = C(104, 84, 70)
    half = 0.7 + 1.9 * np.clip((Y - 12) / 86, 0, 1)
    body = (Y > 11) & (Y < 99)
    put(img, lum, (np.abs(X - TRUNK) < half + 0.6) & body, C(50, 38, 30), .3)
    trunk = (np.abs(X - TRUNK) < half) & body
    root = (Y > 92) & (Y < 99) & (np.abs(X - TRUNK) < 2.6 + (Y - 92) * 0.8)
    put(img, lum, trunk | root, bark, 0.45)
    put(img, lum, trunk & (X > TRUNK + 0.2), bark * 1.3, 0.5)  # lit side
    for y, reach in TIERS:
        for s in (-1, 1):
            put(img, lum, line(TRUNK, y, TRUNK + s * reach, y - 2.6, 0.55),
                bark * 0.9, 0.45)
            put(img, lum, line(TRUNK + s * reach * 0.6, y - 1.6,
                               TRUNK + s * reach * 0.8, y - 5, 0.4),
                bark * 0.9, 0.45)
    f = float(mix(LEAVES, t))
    if f > 0.02:
        leaf = mix(LEAF, t)
        clumps = []
        for y, reach in TIERS:
            for s in (-1, 1):
                for u, r in ((0.3, 0.4), (0.62, 0.48), (0.92, 0.34)):
                    clumps.append((TRUNK + s * reach * u, y - 2.6 * u - 1.8,
                                   reach * r * f ** 0.5 + 0.6,
                                   (2.2 + 2.2 * r) * f ** 0.5 + 0.3))
        for cx, cy, rx, ry in clumps:
            put(img, lum, bush(cx, cy, rx + 0.8, ry + 0.7), leaf * 0.4, .35)
        for cx, cy, rx, ry in clumps:
            m = bush(cx, cy, rx, ry)
            shade = 0.85 + 0.3 * S["grain"] - 0.3 * (Y - cy) / ry
            img[m], lum[m] = (leaf * shade[..., None])[m], 0.6
    pods = only(0, t)                               # cotton pods, summer
    if pods > 0.05:
        burst = smooth((t - T_COTTON) / 0.4)
        col = C(120, 100, 60) * (1 - burst) + C(250, 250, 244) * burst
        for x, y, _ in S["buds"][::2]:
            put(img, lum, oval(x, y, 0.9, 0.6), col, 0.8)


def blossoms(img, lum, t):
    """red shimul flowers open on the bare branches, lowest tier first"""
    a = only(5, t)
    if a < 0.02:
        return 0
    n = 0
    for x, y, t0 in S["buds"]:
        k = smooth((t - t0) / 0.3) * a
        if k <= 0:
            continue
        n += 1
        put(img, lum, disc(x, y, 1.35 * k), C(110, 20, 24), 0.4)
        put(img, lum, disc(x, y, 1.0 * k), C(234, 42, 40), 0.9)
    return n


def cotton(img, lum, t):
    """the pods burst: kapok fluff drifts away on the summer wind"""
    a = only(0, t) * smooth((t - T_COTTON) / 0.5)
    if a < 0.15:
        return
    u, v, p = S["fluff"]
    age = ((t - T_COTTON) * 0.22 + p) % 1.0
    x = 8 + 34 * u + 46 * age
    y = 12 + 44 * v + 2.2 * np.sin(t * 1.3 + p * 9) + 5 * age
    spots(img, lum, x, y, C(252, 252, 246), 0.95 * a)


def rain(img, lum, t):
    """the monsoon: slanting rain driven by the same wind"""
    a = only(1, t)
    if a < 0.05:
        return
    u, v = S["rain"]
    n = int(len(u) * a)
    y = (v[:n] * 110 + 70 * t) % 110 - 4
    x = (u[:n] * 104 + 0.32 * y) % 96 - 3
    spots(img, lum, x - 0.35, y - 1.1, C(150, 160, 186), 0.5)
    spots(img, lum, x, y, C(200, 210, 230), 0.75)


def leaves(img, lum, t):
    """late autumn leaves, then spring petals, fall from the crown"""
    u, v, p = S["fall"]
    for a, col, t0 in ((only(3, t), C(226, 160, 52), 10.8),
                       (only(5, t) * smooth((t - 18.8) / 0.8),
                        C(226, 40, 44), 18.8)):
        if a < 0.1:
            continue
        age = (t - t0 + p * 6) % 6
        y = 14 + 40 * v + 7 * age
        x = TRUNK + (u - 0.5) * 40 + 1.8 * np.sin(age * 2.2 + p * 7) \
            + 1.6 * age
        keep = y < 100
        spots(img, lum, x[keep], y[keep], col, 0.8)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    farbank(img, lum, t)
    bot = river(img, lum, t)
    boat(img, lum, t)
    field(img, lum, t, bot)
    kash(img, lum, t, bot)
    for i, (x, y) in enumerate(((60, 86), (72, 93), (83, 84))):
        typed_in(img, lum, t, f"stack{i}", haystack(x, y))
    fog(img, lum, t)
    ducks(img, lum, t)
    tree(img, lum, t)
    blossoms(img, lum, t)
    cotton(img, lum, t)
    rain(img, lum, t)
    leaves(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth(t / 0.6) * smooth((DURATION - t) / 0.8)
    i, f = ritu(t)
    i = min(i + int(f > 0.5), 5)
    day = int(1 + 364 * min(t / (6 * SEASON), 1))
    hud = [f"ritu {i + 1}/6 {NAMES[i]}", MONTHS[i], f"day {day}/365"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
