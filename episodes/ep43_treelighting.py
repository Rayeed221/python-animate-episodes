"""ep 43 - a square lights its tree. Electric tree lights date from 1882."""
import numpy as np

# A town square on a winter night. The big spruce waits in the dark,
# then one long string of bulbs switches on from the bottom up, the star
# bursts on, the windows and the market follow, and the colours start to
# chase up the tree while the snow comes down harder.
TITLE = "ASCII Tree Lighting"
STYLE = "scene"
DURATION = 24.0
FPS = 30
ACCENT = (255, 206, 110)      # bulb gold
GLOW = 0.45
MUSIC = {"seed": 613, "mode": "bright"}

LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0
H = 106.0
WARM = np.array([255, 196, 120])
T_LIGHTS = (1.0, 2.0)         # bulbs switch on, bottom to top
T_STAR = 3.0                  # the star on top bursts on
T_WINDOWS = (4.5, 2.5)        # the square's windows light in a wave
T_STRINGS = (6.5, 2.0)        # string lights over the market
T_STALLS = 9.0                # the market stalls open
T_CHASE = 12.5                # the colours start to chase upwards
T_LAMPS = 5.5                 # the old street lamps warm up
TREE = (45.0, 89.0, 25.0)     # x, base y, top y
BULBS = 150
SPIRAL = 6.0                  # turns of the light string
CHIMNEYS = ((8, 31), (37, 19), (68, 25), (84, 29))   # x, top y
LAMPS = (21.0, 69.0)          # x of the two street lamps
CHILD = 63.0                  # x of the child on a parent's shoulders
S = {}

FOCUS = [(0.0, "night_sky"), (0.3, "tree"), (1.0, "fairy_lights"),
         (2.0, "garland"), (3.0, "star"), (4.5, "windows"),
         (5.5, "street_lamps"), (6.5, "string_lights"), (9.0, "stalls"),
         (10.5, "chimney_smoke"), (12.5, "colour_chase"),
         (15.0, "child"), (21.5, "frame")]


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


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(613)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["stars"] = (rng.uniform(2, 88, 30), rng.uniform(2, 22, 30),
                  rng.uniform(0, 6.3, 30))
    S["snow"] = (rng.uniform(0, W, 120), rng.uniform(0, H, 120),
                 rng.uniform(4, 8, 120), rng.uniform(0, 6.3, 120))
    s = np.linspace(0, 1, BULBS)                 # a helix around the cone
    y = TREE[1] - 2 - s * (TREE[1] - TREE[2] - 5)
    ang = s * SPIRAL * 2 * np.pi
    S["bulbs"] = (TREE[0] + 0.9 * half_width(y) * np.sin(ang), y,
                  np.cos(ang), s)
    s = np.linspace(0, 1, 900)                   # the wire between bulbs
    y = TREE[1] - 2 - s * (TREE[1] - TREE[2] - 5)
    ang = s * SPIRAL * 2 * np.pi
    S["wire"] = (TREE[0] + 0.9 * half_width(y) * np.sin(ang), y,
                 np.cos(ang), s)
    S["smoke"] = (rng.uniform(0, 1, 40), rng.uniform(0, 6.3, 40))
    S["baubles"] = ((38, 76, 1.3, (200, 40, 50)), (52, 80, 1.3,
                    (230, 180, 60)), (42, 60, 1.1, (70, 110, 220)),
                    (49, 50, 1.0, (200, 40, 50)), (45, 68, 1.2,
                    (236, 236, 240)), (36, 84, 1.2, (70, 110, 220)),
                    (55, 86, 1.2, (200, 40, 50)), (46, 40, 0.9,
                    (230, 180, 60)))


def half_width(y):
    """the cone widens downwards in four layered tiers"""
    s = np.clip((y - TREE[2]) / (TREE[1] - TREE[2]), 0, 1)
    return (2 + 19 * s) * (0.66 + 0.34 * ((s * 4) % 1))


def night_sky(img, lum, t):
    y = np.clip(S["Y"] / 60, 0, 1)[..., None]
    img[:] = C(6, 10, 34) * (1 - y) + C(26, 30, 74) * y
    lum[:] = 0.3
    sx, sy, ph = S["stars"]
    for x, yy, p in zip(sx, sy, ph):
        b = 0.4 + 0.6 * np.sin(t * 1.7 + p) ** 2
        put(img, lum, disc(x, yy, 0.5), C(220, 228, 255) * b, b)


def square(img, lum, t):
    X, Y = S["X"], S["Y"]
    lit = smooth((t - T_LIGHTS[0]) / T_LIGHTS[1])
    houses = ((0, 15, 38, (52, 92, 100)), (15, 30, 30, (134, 100, 62)),
              (30, 45, 26, (122, 70, 82)), (45, 61, 28, (140, 130, 112)),
              (61, 76, 32, (62, 72, 112)), (76, 90, 36, (120, 80, 60)))
    for x0, x1, top, col in houses:
        mid = (x0 + x1) / 2
        roof = top - 7 * (1 - np.abs(X - mid) / ((x1 - x0) / 2))
        body = (X >= x0) & (X < x1) & (Y > roof) & (Y < 86)
        put(img, lum, body, C(*col) * (0.45 + 0.2 * lit), 0.35)
        put(img, lum, body & (Y < roof + 1.4), C(220, 228, 246), 0.8)
    ground = Y > 84 + 0.5 * np.sin(X / 5)
    pool = np.exp(-(np.hypot(X - TREE[0], (Y - 92) * 2) / 26) ** 2)
    snow = C(84, 94, 146) + (lit * pool)[..., None] * (WARM * 0.9 - 84)
    put(img, lum, ground, snow[ground], 0.5)


def windows(img, lum, t):
    k = 0
    for x0, x1, top in ((0, 15, 38), (15, 30, 30), (30, 45, 26),
                        (45, 61, 28), (61, 76, 32), (76, 90, 36)):
        for wy in np.arange(top + 4, 72, 9):
            for wx in np.arange(x0 + 3, x1 - 3, 6):
                on = smooth((t - T_WINDOWS[0] - k * 0.07) / 0.3)
                col = C(30, 34, 64) + on * (C(255, 198, 108) - 30)
                put(img, lum, box(wx, wy, wx + 2.4, wy + 3.4), col,
                    0.3 + 0.6 * on)
                k += 1
    S["windows"] = k


def tree(img, lum, t):
    X, Y = S["X"], S["Y"]
    cx, base, top = TREE
    inside = (Y > top) & (Y < base) & (np.abs(X - cx) < half_width(Y))
    edge = inside & ~((Y > top + 1.2) & (Y < base - 1) & (
        np.abs(X - cx) < half_width(Y) - 1.0))
    needles = 0.8 + 0.2 * S["grain"] - 0.25 * ((X - cx) < -4)
    lit = smooth((t - T_LIGHTS[0]) / (T_LIGHTS[1] + 1))
    green = C(26, 84, 52) * needles[..., None]
    glow = lit * 0.16 * np.exp(-np.abs(X - cx) / 9)[..., None]
    green = green + glow * (WARM - green)
    s = np.clip((Y - top) / (base - top), 0, 1)
    shade = 1 - 0.35 * smooth(((s * 4) % 1 - 0.55) / 0.4)   # tier undersides
    green = green * shade[..., None]
    put(img, lum, inside, green[inside], 0.5)
    put(img, lum, edge, C(12, 40, 28), 0.35)
    tip = inside & ((s * 4) % 1 > 0.88) & (
        np.abs(X - cx) > 0.62 * half_width(Y))
    put(img, lum, tip, C(214, 226, 244), 0.8)          # snow on the tiers
    put(img, lum, box(cx - 2, base - 1, cx + 2, base + 2), C(90, 56, 32),
        0.4)
    put(img, lum, box(cx - 6, base + 1, cx + 6, base + 5), C(124, 52, 40),
        0.5)


def baubles(img, lum, t):
    """glass balls catch the light of the bulbs around them"""
    lit = smooth((t - T_LIGHTS[0]) / T_LIGHTS[1])
    for k, (x, y, r, col) in enumerate(S["baubles"]):
        b = 0.55 + lit * (0.35 + 0.1 * np.sin(t * 1.3 + k))
        put(img, lum, disc(x, y, r + 0.45), C(14, 30, 22), 0.3)
        put(img, lum, disc(x, y, r), C(*col) * b, 0.7)
        put(img, lum, disc(x - 0.4, y - 0.5, 0.35), C(255, 250, 235) * b,
            0.9)


def garland(img, lum, t):
    """a thin gold wire winds up the tree under the bulbs"""
    wx, wy, front, s = S["wire"]
    keep = front > -0.1
    col = np.floor(wx[keep] * S["cols"] / W).astype(int)
    row = np.floor(wy[keep] * S["rows"] / H).astype(int)
    ok = (col >= 0) & (col < S["cols"]) & (row >= 0) & (row < S["rows"])
    lit = smooth((t - T_LIGHTS[0]) / T_LIGHTS[1])
    img[row[ok], col[ok]] = C(96, 80, 40) + lit * C(80, 60, 20)
    lum[row[ok], col[ok]] = 0.45


def colour_chase(t):
    """after T_CHASE the colours run up the string"""
    return int(max(0.0, t - T_CHASE) * 8)


def fairy_lights(img, lum, t):
    """one string of bulbs switches on from the bottom of the helix up"""
    bx, by, front, s = S["bulbs"]
    on = (t - T_LIGHTS[0]) / T_LIGHTS[1]       # 0..1 of the way up
    cols = (C(255, 226, 160), C(255, 70, 60), C(255, 190, 60),
            C(120, 230, 120), C(110, 160, 255))
    shift = colour_chase(t)
    shown = np.less_equal(s, on) & np.greater_equal(front, -0.25)
    for k in np.flatnonzero(shown):            # the far side stays hidden
        b = (0.6 + 0.4 * front[k]) * (0.75 + 0.25 * np.sin(t * 3 + k))
        col = cols[(k - shift) % 5] * b                # runs upwards
        halo = disc(bx[k], by[k], 1.7)
        img[halo] = img[halo] + 0.35 * (col - img[halo])
        put(img, lum, disc(bx[k], by[k], 0.95), col, 1.0)
    pool = smooth(on) * 0.35 * np.exp(
        -(np.hypot(S["X"] - TREE[0], S["Y"] - 62) / 22) ** 2)
    img[:] = img + pool[..., None] * (WARM - img)


def star(img, lum, t):
    X, Y = S["X"], S["Y"]
    on = smooth((t - T_STAR) / 0.3)
    cx, cy = TREE[0], TREE[2] - 1.5
    r = np.hypot(X - cx, Y - cy)
    a = np.arctan2(Y - cy, X - cx) + np.pi / 2
    shape = r < 1.3 + 1.9 * np.abs(np.cos(2.5 * a)) ** 3
    burst = on * np.exp(-max(0.0, t - T_STAR) / 0.8)
    halo = ((0.25 * on + 0.6 * burst) * np.exp(-(r / 8) ** 2))[..., None]
    img[:] = img + halo * (C(255, 230, 150) - img)
    put(img, lum, shape, C(120, 100, 50) + on * (C(255, 238, 150) - 120),
        0.5 + 0.5 * on)


def string_lights(img, lum, t):
    X, Y = S["X"], S["Y"]
    for k, (x0, x1, y0) in enumerate(((0, 26, 44), (64, 90, 44))):
        on = smooth((t - T_STRINGS[0] - k * 0.8) / 0.4)
        sag = y0 + 5 * (1 - ((X - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2)
        put(img, lum, (np.abs(Y - sag) < 0.45) & (X > x0) & (X < x1),
            C(30, 30, 40), 0.3)
        for j, x in enumerate(np.linspace(x0 + 2, x1 - 2, 8)):
            y = y0 + 5 * (1 - ((x - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2)
            b = on * (0.7 + 0.3 * np.sin(t * 2.6 + j))
            put(img, lum, disc(x, y + 0.9, 0.7),
                C(60, 50, 40) + b * (C(255, 214, 140) - 60), 0.4 + 0.6 * b)


def stalls(img, lum, t):
    on = smooth((t - T_STALLS) / 0.5)
    for x0 in (3, 70):
        put(img, lum, box(x0, 77, x0 + 17, 90), C(92, 60, 38), 0.4)
        put(img, lum, box(x0 + 1.5, 80, x0 + 15.5, 86),
            C(40, 30, 30) + on * (C(255, 186, 100) - 40), 0.4 + 0.5 * on)
        stripe = (np.floor((S["X"] - x0) / 2.1) % 2)[..., None]
        awn = box(x0 - 1, 73, x0 + 18, 77.5)
        col = np.where(stripe > 0, C(200, 50, 48), C(236, 230, 220))
        put(img, lum, awn, (col * (0.6 + 0.4 * on))[awn], 0.6)
        put(img, lum, box(x0 - 1, 72, x0 + 18, 73.2), C(226, 232, 248),
            0.8)                                   # snow on the awning
        for j in range(4):                          # goods on the counter
            gx = x0 + 3 + j * 3.4
            put(img, lum, disc(gx, 85.2, 0.9) & (S["Y"] < 86),
                C(*((210, 90, 60), (240, 200, 90), (150, 90, 50),
                    (220, 60, 70))[j]) * (0.4 + 0.6 * on), 0.6)


def street_lamps(img, lum, t):
    """two iron lamps warm up slowly, like old gas lamps"""
    X, Y = S["X"], S["Y"]
    on = smooth((t - T_LAMPS) / 1.5)
    for k, x in enumerate(LAMPS):
        put(img, lum, box(x - 0.5, 62, x + 0.5, 92), C(20, 22, 30), 0.3)
        put(img, lum, box(x - 1.6, 58, x + 1.6, 62.5), C(26, 26, 34), 0.3)
        flick = 0.92 + 0.08 * np.sin(t * 7 + k) * np.sin(t * 3.1 + 2 * k)
        cone = np.exp(-(np.hypot(X - x, (Y - 60) * 0.8) / 10) ** 2)
        img[:] = img + (on * 0.3 * cone)[..., None] * (WARM - img)
        put(img, lum, box(x - 1.1, 59, x + 1.1, 62),
            C(60, 50, 40) + on * flick * C(195, 165, 110), 0.4 + 0.6 * on)


def chimney_smoke(img, lum, t):
    """smoke rises from the chimneys and drifts to the right"""
    ph, wob = S["smoke"]
    for k, (x, top) in enumerate(CHIMNEYS):
        put(img, lum, box(x - 1.2, top - 3, x + 1.2, top + 2),
            C(70, 46, 40), 0.35)
        for j in range(10):
            a = (t * 0.12 + ph[k * 10 + j]) % 1          # age 0..1
            px = x + 6 * a ** 1.4 + 0.8 * np.sin(t + wob[k * 10 + j])
            py = top - 3 - 16 * a
            c = C(120, 124, 150) * (1 - a) + C(40, 44, 80) * a
            put(img, lum, disc(px, py, 0.6 + 1.2 * a), c, 0.4 * (1 - a))


def child(img, lum, t):
    """a child on a parent's shoulders waves at the tree"""
    lit = smooth((t - T_LIGHTS[0]) / T_LIGHTS[1])
    x, y = CHILD, 93.0
    coat = C(60, 30, 34) + lit * C(140, 50, 40)          # red coat, lit
    put(img, lum, box(x - 1.8, y, x + 1.8, y + 4), coat, 0.45)
    put(img, lum, disc(x, y - 1.3, 1.5), C(210, 160, 130) * (0.4 + lit / 2),
        0.5)                                             # face
    put(img, lum, disc(x, y - 2.9, 1.3), C(60, 140, 90) * (0.5 + lit / 2),
        0.6)                                             # green bobble hat
    put(img, lum, disc(x, y - 4.3, 0.6), C(236, 236, 240), 0.8)
    wave = 0.6 * np.sin(t * 5) * smooth((t - 15) / 0.5)
    for d in np.linspace(0, 3.2, 7):                    # the waving arm
        put(img, lum, disc(x + 1.5 + d * 0.3 + wave * d / 3.2,
                           y - d, 0.5), coat, 0.45)


def people(img, lum, t):
    lit = smooth((t - T_LIGHTS[0]) / T_LIGHTS[1])
    X, Y = S["X"], S["Y"]
    body = np.zeros_like(X, bool)
    heads = np.zeros_like(X, bool)
    for k, x in enumerate(np.arange(2, 92, 5.2)):
        y = 99 + 1.6 * np.sin(k * 2.3)
        body |= ((X - x) / 3.4) ** 2 + ((Y - y - 4) / 3.2) ** 2 < 1
        body |= box(x - 3.4, y + 4, x + 3.4, 107)
        heads |= disc(x, y - 0.6, 1.9)
        hat = (C(190, 50, 50), C(60, 120, 90), C(220, 180, 70))[k % 3]
        put(img, lum, disc(x, y - 2.4, 1.2), hat * (0.5 + 0.5 * lit), 0.5)
    crowd = (body | heads) & ~disc(0, 0, 0)
    put(img, lum, crowd & ~(heads & (Y < 97.5)), C(16, 18, 34), 0.25)
    rim = crowd & ~np.roll(crowd, 1, axis=0)           # backlit edge
    put(img, lum, rim, C(40, 30, 40) + lit * C(150, 100, 50), 0.4)


def snowfall(img, lum, t):
    sx, sy, v, ph = S["snow"]
    n = 60 + int(60 * smooth((t - T_CHASE) / 2))   # it snows harder
    y = (sy + v * t) % H
    x = sx + 1.3 * np.sin(t * 0.8 + ph)
    for a, b in zip(x[:n], y[:n]):
        put(img, lum, disc(a, b, 0.45), C(236, 240, 255), 0.8)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    night_sky(img, lum, t)
    square(img, lum, t)
    windows(img, lum, t)
    string_lights(img, lum, t)
    stalls(img, lum, t)
    chimney_smoke(img, lum, t)
    street_lamps(img, lum, t)
    tree(img, lum, t)
    garland(img, lum, t)
    baubles(img, lum, t)
    fairy_lights(img, lum, t)            # glows after the lighting
    star(img, lum, t)
    people(img, lum, t)
    child(img, lum, t)
    snowfall(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.35 + 0.65 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    on = int(BULBS * np.clip((t - T_LIGHTS[0]) / T_LIGHTS[1], 0, 1))
    lit = int(S["windows"] * np.clip((t - T_WINDOWS[0]) / T_WINDOWS[1], 0, 1))
    hud = [f"bulbs {on}/{BULBS}", f"windows {lit}/{S['windows']}",
           f"star {'on' if t > T_STAR else 'off'}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
