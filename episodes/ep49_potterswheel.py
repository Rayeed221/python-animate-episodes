"""ep 49 - a lump of clay becomes a vase. Water lets its plates slide."""
import numpy as np

# Blockout for the 11 Dec board, slot 1 option B: composition, palette,
# focal subject and first beats. The full scene is built after approval.
TITLE = "ASCII Potter's Wheel"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (240, 146, 84)       # status dot and time stamp
GLOW = 0.28                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 691, "mode": "minor"}    # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
CX, BASE = 40.0, 72.0         # middle of the wheel, top of the wheel head
T_CENTRE = (0.6, 3.0)         # cone up, cone down: the clay runs true
T_OPEN = (3.0, 5.0)           # the middle is opened
T_PULL = (5.0, 11.0)          # walls pulled up: taller and thinner
T_SHAPE = (11.0, 15.0)        # a round belly, a narrow neck, a flared lip
T_BAND = (15.5, 18.5)         # a brush held still paints a perfect ring
T_STOP = (19.0, 21.5)         # the wheel slows down and stops
T_SUN = (1.0, 14.0)           # the winter sun climbs over the hill
RPM = 30                      # wheel speed while throwing
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "wall"), (0.6, "centre"), (3.0, "opening"),
         (5.0, "pull"), (9.0, "stove"), (11.0, "belly"),
         (15.5, "band"), (21.5, "frame")]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def stage(t, ab):
    return smooth((t - ab[0]) / (ab[1] - ab[0]))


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


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(691)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["snow"] = (rng.uniform(52, 76, 24), rng.uniform(0, 30, 24),
                 rng.uniform(1.5, 3.0, 24), rng.uniform(0, 6.3, 24))
    S["dust"] = (rng.uniform(0, 1, 26), rng.uniform(-5, 5, 26),
                 rng.uniform(0, 6.3, 26))


def sunrise(t):
    return stage(t, T_SUN)


def spin(t):
    """angle the wheel has turned: steady, then easing to a stop"""
    a, b = T_STOP
    x = np.clip((t - a) / (b - a), 0, 1)
    w = RPM * 2 * np.pi / 60               # turns per second, in radians
    return w * (min(t, a) + (b - a) * (x - x ** 3 + 0.5 * x ** 4))


def wall(img, lum, t):
    X, Y = S["X"], S["Y"]
    img[:] = C(150, 166, 138) + 14 * (S["grain"][..., None] - 0.5)
    lum[:] = 0.35
    row = np.floor(Y / 2.6)
    mortar = (Y % 2.6 < 0.4) | ((X + 3.2 * (row % 2)) % 6.4 < 0.4)
    put(img, lum, mortar & (Y < 88), C(124, 138, 114), 0.3)
    put(img, lum, box(0, 88, 90, 106), C(126, 88, 58), 0.4)      # floor
    put(img, lum, box(0, 88, 90, 106) & (Y % 4.5 < 0.5),
        C(92, 62, 40), 0.3)
    for y in (26, 48):                                           # shelves
        put(img, lum, box(1, y, 31, y + 1.8), C(132, 86, 52), 0.5)
        put(img, lum, box(1, y + 1.8, 31, y + 2.4), C(84, 52, 32), .3)
    for x, base, w, h, col in ((7, 26, 3.4, 10, C(220, 206, 186)),
                               (15.5, 26, 5.4, 5, C(214, 198, 178)),
                               (24, 26, 3.8, 8, C(224, 210, 190)),
                               (7.5, 48, 4.6, 8, C(196, 98, 60)),
                               (16.5, 48, 3.4, 12, C(186, 90, 54)),
                               (25, 48, 3.0, 6, C(204, 108, 66))):
        shelf_pot(img, lum, x, base, w, h, col)


def shelf_pot(img, lum, cx, base, w, h, col):
    """a finished pot: pale ones wait to dry, red ones came from the kiln"""
    X, Y = S["X"], S["Y"]
    k = np.clip((base - Y) / h, 0, 1)
    r = w * (0.62 + 0.4 * np.sin(np.pi * np.clip(k / 0.8, 0, 1)))
    r = r - 0.35 * w * smooth((k - 0.7) / 0.2)
    m = (np.abs(X - cx) < r) & (Y < base) & (Y > base - h)
    q = np.clip((X - cx) / np.maximum(r, 0.1), -1, 1)
    shade = 0.62 + 0.3 * np.sqrt(1 - q * q) + 0.12 * q
    put(img, lum, m, C(60, 40, 30), 0.3)
    inner = m & (np.abs(X - cx) < r - 0.5)
    img[inner] = (col * shade[..., None])[inner]
    lum[inner] = 0.6


def window(img, lum, t):
    """snowy hills outside; the low December sun comes up"""
    X, Y = S["X"], S["Y"]
    d = sunrise(t)
    pane = box(52, 10, 76, 40)
    y = np.clip((Y - 10) / 30, 0, 1)[..., None]
    dawn = C(52, 70, 128) * (1 - y) + C(170, 120, 140) * y
    morn = C(126, 172, 230) * (1 - y) + C(252, 210, 156) * y
    sky = dawn * (1 - d) + morn * d
    img[pane], lum[pane] = sky[pane], 0.3 + 0.4 * d
    sy = 40 - 16 * d
    halo = pane & disc(70, sy, 6.5)
    img[halo] = img[halo] * (1 - 0.4 * d) + C(255, 220, 150) * 0.4 * d
    put(img, lum, pane & disc(70, sy, 3.0), C(255, 228, 150), 0.6 + .4 * d)
    hill = pane & (Y > 33 + 2.2 * np.sin(X * 0.33))
    put(img, lum, hill, C(150, 164, 200) + d * C(80, 72, 50), 0.6)
    for x, h in ((55.5, 9), (60, 12), (71.5, 10), (74.5, 7)):
        sway = 0.3 * np.sin(t * 1.3 + x)
        tree = (Y > 37 - h) & (Y < 37) & \
            (np.abs(X - x - sway * (37 - Y) / h) < (Y - 37 + h) * 0.32)
        put(img, lum, pane & tree, C(30, 66, 58), 0.4)
        put(img, lum, pane & tree & (Y % 3 < 0.8), C(220, 230, 244), 0.7)
    for x, y0, v, p in zip(*S["snow"]):
        yy = 10 + (y0 + v * t) % 30
        put(img, lum, pane & disc(x + 0.6 * np.sin(t + p), yy, 0.4),
            C(244, 246, 255), 0.8)
    bars = pane & ((np.abs(X - 64) < 0.6) | (np.abs(Y - 25) < 0.6))
    put(img, lum, (box(50, 8, 78, 42) & ~pane) | bars, C(120, 80, 52), .45)
    put(img, lum, box(48.5, 41, 79.5, 43.5), C(150, 104, 66), 0.5)


def stove(img, lum, t):
    """a little iron stove keeps the studio warm"""
    put(img, lum, box(80, 0, 83.5, 61), C(40, 38, 42), 0.3)       # pipe
    put(img, lum, box(66, 61, 86, 85) | oval(76, 61.5, 10, 2.5),
        C(46, 42, 48), 0.35)
    put(img, lum, box(66, 64.4, 86, 65.4), C(90, 86, 92), 0.45)
    put(img, lum, box(69.5, 67.5, 82.5, 79.5), C(20, 14, 14), 0.2)
    for x in (67.5, 84.5):
        put(img, lum, box(x - 1, 85, x + 1, 90), C(40, 38, 42), 0.3)


def fire(img, lum, t):
    X, Y = S["X"], S["Y"]
    door = box(70, 68, 82, 79)
    h = 6.5 + 2.2 * np.sin(X * 1.3 + t * 7) * np.sin(X * 0.7 - t * 5)
    flame = door & (Y > 79 - h)
    k = np.clip((79 - Y) / 9, 0, 1)[..., None]
    col = C(255, 232, 130) * (1 - k) + C(236, 84, 30) * k
    img[flame], lum[flame] = col[flame], 0.95
    put(img, lum, door & (Y > 77.5), C(255, 150, 60), 0.9)        # embers


def wheel(img, lum, t):
    """the splash pan, the turning wheel head and the motor box"""
    X, Y = S["X"], S["Y"]
    put(img, lum, box(CX - 12, BASE + 4, CX + 12, BASE + 18),
        C(64, 92, 118), 0.45)
    put(img, lum, box(CX - 10, BASE + 7, CX + 10, BASE + 15),
        C(84, 116, 144), 0.5)
    for x in (CX - 10, CX + 9):
        put(img, lum, box(x, BASE + 18, x + 2, BASE + 26), C(50, 56, 66), .3)
    put(img, lum, box(CX + 14, BASE + 22, CX + 24, BASE + 25),
        C(54, 54, 60), 0.35)                                 # foot pedal
    put(img, lum, oval(CX, BASE + 3.4, 21, 5.4), C(40, 50, 64), 0.3)
    put(img, lum, oval(CX, BASE + 3.4, 20.2, 4.8), C(70, 90, 112), 0.45)
    put(img, lum, oval(CX, BASE + 2.0, 17.4, 3.2), C(54, 66, 82), 0.35)
    head = oval(CX, BASE + 0.9, 15, 2.4)
    put(img, lum, head, C(182, 186, 192), 0.7)
    q = np.clip((X - CX) / 15, -1, 1)
    tick = np.sin(6 * (np.arcsin(q) - spin(t))) > 0.85
    put(img, lum, head & tick & (Y > BASE + 0.9), C(110, 114, 122), 0.5)
    stool = box(5, 72, 21, 74)
    put(img, lum, stool, C(140, 96, 60), 0.5)
    for x in (6.5, 18.5):
        put(img, lum, box(x - 0.8, 74, x + 0.8, 88), C(110, 74, 46), 0.4)
    put(img, lum, oval(13, 70, 5.2, 2.9) & (S["Y"] > 69.6),
        C(196, 104, 64), 0.6)                                # water bowl
    put(img, lum, oval(13, 69.8, 4.6, 1.2), C(80, 124, 146), 0.6)
    put(img, lum, box(11.5, 68.2, 14.8, 69.8), C(240, 206, 84), 0.8)


def centre(t):
    """cone up, then back down: the lump runs true on the wheel"""
    return np.sin(np.pi * stage(t, T_CENTRE))


def opening(t):
    """the thumbs press a well into the middle"""
    return stage(t, T_OPEN)


def pull(t):
    """the same clay climbs: taller walls must be thinner walls"""
    return stage(t, T_PULL)


def belly(k):
    """bulge the middle, pinch the neck, flare the lip"""
    bulge = 4.8 * np.sin(np.pi * np.clip(k / 0.78, 0, 1)) ** 1.3
    neck = 3.6 * smooth((k - 0.6) / 0.2)
    lip = 2.6 * smooth((k - 0.9) / 0.08)
    return bulge - neck + lip


def profile(t):
    """the outer radius of the clay on every row of the screen"""
    Y = S["Y"]
    c, o, p = centre(t), opening(t), pull(t)
    s = stage(t, T_SHAPE)
    h = 9 + 9 * c + 25 * p
    k = np.clip((BASE - Y) / h, 0, 1)
    dome = (1 - k ** 1.8) ** 0.55
    r = (10.5 - 3 * c) * (dome * (1 - o) + o) - 2.8 * p + s * belly(k)
    inside = (Y <= BASE) & (Y >= BASE - h)
    return np.where(inside, np.maximum(r, 0), 0), h, k


def clay(img, lum, t):
    """wet clay, lit from the window, turning with the wheel"""
    X, Y = S["X"], S["Y"]
    r, h, k = profile(t)
    body = r > 0.2
    q = np.clip((X - CX) / np.maximum(r, 0.1), -1, 1)
    body = body & (np.abs(X - CX) < r)
    light = 0.5 + 0.4 * np.sqrt(1 - q * q) + 0.16 * q
    rings = 0.06 * np.sin((BASE - Y) * 2.4)             # throwing lines
    marks = 0.05 * np.sin(4 * (np.arcsin(q) - spin(t)) + Y * 0.4)
    wet = C(170, 104, 70) * (light + rings + marks)[..., None]
    shine = np.exp(-((q - 0.55) / 0.12) ** 2)[..., None]
    col = wet + shine * C(90, 70, 56)
    edge = (np.abs(X - CX) < r + 0.6) & (r > 0.2)
    put(img, lum, edge, C(70, 40, 28), 0.3)
    img[body], lum[body] = col[body], 0.7
    band(img, lum, t, r, k, q)
    o = opening(t)
    if o > 0.15:                                       # the open rim
        top = BASE - h
        rt = (10.5 - 3 * centre(t)) * o - 2.8 * pull(t) + \
            stage(t, T_SHAPE) * belly(1.0)
        wall_ = 3.0 - 1.9 * pull(t)
        put(img, lum, oval(CX, top, rt, 0.26 * rt + 0.3),
            C(196, 128, 92), 0.7)
        hole = oval(CX, top, max(rt - wall_, 0.5) * o,
                    0.26 * max(rt - wall_, 0.5) * o + 0.1)
        put(img, lum, hole, C(66, 38, 26), 0.3)
    return h


def band(img, lum, t, r, k, q):
    """the brush stays still and the turning pot paints the ring"""
    if t < T_BAND[0]:
        return
    tip = np.arcsin(0.7)                     # where the brush touches
    cover = min(spin(t) - spin(T_BAND[0]), 2 * np.pi)
    here = np.arcsin(q) - spin(t)            # each spot, on the pot
    phi = (tip - spin(T_BAND[0]) - here) % (2 * np.pi)
    m = (r > 0.2) & (np.abs(S["X"] - CX) < r) & (np.abs(k - 0.42) < 0.05)
    put(img, lum, m & (phi < cover), C(44, 64, 156), 0.6)
    if t < T_BAND[1]:                        # the brush, held still
        ring = m & (np.abs(q - 0.7) < 0.08)
        y = S["Y"][ring].mean() if ring.any() else BASE - 20
        x = CX + 0.7 * r[ring].max() if ring.any() else CX + 8
        put(img, lum, box(x, y - 0.6, x + 9, y + 0.6), C(150, 100, 60), .6)
        put(img, lum, box(x - 0.8, y - 1, x + 1.2, y + 1),
            C(30, 44, 120), 0.6)


def lighting(img, t):
    X, Y = S["X"], S["Y"]
    d = sunrise(t)
    flick = 0.9 + 0.1 * np.sin(t * 9) * np.sin(t * 5.3)
    L = 0.58 + 0.3 * d
    L = L + 0.34 * flick * np.exp(-np.hypot(X - 76, Y - 74) / 16)
    across = (X - 64) * 0.83 + (Y - 25) * 0.55        # the sunbeam
    L = L + 0.22 * d * np.exp(-(across / 7) ** 2) * (Y > 40)
    L = np.clip(L, 0, 1.3)[..., None]
    room = ~box(52, 10, 76, 40)
    img[room] = (img * L)[room]


def dust(img, lum, t):
    d = sunrise(t)
    if d < 0.1:
        return
    for a, off, p in zip(*S["dust"]):
        x = 64 - a * 40 + 0.9 * np.sin(t * 0.5 + p)
        y = 25 + a * 40 * 0.66 + off + np.sin(t + p)
        put(img, lum, disc(x, y, 0.35), C(255, 236, 196) * d, d)


def spray(img, lum, t):
    """slip flies off the edge of the wheel, along its direction of turn"""
    go = 1 - stage(t, T_STOP)
    for i in range(7):
        a = (t * 1.6 + i / 7) % 1
        x, y = CX + 15 + 10 * a, BASE + 0.5 - 2 * a + 7 * a * a
        put(img, lum, disc(x, y, 0.4) & (go > 0.3), C(120, 74, 50), 0.4)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    wall(img, lum, t)
    window(img, lum, t)
    stove(img, lum, t)
    wheel(img, lum, t)
    h = clay(img, lum, t)
    spray(img, lum, t)
    lighting(img, t)
    fire(img, lum, t)
    dust(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth(t / 0.6) * smooth((DURATION - t) / 0.8)
    rpm = int(RPM * (1 - stage(t, T_STOP)))
    o, p = opening(t), pull(t)
    wall_ = f"wall {int(24 - 17 * p)} mm" if o > 0.5 else "wall solid"
    hud = [f"wheel {rpm} rpm", f"height {h:.0f} cm", wall_, "clay 2.0 kg"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
