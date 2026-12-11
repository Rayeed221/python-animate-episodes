"""ep 50 - a tea stall opens on a foggy night. Steam is invisible at first."""
import numpy as np

# A Dhaka tea stall on a winter night: the shutter goes up, the stove is
# lit, the kettle boils, the glasses fill and a rickshaw stops for tea.
TITLE = "ASCII Tea Stall at Night"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 190, 100)      # status dot and time stamp
GLOW = 0.40                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 709, "mode": "bright"}   # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
T_BULB = 0.3                  # the stall's bulb clicks on
T_FIRE = 0.8                  # the clay stove is lit
T_SHUTTER = (0.8, 3.0)        # the rolling shutter goes up
T_IN = {"kettle": (1.0, 1.0)}  # typed in, bottom to top
T_STEAM = 3.0                 # the water boils: steam leaves the spout
T_CUPS = (5.0, 0.8)           # first glass, then one every 0.8 s
CUPS = 5
T_RICKSHAW = (11.0, 16.5)     # a rickshaw rolls up and stops for tea
T_STEP = 18.0                 # its puller steps down for a glass
RICK = 1.35                   # rickshaw size
T_CAT = 7.0                   # a stray cat comes to the warm stove
T_SPOON = 9.0                 # a spoon stirs the last glass
T_NIGHT = (1.5, 14.0)         # dusk -> night: windows on, fog thickens
T_LAMPS = 6.0                 # the street lamps warm up
SPOUT = (33.4, 41.6)          # tip of the kettle spout
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "street"), (0.3, "bulb"), (0.8, "shutter"), (0.9, "stove"),
         (1.0, "kettle"), (3.0, "steam"), (5.0, "glasses"),
         (7.0, "cat"), (9.0, "spoon"), (11.0, "rickshaw"),
         (18.0, "puller"), (21.5, "frame")]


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
    return seg(S["X"], S["Y"], x0, y0, x1, y1, w)


def seg(X, Y, x0, y0, x1, y1, w):
    """like line(), on any grid of points"""
    X, Y = X - x0, Y - y0
    dx, dy = x1 - x0, y1 - y0
    k = np.clip((X * dx + Y * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(X - k * dx, Y - k * dy) < w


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
    rng = np.random.default_rng(709)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["lit"] = rng.random((40, 40))           # which far windows are on


def street(img, lum, t):
    """a foggy Dhaka street at night: the fog makes every light a halo"""
    X, Y = S["X"], S["Y"]
    n = smooth((t - T_NIGHT[0]) / (T_NIGHT[1] - T_NIGHT[0]))
    y = np.clip((Y - 9) / 50, 0, 1)[..., None]
    dusk = C(86, 100, 176) * (1 - y) + C(236, 160, 128) * y
    night = C(10, 14, 32) * (1 - y) + C(58, 62, 86) * y
    img[:] = dusk * (1 - n) + night * n
    lum[:] = 0.25
    for x0, x1, top in ((5, 19, 20), (19, 33, 27), (33, 47, 15),
                        (47, 59, 24), (59, 73, 30), (73, 85, 18)):
        b = box(x0, top, x1, 57)
        put(img, lum, b, C(40, 42, 60) + (1 - n) * C(40, 36, 50), 0.3)
        wx = np.floor((X - x0) / 3.2)
        wy = np.floor((Y - top) / 4.2)
        on = S["lit"][(wx % 40).astype(int), (wy % 40).astype(int)] > \
            0.97 - 0.27 * n                   # more windows as night falls
        win = b & ((X - x0) % 3.2 > 1.3) & ((Y - top) % 4.2 > 2.0) & on
        warm = np.where((wx + wy) % 3 == 0, 1, 0)[..., None]
        col = C(140, 160, 176) * (1 - warm) + C(214, 160, 90) * warm
        img[win], lum[win] = col[win], 0.5
    put(img, lum, box(5, 56, 85, 57.5), C(70, 72, 84), 0.4)       # kerb
    road = box(5, 57.5, 85, 72)
    put(img, lum, road, C(28, 30, 40), 0.3)
    warm = smooth((t - T_LAMPS) / 3.0)        # sodium: pink, then orange
    for px, hx in ((69.3, 64.5), (8.5, 13.3)):
        put(img, lum, box(px - 0.7, 17, px + 0.7, 57), C(36, 36, 44), 0.3)
        put(img, lum, box(min(px, hx) - 0.5, 16.2, max(px, hx) + 0.5, 17.4),
            C(36, 36, 44), 0.3)
        glow = warm * np.exp(-np.hypot(X - hx, Y - 18.5) / (5 + 5 * n))
        tint = C(255, 110, 120) * (1 - warm) + C(255, 150, 60) * warm
        img += glow[..., None] * tint * 0.75                      # fog halo
        put(img, lum, disc(hx, 18.4, 1.3), C(120, 100, 100) +
            warm * C(135, 114, 40), 0.4 + 0.6 * warm)
    shine = road & (np.abs(X - 64.5 - 0.5 * np.sin(Y * 2 + t * 3)) < 1.2)
    img[shine] = img[shine] + C(150, 90, 40)                      # wet road
    drift = 0.5 + 0.5 * np.sin(X * 0.07 + t * 0.35 + np.sin(Y * 0.18))
    thick = 0.08 + 0.3 * n                    # cooling air: more fog
    a = (thick + 0.2 * drift * np.clip((Y - 14) / 40, 0, 1))[..., None]
    img[:] = img * (1 - a) + C(120, 126, 146) * a                 # fog


def rickshaw(img, lum, t):
    """a cycle rickshaw rolls in from the left and stops for tea"""
    a, b = T_RICKSHAW
    s = np.clip((t - a) / (b - a), 0, 1)
    x = -30 + 85 * (1 - (1 - s) ** 2)                 # slows to a stop
    if x < -28:
        return
    # draw it in its own units, RICK times bigger, wheels on the road
    X = (S["X"] - x) / RICK
    Y = (S["Y"] - 71.0) / RICK + 70.2
    near = lambda cx, cy, r: np.hypot(X - cx, Y - cy) < r
    inbox = lambda x0, y0, x1, y1: (X >= x0) & (X < x1) & (Y >= y0) & \
        (Y < y1)
    spin = (x + 30) / (3.6 * RICK)                    # wheels roll
    for cx, r in ((0, 5.0), (15.5, 4.0)):
        cy = 70.2 - r
        put(img, lum, near(cx, cy, r) & ~near(cx, cy, r - 0.8),
            C(30, 30, 34), 0.35)
        ang = np.arctan2(Y - cy, X - cx) - spin
        spoke = near(cx, cy, r - 0.6) & (np.abs(np.sin(ang * 4)) < 0.25)
        put(img, lum, spoke, C(170, 170, 176), 0.5)
        put(img, lum, near(cx, cy, 0.8), C(200, 200, 206), 0.6)
    frame_bar = (seg(X, Y, 0, 65, 15.5, 66.2, 0.5) |
                 seg(X, Y, 11, 56, 15.5, 66.2, 0.45) |
                 seg(X, Y, 11, 56, 14, 53, 0.4))           # handlebar
    put(img, lum, frame_bar, C(56, 58, 66), 0.4)
    put(img, lum, inbox(-5.5, 57, 5.5, 60.5), C(196, 50, 60), 0.6)
    hood = (np.hypot(X / 8.5, (Y - 55) / 10.5) < 1) & (Y < 55) & \
        ~(np.hypot((X - 1.4) / 6, (Y - 55) / 8) < 1)
    put(img, lum, hood, C(214, 46, 58), 0.6)          # painted hood
    rim = np.abs(np.hypot(X / 8.5, (Y - 55) / 10.5) - 0.88) < 0.06
    put(img, lum, hood & rim, C(250, 210, 70), 0.8)
    put(img, lum, inbox(-4.5, 60.5, 4.5, 63) & (np.sin(X * 2.2) > 0),
        C(60, 170, 200), 0.6)                         # panel art
    put(img, lum, near(6.2, 61.5, 0.9), C(255, 200, 110), 0.9)  # lamp
    puller(img, lum, t, X, Y)


def puller(img, lum, t, X, Y):
    """the puller rides, then steps down beside his rickshaw for tea"""
    k = smooth((t - T_STEP) / 1.2)
    hx, hy = 12.4 + 7.2 * k, 49.4 + 1.2 * k           # head
    hip = (12.8 + 7.0 * k, 57 + 1.0 * k)
    put(img, lum, np.hypot(X - hx, Y - hy) < 1.8, C(40, 26, 18), 0.3)
    put(img, lum, np.hypot(X - hx, Y - hy) < 1.4, C(206, 146, 102), .7)
    put(img, lum, seg(X, Y, hx, hy + 1.2, hx - 0.4, hy - 0.6, 1.3) &
        (Y < hy - 0.6), C(240, 240, 236), 0.7)       # cap
    put(img, lum, seg(X, Y, hx, hy + 1.6, *hip, 1.3), C(246, 246, 250),
        0.8)                                          # vest
    hand = (14 - 2.0 * k, 53.5 + 3.5 * k)            # bar -> side
    put(img, lum, seg(X, Y, hx, hy + 2.4, *hand, 0.5), C(206, 146, 102),
        0.7)                                          # arm
    foot = (15.0 + 4.6 * k, 63.5 + 6.5 * k)           # pedal -> road
    put(img, lum, seg(X, Y, *hip, *foot, 0.7), C(90, 110, 190), 0.6)
    put(img, lum, seg(X, Y, *hip, foot[0] - 1.6 * k, foot[1], 0.7),
        C(80, 98, 176), 0.6)                          # lungi legs


def shutter(img, lum, t):
    """the stall opens: its rolling shutter rattles up into the roof"""
    Y = S["Y"]
    up = smooth((t - T_SHUTTER[0]) / (T_SHUTTER[1] - T_SHUTTER[0]))
    low = 72 - 62.4 * up
    if up >= 1:
        return
    sheet = box(5, 9.6, 85, low)
    put(img, lum, sheet, C(190, 196, 208), 0.6)
    put(img, lum, sheet & ((low - Y) % 1.8 < 0.6), C(134, 140, 154), 0.45)
    put(img, lum, box(5, low - 1.4, 85, low), C(48, 52, 60), 0.3)
    put(img, lum, box(43, low - 1.2, 47, low - 0.4), C(190, 190, 196), .7)


def roof(img, lum, t):
    X, Y = S["X"], S["Y"]
    put(img, lum, Y < 7.5, C(100, 100, 110), 0.4)                 # tin
    put(img, lum, (Y < 7.5) & (X % 3 < 1.1), C(136, 136, 146), 0.5)
    put(img, lum, box(0, 7.5, 90, 9.6), C(104, 68, 40), 0.45)     # beam
    for x0 in (0, 85):
        put(img, lum, box(x0, 0, x0 + 5, 74), C(110, 72, 42), 0.45)
        put(img, lum, box(x0 + (4 if x0 == 0 else 0), 0,
                          x0 + (5 if x0 == 0 else 1), 74), C(70, 44, 26), .3)


def bananas(img, lum, t):
    """a bunch of bananas on a string, swaying a little"""
    sw = 3 * np.sin(t * 1.1)
    put(img, lum, line(72, 9.6, 72, 14, 0.35), C(200, 190, 160), 0.5)
    for j, (dy, deg) in enumerate(((0, 64), (0, 116), (2.2, 76),
                                   (2.2, 104), (4.4, 88), (1.2, 52),
                                   (1.2, 128))):
        x0, y0 = 72, 14 + dy
        put(img, lum, line(x0, y0, x0 + 9.6 * np.cos(np.radians(deg + sw)),
                           y0 + 9.6 * np.sin(np.radians(deg + sw)), 1.7),
            C(90, 66, 24), 0.4)
        put(img, lum, line(x0, y0, x0 + 9 * np.cos(np.radians(deg + sw)),
                           y0 + 9 * np.sin(np.radians(deg + sw)), 1.2),
            C(236, 204, 64) * (0.88 + 0.08 * (j % 2)), 0.8)
    put(img, lum, disc(72, 14, 1.3), C(110, 84, 40), 0.5)


def bulb(img, lum, t):
    on = smooth((t - T_BULB) / 0.12)
    sw = 0.6 * np.sin(t * 1.3)
    put(img, lum, line(46, 9.6, 46 + sw, 14, 0.3), C(30, 30, 30), 0.3)
    halo = np.exp(-np.hypot(S["X"] - 46 - sw, S["Y"] - 15.6) / 7) * on
    img += halo[..., None] * C(255, 200, 120) * 0.55
    put(img, lum, disc(46 + sw, 15.6, 2.0), C(90, 80, 60) +
        on * C(165, 156, 110), 0.4 + 0.6 * on)


def counter(img, lum, t):
    X, Y = S["X"], S["Y"]
    put(img, lum, box(0, 72, 90, 76), C(164, 112, 66), 0.5)
    put(img, lum, box(0, 75.4, 90, 76), C(100, 64, 36), 0.35)
    front = box(0, 76, 90, 106)
    put(img, lum, front, C(34, 100, 108), 0.45)                   # teal
    put(img, lum, box(0, 79, 90, 80.6), C(196, 56, 50), 0.6)
    put(img, lum, box(0, 81.6, 90, 82.6), C(232, 186, 64), 0.7)
    flower = (np.abs(((X % 10) - 5)) + np.abs(Y - 89) * 1.2) < 3.2
    put(img, lum, front & flower, C(232, 186, 64), 0.6)
    put(img, lum, front & disc(5 + 10 * np.floor(X / 10), 89, 1.0),
        C(196, 56, 50), 0.7)


def stove(img, lum, t):
    """a clay stove; the fire is lit and flickers under the kettle"""
    X, Y = S["X"], S["Y"]
    mound = oval(15.5, 72, 12, 12.5) & (Y < 72)
    put(img, lum, oval(15.5, 72, 12.7, 13.2) & (Y < 72), C(80, 44, 26), .3)
    put(img, lum, mound, C(178, 108, 66), 0.55)
    mouth = box(9, 64.5, 22, 72) | oval(15.5, 64.5, 6.5, 2.2)
    put(img, lum, mouth, C(26, 14, 10), 0.2)


def fire(img, lum, t):
    X, Y = S["X"], S["Y"]
    k = smooth((t - T_FIRE) / 0.6)
    mouth = box(9.5, 65, 21.5, 72)
    h = (5 + 2 * np.sin(X * 1.5 + t * 7) * np.sin(X * 0.7 - t * 5)) * k
    flame = mouth & (Y > 71.6 - h)
    c = np.clip((71.6 - Y) / 6, 0, 1)[..., None]
    col = C(255, 230, 130) * (1 - c) + C(236, 86, 30) * c
    img[flame], lum[flame] = col[flame], 0.95


def kettle(img, lum, t):
    """a big aluminium kettle; its spout points up and to the right"""
    X, Y = S["X"], S["Y"]
    put(img, lum, line(24, 52, SPOUT[0], SPOUT[1], 2.2), C(60, 62, 70),
        0.3)
    put(img, lum, line(24, 52, SPOUT[0], SPOUT[1], 1.4),
        C(176, 180, 190), 0.6)
    ring = np.abs(np.hypot(X - 15.5, Y - 44) - 10) < 0.7
    put(img, lum, ring & (Y < 41.5), C(70, 72, 80), 0.4)          # handle
    body = oval(15.5, 51, 12, 9.4) & (Y < 59.6) & (Y > 41.6)
    put(img, lum, oval(15.5, 51, 12.8, 10.2) & (Y < 60.2) & (Y > 41),
        C(50, 52, 60), 0.3)
    q = np.clip((X - 15.5) / 12, -1, 1)
    shade = (0.62 + 0.38 * np.sqrt(1 - q * q))[..., None]
    col = C(196, 200, 208) * shade
    img[body], lum[body] = col[body], 0.7
    put(img, lum, body & (np.abs(X - 20.5) < 1.0) & (Y < 55),
        C(250, 250, 240), 0.9)                                     # shine
    put(img, lum, oval(15.5, 42.2, 5.4, 1.6), C(160, 164, 174), 0.6)
    put(img, lum, disc(15.5, 40.2, 1.2), C(60, 60, 66), 0.4)


def steam(img, lum, t):
    """no white just above the spout: vapour is invisible until it cools"""
    X, Y = S["X"], S["Y"]
    k = smooth((t - T_STEAM) / 1.5)
    if k <= 0:
        return
    x0, y0 = SPOUT
    up = np.clip(y0 - Y, 0, None)
    xc = x0 + 0.2 * up + 1.3 * np.sin(Y * 0.33 + t * 1.9) * up / 25
    w = 0.8 + 0.17 * up
    a = smooth((up - 2.4) / 2.2) * smooth((Y - 10) / 14)  # the clear gap
    a = a * (0.7 + 0.3 * np.sin(Y * 0.9 - t * 3 + X * 0.6)) * k
    edge = np.clip(1 - np.abs(X - xc) / w, 0, 1)
    a = (0.85 * a * edge ** 0.6)[..., None]
    img[:] = img * (1 - a) + C(242, 236, 226) * a
    lum[:] = np.maximum(lum, 0.8 * a[..., 0])


def glasses(img, lum, t):
    """small tea glasses arrive one by one and fill: red tea, milk tea"""
    X, Y = S["X"], S["Y"]
    put(img, lum, box(29, 70.6, 54, 72), C(160, 164, 172), 0.5)   # tray
    n = 0
    for i in range(CUPS):
        k = smooth((t - T_CUPS[0] - i * T_CUPS[1]) / 0.5)
        if k <= 0:
            continue
        n += 1
        x = 31.6 + 5.0 * i
        put(img, lum, box(x - 2.2, 61, x + 2.2, 70.8), C(80, 90, 100), .4)
        put(img, lum, box(x - 1.8, 61.2, x + 1.8, 70.6), C(206, 220, 228), .8)
        tea = C(186, 74, 30) if i % 2 else C(214, 156, 104)
        put(img, lum, box(x - 1.4, 70.2 - 7.6 * k, x + 1.4, 70.2), tea, .8)
        put(img, lum, box(x + 0.8, 62, x + 1.2, 69), C(250, 252, 255), 1)
    return n


def jar(img, lum, t):
    """a tall glass jar of round biscuits at the end of the counter"""
    put(img, lum, box(79.6, 58.6, 85, 72), C(70, 84, 96), 0.4)
    put(img, lum, box(80.1, 59.2, 84.5, 71.6), C(110, 136, 150), 0.5)
    for j in range(4):
        put(img, lum, oval(82.3, 70 - j * 2.9, 1.9, 1.1), C(214, 160, 88),
            0.7)
    put(img, lum, box(80.5, 60, 81.1, 70), C(220, 236, 244), 0.8)
    put(img, lum, box(79.2, 56.4, 85, 59.0), C(200, 50, 46), 0.7)  # lid


def spoon(img, lum, t):
    """a spoon stirs the last glass: it rings round and round"""
    k = smooth((t - T_SPOON) / 0.4)
    if k <= 0:
        return
    x = 31.6 + 5.0 * (CUPS - 1)
    turn = 1.2 * np.sin((t - T_SPOON) * 9) * k        # round the glass
    put(img, lum, line(x + turn, 66, x + 0.5 * turn, 58.4, 0.38),
        C(226, 230, 238), 0.9)
    put(img, lum, disc(x + 0.5 * turn, 58.2, 0.6), C(240, 244, 250), 0.9)


def cat(img, lum, t):
    """a stray cat sits by the warm stove; its tail curls and flicks"""
    k = smooth((t - T_CAT) / 1.5)
    if k <= 0:
        return
    x = 38 - 11 * k                                   # walks in, sits
    X = (S["X"] - x) / 1.45                           # cat units
    Y = (S["Y"] - 72) / 1.45 + 72
    ell = lambda cx, cy, rx, ry: np.hypot((X - cx) / rx, (Y - cy) / ry) < 1
    br = 1 + 0.04 * np.sin(2 * np.pi * t / 3.2)       # breathing
    ginger, dark = C(246, 152, 58), C(60, 32, 16)
    flick = 0.8 * np.sin(t * 2.3)
    tail = seg(X, Y, 2.4, 71.4, 4.8, 68.6 + flick, 0.6)
    put(img, lum, seg(X, Y, 2.4, 71.4, 4.8, 68.6 + flick, 1.0), dark, .3)
    put(img, lum, ell(0, 69, 3.6 * br, 3.4 * br) & (Y < 72.2), dark, 0.3)
    put(img, lum, tail, ginger * 0.9, 0.6)            # tail
    put(img, lum, ell(0, 69, 3.0 * br, 2.9 * br), ginger, 0.7)
    put(img, lum, ell(0, 69.6, 1.4, 2.0), C(250, 232, 204), 0.8)  # chest
    for sx in (-1, 1):                                # ears
        ear = (Y < 63.4) & (Y > 60.4) & \
            (np.abs(X - sx * 1.3) < (Y - 60.4) * 0.5)
        put(img, lum, ear, dark, 0.3)
    put(img, lum, ell(0, 64.4, 2.5, 2.3), dark, 0.3)
    put(img, lum, ell(0, 64.4, 2.0, 1.85), ginger, 0.75)
    for sx in (-1, 1):
        ear = (Y < 63.0) & (Y > 61.0) & \
            (np.abs(X - sx * 1.3) < (Y - 61.0) * 0.4)
        put(img, lum, ear, ginger, 0.75)
        put(img, lum, ell(sx * 0.8, 64.0, 0.4, 0.4), C(90, 200, 90), 1)
    put(img, lum, ell(0, 65.2, 0.4, 0.3), C(250, 140, 150), 0.9)  # nose


def light(img, t, before):
    """the bulb lights the stall; the street keeps its own lights"""
    X, Y = S["X"], S["Y"]
    on = smooth((t - T_BULB) / 0.12)
    L = 0.42 + 0.62 * on * np.exp(-np.hypot(X - 46, Y - 16) / 34)
    L = L + 0.25 * smooth((t - T_FIRE) / 0.6) * \
        np.exp(-np.hypot(X - 15.5, Y - 68) / 9)
    fore = (np.abs(img - before).sum(-1) > 0.5) | ~box(5, 9.6, 85, 72)
    img[fore] = (img * np.clip(L, 0, 1.3)[..., None])[fore]


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    street(img, lum, t)
    rickshaw(img, lum, t)
    before = img.copy()
    shutter(img, lum, t)
    roof(img, lum, t)
    bananas(img, lum, t)
    counter(img, lum, t)
    stove(img, lum, t)
    typed_in(img, lum, t, "kettle", kettle)
    n = glasses(img, lum, t)
    spoon(img, lum, t)
    jar(img, lum, t)
    cat(img, lum, t)
    light(img, t, before)
    fire(img, lum, t)
    bulb(img, lum, t)
    steam(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth(t / 0.6) * smooth((DURATION - t) / 0.8)
    heat = int(24 + 76 * smooth((t - T_FIRE) / (T_STEAM - T_FIRE)))
    hud = [f"kettle {heat} °C", f"cups {n}/{CUPS}", "air 13 °C",
           f"fog {int(20 + 60 * smooth((t - T_NIGHT[0]) / 12.5))}%"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
