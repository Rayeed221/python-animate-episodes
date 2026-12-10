"""ep 48 - a lake freezes from the top down. Water is densest at 4 degrees."""
import numpy as np

# A lake at night, drawn in cross-section. Ice is lighter than water, so it
# forms on top and thickens downward. The deepest water stays at 4 degrees,
# the densest water there is, and that is where the fish spend the winter.
TITLE = "Why lakes freeze from the top down"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (150, 220, 255)      # status dot and time stamp
GLOW = 0.40                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 673, "mode": "space"}    # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
TOP = 46.0                    # the lake's surface; a cut-away below it
BED = 95.0                    # the muddy lake bed
ICE = 12.0                    # ice at dawn, drawn thick (8 cm in the HUD)
T_IN = {"cabin": (0.8, 1.0)}
T_SKIN = (0.2, 1.3)           # a skin of ice spreads from the shores
T_ICE = (1.5, 21.0)           # then it thickens downward all night
T_NIGHT = (0.0, 8.0)          # blue hour -> night
T_LAMP = 2.0                  # the lamp in the cabin goes on
T_SNOW = 9.0                  # snow starts and settles on the ice
T_FOX = (13.0, 8.0)           # a fox trots across the ice (start, seconds)
T_SINK = 15.0                 # the fish settle into the 4-degree layer
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (0.2, "ice"), (0.8, "cabin"), (2.0, "glow"),
         (3.0, "water"), (6.0, "stars"), (9.0, "snowfall"),
         (12.0, "bubbles"), (13.0, "fox"), (15.0, "fish"),
         (18.0, "thermometer"), (21.5, "frame")]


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
    rng = np.random.default_rng(673)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["stars"] = (rng.uniform(1, 89, 45), rng.uniform(1, 30, 45),
                  rng.uniform(0, 6.3, 45))
    S["pines"] = [(x, rng.uniform(5, 10)) for x in
                  (27, 33, 40, 46, 53, 58, 64, 69, 75, 80, 86)]
    S["fish"] = [(58, 70, 12, 0.35, 0.0), (66, 77, 14, 0.28, 2.0),
                 (54, 84, 9, 0.42, 4.1), (72, 88, 10, 0.31, 1.2),
                 (62, 91, 13, 0.25, 5.0)]
    S["weeds"] = [(x, rng.uniform(8, 15), rng.uniform(0, 6.3))
                  for x in (44, 49, 77, 82, 87)]
    S["icebub"] = (rng.uniform(26, 89, 26), rng.uniform(0.1, 0.95, 26))
    S["rise"] = (rng.uniform(42, 88, 8), rng.uniform(0, 50, 8),
                 rng.uniform(2.5, 4.5, 8))
    S["snow"] = (rng.uniform(0, 90, 40), rng.uniform(0, TOP, 40),
                 rng.uniform(2.0, 3.6, 40), rng.uniform(0, 6.3, 40))


def night(t):
    return smooth((t - T_NIGHT[0]) / (T_NIGHT[1] - T_NIGHT[0]))


def thick(t):
    """ice grows fast at first, then slower: it insulates the water"""
    skin = smooth((t - T_SKIN[0]) / (T_SKIN[1] - T_SKIN[0]))
    night = np.clip((t - T_ICE[0]) / (T_ICE[1] - T_ICE[0]), 0, 1)
    # the cold must pass through the ice it already made, so the
    # thickness grows like the square root of time (Stefan's law)
    grow = np.sqrt(night)
    return skin * (1.0 + (ICE - 1.0) * grow)


def shore():
    return 22 + (S["Y"] - TOP) * 0.36       # where the bank meets water


def sky(img, lum, t):
    X, Y = S["X"], S["Y"]
    n = night(t)
    y = np.clip(Y / TOP, 0, 1)[..., None]
    dusk = C(34, 56, 120) * (1 - y) + C(160, 124, 170) * y
    dark = C(4, 8, 28) * (1 - y) + C(24, 34, 76) * y
    img[:], lum[:] = dusk * (1 - n) + dark * n, 0.3
    hills = Y > 38 + 2.5 * np.sin(X / 8) + 1.5 * np.sin(X / 3.3 + 1)
    put(img, lum, hills, C(150, 166, 206) * (1 - 0.55 * n), 0.4)


def stars(img, lum, t):
    sx, sy, ph = S["stars"]
    for x, y, p in zip(sx, sy, ph):
        b = night(t) * (0.55 + 0.45 * np.sin(t * 2.3 + p))
        m = disc(x, y, 0.45)                    # they come out at dusk
        img[m] = img[m] * (1 - b) + C(232, 238, 255) * b
        lum[m] = np.maximum(lum[m], b)


def pines(img, lum, t):
    X, Y = S["X"], S["Y"]
    for x, h in S["pines"]:
        tree = (Y < TOP - 0.5) & (Y > TOP - 0.5 - h + np.abs(X - x) * 2.2)
        put(img, lum, tree, C(20, 46, 46) * (1 - 0.3 * night(t)), 0.4)


def water(img, lum, t):
    """cold water floats on top, 4-degree water sinks to the bottom"""
    X, Y = S["X"], S["Y"]
    n = night(t)
    wet = (Y >= TOP) & (X >= shore())
    d = np.clip((Y - TOP) / (BED - TOP), 0, 1)[..., None]
    cold = C(70, 156, 186) * (1 - 0.35 * n)     # 0-1 degrees, light
    deep = C(16, 54, 100) * (1 - 0.2 * n)       # 4 degrees, densest
    col = cold * (1 - d) + deep * d
    img[wet], lum[wet] = col[wet], 0.35


def bank(img, lum, t):
    X, Y = S["X"], S["Y"]
    soil = (Y > TOP - 1) & (X < shore())
    put(img, lum, soil, C(72, 54, 40), 0.35)
    put(img, lum, soil & (S["grain"] > 0.88) & (Y > TOP + 2),
        C(126, 108, 90), 0.5)
    frost = soil & (Y > TOP - 1) & (Y < TOP + 3 + 0.8 * np.sin(X / 2))
    put(img, lum, frost, C(150, 170, 196), 0.55)       # frozen topsoil
    for x, y, r in ((6, 60, 2.2), (13, 74, 1.8), (4, 86, 2.6)):
        put(img, lum, oval(x, y, r * 1.4, r) & soil, C(118, 112, 106), .5)
    for x0 in (8.0, 15.0):                             # pine roots
        root = soil & (np.abs(X - x0 - 2.5 * np.sin((Y - TOP) / 5))
                       < 0.45) & (Y < TOP + 16)
        put(img, lum, root, C(104, 72, 46), 0.45)
    bed = (Y > BED + 1.4 * np.sin(X / 6) + 0.8 * np.sin(X / 2.3)) & \
        (X >= shore())
    put(img, lum, bed, C(60, 46, 34), 0.35)
    put(img, lum, bed & (S["grain"] > 0.85), C(112, 96, 78), 0.5)
    snow = C(222, 232, 248) * (1 - 0.35 * night(t))
    put(img, lum, box(0, TOP - 2.6, 23, TOP - 1), snow, 0.7)


def weeds(img, lum, t):
    X, Y = S["X"], S["Y"]
    for x0, h, p in S["weeds"]:
        a = np.clip((BED + 1 - Y) / h, 0, 1)
        x = x0 + 1.6 * a * a * np.sin(t * 0.9 + p)
        m = (np.abs(X - x) < 0.55) & (Y < BED + 1) & (Y > BED + 1 - h)
        put(img, lum, m, C(52, 130, 80), 0.5)


def turtle(img, lum, t):
    """asleep in the mud all winter"""
    X, Y = S["X"], S["Y"]
    b = 1 + 0.05 * np.sin(2 * np.pi * t / 4.0)
    put(img, lum, oval(66, 92.6, 6.4, 3.4 * b), C(30, 36, 18), 0.3)
    shell = oval(66, 92.6, 5.7, 2.8 * b)
    put(img, lum, shell, C(110, 126, 58), 0.6)
    put(img, lum, shell & (np.sin(X * 1.7) * np.sin(Y * 2.2) > 0.55),
        C(72, 86, 38), 0.45)
    put(img, lum, oval(59.4, 93.4, 1.7, 1.1), C(96, 118, 64), 0.5)


def sink(y0, k):
    """each fish drops into the 4-degree layer just above the mud"""
    return y0 + (79 + (y0 - 70) * 0.35 - y0) * k


def fish(img, lum, t):
    X, Y = S["X"], S["Y"]
    k = smooth((t - T_SINK) / 3.0)          # they settle where it is 4 C
    for xc, y0, amp, w, p in S["fish"]:
        x = xc + amp * (1 - 0.4 * k) * np.sin(w * t + p)
        y = sink(y0, k) + 0.7 * np.sin(t * 0.6 + p)
        f = 1.0 if np.cos(w * t + p) >= 0 else -1.0      # faces its way
        tx = x - f * 4.6
        tail = (np.abs(Y - y) < 0.3 + 0.9 * np.abs(X - tx)) & \
            (np.abs(X - tx) < 1.7) & ((X - tx) * f < 0.4)
        put(img, lum, oval(x, y, 4.9, 2.2) | tail, C(34, 28, 14), 0.3)
        body = oval(x, y, 4.3, 1.7)
        put(img, lum, tail & ~body, C(240, 112, 40), 0.7)
        put(img, lum, body, C(218, 172, 64), 0.7)
        put(img, lum, body & (Y > y + 0.5), C(240, 216, 150), 0.75)
        for s in (-1.6, 0.0, 1.6):
            put(img, lum, body & (np.abs((X - x) * f - s) < 0.4)
                & (Y < y + 0.6), C(84, 80, 34), 0.4)
        put(img, lum, disc(x + f * 2.9, y - 0.4, 0.45), C(20, 16, 10), .2)


def bubbles(img, lum, t):
    for x, p, v in zip(*S["rise"]):
        y = max(BED - (p + v * t) % (BED - TOP), TOP + thick(t) + 0.6)
        put(img, lum, disc(x + 0.4 * np.sin(t * 3 + p), y, 0.5),
            C(210, 236, 255), 0.8)


def ice(img, lum, t):
    """the ice grows DOWN from the surface: it floats, so it stays on top"""
    X, Y = S["X"], S["Y"]
    s = smooth((t - T_SKIN[0]) / (T_SKIN[1] - T_SKIN[0]))
    th = max(thick(t), 0.6)
    reach = (X - 22 < 34 * s) | (90 - X < 34 * s)    # from both shores
    layer = (Y >= TOP) & (Y < TOP + th) & (X >= shore()) & reach
    d = np.clip((Y - TOP) / th, 0, 1)[..., None]
    col = C(236, 246, 255) * (1 - d) + C(150, 204, 238) * d
    crack = (np.sin(X * 0.9 + Y * 2.1) > 0.93)[..., None]
    col = np.where(crack, C(252, 254, 255), col)
    img[layer], lum[layer] = col[layer], 0.8
    bx, bd = S["icebub"]
    for x, dd in zip(bx, bd):
        if dd * ICE < th - 0.5:                     # trapped as it grew
            put(img, lum, layer & disc(x, TOP + dd * ICE, 0.5),
                C(255, 255, 255), 1.0)


def jetty(img, lum, t):
    X, Y = S["X"], S["Y"]
    wood = C(96, 66, 44) * (1 - 0.3 * night(t))
    for x in (30.0, 38.0, 46.0):
        put(img, lum, box(x - 0.6, 41, x + 0.6, BED - 2), wood * 0.7, 0.4)
    put(img, lum, box(18, 41, 48, 42.8), wood, 0.45)
    sn = 1.2 * smooth((t - T_SNOW) / 8)
    put(img, lum, box(18, 41 - sn, 48, 41), C(220, 230, 248), 0.7)
    put(img, lum, box(22, TOP - sn, 90, TOP) & (sn > 0),
        C(210, 222, 246) * (1 - 0.2 * night(t)), 0.7)


def cabin(img, lum, t):
    X, Y = S["X"], S["Y"]
    put(img, lum, box(1.6, 31.2, 19.4, 44.4), C(34, 20, 14), 0.3)
    logs = box(2.6, 32.2, 18.4, 43.6)
    put(img, lum, logs, C(128, 82, 50), 0.5)
    put(img, lum, logs & (Y % 2.0 < 0.45), C(82, 50, 30), 0.4)
    roof = (Y > 23.5) & (Y < 33) & (np.abs(X - 10) < (Y - 23.5) * 1.15)
    put(img, lum, box(13.5, 22, 16, 29), C(90, 70, 66), 0.4)   # chimney
    put(img, lum, roof, C(226, 234, 248), 0.7)
    put(img, lum, box(12, 36.5, 15.5, 43.6), C(70, 40, 26), 0.4)  # door
    put(img, lum, box(4.6, 35.4, 9.8, 40.2), C(34, 22, 16), 0.3)
    put(img, lum, box(5.2, 36, 9.2, 39.6), C(40, 34, 50), 0.4)    # window


def glow(img, lum, t):
    """the cabin lamp, its light on the snow, smoke from the chimney"""
    X, Y = S["X"], S["Y"]
    on = smooth((t - T_LAMP) / 0.2) * (0.92 + 0.08 * np.sin(t * 11))
    put(img, lum, box(5.2, 36, 9.2, 39.6) & (on > 0.05),
        C(40, 34, 50) + on * C(215, 170, 80), 0.4 + 0.6 * on)
    pool = on * np.exp(-np.hypot(X - 7, (Y - 43) * 1.6) / 6)
    img += (pool * (Y < TOP))[..., None] * C(110, 70, 20)
    puff = smooth((t - T_LAMP) / 1.5)
    for k in range(6):
        a = (t * 0.25 + k / 6) % 1.0
        sx = 14.8 + 3 * a + 0.8 * np.sin(t + k)
        m = disc(sx, 21.5 - 12 * a, 0.7 + a)
        w = puff * (1 - a) * 0.8                 # thins as it rises
        img[m] = img[m] * (1 - w) + C(150, 156, 176) * w
        lum[m] = lum[m] * (1 - w) + 0.4 * w


def fox(img, lum, t):
    """a fox trots over the ice: 8 cm holds it easily"""
    X, Y = S["X"], S["Y"]
    a = (t - T_FOX[0]) / T_FOX[1]
    if a <= 0 or a >= 1:
        return
    x = 20 + 76 * a                          # walks right, off the frame
    y = TOP - 1.2 * smooth((t - T_SNOW) / 8) - 0.2   # on top of the snow
    step = np.sin(t * 9)
    dark = C(40, 22, 12)
    put(img, lum, oval(x, y - 3.4, 3.6, 1.7), dark, 0.3)
    for dx, s in ((-2.2, 1), (-1.0, -1), (1.4, -1), (2.6, 1)):
        leg = (np.abs(X - (x + dx + 0.5 * s * step)) < 0.4) & \
            (Y > y - 2.4) & (Y < y)
        put(img, lum, leg, dark, 0.3)
    put(img, lum, oval(x, y - 3.4, 3.1, 1.25), C(222, 110, 40), 0.7)
    put(img, lum, oval(x + 0.3, y - 2.8, 2.2, 0.6), C(246, 230, 214), .8)
    tail = oval(x - 4.6, y - 3.8 + 0.3 * step, 2.4, 0.9)
    put(img, lum, tail, C(214, 100, 36), 0.7)
    put(img, lum, tail & (X < x - 6.0), C(250, 246, 240), 0.8)
    put(img, lum, oval(x + 3.6, y - 4.6, 1.5, 1.1), C(226, 116, 44), .7)
    put(img, lum, oval(x + 4.9, y - 4.3, 0.9, 0.45), C(240, 226, 210), .8)
    ear = (Y < y - 5.2) & (Y > y - 6.8) & \
        (np.abs(X - x - 3.4) < 0.15 + (Y - y + 6.8) * 0.3)
    put(img, lum, ear, C(60, 30, 16), 0.4)
    put(img, lum, disc(x + 5.6, y - 4.3, 0.35), C(20, 12, 8), 0.2)


def thermometer(img, lum, t):
    """a scale at the right edge: 0 C under the ice, 4 C at the bottom"""
    X, Y = S["X"], S["Y"]
    k = smooth((t - 2.5) / 2.0)
    d = np.clip((Y - TOP) / (BED - TOP), 0, 1)[..., None]
    col = C(236, 246, 255) * (1 - d) + C(60, 130, 230) * d
    bar = box(88.2, TOP, 89.4, BED) & (k > 0)
    img[bar] = img[bar] * (1 - k) + col[bar] * k
    lum[bar] = 0.7 * k
    for y in np.linspace(TOP, BED, 5):        # one tick per degree
        put(img, lum, box(86.6, y - 0.35, 88.2, y + 0.35) & (k > 0),
            C(220, 230, 250) * k, 0.8 * k)


def snowfall(img, lum, t):
    on = smooth((t - T_SNOW) / 1.5)
    if on <= 0:
        return
    for x, y0, v, p in zip(*S["snow"]):
        y = (y0 + v * t) % TOP
        put(img, lum, disc(x + np.sin(t + p), y, 0.45),
            C(236, 240, 255) * on, 0.8 * on)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    stars(img, lum, t)
    pines(img, lum, t)
    water(img, lum, t)
    weeds(img, lum, t)
    turtle(img, lum, t)
    bank(img, lum, t)
    fish(img, lum, t)
    bubbles(img, lum, t)
    ice(img, lum, t)
    jetty(img, lum, t)
    fox(img, lum, t)
    thermometer(img, lum, t)
    typed_in(img, lum, t, "cabin", cabin)
    glow(img, lum, t)
    snowfall(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth(t / 0.6) * smooth((DURATION - t) / 0.8)
    m = 17 * 60 + int(t / DURATION * 14 * 60)          # 17:00 -> 07:00
    sk = smooth((t - T_SINK) / 3.0)
    fish_down = sum(1 for f in S["fish"] if sink(f[1], sk) >= 78.9)
    hud = [f"ice {8 * thick(t) / ICE:.1f} cm",
           f"clock {m // 60 % 24:02d}:{m % 60:02d}",
           "top 0 °C  bottom 4 °C", f"fish at 4 °C {fish_down}/5"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
