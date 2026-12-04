"""ep 38 - a snowy cabin night. Every shape is a coloured letter."""
import numpy as np

TITLE = "Snowy Cabin Night"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 190, 110)
GLOW = 0.30
MUSIC = {"seed": 838, "mode": "bright"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the room is 90 units wide
H = 106.0                     # (height follows the screen, set in setup)
T_LAMP = 1.4                  # the desk lamp clicks on
T_LIGHTS = (2.0, 5.5)         # string lights wake up left to right
T_STAR = (13.2, 14.0)         # a shooting star crosses the window
T_TWITCH = 19.5              # the cat flicks an ear
# the room is typed in, piece by piece: (start, seconds to draw)
T_IN = {"shelf": (5.6, 1.6), "desk": (2.4, 0.9), "mug": (8.0, 0.8),
        "candle": (9.6, 0.6), "cat": (14.6, 1.4), "floor": (3.4, 1.4)}
WARM = np.array([255, 196, 120])
S = {}

FOCUS = [(0.0, "window"), (1.4, "lamp"), (2.0, "lights"),
         (2.6, "desk"), (3.6, "floor"), (5.6, "shelf"),
         (8.0, "mug"), (9.6, "candle"), (11.0, "snowfall"),
         (13.2, "meteor"), (14.6, "cat"), (18.0, "typed_in"),
         (21.5, "lighting")]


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


def disc(cx, cy, r, sy=1.0):
    return np.hypot(S["X"] - cx, (S["Y"] - cy) / sy) < r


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


def shift(dx, dy):
    """move the drawing origin: the next parts are placed relative to it"""
    S["X"], S["Y"] = S["X0"] - dx, S["Y0"] - dy


# setup: everything that never moves is decided once

def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(38)
    S.update(cols=cols, rows=rows,
             X0=(j + 0.5) * W / cols, Y0=(i + 0.5) * H / rows,
             grain=rng.random((rows, cols)))
    n = 60                                       # snowflakes in the window
    S["snow"] = (rng.uniform(10, 50, n), rng.uniform(0, 40, n),
                 rng.uniform(2.0, 4.5, n), rng.uniform(0, 6.3, n),
                 rng.random(n) < 0.3)            # near flakes are bigger
    shift(0, 0)
    S["stars"] = (rng.uniform(12, 48, 26), rng.uniform(13, 30, 26),
                  rng.uniform(0, 6.3, 26))
    S["books"] = []
    for shelf_y in (30.0, 46.0):                 # two shelves of books
        x = 61.0
        while x < 84:
            w = rng.uniform(1.6, 2.8)
            h = rng.uniform(8, 12.5)
            hue = rng.choice([C(150, 50, 50), C(52, 86, 130), C(70, 110, 70),
                              C(190, 150, 70), C(110, 70, 120),
                              C(160, 100, 60)])
            S["books"].append((x, shelf_y - h, w, h, hue))
            x += w + rng.uniform(0.1, 0.5)
            if rng.random() < 0.12:
                x += 3.5                         # a gap on the shelf


# the cabin wall: stacked round logs with dark seams

def walls(img, lum, t):
    Y, g = S["Y"], S["grain"]
    band = Y % 6.0
    round_ = np.sin(np.pi * band / 6.0)          # logs are lit on top
    wood = C(92, 54, 30)[None, None] * (0.55 + 0.5 * round_[..., None])
    wood *= (0.92 + 0.12 * g[..., None])
    img[:] = wood
    lum[:] = 0.35 + 0.25 * round_
    seam = band < 0.7
    put(img, lum, seam & (Y < 66), C(38, 22, 14), 0.12)


def lamp(img, lum, t):
    on = smooth((t - T_LAMP) / 0.15)
    put(img, lum, box(9.5, 46, 10.6, 56), C(60, 60, 66), 0.4)     # stem
    put(img, lum, box(7, 55, 13, 56.5), C(70, 70, 78), 0.45)      # base
    X, Y = S["X"], S["Y"]
    shade = (Y > 39) & (Y < 46) & (np.abs(X - 10) < 2.2 + (Y - 39) * 0.45)
    put(img, lum, shade, C(40, 92, 74) * (1 + 0.6 * on), 0.55)
    bulb = box(8.6, 45.5, 11.4, 46.7)
    put(img, lum, bulb, C(90, 80, 60) + on * C(165, 170, 140), 0.5 + 0.5 * on)
    return on


# fairy lights hang in three swoops under the ceiling

def lights(img, lum, t):
    a, b = T_LIGHTS
    cols = [C(255, 70, 60), C(255, 200, 60), C(80, 210, 110),
            C(80, 150, 255), C(255, 120, 200)]
    X, Y = S["X"], S["Y"]
    u = (X % 30) / 30
    wire_y = 2.5 + 4.5 * np.sin(np.pi * u)
    wire = np.abs(Y - wire_y) < 0.45
    put(img, lum, wire, C(30, 34, 26), 0.2)
    lit = 0
    for k in range(23):
        x = 1.5 + k * 3.95
        y = 2.5 + 4.5 * np.sin(np.pi * (x % 30) / 30) + 1.2
        wake = smooth((t - a - (b - a) * k / 23) / 0.3)
        tw = 0.65 + 0.35 * np.sin(t * 3.1 + k * 1.7) ** 2
        c = cols[k % 5]
        put(img, lum, disc(x, y, 0.9, 1.3), c * (0.25 + 0.75 * wake * tw),
            0.3 + 0.7 * wake)
        lit += wake > 0.5
    return lit


def window(img, lum, t):
    X, Y = S["X"], S["Y"]
    pane = box(12, 13, 48, 49)
    sky = C(10, 14, 44) * (1 - (Y - 13) / 36)[..., None] \
        + C(70, 70, 130) * ((Y - 13) / 36)[..., None]
    put(img, lum, pane, sky[pane], 0.25)
    sx, sy, ph = S["stars"]                      # stars twinkle
    for x, y, p in zip(sx, sy, ph):
        b = 0.5 + 0.5 * np.sin(t * 2.3 + p)
        put(img, lum, disc(x, y, 0.55) & pane, C(220, 226, 255) * b,
            0.5 + b / 2)
    moon = disc(40, 20, 3.4)
    halo = np.exp(-np.hypot(X - 40, Y - 20) / 6) * pane
    img += halo[..., None] * C(60, 70, 90)
    put(img, lum, moon, C(246, 240, 214), 0.95)
    put(img, lum, disc(38.8, 19, 0.8) | disc(41, 21.6, 0.6),
        C(214, 206, 184), 0.85)                  # craters
    for base, amp, col in ((38, 3, C(40, 52, 90)), (41, 2, C(24, 34, 62))):
        hill = pane & (Y > base - amp * np.sin(X * 0.35 + base))
        put(img, lum, hill, col, 0.3)
    for k, x in enumerate((14, 18.5, 23, 37, 42, 46.5)):          # pines
        top = 31 + (k % 3) * 2.2
        tree = pane & (Y > top) & (np.abs(X - x) < (Y - top) * 0.42)
        put(img, lum, tree, C(14, 40, 44), 0.35)
        cap = tree & ((Y - top) % 3.2 < 0.9)
        put(img, lum, cap, C(190, 205, 235), 0.6)                  # snow
    put(img, lum, pane & (Y > 44 - 0.6 * np.sin(X * 0.4)),
        C(176, 190, 226), 0.55)                  # snowy ground
    cabin = box(27, 41.5, 32, 44.5)              # a far cabin, still awake
    put(img, lum, cabin, C(40, 30, 40), 0.3)
    put(img, lum, box(28.6, 42.4, 30.2, 43.6), WARM, 0.95)
    frame = (box(10.5, 11.5, 49.5, 50.5) & ~pane) | box(29.4, 13, 30.6, 49) \
        | box(12, 30.4, 48, 31.6)
    put(img, lum, frame, C(120, 78, 44), 0.5)
    put(img, lum, box(9, 49.5, 51, 51.5), C(140, 92, 52), 0.55)    # sill
    put(img, lum, box(12, 48, 48, 49) & (S["grain"] > 0.35),
        C(232, 238, 255), 0.75)                  # snow piled on the sill
    for side in (0, 1):                          # red curtains, tied back
        x0 = 6 if side == 0 else 49
        cur = box(x0, 9, x0 + 6, 52)
        waist = np.abs(Y - 36) < 1.0
        fold = 0.75 + 0.25 * np.sin((X - x0) * 2.4)
        put(img, lum, cur, C(150, 30, 36) * fold[..., None][cur], 0.45)
        put(img, lum, cur & waist, C(220, 180, 80), 0.7)
    put(img, lum, box(4, 8, 57, 9.3), C(70, 44, 26), 0.4)          # rod
    return pane


def snowfall(img, lum, t, pane):
    x0, y0, v, ph, near = S["snow"]
    heavy = 0.4 + 0.6 * smooth((t - 6.5) / 5)    # it starts snowing harder
    n = int(len(x0) * heavy)
    y = 13 + (y0 + v * t) % 36
    x = 12 + (x0 - 12 + 1.2 * np.sin(t * 0.9 + ph) + 0.6 * t) % 36
    for k in range(n):
        m = disc(x[k], y[k], 0.75 if near[k] else 0.5) & pane
        put(img, lum, m, C(236, 242, 255), 0.8)
    return n


def shelf(img, lum, t):
    put(img, lum, box(60, 30, 86, 31.2) | box(60, 46, 86, 47.2),
        C(130, 84, 46), 0.5)
    for x, y, w, h, col in S["books"]:
        b = box(x, y, x + w, y + h)
        put(img, lum, b, col * (0.85 + 0.2 * S["grain"][b][:, None]), 0.5)
        put(img, lum, b & box(x, y + h * 0.3, x + w, y + h * 0.36),
            C(220, 190, 110), 0.6)               # gold band on the spine
    put(img, lum, box(76, 11.5, 81, 16.5), C(170, 90, 60), 0.45)   # pot
    for k in range(5):                           # the plant leans and sways
        a = -1.1 + k * 0.55 + 0.06 * np.sin(t * 1.3 + k)
        for s in np.linspace(0, 1, 8):
            px, py = 78.5 + np.sin(a) * 5 * s, 11.5 - np.cos(a) * 5 * s
            put(img, lum, disc(px, py, 0.8), C(70, 150, 80) * (0.7 + 0.4 * s),
                0.55)
    jar = box(64, 21, 69, 29)                    # a jar of tiny lights
    put(img, lum, jar, C(60, 70, 80), 0.35)
    for k in range(6):
        b = 0.5 + 0.5 * np.sin(t * 2 + k * 2.1)
        put(img, lum, disc(65 + (k * 1.7) % 4, 22.5 + k, 0.55),
            C(255, 210, 120) * (0.4 + 0.6 * b), 0.9)


def mug(img, lum, t):
    body = box(34, 49.5, 40, 56)
    put(img, lum, body, C(190, 46, 50), 0.6)
    put(img, lum, box(34, 52, 40, 53), C(245, 240, 230), 0.75)
    X, Y = S["X"], S["Y"]
    ring = np.abs(np.hypot(X - 40.6, (Y - 52.6) * 0.9) - 1.6) < 0.55
    put(img, lum, ring & (X > 40), C(170, 40, 44), 0.55)           # handle
    puffs = 0
    for k in range(3):                           # steam: three rising curls
        for s in np.linspace(0, 1, 14):
            age = (t * 0.35 + k / 3 + s) % 1.0
            y = 49 - age * 13
            x = 37 + (k - 1) * 1.4 + 1.3 * np.sin(age * 7 + t * 1.6 + k)
            a = np.sin(np.pi * age) * 0.6
            m = disc(x, y, 0.5 + age * 0.4)
            img[m] = img[m] * (1 - a) + C(220, 220, 225) * a
            lum[m] = np.maximum(lum[m], 0.3 + a * 0.4)
            puffs += a > 0.3
    put(img, lum, box(19, 53.8, 31, 56), C(236, 228, 206), 0.7)    # notebook
    put(img, lum, box(25, 53.8, 25.4, 56), C(150, 140, 120), 0.4)
    for r in (54.4, 55.2):
        put(img, lum, box(20, r, 24, r + 0.25), C(120, 120, 150), 0.4)
    return puffs


def candle(img, lum, t):
    put(img, lum, box(44, 51, 46.6, 56), C(240, 232, 210) * 0.8, 0.7)
    fl = 0.8 + 0.2 * np.sin(t * 17) * np.sin(t * 7.3)              # flicker
    lean = 0.35 * np.sin(t * 2.2)
    X, Y = S["X"], S["Y"]
    flame = ((X - 45.3 - lean * (51 - Y) / 3) ** 2 / 0.7
             + (Y - 49.4) ** 2 / (1.8 * fl) ** 2) < 1
    put(img, lum, flame, C(255, 200, 90) * (0.85 + 0.25 * fl), 1.0)
    put(img, lum, flame & (Y > 49.6), C(255, 245, 200), 1.0)
    return fl


def meteor(img, lum, t, pane):
    a, b = T_STAR
    if not a < t < b + 0.4:
        return
    q = (t - a) / (b - a)
    for k in range(14):
        p = q - k * 0.03
        if 0 <= p <= 1:
            f = (1 - k / 14) * (1 - smooth((t - b) / 0.4))
            m = disc(14 + 26 * p, 15 + 9 * p, 0.6) & pane
            img[m] = np.maximum(img[m], C(255, 255, 240) * f)
            lum[m] = np.maximum(lum[m], f)


# the cat: an orange loaf asleep on the desk, breathing slowly

def cat(img, lum, t):
    X, Y = S["X"], S["Y"]
    br = 1 + 0.05 * np.sin(t * 2 * np.pi / 3.2)  # one breath every 3.2 s
    body = ((X - 70) / 9.5) ** 2 + ((Y - 52.5) / (3.6 * br)) ** 2 < 1
    body &= Y < 56
    rim = ((X - 70) / 10.3) ** 2 + ((Y - 52.5) / (4.3 * br)) ** 2 < 1
    rim |= ((X - 61) / 4.3) ** 2 + ((Y - 51.6) / 3.7) ** 2 < 1
    put(img, lum, rim & (Y < 56), C(44, 24, 14), 0.2)              # outline
    stripes = np.sin(X * 1.6) > 0.55
    put(img, lum, body, C(222, 136, 60), 0.6)
    put(img, lum, body & stripes & (Y < 54), C(178, 96, 40), 0.5)
    head = ((X - 61) / 3.6) ** 2 + ((Y - 51.6) / 3.0) ** 2 < 1
    put(img, lum, head, C(230, 146, 68), 0.65)
    flick = np.exp(-((t - T_TWITCH) / 0.12) ** 2)
    for ex, tip in ((59.2, 47.4 - 1.2 * flick), (62.6, 47.4)):     # ears
        ear = (Y > tip) & (Y < 49.4) & (np.abs(X - ex) < (Y - tip) * 0.5)
        put(img, lum, ear, C(210, 128, 56), 0.6)
        put(img, lum, ear & (np.abs(X - ex) < (Y - tip) * 0.2),
            C(240, 170, 160), 0.6)
    for ex in (59.6, 62.4):                      # closed eyes: two curves
        put(img, lum, (np.abs(X - ex) < 0.9) & (np.abs(Y - 51.8 - 0.25 *
            (X - ex) ** 2) < 0.3), C(70, 40, 24), 0.3)
    put(img, lum, disc(61, 53, 0.45), C(230, 140, 140), 0.6)       # nose
    put(img, lum, disc(62.5, 54.8, 1.3) | disc(66, 55.2, 1.2),
        C(246, 236, 220), 0.8)                   # white paws tucked in
    sw = 0.8 * np.sin(t * 1.1)                   # the tail sways a little
    for s in np.linspace(0, 1, 24):
        x = 79 + 3 * np.sin(s * 2.4) + sw * s
        y = 55 - 4 * s * s
        put(img, lum, disc(x, y, 0.9), C(200, 116, 48), 0.55)
    z = (t * 0.5) % 1.0                          # a little z drifts up
    put(img, lum, disc(56 - z * 3, 47 - z * 6, 0.5 + z * 0.3),
        C(220, 220, 240) * np.sin(np.pi * z), 0.6)
    return br


def desk(img, lum, t):
    put(img, lum, box(2, 56, 88, 58.2), C(120, 84, 60), 0.6)       # top
    front = box(3, 58.2, 87, 66)
    put(img, lum, front, C(108, 66, 36) * (0.9 + 0.15 *
        S["grain"][front][:, None]), 0.4)
    for x in (14, 44, 74):
        put(img, lum, box(x - 9, 59.6, x + 9, 64.6) & ~box(x - 8.4, 60.2,
            x + 8.4, 64), C(80, 48, 26), 0.3)                       # drawers
        put(img, lum, box(x - 1.5, 61.8, x + 1.5, 62.6), C(210, 170, 90), 0.7)


def floor(img, lum, t):
    X, Y = S["X"], S["Y"]
    fl = Y >= 66
    plank = (X + (Y // 4) * 13) % 18 < 0.5
    put(img, lum, fl, C(82, 50, 30) * (0.85 + 0.2 * S["grain"][fl][:, None]),
        0.35)
    put(img, lum, fl & ((Y % 4 < 0.5) | plank), C(46, 28, 18), 0.15)
    r = np.hypot((X - 45) / 34, (Y - 82) / 9)
    rug = fl & (r < 1)
    put(img, lum, rug, C(150, 40, 44), 0.5)
    put(img, lum, rug & (np.abs(r - 0.8) < 0.07), C(230, 190, 100), 0.7)
    put(img, lum, rug & (r < 0.5), C(40, 56, 110), 0.45)
    put(img, lum, rug & (np.abs(r - 0.32) < 0.06), C(230, 190, 100), 0.7)


# light: dim moonlight until the lamp, then warm pools around each glow

def lighting(img, lum, t, on, pane):
    X, Y = S["X"], S["Y"]
    fl = 0.8 + 0.2 * np.sin(t * 17) * np.sin(t * 7.3)
    base = 0.30 + 0.60 * on        # only moonlight before the lamp
    glow = on * 0.9 * np.exp(-np.hypot(X - 10, (Y - 52) * 1.4) / 13)
    glow += 0.45 * fl * np.exp(-np.hypot(X - 45.3, Y - 50) / 6)
    cone = on * 0.35 * ((Y > 46) & (Y < 57) &
                        (np.abs(X - 10) < 3 + (Y - 46) * 0.9))
    k = base + glow + cone
    k = np.where(pane, 1.0, k)                   # the night outside stays
    tint = 1 + (glow + cone)[..., None] * (WARM / 255 - 0.7) * 0.5
    img *= k[..., None] * tint
    v = np.hypot((X - 45) / 60, (Y - 46) / 62)   # a soft vignette
    img *= (1 - 0.4 * smooth(v * 1.3 - 0.4))[..., None]


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    shift(0, 0)
    walls(img, lum, t)
    shift(6, 11)                      # the window sits right of the lamp
    pane = window(img, lum, t)
    n_snow = snowfall(img, lum, t, pane)
    meteor(img, lum, t, pane)
    shift(3, 11)
    typed_in(img, lum, t, "shelf", shelf)
    shift(0, 11)
    typed_in(img, lum, t, "desk", desk)
    on = lamp(img, lum, t)
    typed_in(img, lum, t, "mug", mug)
    typed_in(img, lum, t, "cat", cat)
    typed_in(img, lum, t, "floor", floor)
    lighting(img, lum, t, on, pane)
    fl = typed_in(img, lum, t, "candle", candle)    # glows: drawn last,
    shift(0, 0)                       # so the room light can't dim them
    n_lit = lights(img, lum, t)
    br = 1 + 0.05 * np.sin(t * 2 * np.pi / 3.2)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190      # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.35 + 0.65 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    hud = [f"lights {n_lit}/23", f"snowflakes {n_snow}",
           f"flame {fl:.2f}", f"cat breath {br:.2f}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
