"""ep 44 - penguins huddle through a blizzard. The huddle keeps shuffling."""
import numpy as np

# Emperor penguins sit out the polar winter on the open sea ice. In a
# storm they pack into a huddle and take turns: tiny steps, all together,
# so the birds on the cold edge slowly end up in the warm middle.
TITLE = "Why penguins take turns in the cold"
STYLE = "scene"
DURATION = 24.0
FPS = 30
ACCENT = (255, 196, 90)       # ear-patch gold
GLOW = 0.30
MUSIC = {"seed": 631, "mode": "minor"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
HORIZON = 58.0                # where the ice meets the sky
T_IN = {"huddle": (0.1, 1.1)}  # the huddle is typed in out of the snow
T_CHICK = 3.0                 # a chick peeks out of a parent's pouch
T_CALM = (9.0, 15.0)          # the blizzard dies down
T_SUN = (13.0, 19.0)          # the sun lifts off the horizon
T_SPREAD = (16.0, 21.0)       # warm again: the huddle loosens
WAVES = (2.0, 5.0, 8.0, 11.0)  # the huddle steps downwind in waves
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (0.3, "huddle"), (1.5, "blizzard"), (3.0, "chick"),
         (6.0, "shuffle"), (12.0, "calm"), (15.0, "sun"),
         (17.0, "breath"), (19.0, "sparkles"), (21.5, "frame")]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def put(img, lum, mask, col, l):
    img[mask] = col
    lum[mask] = l


def disc(cx, cy, r):
    return np.hypot(S["X"] - cx, S["Y"] - cy) < r


def dots(img, lum, xs, ys, col, l):
    """light single cells at scene points (snow, glints)"""
    c = (np.asarray(xs) * S["cols"] / W).astype(int)
    r = (np.asarray(ys) * S["rows"] / H).astype(int)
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


def calm(t):
    """0 in the blizzard, 1 once the wind has dropped"""
    return smooth((t - T_CALM[0]) / (T_CALM[1] - T_CALM[0]))


def wind(t):
    return 1.0 - 0.92 * calm(t)


def sunrise(t):
    return smooth((t - T_SUN[0]) / (T_SUN[1] - T_SUN[0]))


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(631)
    S.update(cols=cols, rows=rows, glint=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    n = 380
    S["snow"] = (rng.uniform(0, 96, n), rng.uniform(0, H, n),
                 rng.uniform(0.6, 1.4, n))
    ts = np.linspace(0, DURATION, 2401)
    S["drift"] = (ts, np.cumsum(wind(ts)) * (ts[1] - ts[0]))
    # rows of the huddle, back to front: (feet y, size, x of each bird)
    S["rows3"] = [(78.0, 0.92, np.linspace(18, 64, 7)),
                  (86.0, 1.10, np.linspace(9, 73, 8)),
                  (95.5, 1.30, np.linspace(15, 67, 6))]
    S["look"] = rng.choice([-1.0, 1.0], 21)


def sky(img, lum, t):
    c, X, Y = calm(t), S["X"], S["Y"]
    y = np.clip(Y / HORIZON, 0, 1)[..., None]
    cloud = np.sin(0.11 * X - 0.05 * Y - 1.7 * t) * np.sin(
        0.07 * X + 0.13 * Y - 0.9 * t)
    storm = (C(34, 42, 70) * (1 - y) + C(92, 104, 132) * y) * (
        1 + 0.16 * cloud[..., None])
    k = np.clip(y / 0.62, 0, 1)
    high = C(26, 38, 104) * (1 - k) + C(198, 112, 150) * k
    k = np.clip((y - 0.62) / 0.38, 0, 1)
    dawn = high * (1 - k) + C(255, 184, 118) * k
    img[:] = storm * (1 - c) + dawn * c
    lum[:] = 0.3


def iceberg(img, lum, t):
    """a flat-topped iceberg frozen into the sea ice, far left"""
    X, Y, s = S["X"], S["Y"], sunrise(t)
    top = 46.5 + 1.3 * np.maximum(0, 9 - X)
    berg = (X > 3) & (X < 37 - 0.4 * (Y - 46)) & (Y > top) & (Y < HORIZON)
    face = C(150, 196, 232) + 16 * np.sin(X * 1.7)[..., None]
    warm = C(232, 188, 214)
    col = face * (1 - 0.5 * s) + warm * 0.5 * s
    img[berg], lum[berg] = col[berg], 0.55
    lid = berg & (Y < top + 1.4)
    put(img, lum, lid, C(228, 242, 254) * (1 - s) + C(255, 214, 200) * s,
        0.8)


def snowfield(img, lum, t):
    X, Y, s = S["X"], S["Y"], sunrise(t)
    g = Y >= HORIZON
    d = np.clip((Y - HORIZON) / (H - HORIZON), 0, 1)[..., None]
    cold = C(150, 164, 194) * (1 - d) + C(188, 198, 226) * d
    warm = C(252, 204, 186) * (1 - d) + C(232, 222, 238) * d
    ridge = 0.07 * np.sin(0.9 * Y + 0.21 * X + 2 * np.sin(0.05 * X))
    col = (cold * (1 - s) + warm * s) * (1 + ridge[..., None])
    img[g], lum[g] = col[g], 0.45


def sparkles(img, lum, t):
    """low sun: ice crystals in the snow catch the light"""
    s = sunrise(t)
    if s <= 0:
        return
    g = S["glint"]
    tw = np.sin(t * 3.0 + g * 400) ** 2
    m = (S["Y"] > HORIZON + 2) & (g > 0.982) & (tw > 0.55)
    put(img, lum, m, C(255, 252, 236), s)


def penguin(img, lum, cx, by, sz, look, light):
    """one emperor penguin, feet at (cx, by), beak towards look"""
    X, Y = S["X"], S["Y"]
    h = 5.3 * sz
    u = (Y - (by - h)) / h                     # -1 shoulders .. 1 feet
    half = 3.0 * sz * np.sqrt(np.clip(1 - u * u, 0, 1)) * (1 + 0.16 * u)
    dx = X - cx
    hx, hy = cx + 0.5 * look * sz, by - 2 * h - 0.4 * sz
    hd = np.hypot(X - hx, Y - hy)
    rim = ((np.abs(dx) < half + 0.7) & (np.abs(u) < 1.08)) | (
        hd < 1.9 * sz + 0.7)
    put(img, lum, rim, C(12, 14, 26), 0.15)          # dark outline
    body = (np.abs(dx) < half) & (np.abs(u) < 1)
    put(img, lum, body | (hd < 1.9 * sz), C(46, 52, 76) * light, 0.35)
    belly = body & (np.abs(dx - 0.8 * look * sz) < half * 0.6) & (u > -0.7)
    put(img, lum, belly, C(242, 242, 246) * light, 0.9)
    put(img, lum, belly & (u < -0.3), C(255, 228, 156) * light, 0.9)
    ear = np.hypot(X - hx + 0.2 * look * sz, Y - hy - 1.0 * sz) < 0.9 * sz
    put(img, lum, ear, C(255, 178, 46) * light, 1.0)
    k = np.arange(4)
    bx = hx + look * (1.6 + 0.6 * k) * sz
    by_ = hy + (0.1 + 0.25 * k) * sz
    dots(img, lum, bx, by_, C(30, 30, 44), 0.3)
    dots(img, lum, bx[:2], by_[:2] + 0.8, C(240, 120, 70) * light, 0.8)


def shuffle(x0, t):
    """each wave of small steps moves the whole huddle downwind"""
    step = 0.0
    for w in WAVES:
        step = step + 1.1 * smooth((t - w - (x0 - 15) / 30) / 0.6)
    return step


def spread(t):
    return smooth((t - T_SPREAD[0]) / (T_SPREAD[1] - T_SPREAD[0]))


def huddle(img, lum, t):
    s, sp = sunrise(t), spread(t)
    light = 0.8 + 0.2 * calm(t)
    birds = []
    k = 0
    for by, sz, xs in S["rows3"]:
        for x0 in xs:
            x = 43 + (x0 + shuffle(x0, t) - 41) * (1 + 0.14 * sp)
            bob = 0.25 * np.sin(2 * np.pi * t / 3.2 + k)
            birds.append((x, by + 1.2 * sp * (by - 86) / 9 + bob, sz, k))
            k += 1
    if s > 0:                                  # long shadows, sun right
        X, Y = S["X"], S["Y"]
        for x, by, sz, k in birds:
            sh = np.hypot((X - x + 7 * sz) / (8 * sz), (Y - by) / 0.9) < 1
            img[sh] = img[sh] * (1 - 0.3 * s) + C(96, 112, 178) * 0.3 * s
    for x, by, sz, k in birds:
        penguin(img, lum, x, by, sz, S["look"][k], light)
    return birds


def chick(img, lum, t, birds):
    """a grey chick pokes its head out of a parent's brood pouch"""
    up = smooth((t - T_CHICK) / 0.8)
    if up <= 0:
        return
    x, by, sz, k = birds[-4]                   # front row, middle bird
    X, Y = S["X"], S["Y"]
    cx = x + 0.3 * np.sin(t * 2.2)
    cy = by - 1.5 - 3.4 * up
    vis = Y < by - 0.4
    put(img, lum, vis & disc(cx, cy + 3.2, 3.6), C(16, 16, 26), 0.2)
    put(img, lum, vis & disc(cx, cy + 3.4, 2.9), C(120, 124, 146), 0.5)
    put(img, lum, vis & disc(cx, cy, 3.0), C(14, 14, 22), 0.2)
    put(img, lum, vis & disc(cx, cy + 0.5, 1.9), C(252, 252, 255), 0.95)
    put(img, lum, vis & disc(cx + 0.9, cy + 0.1, 0.5), C(14, 14, 22), 0.2)


def breath(img, lum, t, birds):
    """in -38 °C every breath turns to a little cloud of ice"""
    for x, by, sz, k in birds:
        a = (t * 0.45 + k * 0.37) % 1.0         # one puff every 2.2 s
        if a > 0.6:
            continue
        look = S["look"][k]
        hx = x + look * 3.2 * sz + look * 2.5 * a + 2 * a * wind(t)
        hy = by - 2 * 5.3 * sz - 0.6 * sz - 2.5 * a
        puff = disc(hx, hy, 0.6 + 1.2 * a)
        put(img, lum, puff, C(236, 242, 255) * (1 - a), 0.7 * (1 - a))


def fog(img, lum, t):
    f = (1 - calm(t)) * (0.04 + 0.55 * np.clip(
        (HORIZON + 24 - S["Y"]) / 24, 0, 1))
    img[:] = img * (1 - f[..., None]) + C(112, 122, 150) * f[..., None]


def sun(img, lum, t):
    s = sunrise(t)
    if s <= 0:
        return
    X, Y = S["X"], S["Y"]
    cy = HORIZON + 6 - 12.5 * s                # rises from below the ice
    d = np.hypot(X - 70, Y - cy)
    glow = np.exp(-(d / 15) ** 2) * s * (Y < HORIZON)
    img += C(130, 70, 14) * glow[..., None]
    lum += 0.3 * glow
    put(img, lum, (d < 5.6) & (Y < HORIZON), C(255, 168, 70), 1.0)
    put(img, lum, (d < 4.4) & (Y < HORIZON), C(255, 246, 214), 1.0)


def blizzard(img, lum, t):
    """wind-driven snow: long streaks in the storm, soft flakes after"""
    ts, dr = S["drift"]
    d = np.interp(t, ts, dr)
    x0, y0, v = S["snow"]
    w = wind(t)
    n = int(len(x0) * (0.25 + 0.75 * w))
    xs = (x0[:n] + 46 * d * v[:n]) % 96 - 3
    ys = (y0[:n] + 9 * t * v[:n]) % H
    L = 5.0 * w + 0.3
    for k in range(5):
        c = C(244, 248, 255) * (1 - 0.12 * k)
        dots(img, lum, xs - L * k / 4, ys - 0.2 * L * k / 4, c, 0.85)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    iceberg(img, lum, t)
    snowfield(img, lum, t)
    sparkles(img, lum, t)
    birds = typed_in(img, lum, t, "huddle", huddle)
    chick(img, lum, t, birds)
    breath(img, lum, t, birds)
    fog(img, lum, t)
    sun(img, lum, t)
    blizzard(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth(t / 0.6) * smooth((DURATION - t) / 0.8)
    hud = [f"wind {int(round(88 * wind(t)))} km/h",
           f"air {int(round(-38 + 12 * sunrise(t)))}°C",
           f"huddle +{int(round(35 - 12 * spread(t)))}°C"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
