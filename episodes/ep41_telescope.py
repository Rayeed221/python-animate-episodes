"""ep 41 - a rooftop telescope finds Saturn. Its rings are only 10 m thick."""
import numpy as np

# A city rooftop at night. A small telescope swings up and finds Saturn,
# its moons arrive one by one, then the power goes out across the city
# and the stars that the street lights were hiding come out.
TITLE = "ASCII Rooftop Telescope"
STYLE = "scene"
DURATION = 24.0
FPS = 30
ACCENT = (240, 200, 120)      # Saturn gold
GLOW = 0.45
MUSIC = {"seed": 587, "mode": "space"}

LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0
H = 106.0
WARM = np.array([255, 196, 120])
T_SWING = (0.3, 0.8)          # the telescope swings up to Saturn
T_VIEW = (0.9, 1.4)           # the eyepiece view opens around it
T_MOONS = (4.5, 1.6)          # a moon shows up every 1.6 s
T_CUT = 12.5                  # the city's power goes out
T_STARS = (13.0, 5.0)         # the hidden stars come out
T_CANDLE = 13.8               # someone lights candles on the roof
T_METEOR = (18.6, 0.8)        # a Geminid meteor streaks across
CAT = (20.5, 77.2)            # a cat asleep on the parapet
SAT = (62.0, 28.0)            # Saturn in the sky = centre of the view
VIEW_R = 20.0                 # eyepiece view radius
HEAD = (32.0, 74.0)           # tripod head
S = {}

FOCUS = [(0.0, "sky"), (0.3, "telescope"), (0.9, "eyepiece"),
         (2.3, "saturn"), (4.5, "moons"), (9.5, "cat"),
         (12.5, "power_cut"), (13.8, "candles"), (15.5, "milky_way"),
         (18.6, "meteor"), (21.5, "frame")]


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


def seg(x0, y0, x1, y1, w):
    """a thick line from (x0, y0) to (x1, y1)"""
    X, Y = S["X"], S["Y"]
    dx, dy = x1 - x0, y1 - y0
    u = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(X - x0 - u * dx, Y - y0 - u * dy) < w / 2


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(587)
    X, Y = (j + 0.5) * W / cols, (i + 0.5) * H / rows
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)), X=X, Y=Y)
    n = 260                   # 30 bright stars beat the city glow
    sx, sy = rng.uniform(0, W, n), rng.uniform(1, 60, n)
    S["star_cell"] = ((sy / H * rows).astype(int),
                      (sx / W * cols).astype(int))
    S["star_b"] = np.where(np.arange(n) < 30, 1.0, rng.uniform(0.3, 0.75, n))
    S["star_t"] = T_STARS[0] + rng.uniform(0, T_STARS[1], n)
    S["star_ph"] = rng.uniform(0, 6.3, n)
    near = -np.ones((rows, cols), int)
    far = np.zeros((rows, cols), bool)
    win, xs, x = -np.ones((rows, cols), int), [], -2.0
    while x < W:              # the far skyline, then the near one
        w = rng.uniform(6, 13)
        far |= box(x, rng.uniform(50, 62), x + w - 0.5, 80)
        x += w
    x = -1.0
    while x < W:
        w, top = rng.uniform(5, 10), rng.uniform(56, 71)
        near[box(x, top, x + w - 0.7, 80)] = 1
        for wx in np.arange(x + 1.3, x + w - 1.5, 2.2):
            for wy in np.arange(top + 1.6, 79, 2.6):
                cell = (np.abs(X - wx) < 0.55) & (np.abs(Y - wy) < 0.5)
                win[cell] = len(xs)
                xs.append(wx)
        x += w
    m = len(xs)
    S.update(near=near >= 0, far=far, win=win,
             w_cut=T_CUT + 1.3 * np.array(xs) / W,
             w_lit=rng.random(m) < 0.55, w_tv=rng.random(m) < 0.15,
             w_candle=rng.random(m) < 0.07, w_ph=rng.uniform(0, 6.3, m))


def power_cut(t):
    """0 = the city is lit, 1 = blackout"""
    return smooth((t - T_CUT) / 2.5)


def sky(img, lum, t):
    y = np.clip(S["Y"] / 62.0, 0, 1)[..., None]
    glow = 1 - 0.8 * power_cut(t)            # city light fades with power
    low = C(28, 38, 100) + glow * C(54, 26, 10)
    img[:] = C(8, 14, 48) * (1 - y) + low * y
    lum[:] = 0.25


def milky_way(img, lum, t):
    k = smooth((t - T_STARS[0] - 1.0) / 4.0)
    if k <= 0:
        return
    X, Y = S["X"], S["Y"]
    d = (Y + 0.49 * X - 58) / 1.11           # distance from the band's spine
    band = np.exp(-(d / 7.0) ** 2) * (0.5 + 0.5 * S["grain"]) * (Y < 64)
    img += C(110, 104, 150) * (band * k)[..., None]


def stars(img, lum, t):
    r, c = S["star_cell"]
    vis = np.where(S["star_b"] >= 1, 1.0, smooth((t - S["star_t"]) / 1.5))
    tw = 0.65 + 0.35 * np.sin(t * 2.6 + S["star_ph"]) ** 2     # twinkle
    b = S["star_b"] * vis * tw
    img[r, c] = np.maximum(img[r, c], C(235, 238, 255) * b[:, None])
    lum[r, c] = np.maximum(lum[r, c], b)
    return int((vis > 0.5).sum())


def city(img, lum, t):
    off = power_cut(t)
    put(img, lum, S["far"], C(56, 50, 104) * (1 - 0.45 * off), 0.3)
    put(img, lum, S["near"], C(20, 22, 38), 0.3)
    win = S["win"]
    m = win >= 0
    k = win[m]
    on = S["w_lit"][k] * (1 - smooth((t - S["w_cut"][k]) / 0.25))
    col = np.where(S["w_tv"][k][:, None], C(140, 170, 255), WARM)
    fl = 0.4 + 0.1 * np.sin(t * 9 + S["w_ph"][k] * 5)
    cand = S["w_candle"][k] * smooth((t - S["w_cut"][k] - 0.6) / 0.8) * fl
    img[m] = (C(28, 28, 44) + col * on[:, None]
              + C(230, 130, 50) * cand[:, None])
    lum[m] = 0.3 + 0.6 * np.maximum(on, cand)


def roof(img, lum, t):
    X, Y = S["X"], S["Y"]
    put(img, lum, box(0, 80, W, 87), C(106, 102, 116), 0.45)     # parapet
    put(img, lum, box(0, 79.2, W, 80.4), C(144, 140, 152), 0.5)  # its cap
    put(img, lum, Y >= 87, C(72, 68, 80), 0.35)                   # floor
    grout = (Y >= 87) & ((np.sin(X * 0.9 + Y * 0.12) > 0.94) |
                         (np.sin(Y * 1.25) > 0.95))
    put(img, lum, grout, C(50, 48, 58), 0.3)
    put(img, lum, box(72.4, 58.4, 86.6, 88), C(18, 22, 34), 0.3)  # tank
    put(img, lum, box(73, 59, 86, 88), C(48, 84, 132), 0.45)
    put(img, lum, box(73, 59, 86, 88) & (np.sin(Y * 1.1) > 0.75),
        C(74, 112, 160), 0.5)                                     # ribs
    put(img, lum, box(75, 56.6, 84, 59), C(36, 62, 104), 0.45)    # lid
    put(img, lum, box(3, 55, 4.2, 88), C(130, 104, 64), 0.4)      # pole
    sway = 0.35 * np.sin(t * 1.4)                                 # plant
    put(img, lum, box(52.4, 76.8, 55.6, 79.4), C(176, 92, 60), 0.5)
    for dx, dy, r in ((0, 74.4, 2.4), (-1.4, 75.6, 1.8), (1.5, 75.4, 1.8)):
        put(img, lum, disc(54 + dx + sway, dy, r), C(62, 128, 72), 0.5)
    put(img, lum, box(45, 76.6, 47, 79.2), C(206, 120, 48), 0.6)  # tea


def lantern_light(img, t):
    """warm light from the lantern and the bulbs on the rooftop"""
    X, Y = S["X"], S["Y"]
    fl = 0.92 + 0.06 * np.sin(t * 13) * np.sin(t * 7.3)
    pool = np.exp(-((X - 10) ** 2 + ((Y - 79) * 1.4) ** 2) / 420) * fl
    k = 0.7 + 0.9 * pool + 0.25 * np.exp(-((Y - 64) ** 2) / 90)
    tint = 1 + (WARM / 255 - 1) * np.clip(pool, 0, 1)[..., None] * 0.6
    roof = (Y > 79)[..., None] | box(72, 57, 86, 88)[..., None]
    img[:] = np.where(roof, img * k[..., None] * tint, img)


def telescope(img, lum, t):
    a = np.radians(20 + 39.8 * smooth((t - T_SWING[0]) / T_SWING[1]))
    hx, hy = HEAD
    ux, uy = np.cos(a), -np.sin(a)           # along the tube, up and right
    nx, ny = uy, -ux                         # the tube's top side
    fx, fy, bx, by = hx + 16 * ux, hy + 16 * uy, hx - 6 * ux, hy - 6 * uy
    for lx, ly in ((25, 98), (32, 100), (39, 98)):
        put(img, lum, seg(hx, hy + 1, lx, ly, 1.0), C(124, 126, 142), 0.5)
    put(img, lum, seg(bx, by, fx, fy, 4.4), C(14, 16, 24), 0.2)    # outline
    put(img, lum, seg(bx, by, fx, fy, 3.0), C(228, 224, 212), 0.75)
    put(img, lum, seg(fx - 4 * ux, fy - 4 * uy, fx, fy, 3.8),
        C(204, 198, 186), 0.75)                                  # dew shield
    put(img, lum, seg(hx + 2 * ux + 2.6 * nx, hy + 2 * uy + 2.6 * ny,
                      hx + 8 * ux + 2.6 * nx, hy + 8 * uy + 2.6 * ny, 1.3),
        C(44, 46, 58), 0.4)                                      # finder
    put(img, lum, disc(hx, hy, 1.6), C(60, 62, 74), 0.4)


def lantern(img, lum, t):
    fl = 0.88 + 0.1 * np.sin(t * 13) * np.sin(t * 7.3)
    put(img, lum, box(8.6, 72.2, 11.4, 73.3), C(40, 38, 40), 0.3)
    put(img, lum, disc(10, 75.2, 2.0), C(255, 206, 120) * fl, 1.0)
    put(img, lum, box(8.4, 77.0, 11.6, 78.8), C(52, 46, 44), 0.3)
    for p in range(6):                       # steam rising from the tea
        h = (t * 2.2 + p * 1.3) % 7.0
        x = 46 + 0.9 * np.sin(t * 1.7 + p * 2.0) * h / 7
        put(img, lum, disc(x, 75.8 - h, 0.5), C(196, 198, 212) * (1 - h / 7),
            0.5 * (1 - h / 7))


def fairy_lights(img, lum, t):
    X, Y = S["X"], S["Y"]

    def sag(x):
        return 58.5 + 7 * (1 - ((x - 38) / 34) ** 2)
    put(img, lum, (X > 4) & (X < 72) & (np.abs(Y - sag(X)) < 0.45),
        C(30, 28, 34), 0.3)
    cols = [C(255, 190, 90), C(255, 120, 150), C(140, 230, 140),
            C(120, 180, 255)]
    for n, x in enumerate(np.arange(6, 71, 3.6)):
        tw = 0.7 + 0.3 * np.sin(t * 2.2 + n * 1.7) ** 2
        put(img, lum, disc(x, sag(x) + 0.9, 0.8), cols[n % 4] * tw, tw)


def saturn(img, lum, t, k, inside):
    X, Y = S["X"], S["Y"]
    cx = SAT[0] + 0.22 * np.sin(t * 7.1) * np.sin(t * 2.3)   # air shimmer
    cy = SAT[1] + 0.18 * np.sin(t * 5.3)
    dx, dy, f = (X - cx) / k, (Y - cy) / k, -0.35            # ring roll
    u = dx * np.cos(f) + dy * np.sin(f)
    v = -dx * np.sin(f) + dy * np.cos(f)
    e = np.hypot(u, v / 0.30)                # rings tilted 17 degrees to us
    ring = np.select([e < 9.2, e < 10.8, e < 14.6, e < 15.3, e < 17.6],
                     [0.0, 0.35, 1.0, 0.06, 0.78], 0.0)[..., None]
    body = (u / 7.6) ** 2 + (v / 6.9) ** 2
    band = (0.5 + 0.5 * np.sin(v * 1.9 + 0.6))[..., None]
    col = C(238, 214, 160) * (1 - 0.45 * band) + C(198, 150, 92) * 0.45 * band
    col = col * (0.55 + 0.45 * np.sqrt(np.clip(1 - body, 0, 1)))[..., None]
    es = np.hypot(u, (v + 1.5) / 0.30)       # the rings' shadow on the globe
    shade = (v < 0.4) & (es > 10.8) & (es < 17.6)
    col = np.where(shade[..., None], col * 0.42, col)
    rc = C(234, 216, 176)
    back = inside & (v < 0) & (body >= 1)
    img[back] = (img * (1 - ring) + rc * ring)[back]
    planet = inside & (body < 1)
    img[planet], lum[planet] = col[planet], 0.8
    front = inside & (v >= 0)
    img[front] = (img * (1 - ring) + rc * ring)[front]
    lum[inside] = np.maximum(lum[inside], 0.75 * ring[..., 0][inside])
    return u, v


def moons(img, lum, t, u, v, inside):
    n = 0
    for i, (mu, mv) in enumerate(((-18.4, 1.8), (18.1, -1.6),
                                  (-14.8, 9.0), (13.6, -10.4))):
        a = smooth((t - T_MOONS[0] - i * T_MOONS[1]) / 0.6)
        put(img, lum, inside & (np.hypot(u - mu, v - mv) < 1.1),
            C(242, 238, 222) * a, a)
        n += a > 0.5
    return n


def eyepiece(img, lum, t):
    """the view through the telescope opens around Saturn"""
    k = smooth((t - T_VIEW[0]) / T_VIEW[1])
    cx, cy = SAT
    d = np.hypot(S["X"] - cx, S["Y"] - cy)
    g = smooth((t - 0.6) / 0.3) * (1 - k)    # glint: the scope finds it
    arms = ((np.abs(S["X"] - cx) < 0.4) & (np.abs(S["Y"] - cy) < 3.5 * g)) | (
        (np.abs(S["Y"] - cy) < 0.5) & (np.abs(S["X"] - cx) < 4.5 * g))
    put(img, lum, arms | (d < 0.8), C(255, 232, 170), 1.0)
    if k <= 0.02:
        return 0, 0
    inside = d < VIEW_R * k - 0.4
    put(img, lum, inside, C(3, 4, 12), 0.15)
    u, v = saturn(img, lum, t, k, inside)
    n = moons(img, lum, t, u, v, inside)
    put(img, lum, np.abs(d - VIEW_R * k) < 0.6, C(150, 176, 222), 0.8)
    return k, n


def cat(img, lum, t):
    """a ginger cat asleep on the parapet, breathing slowly"""
    X, Y = S["X"], S["Y"]
    cx, cy = CAT
    b = 1 + 0.06 * np.sin(2 * np.pi * t / 3.2)          # one breath / 3.2 s
    body = ((X - cx) / 4.2) ** 2 + ((Y - cy) / (2.1 * b)) ** 2
    ears = (seg(15.0, 75.8, 15.3, 74.3, 1.1) |
            seg(16.6, 75.8, 16.9, 74.3, 1.1))
    tail = seg(cx + 3.8, cy + 1.2, cx + 0.4, cy + 2.0, 1.0)
    shape = (body < 1) | disc(15.8, 76.8, 1.9) | ears | tail
    edge = ((((X - cx) / 4.8) ** 2 + ((Y - cy) / 2.7) ** 2) < 1) | disc(
        15.8, 76.8, 2.5) | seg(15.0, 76.0, 15.3, 73.8, 1.8) | seg(
        16.6, 76.0, 16.9, 73.8, 1.8)
    put(img, lum, edge & ~shape, C(26, 20, 22), 0.25)   # dark outline
    fur = C(222, 136, 60) * (0.8 + 0.4 * np.sin(X * 2.1) ** 8)[..., None]
    img[shape], lum[shape] = fur[shape], 0.7
    put(img, lum, box(14.8, 76.7, 15.6, 77.1), C(60, 36, 28), 0.3)   # eye


def candles(img, lum, t):
    """after the power cut, two candles light up on the parapet"""
    for i, x in enumerate((60.0, 64.2)):
        on = smooth((t - T_CANDLE - 0.7 * i) / 0.6)
        put(img, lum, box(x - 0.5, 77.2, x + 0.5, 79.2), C(236, 226, 204),
            0.6)
        fl = 0.85 + 0.15 * np.sin(t * 11 + i) * np.sin(t * 6.7 + 2 * i)
        put(img, lum, disc(x, 76.2 - 0.15 * fl, 0.75 * on),
            C(255, 190, 90) * fl, 1.0)
        halo = disc(x, 76.2, 3.2 * on) & ~disc(x, 76.2, 0.8)
        img[halo] = img[halo] * 0.6 + C(150, 90, 40) * 0.4 * on


def meteor(img, lum, t):
    """one bright Geminid streaks down to the right"""
    p = (t - T_METEOR[0]) / T_METEOR[1]
    if p <= 0 or p >= 1.4:
        return
    hx, hy = 6 + 28 * min(p, 1), 6 + 13 * min(p, 1)
    fade = 1 - smooth((p - 0.9) / 0.5)
    for k in range(10):                      # the tail fades behind it
        a = fade * (1 - k / 10)
        put(img, lum, disc(hx - 1.7 * k, hy - 0.8 * k, 0.8 - 0.04 * k),
            C(220, 236, 255) * a, a)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    milky_way(img, lum, t)
    n_stars = stars(img, lum, t)
    put(img, lum, disc(-4 + 4.0 * t, 4.5, 0.5),
        C(255, 90, 80) * (0.6 + 0.4 * np.sin(t * 6.3)), 0.8)    # a plane
    city(img, lum, t)
    roof(img, lum, t)
    lantern_light(img, t)
    telescope(img, lum, t)
    lantern(img, lum, t)
    cat(img, lum, t)
    candles(img, lum, t)
    meteor(img, lum, t)
    fairy_lights(img, lum, t)
    zoom, n_moons = eyepiece(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth(t / 0.6 + 0.35) * smooth((DURATION - t) / 0.8)
    hud = [f"zoom {int(1 + 149 * zoom)}x", f"moons {n_moons}/4",
           f"stars {n_stars}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
