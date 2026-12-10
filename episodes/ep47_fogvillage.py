"""ep 47 - fog lifts off a mustard field. Sunshine turns it back to vapour."""
import numpy as np

# A village in Bangladesh on a December morning. By dawn the air has cooled
# to its dew point, so its water hangs in the air as tiny droplets: fog.
# The sun warms the air above the dew point and the droplets evaporate.
# The fog thins from the ground up and lifts off the mustard field.
TITLE = "Why fog lifts when the sun comes up"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (250, 200, 50)       # mustard yellow
GLOW = 0.30                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 563, "mode": "bright"}   # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
T_SUN = 0.5                   # the sun glows through the fog
T_FIRE = 1.1                  # the kitchen fire (chula) is lit in the hut
T_LIFT = 3.0                  # the sun starts to warm the air
T_BIRDS = 6.0                 # egrets cross the sky
DEW = 12.0                    # dew point at dawn, °C: the air is saturated
AIR = 19.0                    # air temperature by mid-morning, °C
DRY = 3.0                     # how fast warmer air dries the fog, °C
VP = (45.0, 57.0)             # where the field rows meet the horizon
POND = (24.0, 100.0, 26.0, 12.0)   # the village pond: centre x, y, radii
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (0.5, "sun"), (1.1, "hut"), (2.0, "palm"),
         (3.0, "fog"), (4.5, "ducks"), (6.0, "egrets"), (9.0, "field"),
         (12.0, "pond"), (15.0, "sunlight"), (18.0, "smoke"),
         (21.5, "frame")]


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


def oval(cx, cy, rx, ry):
    return np.hypot((S["X"] - cx) / rx, (S["Y"] - cy) / ry) < 1


def dots(img, lum, xs, ys, col, l):
    """paint single cells at scene points"""
    j = (np.asarray(xs) * S["cols"] / W).astype(int)
    i = (np.asarray(ys) * S["rows"] / H).astype(int)
    ok = (i >= 0) & (i < S["rows"]) & (j >= 0) & (j < S["cols"])
    img[i[ok], j[ok]] = np.broadcast_to(col, (len(ok), 3))[ok]
    lum[i[ok], j[ok]] = np.broadcast_to(l, ok.shape)[ok]


def air(t):
    """the sun warms the air: from the dew point at dawn up to 19 °C"""
    return DEW + (AIR - DEW) * smooth((t - T_LIFT) / 18)


def lift(t):
    """share of the fog gone: none while the air sits at its dew point"""
    return 1 - np.exp(-(air(t) - DEW) / DRY)


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    X, Y = (j + 0.5) * W / cols, (i + 0.5) * H / rows
    rng = np.random.default_rng(563)
    S.update(cols=cols, rows=rows, X=X, Y=Y, grain=rng.random((rows, cols)))
    S["trees"] = 56 - 2.6 * np.abs(np.sin(X / 3.1)) - 1.8 * np.sin(X / 8 + 1)
    S["birds"] = (rng.uniform(-14, 0, 4), rng.uniform(24, 36, 4),
                  rng.uniform(0, 6.3, 4))
    S["smoke"] = (rng.uniform(0, 1, 30), rng.uniform(0.7, 1.3, 30))
    S["ducks"] = [(6.0, 94.5, 0.9), (14.0, 97.5, 0.7), (25.0, 100.5, 0.5)]


def sky(img, lum, t):
    c, Y = lift(t), S["Y"]
    y = np.clip(Y / 57, 0, 1)[..., None]
    dawn = C(150, 158, 185) * (1 - y) + C(238, 182, 150) * y
    day = C(70, 132, 215) * (1 - y) + C(172, 206, 236) * y
    img[:] = dawn * (1 - c) + day * c
    lum[:] = 0.3


def sun(img, lum, t, on, water):
    """a red disc through the fog, turning gold as it climbs"""
    X, Y = S["X"], S["Y"]
    a, c = smooth((t - T_SUN) / 0.8), lift(t)
    sx, sy = 43.0, 47.0 - 9.0 * smooth(t / 24)
    d = np.hypot(X - sx, Y - sy)
    halo = (a * (0.55 - 0.2 * c) * np.exp(-d / (6 + 3 * c)))[..., None]
    img[:] = img * (1 - halo) + C(255, 205, 140) * halo
    disc = C(250, 112, 70) * (1 - c) + C(255, 204, 72) * c
    put(img, lum, d < 4.6, img[d < 4.6] * (1 - a) + disc * a, 0.9 * a)
    gl = water & (np.abs(X - sx - 0.5 * np.sin(Y * 2 + t)) < 1.6) & \
        (np.sin(Y * 4.2 - t * 3) > 0.2)            # its path on the pond
    img[gl] = img[gl] * (1 - 0.6 * a * c) + C(255, 214, 120) * 0.6 * a * c
    win = np.exp(-np.hypot(X - 61.2, Y - 64) / 3.5)[..., None] * on
    img[:] = img + win * 0.85 * (C(255, 170, 80) - img).clip(0)
    put(img, lum, box(59.6, 62, 62.9, 66),
        C(60, 40, 35) + on * C(195, 160, 75), 0.4 + 0.6 * on)


def hut(img, lum, t):
    """mud walls, a tin roof, and a kitchen fire behind the window"""
    X, Y = S["X"], S["Y"]
    put(img, lum, box(55, 57, 84, 73.5), C(66, 42, 32), 0.3)      # outline
    put(img, lum, box(56, 58, 83, 73), C(178, 126, 84), 0.5)
    put(img, lum, box(56, 70.5, 83, 73), C(140, 96, 64), 0.45)    # plinth
    k = (Y - 47) / 11.0
    roof = (k > 0) & (k < 1) & (np.abs(X - 69.5) < 10 + 7 * k)
    edge = (k > -0.1) & (k < 1.08) & (np.abs(X - 69.5) < 10.8 + 7 * k)
    put(img, lum, edge, C(60, 56, 60), 0.3)
    tin = 0.82 + 0.18 * np.sin(X * 3.2)                 # corrugated sheet
    img[roof] = C(158, 160, 170) * tin[roof][:, None]
    lum[roof] = 0.55
    put(img, lum, roof & (np.sin(X * 0.9 + 2) > 0.8), C(168, 98, 60), 0.5)
    put(img, lum, box(66.5, 61.5, 72, 73), C(82, 52, 38), 0.35)   # door
    on = smooth((t - T_FIRE) / 0.4) * \
        (0.85 + 0.15 * np.sin(t * 9) * np.sin(t * 5.3))
    put(img, lum, box(59, 61.5, 63.5, 66.5), C(40, 28, 26), 0.3)
    put(img, lum, box(59.6, 62, 62.9, 66),
        C(60, 40, 35) + on * C(195, 150, 70), 0.4 + 0.6 * on)
    return on


def palm(img, lum, t, bx, by, tx, ty):
    """a date palm: hatched trunk, a crown of fronds, a sap pot"""
    X, Y = S["X"], S["Y"]
    k = np.clip((by - Y) / (by - ty), 0, 1)
    cx = bx + (tx - bx) * k
    trunk = (Y < by) & (Y > ty) & (np.abs(X - cx) < 1.1 - 0.3 * k)
    put(img, lum, trunk, C(120, 88, 60), 0.5)
    hatch = np.sin((Y + (X - cx) * 1.5) * 2.4) > 0.35
    put(img, lum, trunk & hatch, C(78, 55, 40), 0.35)
    s = np.linspace(0, 1, 28)
    sway = 0.06 * np.sin(t * 1.3 + bx)
    for a in np.radians(np.arange(-170, 0, 20)) + sway:
        xs = tx + np.cos(a) * s * 10
        ys = ty + np.sin(a) * s * 7 + s ** 2 * 4.5     # fronds droop
        dots(img, lum, xs, ys, C(72, 128, 62), 0.7)
        dots(img, lum, xs, ys + 0.8, C(48, 98, 48), 0.6)
    pot = np.hypot(X - tx, (Y - ty - 3.2) * 1.2) < 1.7    # sap pot
    put(img, lum, pot, C(192, 100, 55), 0.7)


def fog(img, lum, t):
    """dense at dawn, thickest low down; as the air warms past its dew
    point the droplets evaporate, so it clears from the ground up"""
    X, Y = S["X"], S["Y"]
    c = lift(t)                               # share evaporated so far
    height = 0.35 + 0.65 * smooth((Y - 30) / 30)    # low and thick
    wisp = 0.78 + 0.22 * np.sin(X / 6 - t * 0.35 + Y / 9) \
        * np.sin(X / 13 + t * 0.2 - Y / 17)
    clear = smooth((Y - (112 - 70 * c)) / 12)       # clear line climbs
    F = np.clip((0.66 - 0.6 * c) * height * wisp * (1 - clear), 0, 0.95)
    mist = C(186, 192, 208) * (1 - c) + C(240, 232, 220) * c
    img[:] = img * (1 - F[..., None]) + mist * F[..., None]
    lum[:] = lum * (1 - F) + 0.3 * F


def ducks(img, lum, t, water):
    """three ducks paddle across; each leaves a V-shaped wake behind it"""
    X, Y = S["X"], S["Y"]
    for x0, y0, v in S["ducks"]:
        x, y = x0 + v * t, y0 + 0.15 * np.sin(t * 3 + x0)
        behind = x - X                              # the wake trails behind
        wake = water & (behind > 1) & (behind < 10) & \
            (np.abs(np.abs(Y - y - 0.5) - behind * 0.35) < 0.3)
        put(img, lum, wake, img[wake] * 0.55 + C(220, 228, 238) * 0.45, .6)
        edge = oval(x, y, 2.7, 1.4) | oval(x + 1.9, y - 1.1, 1.3, 1.2)
        put(img, lum, edge, C(56, 46, 36), 0.3)     # dark outline
        put(img, lum, oval(x, y, 2.1, 0.9), C(244, 242, 232), 0.9)
        put(img, lum, oval(x + 1.9, y - 1.1, 0.9, 0.8), C(244, 242, 232), .9)
        put(img, lum, box(x + 2.7, y - 1.4, x + 3.7, y - 0.8),
            C(240, 150, 40), 0.8)                   # beak


def egrets(img, lum, t):
    x0, y0, ph = S["birds"]
    tau = t - T_BIRDS
    if tau < 0:
        return 0
    n = 0
    wx = np.array([-2, -1, 0, 1, 2]) * 0.9
    for x, y, p in zip(x0 + tau * 4.5, y0 + np.sin(tau * 1.5 + ph), ph):
        if -3 < x < 93:
            n += 1
            wy = np.abs(wx) * 0.6 * np.sin(tau * 8 + p) - 0.2
            dots(img, lum, x + wx, y + wy, C(250, 250, 245), 1.0)
    return n


def treeline(img, lum, t):
    m = (S["Y"] > S["trees"]) & (S["Y"] < 60)
    put(img, lum, m, C(45, 88, 58), 0.4)


def field(img, lum, t):
    """mustard rows run toward the horizon, a path leads to the hut"""
    X, Y, g = S["X"], S["Y"], S["grain"]
    f = Y > 58
    u = (X - VP[0]) / np.maximum(Y - VP[1], 0.5)
    row = (np.sin(u * 26) > -0.75)[..., None]
    bloom = (g > 0.55)[..., None] & row                 # single flowers
    nod = (0.9 + 0.1 * np.sin(t * 2.5 + g * 40))[..., None]   # they nod
    col = np.where(row, C(236, 190, 36), C(120, 146, 50))
    col = np.where(bloom, C(255, 226, 90) * nod, col)
    col = col * (0.85 + 0.2 * g[..., None])
    haze = ((1 - np.clip((Y - 58) / 48, 0, 1)) ** 2 * 0.5)[..., None]
    col = col * (1 - haze) + C(200, 200, 170) * haze
    img[f] = col[f]
    lum[f] = (0.45 + 0.4 * row[..., 0] * g)[f]
    path = f & (np.abs(X - (69 - (Y - 73) * 0.36)) < 0.8 + (Y - 70) * 0.08)
    put(img, lum, path, C(165, 120, 80), 0.45)


def pond(img, lum, t):
    """the village pond mirrors the sky; ripples wobble the reflection"""
    X, Y = S["X"], S["Y"]
    cx, cy, rx, ry = POND
    water = oval(cx, cy, rx, ry)
    put(img, lum, oval(cx, cy, rx + 1.2, ry + 1) & ~water,
        C(86, 64, 44), 0.4)                         # muddy bank
    top = cy - ry                                   # the far edge
    ym = top - (Y - top) * 3.6                      # upside down
    xm = X + 0.7 * np.sin(Y * 2.1 + t * 1.6)        # ripples wobble it
    i = np.clip((ym * S["rows"] / H).astype(int), 0, S["rows"] - 1)
    j = np.clip((xm * S["cols"] / W).astype(int), 0, S["cols"] - 1)
    mirror = img[i, j] * 0.62 + C(24, 52, 84) * 0.38
    img[water], lum[water] = mirror[water], 0.4
    glint = water & (np.sin(Y * 3.1 - t * 2 + X * 0.35) > 0.9)
    img[glint] = np.minimum(img[glint] * 1.3 + 30, 255)
    return water


def sunlight(img, lum, t):
    """the field brightens and warms as the light reaches it"""
    c = lift(t)
    g = S["Y"] > 58
    tint = C(1.0, 0.96, 0.84) * c + (1 - c)
    img[g] = img[g] * (0.72 + 0.33 * c) * tint


def smoke(img, lum, t):
    """kitchen smoke rises past the roof and drifts with the breeze"""
    ph, sp = S["smoke"]
    age = (t * sp * 0.2 + ph) % 1
    xs = 79 + age * 7 + np.sin(age * 8 + ph * 6)
    ys = 49 - age * 22
    b = (1 - age) * smooth((t - T_FIRE) / 2)
    dots(img, lum, xs, ys, C(170, 165, 165) * (0.5 + 0.5 * b[:, None]),
         0.35 * b)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    treeline(img, lum, t)
    field(img, lum, t)
    on = hut(img, lum, t)
    palm(img, lum, t, 15.0, 76.0, 18.0, 30.0)
    palm(img, lum, t, 27.0, 73.0, 28.5, 38.0)
    sunlight(img, lum, t)
    water = pond(img, lum, t)
    ducks(img, lum, t, water)
    fog(img, lum, t)
    sun(img, lum, t, on, water)
    smoke(img, lum, t)
    n = egrets(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.35 + 0.65 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    hud = [f"fog {100 * (1 - lift(t)):.0f}%", f"air {air(t):.1f} °C",
           f"dew point {DEW:.0f} °C", f"egrets {n}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
