"""ep 40 - rain on a study window. A drop clings until its weight wins."""
import numpy as np

TITLE = "Rainy Study Desk"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 200, 90)       # lamp yellow
GLOW = 0.35
MUSIC = {"seed": 541, "mode": "minor"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the room is 90 units wide
H = 106.0                     # (height follows the screen, set in setup)
T_LAMP = 1.2                  # the desk lamp clicks on
T_PAGES = (8.0, 17.0)         # a page turns over (twice)
T_FLASH = 12.6                # one bolt of lightning
T_CLEAR = (13.2, 18.6)        # the storm breaks into a sunset
T_BIRDS = 18.5                # two birds fly home
# the desk is typed in, piece by piece: (start, seconds to draw)
T_IN = {"book": (2.0, 1.0), "mug": (3.4, 0.8), "plant": (4.6, 1.0),
        "umbrella": (6.0, 1.0)}
PANE = (17.0, 7.0, 73.0, 55.0)  # the glass: x0, y0, x1, y1
WARM = np.array([255, 196, 120])
GOLD = np.array([255, 186, 96])
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "storm_sky"), (0.6, "rain"), (1.2, "lamp"),
         (2.0, "book"), (3.4, "mug"), (4.6, "plant"),
         (6.0, "umbrella"), (8.0, "page_turn"), (10.0, "glass_drops"),
         (12.6, "lightning"), (14.0, "clearing"), (16.0, "sun"),
         (18.5, "birds"), (21.0, "lighting")]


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


def dots(img, lum, xs, ys, col, l, keep=None):
    """paint single cells at scene points (fast for rain and trails)"""
    j = ((np.asarray(xs) + S["dx"]) * S["cols"] / W).astype(int)
    i = ((np.asarray(ys) + S["dy"]) * S["rows"] / H).astype(int)
    ok = (i >= 0) & (i < S["rows"]) & (j >= 0) & (j < S["cols"])
    i, j = i[ok], j[ok]
    if keep is not None:
        sel = keep[i, j]
        i, j = i[sel], j[sel]
    img[i, j] = col
    lum[i, j] = l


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
    S["dx"], S["dy"] = dx, dy


# setup: everything that never moves is decided once

def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(40)
    S.update(cols=cols, rows=rows,
             X0=(j + 0.5) * W / cols, Y0=(i + 0.5) * H / rows,
             grain=rng.random((rows, cols)))
    shift(0, 0)
    n = 120                                      # rain streaks outside
    S["rain"] = (rng.uniform(17, 80, n), rng.uniform(0, 48, n),
                 rng.uniform(48, 64, n))
    n = 22                                       # drops stuck on the glass
    S["drops"] = (rng.uniform(19, 71, n), rng.uniform(9, 30, n),
                  rng.uniform(5.0, 9.0, n), rng.uniform(0, 9, n),
                  rng.uniform(0.45, 0.75, n))
    houses, x = [], 17.0                         # the street over the road
    while x < 73:
        w = rng.uniform(6, 10)
        top = rng.uniform(44, 49)
        lit = rng.random(2) < 0.6
        houses.append((x, x + w, top, rng.random() < 0.5, lit))
        x += w + rng.uniform(0.3, 1.2)
    S["houses"] = houses
    pts, x = [], 52.0                            # one jagged bolt
    for y in np.linspace(8, 44, 9):
        pts.append((x, y))
        x += rng.uniform(-3.2, 2.2)
    S["bolt"] = np.array(pts)
    S["steam"] = (rng.uniform(0, 11, 16), rng.uniform(0, 6.3, 16))


def clearing(t):
    """0 = storm, 1 = clear sunset"""
    return smooth((t - T_CLEAR[0]) / (T_CLEAR[1] - T_CLEAR[0]))


def flash(t):
    """lightning: a fast rise, then a slow fade (no hard strobe)"""
    return smooth((t - T_FLASH) / 0.25) * (1 - smooth((t - T_FLASH
                                                      - 0.25) / 1.1))


# the room: a deep teal wallpaper with a faint stripe

def walls(img, lum, t):
    X, Y = S["X"], S["Y"]
    stripe = 0.9 + 0.12 * (np.abs((X % 6) - 3) < 0.6)
    paper = C(46, 84, 100)[None, None] * stripe[..., None]
    img[:] = paper * (0.94 + 0.1 * S["grain"][..., None])
    lum[:] = 0.35


# outside: grey storm clouds that thin out into an orange sunset

def storm_sky(img, lum, t, pane):
    X, Y = S["X"], S["Y"]
    c = clearing(t)
    y = np.clip((Y - 7) / 40, 0, 1)[..., None]
    storm = C(50, 58, 74) * (1 - y) + C(98, 106, 122) * y
    dusk = C(70, 62, 140) * (1 - y) ** 2 + C(236, 120, 92) * 2 * y \
        * (1 - y) + C(255, 196, 110) * y ** 2
    sky = storm * (1 - c) + dusk * c
    n = np.sin(X * 0.21 + t * 0.6) * np.sin(Y * 0.37 - t * 0.2) \
        + 0.5 * np.sin(X * 0.53 - Y * 0.24 + t * 0.9)
    cloud = smooth((n - (-0.4 + 1.3 * c)) / 0.35)[..., None]
    grey = C(64, 68, 82) * (1 - c) + C(240, 140, 120) * c
    sky = sky * (1 - 0.8 * cloud) + grey * 0.8 * cloud
    sky = sky + flash(t) * C(70, 70, 110)
    put(img, lum, pane, sky[pane], 0.3)


def sun(img, lum, t, pane):
    X, Y = S["X"], S["Y"]
    up = smooth((t - 14.5) / 3.5)                # hidden by the storm
    halo = np.exp(-np.hypot(X - 58, Y - 35) / 8.0) * pane * up
    img += halo[..., None] * C(200, 120, 40)
    if up > 0.02:
        put(img, lum, disc(58, 35, 4.2) & pane,
            C(255, 236, 170) * up + img[disc(58, 35, 4.2) & pane]
            * (1 - up), 0.3 + 0.7 * up)
    return up


def street(img, lum, t, pane):
    X, Y = S["X"], S["Y"]
    c = clearing(t)
    ridge = pane & (Y > 45 - 2.5 * np.sin(X * 0.2 + 1))
    put(img, lum, ridge, C(58, 66, 82) * (1 - c) + C(120, 70, 92) * c, 0.3)
    dark = C(32, 38, 50) * (1 - c) + C(56, 34, 54) * c
    for x0, x1, top, chim, lit in S["houses"]:
        mid = (x0 + x1) / 2
        roof = (Y > top - 3) & (np.abs(X - mid) < (Y - top + 3) * 1.6)
        body = (box(x0, top, x1, 56) | (roof & (Y < top)
                | box(x0 + 1, top - 5, x0 + 2.4, top - 1.5) * chim))
        put(img, lum, body & pane, dark, 0.3)
        rim = roof & ~(Y > top - 2.4) & pane     # roofs catch the sun
        put(img, lum, rim, dark + c * C(150, 80, 20), 0.35 + 0.3 * c)
        for k in range(2):
            if lit[k]:
                wx = x0 + 1.3 + k * (x1 - x0 - 3.6)
                put(img, lum, box(wx, top + 2.5, wx + 1.3, top + 4.2)
                    & pane, WARM * (1 - 0.4 * c), 0.9)


def tree(img, lum, t, pane):
    X, Y = S["X"], S["Y"]
    c = clearing(t)
    sway = (1.2 * (1 - c) + 0.2) * np.sin(t * 2.1)   # wind drops later
    col = C(30, 54, 48) * (1 - c) + C(48, 36, 46) * c
    put(img, lum, box(22.6, 39, 24, 56) & pane, col * 0.8, 0.3)
    lean = sway * (42 - Y) / 9
    crown = np.hypot(X - 23.3 - lean, (Y - 36) * 1.1) < 5.2
    crown |= np.hypot(X - 20.2 - lean, Y - 39) < 3.0
    put(img, lum, crown & pane, col, 0.35)


def rain(img, lum, t, pane):
    """streaks fall fast and slant with the wind; fewer as it clears"""
    x0, y0, v = S["rain"]
    n = int(len(x0) * (1 - clearing(t)))
    y = 7 + (y0[:n] + v[:n] * t) % 48
    x = 17 + (x0[:n] - 17 - 0.25 * (y0[:n] + v[:n] * t)) % 63
    for s in (0.0, 0.9, 1.8):
        dots(img, lum, x + 0.25 * s, y - s, C(176, 190, 214) *
             (1 - 0.2 * s), 0.7 - 0.1 * s, pane)
    return n


def lightning(img, lum, t, pane):
    f = flash(t)
    if f < 0.03:
        return
    p = S["bolt"]
    u = np.linspace(0, 1, 9)[:, None]
    seg = (p[:-1, None] * (1 - u[None]) + p[1:, None] * u[None])
    xs, ys = seg[..., 0].ravel(), seg[..., 1].ravel()
    for dx in (-1.0, 1.0):                       # a violet glow around it
        dots(img, lum, xs + dx, ys, C(170, 150, 255) * f, 0.8 * f, pane)
    for dx in (-0.4, 0.0, 0.4):
        dots(img, lum, xs + dx, ys, C(255, 255, 255) * f, f, pane)


def birds(img, lum, t, pane):
    if t < T_BIRDS:
        return
    for k in range(2):
        x = 78 - (t - T_BIRDS) * 9 - k * 5
        y = 22 + k * 2.5 + 0.6 * np.sin(t * 3 + k)
        flap = np.sin(t * 9 + k * 2)
        wx = np.array([-1.6, -1.0, -0.5, 0, 0.5, 1.0, 1.6])
        wy = -np.abs(wx) * 0.5 * flap
        dots(img, lum, x + wx, y + wy, C(40, 28, 40), 0.5, pane)


# drops on the glass sit still and grow, then slide and leave a trail

def glass_drops(img, lum, t, pane):
    x0, y0, per, ph, rest = S["drops"]
    c = clearing(t)
    tint = C(196, 212, 236) * (1 - c) + C(255, 214, 150) * c
    sliding = 0
    for k in range(len(x0)):
        u = ((t + ph[k]) % per[k]) / per[k]
        go = max(0.0, (u - rest[k]) / (1 - rest[k]))
        y = y0[k] + 26 * go ** 1.6
        r = 0.45 + 0.35 * min(u / rest[k], 1.0)  # it grows, then it goes
        if go > 0:
            sliding += 1
            ty = np.arange(y0[k], y, 1.2)
            tx = x0[k] + 0.3 * np.sin(ty * 0.7)
            dots(img, lum, tx, ty, tint * 0.75, 0.5, pane)
        m = disc(x0[k], y, r, 1.3) & pane
        put(img, lum, m, tint, 0.85)
        put(img, lum, disc(x0[k] - 0.2, y - 0.3, 0.3) & pane,
            C(255, 255, 255), 1.0)               # a spark of light
    return sliding


def window(img, lum, t):
    pane = box(*PANE)
    storm_sky(img, lum, t, pane)
    sun(img, lum, t, pane)
    street(img, lum, t, pane)
    tree(img, lum, t, pane)
    lightning(img, lum, t, pane)
    n = rain(img, lum, t, pane)
    birds(img, lum, t, pane)
    on_glass = glass_drops(img, lum, t, pane)
    wood = C(214, 206, 190)
    frame = (box(15, 5, 75, 57) & ~pane) | box(44.3, 7, 45.7, 55) \
        | box(17, 30.3, 73, 31.7)
    put(img, lum, frame, wood, 0.6)
    put(img, lum, box(12, 56, 78, 58.4), C(232, 226, 212), 0.65)   # sill
    put(img, lum, box(12, 58.4, 78, 59.2), C(150, 140, 126), 0.4)
    return pane, n, on_glass


def curtains(img, lum, t):
    X, Y = S["X"], S["Y"]
    for x0 in (9.0, 73.0):
        cur = box(x0, 3, x0 + 8, 61)
        fold = 0.78 + 0.22 * np.sin((X - x0) * 2.2 + 0.3 *
                                    np.sin(t * 0.8 + x0))
        put(img, lum, cur, C(208, 196, 170) * fold[..., None][cur], 0.5)
    put(img, lum, box(7, 2, 83, 3.2), C(110, 80, 50), 0.4)          # rod


def clock(img, lum, t):
    X, Y = S["X"], S["Y"]
    cx, cy = 85.8, 22.0
    put(img, lum, disc(cx, cy, 3.7), C(70, 46, 30), 0.4)
    put(img, lum, disc(cx, cy, 3.1), C(236, 228, 204), 0.75)
    for k in range(12):
        a = k * np.pi / 6
        dots(img, lum, [cx + 2.6 * np.sin(a)], [cy - 2.6 * np.cos(a)],
             C(60, 50, 50), 0.4)
    for a, L, col in ((5.8, 1.6, C(40, 34, 34)), (4.9, 2.4, C(40, 34, 34)),
                      (np.floor(t) * np.pi / 30, 2.7, C(200, 50, 40))):
        r = np.linspace(0, L, 8)                 # hour, minute, second
        dots(img, lum, cx + r * np.sin(a), cy - r * np.cos(a), col, 0.6)


# the desk: a walnut top, two drawers, an old plank floor

def desk(img, lum, t):
    X, Y = S["X"], S["Y"]
    g = S["grain"][..., None]
    top = box(0, 68, 90, 80)                     # seen from above
    depth = ((Y - 68) / 12)[..., None]
    put(img, lum, top, (C(150, 96, 58) * (0.8 + 0.25 * depth + 0.12 *
        g))[top], 0.55)
    put(img, lum, top & ((X + Y * 0.3) % 9 < 0.35), C(110, 66, 38), 0.35)
    put(img, lum, box(0, 80, 90, 82), C(178, 120, 74), 0.6)        # edge
    front = box(2, 82, 88, 98)
    put(img, lum, front, (C(100, 60, 34) * (0.9 + 0.15 * g))[front], 0.4)
    for x in (24, 66):
        d = box(x - 13, 84, x + 13, 95.5) & ~box(x - 12.3, 84.7, x + 12.3,
                                                 94.8)
        put(img, lum, d, C(66, 38, 20), 0.3)
        put(img, lum, box(x - 2.2, 88.8, x + 2.2, 90.2), C(214, 170, 90),
            0.7)
    fl = Y >= 98
    plank = (X + (Y // 4) * 17) % 22 < 0.5
    put(img, lum, fl, (C(84, 54, 38) * (0.85 + 0.2 * g))[fl], 0.35)
    put(img, lum, fl & ((Y % 4 < 0.45) | plank), C(46, 28, 20), 0.15)


def lamp(img, lum, t):
    X, Y = S["X"], S["Y"]
    on = smooth((t - T_LAMP) / 0.15)
    put(img, lum, disc(9, 75.5, 5.2, 0.4), C(40, 38, 36), 0.4)     # base
    put(img, lum, disc(9, 75, 4.4, 0.35), C(70, 66, 60), 0.45)
    arm = (np.abs(X - 9 - (75 - Y) * 0.22) < 0.8) & (Y > 60) & (Y < 75)
    put(img, lum, arm, C(90, 84, 76), 0.45)
    shade = (Y > 53) & (Y < 61.5) & (np.abs(X - 14) < 2.0 +
                                     (Y - 53) * 0.75)
    put(img, lum, shade, C(206, 150, 52) * (0.75 + 0.35 * on), 0.6)
    put(img, lum, shade & (Y < 54.2), C(150, 100, 30), 0.5)
    return on


def lamp_bulb(img, lum, t, on):
    put(img, lum, box(9.5, 61.2, 18.5, 62.6),
        C(100, 90, 70) + on * C(155, 160, 140), 0.5 + 0.5 * on)


def book(img, lum, t):
    X, Y = S["X"], S["Y"]
    put(img, lum, box(24, 69.6, 60, 77.4), C(150, 36, 40), 0.45)   # cover
    for x0, x1 in ((25.5, 41.6), (42.4, 58.5)):
        top = 69.0 - 1.4 * np.sin(np.pi * (X - x0) / (x1 - x0))
        page = box(x0, 66, x1, 76.4) & (Y > top)
        put(img, lum, page, C(242, 232, 206), 0.75)
        text = page & ((Y - 70.2) % 1.5 < 0.5) & (Y > 70) & (Y < 75.6) \
            & (X > x0 + 1.4) & (X < x1 - 1.4) & (S["grain"] > 0.3)
        put(img, lum, text, C(110, 100, 92), 0.45)
    put(img, lum, box(41.6, 68.2, 42.4, 76.6), C(150, 128, 108), 0.4)
    put(img, lum, box(56, 66.5, 57.2, 79), C(200, 60, 50), 0.6)  # ribbon


def page_turn(img, lum, t):
    """a page lifts from the right and lays down on the left"""
    for a in T_PAGES:
        p = smooth((t - a) / 1.3)
        if 0 < p < 1:
            X, Y = S["X"], S["Y"]
            edge = 42 + 16 * np.cos(np.pi * p)
            lift = 6.0 * np.sin(np.pi * p)
            lo, hi = min(42, edge), max(42, edge)
            f = np.abs(X - 42) / 16
            pg = (X >= lo) & (X < hi) & (Y > 68.4 - lift * f * 2.2) \
                & (Y < 76.4 - lift * f * 1.2)
            put(img, lum, pg, C(252, 244, 222), 0.85)
            put(img, lum, pg & (np.abs(X - edge) < 0.8), C(200, 186, 160),
                0.6)


def mug(img, lum, t):
    X, Y = S["X"], S["Y"]
    ring = disc(71.6, 71.6, 2.8) & ~disc(71.6, 71.6, 1.5) & (X > 70)
    put(img, lum, ring, C(36, 120, 132), 0.5)
    body = box(62.5, 66.5, 70.8, 77) | disc(66.65, 77, 4.15, 0.25)
    put(img, lum, body, C(44, 150, 162), 0.55)
    put(img, lum, body & (S["X"] < 64.2), C(110, 200, 206), 0.7)  # shine
    put(img, lum, disc(66.65, 66.6, 4.15, 0.3), C(150, 214, 218), 0.7)
    put(img, lum, disc(66.65, 66.7, 3.4, 0.25), C(84, 46, 28), 0.3)  # tea


def steam(img, lum, t):
    """steam rises, sways and fades as it climbs"""
    s0, ph = S["steam"]
    h = (s0 + 2.2 * t) % 11
    x = 66.6 + (0.6 + 0.15 * h) * np.sin(h * 0.9 + ph)
    y = 65.5 - h
    fade = 1 - h / 11
    on = smooth((t - T_IN["mug"][0] - 0.8) / 1.0)
    for lo, hi in ((0, 4), (4, 8), (8, 11)):
        m = (h >= lo) & (h < hi)
        a = on * (1 - (lo + hi) / 22)
        for dx in (0.0, 0.7):
            dots(img, lum, x[m] + dx, y[m], C(220, 226, 232) *
                 (0.45 + 0.55 * a), 0.3 + 0.5 * a)
    return float(on * fade.mean())


def plant(img, lum, t):
    X, Y = S["X"], S["Y"]
    pot = (Y > 69) & (Y < 77.5) & (np.abs(X - 79) < 4.2 + (77 - Y) * 0.2)
    put(img, lum, pot, C(190, 92, 56), 0.5)
    put(img, lum, box(73.4, 68.2, 84.6, 69.8), C(214, 116, 72), 0.6)
    for k, a in enumerate((-1.25, -0.8, -0.35, 0.1, 0.55, 1.0, 1.35)):
        a = a + 0.05 * np.sin(t * 1.1 + k)       # leaves breathe
        L = 11.0 - abs(a) * 2.4
        cx = 79 + np.sin(a) * L / 2
        cy = 68.0 - np.cos(a) * L / 2
        u = (X - cx) * np.sin(a) - (Y - cy) * np.cos(a)
        v = (X - cx) * np.cos(a) + (Y - cy) * np.sin(a)
        leaf = (u / (L / 2)) ** 2 + (v / (L / 6.0)) ** 2 < 1
        put(img, lum, leaf, C(60, 156, 72) * (0.8 + 0.15 * (k % 2)), 0.55)
        put(img, lum, leaf & (np.abs(v) < 0.25), C(160, 220, 120), 0.7)


def umbrella(img, lum, t):
    """a wet red umbrella leans on the desk and drips into a puddle"""
    X, Y = S["X"], S["Y"]
    put(img, lum, disc(84.5, 102.5, 4.2, 0.35), C(70, 90, 110), 0.35)
    for k in range(2):                           # puddle ripples
        r = ((t * 0.9 + k * 0.5) % 1.0) * 3.6
        ring = np.abs(np.hypot(X - 84.5, (Y - 102.5) / 0.35) - r) < 0.35
        put(img, lum, ring & disc(84.5, 102.5, 4.2, 0.35),
            C(150, 176, 200) * (1 - r / 3.6), 0.5)
    body = (Y > 80) & (Y < 100) & (np.abs(X - 84.5) < 0.4 + (Y - 80) *
                                   0.17 * (100 - Y) / 10)
    put(img, lum, body, C(176, 40, 44), 0.55)
    put(img, lum, body & (np.abs(X - 84.5) < 0.3), C(120, 24, 30), 0.4)
    put(img, lum, box(84.1, 73, 84.9, 80), C(60, 50, 50), 0.4)     # stick
    hook = np.abs(np.hypot(X - 82.7, Y - 73) - 1.8) < 0.5
    put(img, lum, hook & (Y < 73.3), C(110, 70, 44), 0.55)
    put(img, lum, box(84.3, 100, 84.7, 101), C(60, 50, 50), 0.4)   # tip
    y = 101 + ((t * 0.9) % 1.0) * 1.5            # a drop falls down
    dots(img, lum, [84.5], [y], C(170, 200, 230), 0.8)


# light: grey rain light, a warm lamp pool, then gold sun through glass

def lighting(img, lum, t, on, pane):
    X, Y = S["X"], S["Y"]
    c = clearing(t)
    base = 0.42 + 0.18 * on
    pool = on * 0.85 * np.exp(-np.hypot(X - 26, (Y - 72) * 1.3) / 15)
    beam = c * 0.7 * smooth(1 - np.abs(X - 58 + (Y - 56) * 0.5) / 22) \
        * (Y > 56)
    cool = (1 - c) * 0.15 * np.exp(-np.hypot(X - 45, Y - 50) / 20)
    f = flash(t) * 0.45
    k = base + pool + beam + cool + f
    tint = 1 + pool[..., None] * (WARM / 255 - 0.7) * 0.5 \
        + beam[..., None] * (GOLD / 255 - 0.7) * 0.6 \
        + cool[..., None] * (C(150, 180, 255) / 255 - 0.7)
    lit = img * (k[..., None] * tint)
    img[:] = np.where(pane[..., None], img, lit)
    v = np.hypot((X - 45) / 60, (Y - 50) / 62)   # a soft vignette
    img *= (1 - 0.38 * smooth(v * 1.3 - 0.4))[..., None]


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    shift(0, 0)
    walls(img, lum, t)
    pane, n_rain, on_glass = window(img, lum, t)
    curtains(img, lum, t)
    clock(img, lum, t)
    desk(img, lum, t)
    on = lamp(img, lum, t)
    typed_in(img, lum, t, "book", book)
    if t > sum(T_IN["book"]):
        page_turn(img, lum, t)
    typed_in(img, lum, t, "mug", mug)
    typed_in(img, lum, t, "plant", plant)
    typed_in(img, lum, t, "umbrella", umbrella)
    lighting(img, lum, t, on, pane)
    lamp_bulb(img, lum, t, on)        # glows: drawn after the light
    st = steam(img, lum, t)
    up = smooth((t - 14.5) / 3.5)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190      # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.35 + 0.65 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    hud = [f"raindrops {n_rain}", f"on the glass {on_glass}",
           f"sun {up:.2f}", f"steam {st:.2f}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
