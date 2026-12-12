"""ep 52 - Victory Day over Dhaka. Strontium burns red, barium green."""
import numpy as np

# 16 December 1971: Bangladesh's Victory Day. From our rooftop in Dhaka
# the street lights up building by building in red and green bulbs, the
# flag streams in the wind, and at 13 s the fireworks start. Every colour
# in the sky comes from a metal salt packed into the shell's stars.
TITLE = "Dhaka lights up red and green for Victory Day"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (244, 64, 72)        # status dot and time stamp
GLOW = 0.45                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 733, "mode": "bright"}   # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
T_DUSK = (0.0, 10.0)          # blue hour -> night
T_LIGHTS = (1.0, 1.2)         # first building at 1 s, then one every 1.2 s
T_PARAPET = 3.0               # the bulbs on our own rooftop
T_PEOPLE = 7.5                # neighbours come up on the far roof
T_WILLOW = 20.2               # the gold willow finale
CRACKLE = 1.3                 # seconds after a burst when stars crackle
GRAVITY = 1.8                 # how fast a burst's stars fall
DRAG = 2.4                    # how fast the air slows them down
# (x0, x1, roof) of each building across the street; base at y = 80
BUILDINGS = [(0, 11, 44), (11, 21, 34), (21, 34, 24), (34, 44, 40),
             (44, 55, 30), (55, 69, 36), (69, 80, 27), (80, 90, 42)]
ORDER = [2, 4, 0, 6, 3, 5, 1, 7]          # which one lights up when
POLE = 58.0                   # our flagpole, bamboo
FLAG = (29.5, 12.4)           # flag length (10 : 6) and top edge
# each colour comes from a metal salt in the shell
METAL = {"strontium": (255, 52, 64), "barium": (70, 255, 130),
         "sodium": (255, 196, 80)}
BURSTS = [(13.0, 24, 18, "strontium"), (13.9, 42, 10, "barium"),
          (14.8, 14, 26, "sodium"), (15.7, 36, 22, "barium"),
          (16.4, 20, 9, "strontium"), (17.3, 46, 16, "barium"),
          (18.2, 28, 12, "strontium"), (18.9, 12, 18, "barium"),
          (19.6, 40, 24, "sodium"), (21.3, 30, 14, "strontium"),
          (21.6, 46, 21, "barium"), (21.9, 16, 22, "sodium")]
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (0.5, "flag"), (1.0, "strands"), (3.0, "parapet"),
         (5.0, "rickshaws"), (7.5, "people"), (12.4, "launch"),
         (13.0, "fireworks"), (15.5, "crackle"), (17.5, "reflections"),
         (20.2, "willow"), (22.5, "frame")]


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


def spots(img, lum, xs, ys, col, l):
    """single cells at scene points: stars, sparks"""
    c = np.floor(np.asarray(xs) / W * S["cols"]).astype(int)
    r = np.floor(np.asarray(ys) / H * S["rows"]).astype(int)
    ok = (c >= 0) & (c < S["cols"]) & (r >= 0) & (r < S["rows"])
    img[r[ok], c[ok]] = col
    lum[r[ok], c[ok]] = l


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(733)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["stars"] = (rng.uniform(0, 90, 40), rng.uniform(1, 30, 40),
                  rng.uniform(0, 6.3, 40))
    S["ang"] = np.linspace(0, 2 * np.pi, 64, endpoint=False) + \
        rng.uniform(-0.05, 0.05, 64)
    S["spd"] = rng.uniform(0.72, 1.0, 64)
    S["lit"] = rng.random((60, 30))           # which windows are on
    S["blink"] = rng.uniform(0, 6.3, 64)      # crackle phase per star
    S["wang"] = np.linspace(0.15, np.pi - 0.15, 28)   # willow strands
    S["wspd"] = rng.uniform(0.8, 1.0, 28)
    S["wave"] = rng.uniform(0, 6.3, 6)        # each neighbour's own rhythm


def night(t):
    return smooth((t - T_DUSK[0]) / (T_DUSK[1] - T_DUSK[0]))


def sky(img, lum, t):
    """blue hour turns to night; the city glows along the skyline"""
    X, Y = S["X"], S["Y"]
    n = night(t)
    y = np.clip(Y / 80, 0, 1)[..., None]
    hi = C(24, 40, 104) * (1 - n) + C(6, 10, 30) * n
    lo = C(86, 96, 150) * (1 - n) + C(40, 34, 64) * n
    img[:] = hi * (1 - y) + lo * y
    lum[:] = 0.25
    glow = np.exp(-np.abs(80 - Y) / 14) * (Y < 80) * (0.4 + 0.6 * n)
    img += glow[..., None] * C(70, 40, 24)
    x, yy, ph = S["stars"]
    b = n * (0.5 + 0.5 * np.sin(t * 2.2 + ph))
    keep = b > 0.55
    spots(img, lum, x[keep], yy[keep], C(220, 226, 255), 0.8)


def lit_at(k):
    return T_LIGHTS[0] + T_LIGHTS[1] * ORDER.index(k)


def buildings(img, lum, t):
    """the far side of the street: flat roofs, tanks, windows"""
    X, Y = S["X"], S["Y"]
    n = night(t)
    for k, (x0, x1, roof) in enumerate(BUILDINGS):
        b = box(x0 + 0.3, roof, x1 - 0.3, 80)
        tone = 1 + 0.12 * ((k * 7) % 3 - 1)
        put(img, lum, b, (C(70, 74, 102) * (1 - n) + C(34, 36, 54) * n) *
            tone, 0.3)
        put(img, lum, box(x0 + 1.5, roof - 2.6, x0 + 4.5, roof),
            C(40, 42, 56), 0.3)                           # water tank
        put(img, lum, box(x0 + 0.3, roof - 0.6, x1 - 0.3, roof),
            C(90, 92, 110) * (1 - 0.5 * n), 0.35)         # roof railing
        wx, wy = np.floor((X - x0) / 2.2), np.floor((Y - roof) / 3.0)
        on = S["lit"][(wx % 60).astype(int), (wy % 30).astype(int)] > \
            0.9 - 0.35 * n
        win = b & ((X - x0) % 2.2 > 1.1) & ((Y - roof) % 3.0 > 1.6) & on & \
            (Y > roof + 2)
        warm = ((wx + wy + k) % 3 == 0)[..., None]
        col = np.where(warm, C(150, 170, 196), C(232, 186, 104))
        img[win], lum[win] = col[win], 0.5


def strands(img, lum, t):
    """strings of red and green bulbs drop down each building in turn"""
    X, Y = S["X"], S["Y"]
    done = 0
    for k, (x0, x1, roof) in enumerate(BUILDINGS):
        a = t - lit_at(k)
        if a <= 0:
            continue
        drop = (80 - roof) * smooth(a / 1.0)          # they cascade down
        done += a >= 1.0
        col_x = np.floor((X - x0) / 1.5)
        bulb = box(x0 + 0.8, roof + 0.4, x1 - 0.8, roof + 0.4 + drop) & \
            ((X - x0) % 1.5 < 0.6) & ((Y - roof) % 1.2 < 0.6)
        tw = 0.6 + 0.4 * np.sin(t * 5 - Y * 0.9 + col_x * 1.3)
        red = (col_x % 2 == 0)[..., None]
        col = np.where(red, C(255, 50, 62), C(56, 236, 110)) * tw[..., None]
        img[bulb], lum[bulb] = col[bulb], 0.95
        edge = box(x0 + 0.3, roof - 0.6, x1 - 0.3, roof + 0.2) & \
            ((X % 1.2) < 0.6)
        put(img, lum, edge, C(255, 214, 120), 0.95)   # a gold roof line
        halo = np.exp(-np.abs(X - (x0 + x1) / 2) / 8) * \
            (Y > roof) * (Y < 82) * 0.12
        img += halo[..., None] * C(255, 120, 90)
    return done


def street(img, lum, t):
    """the street below: lamps, and the far pavement"""
    X, Y = S["X"], S["Y"]
    put(img, lum, box(0, 80, 90, 90), C(26, 26, 34), 0.25)
    put(img, lum, box(0, 80, 90, 81.2), C(80, 76, 84), 0.35)  # pavement
    for px in (9, 47):
        put(img, lum, line(px, 80, px, 69.5, 0.3), C(50, 50, 60), 0.3)
        halo = np.exp(-np.hypot(X - px, Y - 69.5) / 4.5) * 0.7
        img += halo[..., None] * C(255, 160, 80)
        put(img, lum, disc(px, 69.5, 0.8), C(255, 214, 150), 1.0)


def rickshaws(img, lum, t):
    """two cycle rickshaws pass below, hoods painted, lamps lit"""
    for x, hood in (((6 * t) % 110 - 10, C(214, 46, 58)),
                    (100 - (5 * t) % 110, C(60, 120, 210))):
        y = 88.0
        for wx, r in ((x - 2.2, 1.3), (x + 2.6, 1.0)):
            put(img, lum, disc(wx, y - r, r) & ~disc(wx, y - r, r - 0.45),
                C(150, 150, 156), 0.5)
        put(img, lum, oval(x - 2, y - 4.2, 2.6, 3.2) & (S["Y"] < y - 3.2),
            hood, 0.6)
        put(img, lum, box(x - 3.6, y - 3.2, x - 0.4, y - 1.8),
            C(200, 170, 60), 0.6)                         # the seat panel
        put(img, lum, disc(x + 2.4, y - 5.2, 0.6), C(120, 84, 60), 0.5)
        put(img, lum, line(x + 2.4, y - 4.6, x + 2.6, y - 2, 0.4),
            C(220, 220, 226), 0.6)                        # the puller
        put(img, lum, disc(x + 0.6, y - 2.2, 0.45), C(255, 220, 120), 1)


def parapet(img, lum, t):
    """our rooftop wall, a potted plant, and our own string of bulbs"""
    X, Y = S["X"], S["Y"]
    put(img, lum, box(0, 90, 90, 106), C(96, 92, 88), 0.35)
    put(img, lum, box(0, 90, 90, 91.6), C(140, 134, 126), 0.45)
    put(img, lum, (Y > 92) & ((X % 9) < 0.35), C(74, 70, 66), 0.3)
    put(img, lum, box(3.5, 84, 12.5, 91.6) & (np.abs(X - 8) < 4.5 -
                                               (Y - 84) * 0.12),
        C(170, 92, 60), 0.5)                              # clay pot
    put(img, lum, oval(8, 81, 6.5, 4.2) & ~oval(8, 86, 4, 1.2),
        C(40, 96, 52), 0.45)                              # its plant
    k = smooth((t - T_PARAPET) / 0.6)
    sag = 88.6 + 1.3 * np.sin(np.pi * (X % 12) / 12)
    put(img, lum, np.abs(Y - sag) < 0.25, C(30, 30, 30), 0.3)
    if k <= 0:
        return
    xs = np.arange(1, 90, 2.0)
    for j, x in enumerate(xs):
        if x / 90 > k:
            break
        col = (C(255, 60, 60), C(70, 240, 120), C(255, 206, 90))[j % 3]
        tw = 0.65 + 0.35 * np.sin(t * 6 - j * 0.9)
        y = 88.6 + 1.3 * np.sin(np.pi * (x % 12) / 12) + 0.6
        put(img, lum, disc(x, y, 0.6), col * tw, 1.0)
        glow = np.exp(-np.hypot(X - x, Y - y) / 2.2) * 0.25 * tw
        img += glow[..., None] * col


def flag(img, lum, t):
    """the flag streams in the wind; its red disc sits nearer the pole"""
    X, Y = S["X"], S["Y"]
    put(img, lum, line(POLE, 93, POLE, 10.8, 0.75), C(40, 30, 20), 0.3)
    put(img, lum, line(POLE, 93, POLE, 10.8, 0.4), C(200, 170, 112), 0.6)
    put(img, lum, disc(POLE, 10.4, 0.9), C(255, 210, 110), 0.9)
    L, top = FLAG
    h = 0.6 * L
    u = X - POLE - 0.5
    phase = u * 0.36 - t * 4.2
    v = Y - top - 1.4 * (u / L) * np.sin(phase)       # the wave grows out
    inside = (u >= 0) & (u <= L) & (v >= 0) & (v <= h)
    rim = (u >= -0.4) & (u <= L + 0.6) & (v >= -0.7) & (v <= h + 0.7)
    put(img, lum, rim & ~inside, C(8, 12, 22), 0.2)
    shade = (0.8 + 0.25 * np.cos(phase - 0.6) + 0.1 * v / h)[..., None]
    red = (np.hypot(u - L * 9 / 20, v - h / 2) < L / 5)[..., None]
    col = np.where(red, C(232, 44, 62), C(12, 134, 88)) * shade
    img[inside], lum[inside] = col[inside], 0.7


def launch(img, lum, t):
    """each shell climbs on a spark trail before it bursts"""
    for t0, x, y, _ in BURSTS:
        a = t0 - t
        if 0 < a < 0.6:
            k = 1 - (a / 0.6) ** 2
            sy = 80 - (80 - y) * k
            spots(img, lum, [x, x, x], [sy, sy + 1.2, sy + 2.4],
                  C(255, 220, 160), 0.9)


def fireworks(img, lum, t):
    """each burst: a sphere of stars that slows, falls and fades"""
    X, Y = S["X"], S["Y"]
    n = 0
    for t0, x, y, metal in BURSTS:
        a = t - t0
        if a <= 0:
            continue
        n += 1
        if a > 6:
            continue
        sm = 0.16 * smooth(a / 1.2) * np.exp(-a / 3)          # smoke
        smoke = sm * np.exp(-np.hypot(X - x - 2 * a, Y - y - a) / (4 + a))
        img[:] = img * (1 - smoke[..., None]) + C(80, 80, 100) * \
            smoke[..., None]
        if a > 3:
            continue
        col = C(*METAL[metal])
        fade = np.exp(-a * 1.1)
        for back, dim in ((0.2, 0.3), (0.1, 0.55), (0.0, 1.0)):
            b = max(a - back, 0)
            r = 11 * (1 - np.exp(-b * DRAG)) * S["spd"]
            xs = x + r * np.cos(S["ang"])
            ys = y + r * np.sin(S["ang"]) + GRAVITY * b * b  # they fall
            spots(img, lum, xs, ys, col * (0.35 + 0.65 * fade) * dim,
                  (0.4 + 0.6 * fade) * dim)
            spots(img, lum, x + 0.5 * (xs - x)[::3], y + 0.5 * (ys - y)[::3],
                  C(255, 232, 176) * (0.3 + 0.7 * fade) * dim, 0.8 * dim)
        crackle(img, lum, xs, ys, a)
        flash = smooth(a / 0.1) * np.exp(-a * 3) * 0.55
        glow = np.exp(-np.hypot(X - x, Y - y) / (5 + 3 * a)) * flash
        img += glow[..., None] * col
    return n


def crackle(img, lum, xs, ys, a):
    """late in a burst the stars split and pop white, a few at a time"""
    if a < CRACKLE:
        return
    pop = np.sin(a * 23 + S["blink"]) > 0.7
    k = np.exp(-(a - CRACKLE) * 1.5)
    spots(img, lum, xs[pop], ys[pop] + 0.4, C(255, 255, 240) * k, k)


def bang(t):
    """how bright the sky is right now, and in which metal's colour"""
    total, col = 0.0, C(0, 0, 0)
    for t0, _, _, metal in BURSTS:
        a = t - t0
        if 0 < a < 2:
            f = smooth(a / 0.1) * np.exp(-a * 2.2)
            total += f
            col = col + f * C(*METAL[metal])
    return min(total, 1.0), col / max(total, 1e-6)


def reflections(img, lum, t):
    """the dark glass across the street flashes with each burst"""
    X, Y = S["X"], S["Y"]
    f, col = bang(t)
    if f < 0.02:
        return
    for x0, x1, roof in BUILDINGS:
        glass = box(x0 + 0.3, roof + 2, x1 - 0.3, 80) & \
            ((X - x0) % 2.2 > 1.1) & ((Y - roof) % 3.0 > 1.6) & \
            (lum < 0.45)
        k = f * (0.5 + 0.5 * np.exp(-(Y - roof) / 18))
        img[glass] = img[glass] * (1 - 0.6 * k[glass, None]) + \
            col * 0.6 * k[glass, None]
        lum[glass] = np.maximum(lum[glass], 0.6 * k[glass])


def people(img, lum, t):
    """neighbours on the far roof wave little flags at the sky"""
    k = smooth((t - T_PEOPLE) / 1.5)
    if k <= 0:
        return 0
    x0, x1, roof = BUILDINGS[2]
    count = int(round(k * 6))
    for j in range(count):
        x = x0 + 2 + j * 1.9
        arm = np.sin(t * 5 + S["wave"][j]) * 0.6
        sil = C(10, 12, 20)
        put(img, lum, disc(x, roof - 3.4, 0.55), sil, 0.15)    # head
        put(img, lum, box(x - 0.5, roof - 2.8, x + 0.5, roof), sil, 0.15)
        hx, hy = x + 0.9 + arm * 0.4, roof - 4.4 + abs(arm) * 0.4
        put(img, lum, line(x + 0.3, roof - 2.4, hx, hy, 0.25), sil, 0.15)
        put(img, lum, box(hx, hy - 0.9, hx + 1.4, hy), C(12, 134, 88), 0.6)
        put(img, lum, disc(hx + 0.6, hy - 0.45, 0.3), C(232, 44, 62), 0.7)
    return count


def willow(img, lum, t):
    """the finale: a gold willow, its stars hang and drip like branches"""
    a = t - T_WILLOW
    if a <= 0:
        return
    x, y = 45.0, 16.0
    if a < 0.6:                                  # the shell climbs first
        sy = 80 - (80 - y) * (1 - (1 - a / 0.6) ** 2)
        spots(img, lum, [x, x], [sy, sy + 1.4], C(255, 220, 160), 0.9)
        return
    b = a - 0.6
    fade = np.exp(-b * 0.55)
    for s in np.linspace(0, 1, 9):               # each strand is a trail
        bb = b * s
        r = 16 * (1 - np.exp(-bb * DRAG)) * S["wspd"]
        xs = x + r * np.cos(S["wang"])
        ys = y - 0.5 * r * np.sin(S["wang"]) + 1.2 * bb * bb
        spots(img, lum, xs, ys, C(255, 196, 80) * fade * (0.3 + 0.7 * s),
              fade * (0.35 + 0.6 * s))
    X, Y = S["X"], S["Y"]
    glow = np.exp(-np.hypot(X - x, Y - y - 4) / 14) * 0.35 * fade
    img += glow[..., None] * C(255, 170, 70)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    m = fireworks(img, lum, t)
    launch(img, lum, t)
    willow(img, lum, t)
    buildings(img, lum, t)
    reflections(img, lum, t)
    p = people(img, lum, t)
    n = strands(img, lum, t)
    street(img, lum, t)
    rickshaws(img, lum, t)
    parapet(img, lum, t)
    flag(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.4 + 0.6 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    m += t > T_WILLOW + 0.6
    hud = [f"buildings lit {n}/8", f"fireworks {m}", f"on the roof {p}",
           "red Sr  green Ba"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
