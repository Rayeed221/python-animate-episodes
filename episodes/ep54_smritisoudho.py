"""ep 54 - seven walls rise at dawn. One for each chapter, 1952 to 1971."""
import numpy as np

# 16 December, Victory Day. At the National Martyrs' Memorial in Savar
# the sun comes up red, and the monument builds itself wall by wall:
# seven pairs of triangular walls, the outermost the widest and lowest,
# the innermost the tallest (46 m). Each pair stands for one chapter of
# the road to independence, from 1952 to 1971. Then the flag goes up
# and the first wreaths of red and white flowers are laid.
TITLE = "Seven walls rise at dawn for Victory Day"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 96, 70)        # status dot and time stamp: the red sun
GLOW = 0.40                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 809, "mode": "minor"}   # minor|bright|space|dark
# the video opens on one letter of the sun and pulls back (renderer)
ZOOM = {"cell": (47, 85), "end": 1.8}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
HORIZON = 62.0                # where the far trees meet the sky
BASE = 74.0                   # the platform the walls stand on
MIRROR = 79.0                 # the lake reflects about this line
LAKE = (80.0, 93.0)           # top and bottom of the lake
SUN = (64.0, 48.0, 5.5)       # x, y at t = 0, radius
RISE = 0.55                   # how fast the sun climbs (units / s)
T_DAWN = (0.0, 20.0)          # night blue -> red dawn -> morning
T_WALL = 1.4                  # the first (outer) wall starts typing
GAP = 1.7                     # one wall every 1.7 s, outer to inner
T_BIRDS = 6.5                 # a flock of birds crosses the sky
T_FLAG = (13.6, 3.6)          # the flag goes up the pole: start, seconds
T_WREATH = 15.4               # wreaths are laid, one every 0.45 s
T_FACT = 19.2                 # the fact is typed in, letter by letter
POLE = 78.5                   # flagpole x, right of the monument
# the seven pairs of walls: (half width, height), outer -> inner
WALLS = [(31, 13), (27, 18), (23, 23), (19, 28), (15, 33), (11.5, 38),
         (8, 44)]
WREATHS = [(22, 76.5), (68, 76.5), (31, 76.6), (59, 76.6), (39, 76.7),
           (51, 76.7), (45, 76.8)]
FACT = [(4, "16 DECEMBER"), (11, "7 WALLS"), (18, "1952 TO 1971")]
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (0.6, "sun"), (1.4, "wall"), (4.5, "memorial"),
         (6.5, "birds"), (9.5, "reflection"), (13.6, "flag"),
         (15.4, "wreaths"), (19.2, "typed_fact"), (21.5, "frame")]

# 5 x 5 letters for the typed fact (# = ink)
FONT = {"1": "..#.. .##.. ..#.. ..#.. .###.",
        "2": ".###. #...# ..##. .#... #####",
        "5": "##### #.... ####. ....# ####.",
        "6": ".###. #.... ####. #...# .###.",
        "7": "##### ....# ...#. ..#.. ..#..",
        "9": ".###. #...# .#### ....# .###.",
        "A": ".###. #...# ##### #...# #...#",
        "B": "####. #...# ####. #...# ####.",
        "C": ".#### #.... #.... #.... .####",
        "D": "####. #...# #...# #...# ####.",
        "E": "##### #.... ####. #.... #####",
        "L": "#.... #.... #.... #.... #####",
        "M": "#...# ##.## #.#.# #...# #...#",
        "O": ".###. #...# #...# #...# .###.",
        "R": "####. #...# ####. #..#. #...#",
        "S": ".#### #.... .###. ....# ####.",
        "T": "##### ..#.. ..#.. ..#.. ..#..",
        "W": "#...# #...# #.#.# ##.## #...#",
        " ": "..... ..... ..... ..... ....."}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def mix(a, b, k):
    return a + (b - a) * k


def put(img, lum, mask, col, l):
    img[mask] = col
    lum[mask] = l


def box(x0, y0, x1, y1):
    X, Y = S["X"], S["Y"]
    return (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)


def disc(cx, cy, r):
    return np.hypot(S["X"] - cx, S["Y"] - cy) < r


def ring(cx, cy, r, w):
    d = np.hypot(S["X"] - cx, (S["Y"] - cy) * 1.6)
    return np.abs(d - r) < w


def typed_in(img, lum, t, start, secs, draw):
    """draw a part, but only the rows the typing has reached so far"""
    a, b = img.copy(), lum.copy()
    draw(a, b, t)
    k = smooth((t - start) / secs)
    if k >= 1:
        img[:], lum[:] = a, b
        return 1
    new = (np.abs(a - img).sum(-1) > 1) | (b != lum)
    rows = np.nonzero(new.any(1))[0]
    if k <= 0 or not len(rows):
        return 0
    cut = rows[-1] + 1 - k * (rows[-1] + 1 - rows[0])   # bottom -> top
    i = np.arange(img.shape[0])[:, None]
    done = new & (i >= cut)
    img[done], lum[done] = a[done], b[done]
    edge = new & (np.abs(i - cut) < 1)       # the cursor line glows
    img[edge], lum[edge] = (255, 232, 196), 1.0
    return 0


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(809)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["stars"] = (rng.uniform(1, 89, 70), rng.uniform(1, 50, 70),
                  rng.uniform(0, 6.3, 70))
    # far trees: a row of round crowns along the horizon
    S["crowns"] = (np.linspace(-2, 92, 26) + rng.uniform(-1, 1, 26),
                   rng.uniform(2.5, 4.5, 26))
    S["birds"] = (rng.uniform(0, 14, 9), rng.uniform(0, 7, 9),
                  rng.uniform(0, 6.3, 9))
    S["flowers"] = (rng.uniform(1, 89, 160), rng.uniform(95, 105, 160),
                    rng.integers(0, 2, 160), rng.uniform(0, 6.3, 160))
    S["mist"] = rng.uniform(0, 6.3, 4)


def dawn(t):
    return smooth((t - T_DAWN[0]) / (T_DAWN[1] - T_DAWN[0]))


def light(t):
    """how much daylight falls on the scene: 0.45 at night, 1 by day"""
    return 0.45 + 0.55 * dawn(t)


def sky(img, lum, t):
    """night blue -> red dawn at the horizon -> pale morning"""
    d = dawn(t)
    y = np.clip(S["Y"] / HORIZON, 0, 1)[..., None] ** 1.6
    top = mix(mix(C(8, 12, 40), C(34, 52, 120), smooth(d * 2)),
              C(78, 128, 200), smooth(d * 2 - 1))
    low = mix(mix(C(52, 36, 86), C(250, 120, 84), smooth(d * 2)),
              C(255, 206, 150), smooth(d * 2 - 1))
    img[:] = top * (1 - y) + low * y
    lum[:] = 0.3


def stars(img, lum, t):
    """the stars fade out as the sky brightens"""
    sx, sy, ph = S["stars"]
    fade = 1 - smooth(t / 8.0)
    for x, y, p in zip(sx, sy, ph):
        b = fade * (0.55 + 0.45 * np.sin(t * 2.3 + p)) * (1 - y / 60)
        if b > 0.05:
            put(img, lum, disc(x, y, 0.45), C(230, 236, 255) * b, b)


def sun_pos(t):
    x, y, r = SUN
    return x, y - RISE * t, r


def sun(img, lum, t):
    """the sun climbs: a red rim around a hot orange core, and a halo"""
    x, y, r = sun_pos(t)
    d = np.hypot(S["X"] - x, S["Y"] - y)
    halo = np.clip(1 - (d - r) / 16, 0, 1)[..., None] ** 2
    img[:] = img + (C(255, 110, 70) - img) * halo * 0.55
    core = mix(C(255, 150, 96), C(255, 236, 190), dawn(t))
    rim = mix(C(226, 34, 44), C(255, 176, 110), dawn(t))
    k = np.clip(d / r, 0, 1)[..., None]
    inside = d < r
    img[inside] = (core * (1 - k ** 3) + rim * k ** 3)[inside]
    lum[inside] = 1.0


def treeline(img, lum, t):
    """far trees on the horizon, dark against the dawn"""
    X, Y = S["X"], S["Y"]
    cx, cr = S["crowns"]
    m = Y > HORIZON - 0.5
    for x, r in zip(cx, cr):
        m |= np.hypot(X - x, (Y - HORIZON) * 1.3) < r
    col = mix(C(14, 26, 30), C(46, 84, 56), dawn(t))
    put(img, lum, m & (Y < BASE + 2), col, 0.3)


def plinth(img, lum, t):
    """the stone platform and its steps"""
    c = C(150, 140, 136) * light(t)
    put(img, lum, box(9, BASE, 81, BASE + 3), c, 0.5)
    put(img, lum, box(5, BASE + 3, 85, BASE + 5), c * 0.8, 0.45)
    put(img, lum, box(9, BASE - 0.3, 81, BASE + 0.4), C(40, 36, 44), 0.3)


def wall(img, lum, t, k):
    """one pair of walls: a triangle folded down the middle, the right
    half lit by the sun, the left half in shade, with a dark rim"""
    X, Y = S["X"], S["Y"]
    w, h = WALLS[k]
    top = BASE - h
    half = w * (Y - top) / h                 # half width at this height
    tri = (Y >= top) & (Y < BASE) & (np.abs(X - 45) < half)
    rim = (Y >= top - 0.9) & (Y < BASE) & (np.abs(X - 45) < half + 0.9)
    put(img, lum, rim & ~tri, C(30, 26, 34), 0.25)
    depth = 0.8 + 0.035 * k                  # inner walls sit further back
    lit = mix(C(170, 150, 140), C(250, 186, 140), dawn(t)) * depth
    shade = mix(C(70, 66, 92), C(150, 140, 150), dawn(t)) * depth
    right = tri & (X >= 45)
    put(img, lum, right, lit * light(t), 0.6)
    put(img, lum, tri & (X < 45), shade * light(t), 0.45)
    put(img, lum, tri & (np.abs(X - 45) < 0.4), C(36, 32, 40), 0.3)


def memorial(img, lum, t):
    """seven walls typed in outer -> inner, drawn inner (back) first"""
    built = 0
    for k in range(6, -1, -1):
        start = T_WALL + GAP * k
        built += typed_in(img, lum, t, start, GAP * 0.94,
                          lambda a, b, tt, k=k: wall(a, b, tt, k))
    return built


def birds(img, lum, t):
    """a loose flock flaps across the dawn, right to left"""
    bx, by, ph = S["birds"]
    u = t - T_BIRDS
    if u < 0 or u > 9:
        return
    col = C(24, 20, 30)
    for x, y, p in zip(bx, by, ph):
        cx = 96 - 12 * u + x
        cy = 24 + y + 0.6 * np.sin(u * 2 + p)
        flap = 0.7 * np.sin(u * 11 + p)
        for s in (-1, 1):
            m = (np.abs(S["Y"] - cy + flap * np.abs(S["X"] - cx) / 1.6) < 0.5)
            put(img, lum, m & (np.abs(S["X"] - cx - s * 0.9) < 1.0), col,
                0.5)


def lake(img, lum, t):
    """the reflecting pool in front of the monument"""
    put(img, lum, box(0, LAKE[0], W, LAKE[1]), C(20, 30, 40), 0.3)


def reflection(img, lum, t):
    """the lake mirrors the sky and the walls, broken by ripples"""
    rows, cols = S["rows"], S["cols"]
    i = np.arange(rows)
    y = (i + 0.5) * H / rows
    wet = (y >= LAKE[0]) & (y < LAKE[1])
    src = np.clip(((2 * MIRROR - y) * rows / H).astype(int), 0, rows - 1)
    for r in np.nonzero(wet)[0]:
        depth = (y[r] - LAKE[0]) / (LAKE[1] - LAKE[0])
        wob = 1.2 * np.sin(t * 1.7 + y[r] * 1.9) * (0.4 + depth)
        shift = int(round(wob * cols / W))
        row = np.roll(img[src[r]], shift, axis=0)
        img[r] = row * (0.62 - 0.18 * depth) + C(10, 24, 40) * 0.25
        lum[r] = 0.4
    glint = wet[:, None] & (S["grain"] > 0.985 - 0.01 * dawn(t))
    tw = 0.5 + 0.5 * np.sin(t * 5 + S["grain"] * 40)
    img[glint] = (C(255, 220, 170) * tw[..., None])[glint]
    lum[glint] = tw[glint]


def lawn(img, lum, t):
    """grass in front of and around the lake"""
    X, Y = S["X"], S["Y"]
    g = mix(C(20, 50, 34), C(56, 126, 60), dawn(t))
    grass = ((Y >= BASE + 5) & (Y < LAKE[0])) | (Y >= LAKE[1])
    grass |= (Y >= BASE) & (Y < BASE + 5) & ((X < 5) | (X >= 85))
    stripe = 0.9 + 0.1 * np.sin(X * 1.3 + 2 * np.sin(Y))
    img[grass] = (g * stripe[..., None])[grass]
    lum[grass] = 0.4


def flowers(img, lum, t):
    """beds of red and white flowers nodding in the breeze"""
    fx, fy, kind, ph = S["flowers"]
    for x, y, kd, p in zip(fx, fy, kind, ph):
        sway = 0.3 * np.sin(t * 1.6 + p)
        col = C(232, 46, 56) if kd else C(246, 240, 230)
        put(img, lum, disc(x + sway, y, 0.55), col * light(t), 0.8)


def mist(img, lum, t):
    """low morning mist drifting over the lake, thinning as it warms"""
    X, Y = S["X"], S["Y"]
    a = 0.0
    for k, p in enumerate(S["mist"]):
        a = a + np.sin(X / (9 + 3 * k) + t * 0.3 * (k + 1) + p)
    band = np.exp(-((Y - 82) / 3.5) ** 2) * (0.5 + 0.12 * a)
    band *= 0.55 * (1 - 0.6 * dawn(t))
    img[:] = img + (C(220, 200, 210) - img) * np.clip(band, 0, 1)[..., None]


def flag(img, lum, t):
    """the flag goes up the pole and streams in the wind; its red disc
    sits a little nearer the pole"""
    X, Y = S["X"], S["Y"]
    put(img, lum, (np.abs(X - POLE) < 0.45) & (Y > 34) & (Y < BASE + 5),
        C(200, 200, 210) * light(t), 0.6)
    put(img, lum, disc(POLE, 33.6, 0.8), C(255, 214, 120), 0.9)
    L, h = 11.0, 6.6
    if t < T_FLAG[0]:
        return None                          # still folded at the foot
    top = mix(BASE - 2 - h, 35.0, smooth((t - T_FLAG[0]) / T_FLAG[1]))
    u = X - POLE - 0.5
    phase = u * 0.4 - t * 4.0
    v = Y - top - 1.1 * (u / L) * np.sin(phase)        # the wave grows out
    inside = (u >= 0) & (u <= L) & (v >= 0) & (v <= h)
    rim = (u >= -0.4) & (u <= L + 0.6) & (v >= -0.7) & (v <= h + 0.7)
    put(img, lum, rim & ~inside, C(10, 14, 22), 0.2)
    shade = (0.78 + 0.25 * np.cos(phase - 0.6))[..., None] * light(t)
    red = (np.hypot(u - L * 9 / 20, (v - h / 2)) < L / 5)[..., None]
    col = np.where(red, C(236, 42, 58), C(14, 140, 90)) * shade
    img[inside], lum[inside] = col[inside], 0.7
    return top


def wreaths(img, lum, t):
    """wreaths of red and white flowers laid along the steps"""
    laid = 0
    for k, (x, y) in enumerate(WREATHS):
        a = smooth((t - T_WREATH - 0.45 * k) / 0.4)
        if a <= 0:
            continue
        laid += 1
        r = 2.4 * a
        put(img, lum, ring(x, y, r, 1.0), C(20, 16, 20), 0.2)
        put(img, lum, ring(x, y, r, 0.6), C(232, 40, 52), 0.85)
        put(img, lum, ring(x, y, r * 0.55, 0.35), C(250, 246, 236), 0.9)
    return laid


def typed_fact(img, lum, t):
    """the fact, typed in letter by letter, with a dark rim"""
    m = np.zeros((S["rows"], S["cols"]), bool)
    n = int((t - T_FACT) / 0.06)                  # letters typed so far
    for row, text in FACT:
        c0 = (S["cols"] - 6 * len(text) + 1) // 2
        for k, ch in enumerate(text[:max(n, 0)]):
            g = np.array([list(r) for r in FONT[ch].split()]) == "#"
            m[row:row + 5, c0 + 6 * k:c0 + 6 * k + 5] |= g
        n -= len(text)
    rim = m.copy()
    for a in (-1, 1):
        rim |= np.roll(m, a, 0) | np.roll(m, a, 1)
    img[rim] *= 0.2
    put(img, lum, m, C(255, 238, 214), 1.0)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    stars(img, lum, t)
    sun(img, lum, t)
    birds(img, lum, t)
    treeline(img, lum, t)
    plinth(img, lum, t)
    built = memorial(img, lum, t)
    flag(img, lum, t)
    lake(img, lum, t)
    reflection(img, lum, t)
    mist(img, lum, t)
    lawn(img, lum, t)
    flowers(img, lum, t)
    laid = wreaths(img, lum, t)
    if t > T_FACT:
        typed_fact(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth((DURATION - t) / 0.8)
    up = 100 * smooth((t - T_FLAG[0]) / T_FLAG[1])
    hud = [f"walls {built}/7", f"flag {up:.0f}%", f"wreaths {laid}/7"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
