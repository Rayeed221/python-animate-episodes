"""ep 57 - one breath before the draw. A katana is worn edge up."""
import numpy as np

# A lone samurai at the edge of a bamboo grove in the snow, built from
# 3D points and drawn in letters, black and grey ink on a pale sky.
# The camera circles him; the wind dies; one draw, one cut.
# Render: python tools/ascii_scene.py episodes/ep57_samurai.py
TITLE = "One breath before the draw"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (196, 58, 48)        # the one red: silk cords
GLOW = 0.30
MUSIC = {"seed": 983, "mode": "dark"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

T_WIND = (0.3, 2.6)           # the wind rises
T_CALM = (10.8, 11.6)         # ... and dies
T_DRAW = 12.0                 # one move: the draw is the cut
T_CUT = 12.22                 # the blade passes through the bamboo
T_FACT = 19.4                 # the fact is typed in
FACT = [(82, "WORN EDGE UP:"), (89, "DRAW AND CUT"), (96, "ARE ONE MOVE")]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
FOCAL = 128.0                 # screen units per metre, 1 m from the lens
ROW0 = 50.0                   # the screen row the camera looks through
ORBIT = (75.0, -22.0)         # where the camera stands round him (degrees)
RADIUS = (2.7, 2.3)           # and how far away (metres), 0 s -> 24 s
EYE = 0.80                    # camera height: low, looking up at him
PIVOT = (-0.25, 1.22, 0.15)   # the point it circles: him and the bamboo
SUN = (236.0, 9.0)            # the hidden sun, a pale patch: bearing, height
KEY = (0.35, 0.85, 0.40)      # soft light from the overcast sky
BAMBOO = (-0.80, 0.55, 1.12)  # the stalk he cuts: x, z, cut height
S = {}

LACQUER = (24, 24, 28)        # black lacquered iron and leather
LACE = (76, 78, 86)           # dark silk laces
CRIMSON = (122, 34, 30)       # silk cords and the hem knots
GOLD = (156, 138, 102)        # the horns of the crest
CLOTH = (42, 42, 48)          # hakama trousers

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (0.6, "armour"), (2.0, "helmet"), (4.0, "cords"),
         (7.0, "snowfall"), (10.8, "wind"), (12.0, "katana"),
         (12.4, "bamboo"), (19.4, "typed_fact"), (21.5, "frame")]

FONT = {" ": "..... ..... ..... ..... .....",
        ":": "..... ..#.. ..... ..#.. .....",
        "A": ".###. #...# ##### #...# #...#",
        "C": ".#### #.... #.... #.... .####",
        "D": "####. #...# #...# #...# ####.",
        "E": "##### #.... ####. #.... #####",
        "G": ".#### #.... #..## #...# .####",
        "M": "#...# ##.## #.#.# #...# #...#",
        "N": "#...# ##..# #.#.# #..## #...#",
        "O": ".###. #...# #...# #...# .###.",
        "P": "####. #...# ####. #.... #....",
        "R": "####. #...# ####. #..#. #...#",
        "T": "##### ..#.. ..#.. ..#.. ..#..",
        "U": "#...# #...# #...# #...# .###.",
        "V": "#...# #...# #...# .#.#. ..#..",
        "W": "#...# #...# #.#.# ##.## #...#"}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    if len(rgb) == 1:
        rgb = rgb[0]
    return np.array(rgb, float)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def wind(t):
    """0 calm .. 1 full gale, with gusts; it stops dead before the draw"""
    up = smooth((t - T_WIND[0]) / (T_WIND[1] - T_WIND[0]))
    down = 1 - smooth((t - T_CALM[0]) / (T_CALM[1] - T_CALM[0]))
    gust = 0.85 + 0.15 * np.sin(t * 2.3) * np.sin(t * 0.9 + 1)
    return up * down * gust + 0.12 * smooth((t - 15) / 3)


def shell(rng, n, y0, y1, r0, r1, a0=0.0, a1=2 * np.pi, c=(0.0, 0.0)):
    """points on a tapered oval tube round the up axis (an armour band)"""
    s, a = rng.random(n), a0 + (a1 - a0) * rng.random(n)
    rx, rz = r0[0] + (r1[0] - r0[0]) * s, r0[1] + (r1[1] - r0[1]) * s
    y = y0 + (y1 - y0) * s
    p = np.stack([c[0] + rx * np.sin(a), y, c[1] + rz * np.cos(a)], 1)
    tilt = -(r1[0] - r0[0]) / (y1 - y0)
    n = unit(np.stack([np.sin(a), np.full(n, tilt), np.cos(a)], 1))
    return p, n, y, a * (rx + rz) / 2


def blob(rng, n, c, r):
    v = unit(rng.normal(size=(n, 3)))
    return np.asarray(c) + v * r, unit(v / r)


def tube(rng, n, a, b, ra, rb):
    """points round the segment a -> b (an arm, a scabbard, a stalk)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    w = unit(b - a)
    e1 = unit(np.cross(w, [0.31, 0.95, 0.07]))
    e2 = np.cross(w, e1)
    s, ang = rng.random(n), rng.random(n) * 2 * np.pi
    out = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    r = (ra + (rb - ra) * s)[:, None]
    return a + s[:, None] * (b - a) + r * out, out, s


def plate(rng, n, top, across, down, bulge=0.03):
    """a curved armour plate: top centre, half-width vector, drop vector"""
    u, v = rng.uniform(-1, 1, n), rng.random(n)
    nrm = unit(np.cross(down, across))
    p = top + u[:, None] * across + v[:, None] * down
    p = p - (bulge * u * u)[:, None] * nrm
    n = unit(nrm + (2 * bulge * u)[:, None] * unit(across))
    return p, n, v, u * np.linalg.norm(across)


def kozane(n, y, h, arc, lace, y0=0.0):
    """rows of lacquered scales: each row tips its face, its lower edge
    catches the light, and silk laces run down every 2.6 cm"""
    rf = ((y0 - y) / h) % 1                 # 0 at the top of a row
    n = unit(n + (0.55 * (0.5 - rf))[:, None] * [0.0, 1.0, 0.0])
    tone = 0.7 + 0.3 * smooth(rf / 0.3)
    col = C(LACQUER) * tone[:, None]
    stitch = ((arc / 0.026) % 1 < 0.3) & (rf > 0.15) & (rf < 0.86)
    col = np.where(stitch[:, None], C(lace) * tone[:, None], col)
    rim = (rf > 0.9)[:, None]                 # the worn metal edge of a row
    return n, np.where(rim, C(170, 166, 172), col)


def armour(rng):
    """the samurai: every part a cloud of 3D points with a colour"""
    parts = []

    def add(p, n, col, shine=0.6):
        parts.append((p, n, np.broadcast_to(col, p.shape) * 1.0,
                      np.full(len(p), shine)))

    for x, z in ((-0.15, -0.04), (0.15, 0.07)):   # feet, hakama, shins
        p, n = blob(rng, 700, (x, 0.045, z + 0.05), (0.06, 0.045, 0.125))
        add(p, n, C(30, 28, 30), 0.2)
        p, n, y, arc = shell(rng, 7000, 0.06, 0.82, (0.10, 0.10),
                             (0.155, 0.145), c=(x, z))
        fold = 0.78 + 0.22 * np.cos(np.arctan2(p[:, 0] - x, p[:, 2] - z) * 9)
        add(p, n, C(CLOTH) * fold[:, None], 0.1)
        p, n, y, arc = shell(rng, 1800, 0.10, 0.46, (0.112, 0.112),
                             (0.12, 0.118), a0=-1.0, a1=1.0, c=(x, z))
        splint = ((arc / 0.03) % 1 < 0.25)[:, None]
        add(p, n, np.where(splint, C(70, 66, 60), C(LACQUER)), 0.9)
    p, n, y, arc = shell(rng, 9000, 0.98, 0.58, (0.22, 0.18), (0.35, 0.30))
    panel = (np.arctan2(p[:, 0], p[:, 2]) / (2 * np.pi) * 7) % 1
    keep = (panel > 0.03) & (panel < 0.97)        # seven hanging panels
    n, col = kozane(n, y, 0.08, arc, LACE, 0.98)
    knot = ((y < 0.625) & ((arc / 0.05) % 1 < 0.5))[:, None]
    add(p[keep], n[keep], np.where(knot, C(CRIMSON), col)[keep], 0.9)
    p, n, y, arc = shell(rng, 8000, 0.96, 1.43, (0.20, 0.155), (0.228, 0.178))
    n2, col = kozane(n, y, 0.056, arc, LACE, 1.26)
    chest = (y > 1.26)[:, None]
    add(p, np.where(chest, n, n2), np.where(chest, C(LACQUER), col), 0.95)
    for s in (-1, 1):                             # the great shoulder plates
        p, n, v, u = plate(rng, 3200, np.array([s * 0.31, 1.48, -0.01]),
                           np.array([0.0, 0.0, 0.155]),
                           np.array([s * 0.14, -0.40, 0.0]), 0.04)
        n, col = kozane(n, -v * 0.40, 0.066, u + 1, LACE)
        top = (v < 0.1)[:, None]
        add(p, n, np.where(top, C(LACQUER), col), 0.95)
    elbow = (0.36, 1.14, 0.03)
    for a, b, ra, rb in (((0.25, 1.40, 0.0), elbow, 0.068, 0.058),
                         (elbow, (0.19, 0.98, 0.17), 0.058, 0.048)):
        p, n, s = tube(rng, 1800, a, b, ra, rb)
        plates = ((s * 9) % 1 < 0.55)[:, None]
        add(p, n, np.where(plates, C(LACQUER), C(46, 44, 50)), 0.7)
    p, n = blob(rng, 500, (0.19, 0.97, 0.18), (0.045, 0.045, 0.05))
    add(p, n, C(44, 36, 32), 0.3)                 # left hand on the scabbard
    p, n, s = tube(rng, 1500, S["mouth"], S["mouth"] + 0.76 * S["saya"],
                   0.021, 0.018)
    add(p, n, np.where((s > 0.95)[:, None], C(90, 72, 46), C(14, 14, 17)),
        1.0)
    p, n, s = tube(rng, 300, S["mouth"] + 0.1 * S["saya"],
                   S["mouth"] + [0.03, -0.13, 0.02], 0.008, 0.008)
    add(p, n, C(CRIMSON), 0.2)                    # the scabbard cord
    return parts


def helmet(rng):
    """face mask, ribbed bowl, the flared neck guard, and the gold horns"""
    parts = []

    def add(p, n, col, shine=0.7):
        parts.append((p, n, np.broadcast_to(col, p.shape) * 1.0,
                      np.full(len(p), shine)))

    p, n = tube(rng, 900, (0.0, 1.42, 0.0), (0.0, 1.51, 0.01), 0.08,
                0.075)[:2]
    add(p, n, C(LACQUER), 0.5)
    p, n = blob(rng, 2400, (0.0, 1.585, 0.02), (0.095, 0.115, 0.105))
    face = p[:, 2] > 0.045
    nose = np.exp(-((p[:, 0] / 0.018) ** 2 + ((p[:, 1] - 1.585) / 0.03) ** 2))
    p[:, 2] += 0.02 * nose * face
    eyes = face & (np.abs(p[:, 1] - 1.627) < 0.02)
    col = np.where(face[:, None], C(40, 24, 22), C(LACQUER))
    add(p, n, np.where(eyes[:, None], C(4, 4, 6), col), 0.15)
    p, n, v, u = plate(rng, 500, np.array([0.0, 1.535, 0.11]),
                       np.array([0.075, 0.0, 0.0]),
                       np.array([0.0, -0.075, 0.025]), 0.02)
    n, col = kozane(n, -v * 0.075, 0.025, u + 1, LACE)
    add(p, n, col * 0.45, 0.25)                   # the throat guard
    p, n = blob(rng, 3000, (0.0, 1.655, -0.005), (0.14, 0.13, 0.145))
    top = p[:, 1] > 1.655
    az = np.arctan2(p[:, 0], p[:, 2])
    n = unit(n + 0.25 * np.cos(az * 32)[:, None] * np.stack(
        [np.cos(az), 0 * az, -np.sin(az)], 1))     # thirty-two ribs
    add(p[top], n[top], C(LACQUER), 1.0)
    p, n, y, arc = shell(rng, 700, 1.66, 1.645, (0.15, 0.16), (0.18, 0.19),
                         a0=-1.1, a1=1.1)
    add(p, n, C(LACQUER), 0.35)                   # the visor
    p, n, y, arc = shell(rng, 4200, 1.665, 1.47, (0.15, 0.15),
                         (0.33, 0.31), a0=0.85, a1=2 * np.pi - 0.85)
    n, col = kozane(n, y, 0.049, arc, LACE, 1.665)
    hem = (y < 1.49)[:, None]
    add(p, n, np.where(hem, C(CRIMSON), col), 0.9)
    for s in (-1, 1):                             # turned-back wings, horns
        p, n, v, u = plate(rng, 500, np.array([s * 0.175, 1.67, 0.085]),
                           np.array([s * 0.055, 0.0, 0.045]),
                           np.array([0.0, -0.11, 0.0]), 0.0)
        edge = (np.abs(u) > 0.055) | (v < 0.1)
        add(p, n, np.where(edge[:, None], C(CRIMSON), C(LACQUER)), 0.4)
        k = rng.random(900)
        path = np.stack([s * (0.03 + 0.17 * k ** 1.4), 1.71 + 0.37 * k,
                         0.145 + 0.05 * k], 1)
        side = np.stack([np.full(900, s * 0.9), -0.45 + 0 * k, 0 * k], 1)
        w = (0.026 - 0.016 * k) * rng.uniform(-1, 1, 900)
        p = path + w[:, None] * unit(side)
        add(p, unit(np.tile([0.0, 0.15, 1.0], (900, 1))), C(GOLD), 1.0)
    p, n = blob(rng, 260, (0.0, 1.715, 0.15), (0.034, 0.034, 0.012))
    add(p, n, C(GOLD), 1.0)                       # the round crest plate
    p, n = blob(rng, 300, (0.0, 1.25, -0.19), (0.06, 0.035, 0.03))
    add(p, n, C(CRIMSON), 0.2)                    # the silk bow on his back
    return parts


def bamboo(rng):
    """the stalk beside him, nodes every 31 cm; the cut splits it"""
    x, z, cut = BAMBOO
    out = []
    for y0, y1, n in ((0.0, cut, 2600), (cut, 3.1, 4200)):
        p, nr, s = tube(rng, n, (x, y0, z), (x, y1, z), 0.042, 0.036)
        node = np.abs((p[:, 1] % 0.31) - 0.155) > 0.14
        col = np.where(node[:, None], C(124, 128, 114), C(62, 72, 62))
        ring = 0.85 + 0.15 * np.cos(p[:, 1] * 23)
        out.append((p, nr, col * ring[:, None]))
    lp = []                                       # leaves near the top
    for k in range(11):
        a = k * 2.4
        root = np.array([x, 2.4 + 0.065 * k, z])
        d = unit([np.cos(a), -0.3, np.sin(a)])
        lp.append(root + rng.random((90, 1)) * 0.36 * d
                  + rng.normal(0, 0.01, (90, 3)))
    leaves = np.concatenate(lp)
    out.append((leaves, unit(np.tile([0.0, 1.0, 0.2], (len(leaves), 1))),
                np.broadcast_to(C(56, 64, 56), leaves.shape)))
    return out


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    rng = np.random.default_rng(983)
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows,
             XO=((j + 0.5) * W / cols - W / 2) / FOCAL,
             YO=(ROW0 - (i + 0.5) * H / rows) / FOCAL)
    b, e = np.radians(SUN)
    S["sun"] = np.array([np.sin(b) * np.cos(e), np.sin(e),
                         np.cos(b) * np.cos(e)])
    S["key"] = unit(KEY)
    S["saya"] = unit([0.25, -0.30, -0.92])        # the scabbard, edge up
    S["mouth"] = np.array([0.18, 0.965, 0.18])
    parts = armour(rng) + helmet(rng)
    S["body"] = [np.concatenate([q[k] for q in parts]) for k in range(4)]
    lo, hi, leaves = bamboo(rng)
    S["stalk"], S["top"], S["leaves"] = lo, hi, leaves
    S["arm"] = (rng.random(3000), rng.random(3000) * 2 * np.pi)
    S["blade"] = (rng.random(1200), rng.uniform(-1, 1, 1200))
    S["cord"] = (rng.random(900), rng.normal(0, 0.01, (900, 3)))
    S["fist"] = blob(rng, 500, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    S["grove"] = [(d, rng.uniform(2.2, 5.0, k), rng.uniform(-0.04, 0.04, k))
                  for d, k in ((26.0, 26), (13.0, 16), (7.0, 9))]
    S["snow"] = [(rng.uniform(0, W, k), rng.uniform(0, H, k),
                  rng.uniform(0.7, 1.3, k)) for k in (170, 46)]
    ts = np.linspace(0, DURATION, 2401)
    w = np.array([wind(x) for x in ts])
    fall = 0.6 + 7.0 * w + 2.2 * smooth((ts - 13.5) / 2.0)
    dt = ts[1] - ts[0]
    S["drift"] = (ts, np.cumsum(30.0 * w) * dt, np.cumsum(fall) * dt)


def camera(t):
    """the camera circles him slowly and steps a little closer"""
    k = 0.7 * smooth(t / DURATION) + 0.3 * t / DURATION
    a = np.radians(ORBIT[0] + (ORBIT[1] - ORBIT[0]) * k)
    r = RADIUS[0] + (RADIUS[1] - RADIUS[0]) * k
    px, py, pz = PIVOT
    cam = np.array([px + r * np.sin(a), EYE, pz + r * np.cos(a)])
    f = unit(np.array(PIVOT) - cam)
    rt = unit(np.cross(f, [0.0, 1.0, 0.0]))
    return cam, f, rt, np.cross(rt, f), np.degrees(a)


def sky(view):
    """a pale winter sky in brush strokes, bamboo in mist, the snow"""
    cam, f, rt, up, _ = view
    d = unit(f + S["XO"][..., None] * rt + S["YO"][..., None] * up)
    e, az = d[..., 1], np.arctan2(d[..., 0], d[..., 2]) % (2 * np.pi)
    h = np.clip(e / 0.5, 0, 1)[..., None] ** 0.8
    mist = C(214, 214, 217)
    img = mist * (1 - h) + C(146, 150, 158) * h
    ang = np.arccos(np.clip(d @ S["sun"], -1, 1))[..., None]
    img = img + C(34, 34, 32) * np.exp(-ang / 0.3)
    brush = np.sin((az * 9 - e * 14) * 3 + 2 * np.sin(az * 31 + e * 7))
    img = img * (0.95 + 0.05 * brush)[..., None]  # long brush strokes
    ground = e < -0.002
    dist = np.where(ground, cam[1] / np.maximum(-e, 1e-3), 1e3)
    for far, at, lean in S["grove"]:              # far stalks fade to mist
        haze = np.clip(far / 30, 0, 0.85)
        base = -cam[1] / far
        x = (az[..., None] - at - lean * (e[..., None] - base) * 3)
        x = (x + np.pi) % (2 * np.pi) - np.pi
        stalk = (np.abs(x) < max(0.035 / far, 0.0045)).any(-1)
        stalk &= (e > base) & (dist > far)
        node = np.abs(((e - base) * far) % 0.31 - 0.155) > 0.13
        tone = img * (0.55 + 0.4 * haze) * C(0.94, 0.97, 0.94)[None, None]
        tone = np.where(node[..., None], tone * 1.25, tone)
        img = np.where(stalk[..., None], tone, img)
    snow = C(208, 210, 216) * (0.9 + 0.1 * np.sin(
        cam[0] + d[..., 0] * dist * 2.1) * np.sin(d[..., 2] * dist * 1.3)
        )[..., None]
    haze = np.clip(dist / 25, 0, 1)[..., None]
    snow = snow * (1 - haze) + mist * haze
    near = np.clip(1 - np.abs(e) / 0.05, 0, 1)[..., None] * 0.45
    img = np.where(ground[..., None], snow, img)
    return img * (1 - near) + C(226, 226, 228) * near, ground


def katana(t):
    """the right hand and the line of the sword: the draw is the cut"""
    k = smooth((t - T_DRAW) / 0.42)
    q = 1 - k
    h0 = S["mouth"] - 0.06 * S["saya"]
    hand = (q * q * h0 + 2 * q * k * np.array([-0.05, 1.16, 0.62]) +
            k * k * np.array([-0.40, 1.22, 0.40]))
    # it leaves the scabbard edge up, so the draw itself is the cut
    way = unit(q * S["saya"] + k * unit([-0.85, -0.12, 0.30]) +
               np.sin(np.pi * k) * np.array([0.0, 0.1, 1.4]))
    return hand, way, smooth((t - T_DRAW) / 0.1)


def sword_points(t):
    """arm, grip, guard and blade, posed for time t"""
    hand, way, out = katana(t)
    sh = np.array([-0.25, 1.40, 0.0])
    k = smooth((t - T_DRAW) / 0.42)
    elbow = (sh + hand) / 2 + np.array([-0.09, -0.04, 0.10]) * (1 - 0.7 * k)
    s, ang = S["arm"]
    half = s < 0.5
    a = np.where(half[:, None], sh, elbow)
    b = np.where(half[:, None], elbow, hand)
    u = (s % 0.5 * 2)[:, None]
    w = unit(b - a)
    e1 = unit(np.cross(w, [0.31, 0.95, 0.07]))
    e2 = np.cross(w, e1)
    o = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
    p = a + u * (b - a) + o * (0.068 - 0.022 * s)[:, None]
    col = np.where(((s * 18) % 1 < 0.55)[:, None], C(LACQUER),
                   C(46, 44, 50))
    pts = [(p, o, col, np.full(len(p), 0.7))]
    fist, fn = S["fist"]
    hp = hand + 0.05 * fist
    pts.append((hp, fn, np.broadcast_to(C(44, 36, 32), hp.shape) * 1.0,
                np.full(len(hp), 0.3)))
    sb, sw = S["blade"]
    side = unit(np.cross(way, [0.0, 1.0, 0.0]) + [1e-3, 0, 0])
    flat = unit(np.cross(way, side))
    many = np.ones((len(sb), 1))
    grip = (hand + (0.06 - 0.28 * sb)[:, None] * way
            + (0.017 * sw)[:, None] * side)
    gcol = np.where(((sb * 30 + np.abs(sw)) % 1 < 0.45)[:, None],
                    C(176, 170, 156), C(30, 26, 26))
    pts.append((grip, many * flat, gcol, 0.3 * many[:, 0]))
    ring = (np.cos(sw * 3.2)[:, None] * side + np.sin(sw * 3.2)[:, None]
            * flat) * sb[:, None]
    guard = hand + 0.07 * way + 0.042 * ring      # the round iron guard
    gc = np.where((sb > 0.85)[:, None], C(GOLD), C(58, 52, 46))
    pts.append((guard, many * way, gc, 0.8 * many[:, 0]))
    if out > 0:
        a = 0.08 + 0.70 * sb * out
        blade = (hand + a[:, None] * way + (0.016 * sw)[:, None] * side
                 + (0.03 * (a / 0.78) ** 2)[:, None] * flat)
        steel = np.where((sw > 0.5)[:, None], C(236, 240, 246),
                         C(150, 160, 176))        # the bright edge line
        pts.append((blade, many * flat, steel, many[:, 0]))
    return pts


def cords(t):
    """crimson silk tails stream in the wind, then hang still"""
    s, jit = S["cord"]
    w = wind(t)
    side = np.where(np.arange(len(s)) % 2 == 0, -0.04, 0.04)
    root = np.stack([side, np.full(len(s), 1.245), np.full(len(s), -0.2)], 1)
    flow = unit(np.array([0.0, -1.0, 0.0]) * (1 - w) +
                np.array([-1.0, 0.12, -0.35]) * w * 1.3 + [1e-3, 0, 0])
    wave = np.sin(t * 11 + s * 7 + side * 40)[:, None] * np.array(
        [0.0, 0.06, 0.03]) * w * s[:, None]
    p = root + (0.5 * s)[:, None] * flow + wave + jit
    n = unit(np.tile([0.0, 0.3, -1.0], (len(s), 1)))
    return [(p, n, np.broadcast_to(C(CRIMSON), p.shape) * 1.0,
             np.full(len(s), 0.3))]


def falling(t):
    """after the cut the top slides off the slant and topples away"""
    p, n, col = S["top"]
    x, z, cut = BAMBOO
    lv = S["leaves"][0]
    bend = lv.copy()                              # leaves bow in the wind
    bend[:, 0] -= 0.25 * wind(t) * (1 + 0.3 * np.sin(t * 3.1)) * (
        lv[:, 1] - 2.2)
    pts = np.concatenate([p, bend])
    nn = np.concatenate([n, S["leaves"][1]])
    cc = np.concatenate([col, S["leaves"][2]])
    if t > T_CUT:
        k = smooth((t - T_CUT - 0.15) / 1.3) ** 1.6
        phi = (np.pi / 2 + 0.06) * k
        drop = (cut - 0.05) * smooth((t - T_CUT - 0.5) / 0.95)
        slide = np.array([-0.05, -0.04, 0.0]) * smooth((t - T_CUT) / 0.25)
        ax = np.array([-1.0, 0.0, 0.0])            # it tips away, back
        c, s = np.cos(phi), np.sin(phi)

        def turn(v):
            return (v * c + np.cross(ax, v) * s
                    + np.outer(v @ ax, ax) * (1 - c))
        pts = turn(pts - [x, cut, z]) + [x, cut - drop, z] + slide
        nn = turn(nn)
    return [(pts, nn, cc, np.full(len(pts), 0.3))]


def cells(view, p):
    """screen cell (row, col) of world points, their depth, and a mask"""
    cam, f, rt, up, _ = view
    d = p - cam
    z = d @ f
    zz = np.maximum(z, 0.1)
    c = np.floor((W / 2 + FOCAL * (d @ rt) / zz) / W * S["cols"]).astype(int)
    r = np.floor((ROW0 - FOCAL * (d @ up) / zz) / H * S["rows"]).astype(int)
    ok = (z > 0.3) & (c >= 0) & (c < S["cols"]) & (r >= 0) & (r < S["rows"])
    return r, c, z, ok


def shadow(img, ground, view, p):
    """the soft sky light leaves a shadow pooled under him"""
    L = S["key"]
    g = p[::3] - (p[::3, 1] / L[1])[:, None] * L
    r, c, z, ok = cells(view, g)
    m = np.zeros((S["rows"], S["cols"]))
    np.add.at(m, (r[ok], c[ok]), 1.0)
    for ax in (0, 1, 0, 1):
        m = (m + np.roll(m, 1, ax) + np.roll(m, -1, ax)) / 3
    dark = (0.32 * np.clip(m * 1.6, 0, 1) * ground)[..., None]
    img *= 1 - dark * np.array([0.8, 0.8, 0.76])


def shade(img, view, parts, body):
    """light every point, keep the nearest one in each letter cell"""
    cam = view[0]
    p = np.concatenate([q[0] for q in parts])
    n = np.concatenate([q[1] for q in parts])
    col = np.concatenate([q[2] for q in parts])
    shine = np.concatenate([q[3] for q in parts])
    r, c, z, ok = cells(view, p)
    v = unit(cam - p)
    n = np.where(((n * v).sum(1) < 0)[:, None], -n, n)
    L = S["key"]
    nv = np.clip((n * v).sum(1), 0, 1)
    key = np.clip(n @ L, 0, 1)[:, None] * C(1.1, 1.1, 1.08)
    dome = (0.5 + 0.5 * n[:, 1:2]) * C(0.42, 0.43, 0.46)
    bounce = np.clip(-n[:, 1:2], 0, 1) * C(0.3, 0.3, 0.32)
    out = np.hypot(p[:, 0], p[:, 2])[:, None] + 1e-6
    ao = 0.5 + 0.5 * np.clip((n[:, 0:1] * p[:, 0:1] + n[:, 2:3]
                              * p[:, 2:3]) / out, 0, 1)
    ao = np.where(np.arange(len(p))[:, None] < body, ao, 1.0)
    wrap = (1 - nv) ** 3 * (0.5 + 0.5 * np.clip(n[:, 1], 0, 1))
    rim = wrap[:, None] * C(214, 214, 218) * 0.45  # the pale sky wraps him
    hv = unit(L + v)
    spec = (np.clip((n * hv).sum(1), 0, 1) ** 24 * shine)[:, None] * 1.2
    gleam = ((1 - nv) ** 2.5 * shine)[:, None] * C(86, 88, 96)
    lit = (col * (0.1 + key + dome + bounce) * ao + rim
           + spec * C(250, 250, 248) + gleam)
    cell = (r * S["cols"] + c)[ok]
    order = np.lexsort((z[ok], cell))
    first = np.r_[True, cell[order][1:] != cell[order][:-1]]
    pick = order[first]
    flat = img.reshape(-1, 3)
    flat[cell[pick]] = lit[ok][pick]


def trail(img, view, t):
    """the steel catches the light; its path stays a moment, like ink"""
    if t <= T_DRAW:
        return
    a = np.linspace(0.1, 0.78, 70)[:, None]
    hand, way, out = katana(t)
    r, c, z, ok = cells(view, hand + a * way * out)
    r, c = r[ok], c[ok]
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr = np.clip(r + dr, 0, S["rows"] - 1)
        cc = np.clip(c + dc, 0, S["cols"] - 1)
        img[rr, cc] *= 0.4                        # a dark edge round it
    img[r, c] = C(226, 232, 242)
    g = int(len(r) * ((t - 14.5) / 2.5)) if 14.5 < t < 17 else -1
    if 0 <= g < len(r):                           # one glint runs the edge
        img[r[g], c[g]] = C(255, 255, 255)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r[g] + dr, c[g] + dc
            if 0 <= rr < S["rows"] and 0 <= cc < S["cols"]:
                img[rr, cc] = img[rr, cc] * 0.3 + C(255, 250, 235) * 0.7
    fade = 1 - smooth((t - T_DRAW - 0.35) / 0.55)
    for j in range(1, 9):
        if fade <= 0:
            break
        hand, way, out = katana(max(T_DRAW, t - 0.03 * j))
        r, c, z, ok = cells(view, hand + a * way)
        k = fade * (1 - j / 9) * out
        img[r[ok], c[ok]] = img[r[ok], c[ok]] * (1 - k) + C(30, 30, 34) * k


def snowfall(img, t):
    """snow streams in the wind, hangs in the calm, then falls; on the
    pale sky a flake looks dark, like a fleck of ink"""
    ts, dx, dy = S["drift"]
    for (x0, y0, sp), near in zip(S["snow"], (0, 1)):
        rate = sp * (0.55 + 1.1 * near)
        x = (x0 - np.interp(t, ts, dx) * rate) % W
        y = (y0 + np.interp(t, ts, dy) * rate) % H
        streak = 1 + int((2 + 3 * near) * wind(t))
        for k in range(streak):
            for lift in range(1 + near):
                c = ((x + k * 0.75) / W * S["cols"]).astype(int) % S["cols"]
                r = ((y - k * 0.4) / H * S["rows"]).astype(int) % S["rows"]
                r = (r + lift) % S["rows"]
                a = (0.45 + 0.45 * near) * (1 - k / (streak + 1))
                bg = img[r, c] @ np.array([0.30, 0.55, 0.15]) / 255
                ink = np.where((bg > 0.45)[:, None], C(58, 58, 64),
                               C(236, 238, 244))
                img[r, c] = img[r, c] * (1 - a) + ink * a


def typed_fact(img, t):
    """the one fact, typed on screen letter by letter"""
    n = int((t - T_FACT) / 0.06)
    m = np.zeros((S["rows"], S["cols"]), bool)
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
    img[m] = C(255, 246, 226)


def letters(img, t):
    """bright colours get dense letters, dark ones get thin letters"""
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190
    lum = 0.14 + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.4 + 0.6 * smooth(t / 0.4)) * smooth((DURATION - t) / 0.8)
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255)


def frame(t):
    view = camera(t)
    img, ground = sky(view)
    stalk = S["stalk"] + (np.full(len(S["stalk"][0]), 0.3),)
    parts = [S["body"]] + sword_points(t) + cords(t)
    body = sum(len(q[0]) for q in parts)
    parts += [stalk] + falling(t)
    shadow(img, ground, view, np.concatenate([q[0] for q in parts]))
    shade(img, view, parts, body)
    trail(img, view, t)
    snowfall(img, t)
    if t > T_FACT:
        typed_fact(img, t)
    hud = [f"wind {12 * wind(t):4.1f} m/s", f"camera {view[4]:4.0f} deg",
           f"cuts {int(t > T_CUT)}/1"]
    return (*letters(img, t), hud)
