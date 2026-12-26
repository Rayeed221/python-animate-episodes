"""ep 58 - a neon alley wakes up after the rain. Only the red is neon."""
import numpy as np

# A viewer's idea (@isaac.csharp): the rain has just stopped, the puddles
# are still, and the signs strike one by one as you walk. Each tube glows
# the colour of the gas inside it: real neon only ever glows red-orange.
TITLE = "Why only the red signs are real neon"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 84, 40)        # neon red-orange
GLOW = 0.50
MUSIC = {"seed": 1051, "mode": "minor"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
EYE, WALK, STEP = 1.6, 0.95, 0.62    # eyes (m), m/s, seconds per step
FOCAL, NEAR = 600.0, 0.4      # px focal length; nothing nearer is drawn
CELL = (9.0, 12.0)            # one letter is 9 x 12 pixels
HORIZON = 50                  # screen row of the horizon
SIDE = 2.5                    # half the width of the alley (m)
T_STOP = (12.0, 14.6)         # you slow down and stop
T_FACT = 19.4                 # the fact is typed in
FACT = [(7, "ONLY THE RED"), (14, "IS NEON")]
# each gas glows its own colour when a current runs through it
GAS = {"neon": (255, 74, 30),      # real neon: red-orange, nothing else
       "argon": (70, 136, 255),    # argon + a drop of mercury: blue
       "pink": (255, 86, 196),     # an argon tube, pink coating inside
       "green": (96, 255, 132)}    # an argon tube, green coating inside
# side, metres ahead, height of the top, word, gas, when it strikes (s)
SIGNS = [(-1, 4.4, 4.4, "TEA", "neon", -1.0),
         (1, 6.2, 5.0, "CODE", "argon", 0.8),
         (-1, 8.4, 5.2, "OPEN", "neon", 2.4),
         (1, 10.4, 4.6, "BOOKS", "green", 4.2),
         (-1, 12.8, 5.0, "SOUP", "pink", 6.0),
         (1, 15.2, 5.2, "CAFE", "argon", 7.8),
         (-1, 17.6, 5.0, "RADIO", "neon", 9.8)]
BOWL = (22.0, "neon", 12.0)   # the big noodle bowl at the end of the alley
VENT = (1.5, 9.0)             # steam rises from a vent: x, metres ahead
DRIPS = [(-1.6, 5.5, 1.7), (0.9, 7.8, 2.3), (-0.4, 10.6, 1.9),
         (1.7, 13.5, 2.9)]    # x, z, seconds between drops off the awnings
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "camera"), (0.4, "strike"), (0.8, "tube"), (2.4, "signs"),
         (4.2, "walls"), (6.0, "wet_road"), (7.8, "steam"),
         (12.0, "bowl"), (14.6, "person"), (19.4, "typed_fact"),
         (21.5, "frame")]

FONT = {" ": "..... ..... ..... ..... .....",
        "A": ".###. #...# ##### #...# #...#",
        "B": "####. #...# ####. #...# ####.",
        "C": ".#### #.... #.... #.... .####",
        "D": "####. #...# #...# #...# ####.",
        "E": "##### #.... ####. #.... #####",
        "F": "##### #.... ####. #.... #....",
        "H": "#...# #...# ##### #...# #...#",
        "I": "##### ..#.. ..#.. ..#.. #####",
        "K": "#...# #..#. ###.. #..#. #...#",
        "L": "#.... #.... #.... #.... #####",
        "N": "#...# ##..# #.#.# #..## #...#",
        "O": ".###. #...# #...# #...# .###.",
        "P": "####. #...# ####. #.... #....",
        "R": "####. #...# ####. #..#. #...#",
        "S": ".#### #.... .###. ....# ####.",
        "T": "##### ..#.. ..#.. ..#.. ..#..",
        "U": "#...# #...# #...# #...# .###.",
        "Y": "#...# .#.#. ..#.. ..#.. ..#.."}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def noise(x, y):
    """soft cloudy noise, 0..1, read from a table of random numbers"""
    n, out = S["noise"], 0.0
    for amp, f in ((0.55, 1.0), (0.30, 2.1), (0.15, 4.3)):
        i, j = np.floor(y * f).astype(int), np.floor(x * f).astype(int)
        a, b = smooth(y * f - i), smooth(x * f - j)
        up = n[i % 64, j % 64] * (1 - b) + n[i % 64, (j + 1) % 64] * b
        lo = n[(i + 1) % 64, j % 64] * (1 - b) + n[(i + 1) % 64,
                                                   (j + 1) % 64] * b
        out = out + amp * (up * (1 - a) + lo * a)
    return out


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
    shade = np.clip((24 - np.arange(S["rows"])) / 5, 0, 1)[:, None, None]
    img *= 1 - 0.62 * shade * smooth((t - T_FACT + 0.5) / 0.6)
    rim = m.copy()
    for a in (-1, 1):
        rim |= np.roll(m, a, 0) | np.roll(m, a, 1)
    img[rim] *= 0.2
    img[m] = C(255, 246, 226)


def letters(img, t):
    """bright colours get dense letters, dark ones get thin letters"""
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190
    lum = 0.12 + 0.68 * np.clip(luma, 0, 1) ** 0.8
    k = (0.4 + 0.6 * smooth(t / 0.4)) * smooth((DURATION - t) / 0.8)
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255)


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    rng = np.random.default_rng(1051)
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows, noise=rng.random((64, 64)),
             U=(j + 0.5) * CELL[0], V=(i + 0.5) * CELL[1],
             CX=cols * CELL[0] / 2, HZ=HORIZON * CELL[1],
             room=rng.random((64, 64)))
    S["RX"] = (S["U"] - S["CX"]) / FOCAL          # one ray per letter
    S["RY"] = (S["HZ"] - S["V"]) / FOCAL
    ts = np.linspace(0, DURATION, 2401)
    v = WALK * smooth((ts + 0.5) / 1.0) * (1 - smooth(
        (ts - T_STOP[0]) / (T_STOP[1] - T_STOP[0])))
    S["ts"], S["v"], S["z"] = ts, v, np.cumsum(v) * 0.01
    S["end"] = S["z"][-1]
    S["glyph"] = {k: np.array([list(r) for r in g.split()]) == "#"
                  for k, g in FONT.items()}


def walked(t):
    return float(np.interp(t, S["ts"], S["z"]))


def camera(t):
    """your eyes: a step sways them left and right, and bobs them"""
    go = float(np.interp(t, S["ts"], S["v"])) / WALK
    bob = np.abs(np.sin(np.pi * t / STEP)) - 0.64
    x = 0.20 * np.sin(0.5 * t) * go + 0.03 * go * np.sin(np.pi * t / STEP)
    return x, EYE + 0.035 * go * bob, walked(t)


def strike(t, t0):
    """a tube stutters when the current first arcs through, then holds"""
    a = t - t0
    if a < 0:
        return 0.0
    stutter = 0.5 + 0.5 * np.sign(np.sin(43 * a + 3 * np.sin(17 * a)))
    hum = 0.93 + 0.07 * np.sin(7 * t + 3 * t0)
    return float(smooth(a / 0.5) * (stutter if a < 0.55 else hum))


def tube(gas, on):
    """each gas glows its own colour when a current runs through it"""
    if gas == "neon":
        return on * C(*GAS["neon"])       # real neon: red-orange only
    if gas == "argon":
        return on * C(*GAS["argon"])      # argon + mercury: blue
    return on * C(*GAS[gas])              # a coating inside the glass


def lit(t):
    """how bright each sign is now; the pink one has a loose contact"""
    out = [strike(t, s[5]) for s in SIGNS]
    out[4] *= 1 - 0.8 * (np.sin(1.7 * t) > 0.93) * (np.sin(29 * t) > 0)
    return out + [strike(t, BOWL[2])]


def hit(g, m, d, col):
    """keep what is nearest along each ray"""
    img, zb = g
    near = m & (d > NEAR) & (d < zb)
    img[near] = (col * np.ones(m.shape + (3,)))[near]
    zb[near] = (d * np.ones(m.shape))[near]
    return near


def far_city(rx, ry, t):
    """towers and the last clouds where the alley opens"""
    up = np.clip(ry / 0.75, 0, 1)[..., None]
    col = C(70, 40, 96) * (1 - up) ** 2.4 + C(8, 10, 30)
    for k, (w, tall, tone) in enumerate(((0.034, 0.34, 1.0),
                                         (0.052, 0.21, 0.7))):
        n = np.floor((rx + 0.013 * k) / w).astype(int)
        top = tall * (0.45 + S["room"][(n + 7 * k) % 64, 3])
        on = S["room"][np.floor(ry / 0.022).astype(int) % 64,
                       np.floor(rx / 0.016).astype(int) % 64] > 0.7
        tower = C(30, 24, 56) * tone + on[..., None] * C(150, 118, 70)
        col = np.where((ry < top)[..., None], tower, col)
    return col


def walls(g, rx, ry, cam, t, glow):
    """wet brick and shop windows, coloured by whatever neon is near"""
    side = np.where(rx > 0, 1, -1)
    d = (SIDE * side - cam[0]) / np.where(np.abs(rx) < 1e-4, 1e-4, rx)
    y, z = cam[1] + ry * d, cam[2] + d
    row = np.floor(y * 3.2)
    joint = (np.abs((y * 3.2) % 1 - 0.5) > 0.40) | (
        np.abs((z * 1.6 + 0.5 * (row % 2)) % 1 - 0.5) > 0.44)
    col = C(84, 70, 96) * (0.8 + 0.4 * noise(z * 1.3, y * 2)
                           - 0.3 * joint)[..., None]
    light = np.zeros(d.shape + (3,)) + C(0.30, 0.28, 0.44)
    for (s, zs, top, word, gas, _), on in zip(SIGNS, glow):
        mid = top - 0.33 * len(word)
        far = (side * SIDE - s * 1.9) ** 2 + (y - mid) ** 2 + (z - zs) ** 2
        light += (2.0 / (1 + far / 1.1))[..., None] * tube(gas, on) / 255
    col = col * light
    u, v = (z / 2.3) % 1, ((y - 2.7) / 1.9) % 1
    n = np.floor(z / 2.3).astype(int)
    m = np.floor((y - 2.7) / 1.9).astype(int)
    luck = S["room"][n % 64, (m + 9 + 20 * (side > 0)) % 64]
    pane = (np.abs(u - 0.5) < 0.26) & (np.abs(v - 0.5) < 0.33) & (y > 2.7)
    bars = (np.abs(u - 0.5) < 0.025) | (np.abs(v - 0.5) < 0.035)
    warm = np.where((luck > 0.74)[..., None], C(236, 164, 96) * (
        0.3 + 0.4 * luck)[..., None], C(22, 22, 46))
    col = np.where((pane & ~bars)[..., None], warm, col)
    shop = (np.abs(u - 0.5) < 0.36) & (y < 2.05) & (y > 0.1) & (luck > 0.72)
    shelf = np.abs((y * 2.4) % 1 - 0.5) > 0.42
    inside = C(220, 140, 84) * (0.62 - 0.36 * shelf)[..., None]
    col = np.where(shop[..., None], inside, col)
    tent = (np.abs(u - 0.5) < 0.42) & (y > 2.05) & (y < 2.5) & (luck > 0.72)
    stripe = ((z * 3.5) % 1 < 0.5)[..., None]
    col = np.where(tent[..., None], np.where(stripe, C(170, 44, 70),
                                             C(190, 176, 190)), col)
    hit(g, (y > 0) & (y < 8.5) & (d > 0) & (z < 29), d, col)


def signs(g, rx, ry, cam, t, glow):
    """a neon word hangs out from the wall, one letter under another"""
    halo = np.zeros(g[0].shape)
    for (s, z, top, word, gas, _), on in zip(SIGNS, glow):
        d = z - cam[2]
        if d < NEAR:
            continue
        u = s * (cam[0] + rx * d) - (SIDE - 0.92)     # 0 .. 0.8 m wide
        v, tall = top - (cam[1] + ry * d), 0.72 * len(word) + 0.1
        box = np.maximum(np.abs(u - 0.4) - 0.4, np.abs(v - tall / 2)
                         - tall / 2)
        see = g[1] > d
        light = tube(gas, on)
        halo += (see * 0.8 * np.exp(-np.maximum(box, 0) / 0.42)
                 )[..., None] * light
        hit(g, box < 0.05, d, C(40, 30, 50) + 0.4 * light)
        hit(g, box < -0.02, d - 0.01, C(16, 10, 26) + 0.12 * light)
        x = u if s > 0 else 0.8 - u                   # read left to right
        i = np.floor((v - 0.12) / 0.12).astype(int)
        j = np.floor((x - 0.10) / 0.12).astype(int)
        k = np.clip(i // 6, 0, len(word) - 1)
        ok = (box < -0.02) & (i >= 0) & (i % 6 < 5) & (j >= 0) & (j < 5) & (
            i // 6 < len(word))
        glass = np.zeros(ok.shape, bool)
        glass[ok] = np.array([S["glyph"][q] for q in word])[
            k[ok], i[ok] % 6, j[ok]]
        hit(g, glass, d - 0.02, C(60, 56, 70) + 0.55 * light + on * 0.42
            * C(255, 250, 255))
    return halo


def bowl(g, rx, ry, cam, t, on):
    """the big sign: a bowl of noodles with steam, bent from red tube"""
    z, gas, _ = BOWL
    d = z - cam[2]
    u, v = cam[0] + rx * d, cam[1] + ry * d
    see = g[1] > d
    hit(g, (np.abs(u) < 1.9) & (np.abs(v - 4.2) < 1.35), d + 0.05,
        C(14, 10, 22))
    ring = np.abs(np.hypot(u / 1.25, (v - 4.0) / 0.85) - 1) * 0.9
    lines = [np.where(v < 4.0, ring, 9),
             np.where(np.abs(u) < 1.35, np.abs(v - 4.0), 9),
             np.where(np.abs(u) < 0.5, np.abs(v - 3.18), 9)]
    for x0, y0, x1, y1 in ((0.2, 4.2, 1.45, 5.15), (0.5, 4.15, 1.6, 4.95)):
        k = np.clip(((u - x0) * (x1 - x0) + (v - y0) * (y1 - y0))
                    / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1)
        lines.append(np.hypot(u - x0 - k * (x1 - x0), v - y0 - k * (y1 - y0)))
    for x0, ph in ((-0.7, 0.0), (-0.25, 2.1), (0.2, 4.2)):
        wave = u - x0 - 0.12 * np.sin(6 * v + ph - 3 * t)
        lines.append(np.where((v > 4.25) & (v < 5.2), np.abs(wave), 9))
    dist = np.min(lines, axis=0)
    light = tube(gas, on)
    halo = (see * 0.9 * np.exp(-dist / 0.5))[..., None] * light
    hit(g, dist < 0.10, d - 0.01, C(70, 50, 50) + 0.55 * light + on * 0.4
        * C(255, 240, 230))
    return halo


def person(g, rx, ry, cam, t):
    """somebody ahead with a folded umbrella, and a white cat"""
    z = S["end"] + 5.5 + 0.45 * max(T_STOP[1] - t, 0)
    d = z - cam[2]
    x, y = cam[0] + rx * d - 0.35, cam[1] + ry * d
    go = np.sin(np.pi * t / 0.55) * (t < T_STOP[1])
    coat, dark = C(248, 196, 62), C(34, 24, 52)

    def part(m, c, k=0.0):
        hit(g, m & (y > 0), d - k, c)
    for s in (-1, 1):
        leg = np.abs(x - 0.10 * s - 0.05 * s * go * (0.8 - y)) < 0.085
        part(leg & (y < 0.8), dark)
        part(leg & (y < 0.26), C(70, 220, 226), 0.01)
    wide = 0.17 + 0.20 * np.clip(1.45 - y, 0, 1)
    part((np.abs(x) < wide + 0.04) & (y > 0.56) & (y < 1.49), dark)
    part((np.abs(x) < wide) & (y > 0.6) & (y < 1.45), coat, 0.01)
    part(np.hypot(x, y - 1.58) < 0.185, dark, 0.02)          # dark hair
    part((np.abs(x - 0.30 - 0.1 * (1.1 - y)) < 0.03) & (y > 0.2)
         & (y < 1.1), C(255, 96, 124), 0.03)                 # the umbrella
    e, f = x + 0.72, y                                       # the cat
    tail = np.abs(e + 0.24 + 0.05 * np.sin(3 * t + 6 * f)) < 0.035
    body = (np.hypot(e / 0.17, (f - 0.22) / 0.24) < 1) | (
        np.hypot(e - 0.06, f - 0.50) < 0.125) | (tail & (f < 0.5)) | (
        (np.abs(np.abs(e - 0.06) - 0.075) < 0.045 - 0.4 * (f - 0.58))
        & (f > 0.56) & (f < 0.70))
    part(body, C(232, 232, 244), 0.05)


def steam(img, zb, rx, ry, cam, t, glow):
    """steam from a vent drifts up and takes the colour of the signs"""
    x0, z0 = VENT
    d = z0 - cam[2]
    if d < NEAR:
        return
    x, y = cam[0] + rx * d - x0, cam[1] + ry * d
    spread = 0.25 + 0.3 * np.clip(y, 0, 3)
    puff = noise(x * 2.2 + 0.3 * t, y * 1.6 - 0.9 * t)
    a = np.exp(-(x / spread) ** 2) * smooth(y / 0.3) * (
        1 - smooth((y - 2.2) / 1.6)) * smooth((puff - 0.25) / 0.4)
    tint = C(150, 140, 170) + 0.4 * (tube("green", glow[3])
                                     + tube("argon", glow[1]))
    a = a * (zb > d) * (0.2 + 0.1 * (glow[1] + glow[3]))
    img += (tint - img) * a[..., None]


def world(rx, ry, cam, t, glow):
    """one ray per letter: the far city, the walls, the neon, a person"""
    g = far_city(rx, ry, t), np.full(rx.shape, 60.0)
    walls(g, rx, ry, cam, t, glow)
    person(g, rx, ry, cam, t)
    halo = signs(g, rx, ry, cam, t, glow[:-1])
    halo = halo + bowl(g, rx, ry, cam, t, glow[-1])
    mist = (1 - np.exp(-np.maximum(g[1] - 6, 0) / 30))[..., None]
    img = g[0] + (C(40, 30, 70) - g[0]) * 0.6 * mist
    steam(img, g[1], rx, ry, cam, t, glow)
    return img + halo * 0.6, g[1]


def ripples(x, z, t):
    """drops still fall from the awnings: each one rings a puddle"""
    out = 0.0
    for k, (x0, z0, every) in enumerate(DRIPS):
        age = (t + 0.7 * k) % every
        r = np.hypot(x - x0, z - z0)
        out = out + np.exp(-2.5 * age) * np.sin(40 * (r - 0.6 * age)) * (
            np.exp(-((r - 0.6 * age) / 0.12) ** 2))
    return out


def wet_road(t, cam, glow):
    """a still puddle is a mirror: the alley again, upside down"""
    down = np.maximum(-S["RY"], 1e-3)
    d = cam[1] / down
    x, z = cam[0] + S["RX"] * d, cam[2] + d
    shake = 0.012 * ripples(x, z, t)
    below = (cam[0], -cam[1], cam[2])
    img, _ = world(S["RX"] * (1 + shake), down * (1 + shake), below,
                   t, glow)
    pool = smooth((noise(x * 0.7 + 11, z * 0.4 + 3) - 0.30) / 0.12)
    road = C(30, 26, 44) * (0.7 + 0.6 * noise(x * 4, z * 4))[..., None]
    share = 0.36 + 0.6 * pool
    img = road + (img - road) * share[..., None]
    edge = np.abs(pool - 0.5) < 0.14
    return img + 14 * edge[..., None], d


def frame(t):
    cam, glow = camera(t), lit(t)
    img, far = world(S["RX"], S["RY"], cam, t, glow)
    road, d = wet_road(t, cam, glow)
    on = (S["RY"] < -0.004) & (d < far)
    img[on] = road[on]
    img = np.clip(img, 0, 255)
    if t > T_FACT - 0.5:
        typed_fact(img, t)
    gases = [s[4] for s in SIGNS] + [BOWL[1]]
    neon = sum(a > 0.5 and q == "neon" for a, q in zip(glow, gases))
    rest = sum(a > 0.5 and q != "neon" for a, q in zip(glow, gases))
    hud = [f"signs {neon + rest}/{len(gases)}", f"neon {neon}",
           f"argon {rest}", f"steps {int(walked(t) / (WALK * STEP))}"]
    return (*letters(img, t), hud)
