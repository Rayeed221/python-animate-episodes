"""ep 53 - a dream walk home through bamboo. Bamboo is a grass."""
import numpy as np

# A winter dream, through your own eyes: a moonlit bamboo grove, a bamboo
# bridge, the fog lifts, sky lanterns rise, and you stop at grandmother's
# door. Every point is projected from where your eyes are at time t.
TITLE = "a winter dream of walking home"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 196, 120)      # status dot and time stamp
GLOW = 0.55                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 769, "mode": "space"}    # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)

# your eyes (metres): x right, y up, z straight ahead
EYE_H = 1.6                   # eyes above the path
WALK = 1.5                    # walking speed, m/s
STEP = 0.9                    # one step every 0.9 s
BOB = 0.035                   # the head bobs this much each step
FOCAL = 640.0                 # focal length in pixels: about 80 deg wide
NEAR = 0.25                   # nothing closer than this is drawn
CELL = (9.0, 12.0)            # one letter is 9 x 12 pixels
HORIZON = 44                  # screen row where the ground meets the sky

# beats (seconds)
T_SLOW = 17.0                 # you start to slow down
T_STOP = 21.5                 # you stand at the door
T_LOOK_L = 6.8                # you glance left into the bamboo
T_LOOK_R = 10.4               # ... and right, at the first lanterns
T_LANTERNS = 8.5              # the first sky lantern lifts off
T_CLEAR = (12.6, 15.0)        # the fog lifts, the stars come out
T_DOOR = 19.0                 # the door swings open
T_FACT = 19.6                 # the fact is typed in

# the world (metres along the path)
GROVE = (1.0, 17.0)           # bamboo on both sides
BRIDGE = (17.6, 22.4)         # the bamboo bridge (sanko)
CANAL = (18.0, 22.0)          # water under it
ARCH = 0.45                   # how high the bridge arches
HOUSE_Z = 34.5                # the front wall of grandmother's house
FOG = (0.115, 0.032)          # fog density before and after it lifts
N_STALKS = 110
N_MOTES = 150
N_LANTERNS = 16

FOG_COL = np.array([66.0, 56.0, 132.0])   # violet night fog
WARM = np.array([255.0, 182.0, 96.0])     # oil lamp light
FACT = [(7, "BAMBOO IS"), (14, "A GRASS")]
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "camera"), (0.6, "ground"), (1.5, "motes"),
         (3.0, "bamboo"), (5.0, "canopy"), (7.0, "falling_leaves"),
         (8.5, "lanterns"), (12.3, "bridge"), (13.2, "stars"),
         (14.4, "reflections"), (15.6, "fence"), (16.4, "house"),
         (17.5, "windows"),
         (19.0, "door"), (19.6, "typed_fact"), (22.0, "frame")]

# 5 x 5 letters for the typed fact (# = ink)
FONT = {"A": ".###. #...# ##### #...# #...#",
        "B": "####. #...# ####. #...# ####.",
        "G": ".#### #.... #..## #...# .###.",
        "I": "##### ..#.. ..#.. ..#.. #####",
        "M": "#...# ##.## #.#.# #...# #...#",
        "O": ".###. #...# #...# #...# .###.",
        "R": "####. #...# ####. #..#. #...#",
        "S": ".#### #.... .###. ....# ####.",
        " ": "..... ..... ..... ..... ....."}


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def bump(t, mid, width):        # a glance there and back
    return np.sin(np.pi * np.clip((t - mid) / width + 0.5, 0, 1)) ** 2


def path_x(z):
    """the path wanders a little in the grove, then runs straight home"""
    return 0.6 * np.sin(0.28 * z) * (1 - smooth((z - 11.0) / 5.0))


def bridge_y(z):
    """height of the bridge deck above the water line"""
    k = np.clip((z - BRIDGE[0]) / (BRIDGE[1] - BRIDGE[0]), 0, 1)
    return ARCH * np.sin(np.pi * k)


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    rng = np.random.default_rng(769)
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows, U=(j + 0.5) * CELL[0],
             V=(i + 0.5) * CELL[1], CX=cols * CELL[0] / 2,
             HZ=HORIZON * CELL[1])
    # how far you have walked at each moment (speed, added up)
    ts = np.linspace(0, DURATION, 2401)
    v = WALK * smooth(ts / 1.2) * (1 - smooth((ts - T_SLOW) /
                                              (T_STOP - T_SLOW)))
    S["ts"], S["v"] = ts, v
    S["z"] = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * 0.01)])
    # bamboo: where each stalk stands, how tall, how far it leans in
    n = N_STALKS
    side = np.where(np.arange(n) % 2, 1.0, -1.0)
    z0 = rng.uniform(*GROVE, n)
    S["stalk"] = dict(z=z0, side=side,
                      x=path_x(z0) + side * rng.uniform(0.95, 4.2, n),
                      h=rng.uniform(7, 11, n), lean=rng.uniform(0.6, 1.9, n),
                      w=rng.uniform(0.10, 0.16, n),
                      ph=rng.uniform(0, 6.3, n),
                      tint=rng.uniform(0.75, 1.15, n))
    # leaves: 40 per stalk, around its leaning top
    k = 40
    S["leaf"] = dict(s=np.repeat(np.arange(n), k),
                     a=rng.uniform(0.62, 1.0, n * k),
                     dx=rng.normal(0, 0.9, n * k),
                     dz=rng.normal(0, 0.8, n * k),
                     dy=rng.normal(0, 0.35, n * k),
                     tint=rng.uniform(0.55, 1.25, n * k))
    S["fall"] = (rng.uniform(-3, 3, 50), rng.uniform(0, 6, 50),
                 rng.uniform(0, 16, 50), rng.uniform(0, 6.3, 50))
    S["mote"] = (rng.uniform(-6, 6, N_MOTES), rng.uniform(0.2, 4.5, N_MOTES),
                 rng.uniform(0, 24, N_MOTES), rng.uniform(0, 6.3, N_MOTES))
    m = N_LANTERNS
    S["lantern"] = (rng.uniform(-20, 20, m), rng.uniform(10, 45, m),
                    T_LANTERNS + np.arange(m) * 0.42 + rng.uniform(0, 0.3, m),
                    rng.uniform(0, 6.3, m), rng.uniform(0.75, 1.1, m))
    S["star"] = (rng.uniform(-1.0, 1.0, 150), rng.uniform(0.06, 0.75, 150),
                 rng.uniform(0, 6.3, 150), rng.uniform(0.4, 1.0, 150))


def walked(t):
    return float(np.interp(t, S["ts"], S["z"]))


def speed(t):
    return float(np.interp(t, S["ts"], S["v"]))


def camera(t):
    """where your eyes are at time t, and where you are looking"""
    z = walked(t)
    moving = speed(t) / WALK
    step = np.abs(np.sin(np.pi * t / STEP)) - 0.64
    x = path_x(z) + 0.025 * moving * np.sin(np.pi * t / STEP)
    y = EYE_H + bridge_y(z) + BOB * moving * step
    yaw = (-0.24 * bump(t, T_LOOK_L, 2.6) + 0.22 * bump(t, T_LOOK_R, 2.8)
           + 0.6 * (path_x(z + 2) - path_x(z)) / 2)
    return x, y, z, yaw


def to_eye(cam, x, y, z):
    """world -> eye space: right, up, ahead (the head turns by yaw)"""
    cx, cy, cz, yaw = cam
    dx, dz = x - cx, z - cz
    c, s = np.cos(yaw), np.sin(yaw)
    return dx * c - dz * s, y - cy, dx * s + dz * c


def to_screen(xr, yr, zr):
    """eye space -> screen pixels: things further away shrink as 1/z"""
    zs = np.maximum(zr, 1e-3)
    return S["CX"] + FOCAL * xr / zs, S["HZ"] - FOCAL * yr / zs


def cells(u0, u1, v0, v1, pad):
    """the block of letter cells around a pixel rectangle"""
    c0 = max(int((min(u0, u1) - pad) // CELL[0]), 0)
    c1 = min(int((max(u0, u1) + pad) // CELL[0]) + 1, S["cols"])
    r0 = max(int((min(v0, v1) - pad) // CELL[1]), 0)
    r1 = min(int((max(v0, v1) + pad) // CELL[1]) + 1, S["rows"])
    if c0 >= c1 or r0 >= r1:
        return None
    return slice(r0, r1), slice(c0, c1)


def paint(px, sl, m, depth, col, l):
    """ink cells that are nearer than what is already there"""
    img, lum, zb = px
    near = m & (depth < zb[sl])
    img[sl][near] = col
    lum[sl][near] = l
    zb[sl][near] = depth


def seg(px, cam, p0, p1, width, col, l):
    """a round pole from p0 to p1 (metres), clipped at your nose"""
    a = np.array(to_eye(cam, *p0), float)
    b = np.array(to_eye(cam, *p1), float)
    if a[2] < NEAR and b[2] < NEAR:
        return
    if a[2] < NEAR or b[2] < NEAR:
        k = (NEAR - a[2]) / (b[2] - a[2])
        cut = a + k * (b - a)
        a, b = (cut, b) if a[2] < NEAR else (a, cut)
    u0, v0 = to_screen(*a)
    u1, v1 = to_screen(*b)
    d = (a[2] + b[2]) / 2
    w = max(width * FOCAL / max(min(a[2], b[2]), NEAR) / 2, 3.0)
    sl = cells(u0, u1, v0, v1, w)
    if sl is None:
        return
    U, V = S["U"][sl] - u0, S["V"][sl] - v0
    du, dv = u1 - u0, v1 - v0
    k = np.clip((U * du + V * dv) / max(du * du + dv * dv, 1e-6), 0, 1)
    paint(px, sl, np.hypot(U - k * du, V - k * dv) < w, d, col, l)


def poly(px, cam, pts, col, l):
    """a flat convex shape given by its corners in the world"""
    e = np.array([to_eye(cam, *p) for p in pts], float)
    if (e[:, 2] < NEAR).any():
        return None
    u, v = to_screen(e[:, 0], e[:, 1], e[:, 2])
    sl = cells(u.min(), u.max(), v.min(), v.max(), 0)
    if sl is None:
        return None
    U, V = S["U"][sl], S["V"][sl]
    sign = []
    for k in range(len(u)):
        a, b = k, (k + 1) % len(u)
        sign.append((u[b] - u[a]) * (V - v[a]) - (v[b] - v[a]) * (U - u[a]))
    sign = np.array(sign)
    m = (sign >= 0).all(0) | (sign <= 0).all(0)
    paint(px, sl, m, e[:, 2].mean(), col, l)
    return sl, m


def dots(px, cam, x, y, z, size, col, l):
    """many small things at once: one cell each, or a disc when near"""
    xr, yr, zr = to_eye(cam, x, y, z)
    ok = zr > NEAR
    u, v = to_screen(xr[ok], yr[ok], zr[ok])
    dist, col, l = zr[ok], col[ok], l[ok]
    size = np.broadcast_to(size, zr.shape)[ok]
    r = size * FOCAL / dist / CELL[0]
    c = np.floor(u / CELL[0]).astype(int)
    q = np.floor(v / CELL[1]).astype(int)
    inside = (c >= 0) & (c < S["cols"]) & (q >= 0) & (q < S["rows"])
    order = np.argsort(-dist[inside])            # far first, near wins
    c, q = c[inside][order], q[inside][order]
    d, cl, ll = dist[inside][order], col[inside][order], l[inside][order]
    img, lum, zb = px
    near = d < zb[q, c]
    img[q[near], c[near]] = cl[near]
    lum[q[near], c[near]] = ll[near]
    zb[q[near], c[near]] = d[near]
    big = np.nonzero(r > 1.2)[0]
    big = big[np.argsort(-dist[big])][-60:]   # the nearest ones, as discs
    for k in big:
        uu, vv, rr = u[k], v[k], size[k] * FOCAL / dist[k]
        sl = cells(uu - rr, uu + rr, vv - rr, vv + rr, 0)
        if sl is not None:
            m = np.hypot(S["U"][sl] - uu, S["V"][sl] - vv) < rr
            paint(px, sl, m, dist[k], col[k], l[k])


def clear(t):                   # 0 in the fog, 1 once it lifts
    return smooth((t - T_CLEAR[0]) / (T_CLEAR[1] - T_CLEAR[0]))


def sky(px, cam, t):
    img, lum, zb = px
    y = np.clip(S["V"] / S["HZ"], 0, 1)[..., None]
    img[:] = C(14, 10, 44) * (1 - y) + C(84, 58, 132) * y
    lum[:] = 0.25
    zb[:] = np.inf
    # the moon is so far away that only turning your head moves it
    u = S["CX"] + FOCAL * np.tan(-0.42 - cam[3])
    v = S["HZ"] - FOCAL * 0.52
    r = np.hypot(S["U"] - u, (S["V"] - v))
    img[r < 26] = C(236, 232, 214)
    lum[r < 26] = 1.0


def ground(px, cam, t):
    """every cell below the horizon looks down at a point on the ground"""
    img, lum, zb = px
    below = S["V"] > S["HZ"] + 2
    dv = np.where(below, S["V"] - S["HZ"], 1.0)
    zr = FOCAL * cam[1] / dv
    xr = (S["U"] - S["CX"]) * zr / FOCAL
    c, s = np.cos(cam[3]), np.sin(cam[3])
    gx = cam[0] + xr * c + zr * s
    gz = cam[2] - xr * s + zr * c
    fade = np.exp(-zr / 7)                   # far texture fades, no shimmer
    grain = np.sin(gx * 3.1 + gz * 1.7) * np.sin(gx * 1.3 - gz * 2.9)
    off = np.abs(gx - path_x(gz))
    tuft = (np.sin(gx * 7.3) * np.sin(gz * 6.1) > 0.45) * fade
    col = C(30, 62, 66) * (1 + 0.35 * grain * fade + 0.6 * tuft)[..., None]
    lit = smooth((0.55 - off) / 0.25)[..., None]
    rut = 1 - 0.25 * np.exp(-((off - 0.3) / 0.08) ** 2) * fade
    dust = C(120, 104, 140) * (rut + 0.15 * grain * fade)[..., None]
    col = col * (1 - lit) + dust * lit
    yard = smooth((gz - CANAL[1] - 0.8) / 1.2)[..., None]
    sweep = 1 + 0.12 * np.sin(np.hypot(gx, gz - HOUSE_Z) * 5) * fade
    col = col * (1 - yard) + C(76, 60, 74) * sweep[..., None] * yard
    water = below & (gz > CANAL[0]) & (gz < CANAL[1])
    ripple = 0.5 + 0.5 * np.sin(gz * 9 - t * 2.2 + np.sin(gx * 1.7))
    wcol = C(22, 30, 78) + C(30, 30, 60) * (ripple * fade)[..., None]
    col = np.where(water[..., None], wcol, col)
    # warm light from the house pools on the yard
    glow = np.exp(-np.hypot(gx, gz - HOUSE_Z) / 2.4) * (0.35 + door(t))
    col = col + WARM * 0.45 * glow[..., None]
    img[below] = col[below]
    lum[below] = 0.45
    zb[below] = zr[below]
    return water


def door(t):
    """how far the door has swung open, 0..1"""
    return smooth((t - T_DOOR) / 1.4)


def bamboo(px, cam, t):
    """each stalk is a pole that bends in over the path, in 6 pieces"""
    st = S["stalk"]
    near = (st["z"] - cam[2] > 0.4) & (st["z"] - cam[2] < 40)
    for k in np.nonzero(near)[0][np.argsort(-st["z"][near])]:
        h, lean, sd = st["h"][k], st["lean"][k], st["side"][k]
        sway = 0.25 * np.sin(0.9 * t + st["ph"][k])
        green = C(104, 148, 84) * st["tint"][k]
        y = np.linspace(0, h, 7)
        x = st["x"][k] - sd * (lean + sway) * (y / h) ** 2
        for i in range(6):
            shade = 1.08 if i % 2 else 0.9         # the joints (nodes)
            seg(px, cam, (x[i], y[i], st["z"][k]),
                (x[i + 1], y[i + 1], st["z"][k]), st["w"][k],
                green * shade, 0.6)


def canopy(px, cam, t):
    """leaves bunch at the leaning tops and close the sky overhead"""
    st, lf = S["stalk"], S["leaf"]
    s = lf["s"]
    h = st["h"][s] * lf["a"]
    sway = 0.25 * np.sin(0.9 * t + st["ph"][s])
    bend = (st["lean"][s] + sway) * (h / st["h"][s]) ** 2
    x = st["x"][s] - st["side"][s] * bend + lf["dx"]
    z = st["z"][s] + lf["dz"]
    col = C(40, 96, 78)[None] * lf["tint"][:, None]
    col[lf["tint"] > 1.1] = C(150, 170, 120)    # moonlit edges
    dots(px, cam, x, h + lf["dy"], z, 0.34, col,
         np.full(len(s), 0.5))


def falling_leaves(px, cam, t):
    """dry leaves drift down through the grove, swinging side to side"""
    x0, y0, z0, ph = S["fall"]
    z = cam[2] + 1 + (z0 - cam[2]) % 16
    y = (y0 - 0.45 * t) % 6
    x = path_x(z) + x0 + 0.5 * np.sin(1.7 * t + ph)
    keep = z < GROVE[1]
    col = np.tile(C(214, 170, 92), (len(x), 1))
    dots(px, cam, x[keep], y[keep], z[keep], 0.07, col[keep],
         np.full(keep.sum(), 0.8))


def bridge(px, cam, t):
    """three bamboo poles for a deck, one rail to hold on to"""
    zz = np.linspace(BRIDGE[0], BRIDGE[1], 11)
    pole = C(186, 160, 104)
    for xo in (-0.22, 0.0, 0.22):
        for a, b in zip(zz[:-1], zz[1:]):
            seg(px, cam, (xo, bridge_y(a), a), (xo, bridge_y(b), b),
                0.08, pole * (0.9 + 0.2 * (xo == 0)), 0.6)
    for a, b in zip(zz[:-1], zz[1:]):
        seg(px, cam, (-0.75, bridge_y(a) + 0.95, a),
            (-0.75, bridge_y(b) + 0.95, b), 0.045, pole * 0.75, 0.6)
    for zp in zz[::2]:
        seg(px, cam, (-0.75, -0.6, zp), (-0.75, bridge_y(zp) + 0.95, zp),
            0.07, pole * 0.8, 0.6)
        seg(px, cam, (0.55, -0.6, zp), (0.55, bridge_y(zp), zp), 0.07,
            pole * 0.8, 0.6)


def house(px, cam, t):
    """grandmother's house: mud walls, a tin roof, bamboo posts"""
    z = HOUSE_Z
    poly(px, cam, [(-4.6, 0, z - 0.9), (4.6, 0, z - 0.9),
                   (4.6, 0.4, z - 0.9), (-4.6, 0.4, z - 0.9)],
         C(132, 92, 76), 0.5)
    poly(px, cam, [(-4.0, 0.4, z), (4.0, 0.4, z), (4.0, 2.6, z),
                   (-4.0, 2.6, z)], C(170, 132, 112), 0.5)
    roof = poly(px, cam, [(-4.8, 2.5, z - 1.0), (4.8, 2.5, z - 1.0),
                          (4.8, 4.4, z + 3.0), (-4.8, 4.4, z + 3.0)],
                C(132, 142, 176), 0.6)
    if roof is not None:                     # corrugated tin catches moon
        sl, m = roof
        img, lum, zb = px
        u = (S["U"][sl] - S["CX"]) / FOCAL * (z - cam[2])
        ridge = (np.sin(u * 25) > 0.3) & m
        img[sl][ridge] = C(196, 202, 228)
        lum[sl][ridge] = 0.8
    for xp in (-4.2, -1.3, 1.3, 4.2):
        seg(px, cam, (xp, 0.4, z - 0.8), (xp, 2.55, z - 0.8), 0.1,
            C(176, 150, 98), 0.6)
    # a clay water pot by the door and a haystack in the yard
    poly(px, cam, [(1.0, 0.0, z - 1.2), (1.5, 0.0, z - 1.2),
                   (1.6, 0.45, z - 1.2), (1.25, 0.65, z - 1.2),
                   (0.9, 0.45, z - 1.2)], C(196, 110, 70), 0.6)
    for k in range(7):
        a = np.pi * k / 6
        poly(px, cam, [(-6.8, 0, z - 2), (-6.8 + 1.5 * np.cos(a), 1.4 *
                        np.sin(a), z - 2), (-6.8 + 1.5 * np.cos(a + 0.6),
                        1.4 * np.sin(a + 0.6), z - 2)],
             C(176, 146, 72), 0.6)


def fence(px, cam, t):
    """a low bamboo fence lines the yard: posts stream past as you walk"""
    cane = C(168, 140, 90)
    for xs in (-1.7, 1.7):
        for zp in np.arange(23.4, HOUSE_Z - 1.5, 1.2):
            seg(px, cam, (xs, 0, zp), (xs, 1.0, zp), 0.06, cane, 0.6)
        zz = np.linspace(23.4, HOUSE_Z - 2.3, 10)   # short pieces taper
        for yr in (0.45, 0.9):
            for z0, z1 in zip(zz[:-1], zz[1:]):
                seg(px, cam, (xs, yr, z0), (xs, yr, z1), 0.04,
                    cane * 0.85, 0.5)


def banana(px, cam, t):
    """two banana plants by the house, their big leaves nodding"""
    for xb, ph in ((-5.6, 0.0), (5.4, 2.1)):
        z = HOUSE_Z - 1.6
        seg(px, cam, (xb, 0, z), (xb, 2.0, z), 0.22, C(96, 120, 70), 0.6)
        for k in range(5):
            a = -0.9 + 0.45 * k + 0.08 * np.sin(1.1 * t + ph + k)
            tip = (xb + 1.8 * np.sin(a), 2.0 + 1.2 * np.cos(a) - 0.6, z)
            mid = (xb + 0.9 * np.sin(a) - 0.25, 2.0 + 0.8 * np.cos(a), z)
            poly(px, cam, [(xb, 2.0, z), mid, tip,
                           (mid[0] + 0.5, mid[1] - 0.25, z)],
                 C(58, 118, 72) * (0.85 + 0.1 * k), 0.6)


def smoke(px, cam, t):
    """smoke from the kitchen fire rises and spreads"""
    k = np.arange(14)
    age = (t * 0.6 + k * 0.45) % 6.3
    x = 5.6 + 0.3 * age + 0.25 * np.sin(1.3 * t + k)
    y = 2.6 + 0.55 * age
    z = np.full(14, HOUSE_Z + 1.6)
    col = C(120, 112, 150)[None] * (1 - age / 8)[:, None]
    dots(px, cam, x, y, z, 0.18 + 0.06 * age, col, np.full(14, 0.35))


def fog_pass(px, t):
    """far things fade into the violet fog; the sky only when foggy"""
    img, lum, zb = px
    dens = FOG[0] + (FOG[1] - FOG[0]) * clear(t)
    f = np.where(np.isinf(zb), 0.35 + 0.6 * clear(t),
                 np.exp(-np.minimum(zb, 300) * dens))
    img[:] = img * f[..., None] + FOG_COL * (1 - f[..., None])
    return dens


def windows(px, cam, t):
    """oil lamps behind the bars: drawn after the fog, so they glow"""
    img, lum, zb = px
    flick = 0.88 + 0.12 * np.sin(13 * t) * np.sin(7.3 * t + 1)
    for x0 in (-3.0, 1.9):
        w = poly(px, cam, [(x0, 1.1, HOUSE_Z - 0.01),
                           (x0 + 1.1, 1.1, HOUSE_Z - 0.01),
                           (x0 + 1.1, 1.9, HOUSE_Z - 0.01),
                           (x0, 1.9, HOUSE_Z - 0.01)], WARM * flick, 1.0)
        for xb in np.linspace(x0 + 0.27, x0 + 0.83, 3):
            seg(px, cam, (xb, 1.1, HOUSE_Z - 0.02),
                (xb, 1.9, HOUSE_Z - 0.02), 0.05, C(60, 36, 30), 0.3)
        halo(img, cam, (x0 + 0.55, 1.5, HOUSE_Z), 1.2, 0.5 * flick)


def doorway(px, cam, t):
    """the door swings in and lamp light spills out"""
    img, lum, zb = px
    z = HOUSE_Z - 0.01
    poly(px, cam, [(-0.55, 0.4, z), (0.55, 0.4, z), (0.55, 2.2, z),
                   (-0.55, 2.2, z)], WARM * (0.5 + 0.5 * door(t)), 0.9)
    edge = -0.55 + 1.1 * (1 - 0.85 * door(t))   # the door swings in
    poly(px, cam, [(-0.55, 0.4, z - 0.02), (edge, 0.4, z - 0.02),
                   (edge, 2.2, z - 0.02), (-0.55, 2.2, z - 0.02)],
         C(104, 66, 46), 0.5)
    halo(img, cam, (0, 1.2, HOUSE_Z), 1.6, 0.45 * door(t))


def halo(img, cam, p, size, a):  # soft light added on top
    xr, yr, zr = to_eye(cam, *p)
    if zr < NEAR or a <= 0:
        return
    u, v = to_screen(xr, yr, zr)
    r = size * FOCAL / zr
    sl = cells(u - 2 * r, u + 2 * r, v - 2 * r, v + 2 * r, 0)
    if sl is not None:
        d2 = ((S["U"][sl] - u) ** 2 + (S["V"][sl] - v) ** 2) / (r * r)
        img[sl] += WARM * a * np.exp(-d2)[..., None]


def lanterns(px, cam, t, water):
    """paper sky lanterns: hot air inside is lighter, so they rise"""
    img, lum, zb = px
    x0, z0, t0, ph, kk = S["lantern"]
    age = np.maximum(t - t0, 0)
    up = age > 0
    x = x0 + 0.5 * np.sin(0.7 * t + ph)
    y = 3 + 0.8 * age + 0.05 * age ** 2
    z = HOUSE_Z + z0
    lit = smooth(age / 1.2) * kk
    for k in np.nonzero(up)[0]:
        for yy, a, m in ((y[k], 1.0, None), (-y[k], 0.35, water)):
            xr, yr, zr = to_eye(cam, x[k], yy, z[k])
            if zr < NEAR:
                continue
            u, v = to_screen(xr, yr, zr)
            r = max(0.32 * FOCAL / zr, 4.5)
            sl = cells(u - 3 * r, u + 3 * r, v - 3 * r, v + 3 * r, 0)
            if sl is None:
                continue
            d2 = ((S["U"][sl] - u) ** 2 + ((S["V"][sl] - v) * 0.8) ** 2)
            core = d2 < r * r
            glow = np.exp(-d2 / (2.6 * r) ** 2) * lit[k] * a
            if m is not None:                # reflections only on water
                core, glow = core & m[sl], glow * m[sl]
            elif yy > 0:
                core = core & (zr < zb[sl])
            img[sl] += C(255, 150, 60) * 0.7 * glow[..., None]
            img[sl][core] = C(255, 214, 140) * lit[k] * a
            lum[sl][core] = lit[k] * a
    return int(up.sum())


def stars(px, cam, t):
    """they were there all along; the fog was hiding them"""
    img, lum, zb = px
    az, el, ph, b = S["star"]
    rel = az - cam[3]
    u = S["CX"] + FOCAL * np.tan(rel)
    v = S["HZ"] - FOCAL * np.tan(el) / np.cos(rel)
    c = np.floor(u / CELL[0]).astype(int)
    r = np.floor(v / CELL[1]).astype(int)
    ok = (c >= 0) & (c < S["cols"]) & (r >= 0) & (r < S["rows"])
    c, r = c[ok], r[ok]
    sky_here = np.isinf(zb[r, c])
    tw = b[ok] * (0.55 + 0.45 * np.sin(2.3 * t + ph[ok]) ** 2) * clear(t)
    c, r, tw = c[sky_here], r[sky_here], tw[sky_here]
    img[r, c] = np.maximum(img[r, c], C(236, 236, 255) * tw[:, None])
    lum[r, c] = np.maximum(lum[r, c], tw)


def reflections(px, cam, t, water):
    """the canal mirrors the sky: moon and stars shimmer on the ripples"""
    img, lum, zb = px
    u = S["CX"] + FOCAL * np.tan(-0.42 - cam[3])
    v = S["HZ"] + FOCAL * 0.52 * 0.35        # seen low on the water
    wob = 10 * np.sin(S["V"] * 0.21 + t * 3)
    m = water & (np.abs(S["U"] + wob - u) < 22) & (np.abs(S["V"] - v) < 60)
    img[m] = img[m] * 0.4 + C(220, 214, 200) * 0.6 * (0.5 + 0.5 * clear(t))
    lum[m] = 0.8


def motes(px, cam, t):
    """dust in the moonlight: as you walk, each one streaks past you"""
    img, lum, _ = px
    x0, y0, z0, ph = S["mote"]
    past = camera(t - 0.14)
    z = cam[2] + 0.5 + (z0 - cam[2]) % 24
    x = cam[0] + x0 + 0.2 * np.sin(0.8 * t + ph)
    y = y0 + 0.15 * np.sin(0.6 * t + ph)
    now = to_eye(cam, x, y, z)
    then = to_eye(past, x, y, z)
    u0, v0 = to_screen(*now)
    u1, v1 = to_screen(*then)
    near = np.clip(1.6 - now[2] / 10, 0, 1)          # far ones are faint
    for k in np.nonzero((now[2] > NEAR) & (near > 0.05))[0]:
        sl = cells(u0[k], u1[k], v0[k], v1[k], 4)
        if sl is None:
            continue
        U, V = S["U"][sl] - u0[k], S["V"][sl] - v0[k]
        du, dv = u1[k] - u0[k], v1[k] - v0[k]
        q = np.clip((U * du + V * dv) / max(du * du + dv * dv, 1e-6), 0, 1)
        m = np.hypot(U - q * du, V - q * dv) < 4.5
        a = near[k] * (0.7 + 0.3 * np.sin(3 * t + ph[k]))
        img[sl][m] = np.maximum(img[sl][m], C(190, 206, 255) * a)
        lum[sl][m] = np.maximum(lum[sl][m], a)


def typed_fact(img, lum, t):
    """the one fact, typed in letter by letter, with a dark rim"""
    m = np.zeros((S["rows"], S["cols"]), bool)
    n = int((t - T_FACT) / 0.07)                  # letters typed so far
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
    img[m] = C(255, 236, 204)
    lum[m] = 1.0


def frame(t):
    rows, cols = S["rows"], S["cols"]
    img, lum = np.zeros((rows, cols, 3)), np.zeros((rows, cols))
    px = (img, lum, np.full((rows, cols), np.inf))
    cam = camera(t)
    sky(px, cam, t)
    water = ground(px, cam, t)
    house(px, cam, t)
    doorway(px, cam, t)
    banana(px, cam, t)
    fence(px, cam, t)
    smoke(px, cam, t)
    bridge(px, cam, t)
    bamboo(px, cam, t)
    canopy(px, cam, t)
    falling_leaves(px, cam, t)
    dens = fog_pass(px, t)
    reflections(px, cam, t, water)
    stars(px, cam, t)
    windows(px, cam, t)
    n = lanterns(px, cam, t, water)
    motes(px, cam, t)
    edge = np.hypot((S["U"] - S["CX"]) / S["CX"],
                    (S["V"] - S["V"].mean()) / S["V"].max())
    img *= (1 - 0.35 * smooth(edge - 0.55))[..., None]  # dreamy vignette
    if t > T_FACT:
        typed_fact(img, lum, t)
    luma = np.clip(img, 0, 255) @ np.array([0.30, 0.55, 0.15]) / 190
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.45 + 0.55 * smooth(t / 0.8)) * smooth((DURATION - t) / 0.8)
    hud = [f"walked {walked(t):4.1f} m", f"speed {speed(t):.1f} m/s",
           f"lanterns {n}/{N_LANTERNS}", f"seeing {3 / dens:2.0f} m"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
