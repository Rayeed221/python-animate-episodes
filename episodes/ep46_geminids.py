"""ep 46 - meteors over a snowy camp. Geminids come from an asteroid."""
import numpy as np

# A camp on a snowy hill under the Geminid meteor shower. Every December
# Earth crosses the dust trail of asteroid 3200 Phaethon, and each grain
# burns up as a meteor about 100 km above us. All the trails point back to
# one spot in the sky, the radiant, in the constellation Gemini.
TITLE = "Why the Geminids come from an asteroid"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (150, 215, 255)      # meteor blue
GLOW = 0.45                   # night scene: more bloom
MUSIC = {"seed": 557, "mode": "space"}

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
WARM = np.array([255, 168, 80])
T_LAMP = 1.0                  # the lantern in the tent switches on
T_NIGHT = (0.0, 11.0)         # blue hour turns into deep night
T_PEAK = (11.0, 16.5)         # the shower peaks
T_FIREBALL = 13.2             # one big, slow, green fireball
RADIANT = (74.0, 11.0)        # every meteor flies away from this point
PER_HOUR = 120                # Geminid peak rate under a dark sky
T_IN = {"fire": (2.2, 0.8), "camper": (4.0, 1.0)}
CAMPER = (36.5, 92.0)         # someone sits by the fire, looking up
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "smooth"), (0.6, "sky"), (1.0, "tent"), (1.2, "flight"),
         (2.2, "fire"), (2.8, "smoke"), (4.0, "camper"), (6.0, "milky_way"),
         (8.0, "sparkle"), (11.0, "radiant"), (13.2, "fireball"),
         (15.0, "breath"), (21.5, "frame")]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def put(img, lum, mask, col, l):
    img[mask] = col
    lum[mask] = l


def hill_y(x):
    return 80 + 0.0022 * (x - 38) ** 2 + 0.8 * np.sin(x / 5)


def dots(img, lum, xs, ys, col, l):
    """paint single cells at scene points, keeping the brighter one"""
    j = (np.asarray(xs) * S["cols"] / W).astype(int)
    i = (np.asarray(ys) * S["rows"] / H).astype(int)
    ok = (i >= 0) & (i < S["rows"]) & (j >= 0) & (j < S["cols"])
    col = np.broadcast_to(col, (len(ok), 3))[ok]
    i, j = i[ok], j[ok]
    img[i, j] = np.maximum(img[i, j], col)
    lum[i, j] = np.maximum(lum[i, j], np.broadcast_to(l, ok.shape)[ok])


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


def night(t):
    return smooth((t - T_NIGHT[0]) / (T_NIGHT[1] - T_NIGHT[0]))


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    X, Y = (j + 0.5) * W / cols, (i + 0.5) * H / rows
    rng = np.random.default_rng(557)
    S.update(cols=cols, rows=rows, X=X, Y=Y, hill=hill_y(X))
    S["ridge"] = 61 - 6 * np.sin(X / 11 + 0.8) - 4 * np.sin(X / 4.7 + 2) \
        - 1.5 * np.sin(X / 1.9)
    # the milky way: a soft band from the lower left to the upper right
    d = (Y - (66 - 0.62 * X)) / 1.18
    cloud = 0.6 + 0.25 * np.sin(X / 3.1 + Y / 5.3) \
        + 0.15 * np.sin(X / 7.7 - Y / 2.9)
    lane = np.exp(-((d - 1.5) / 1.5) ** 2) * (0.6 + 0.4 * np.sin(X / 5))
    S["band"] = np.clip(np.exp(-(d / 8) ** 2) * cloud - 0.55 * lane, 0, 1)
    n = 360
    S["stars"] = (rng.uniform(0, W, n), rng.uniform(0, 72, n),
                  rng.uniform(0, 6.3, n), rng.uniform(0.15, 1, n))
    # meteors: start time, angle, start distance, length, seconds
    t0 = np.concatenate([[1.0, 4.4, 6.8, 8.9, 10.1, T_FIREBALL],
                         rng.uniform(*T_PEAK, 90),
                         rng.uniform(16.5, 23.0, 48)])
    m = len(t0)
    ang = np.radians(rng.uniform(30, 200, m))
    d0, ln = rng.uniform(4, 38, m), rng.uniform(10, 26, m)
    dur = rng.uniform(0.35, 0.75, m)
    ang[0], d0[0], ln[0], dur[0] = np.radians(150), 8.0, 44.0, 1.0
    ang[5], d0[5], ln[5], dur[5] = np.radians(128), 6.0, 52.0, 1.6
    S["met"] = (t0, ang, d0, ln, dur)
    # glints: snow crystals on the hill that catch the light
    gx = rng.uniform(0, W, 140)
    gy = hill_y(gx) + rng.uniform(1.5, 24, 140)
    S["glint"] = (gx, gy, rng.uniform(0, 6.3, 140), rng.uniform(1.5, 4, 140))
    S["puff"] = rng.uniform(0, 1, 10)
    S["smoke"] = (rng.uniform(0, 1, 36), rng.uniform(0.6, 1.4, 36))


def sky(img, lum, t):
    n, X, Y = night(t), S["X"], S["Y"]
    y = np.clip(Y / 72, 0, 1)[..., None]
    dusk = C(38, 62, 135) * (1 - y) + C(110, 118, 175) * y
    ember = np.exp(-np.hypot(X - 10, (Y - 66) * 2.2) / 22)[..., None]
    dusk = dusk + ember * C(150, 75, 45)          # the last of the sunset
    deep = C(9, 12, 36) * (1 - y) + C(30, 38, 86) * y
    img[:] = dusk * (1 - n) + deep * n
    lum[:] = 0.3


def milky_way(img, lum, t):
    b = S["band"] * night(t)
    img += b[..., None] * C(80, 70, 120)
    lum += b * 0.35


def stars(img, lum, t):
    sx, sy, ph, br = S["stars"]
    vis = br > 0.95 - 0.8 * night(t)       # faint stars come out later
    b = br[vis] * (0.55 + 0.45 * np.sin(t * 2.3 + ph[vis]) ** 2)
    dots(img, lum, sx[vis], sy[vis], C(235, 240, 255) * b[:, None], b)
    X, Y = S["X"], S["Y"]
    for x, y, col in ((71.0, 7.5, C(215, 232, 255)),      # the twins of
                      (77.5, 10.0, C(255, 214, 160))):    # Gemini
        put(img, lum, np.hypot(X - x, Y - y) < 0.9, col, 1.0)
    return int(vis.sum())


def flight(k, t):
    """meteor k flies straight away from the radiant, then burns out"""
    t0, ang, d0, ln, dur = S["met"]
    p = np.clip((t - t0[k]) / dur[k], 0, 1)
    head = d0[k] + ln[k] * p          # distance from the radiant
    tail = head - 0.9 * ln[k] * p     # the glowing trail behind it
    way = np.array([np.cos(ang[k]), np.sin(ang[k])])
    return head, tail, way            # the same way out, every meteor


def meteors(img, lum, t):
    """draw every meteor in flight as a thin streak with a bright head"""
    t0, ang, d0, ln, dur = S["met"]
    u = (t - t0) / dur
    X, Y = S["X"] - RADIANT[0], S["Y"] - RADIANT[1]
    for k in np.nonzero((u > 0) & (u < 1.7))[0]:
        head, tail, (c, s) = flight(k, t)
        big = k == 5
        a = X * c + Y * s                         # along the flight line
        b = np.abs(Y * c - X * s)                 # across it
        w = 2.2 if big else 1.2
        q = np.clip((a - tail) / (head - tail + 1e-6), 0, 1)
        on = (a > tail) & (a < head + 0.6) & (b < w)
        fade = 1 - smooth((u[k] - 0.9) / 0.8)     # burns out
        f = q ** 1.5 * np.clip(1.3 - b / w, 0, 1) * fade
        g = f[on][:, None]
        far = C(60, 255, 150) if big else C(110, 175, 255)
        col = far * (1 - g) + C(255, 255, 250) * g
        img[on] = np.maximum(img[on], col * np.minimum(1, 0.35 + 1.4 * g))
        lum[on] = np.maximum(lum[on], f[on])
        tip = (np.hypot(a - head, b) < w * 0.8) & (u[k] < 1.05)
        put(img, lum, tip, C(255, 255, 245), 1.0)  # the burning grain
    return int((t0 <= t).sum())


def fireball(t):
    """how bright the big fireball lights the snow, 0..1"""
    return np.exp(-((t - T_FIREBALL - 0.7) / 0.55) ** 2)


def radiant(img, lum, t):
    """a faint glow where the trails meet, strongest at the peak"""
    peak = smooth((t - T_PEAK[0]) / 1.5) * (1 - smooth((t - 19) / 3))
    r = np.hypot(S["X"] - RADIANT[0], S["Y"] - RADIANT[1])
    a = (0.25 + 0.5 * peak) * night(t) * np.exp(-(r / 3.2) ** 2)
    img += a[..., None] * C(90, 140, 210)
    lum += a * 0.4


def rate(t):
    """meteors an hour we would count right now"""
    peak = smooth((t - T_PEAK[0]) / 1.5) * (1 - smooth((t - T_PEAK[1]) / 2))
    return int(PER_HOUR * (0.35 + 0.65 * peak) * night(t))


def mountains(img, lum, t):
    n, Y, R = night(t), S["Y"], S["ridge"]
    rock = C(62, 78, 118) * (1 - n) + C(26, 32, 62) * n
    snow = C(175, 190, 220) * (1 - n) + C(84, 98, 140) * n
    m = Y > R
    put(img, lum, m, rock, 0.35)
    put(img, lum, m & (Y < R + 1 + np.clip(58 - R, 0, 9) * 0.6), snow, 0.6)


def hill(img, lum, t):
    n, X, Y = night(t), S["X"], S["Y"]
    g = Y > S["hill"]
    snow = C(195, 210, 238) * (1 - n) + C(72, 90, 138) * n
    drift = 0.9 + 0.1 * np.sin(Y * 1.7 + np.sin(X / 6) * 3)
    img[g] = snow * drift[g][:, None]
    lum[g] = 0.5


def pines(img, lum, t):
    n, X, Y = night(t), S["X"], S["Y"]
    green = C(28, 66, 54) * (1 - n) + C(14, 34, 36) * n
    frost = C(160, 180, 215) * (1 - 0.45 * n)
    for cx, top, s in ((8.0, 57.0, 1.0), (18.0, 66.0, 0.8),
                       (85.0, 69.0, 0.7)):
        k = (Y - top) / (hill_y(cx) + 1 - top)
        tier = (k * 5 * s) % 1                        # stacked branches
        tree = (k > 0) & (k < 1) & \
            (np.abs(X - cx) < k * 9 * s * (0.7 + 0.3 * tier))
        put(img, lum, tree, green, 0.35)
        put(img, lum, tree & (tier < 0.22), frost, 0.55)


def lighting(img, lum, t):
    """warm pools on the snow from the tent and the fire"""
    X, Y = S["X"], S["Y"]
    on = smooth((t - T_LAMP) / 0.35)
    lit = smooth((t - T_IN["fire"][0]) / 0.8)
    pool = on * np.exp(-np.hypot(X - 63, (Y - 89) * 2.4) / 11) \
        + lit * 0.9 * np.exp(-np.hypot(X - 44, (Y - 94) * 2.4) / 9)
    a = (np.clip(pool, 0, 1) * 0.75 * (Y > S["hill"]))[..., None]
    img[:] = img * (1 - a) + WARM * 0.85 * a
    flash = fireball(t) * (Y > S["hill"])[..., None]
    img[:] = img * (1 + 0.3 * flash) + C(10, 45, 30) * flash   # green flash


def tent(img, lum, t):
    """the focal subject: an A-frame tent, lit from inside"""
    X, Y = S["X"], S["Y"]
    on = smooth((t - T_LAMP) / 0.35) * (0.93 + 0.07 * np.sin(t * 13))
    cx, top, base, hw = 63.0, 70.0, 89.0, 13.0
    k = (Y - top) / (base - top)
    edge = (k > -0.08) & (k < 1.03) & (np.abs(X - cx) < k * hw + 1.4)
    put(img, lum, edge, C(24, 18, 26), 0.2)              # dark outline
    body = (k > 0) & (k < 1) & (np.abs(X - cx) < k * hw)
    mid = 1 - np.abs(X - cx) / (k * hw + 1e-6)           # brighter centre
    cloth = C(120, 62, 40) + on * (C(255, 140, 60) - C(120, 62, 40))
    img[body] = cloth * (0.55 + 0.45 * mid[body])[:, None]
    lum[body] = 0.6
    put(img, lum, body & (k < 0.42) & (np.abs(X - cx) < 0.5),
        C(110, 50, 32), 0.4)                             # the ridge seam
    door = body & (np.abs(X - cx) < (k - 0.42) * hw * 0.5)
    put(img, lum, door, C(70, 45, 40) + on * C(185, 175, 110), 0.9)


def fire(img, lum, t):
    X, Y = S["X"], S["Y"]
    fx, fy = 44.0, 93.0
    put(img, lum, (np.abs(Y - fy - 0.6) < 0.8) & (np.abs(X - fx) < 4.5),
        C(80, 45, 30), 0.4)                              # two logs
    fl = 0.85 + 0.15 * np.sin(t * 11) * np.sin(t * 6.3 + 1)
    for r, h, col in ((3.2, 7.0, C(225, 70, 30)), (2.2, 5.0, C(255, 150, 40)),
                      (1.1, 2.8, C(255, 235, 160))):
        s = (fy - Y) / (h * fl)
        wob = 0.5 * s * np.sin(t * 7 + Y * 0.9)
        flame = (s > 0) & (s < 1) & \
            (np.abs(X - fx - wob) < r * np.abs(1 - s) ** 0.7)
        put(img, lum, flame, col, 1.0)
    return fl


def smoke(img, lum, t):
    """smoke rises from the fire and leans away with the breeze"""
    ph, sp = S["smoke"]
    on = smooth((t - 2.6) / 1.5)
    age = (t * sp * 0.25 + ph) % 1                 # 0 = new, 1 = gone
    xs = 44 - age * 8 + np.sin(age * 9 + ph * 6) * 1.2
    ys = 87 - age * 26
    b = on * (1 - age) * 0.5
    dots(img, lum, xs, ys, C(150, 150, 175) * b[:, None] + 20, b)


def sparkle(img, lum, t):
    """snow crystals glint as the light catches them"""
    gx, gy, ph, f = S["glint"]
    on = smooth((t - 3) / 4) + fireball(t)
    b = np.clip(on * np.sin(t * f + ph) ** 16, 0, 1)
    keep = b > 0.05
    dots(img, lum, gx[keep], gy[keep],
         C(235, 245, 255) * b[keep][:, None], b[keep])


def camper(img, lum, t):
    """a person on a log by the fire, head tipped back to the sky"""
    X, Y = S["X"], S["Y"]
    cx, cy = CAMPER
    bob = 0.15 * np.sin(2 * np.pi * t / 3.4)          # slow breathing
    put(img, lum, (np.abs(Y - cy - 0.6) < 0.7) & (np.abs(X - cx) < 4),
        C(70, 40, 28), 0.4)                           # the log
    k = (Y - (cy - 5.5 + bob)) / 5.5                  # 0 shoulders, 1 seat
    coat = (k > 0) & (k < 1) & (np.abs(X - cx) < 1.6 + 1.4 * k)
    put(img, lum, coat, C(46, 70, 120), 0.45)
    rim = coat & (X > cx + 0.4 + 1.4 * k)             # the fire side
    put(img, lum, rim, C(255, 150, 70), 0.8)
    hx, hy = cx + 0.3, cy - 7.0 + bob
    put(img, lum, (Y - cy + 5.8 - bob) ** 2 + (X - cx) ** 2 / 4 < 0.5,
        C(200, 40, 50), 0.6)                          # red scarf
    put(img, lum, np.hypot(X - hx, Y - hy) < 1.4, C(40, 30, 34), 0.3)
    put(img, lum, np.hypot(X - hx, Y - hy + 0.9) < 1.1,
        C(230, 120, 40), 0.7)                         # wool hat
    put(img, lum, np.hypot(X - hx - 0.9, Y - hy - 0.2) < 0.6,
        C(240, 180, 140), 0.8)                        # warm cheek


def breath(img, lum, t):
    """each breath makes a little cloud that rises and fades"""
    on = smooth((t - T_IN["camper"][0] - 1) / 1)
    cx, cy = CAMPER
    for p in S["puff"]:
        age = (t / 3.4 + p) % 1
        x = cx + 1.8 + age * 3 + 0.4 * np.sin(age * 7)
        y = cy - 7.4 + 0.15 * np.sin(2 * np.pi * t / 3.4) - age * 4
        b = on * (1 - age) * 0.55 * smooth(age / 0.1)
        dots(img, lum, [x], [y], C(205, 215, 240) * b, b)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    milky_way(img, lum, t)
    radiant(img, lum, t)
    n_stars = stars(img, lum, t)
    n_met = meteors(img, lum, t)
    mountains(img, lum, t)
    hill(img, lum, t)
    pines(img, lum, t)
    lighting(img, lum, t)
    sparkle(img, lum, t)
    tent(img, lum, t)
    fl = typed_in(img, lum, t, "fire", fire)
    typed_in(img, lum, t, "camper", camper)
    smoke(img, lum, t)
    breath(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.35 + 0.65 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    hud = [f"meteors {n_met}", f"rate {rate(t)}/h", f"stars {n_stars}",
           f"fire {fl:.2f}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
