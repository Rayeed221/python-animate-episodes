"""ep 39 - a snowman builds himself. Each ball grows as it rolls."""
import numpy as np

TITLE = "Snowman Builds Himself"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (120, 190, 255)      # status dot and time stamp
GLOW = 0.32                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 939, "mode": "space"}   # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the garden is 90 units wide
H = 106.0                     # height follows the screen (setup)
GROUND = 90.0                 # where the snow lawn is flat
MID = 46.0                    # where the snowman stands
R_BASE, R_MID, R_HEAD = 11.0, 8.0, 6.0   # final radius of each ball

# the beats: when each part arrives (seconds)
T_BASE = (1.0, 4.2)           # base ball rolls in from the left
T_MID = (4.2, 6.6)            # middle ball rolls in, then hops up
T_HEAD = (6.6, 8.4)           # head drops from the sky and bounces
T_FACE = (8.8, 11.6)          # eyes, carrot nose, coal smile
T_ARMS = (12.0, 13.6)         # two stick arms grow out
T_SCARF = (14.0, 15.8)        # the red scarf wraps round
T_HAT = (16.2, 17.4)          # a top hat falls on
T_LIGHTS = 18.0               # the house lights come on
T_WAVE = (19.0, 22.0)         # he waves
WARM = np.array([255, 190, 110])
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (1.0, "base_ball"), (4.2, "mid_ball"),
         (6.6, "head_ball"), (8.8, "face"), (12.0, "arms"),
         (14.0, "scarf"), (16.2, "hat"), (18.0, "house"),
         (20.0, "robin"), (21.5, "frame")]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = np.clip(x, 0.0, 1.0)
    return 1 - (1 - x) ** 3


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


def phase(t, span):
    return np.clip((t - span[0]) / (span[1] - span[0]), 0.0, 1.0)


# setup: snowflakes, stars, pines and the fence are placed once

def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(39)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    n = 140                                  # snowflakes
    S["flakes"] = (rng.uniform(0, W, n), rng.uniform(0, H, n),
                   rng.uniform(3.0, 7.0, n), rng.uniform(0, 6.3, n),
                   rng.random(n) < 0.25)     # near flakes are bigger
    S["stars"] = (rng.uniform(2, 88, 45), rng.uniform(2, 40, 45),
                  rng.uniform(0, 6.3, 45))
    S["pines"] = [(3, 56, 9), (12, 60, 7), (80, 54, 10), (88, 59, 7),
                  (70, 62, 6)]               # x, top, half width
    S["smoke"] = rng.uniform(0, 1, 18)


# the sky: blue hour, a pink glow low down, stars coming out

def sky(img, lum, t):
    Y = S["Y"]
    y = np.clip(Y / 75, 0, 1)[..., None]
    img[:] = C(16, 22, 60) * (1 - y) + C(120, 96, 150) * y
    glow = np.exp(-((Y - 70) / 10) ** 2)[..., None]
    img += glow * C(70, 40, 50)
    lum[:] = 0.25
    sx, sy, ph = S["stars"]
    for x, yy, p in zip(sx, sy, ph):
        b = smooth(t / 3) * (0.5 + 0.5 * np.sin(t * 2.1 + p))
        put(img, lum, disc(x, yy, 0.45), C(225, 230, 255) * b, 0.4 + b)
    moon = disc(74, 16 - 0.15 * t, 4.0)
    put(img, lum, moon, C(250, 244, 220), 0.95)
    img += (np.exp(-np.hypot(S["X"] - 74, Y - 16) / 9)
            [..., None] * C(40, 40, 60))


def house(img, lum, t):
    X, Y = S["X"], S["Y"]
    put(img, lum, box(14, 58, 34, 78), C(70, 52, 70), 0.4)    # walls
    roof = (Y > 46) & (Y < 58) & (np.abs(X - 24) < 13 - (58 - Y) * 0.9)
    put(img, lum, roof, C(225, 232, 248), 0.7)                # snowy
    put(img, lum, box(28, 44, 31, 52), C(60, 44, 56), 0.4)    # chimney
    on = smooth((t - T_LIGHTS) / 0.4)
    for x in (16.5, 27):                                       # windows
        w = box(x, 62, x + 5, 68)
        put(img, lum, w, C(40, 44, 80) + on * (WARM - 40), 0.4 + 0.6 * on)
        put(img, lum, w & ((np.abs(X - x - 2.5) < 0.35)
                           | (np.abs(Y - 65) < 0.4)), C(60, 40, 40), 0.3)
    put(img, lum, box(21.5, 69, 25.5, 78), C(110, 60, 50), 0.45)  # door
    for k, s in enumerate(S["smoke"]):       # chimney smoke drifts
        age = (t * 0.25 + s) % 1.0
        sx = 29.5 + 6 * age + 1.2 * np.sin(age * 6 + k)
        put(img, lum, disc(sx, 43 - 18 * age, 0.6 + 1.4 * age),
            C(170, 170, 200) * (1 - age) + img.mean((0, 1)) * age, 0.3)
    return on


def garden(img, lum, t):
    X, Y = S["X"], S["Y"]
    for x, top, hw in S["pines"]:            # snowy pines behind
        tree = (Y > top) & (Y < 80) & (np.abs(X - x) < (Y - top) * hw / 22)
        put(img, lum, tree, C(20, 54, 60), 0.35)
        cap = tree & ((Y - top) % 5 < 1.2)
        put(img, lum, cap, C(215, 225, 245), 0.6)
    fence = (Y > 74) & (Y < 82) & (X % 6 < 1.4)
    fence |= box(0, 76, 90, 77) | box(0, 79.5, 90, 80.5)
    put(img, lum, fence & ~box(13, 70, 35, 82), C(96, 70, 56), 0.4)
    lawn = Y > GROUND - 10 + 2.5 * np.sin(X * 0.08)
    shade = 0.82 + 0.18 * S["grain"]
    col = C(200, 214, 245) * shade[..., None]
    put(img, lum, lawn, col[lawn], 0.6)


# a snowball: shaded like a ball lit from the upper left, with a rim

def ball(img, lum, cx, cy, r, spin):
    X, Y = S["X"], S["Y"]
    d = np.hypot(X - cx, Y - cy)
    put(img, lum, d < r + 0.7, C(70, 90, 140), 0.3)           # outline
    inside = d < r
    nx, ny = (X - cx) / r, (Y - cy) / r
    lit = np.clip(0.55 - 0.45 * nx - 0.45 * ny, 0, 1)
    col = C(150, 170, 215) * (1 - lit[..., None]) \
        + C(250, 252, 255) * lit[..., None]
    a = np.arctan2(Y - cy, X - cx) + spin    # packed-snow swirl
    swirl = np.sin(3 * a + d * 0.7) > 0.85
    col = np.where(swirl[..., None], col * 0.85, col)
    img[inside], lum[inside] = col[inside], 0.75


def base_ball(img, lum, t):
    k = ease_out(phase(t, T_BASE))
    if t < T_BASE[0]:
        return 0.0
    x = -12 + (MID + 12) * k
    r = 3 + (R_BASE - 3) * k                 # it grows as it rolls
    y = GROUND - r + 1
    trail = box(-12, GROUND - 0.6, x, GROUND + 1.2)
    put(img, lum, trail, C(160, 178, 222), 0.45)  # the rolled path
    ball(img, lum, x, y, r, -x / r)
    return r


def mid_ball(img, lum, t):
    if t < T_MID[0]:
        return None
    p = phase(t, T_MID)
    roll = ease_out(p / 0.65)
    hop = smooth((p - 0.65) / 0.35)
    r = 2.5 + (R_MID - 2.5) * roll
    x = 98 - (98 - MID) * roll
    ground = GROUND - r + 1
    top = GROUND - 2 * R_BASE + 2 - r + 1    # resting on the base
    y = ground + (top - ground) * hop - 6 * np.sin(np.pi * hop)
    ball(img, lum, x, y, r, x / r)
    return x, y


def head_ball(img, lum, t):
    if t < T_HEAD[0]:
        return None
    p = phase(t, T_HEAD)
    rest = GROUND - 2 * R_BASE - 2 * R_MID + 4 - R_HEAD + 1
    fall = ease_out(p / 0.6)
    bounce = 2.5 * np.sin(np.pi * np.clip((p - 0.6) / 0.4, 0, 1))
    y = -8 + (rest + 8) * fall - bounce
    ball(img, lum, MID, y, R_HEAD, 0.0)
    return y


# the face: coal eyes, a carrot that grows, a smile typed in dot by dot

def face(img, lum, t, hy):
    p = phase(t, T_FACE)
    if p <= 0:
        return 0
    X, Y = S["X"], S["Y"]
    blink = abs(np.sin(t * 0.9)) > 0.985    # he blinks now and then
    for k, ex in enumerate((MID - 2.2, MID + 2.2)):
        if p > 0.1 + 0.1 * k:
            eye = disc(ex, hy - 1.6, 0.75 if not blink else 0.3)
            put(img, lum, eye, C(30, 30, 40), 0.35)
    grow = smooth((p - 0.3) / 0.3) * 6.0     # carrot points right
    nose = (X > MID) & (X < MID + grow) & \
        (np.abs(Y - hy) < 0.9 * (1 - (X - MID) / 6.5))
    put(img, lum, nose, C(250, 130, 40), 0.8)
    dots = 0
    for k in range(7):
        if p > 0.62 + 0.05 * k:
            a = np.pi * (0.2 + 0.6 * k / 6)
            put(img, lum, disc(MID - 3.4 * np.cos(a), hy + 1.4
                               + 2.2 * np.sin(a) * 0.6, 0.45),
                C(30, 30, 40), 0.35)
            dots += 1
    for k in range(3):                       # coal buttons
        if p > 0.9:
            by = GROUND - 2 * R_BASE + 2 - R_MID * (0.5 + 0.6 * k) + 1
            put(img, lum, disc(MID, by, 0.7), C(30, 30, 40), 0.35)
    return dots


def arms(img, lum, t, wave):
    p = phase(t, T_ARMS)
    if p <= 0:
        return
    sy = GROUND - 2 * R_BASE + 2 - R_MID + 1
    for side in (-1, 1):
        ang = np.radians(30 if side < 0 else 20)
        if side > 0:
            ang += wave
        L = 11 * smooth(p)
        for s in np.linspace(0, 1, 40):
            x = MID + side * (R_MID - 0.5 + L * s * np.cos(ang))
            y = sy - L * s * np.sin(ang)
            put(img, lum, disc(x, y, 0.55), C(90, 60, 40), 0.4)
        if p > 0.7:                          # two little twigs
            tx = MID + side * (R_MID - 0.5 + L * 0.7 * np.cos(ang))
            ty = sy - L * 0.7 * np.sin(ang)
            for s in np.linspace(0, 1, 10):
                put(img, lum, disc(tx + side * 2.5 * s, ty - 2.5 * s,
                                   0.45), C(90, 60, 40), 0.4)


def scarf(img, lum, t, hy):
    p = phase(t, T_SCARF)
    if p <= 0:
        return
    X, Y = S["X"], S["Y"]
    ny = hy + R_HEAD - 0.5                   # around the neck
    band = (np.abs(Y - ny) < 1.3) & \
        (np.abs(X - MID) < (R_HEAD + 1.5) * smooth(p))
    stripe = ((X - MID) % 3 < 1.2)
    put(img, lum, band, C(210, 40, 50), 0.6)
    put(img, lum, band & stripe, C(245, 230, 230), 0.8)
    if p > 0.6:                              # the tail flaps in wind
        flap = np.sin(t * 5)
        for s in np.linspace(0, 1, 30):
            x = MID - 4 - 5 * s - 0.8 * flap * s
            y = ny + 1 + 6 * s * smooth((p - 0.6) / 0.4)
            put(img, lum, disc(x, y, 1.1), C(210, 40, 50), 0.6)


def hat(img, lum, t, hy):
    p = phase(t, T_HAT)
    if p <= 0:
        return
    top = hy - R_HEAD + 1.5
    y = -12 + (top + 12) * ease_out(p)       # it drops in place
    put(img, lum, box(MID - 6, y - 1.2, MID + 6, y), C(25, 25, 35), 0.3)
    put(img, lum, box(MID - 4, y - 8, MID + 4, y - 1.2), C(30, 30, 45), 0.3)
    put(img, lum, box(MID - 4, y - 3, MID + 4, y - 1.8), C(200, 40, 50),
        0.6)                                 # red hat band


def robin(img, lum, t):
    if t < 19.5:
        return False
    hop = abs(np.sin((t - 19.5) * 4)) * smooth((t - 19.5) / 0.5)
    x = 66 + 0.6 * np.floor((t - 19.5) * 1.3)
    y = 75.5 - 1.5 * hop
    put(img, lum, disc(x, y, 1.6), C(110, 80, 60), 0.45)
    put(img, lum, disc(x + 0.8, y + 0.3, 1.0), C(230, 90, 50), 0.6)
    put(img, lum, disc(x + 1.6, y - 1.2, 0.9), C(110, 80, 60), 0.45)
    return True


def snowfall(img, lum, t):
    x0, y0, v, ph, near = S["flakes"]
    y = (y0 + v * t) % H
    x = (x0 + 1.5 * np.sin(t * 0.8 + ph) + 1.0 * t) % W
    for k in range(len(x0)):
        m = disc(x[k], y[k], 0.65 if near[k] else 0.42)
        put(img, lum, m, C(240, 245, 255), 0.85)
    return len(x0)


# light: a warm pool from the windows once they are on, cool elsewhere

def lighting(img, lum, t, on):
    X, Y = S["X"], S["Y"]
    warm = on * 0.5 * np.exp(-np.hypot(X - 24, (Y - 72) * 1.3) / 16)
    img *= (0.85 + 0.15 * smooth(t / 2))
    img += warm[..., None] * (WARM - 120) * 0.6
    v = np.hypot((X - 45) / 70, (Y - 55) / 75)
    img *= (1 - 0.35 * smooth(v * 1.4 - 0.3))[..., None]


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    on = house(img, lum, t)
    garden(img, lum, t)
    r = base_ball(img, lum, t)
    mb = mid_ball(img, lum, t)
    hy = head_ball(img, lum, t)
    wave = 0.6 * np.sin((t - T_WAVE[0]) * 6) * \
        (T_WAVE[0] < t < T_WAVE[1])
    arms(img, lum, t, wave)
    dots = 0
    if hy is not None:
        dots = face(img, lum, t, hy)
        scarf(img, lum, t, hy)
        hat(img, lum, t, hy)
    robin(img, lum, t)
    lighting(img, lum, t, on)
    n = snowfall(img, lum, t)            # flakes in front of it all
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # dense = bright
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.45 + 0.55 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    parts = int(r > 0) + int(mb is not None) + int(hy is not None)
    hud = [f"snowballs {parts}/3", f"smile {dots}/7",
           f"flakes {n}", f"lights {'on' if on > 0.5 else 'off'}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
