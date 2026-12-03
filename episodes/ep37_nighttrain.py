"""ep 37 - a night train over a mountain lake, drawn dot by dot."""
import numpy as np

TITLE = "Night Train, Dot by Dot"
DURATION = 24.0
FPS = 30
ACCENT = (255, 184, 92)       # status stripe and time stamp
GLOW = 0.75                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 503, "mode": "space"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]
PITCH = 8                # px between dots: every cell is one LED

HZ = 0.62                # the shoreline: sky above, lake below
DECK = 0.585             # top of the stone bridge
ASP = 1.04               # the picture is a little taller than wide
T_TRAIN = (5.0, 17.0)    # train enters left, leaves right
T_STAR = (11.6, 12.4)    # one shooting star
T_FLY = 15.5             # the fireflies wake up
CARS = 6                 # carriages behind the engine
WARM = np.array([255, 184, 92])
S = {}                   # scene data, built once in setup()

# the code below scrolls to each part as it happens on screen
FOCUS = [(0.0, "sky"), (1.3, "stars"), (3.2, "moon"),
         (4.2, "mountains"), (5.0, "bridge"), (6.0, "train"),
         (10.0, "lake"), (11.6, "meteor"), (14.0, "shore"),
         (15.5, "fireflies"), (21.0, "frame")]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def mix(a, b, k):
    k = np.asarray(k, float)[..., None]
    return np.asarray(a, float) * (1 - k) + np.asarray(b) * k


def moon_at(t):
    return 0.74, 0.27 - 0.09 * t / DURATION   # it rises slowly


# setup: stars, ridges and fireflies are placed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(37)
    S.update(cols=cols, rows=rows, i=i, j=j,
             x=(j + 0.5) / cols, y=(i + 0.5) / rows,
             noise=rng.random((rows, cols)))
    n = 70
    S["st"] = (rng.uniform(0.02, 0.98, n),
               rng.uniform(0.02, 0.40, n),
               rng.uniform(0, 6.3, n), rng.uniform(1.0, 3.0, n),
               np.sort(rng.uniform(0.3, 3.0, n)))   # birth times
    xs, S["ridge"] = S["x"][0], []
    for base, amp in ((0.42, 0.11), (0.49, 0.08), (0.55, 0.05)):
        ph = rng.uniform(0, 6.3, 4)
        h = sum(np.sin(f * 2.1 * xs + p) / f ** 0.6
                for f, p in zip((3, 7, 13, 23), ph))
        S["ridge"].append(base - amp * h / 1.6)
    m = 14
    side = rng.random(m) < 0.55
    S["ff"] = (np.where(side, rng.uniform(0.03, 0.24, m),
                        rng.uniform(0.80, 0.97, m)),
               rng.uniform(0.80, 0.93, m), rng.uniform(0, 6.3, m),
               T_FLY + np.sort(rng.uniform(0, 4.0, m)))


# the sky: deep navy up high, a pale violet glow at the horizon

def sky(t):
    y = S["y"]
    g = smooth(y / HZ)
    mx, my = moon_at(t)
    d = np.hypot(S["x"] - mx, (y - my) * ASP)
    halo = np.exp(-d / 0.12) * 0.6
    img = mix((6, 8, 30), (70, 64, 140), g ** 1.6)
    img += mix((0, 0, 0), (60, 70, 70), g ** 6)
    img += halo[..., None] * np.array([90, 100, 120])
    return img, 0.16 + 0.24 * g ** 2 + 0.25 * halo


def stars(img, lum, t):
    sx, sy, ph, fr, born = S["st"]
    on = t > born
    tw = 0.55 + 0.45 * np.sin(t * fr + ph) ** 2
    r = (sy * S["rows"]).astype(int)[on]
    c = (sx * S["cols"]).astype(int)[on]
    a = (tw * smooth((t - born) / 0.4))[on]
    img[r, c] = mix(img[r, c], (230, 236, 255), a)
    lum[r, c] = 0.3 + 0.6 * a
    return int(on.sum())


def moon(img, lum, t):
    mx, my = moon_at(t)
    dx, dy = S["x"] - mx, (S["y"] - my) * ASP
    disc = np.hypot(dx, dy) < 0.055
    sea = np.sin(dx * 90 + 1) * np.sin(dy * 70) > 0.55   # craters
    col = np.where(sea[..., None], (196, 198, 186),
                   (246, 242, 222))
    img[disc] = col[disc]
    lum[disc] = 0.95


def mountains(img, lum, t):
    y = S["y"]
    cols = [(30, 36, 78), (18, 22, 50), (9, 12, 28)]
    for k, ridge in enumerate(S["ridge"]):     # far to near
        top = ridge[None, :]
        body = (y > top) & (y < HZ)
        img[body], lum[body] = cols[k], 0.30 - 0.05 * k
        edge = body & (y < top + 0.8 / S["rows"])  # moonlit rim
        img[edge] = (80, 88, 140)
        if k == 0:                       # snow on the high peaks
            snow = body & (y < top + 0.02) & (top < 0.35)
            img[snow], lum[snow] = (200, 210, 235), 0.62


def bridge(img, lum, t):
    x, y = S["x"], S["y"]
    span = 0.125
    u = (x % span - span / 2) / (span * 0.38)
    arch = u * u + ((y - HZ) / 0.026) ** 2 < 1
    stone = (y > DECK) & (y < HZ) & ~arch
    img[stone], lum[stone] = (40, 44, 72), 0.42
    rail = np.abs(y - DECK) < 0.6 / S["rows"]
    img[rail], lum[rail] = (110, 118, 160), 0.55


def train(img, lum, t):
    x, y = S["x"], S["y"]
    long = 0.13 + CARS * 0.125
    q = (t - T_TRAIN[0]) / (T_TRAIN[1] - T_TRAIN[0])
    front = -0.02 + q * (1.04 + long)
    s = front - x                         # how far behind the nose
    roof = DECK - 0.034 + np.clip(0.04 - s, 0, None) * 0.5
    body = (s > 0) & (s < long) & (y > roof) & (y < DECK)
    gap = (s > 0.13) & ((s - 0.13) % 0.125 < 0.008)
    body &= ~gap
    img[body], lum[body] = (62, 68, 108), 0.5
    top = body & (y < roof + 0.8 / S["rows"])
    img[top] = (150, 156, 196)
    w = (s - 0.13) % 0.125
    win = (body & (s > 0.13) & (w % 0.028 > 0.012)
           & (w < 0.115) & (np.abs(y - DECK + 0.019) < 0.007))
    img[win], lum[win] = WARM, 0.95
    d = x - front                          # headlight beam ahead
    beam = (d > 0) & (np.abs(y - DECK + 0.014) < 0.006 + 0.12 * d)
    f = np.where(beam, np.exp(-d / 0.12) * 0.55, 0)
    img += f[..., None] * WARM
    lum += 0.3 * f
    k = np.arange(CARS * 4)                # count lit windows
    sc = 0.13 + k // 4 * 0.125 + k % 4 * 0.028 + 0.02
    return int(((front - sc > 0) & (front - sc < 1)).sum())


# the lake: the scene above, flipped, darkened and rippling

def lake(img, lum, t):
    R, C = S["rows"], S["cols"]
    h = int(HZ * R)
    row = np.arange(h, R)
    d = (row - h) / R                      # depth below the shore
    sway = np.sin(row * 0.9 + t * 2.2) * (0.6 + d * 30)
    jj = (S["j"][h:] + np.round(sway)[:, None]).astype(int) % C
    src = np.clip(2 * h - row - 1, 0, R - 1)[:, None]
    ii = np.broadcast_to(src, jj.shape)
    img[h:] = img[ii, jj] * 0.6 + np.array([4, 10, 26]) * 0.4
    lum[h:] = lum[ii, jj] * 0.75
    mx, _ = moon_at(t)                     # a path of moonlight
    path = np.abs(S["x"][h:] - mx) < (0.015 + 0.12 * d)[:, None]
    glint = path & (np.sin(S["noise"][h:] * 40 + t * 3) > 0.9)
    img[h:][glint], lum[h:][glint] = (215, 222, 240), 0.7


def meteor(img, lum, t):
    a, b = T_STAR
    if not a < t < b + 0.4:
        return
    q = (t - a) / (b - a)
    for k in range(18):                  # bright head, fading tail
        p = q - k * 0.025
        if not 0 <= p <= 1:
            continue
        r = int((0.08 + 0.15 * p) * S["rows"])
        c = int((0.10 + 0.38 * p) * S["cols"])
        f = (1 - k / 18) * (1 - smooth((t - b) / 0.4))
        img[r, c] = np.maximum(img[r, c], 255 * f)
        lum[r, c] = max(lum[r, c], f)


def shore(img, lum, t):
    x, y = S["x"], S["y"]
    land = y > 0.95 - 0.015 * np.sin(x * 9)
    for px, ph in ((0.05, 0.30), (0.12, 0.21), (0.19, 0.14),
                   (0.87, 0.19), (0.94, 0.29)):        # pines
        top = 0.96 - ph
        w = (y - top) * 0.26 * (0.55 + 0.45 * ((y - top) * 45 % 1))
        land |= (y > top) & (np.abs(x - px) < w)
    img[land], lum[land] = (7, 9, 20), 0.12


def fireflies(img, lum, t):
    fx, fy, ph, born = S["ff"]
    on = t > born
    x = fx + 0.03 * np.sin(t * 0.7 + ph)
    y = fy + 0.02 * np.sin(t * 1.1 + 2 * ph)
    g = (0.45 + 0.55 * np.sin(t * 2.4 + ph) ** 2)
    g = (g * smooth((t - born) / 0.6))[on]
    r = np.clip((y * S["rows"]).astype(int), 0, S["rows"] - 1)[on]
    c = np.clip((x * S["cols"]).astype(int), 0, S["cols"] - 1)[on]
    img[r, c] = mix(img[r, c], (200, 255, 120), g)
    lum[r, c] = 0.3 + 0.65 * g
    return int(on.sum())


# one frame: a pure function of time, no state between frames

def frame(t):
    img, lum = sky(t)
    n_star = stars(img, lum, t)
    moon(img, lum, t)
    mountains(img, lum, t)
    bridge(img, lum, t)
    n_win = train(img, lum, t)
    meteor(img, lum, t)
    lake(img, lum, t)                  # mirrors everything above
    shore(img, lum, t)
    n_fly = fireflies(img, lum, t)
    k = smooth(t / 1.2)                # the scene fades in
    hud = [f"stars {n_star}", f"windows {n_win}",
           f"fireflies {n_fly}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
