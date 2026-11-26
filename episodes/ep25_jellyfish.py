"""ep 25 - a jellyfish. No brain, no heart, no bones."""
import numpy as np

TITLE = "ASCII Jellyfish"
DURATION = 24.0
FPS = 30
ACCENT = (255, 100, 200)      # status stripe and time stamp
GLOW = 0.85                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 331, "mode": "minor"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

SCALE = 30.0         # columns per world unit
WIDTH = 1.2          # bell radius when relaxed
HEIGHT = 0.62        # bell height when relaxed
TILT = 0.3           # we look down on the bell a little (rad)
BEAT = 0.7           # bell beats per second
SQUEEZE = 0.2        # how much the rim narrows on each beat
ARMS = 20            # thin tentacles round the rim
SNOW = 70            # specks of marine snow drifting past
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep plum -> jelly pink -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(40, 6, 34), (170, 40, 130), (255, 100, 200),
            (255, 238, 250)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def beat(t):
    """0 relaxed .. 1 squeezed: a quick squeeze, a slow relax"""
    u = (t * BEAT) % 1.0
    return np.where(u < 0.25, smooth(u / 0.25),
                    1 - smooth((u - 0.25) / 0.75))


def unit(lat, phi):
    return np.stack([np.cos(lat) * np.sin(phi), np.sin(lat),
                     np.cos(lat) * np.cos(phi)], -1)


def draw(acc, cam, x, y, z, w):
    """tilt 3D points toward us, then add their light to cells"""
    yv = y * np.cos(TILT) - z * np.sin(TILT) + cam[1]
    j = np.round((x + cam[0]) * SCALE + S["cols"] / 2)
    i = np.round(S["rows"] / 2 - yv * SCALE / 2)
    ok = (j >= 0) & (j < S["cols"]) & (i >= 0) & (i < S["rows"])
    np.add.at(acc, (i[ok].astype(int), j[ok].astype(int)), w[ok])


# the bell: trace each letter's ray through a thin glass dome

def bell(x, y, c):
    W = WIDTH * (1 - SQUEEZE * c)       # the rim squeezes in
    H = HEIGHT * (1 + 0.12 * c)         # and the dome grows taller
    sn, cs = np.sin(TILT), np.cos(TILT)
    a, k = y * cs, -y * sn              # body height, depth at z=0
    A = sn ** 2 / H ** 2 + cs ** 2 / W ** 2
    B = 2 * (a * sn / H ** 2 + k * cs / W ** 2)
    D = B * B - 4 * A * (x * x / W ** 2 + a * a / H ** 2
                         + k * k / W ** 2 - 1)
    glow = np.zeros_like(x)
    for side in (1, -1):                # front, then back
        z = (-B + side * np.sqrt(np.maximum(D, 0))) / (2 * A)
        Y, Z = a + sn * z, k + cs * z
        lat = np.arcsin(np.clip(Y / H, -1, 1))
        phi = np.arctan2(x, Z)
        p = unit(lat, phi)
        ring = 0                        # moon jelly rings
        for q in S["rings"]:
            d = np.arccos(np.clip(p @ q, -1, 1))
            ring = ring + np.exp(-((d - 0.24) / 0.06) ** 2)
        canal = np.exp(-6 * (1 - np.cos(16 * phi))) * (lat < 1.25)
        n = np.stack([x / W ** 2, Y / H ** 2, Z / W ** 2])
        face = np.abs(n[1] * sn + n[2] * cs)
        face = face / np.linalg.norm(n, axis=0)
        skin = (0.15 + 0.4 * canal + 1.6 * ring) / (face + 0.6)
        skin = skin + 1.2 * np.exp(-((lat + 0.12) / 0.07) ** 2)
        glow = glow + np.where((D > 0) & (lat > -0.15), skin, 0)
    return glow


# setup: the grid, the tentacles and the snow

def setup(cols, rows):
    rng = np.random.default_rng(25)
    i, j = np.mgrid[0:rows, 0:cols]
    ts = np.arange(0, 24.05, 0.01)
    S.update(cols=cols, rows=rows, x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE,      # cells are 1:2
             rings=[unit(1.0, np.pi / 4 + k * np.pi / 2)
                    for k in range(4)],
             tphi=np.linspace(0, 2 * np.pi, ARMS, endpoint=False)
             + rng.uniform(-0.05, 0.05, ARMS),
             tlen=rng.uniform(1.3, 2.2, ARMS),
             tph=rng.uniform(0, 6.3, ARMS),
             s=np.linspace(0, 1, 44), s2=np.linspace(0, 1.4, 70),
             ts=ts, rise=np.cumsum(0.05 + 0.45 * beat(ts)) * 0.01,
             snow=(rng.uniform(-2, 2, SNOW),
                   rng.uniform(-2.1, 2.1, SNOW),
                   rng.uniform(0, 6.3, SNOW),
                   rng.uniform(0.6, 2.0, SNOW)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    c = beat(t)
    cam = (0.08 * np.sin(0.3 * t), 0.75 + 0.1 * c)  # squeeze lifts
    acc = np.zeros((R, C))
    glow = bell(S["x"] - cam[0], S["y"] - cam[1], c)

    # tentacles hang from the rim; each squeeze runs down them
    a, L = S["tphi"][:, None], S["tlen"][:, None]
    s = S["s"][None, :] * L
    lag = beat(t - 0.3 * s)
    rr = WIDTH * (1 - SQUEEZE * c) + s * (0.05 + 0.2 * (1 - lag))
    sway = 0.22 * s * np.sin(2.4 * s - 3.0 * t + S["tph"][:, None])
    y = -0.1 * HEIGHT - s * (1 - 0.08 * lag)
    draw(acc, cam, rr * np.sin(a) + sway * np.cos(a), y,
         rr * np.cos(a) - sway * np.sin(a),
         0.5 * np.exp(-s / 1.6) + 0 * a)

    # four frilly mouth arms under the middle of the bell
    s = S["s2"]
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2 + 0.3 * np.sin(0.4 * t)
        r = 0.12 + 0.22 * s * (1 - 0.5 * beat(t - 0.25 * s))
        r = r + 0.06 * np.sin(7 * s - 2.2 * t + k)
        w = 0.45 * (0.6 + 0.4 * np.sin(25 * s)) * np.exp(-s / 1.6)
        for d in (-0.035, 0.0, 0.035):
            draw(acc, cam, (r + d) * np.sin(a), -0.05 - s,
                 (r + d) * np.cos(a), w)

    lum = 1 - np.exp(-1.3 * acc - 0.6 * glow)
    lum = lum * (0.4 + 0.6 * smooth(t / 1.2))
    rgb = palette(lum)

    # marine snow drifts down past us as the jelly swims up
    sx, sy, ph, fr = S["snow"]
    up = np.interp(t, S["ts"], S["rise"])
    yy = (sy - up + 2.1) % 4.2 - 2.1
    xx = sx + 0.05 * np.sin(0.5 * t + ph)
    j = np.clip(np.round(xx * SCALE + C / 2), 0, C - 1).astype(int)
    i = np.clip(np.round(R / 2 - yy * SCALE / 2), 0, R - 1)
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[i.astype(int), j] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3))
    sky[i.astype(int), j] = np.array([200, 150, 230]) * (
        0.3 + 0.7 * tw[:, None])
    empty = lum < 0.1
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    hud = [f"pulse {int(t * BEAT) + 1:2d}",
           f"bell width {int(100 * (1 - SQUEEZE * c)):3d} %",
           "brain 0  heart 0  bones 0"]
    return lum, rgb, hud
