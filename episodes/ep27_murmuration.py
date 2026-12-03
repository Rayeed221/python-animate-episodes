"""ep 27 - a starling murmuration. Each bird watches 7 others."""
import numpy as np

TITLE = "ASCII Murmuration"
DURATION = 24.0
FPS = 30
ACCENT = (190, 130, 255)      # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 357, "mode": "minor"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

SCALE = 40.0         # columns per world unit
BIRDS = 900          # starlings in the flock
NEAR = 7             # each bird watches its 7 nearest neighbours
ALIGN = 2.6          # how strongly a bird copies their heading
GATHER = 0.9         # how strongly it moves toward them
SPACE = 0.0016       # how hard it keeps out of their way
SPEED = 0.55         # cruising speed, world units per second
WARM = 100           # steps flown before the video starts
GAIN = 0.38          # how bright the piled-up birds look
ZOOM = 1.55          # camera zoom on the flock
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: dusk violet -> lavender -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(24, 10, 46), (110, 60, 190), (190, 130, 255),
            (250, 240, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def roost(t):
    """the spot the flock circles over, drifting slowly"""
    return np.array([0.10 * np.sin(0.27 * t),
                     0.30 + 0.07 * np.sin(0.41 * t + 1.0),
                     0.25 * np.cos(0.27 * t)])


def falcon(t):
    """a falcon dives through the flock from 9 s to 14 s"""
    hit = roost(11.5) + np.array([0.05, 0.0, 0.0])
    return hit + (t - 11.5) * np.array([-0.75, -0.62, 0.1])


def hunting(t):
    return 9.0 < t < 14.5


# setup: fly the whole flock once, keep every frame

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE)    # cells are 1:2
    rng = np.random.default_rng(27)
    p = rng.normal(0, [0.30, 0.12, 0.22], (BIRDS, 3))
    p = p + roost(-WARM / FPS)
    v = np.array([SPEED, 0, 0]) + rng.normal(0, 0.15, (BIRDS, 3))
    dt, steps = 1 / FPS, WARM + int(DURATION * FPS) + 1
    track = np.zeros((steps, BIRDS, 3), np.float32)
    for k in range(steps):
        t = (k - WARM) * dt
        if k % 2 == 0:                       # who is nearest?
            d2 = ((p[:, None] - p[None]) ** 2).sum(-1)
            np.fill_diagonal(d2, np.inf)
            nb = np.argpartition(d2, NEAR, 1)[:, :NEAR]
        gap = p[:, None] - p[nb]
        dist2 = (gap ** 2).sum(-1, keepdims=True) + 1e-4
        acc = (ALIGN * (v[nb].mean(1) - v)
               + GATHER * (p[nb].mean(1) - p)
               + SPACE * (gap / dist2).sum(1)
               - 1.3 * (p - roost(t)))
        if hunting(t):                       # turn away, fast
            away = p - falcon(t)
            d = np.linalg.norm(away, axis=1, keepdims=True)
            acc += 2.2 * away / d * np.exp(-(d / 0.28) ** 2)
        v = v + dt * acc
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / sp * np.clip(sp, 0.7 * SPEED, 1.6 * SPEED)
        p = p + dt * v
        track[k] = p
    S["track"] = track[WARM:]
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# put 3D points on screen: slow turn, nearer birds bigger

def project(p, turn):
    c, s = np.cos(turn), np.sin(turn)
    x = c * p[:, 0] + s * p[:, 2]
    z = -s * p[:, 0] + c * p[:, 2]
    near = ZOOM * 2.4 / (2.4 + z)
    col = np.round(x * near * SCALE + S["cols"] / 2)
    up = (p[:, 1] - 0.3) * near * SCALE / 2
    row = np.round(S["rows"] / 2 - up)
    return col.astype(int), row.astype(int), near


def splat(acc, col, row, w):
    ok = ((col >= 0) & (col < S["cols"])
          & (row >= 0) & (row < S["rows"]))
    np.add.at(acc, (row[ok], col[ok]), w[ok])


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = min(int(round(t * FPS)), len(S["track"]) - 2)
    p, q = S["track"][k], S["track"][k + 1]
    turn = 0.35 * np.sin(0.18 * t)           # slow camera turn
    acc = np.zeros((R, C))
    for back in (0.0, 0.5, 1.0):             # bird + short streak
        col, row, near = project(p - back * 2 * (q - p), turn)
        w = (near / ZOOM) ** 2 * (1 - 0.4 * back)
        splat(acc, col, row, w)
    lum = 1 - np.exp(-GAIN * acc)
    lum = lum * (0.55 + 0.45 * smooth(t / 1.2))
    rgb = palette(lum)

    # the falcon: a small bright arrow while it hunts
    if hunting(t):
        col, row, _ = project(falcon(t)[None], turn)
        fr, fc = int(row[0]), int(col[0])
        for dr, dc in ((0, 0), (0, 1), (0, -1), (-1, 1), (-1, -1)):
            if 0 <= fr + dr < R and 0 <= fc + dc < C:
                lum[fr + dr, fc + dc] = 1.0
                rgb[fr + dr, fc + dc] = (255, 250, 255)

    # reeds on the horizon and the last light of the sunset
    top = (-1.32 + 0.05 * np.sin(13 * S["x"])
           + 0.03 * np.sin(37 * S["x"] + 2))
    land = S["y"] < top
    dusk = 0.3 * np.exp(-(S["y"] - top) / 0.3) * ~land
    lum = np.where(land, 0.0, np.maximum(lum, dusk))
    rgb = np.where(land[..., None], 0.0, rgb)
    rgb = np.where((lum == dusk)[..., None], palette(dusk), rgb)

    # twinkling stars fill the empty sky
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3))
    star = np.array([220, 200, 255])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = (lum < 0.1) & ~land
    lum = np.where(empty, np.maximum(bg, lum), lum)
    rgb = np.where(empty[..., None] & (bg > lum)[..., None],
                   sky, rgb)

    spread = np.ptp(p[:, 0]) * 40
    hud = [f"starlings {BIRDS}",
           f"each watches {NEAR} others",
           ("falcon diving!" if hunting(t)
            else f"flock {spread:4.0f} m wide")]
    return lum, rgb, hud
