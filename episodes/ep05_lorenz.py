"""ep 05 - the Lorenz butterfly. Six particles, 0.00001 apart."""
import numpy as np

TITLE = "ASCII Lorenz"
DURATION = 24.0
FPS = 30
ACCENT = (255, 190, 90)
GLOW = 0.9
MUSIC = {"seed": 13, "mode": "dark"}

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]
SPECIAL = "✦"        # the glowing head of each particle

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
PARTICLES = 6
DT, SUB = 0.005, 20  # RK4 step, steps per video frame
TRAIL = 600          # steps of bright tail behind each particle
MEMORY = 3000        # steps of faint afterglow behind it
SCALE = 1.9          # columns per world unit
S = {}               # scene data, built once in setup()

TINT = np.array([(255, 200, 80), (80, 220, 255), (255, 90, 200),
                 (120, 255, 140), (255, 130, 60), (200, 190, 255)])


# the three equations that make a butterfly

def lorenz(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return np.stack([SIGMA * (y - x),
                     x * (RHO - z) - y,
                     x * y - BETA * z], -1)


def rk4(p, dt):
    k1 = lorenz(p)
    k2 = lorenz(p + dt / 2 * k1)
    k3 = lorenz(p + dt / 2 * k2)
    k4 = lorenz(p + dt * k3)
    return p + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def setup(cols, rows):
    p = np.array([1.0, 1.0, 1.0])
    for _ in range(6000):            # settle onto the attractor
        p = rk4(p, DT)
    # six copies, nudged by 0.00001 each
    start = p + np.outer(np.arange(PARTICLES), [1e-5, 0, 0])
    steps = int(DURATION * FPS) * SUB + 1
    path = np.empty((steps, PARTICLES, 3))
    path[0] = start
    for i in range(1, steps):
        path[i] = rk4(path[i - 1], DT)
    rng = np.random.default_rng(2)
    S.update(cols=cols, rows=rows, path=path)
    S["bg"] = (rng.integers(0, rows, 80),
               rng.integers(0, cols, 80),
               rng.uniform(0, 6.3, 80), rng.uniform(0.8, 2.6, 80))


# camera: start face-on, then sway so the wings read as 3D

def project(p, t):
    yaw = 0.785 + 0.35 * np.sin(0.3 * t)
    tilt = 0.35 + 0.12 * np.sin(0.2 * t)
    x, y, z = p[..., 0], p[..., 1], p[..., 2] - 24.0
    right = x * np.cos(yaw) + y * np.sin(yaw)
    far = y * np.cos(yaw) - x * np.sin(yaw)
    up = z * np.cos(tilt) + far * np.sin(tilt)
    C, R = S["cols"], S["rows"]
    col = np.round(C / 2 + right * SCALE).astype(int)
    row = np.round(R / 2 - up * SCALE * 0.5).astype(int)
    return col, row, far


def frame(t):
    R, C = S["rows"], S["cols"]
    path = S["path"]
    end = min(int(t * FPS) * SUB, len(path) - 1)
    lo = max(0, end - MEMORY)
    age = end - np.arange(lo, end + 1)     # steps behind the head

    # a bright tail behind each particle, plus a faint memory of
    # everywhere it has been (that is what draws the wings)
    w = (0.9 * np.clip(1 - age / TRAIL, 0, 1) ** 1.6
         + 0.045 * (1 - age / MEMORY))
    pts = path[lo:end + 1].reshape(-1, 3)
    tint = np.tile(TINT, (len(w), 1))

    col, row, far = project(pts, t)
    # things farther away are dimmer
    weight = np.repeat(w, PARTICLES) * (1 - 0.012 * far)
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    cell, w = row[ok] * C + col[ok], weight[ok]
    light = np.bincount(cell, w, R * C)               # total light
    rgb = np.stack([np.bincount(cell, w * tint[ok, i], R * C)
                    for i in range(3)], -1)
    rgb /= np.maximum(light, 1e-6)[:, None]
    lum = (1 - np.exp(-light / 1.4)).reshape(R, C)
    rgb = rgb.reshape(R, C, 3)
    rgb += (255 - rgb) * (lum ** 5)[..., None] * 0.7  # hot = white

    # twinkling background stars fill the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    star = np.array([170, 190, 255])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = lum < 0.12
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    # the head of each particle is a little star
    special = np.full((R, C), -1)
    hc, hr, _ = project(path[end], t)
    ok = (hc >= 0) & (hc < C) & (hr >= 0) & (hr < R)
    special[hr[ok], hc[ok]] = 0
    lum[hr[ok], hc[ok]] = 0.9
    rgb[hr[ok], hc[ok]] = TINT[ok] * 0.6 + 100

    gap = np.linalg.norm(path[end, 0] - path[end, 1])
    hud = ["6 particles, 0.00001 apart",
           f"gap now {gap:9.5f}",
           f"time {end * DT:5.1f} tu"]
    return lum, rgb, hud, special
