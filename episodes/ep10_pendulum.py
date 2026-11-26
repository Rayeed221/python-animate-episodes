"""ep 10 - 200 double pendulums. They start 0.0001 rad apart."""
import numpy as np

TITLE = "ASCII Double Pendulum"
DURATION = 24.0
FPS = 30
ACCENT = (70, 215, 240)       # status stripe and time stamp
GLOW = 0.75                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 83, "mode": "dark"}    # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

COPIES = 200          # pendulums, drawn on top of each other
START = 2.3           # both arms start raised this far (radians)
SPREAD = 1e-4         # first and last copy differ by this much
G = 9.81              # gravity, m/s^2 (arms are 1 m long)
STEPS = 20            # physics steps per video frame
TAIL = 0.6            # seconds of glowing trail behind each tip
SCALE = 25.0          # letter widths per metre
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: shade -> deep teal, ice cyan, white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(0, 30, 45), (20, 120, 160), (70, 215, 240),
            (235, 255, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def push(s):
    """how angles and spins change: equal masses, equal arms"""
    a, b, p, q = s
    d = a - b
    den = 3 - np.cos(2 * d)
    pa = (-3 * G * np.sin(a) - G * np.sin(a - 2 * b)
          - 2 * np.sin(d) * (q * q + p * p * np.cos(d))) / den
    qa = 2 * np.sin(d) * (2 * p * p + 2 * G * np.cos(a)
                          + q * q * np.cos(d)) / den
    return np.array([p, q, pa, qa])


def splat(acc, x, y, v):
    """add brightness v to the letters under the points x, y"""
    R, C = acc.shape
    col = np.round(C / 2 + x * SCALE).astype(int)
    row = np.round(S["top"] - y * SCALE / 2).astype(int)  # 1:2
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    np.add.at(acc, (row[ok], col[ok]), v)


# setup: run the physics once, keep one snapshot per frame

def setup(cols, rows):
    a0 = START + np.linspace(0, SPREAD, COPIES)
    s = np.array([a0, np.full(COPIES, START),
                  np.zeros(COPIES), np.zeros(COPIES)])
    dt = 1 / (FPS * STEPS)
    snaps = []
    for k in range(int((DURATION + 1) * FPS) * STEPS):
        if k % STEPS == 0:
            snaps.append(s[:2].copy())
        k1 = push(s)                      # Runge-Kutta, 4 stages
        k2 = push(s + dt / 2 * k1)
        k3 = push(s + dt / 2 * k2)
        k4 = push(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    rng = np.random.default_rng(83)
    S.update(cols=cols, rows=rows, top=rows / 2,
             ang=np.array(snaps),          # (frames, 2, copies)
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


def angles(t):
    """both arm angles of every copy at time t, between frames"""
    f = np.clip(t * FPS, 0, len(S["ang"]) - 1.001)
    i = int(f)
    w = f - i
    return S["ang"][i] * (1 - w) + S["ang"][i + 1] * w


def joints(a, b):
    """elbow and tip positions; angle 0 hangs straight down"""
    x1, y1 = np.sin(a), -np.cos(a)
    return x1, y1, x1 + np.sin(b), y1 - np.cos(b)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    acc = np.zeros((R, C))
    a, b = angles(t)
    x1, y1, x2, y2 = joints(a, b)

    # the trails: where each tip was over the last TAIL seconds
    for k in range(1, 61):
        dt = TAIL * k / 60
        if t - dt < 0:
            break
        pa, pb = angles(t - dt)
        tx, ty = joints(pa, pb)[2:]
        splat(acc, tx, ty, 0.05 * (1 - k / 61) + 0.25 * (k < 6))

    # the arms: points along each rod of every copy
    u = np.linspace(0, 1, 26)[:, None]
    splat(acc, (u * x1).ravel(), (u * y1).ravel(), 0.025)
    splat(acc, (x1 + u * (x2 - x1)).ravel(),
          (y1 + u * (y2 - y1)).ravel(), 0.025)
    splat(acc, x1, y1, 0.08)                     # elbows
    splat(acc, x2, y2, 0.45)                     # tips
    lum = 1 - np.exp(-2.2 * acc)                 # soft tone map
    lum = np.clip((lum - 0.15) / 0.85, 0, 1)     # drop the haze
    lum[int(S["top"]), C // 2] = 1.0             # the pivot
    lum = lum * smooth(t / 1.2)                # the scene fades in
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    dust = np.zeros((R, C, 3))
    ice = np.array([150, 220, 255])
    dust[r_, c_] = ice * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.12) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], dust, rgb)

    gap = np.hypot(x2 - x2.mean(), y2 - y2.mean()).max()
    hud = [f"pendulums {COPIES}",
           f"start gap {SPREAD:.0e} rad",
           f"tips spread {gap * 100:6.1f} cm"]
    return lum, rgb, hud
