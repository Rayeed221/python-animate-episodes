"""ep 14 - fireworks. Every spark falls under gravity and drag."""
import numpy as np

TITLE = "ASCII Fireworks"
DURATION = 24.0
FPS = 30
ACCENT = (255, 80, 60)        # status stripe and time stamp
GLOW = 0.9                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 136, "mode": "bright"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

G = 9.81              # gravity, m/s^2, pointing down
M_PER_COL = 2.5       # metres per letter, across
RISE = 2.0            # seconds from launch to burst
SPARKS = 150          # sparks per shell
LAGS = 14             # trail samples behind every spark
GAP = 0.045           # seconds between trail samples
# launch times: one is already in the air when the video starts
LAUNCH = [-1.4, 0.4, 1.6, 3.4, 5.2, 7.0, 8.6, 10.4, 12.0,
          13.8, 15.4, 17.0, 17.4, 17.8]
# two kinds of shell: (spark speed m/s, drag 1/s, life s)
KINDS = [(85.0, 0.9, 2.5),     # peony: fast, round, short
         (55.0, 0.55, 3.6)]    # willow: slow, droops, long
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep red -> red -> white-hot

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(60, 5, 10), (190, 40, 35), (255, 80, 60),
            (255, 235, 220)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def drift(a, k):
    """distance per unit start speed after a seconds of drag k"""
    return (1 - np.exp(-k * a)) / k


def fly(a, v, k):
    """height after a seconds: start speed v up, gravity, drag k"""
    return (v + G / k) * drift(a, k) - G * a / k


# setup: every shell and every spark, fixed once

def setup(cols, rows):
    rng = np.random.default_rng(14)
    n = len(LAUNCH)
    x0 = rng.uniform(-70, 70, n)          # metres from centre
    h = rng.uniform(150, 230, n)          # burst height
    kind = rng.integers(0, 2, n)
    kind[0], kind[-3:] = 0, [0, 1, 0]
    kr = 0.35                             # drag on the shell
    # launch speed that reaches height h after RISE seconds
    v0 = (h + G * RISE / kr) * kr / (1 - np.exp(-kr * RISE))
    v0 = v0 - G / kr
    # sparks leave in every direction (a sphere of directions)
    m = n * SPARKS
    z = rng.uniform(-1, 1, m)
    phi = rng.uniform(0, 2 * np.pi, m)
    ring = np.sqrt(1 - z * z)
    sh = np.repeat(np.arange(n), SPARKS)
    speed, drag, life = np.array(KINDS)[kind[sh]].T
    speed = speed * rng.uniform(0.85, 1.0, m)
    life = life * rng.uniform(0.8, 1.1, m)
    rng2 = np.random.default_rng(140)
    S.update(cols=cols, rows=rows, x0=x0, h=h, v0=v0, kr=kr,
             sh=sh, ux=speed * ring * np.cos(phi),
             uy=speed * ring * np.sin(phi), uz=z,
             drag=drag, life=life, ph=rng.uniform(0, 6.3, m),
             bg=(rng2.integers(0, rows, 90),
                 rng2.integers(0, cols, 90),
                 rng2.uniform(0, 6.3, 90),
                 rng2.uniform(0.8, 2.6, 90)))


def splat(x, y, w, cam):
    """add brightness w at world points (x, y) to the grid"""
    R, C = S["rows"], S["cols"]
    col = np.round(C / 2 + (x - cam) / M_PER_COL).astype(int)
    row = np.round(R - 1 - y / (2 * M_PER_COL)).astype(int)
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    acc = np.zeros((R, C))
    np.add.at(acc, (row[ok], col[ok]), w[ok])
    return acc


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    cam = 6.0 * np.sin(0.21 * t)          # slow sideways sway
    lag = np.arange(LAGS)[:, None] * GAP
    tail = np.exp(-lag / (GAP * 5.0))     # older samples dimmer

    # shells climbing: slowed by gravity and a little drag
    a = t - np.array(LAUNCH)[None, :] - lag
    up = (a >= 0) & (a < RISE)
    y = fly(np.clip(a, 0, RISE), S["v0"], S["kr"])
    x = np.broadcast_to(S["x0"], a.shape)
    w = np.broadcast_to(0.9 * tail, a.shape)
    acc = splat(x[up], y[up], w[up], cam)

    # sparks: each one drifts out, slows, then falls
    sh = S["sh"]
    burst = np.array(LAUNCH)[sh] + RISE
    age = t - burst[None, :] - lag
    life = S["life"]
    live = (age >= 0) & (age < life)
    ag = np.clip(age, 0, None)
    k = S["drag"]
    d = drift(ag, k)
    x = S["x0"][sh] + S["ux"] * d
    y = S["h"][sh] + (S["uy"] + G / k) * d - G * ag / k
    fade = 1 - smooth(ag / life)
    hot = 1 + 2.5 * np.exp(-ag / 0.12)    # white flash at burst
    crackle = 0.75 + 0.25 * np.sin(9 * ag + S["ph"])
    depth = 0.7 + 0.3 * S["uz"]           # far side a bit dimmer
    w = 1.2 * tail * fade * hot * crackle * depth
    acc = acc + splat(x[live], y[live], w[live], cam)

    lum = 1 - np.exp(-2.0 * acc)          # tone map: never a blob
    lum = lum * (0.4 + 0.6 * smooth(t / 1.2))   # fade in
    rgb = palette(lum)

    # twinkling dust fills the empty sky
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    dust = np.zeros((R, C, 3))
    pale = np.array([255, 190, 180])
    dust[r_, c_] = pale * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.12) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], dust, rgb)

    shells = int((np.array(LAUNCH) + RISE <= t).sum())
    hud = [f"g = {G} m/s^2 down",
           f"shells burst {shells:2d}/{len(LAUNCH)}",
           f"sparks alive {int(live[0].sum()):5,}"]
    return lum, rgb, hud
