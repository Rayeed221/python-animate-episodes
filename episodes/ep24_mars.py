"""ep 24 - Mars. Its canyon is nine times the Grand Canyon."""
import numpy as np

TITLE = "ASCII Mars"
DURATION = 24.0
FPS = 30
ACCENT = (255, 96, 60)        # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 317, "mode": "space"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

RADIUS = 36.0        # planet radius in columns
TILT = 0.38          # north pole leans toward us (rad)
SPIN = 15.0          # degrees turned per second: 1 day in 24 s
START = 120.0        # longitude facing us at t = 0 (deg east)
DAY = 24 * 60 + 37   # one turn of Mars in Earth minutes
S = {}               # scene data, built once in setup()

# dark plains and bright basins: lat, lon east, size, strength
SPOTS = [(8, 70, 0.020, -0.45), (45, -30, 0.030, -0.30),
         (-25, -40, 0.040, -0.30), (-3, 0, 0.012, -0.35),
         (-20, 110, 0.030, -0.30), (-25, 145, 0.030, -0.28),
         (-42, 70, 0.015, 0.25), (20, -100, 0.050, 0.10)]
# Olympus Mons and the three Tharsis volcanoes
VOLCANO = [(18, -134, 2.4), (-9, -121, 0.8), (1, -113, 0.8),
           (12, -104, 0.8)]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: rust shadow -> Mars red -> butterscotch -> ice white

def palette(lum):
    xs = [0.0, 0.3, 0.62, 0.85, 1.0]
    cols = [(30, 6, 4), (150, 40, 22), (255, 96, 60),
            (255, 175, 120), (255, 245, 235)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.sin(lo), np.sin(la),
                     np.cos(la) * np.cos(lo)], -1)


# the surface: brightness of the ground at every lat, lon

def albedo(lat, lon):
    p = unit(lat, lon)
    a = 0.72 + 0.10 * np.cos(p @ S["waves"].T + S["ph"]).mean(-1)
    for la, lo, w, k in SPOTS:
        a = a + k * np.exp(-(1 - p @ unit(la, lo)) / w)
    for la, lo, r in VOLCANO:          # bright cone, dark crater
        d = np.degrees(np.arccos(np.clip(p @ unit(la, lo), -1, 1)))
        a = a + 0.45 * np.exp(-(d / (3.2 * r)) ** 2)
        a = a - 0.7 * np.exp(-(d / (0.9 * r)) ** 2)
    # Valles Marineris: a trench along 8 S from 90 W to 30 W
    on = smooth((lon + 92) / 6) * smooth((-28 - lon) / 6)
    off = np.abs(lat + 8 + 2.5 * np.sin(np.radians(lon) * 6))
    a = a - 0.95 * on * np.exp(-(off / 2.4) ** 2)
    a = a + 0.3 * on * np.exp(-((off - 4.2) / 1.6) ** 2)
    for la, lo, r in S["craters"]:
        d = np.degrees(np.arccos(np.clip(p @ unit(la, lo), -1, 1)))
        a = a + 0.25 * np.exp(-((d - r) / 0.6) ** 2)
        a = a - 0.2 * (d < r * 0.8)
    cap = smooth((lat - 72) / 4) + smooth((-79 - lat) / 3)
    a = 0.62 + 1.5 * (a - 0.66)              # more contrast
    return np.clip(a, 0, 1) * (1 - cap) + 1.2 * cap


# setup: the grid as points on the sphere, plus stars

def setup(cols, rows):
    rng = np.random.default_rng(24)
    i, j = np.mgrid[0:rows, 0:cols]
    x = (j + 0.5 - cols / 2) / RADIUS
    y = -(i + 0.5 - rows / 2) * 2 / RADIUS     # cells are 1:2
    v = rng.normal(size=(14, 3))
    v = v / np.linalg.norm(v, axis=1)[:, None]
    S.update(cols=cols, rows=rows, x=x, y=y,
             waves=v * rng.uniform(3, 9, (14, 1)),
             ph=rng.uniform(0, 6.3, 14),
             craters=np.c_[rng.uniform(-60, 60, 45),
                           rng.uniform(-180, 180, 45),
                           rng.uniform(1.2, 3.5, 45)],
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    drift = 0.04 * np.sin(0.25 * t)     # gentle camera drift
    x, y = S["x"] + drift, S["y"] - 0.5 * drift
    q = 1 - x * x - y * y
    disc = q > 0
    z = np.sqrt(np.maximum(q, 0))
    # undo the tilt, then the spin: view -> body lat, lon
    by = y * np.cos(TILT) + z * np.sin(TILT)
    bz = -y * np.sin(TILT) + z * np.cos(TILT)
    face = START - SPIN * t                    # turns west to east
    lat = np.degrees(np.arcsin(np.clip(by, -1, 1)))
    lon = (np.degrees(np.arctan2(x, bz)) + face + 180) % 360 - 180
    # the Sun swings round from behind: crescent -> gibbous
    a = -2.4 + 1.85 * smooth(t / 3.0) + 0.012 * t
    sun = np.array([np.sin(a), 0.3, np.cos(a)])
    sun = sun / np.linalg.norm(sun)
    mu = x * sun[0] + y * sun[1] + z * sun[2]
    light = smooth((mu + 0.03) / 0.25) * (0.35 + 0.65 * np.clip(
        mu, 0, 1) ** 0.6)
    ground = albedo(lat, lon) * light
    # thin dusty air: a glow along the sunlit edge
    rim = np.sqrt(np.maximum(1 - q, 0))
    halo = np.exp(-((rim - 1) / 0.035) ** 2)
    halo = halo * smooth((mu + 0.3) / 0.5)
    lum = np.where(disc, ground, 0) + 0.45 * halo
    lum = np.clip(lum, 0, 1) * (0.4 + 0.6 * smooth(t / 1.2))
    rgb = palette(lum)

    # twinkling background stars fill the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3))
    star = np.array([255, 200, 180])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    empty = (lum < 0.1) & ~disc
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    mins = int(t / 24 * DAY)
    lit = int(50 * (1 + np.cos(np.arccos(sun[2]))))
    hud = [f"facing {int(face % 360):3d} deg east",
           f"one turn {mins // 60:02d}:{mins % 60:02d} of 24:37",
           f"sunlit {lit:3d} %"]
    return lum, rgb, hud
