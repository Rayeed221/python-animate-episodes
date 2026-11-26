"""ep 12 - four planets, one law. Mercury laps 4 times a year."""
import numpy as np

TITLE = "ASCII Inner Solar System"
DURATION = 24.0
FPS = 30
ACCENT = (255, 150, 50)       # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 109, "mode": "space"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

# the real orbits: distance a (AU), eccentricity e,
# angle of the closest point (deg), planet size (letters)
PLANETS = [(0.387, 0.206, 77, 0.8),      # Mercury
           (0.723, 0.007, 131, 1.4),     # Venus
           (1.000, 0.017, 103, 1.5),     # Earth
           (1.524, 0.093, 336, 1.1)]     # Mars
YEAR = 6.0            # seconds for one Earth year
SCALE = 33.0          # letter widths per AU
SUN = 4.2             # radius of the Sun, letter widths
TILT = 40.0           # camera tilt from straight above (deg)
TRAIL = 0.45          # how much of each orbit the trail shows
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: shade -> deep orange, sun orange, white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(40, 12, 4), (170, 70, 20), (255, 150, 50),
            (255, 240, 210)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def kepler(M, e):
    """solve M = E - e sin E for E: equal areas in equal times"""
    E = M.copy()
    for _ in range(6):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def where(k, t):
    """planet k at times t: x, y in AU, Sun at one focus"""
    a, e, peri, _ = PLANETS[k]
    period = YEAR * a ** 1.5              # Kepler: T^2 = a^3
    E = kepler(2 * np.pi * t / period + S["m0"][k], e)
    x = a * (np.cos(E) - e)
    y = a * np.sqrt(1 - e * e) * np.sin(E)
    w = np.radians(peri)
    return (x * np.cos(w) - y * np.sin(w),
            x * np.sin(w) + y * np.cos(w))


def camera(x, y, t):
    """turn and tilt the view, return letter column and row"""
    az = 0.25 * np.sin(0.13 * t)
    tilt = np.radians(TILT + 6 * np.sin(0.21 * t))
    u = x * np.cos(az) - y * np.sin(az)
    v = x * np.sin(az) + y * np.cos(az)
    col = S["cols"] / 2 + SCALE * u
    row = S["mid"] - SCALE * v * np.cos(tilt) / 2   # cells 1:2
    return col, row, v


def splat(acc, col, row, val):
    """add brightness val to the letters under the points"""
    R, C = acc.shape
    c, r = np.round(col).astype(int), np.round(row).astype(int)
    ok = (c >= 0) & (c < C) & (r >= 0) & (r < R)
    val = np.broadcast_to(val, c.shape)[ok]
    np.add.at(acc, (r[ok], c[ok]), val)


# setup: the grid, start positions and the dust, fixed once

def setup(cols, rows):
    rng = np.random.default_rng(109)
    i, j = np.mgrid[0:rows, 0:cols]
    mid = rows / 2 - 1
    S.update(cols=cols, rows=rows, mid=mid,
             m0=rng.uniform(0, 2 * np.pi, len(PLANETS)),
             dx=j - cols / 2, dy=(i - mid) * 2,      # cells 1:2
             ang=np.arctan2((i - mid) * 2, j - cols / 2),
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    acc = np.zeros((R, C))
    back = np.zeros((R, C))          # things behind the Sun
    sx, sy, _ = camera(np.zeros(1), np.zeros(1), t)
    r = np.hypot(S["dx"] - (sx - C / 2),
                 S["dy"] - (sy - S["mid"]) * 2)
    tail = TRAIL * (0.15 + 0.85 * smooth(t / 3))   # orbits draw in

    for k, (a, e, peri, size) in enumerate(PLANETS):
        period = YEAR * a ** 1.5
        n = int(2 * np.pi * a * SCALE * tail * 1.6) + 8
        s = np.linspace(0, 1, n)
        cx, cy, v = camera(*where(k, t - s * tail * period), t)
        glow = 0.75 * (1 - s) ** 1.6
        ring = np.linspace(0, period, 400)       # the whole path
        ox, oy, ov = camera(*where(k, ring), t)
        splat(acc, ox[ov <= 0], oy[ov <= 0], 0.05)
        splat(back, ox[ov > 0], oy[ov > 0], 0.05)
        far = v > 0
        splat(acc, cx[~far], cy[~far], glow[~far])
        splat(back, cx[far], cy[far], glow[far])
        ox, oy = np.mgrid[-2:3, -2:3]
        disc = np.hypot(ox, oy * 2) <= 2 * size
        bx, by = ox[disc].ravel(), oy[disc].ravel()
        hx, hy = cx[0] + bx, cy[0] + by * 0.5
        dest = back if far[0] else acc
        splat(dest, hx, hy, 1.4)

    # the Sun: a bright disc that hides what is behind it
    rim = 0.12 * np.sin(6 * S["ang"] + 0.8 * t)
    rim += 0.08 * np.sin(11 * S["ang"] - 1.3 * t)
    corona = np.exp(-np.maximum(r - SUN, 0) / (2.2 + 2.2 * rim))
    sun = np.where(r < SUN, 2.8 - 0.8 * r / SUN, 0.9 * corona)
    acc = acc + np.where(r < SUN, 0, back) + sun

    lum = 1 - np.exp(-1.5 * acc)                 # soft tone map
    lum = lum * smooth(t / 1.2)               # the scene fades in
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    dust = np.zeros((R, C, 3))
    pale = np.array([255, 210, 170])
    dust[r_, c_] = pale * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.12) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], dust, rgb)

    hud = ["law: T^2 = a^3",
           f"earth years {t / YEAR:5.2f}",
           f"mercury laps {t / (YEAR * 0.387 ** 1.5):5.1f}"]
    return lum, rgb, hud
