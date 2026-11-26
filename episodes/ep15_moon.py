"""ep 15 - the Moon's phases. One full cycle takes 29.5 days."""
import numpy as np

TITLE = "ASCII Moon Phases"
DURATION = 24.0
FPS = 30
ACCENT = (110, 160, 255)      # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 151, "mode": "space"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

MONTH = 29.53         # days from new moon to new moon
START = 0.50          # phase angle at 0 s (a thin crescent)
END = 5.80            # phase angle at 24 s (a waning crescent)
RADIUS = 19.0         # moon radius in rows (cells are 1:2)
EARTHSHINE = 0.13     # the dark side, lit by sunlight off Earth
LIBRATE = 0.09        # wobble (rad) that shows 59% of the surface
# dark seas (maria): longitude, latitude, size, all in radians
MARIA = [(-0.95, 0.45, 0.30), (-0.55, 0.15, 0.32),
         (-0.10, 0.55, 0.22), (0.30, 0.35, 0.20),
         (0.55, 0.10, 0.24), (0.85, 0.30, 0.16),
         (0.40, -0.25, 0.20), (-0.30, -0.35, 0.18),
         (-0.75, -0.15, 0.14)]
CRATERS = 70          # small bright craters, placed by seed
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep blue -> blue -> moon white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(10, 20, 60), (60, 100, 200), (110, 160, 255),
            (235, 240, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def unit(lon, lat):
    """point on a unit sphere; z points at us"""
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat),
                     np.cos(lat) * np.cos(lon)], -1)


# setup: the grid, the seas and the craters, fixed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(15)
    lon = rng.uniform(-1.5, 1.5, CRATERS)
    lat = np.arcsin(rng.uniform(-0.95, 0.95, CRATERS))
    size = rng.uniform(0.03, 0.08, CRATERS)
    m = np.array(MARIA)
    S.update(cols=cols, rows=rows, i=i, j=j,
             seas=unit(m[:, 0], m[:, 1]), sea_r=m[:, 2],
             pits=unit(lon, lat), pit_r=size,
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


def albedo(p):
    """how bright the ground is at surface points p"""
    a = np.ones(p.shape[0])
    ang = np.arccos(np.clip(p @ S["seas"].T, -1, 1))
    sea = np.exp(-(ang / S["sea_r"]) ** 2).sum(1)
    a -= 0.55 * np.clip(sea, 0, 1)
    ang = np.arccos(np.clip(p @ S["pits"].T, -1, 1)) / S["pit_r"]
    rim = np.exp(-((ang - 1) / 0.35) ** 2).sum(1)
    pit = np.exp(-(ang / 0.6) ** 2).sum(1)
    return np.clip(a + 0.25 * rim - 0.15 * pit, 0.2, 1.2)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    phase = START + (END - START) * t / DURATION
    sun = np.array([np.sin(phase), 0.0, -np.cos(phase)])
    # camera: a slow drift and a gentle breathing zoom
    r = RADIUS * (1 + 0.03 * np.sin(0.3 * t))
    cx = C / 2 + 2.0 * np.sin(0.17 * t)
    cy = R / 2 + 0.8 * np.sin(0.23 * t + 1)
    x = (S["j"] - cx) / (2 * r)
    y = -(S["i"] - cy) / r
    disc = x * x + y * y < 1
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    n = np.stack([x[disc], y[disc], z[disc]], -1)

    # turn the surface a little (libration), then read the map
    w = LIBRATE * np.sin(2 * np.pi * t / 12)
    c, s = np.cos(w), np.sin(w)
    p = n @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    a = albedo(p)

    # moon dust scatters light about evenly, so the full moon
    # looks flat, not like a shaded ball (Lommel-Seeliger law)
    mu0 = n @ sun                     # sun height over the ground
    mu = n[:, 2]                      # our view of the ground
    day = smooth((mu0 + 0.04) / 0.10)
    lit = 2 * np.clip(mu0, 0, 1) / (np.clip(mu0, 0, 1) + mu + 1e-6)
    glow = a * (0.85 * day * np.clip(lit, 0, 1.3) + EARTHSHINE)

    lum = np.zeros((R, C))
    lum[disc] = 1 - np.exp(-1.4 * glow)        # gentle tone map
    lum = lum * (0.45 + 0.55 * smooth(t / 1.2))   # fade in
    rgb = palette(lum)

    # twinkling stars fill the empty sky
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3))
    star = np.array([170, 190, 255])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    show = ~disc & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], sky, rgb)

    days = MONTH * phase / (2 * np.pi)
    frac = (1 - np.cos(phase)) / 2
    side = "waxing" if phase < np.pi else "waning"
    shape = ("crescent" if frac < 0.45 else
             "quarter" if frac < 0.55 else
             "gibbous" if frac < 0.97 else "full")
    if shape == "full":
        side = ""
    hud = [f"day {days:4.1f} of {MONTH}",
           f"lit {frac * 100:3.0f}%",
           f"{side} {shape}".strip()]
    return lum, rgb, hud
