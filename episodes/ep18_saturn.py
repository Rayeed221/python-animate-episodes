"""ep 18 - Saturn. Its density is below water: it would float."""
import numpy as np

TITLE = "ASCII Saturn"
DURATION = 24.0
FPS = 30
ACCENT = (255, 214, 80)       # status stripe and time stamp
GLOW = 0.75                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 198, "mode": "space"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

RADIUS = 12.5         # planet radius in rows (cells are 1:2)
TILT = 0.33           # ring opening seen from here (rad)
SWAY = 0.08           # the view rocks by this much (rad)
ROLL = 0.28           # the whole picture leans (rad)
SPIN = 0.45           # planet turns this fast (rad/s)
HOURS = 10.7          # one real Saturn day
SUN = (-0.38, 0.40, 0.84)   # light comes from upper left, in front
# rings in planet radii: inner, outer, opacity, brightness
RINGS = [(1.24, 1.53, 0.30, 0.45), (1.53, 1.95, 0.95, 1.00),
         (2.03, 2.21, 0.62, 0.78), (2.22, 2.27, 0.55, 0.70)]
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep brown -> gold -> cream

def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(40, 22, 4), (170, 115, 25), (255, 214, 80),
            (255, 246, 215)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: the grid, the light and the stars, fixed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    sun = np.array(SUN) / np.linalg.norm(SUN)
    rng = np.random.default_rng(18)
    S.update(cols=cols, rows=rows, i=i, j=j, sun=sun,
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


def ring_table(rho):
    """opacity and brightness of the rings at radius rho"""
    op = np.zeros_like(rho)
    tone = np.zeros_like(rho)
    for a, b, o, v in RINGS:
        inside = (rho >= a) & (rho < b)
        op = np.where(inside, o, op)
        tone = np.where(inside, v, tone)
    grooves = 0.88 + 0.12 * np.sin(rho * 41)
    return op * grooves, tone


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    e = TILT + SWAY * np.sin(0.26 * t)        # ring opening angle
    roll = ROLL + 0.04 * np.sin(0.2 * t + 1)
    x = (S["j"] - C / 2) / (2 * RADIUS)
    y = -(S["i"] - R / 2) / RADIUS
    # undo the lean, so the spin axis points straight up
    X = x * np.cos(roll) + y * np.sin(roll)
    Y = -x * np.sin(roll) + y * np.cos(roll)
    ce, se = np.cos(e), np.sin(e)
    sun = S["sun"]
    # spin axis a = (0, ce, se), tipped toward us by the ring angle
    # angles about it grow counter-clockwise seen from the north

    # the globe: a point on the sphere facing us
    hit = X * X + Y * Y < 1
    zs = np.sqrt(np.clip(1 - X * X - Y * Y, 0, 1))
    lat_s = Y * ce + zs * se             # height over equator
    lat = np.arcsin(np.clip(lat_s, -1, 1))
    psi = np.arctan2(Y * se - zs * ce, X)       # longitude
    spin = SPIN * t
    bands = (0.70 + 0.17 * np.sin(13 * lat)
             + 0.08 * np.sin(31 * lat + 1)
             + 0.04 * np.sin(5 * (psi - spin) + 9 * lat))
    d = np.angle(np.exp(1j * (psi - spin - 0.6)))
    storm = np.exp(-((d * np.cos(lat) / 0.22) ** 2
                     + ((lat - 0.42) / 0.07) ** 2))
    bands = (bands + 0.22 * storm) * (1 - 0.2 * lat_s ** 2)
    mu0 = X * sun[0] + Y * sun[1] + zs * sun[2]
    day = np.clip(mu0, 0, 1) ** 0.8 + 0.22
    # rings shade the globe: follow the sunbeam to the ring plane
    sa = sun[1] * ce + sun[2] * se
    lam = np.clip(-lat_s / sa, 0, None)
    hit_pt = np.stack([X, Y, zs]) + lam * sun[:, None, None]
    op_h, _ = ring_table(np.sqrt((hit_pt ** 2).sum(0)))
    cast = np.where(lat_s < 0, op_h, 0.0)
    shade = bands * day * (1 - 0.7 * cast)
    globe = np.where(hit, 0.8 * shade, 0.0)

    # the rings: where the sight line crosses the ring plane
    zr = -Y * ce / se
    rho = np.sqrt(X * X + Y * Y + zr * zr)
    op, tone = ring_table(rho)
    ang = np.arctan2(Y * se - zr * ce, X)
    omega = 0.45 * np.clip(rho, 1, 3) ** -1.5   # inner runs faster
    wave = 1 + 0.09 * np.sin(3 * (ang - omega * t))
    qs = X * sun[0] + Y * sun[1] + zr * sun[2]
    dark = (qs < 0) & (rho * rho - qs * qs < 1)   # planet shadow
    ring = 1.15 * tone * wave * np.where(dark, 0.12, 1.0)
    seen = (op > 0) & (~hit | (zr > zs))
    lum = np.where(seen, globe * (1 - op) + ring * op, globe)
    lum = 1 - np.exp(-1.7 * lum)
    lum = lum * (0.45 + 0.55 * smooth(t / 1.2))   # fade in
    rgb = palette(lum)

    # twinkling stars fill the empty sky
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3))
    star = np.array([255, 225, 150])
    sky[r_, c_] = star * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.02) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], sky, rgb)

    hud = [f"ring tilt {np.degrees(e):4.1f} deg",
           f"{spin / (2 * np.pi) * HOURS:4.1f} Saturn hours",
           "density 0.69 (water 1.0)"]
    return lum, rgb, hud
