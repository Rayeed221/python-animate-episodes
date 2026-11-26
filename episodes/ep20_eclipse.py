"""ep 20 - a total eclipse. The Sun is 400x wider, 400x farther."""
import numpy as np

TITLE = "ASCII Total Eclipse"
DURATION = 24.0
FPS = 30
ACCENT = (190, 120, 255)      # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 240, "mode": "space"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

SUN = 0.42        # radius of the Sun's disc, world units
MOON = 1.05       # Moon radius as a share of the Sun's
SLOW = 0.010      # moon speed at totality (units/s)
FAST = 0.00025    # how much faster it moves far from totality
MID = 12.5        # time of totality, seconds
TILT = 0.12       # the moon's path is slightly tilted
SCALE = 46.0      # columns per world unit
S = {}            # scene data, built once in setup()

# corona streamers: angle, width, strength (equator is longest)
STREAM = [(0.05, 0.20, 1.0), (3.20, 0.22, 0.95), (0.75, 0.12, 0.5),
          (2.45, 0.12, 0.45), (3.90, 0.14, 0.5), (5.55, 0.13, 0.5),
          (1.57, 0.30, 0.3), (4.71, 0.30, 0.3)]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: night violet -> lilac -> white

def palette(lum):
    xs = [0.0, 0.25, 0.6, 1.0]
    cols = [(14, 4, 34), (110, 50, 200), (200, 150, 255),
            (255, 250, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def moon_edge(phi):
    """the rim has mountains: they make Baily's beads"""
    return MOON * SUN * (1 + 0.012 * np.sin(9 * phi + 1.0)
                         + 0.009 * np.sin(17 * phi + 2.0))


def moon_pos(t):
    """the Moon slides left across the Sun, slowest at totality"""
    u = t - MID
    d = -(SLOW * u + FAST * u ** 3)
    return d, TILT * d


# setup: the grid, the stars and a few sample points on the Sun

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(20)
    k = np.arange(300) + 0.5
    rad, ang = np.sqrt(k / 300) * SUN, k * 2.39996
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE,      # cells are 1:2
             sx=rad * np.cos(ang), sy=rad * np.sin(ang),
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = smooth(t / 1.2)                      # the scene fades in
    mx, my = moon_pos(t)
    # how much of the Sun is still showing (sample points)
    pa = np.arctan2(S["sy"] - my, S["sx"] - mx)
    pd = np.hypot(S["sx"] - mx, S["sy"] - my)
    vis = float(np.mean(pd > moon_edge(pa)))

    x, y = S["x"], S["y"]
    r = np.hypot(x, y)
    rn = r / SUN                             # in Sun radii
    phi = np.arctan2(y, x)
    md = np.hypot(x - mx, y - my)
    in_moon = md < moon_edge(np.arctan2(y - my, x - mx))

    # the Sun's disc, darker at the edge
    rho = np.clip(rn, 0, 1)
    disc = (rn < 1.0) * (1.0 - 0.4 * (1 - np.sqrt(1 - rho ** 2)))
    # glare round a Sun that is mostly showing
    glare = 0.3 * np.sqrt(vis) * np.exp(-(rn - 1) * 4.0)
    glare = glare * (rn >= 1)

    # the corona: only seen once the Sun is nearly covered
    cor = 0.9 * np.maximum(rn, 1) ** -3.4
    for a, w, amp in STREAM:
        da = np.angle(np.exp(1j * (phi - a)))
        cor = cor + 0.55 * amp * np.exp(-(da / w) ** 2) \
            * np.maximum(rn, 1) ** -1.9
    cv = smooth((0.06 - vis) / 0.06) ** 1.5
    corona = (rn >= 1) * (1 - np.exp(-3.2 * cor * cv)) \
        * np.clip((3.0 - rn) / 0.9, 0, 1)

    lum = np.maximum(np.maximum(disc, glare), corona)
    # diamond ring: a blaze where the last sliver of Sun shows
    n = np.hypot(mx, my) + 1e-9
    px, py = -mx / n * SUN, -my / n * SUN
    ds = np.exp(-vis / 0.012) * smooth(vis / 0.0015)
    dp = np.hypot(x - px, y - py)
    bloom = 0.9 * ds * np.exp(-(dp / 0.09) ** 2)
    lum = np.maximum(lum, bloom)
    # the Moon is black, with a faint violet edge so it reads
    lum = np.where(in_moon, 0.0, lum)
    lum = lum * (0.5 + 0.5 * k)
    rgb = palette(lum)
    edge = in_moon & (md > 0.93 * moon_edge(np.arctan2(y - my,
                                                        x - mx)))
    lum = np.where(edge, np.maximum(lum, 0.06), lum)
    rgb = np.where(edge[..., None], np.array([60, 26, 110]), rgb)

    # twinkling stars fill the empty sky
    r_, c_, ph, fq = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fq + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.25 * tw ** 2
    sky = np.zeros((R, C, 3))
    dust = np.array([200, 170, 255])
    sky[r_, c_] = dust * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.1) & (bg > 0) & ~in_moon
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], sky, rgb)

    hud = [f"moon covers {100 * (1 - vis):3.0f} % of the Sun",
           "corona shows" if cv > 0.05 else "corona hidden",
           "400 x wider, 400 x farther"]
    return lum, rgb, hud
