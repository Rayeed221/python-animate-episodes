"""ep 08 - a sunset ocean. Long waves outrun short ones."""
import numpy as np

TITLE = "ASCII Ocean"
DURATION = 24.0
FPS = 30
ACCENT = (255, 110, 180)      # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 58, "mode": "minor"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

G = 9.81              # gravity, metres per second squared
WAVES = 10            # how many waves are added together
LONGEST = 20.0        # longest wave, metres from crest to crest
SHORTEST = 1.5        # shortest wave, metres
STEEP = 0.012         # wave height per metre of wavelength
EYE = 2.0             # camera height above the sea, metres
VIEW = 133.0          # letter columns per radian of view
HORIZON = 0.40        # horizon height, share of the picture
SUN_R = 0.055         # sun radius, radians
SUN_FROM = 0.12       # sun height at the start, radians
SUN_TO = 0.035        # sun height at the end: half under the sea
CALM = 2.5            # seconds for the mirror-calm sea to wake up
RIPPLE = 0.05         # tiny ripples that break up the glare
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: shade -> deep rose, pink glow, white where the sun is

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(40, 8, 32), (175, 50, 115), (255, 125, 180),
            (255, 238, 228)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def turn(a, b, ang):
    """rotate the pair (a, b) by ang, counter-clockwise"""
    c, s = np.cos(ang), np.sin(ang)
    return a * c - b * s, a * s + b * c


def sky(ax, ay, sun, t):
    """how bright the sky is in the direction (ax, ay)"""
    dist = np.hypot(ax, ay - sun)
    glow = 0.08 + 0.24 * np.exp(-np.abs(ay) / 0.14)
    glow = glow + 0.45 * np.exp(-dist / 0.09)
    # two thin clouds, lit from below by the sun
    for h, k in ((0.17, 9.0), (0.25, 6.0)):
        band = np.exp(-((ay - h) / 0.012) ** 2)
        puff = 0.5 + 0.5 * np.sin(k * ax + 0.04 * t + h * 40)
        glow = glow + band * puff * 0.3 * np.exp(-dist / 0.3)
    return np.maximum(glow, smooth((SUN_R - dist) / 0.012))


# setup: the view angle of every letter, and the waves

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    ax = (j + 0.5 - cols / 2) / VIEW              # radians right
    ay = (HORIZON * rows - i - 0.5) * 2 / VIEW    # up, cells 1:2
    rng = np.random.default_rng(58)
    lam = np.geomspace(LONGEST, SHORTEST, WAVES)
    k = 2 * np.pi / lam                           # wavenumber
    head = rng.normal(0, 0.45, WAVES)             # roughly at us
    w3 = (WAVES, 1, 1)
    S.update(cols=cols, rows=rows, ax=ax, ay=ay,
             k=k.reshape(w3),
             kx=(k * np.sin(head)).reshape(w3),
             kz=(-k * np.cos(head)).reshape(w3),  # rolling at us
             w=np.sqrt(G * k).reshape(w3),        # deep water
             amp=(STEEP * lam).reshape(w3),
             ph=rng.uniform(0, 6.3, WAVES).reshape(w3),
             # tiny ripples: each letter of water shivers a little
             rip=rng.uniform(0, 6.3, (4, rows, cols)),
             ripf=rng.uniform(1.5, 4.0, (2, rows, cols)),
             bg=(rng.integers(0, int(0.22 * rows), 70),
                 rng.integers(0, cols, 70),
                 rng.uniform(0, 6.3, 70),
                 rng.uniform(0.8, 2.6, 70)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    # the boat rocks: the horizon tilts and bobs a little
    ax, ay = turn(S["ax"], S["ay"], 0.025 * np.sin(0.45 * t))
    ay = ay + 0.012 * np.sin(0.7 * t + 1.0)
    sun = SUN_FROM + (SUN_TO - SUN_FROM) * t / DURATION

    # the sea: each letter looks down at one patch of water
    d = np.maximum(-ay, 1e-3)                 # angle below horizon
    z = EYE / np.tan(d)                       # distance, metres
    x = ax * z
    foot = z * 2 / VIEW / d                   # metres per letter
    # waves finer than one letter blur out, so far water is calm
    blur = np.exp(-(S["k"] * foot / 2) ** 2)
    wake = 0.1 + 0.9 * smooth((t - 0.3) / CALM)
    a = S["amp"] * blur * wake
    p = S["kx"] * x + S["kz"] * z - S["w"] * t + S["ph"]
    sx = -(a * S["kx"] * np.sin(p)).sum(0)    # slope sideways
    sz = -(a * S["kz"] * np.sin(p)).sum(0)    # slope away from us
    q, f = S["rip"], S["ripf"]
    rip = RIPPLE * wake
    sx = sx + rip * np.sin(f[0] * t + q[0]) * np.sin(q[2])
    sz = sz + rip * np.sin(f[1] * t + q[1]) * np.sin(q[3])

    # a mirror: a facet tilted at us throws the ray higher
    up = np.maximum(d + 2 * sz, 0)
    side = ax + 2 * sx
    mirror = 0.06 + 0.75 * sky(side, up, sun, t)
    mirror *= 1 - 0.5 * smooth((d - 0.42) / 0.14)  # soft bottom
    lum = np.where(ay < 0, mirror, sky(ax, ay, sun, t))
    lum = np.clip(lum, 0, 1) * smooth(t / 1.2)
    rgb = palette(lum)

    # the first stars twinkle in the dark top of the sky
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    star = np.zeros((R, C, 3))
    pink = np.array([255, 200, 225])
    star[r_, c_] = pink * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.12) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], star, rgb)

    fast = np.sqrt(G * LONGEST / (2 * np.pi))
    slow = np.sqrt(G * SHORTEST / (2 * np.pi))
    glints = int(((lum > 0.5) & (ay < 0)).sum())
    hud = [f"sun {np.degrees(sun):4.1f} deg above the sea",
           f"long {fast:.1f} m/s, short {slow:.1f} m/s",
           f"glints on the water {glints:4d}"]
    return lum, rgb, hud
