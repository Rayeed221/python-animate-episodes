"""ep 07 - a donut of letters. Two circles make a torus."""
import numpy as np

TITLE = "ASCII Donut"
DURATION = 24.0
FPS = 30
ACCENT = (100, 235, 140)      # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 47, "mode": "bright"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

RING = 2.0            # big circle: the middle of the tube
TUBE = 0.9            # small circle: how fat the tube is
NU, NV = 90, 320      # points round the tube, round the ring
CAM = 10.0            # how far away the camera sits
SCALE = 13.0          # letter columns per unit
TILT = 0.55           # tumble speed, radians per second
SPIN = 0.35           # spin speed, counter-clockwise on screen
BUILD = 2.5           # seconds for the circle to sweep the ring
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: shade -> green glow, white where the light hits hardest

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(5, 45, 25), (40, 170, 90), (130, 245, 160),
            (240, 255, 240)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def turn(a, b, ang):
    """rotate the pair (a, b) by ang, counter-clockwise"""
    c, s = np.cos(ang), np.sin(ang)
    return a * c - b * s, a * s + b * c


# setup: one small circle, swept round one big circle

def setup(cols, rows):
    u = np.linspace(0, 2 * np.pi, NU, endpoint=False)  # round tube
    v = np.linspace(0, 2 * np.pi, NV, endpoint=False)  # round ring
    u, v = [g.ravel() for g in np.meshgrid(u, v)]
    # the surface normal points out of the tube
    nx, ny = np.cos(u) * np.cos(v), np.cos(u) * np.sin(v)
    nz = np.sin(u)
    # a point = ring centre + tube radius along the normal
    d = RING + TUBE * np.cos(u)
    px, py, pz = d * np.cos(v), d * np.sin(v), TUBE * np.sin(u)
    light = np.array([-0.45, 0.6, -0.66])   # upper left, our side
    rng = np.random.default_rng(7)
    S.update(cols=cols, rows=rows, v=v, p=(px, py, pz),
             n=(nx, ny, nz), light=light / np.linalg.norm(light),
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


def place(xyz, a, b):
    """tumble round the x axis by a, then spin on screen by b"""
    x, y, z = xyz
    y, z = turn(y, z, a)
    x, y = turn(x, y, b)
    return x, y, z


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    a, b = 1.0 + TILT * t, SPIN * t
    x, y, z = place(S["p"], a, b)
    nx, ny, nz = place(S["n"], a, b)

    # one light: a surface facing it is bright, turned away is dim
    lx, ly, lz = S["light"]
    lam = np.clip(nx * lx + ny * ly + nz * lz, 0, 1)
    shade = 0.1 + 0.72 * lam + 0.25 * lam ** 12

    # the small circle sweeps round the ring and leaves a donut
    sweep = 2 * np.pi * (0.15 + 0.85 * smooth(t / BUILD))
    edge = np.exp(-((sweep - S["v"]) / 0.12) ** 2)
    edge = edge * (1 - smooth((t - BUILD) / 0.8))
    shade = np.maximum(shade, 0.95 * edge)
    keep = S["v"] <= sweep

    # perspective: near points spread out, far points bunch up
    f = CAM / (CAM + z)
    col = np.round(C / 2 + x * f * SCALE).astype(int)
    row = np.round(R / 2 - y * f * SCALE * 0.5).astype(int)  # 1:2
    keep &= (col >= 0) & (col < C) & (row >= 0) & (row < R)

    # z-buffer: paint far to near, so the nearest point wins
    order = np.argsort(-z[keep])
    cell = (row * C + col)[keep][order]
    lum = np.zeros(R * C)
    hit = np.zeros(R * C, bool)
    lum[cell] = shade[keep][order]
    hit[cell] = True
    lum = np.clip(lum, 0, 1).reshape(R, C) * smooth(t / 1.2)
    hit = hit.reshape(R, C)
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3))
    dust = np.array([170, 235, 190])
    sky[r_, c_] = dust * (0.3 + 0.7 * tw[:, None])
    lum = np.where(hit, lum, bg)
    rgb = np.where(hit[..., None], rgb, sky)

    hud = [f"tumble {np.degrees(a) % 360:5.1f} deg",
           f"spin {np.degrees(b) % 360:5.1f} deg",
           f"{NU * NV:,} points, {int(hit.sum()):,} seen"]
    return lum, rgb, hud
