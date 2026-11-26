"""ep 13 - the Mandelbrot set. One rule: z becomes z*z + c."""
import numpy as np

TITLE = "ASCII Mandelbrot Zoom"
DURATION = 24.0
FPS = 30
ACCENT = (190, 100, 255)      # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 122, "mode": "dark"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

START = (-0.65, 0.0)  # centre of the first view
WIDTH = 3.0           # how much of the plane fits across, at first
TARGET = (-1.94077, 0.0)   # a tiny copy, out on the spike
ZOOM = 800.0          # how far we zoom in by the end
SWAY = 0.12           # camera sway, radians
BANDS = 0.25          # how tight the colour bands are
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep violet -> purple -> white at the edge of the set

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(25, 5, 45), (110, 40, 190), (190, 100, 255),
            (245, 230, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def zoom_at(t):
    """how many times bigger than the first view, at time t"""
    p = smooth((t - 1.0) / 13.0)          # the dive takes 13 s
    drift = 1 + 0.2 * smooth((t - 14.0) / 10.0)   # then creep in
    return ZOOM ** p * drift


def escape(c, steps):
    """iterate z = z*z + c; return a smooth escape count or -1"""
    z = np.zeros_like(c)
    out = np.full(c.shape, -1.0)
    live = np.arange(c.size)
    zf, cf = z.ravel(), c.ravel()
    for n in range(steps):
        zf[live] = zf[live] ** 2 + cf[live]
        gone = np.abs(zf[live]) > 16.0
        if gone.any():
            idx = live[gone]
            lz = np.log(np.abs(zf[idx]))
            out.ravel()[idx] = n + 1 - np.log2(lz)  # smooth count
            live = live[~gone]
        if live.size == 0:
            break
    return out


# setup: the letter grid and the twinkling dust, fixed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    # two samples per letter, top and bottom half (cells are 1:2)
    u = (j - cols / 2 + 0.5) / cols
    v = np.stack([-(i - rows / 2 + 0.25), -(i - rows / 2 + 0.75)])
    v = v * 2 / cols
    edge = np.minimum(np.minimum(i, rows - 1 - i) / 6.0,
                      np.minimum(j, cols - 1 - j) / 10.0)
    rng = np.random.default_rng(121)
    S.update(cols=cols, rows=rows, u=u, v=v,
             vignette=smooth(edge),
             bg=(rng.integers(0, rows, 90),
                 rng.integers(0, cols, 90),
                 rng.uniform(0, 6.3, 90),
                 rng.uniform(0.8, 2.6, 90)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    zoom = zoom_at(t)
    width = WIDTH / zoom
    # the centre slides to the target a little ahead of the zoom
    pull = 1.0 - zoom ** -1.3
    cx = START[0] + (TARGET[0] - START[0]) * pull
    cy = START[1] + (TARGET[1] - START[1]) * pull
    a = SWAY * np.sin(0.25 * t)     # + is counter-clockwise
    u, v = S["u"] * width, S["v"] * width
    x = u * np.cos(a) - v * np.sin(a)
    y = u * np.sin(a) + v * np.cos(a)
    steps = int(90 + 55 * np.log10(zoom))
    nu = escape(cx + x + 1j * (cy + y), steps)

    inside = nu < 0
    nu = np.where(inside, 0.0, nu)
    # far from the set escapes fast (dim), near it slow (bright)
    floor = 3.0 + 3.5 * np.log10(zoom)
    near = np.log(np.maximum(nu, floor) / floor)
    near = np.clip(near / np.log(steps * 0.3 / floor), 0, 1)
    band = 0.75 + 0.25 * np.cos(BANDS * nu - 1.4 * t)
    lum = near ** 1.3 * band
    lum = np.where(inside, 0.2, lum).mean(0)   # inside: dim
    lum = lum * S["vignette"] * smooth(t / 1.2)  # fade in
    lum = np.clip(lum * 1.3, 0, 1)
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    dust = np.zeros((R, C, 3))
    pale = np.array([200, 170, 255])
    dust[r_, c_] = pale * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.12) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], dust, rgb)

    hud = ["rule: z = z*z + c",
           f"zoom {zoom:9,.0f}x",
           f"steps per letter {steps}"]
    return lum, rgb, hud
