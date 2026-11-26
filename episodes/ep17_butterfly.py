"""ep 17 - a butterfly. Its colour comes from tiny wing scales."""
import numpy as np

TITLE = "ASCII Butterfly"
DURATION = 24.0
FPS = 30
ACCENT = (255, 110, 180)      # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 185, "mode": "minor"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

BEAT = 1.6        # wing beats per second (slowed down to be seen)
OPEN = 0.10       # wing angle when spread flat, radians
RAISED = 1.20     # wing angle when lifted up, radians
SCALE = 46.0      # columns per world unit
MOTES = 36        # specks of pollen drifting past
S = {}            # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: brightness -> deep rose, pink, near white

def palette(lum):
    xs = [0.0, 0.3, 0.65, 1.0]
    cols = [(60, 8, 40), (190, 50, 120), (255, 110, 180),
            (255, 240, 250)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def blob(u, v, cx, cy, a, b, tilt):
    """1.0 on the rim of a tilted ellipse, smaller inside"""
    p = (u - cx) * np.cos(tilt) + (v - cy) * np.sin(tilt)
    q = -(u - cx) * np.sin(tilt) + (v - cy) * np.cos(tilt)
    return np.hypot(p / a, q / b)


# setup: the grid and the pollen, fixed once

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(17)
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) / SCALE,
             y=-(i - rows / 2) * 2 / SCALE,      # cells are 1:2
             mote=(rng.uniform(-1.3, 1.3, MOTES),
                   rng.uniform(0, 2.4, MOTES),
                   rng.uniform(0.04, 0.12, MOTES),
                   rng.uniform(0, 6.3, MOTES)),
             bg=(rng.integers(0, rows, 80),
                 rng.integers(0, cols, 80),
                 rng.uniform(0, 6.3, 80),
                 rng.uniform(0.8, 2.6, 80)))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = smooth(t / 1.2)                      # the scene fades in
    # the wings hinge on the body: seen from above, a wing raised
    # by angle a looks cos(a) as wide
    w = 2 * np.pi * BEAT * t
    ang = OPEN + (RAISED - OPEN) * (0.5 - 0.5 * np.cos(w))
    squash = np.cos(ang)
    # the butterfly drifts in a slow loop and banks into the turn
    cx, cy = 0.16 * np.sin(0.37 * t), 0.1 * np.sin(0.53 * t + 1)
    cy = cy - 0.035 * np.sin(w)              # bobs with each beat
    roll = 0.2 * np.cos(0.37 * t)
    dx, dy = S["x"] - cx, S["y"] - cy
    u = dx * np.cos(roll) - dy * np.sin(roll)
    v = dx * np.sin(roll) + dy * np.cos(roll)
    ua = np.abs(u) / squash                  # both wings the same

    # one wing: a long forewing and a rounder hindwing
    fore = blob(ua, v, 0.52, 0.36, 0.62, 0.27, 0.55)
    hind = blob(ua, v, 0.36, -0.34, 0.40, 0.30, -0.45)
    g = np.minimum(fore, hind)
    inside = smooth((1.0 - g) / 0.08)
    a = np.arctan2(v, ua)
    veins = np.exp(-(np.sin(7 * a) / 0.16) ** 2)
    rim = smooth((g - 0.78) / 0.12)          # dark edge band
    dots = smooth((np.cos(26 * a) - 0.75) / 0.2) * rim
    eye = 1 - smooth((blob(ua, v, 0.36, -0.36, 0.1, 0.1, 0) - 0.5)
                     / 0.4)
    wing = 0.8 - 0.25 * (g ** 2) - 0.3 * veins * (1 - rim)
    wing = wing - 0.45 * rim + 0.7 * dots + 0.5 * eye
    lum = inside * np.clip(wing, 0, 1) * (0.7 + 0.3 * squash)

    # the body and the head
    body = np.hypot(u / 0.05, (v + 0.02) / 0.42)
    head = np.hypot(u / 0.065, (v - 0.46) / 0.065)
    lum = np.maximum(lum, 0.9 * (1 - smooth((np.minimum(body, head)
                                             - 0.8) / 0.4)))
    # two curled antennae, drawn as dots along a curve
    q = np.linspace(0, 1, 40)
    for s in (-1, 1):
        au = s * (0.03 + 0.26 * q ** 1.3)
        av = 0.5 + 0.42 * q - 0.12 * q ** 2
        sx = cx + au * np.cos(roll) + av * np.sin(roll)
        sy = cy - au * np.sin(roll) + av * np.cos(roll)
        col = np.round(C / 2 + sx * SCALE).astype(int)
        row = np.round(R / 2 - sy * SCALE / 2).astype(int)
        ok = (col > 0) & (col < C - 1) & (row > 0) & (row < R - 1)
        lum[row[ok], col[ok]] = np.maximum(
            lum[row[ok], col[ok]], 0.75)

    # pollen drifts up through the picture
    mx, my, mv, mp = S["mote"]
    py = (my + mv * t) % 2.4 - 1.2
    px = mx + 0.08 * np.sin(1.3 * t + mp)
    col = np.round(C / 2 + px * SCALE).astype(int)
    row = np.round(R / 2 - py * SCALE / 2).astype(int)
    ok = (col > 0) & (col < C - 1) & (row > 0) & (row < R - 1)
    lum[row[ok], col[ok]] = np.maximum(lum[row[ok], col[ok]], 0.45)

    lum = np.clip(lum, 0, 1) * (0.5 + 0.5 * k)
    rgb = palette(lum)

    # twinkling dust fills the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.25 * tw ** 2
    sky = np.zeros((R, C, 3))
    dust = np.array([230, 150, 200])
    sky[r_, c_] = dust * (0.3 + 0.7 * tw[:, None])
    show = (lum < 0.1) & (bg > 0)
    lum = np.where(show, bg, lum)
    rgb = np.where(show[..., None], sky, rgb)

    hud = [f"wing angle {np.degrees(ang):3.0f} deg",
           f"seen width {100 * squash:3.0f} %",
           f"beat {BEAT} per s, slowed"]
    return lum, rgb, hud
