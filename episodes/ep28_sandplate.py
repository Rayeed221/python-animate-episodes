"""ep 28 - sand on a singing plate. It rests on the still lines."""
import numpy as np

TITLE = "ASCII Singing Plate"
DURATION = 24.0
FPS = 30
ACCENT = (255, 214, 70)       # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 371, "mode": "bright"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

GRAINS = 9000        # grains of sand on the plate
HALF = 26.0          # half the plate's height, in rows
KICK = 0.011         # how far a shaking spot throws a grain
STEPS = 4            # bounces worked out per video frame
GAIN = 0.36          # how bright piled-up sand looks
# each tone: (n, m, sign) for the shape the plate vibrates in
TONES = [(1, 4, -1), (2, 5, 1), (3, 5, -1), (2, 7, 1), (4, 7, -1)]
HOLD = 4.8           # seconds each tone plays
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: dark brass -> golden sand -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(40, 26, 6), (170, 120, 30), (255, 214, 70),
            (255, 250, 225)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def shape(x, y, tone):
    """how far each spot of the plate swings, -2 .. 2"""
    n, m, sign = tone
    a, b = np.pi * (x + 1) / 2, np.pi * (y + 1) / 2
    return (np.cos(n * a) * np.cos(m * b)
            + sign * np.cos(m * a) * np.cos(n * b))


def which(t):
    return min(int(t / HOLD), len(TONES) - 1)


# setup: shake the sand once, keep where every grain is

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows, i=i, j=j)
    rng = np.random.default_rng(28)
    p = rng.uniform(-1, 1, (GRAINS, 2))
    frames = int(DURATION * FPS) + 1
    track = np.zeros((frames, GRAINS, 2), np.float16)
    still = np.zeros(frames)
    for k in range(frames):
        tone = TONES[which(k / FPS)]
        for _ in range(STEPS):
            swing = np.abs(shape(p[:, 0], p[:, 1], tone))
            hop = rng.normal(0, 1, p.shape) * KICK
            p = p + hop * swing[:, None]
            p = np.where(p > 1, 2 - p, p)    # bounce off the rim
            p = np.where(p < -1, -2 - p, p)
        track[k] = p
        swing = np.abs(shape(p[:, 0], p[:, 1], tone))
        still[k] = (swing < 0.15).mean()
    S["track"], S["still"] = track, still
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# plate coordinates -> screen cells, with a slow tilt

def to_screen(x, y, turn, zoom):
    c, s = np.cos(turn), np.sin(turn)
    u, v = c * x - s * y, s * x + c * y
    col = S["cols"] / 2 + u * HALF * 2 * zoom
    row = S["rows"] / 2 - 1 - v * HALF * zoom
    return np.round(col).astype(int), np.round(row).astype(int)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = min(int(round(t * FPS)), len(S["track"]) - 1)
    turn = 0.05 * np.sin(0.21 * t)           # slow camera tilt
    zoom = 1.0 + 0.03 * np.sin(0.33 * t)     # and breathing
    sand = np.zeros((R, C))
    for kk in (k - 1, k, k + 1):             # blur 3 frames
        kk = min(max(kk, 0), len(S["track"]) - 1)
        p = S["track"][kk].astype(float)
        col, row = to_screen(p[:, 0], p[:, 1], turn, zoom)
        ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
        np.add.at(sand, (row[ok], col[ok]), 1 / 3)
    lum = 1 - np.exp(-GAIN * sand)
    lum = lum * (0.6 + 0.4 * smooth(t / 1.2))

    # back to plate coordinates for every cell, to draw the plate
    c, s = np.cos(-turn), np.sin(-turn)
    u = (S["j"] - C / 2) / (HALF * 2 * zoom)
    v = -(S["i"] - R / 2 + 1) / (HALF * zoom)
    x, y = c * u - s * v, s * u + c * v
    on = (np.abs(x) <= 1) & (np.abs(y) <= 1)
    rim = on & (np.maximum(np.abs(x), np.abs(y)) > 0.975)
    tone = TONES[which(t)]
    hum = np.abs(shape(x, y, tone) * np.sin(9 * t)) * on
    plate = 0.05 + 0.03 * hum                # the plate shimmers
    lum = np.where(on, np.maximum(lum, plate), lum)
    lum = np.where(rim, np.maximum(lum, 0.3), lum)
    rgb = palette(lum)

    # twinkling dust fills the dark room around the plate
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.3 * tw ** 2
    room = (lum < 0.1) & ~on
    lum = np.where(room, np.maximum(bg, lum), lum)
    rgb = np.where(room[..., None], palette(lum), rgb)

    n, m, _ = tone
    hud = [f"tone {which(t) + 1} of {len(TONES)}  (n={n}, m={m})",
           f"sand on still lines {S['still'][k] * 100:3.0f}%",
           f"lines get finer as pitch rises"]
    return lum, rgb, hud
