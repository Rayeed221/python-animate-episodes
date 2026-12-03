"""ep 33 - pendulum wave. Each swings once more than the last."""
import numpy as np

TITLE = "ASCII Pendulum Wave"
DURATION = 24.0
FPS = 30
ACCENT = (255, 100, 190)      # status stripe and time stamp
GLOW = 0.75                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 449, "mode": "bright"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

N = 15               # pendulums hanging from one bar
FIRST = 16           # swings the longest one makes in 24 s
CYCLE = 24.0         # seconds until they all line up again
PULL = 40.0          # all pulled back the same distance, columns
TOP = 4              # screen row of the first bob
GAP = 3.55           # rows between two bobs
BOB = 3.4            # radius of the longest one's bob, columns
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep plum -> pink -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(40, 6, 30), (170, 40, 120), (255, 100, 190),
            (255, 240, 248)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: the lengths that give 16, 17, 18 ... 30 swings in 24 s

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    S.update(cols=cols, rows=rows, i=i, j=j, mid=cols / 2)
    swings = FIRST + np.arange(N)             # 16 .. 30
    S["freq"] = swings / CYCLE                # swings per second
    # period grows with the square root of length, so a string
    # that swings twice as fast is four times shorter
    S["length"] = (FIRST / swings) ** 2       # longest = 1
    S["row"] = TOP + GAP * np.arange(N)
    # seen from above: shorter strings hang closer to the camera
    S["size"] = BOB * (1.0 + 0.45 * (1 - S["length"]))
    rng = np.random.default_rng(33)
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# where every bob is: all let go together from the same side

def bobs(t):
    return S["mid"] + PULL * np.cos(2 * np.pi * S["freq"] * t)


def stamp(lum, x, row, value, rad):
    d = np.hypot((S["j"] - x) / rad, (S["i"] - row) * 2 / rad)
    np.maximum(lum, value * smooth(1.25 - d), out=lum)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    lum = np.zeros((R, C))
    mid, row = S["mid"], S["row"]
    # the bar they hang from, seen from straight above
    lum[1:R - 1, int(mid)] = 0.3
    x = bobs(t)
    # strings: from the bar out to each bob
    s = np.linspace(0, 1, 90)[:, None]
    lx = mid + (x - mid) * s
    lr = np.broadcast_to(row, lx.shape)
    np.maximum.at(lum, (np.round(lr).astype(int),
                        np.round(lx).astype(int)), 0.42)
    # faint trails: where each bob was a moment ago
    for k, lag in enumerate((0.12, 0.08, 0.04)):
        ox = bobs(t - lag)
        for n in range(N):
            stamp(lum, ox[n], row[n], 0.18 + 0.1 * k,
                  S["size"][n] * 0.8)
    # the wave: a thin line joining the bobs from top to bottom
    rr = np.arange(int(row[0]), int(row[-1]) + 1)
    wx = np.round(np.interp(rr, row, x)).astype(int)
    np.maximum.at(lum, (rr, wx), 0.3)
    # the bobs, with a highlight
    for n in range(N):
        stamp(lum, x[n], row[n], 0.9, S["size"][n])
        stamp(lum, x[n] - 0.7, row[n] - 0.3, 1.0,
              S["size"][n] * 0.4)
    lum = np.clip(lum, 0, 1) * smooth(0.35 + t / 1.2)
    rgb = palette(lum)

    # twinkling dust in the dark corners
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.1 + 0.25 * tw ** 2
    room = lum < 0.08
    lum = np.where(room, np.maximum(bg, lum), lum)
    rgb = np.where(room[..., None], palette(lum), rgb)

    gap = (360 * t / CYCLE) % 360             # neighbour drift
    hud = [f"in step again in {CYCLE - t % CYCLE:4.1f} s",
           f"neighbours {gap:5.1f} deg apart",
           f"swings in 24 s: {FIRST} .. {FIRST + N - 1}"]
    return lum, rgb, hud
