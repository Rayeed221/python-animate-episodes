"""ep 32 - ants find the shortest path. No ant knows the way."""
import numpy as np

TITLE = "ASCII Ant Trail"
DURATION = 24.0
FPS = 30
ACCENT = (255, 80, 70)        # status stripe and time stamp
GLOW = 0.8                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 433, "mode": "minor"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

ANTS = 150           # ants walking between nest and food
SPEED = 46.0         # how far an ant walks per second
BEND = (8.0, 56.0)   # how far each route swings out: short, long
MID = 46             # column of the nest and the food
DROP = 0.06          # scent an ant leaves on every point
FADE = 0.18          # share of the scent that dries up per second
LOVE = 2.0           # how strongly ants follow the stronger scent
PTS = 200            # points along each route
HZ = 30              # steps per second worked out in setup
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: dark soil -> ant red -> crumb white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(30, 6, 6), (160, 30, 25), (255, 80, 70),
            (255, 236, 226)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def route(bend, sign):
    """a curve from the nest (bottom) up to the food (top)"""
    s = np.linspace(0, 1, 2000)
    x = MID + sign * bend * np.sin(np.pi * s)
    y = 110 - 96 * s                 # y in half rows, 2 per row
    step = np.hypot(np.diff(x), np.diff(y))
    walked = np.concatenate([[0], np.cumsum(step)])
    even = np.linspace(0, walked[-1], PTS)
    return (np.interp(even, walked, x),
            np.interp(even, walked, y), walked[-1])


def choose(rng, scent):
    """pick a route, the stronger scent wins more often"""
    w = (1 + scent) ** LOVE
    return int(rng.random() < w[1] / w.sum())


# setup: let the colony work once, keep every ant's path

def setup(cols, rows):
    S.update(cols=cols, rows=rows)
    rng = np.random.default_rng(32)
    S["ways"] = [route(BEND[0], -1), route(BEND[1], 1)]
    size = np.array([w[2] for w in S["ways"]])
    scent = np.zeros((2, PTS))
    way = rng.integers(0, 2, ANTS)
    s = np.zeros(ANTS)                     # 0 nest .. 1 food
    home = np.zeros(ANTS, bool)            # carrying food back?
    wait = rng.uniform(0, 3, ANTS)         # ants leave in turn
    pace = rng.uniform(0.85, 1.15, ANTS)
    steps = int((DURATION + 1) * HZ) + 1
    S["log"] = np.zeros((steps, 3, ANTS), np.float32)
    S["scent"] = np.zeros((steps, 2, PTS), np.float32)
    S["trips"] = np.zeros(steps, int)
    trips = 0
    for k in range(steps):
        S["log"][k] = way, s, home
        S["scent"][k], S["trips"][k] = scent, trips
        go = wait <= 0
        wait = wait - 1 / HZ
        ds = SPEED * pace / size[way] / HZ
        s = np.where(go, s + np.where(home, -ds, ds), s)
        i = np.clip((s * (PTS - 1)).astype(int), 0, PTS - 1)
        drop = DROP * ds * PTS            # same per point walked
        np.add.at(scent, (way[go], i[go]), drop[go])
        scent *= 1 - FADE / HZ
        for a in np.nonzero(go & ((s >= 1) | (s <= 0)))[0]:
            end = 0 if s[a] <= 0 else 1    # at nest or at food
            trips += int(end == 0 and home[a])
            home[a], s[a] = end == 1, end
            near = scent[:, -8:] if end else scent[:, :8]
            way[a] = choose(rng, near.mean(1))
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


def splat(acc, x, y, w):
    col, row = np.round(x).astype(int), np.round(y / 2).astype(int)
    R, C = acc.shape
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    np.add.at(acc, (row[ok], col[ok]), w[ok])


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    k = int(round((t + 1) * HZ))
    drift = 1.5 * np.sin(0.25 * t)           # camera sways
    trail = np.zeros((R, C))
    for n, (x, y, _) in enumerate(S["ways"]):
        sc = S["scent"][k, n].astype(float)
        for off in (-0.8, 0.8):              # a trail 2 wide
            splat(trail, x + off + drift, y, 0.5 * sc)
    lum = 0.75 * (1 - np.exp(-0.12 * trail))
    ghost = np.zeros((R, C))                 # both routes, faint
    for x, y, _ in S["ways"]:
        splat(ghost, x + drift, y, np.ones(PTS))
    lum = np.maximum(lum, np.minimum(ghost, 1) * 0.14)

    # every ant: a body, and a white crumb on the way home
    ants = np.zeros((R, C))
    crumb = np.zeros((R, C))
    way, s, home = S["log"][k].astype(float)
    way = way.astype(int)
    wob = np.sin(7 * s + np.arange(len(s))) * 1.2
    for n, (x, y, _) in enumerate(S["ways"]):
        me = way == n
        i = np.clip(s[me] * (PTS - 1), 0, PTS - 1).astype(int)
        ax, ay = x[i] + wob[me] + drift, y[i]
        splat(ants, ax, ay, np.ones(me.sum()))
        back = np.where(home[me] > 0, 1.0, -1.0)
        splat(ants, ax, ay - 2 * back, 0.6 * np.ones(me.sum()))
        splat(crumb, ax, ay + 2 * back, home[me])
    lum = np.maximum(lum, np.minimum(ants, 1) * 0.72)
    lum = np.maximum(lum, np.minimum(crumb, 1) * 0.97)

    # the nest mound below and the food pile on top
    i, j = np.mgrid[0:R, 0:C]
    dx = (j - MID - drift) / 9
    nest = np.exp(-dx ** 2 - ((i - 57) / 2.2) ** 2)
    food = np.exp(-dx ** 2 * 3 - ((i - 6) / 1.3) ** 2)
    grain = 0.75 + 0.25 * np.sin(i * 3.1 + j * 1.7) ** 2
    lum = np.maximum(lum, 0.55 * nest * grain)
    lum = np.maximum(lum, (0.95 * food * grain) ** 0.8)
    lum = lum * (0.45 + 0.55 * smooth(t / 1.2))   # fade in
    rgb = palette(lum)

    # twinkling dust fills the dark soil
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.3 * tw ** 2
    empty = lum < 0.1
    lum = np.where(empty, np.maximum(bg, lum), lum)
    rgb = np.where(empty[..., None], palette(lum), rgb)

    short = (way == 0).mean() * 100
    long_ = S["ways"][1][2] / S["ways"][0][2]
    hud = [f"ants on short way {short:3.0f}%",
           f"long way is {long_:.1f}x longer",
           f"food trips home {S['trips'][k]:,}"]
    return lum, rgb, hud
