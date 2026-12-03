"""ep 30 - a Galton board. Coin flips pile up into a bell curve."""
import numpy as np

TITLE = "ASCII Galton Board"
DURATION = 24.0
FPS = 30
ACCENT = (255, 140, 50)       # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 401, "mode": "bright"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

BALLS = 600          # balls waiting in the hopper
ROWS = 12            # rows of pegs: 12 bounces, left or right
GAP = 8              # columns between two pegs in a row
HOP = 0.11           # seconds from one row of pegs to the next
DROP = 80.0          # gravity under the pegs, rows per second^2
TOP = 11             # screen row of the first peg
FLOOR = 55           # screen row of the bottom of the bins
WIDE = 7             # balls side by side in one bin
LAST = 17.5          # when the last ball leaves the hopper
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: dark copper -> orange -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(40, 16, 4), (180, 80, 20), (255, 140, 50),
            (255, 245, 225)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: flip every coin once and remember where each ball lands

def setup(cols, rows):
    mid = cols // 2
    S.update(cols=cols, rows=rows, mid=mid)
    rng = np.random.default_rng(30)
    right = rng.integers(0, 2, (BALLS, ROWS))   # 1 = bounce right
    pos = np.zeros((BALLS, ROWS + 1))
    pos[:, 1:] = np.cumsum(right, 1)            # rights so far
    S["px"] = mid + (pos - np.arange(ROWS + 1) / 2) * GAP
    b = pos[:, -1].astype(int)                  # bin 0 .. 12
    order = np.zeros(BALLS, int)
    for i in range(ROWS + 1):                   # place in its bin
        order[b == i] = np.arange((b == i).sum())
    spot = np.array([0, -1, 1, -2, 2, -3, 3])
    S["bin"] = b
    S["gx"] = mid + (b - ROWS / 2) * GAP + spot[order % WIDE]
    S["gy"] = FLOOR - order // WIDE
    S["shade"] = rng.uniform(0.62, 0.86, BALLS)
    share = np.arange(BALLS) / BALLS            # release order
    S["t0"] = -1.2 + (LAST + 1.2) * share ** 0.85
    # the hopper: a funnel whose cells empty from the top down
    hr, hc = np.mgrid[1:TOP - 2, 0:cols]
    half = 1 + (TOP - 3 - hr) * 3.4
    inside = np.abs(hc - mid) <= half
    keep = np.lexsort((np.abs(hc - mid)[inside], -hr[inside]))
    S["hop"] = (hr[inside][keep], hc[inside][keep])
    S["wall"] = (np.abs(np.abs(hc - mid) - half - 1) < 0.5)
    S["wall_rc"] = (hr[S["wall"]], hc[S["wall"]])
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# where every ball is at time t (x, y in cells) and if it moves

def where(t):
    age = t - S["t0"]
    px = S["px"]
    k = np.clip((age // HOP).astype(int), 0, ROWS - 1)
    f = np.clip(age / HOP - k, 0, 1)
    n = np.arange(BALLS)
    x = px[n, k] + (px[n, k + 1] - px[n, k]) * smooth(f)
    y = TOP - 1 + 2 * (k + f) - 1.2 * np.sin(np.pi * f)
    a = age - ROWS * HOP                        # under the pegs
    fall = a > 0
    ya = TOP - 1 + 2 * ROWS + 2 / HOP * a + 0.5 * DROP * a * a
    xa = px[:, -1] + (S["gx"] - px[:, -1]) * smooth(a / 0.15)
    landed = fall & (ya >= S["gy"])
    x = np.where(fall, np.where(landed, S["gx"], xa), x)
    y = np.where(fall, np.where(landed, S["gy"], ya), y)
    return x, y, age >= 0, landed


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C, mid = S["rows"], S["cols"], S["mid"]
    lum = np.zeros((R, C))
    # pegs, bin walls and the floor are dim scenery
    for k in range(ROWS):
        lum[TOP + 2 * k, (mid + (np.arange(k + 1) - k / 2)
                          * GAP).astype(int)] = 0.32
    walls = (mid + (np.arange(ROWS + 2) - 6.5) * GAP).astype(int)
    lum[TOP + 2 * ROWS + 1:FLOOR + 1, walls] = 0.2
    lum[FLOOR + 1, walls[0]:walls[-1] + 1] = 0.26
    lum[S["wall_rc"]] = 0.26

    x, y, out, landed = where(t)
    # balls still waiting fill the hopper from the bottom up
    wait = int((~out).sum())
    r_, c_ = S["hop"]
    n = int(round(len(r_) * wait / BALLS))
    jig = 0.04 * np.sin(7 * t + c_[:n] * 1.3 + r_[:n])
    lum[r_[:n], c_[:n]] = 0.6 + jig

    # stacked balls, then moving balls with a short trail
    gy, gx = S["gy"][landed], S["gx"][landed].astype(int)
    lum[gy, gx] = S["shade"][landed]
    go = out & ~landed
    x0, y0, _, _ = where(t - 0.04)
    for xs, ys, v in ((x0, y0, 0.4), (x, y, 1.0)):
        rr = np.round(ys[go]).astype(int)
        cc = np.round(xs[go]).astype(int)
        ok = (rr >= 0) & (rr < R) & (cc >= 0) & (cc < C)
        np.maximum.at(lum, (rr[ok], cc[ok]), v)

    # the bell curve the coin flips should give, drawn on top
    sd = np.sqrt(ROWS * 0.25) * GAP
    cols = np.arange(walls[0] + 1, walls[-1])
    z = (cols - mid) / sd
    count = landed.sum() * GAP * np.exp(-z * z / 2) / (2.5066 * sd)
    row = np.round(FLOOR - count / WIDE).astype(int)
    show = 0.42 * smooth((t - 7.0) / 2.0)
    ok = (row > TOP + 2 * ROWS) & (lum[row, cols] < show)
    lum[row[ok], cols[ok]] = show
    lum = lum * smooth(0.3 + t / 1.2)
    rgb = palette(lum)

    # twinkling dust in the dark corners
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.1 + 0.25 * tw ** 2
    room = lum < 0.08
    lum = np.where(room, np.maximum(bg, lum), lum)
    rgb = np.where(room[..., None], palette(lum), rgb)

    b = S["bin"][landed]
    hud = [f"dropped {int(out.sum()):3d} of {BALLS}",
           f"middle bin {int((b == 6).sum()):3d}   edges "
           f"{int((b == 0).sum() + (b == 12).sum())}",
           "every peg: 50/50 left or right"]
    return lum, rgb, hud
