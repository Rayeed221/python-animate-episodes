"""ep 35 - random darts find pi. A quarter of pi lands inside."""
import numpy as np

TITLE = "ASCII Darts for Pi"
DURATION = 24.0
FPS = 30
ACCENT = (180, 140, 255)      # status stripe and time stamp
GLOW = 0.7                    # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 477, "mode": "bright"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

DARTS = 4000         # darts thrown at the board
HW = 36              # half the board width, in columns
HH = 18              # half the board height, in rows (cells 1:2)
MID = 28             # screen row of the board centre
FIRST = 0.6          # when the first dart lands
LAST = 20.0          # when the last dart lands
SPEED = 2.2          # higher = slower start, faster finish
FLASH = 0.35         # seconds a new dart glows white
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: deep violet -> lilac -> near white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(22, 10, 44), (96, 60, 170), (180, 140, 255),
            (248, 242, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: throw every dart once, in order, and note where it hits

def setup(cols, rows):
    mid = cols // 2
    S.update(cols=cols, rows=rows, mid=mid)
    rng = np.random.default_rng(230)
    x, y = rng.uniform(-1, 1, (2, DARTS))   # a square, side 2
    S["inside"] = x * x + y * y < 1         # the circle, radius 1
    S["r"] = np.round(MID - y * HH).astype(int)
    S["c"] = np.round(mid + x * HW).astype(int)
    share = np.arange(1, DARTS + 1) / DARTS
    S["t0"] = FIRST + (LAST - FIRST) * share ** (1 / SPEED)
    S["hits"] = np.cumsum(S["inside"])      # inside so far
    # the board: square edge and circle edge as cell lists
    a = np.linspace(0, 2 * np.pi, 600)
    S["ring"] = (np.round(MID - np.sin(a) * HH).astype(int),
                 np.round(mid + np.cos(a) * HW).astype(int))
    k = np.arange(-HW, HW + 1)
    j = np.arange(-HH, HH + 1)
    S["box"] = (np.r_[k * 0 + MID - HH - 1, k * 0 + MID + HH + 1,
                      j + MID, j + MID],
                np.r_[mid + k, mid + k, j * 0 + mid - HW - 2,
                      j * 0 + mid + HW + 2])
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    lum = np.zeros((R, C))
    # the board is dim scenery: square outside, circle inside
    lum[S["box"]] = 0.3
    lum[S["ring"]] = 0.56

    n = int(np.searchsorted(S["t0"], t, side="right"))
    r, c, ins = S["r"][:n], S["c"][:n], S["inside"][:n]
    # each cell remembers how many darts landed in it
    flat = r * C + c
    a_in = np.bincount(flat[ins], minlength=R * C)
    a_out = np.bincount(flat[~ins], minlength=R * C)
    a_in = a_in.reshape(R, C)
    a_out = a_out.reshape(R, C)
    lit = 0.45 + 0.5 * (1 - np.exp(-a_in / 1.6))
    lum = np.where(a_in > 0, np.maximum(lum, lit), lum)
    dim = 0.13 + 0.1 * (1 - np.exp(-a_out / 1.6))
    lum = np.where(a_out > 0, np.maximum(lum, dim), lum)

    # fresh darts flash white, then settle into their cell
    age = t - S["t0"][:n]
    new = age < FLASH
    glow = 1.0 - 0.3 * age[new] / FLASH
    np.maximum.at(lum, (r[new], c[new]), glow)
    # the first darts are few, so give each a small burst
    few = new & (S["t0"][:n] < 4.0)
    for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        rr = np.clip(r[few] + dr, 0, R - 1)
        cc = np.clip(c[few] + dc, 0, C - 1)
        np.maximum.at(lum, (rr, cc), 0.7 * glow[few[new]])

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

    k = int(S["hits"][n - 1]) if n else 0
    est = f"{4 * k / n:.4f}" if n else "?"
    hud = [f"darts {n:4d}   inside {k:4d}",
           f"4 x inside / darts = {est}",
           "real pi        = 3.1416"]
    return lum, rgb, hud
