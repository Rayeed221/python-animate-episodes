"""ep 34 - how a spider builds a web. Sticky spiral goes last."""
import numpy as np

TITLE = "ASCII Spider Web"
DURATION = 24.0
FPS = 30
ACCENT = (90, 225, 240)       # status stripe and time stamp
GLOW = 0.85                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 463, "mode": "minor"}  # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

HUB = (60.0, 62.0)   # web centre: column, half row (2 per row)
CORNERS = 7          # anchor points of the outer frame
SPOKES = 28          # threads from the hub out to the frame
GUIDE = (5.0, 40.0)  # dry guide spiral: hub -> outwards
STICKY = (44.0, 7.0) # sticky spiral: outside -> inwards
GAP = 4.6            # distance between sticky laps
STEP = 0.5           # spacing of the points along a thread
TIMES = (2.6, 4.2, 4.4, 20.0)  # guide start/end, sticky start/end
DEW = 0.06           # share of sticky points holding a drop
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: night blue -> silk cyan -> dew white

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(6, 24, 34), (30, 120, 150), (90, 225, 240),
            (255, 255, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


def line(a, b):
    """evenly spaced points from a to b, and how far along"""
    n = max(int(np.hypot(*(b - a)) / STEP), 2)
    s = np.linspace(0, 1, n)
    return a + s[:, None] * (b - a), s


def spiral(r0, r1, gap):
    """an even spiral from radius r0 to r1, by length walked"""
    laps = abs(r1 - r0) / gap
    th = np.linspace(0, 2 * np.pi * laps, 20000)
    r = r0 + (r1 - r0) * th / th[-1]
    x, y = r * np.cos(th), r * np.sin(th)
    walked = np.concatenate([[0], np.cumsum(np.hypot(
        np.diff(x), np.diff(y)))])
    even = np.linspace(0, walked[-1], int(walked[-1] / STEP))
    p = np.stack([np.interp(even, walked, x),
                  np.interp(even, walked, y)], -1)
    return p, even / walked[-1], laps


def add(parts, p, on, off, base):
    n = len(p)
    one = np.ones(n)
    parts.append(np.column_stack([p, on * one, off * one,
                                  base * one]))


# setup: lay out every thread and when the spider spins it

def setup(cols, rows):
    S.update(cols=cols, rows=rows)
    rng = np.random.default_rng(34)
    ang = (np.arange(CORNERS) + rng.uniform(-.2, .2, CORNERS)) \
        * 2 * np.pi / CORNERS
    far = rng.uniform(50, 56, CORNERS)
    ring = np.stack([far * np.cos(ang), far * np.sin(ang)], -1)
    parts = []
    for k in range(CORNERS):             # the frame, already up
        a, b = ring[k], ring[(k + 1) % CORNERS]
        u = (b - a) / np.hypot(*(b - a))
        p, _ = line(a - 3 * u, b + 3 * u)
        add(parts, p, -1.0, 99.0, 0.5)
    spin = np.arange(SPOKES) * 2 * np.pi / SPOKES
    order = np.argsort(rng.permutation(SPOKES))  # not in a row
    for k, th in enumerate(spin):            # spokes: hub -> frame
        d = np.array([np.cos(th), np.sin(th)])
        reach = 99.0
        for c in range(CORNERS):             # where it meets frame
            a, b = ring[c], ring[(c + 1) % CORNERS]
            m = np.array([d, a - b]).T
            if abs(np.linalg.det(m)) > 1e-9:
                r, s = np.linalg.solve(m, a)
                if r > 0 and 0 <= s <= 1:
                    reach = min(reach, r)
        p, s = line(np.zeros(2), d * reach)
        start = -0.3 + 2.4 * order[k] / SPOKES
        add(parts, p, start + 0.6 * s, 99.0, 0.4)
    g, s, _ = spiral(GUIDE[0], GUIDE[1], 7.0)
    t0, t1, t2, t3 = TIMES
    st, ss, laps = spiral(STICKY[0], STICKY[1], GAP)
    # the sticky spiral reaches a radius, the guide there is cut
    r_st = np.hypot(*st.T)
    cut = np.interp(-np.hypot(*g.T), -r_st, t2 + (t3 - t2) * ss)
    add(parts, g, t0 + (t1 - t0) * s, 0.0, 0.45)
    parts[-1][:, 3] = cut
    add(parts, st, t2 + (t3 - t2) * ss, 99.0, 0.66)
    S["th"] = np.concatenate(parts)
    S["dew"] = np.zeros(len(S["th"]), bool)
    S["dew"][-len(st):] = rng.random(len(st)) < DEW
    S["laps"] = laps
    # the spider's path: hub, guide tip, sticky tip, back home
    S["walk"] = (np.concatenate([[0, t0], t0 + (t1 - t0) * s,
                                 t2 + (t3 - t2) * ss, [t3 + 1.5]]),
                 np.concatenate([[[0, 0], [0, 0]], g, st,
                                 [[0, 0]]]))
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


def splat(acc, x, y, w, how=np.add):
    col, row = np.round(x).astype(int), np.round(y / 2).astype(int)
    R, C = acc.shape
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    how.at(acc, (row[ok], col[ok]), w[ok])


def sway(x, y, t):
    """a soft breeze bends the web, more at the edge"""
    r = np.hypot(x, y) / 50
    return x + (1.0 + 0.8 * r) * np.sin(0.5 * t), \
        y + 0.6 * r * np.sin(0.37 * t + 1)


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    x, y, on, off, base = S["th"].T
    seen = smooth((t - on) / 0.15) * (1 - smooth((t - off) / 0.4))
    fresh = 0.3 * np.exp(-np.maximum(t - on, 0) / 0.4) * (t > on)
    w = (base + fresh) * seen
    sx, sy = sway(x, y, t)
    sx, sy = sx + HUB[0], -sy + HUB[1]       # y up on screen
    lum = np.zeros((R, C))
    splat(lum, sx, sy, w, np.maximum)    # thin threads, no pile

    # dew drops catch the light, a glint sweeps across at the end
    d = S["dew"] & (seen > 0.5)
    sweep = -70 + 140 * smooth((t - 19.5) / 4)
    shine = 0.55 + 0.25 * np.sin(3.1 * t + 7 * x[d] + 5 * y[d]) \
        + 0.5 * np.exp(-((x[d] - sweep) / 9) ** 2)
    drops = np.zeros((R, C))
    splat(drops, sx[d], sy[d], np.clip(shine, 0, 1))
    lum = np.maximum(lum, np.minimum(drops, 1))

    # the spider: a body and eight legs that twitch as it walks
    ts, path = S["walk"]
    px = np.interp(t, ts, path[:, 0])
    py = np.interp(t, ts, path[:, 1])
    bx, by = sway(px, py, t)
    bx, by = bx + HUB[0], -by + HUB[1]
    body = np.zeros((R, C))
    i, j = np.mgrid[-1:2, -1:2].reshape(2, -1)
    splat(body, bx + j, by + 2 * i, np.ones(9))
    leg = np.arange(8)
    a = (leg % 4 - 1.5) * 0.5 + np.pi * (leg // 4)
    a = a + 0.2 * np.sin(14 * t + leg)
    for r in (2.5, 4.0):
        splat(body, bx + r * np.cos(a), by + r * np.sin(a),
              0.75 * np.ones(8))
    lum = np.maximum(lum, np.minimum(body, 1))
    lum = lum * (0.5 + 0.5 * smooth(t / 1.2))   # fade in
    rgb = palette(lum)

    # twinkling dust fills the dark night air
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C))
    bg[r_, c_] = 0.12 + 0.3 * tw ** 2
    empty = lum < 0.1
    lum = np.where(empty, np.maximum(bg, lum), lum)
    rgb = np.where(empty[..., None], palette(lum), rgb)

    t0, t1, t2, t3 = TIMES
    up = int(np.sum((t >= S["th"][:, 2]) & (S["th"][:, 4] == .4)))
    spokes = round(SPOKES * up / np.sum(S["th"][:, 4] == .4))
    laps =S["laps"] * np.clip((t - t2) / (t3 - t2), 0, 1)
    step = ["1 frame + spokes", "2 dry guide spiral",
            "3 sticky spiral", "4 wait at the hub"]
    now = step[int(t >= t0) + int(t >= t2) + int(t >= t3)]
    hud = [f"step {now}", f"spokes {spokes:2d} / {SPOKES}",
           f"sticky laps {laps:4.1f} / {S['laps']:.1f}"]
    return lum, rgb, hud
