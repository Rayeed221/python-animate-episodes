"""ep 45 - a volcano at night. Lava's colour tells its heat."""
import numpy as np

TITLE = "ASCII Volcano at Night"
DURATION = 24.0
FPS = 30
ACCENT = (255, 140, 50)       # status stripe and time stamp
GLOW = 0.7                    # night scene, lots of glow
MUSIC = {"seed": 451, "mode": "dark"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

PEAK = 0.50       # crater rim height (screen is 1 unit tall)
RIM = 0.13        # half width of the crater
SLOPE = 0.26      # how steep the flanks are
VENT = 1150.0     # lava temperature at the vent, deg C
COOL = 520.0      # degrees lost from the vent to the end of a flow
G = 0.55          # gravity for the lava bombs, units/s^2
BURST = 4.0       # the first explosion, seconds
WIND = 0.18       # the ash plume leans right with height
BOLT = 14.2       # volcanic lightning flashes in the plume
S = {}            # scene data, built once in setup()

# three lava rivers: side (-1 left, 1 right), wiggle, start time
FLOWS = [(-1, 0.05, 6.0), (1, 0.07, 7.5), (1, 0.03, 10.5)]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# the key idea: hot things glow; the colour gives the temperature

def lava_colour(T):
    """black crust -> dull red -> orange -> yellow -> white hot"""
    ts = [450, 600, 750, 900, 1000, 1100, 1200]
    cols = [(25, 10, 8), (90, 12, 6), (190, 32, 10), (240, 90, 20),
            (255, 150, 40), (255, 210, 90), (255, 245, 200)]
    rgb = np.stack([np.interp(T, ts, [c[i] for c in cols])
                    for i in range(3)], -1)
    lum = np.interp(T, [450, 600, 800, 1000, 1200],
                    [0.08, 0.25, 0.55, 0.8, 1.0])
    return lum, rgb


def ground(x):
    """height of the mountain at x: a cone, dipped at the crater"""
    cone = PEAK - SLOPE * np.maximum(np.abs(x) - RIM, 0)
    dip = 0.04 * smooth(1 - np.abs(x) / RIM)
    return np.maximum(cone - dip, 0.06)


def power(t):
    """how hard the volcano erupts: rumble, burst, peak, fade"""
    return (0.3 * smooth(t / 1.5)
            + 0.7 * smooth((t - BURST) / 1.5)
            - 0.55 * smooth((t - 18) / 5))


# setup: the grid, the stars and every lava bomb, all seeded

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(45)
    n = 700
    S.update(cols=cols, rows=rows,
             x=(j - cols / 2) * 2 / rows,          # cells are 1:2
             y=(rows - 1 - i) / rows,           # 0 bottom, 1 top
             stars=(rng.integers(0, rows // 2, 80),
                    rng.integers(0, cols, 80),
                    rng.uniform(0, 6.3, 80),
                    rng.uniform(0.8, 2.5, 80)),
             b_t=rng.uniform(BURST, 21, n),        # launch time
             b_vx=rng.normal(0, 0.16, n),          # sideways speed
             b_vy=rng.uniform(0.3, 0.6, n),      # upward speed
             b_x=rng.uniform(-0.6, 0.6, n) * RIM,
             crack=rng.uniform(0, 1, (rows, cols)))


# the lava bombs: thrown up from the vent, pulled down by gravity

def bombs(t):
    a = t - S["b_t"]
    x = S["b_x"] + S["b_vx"] * a
    y = PEAK + S["b_vy"] * a - 0.5 * G * a * a
    live = (a > 0) & (y > ground(x)) & (power(S["b_t"]) > 0.4)
    T = VENT - 300 * a                    # they cool as they fly
    return x[live], y[live], T[live]


def flows(t):
    """temperature of each cell a lava river covers (else 0)"""
    x, y = S["x"], S["y"]
    T = np.zeros_like(x)
    for side, wig, t0 in FLOWS:
        reach = 1.7 * smooth((t - t0) / 12)   # how far it got
        s = side * x - RIM               # distance down the flank
        path = ground(x) - 0.03 + wig * np.sin(9 * s + t0)
        on = (s > -0.02) & (s < reach) & (np.abs(y - path) < 0.035)
        heat = VENT - COOL * np.clip(s / 1.7, 0, 1)
        heat = heat - 260 * smooth((t - 19) / 5) * (s / 1.7 + 0.3)
        T = np.where(on, np.maximum(T, heat), T)
    # a cooling skin cracks; the hot lava shows through the cracks
    return np.where(S["crack"] < 0.25, T - 180, T)


def plume(t):
    """ash column: grows with the eruption, leans with the wind"""
    x, y = S["x"], S["y"]
    h = np.maximum(y - PEAK, 0)
    cx = WIND * h * h * 4 + 0.03 * np.sin(5 * h - 1.3 * t)
    width = RIM * 0.9 + 0.9 * h
    top = PEAK + 0.45 * power(t)
    p = np.exp(-((x - cx) / width) ** 2) * (y > PEAK) * (y < top)
    return p * (0.4 + 0.6 * power(t)), h


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    x, y = S["x"], S["y"]
    k = smooth(t / 1.0)                      # the scene fades in
    pw = power(t)

    # night sky, warmer near the horizon
    sky = np.array([10, 8, 26]) + (1 - y[..., None]) * np.array(
        [22, 6, 12])
    rgb = sky * np.ones((R, C, 1))
    lum = np.full((R, C), 0.04)

    # stars twinkle where nothing covers them
    r_, c_, ph, fq = S["stars"]
    tw = 0.5 + 0.5 * np.sin(t * fq + ph)
    lum[r_, c_] = 0.15 + 0.3 * tw
    star = np.array([200, 200, 255])
    rgb[r_, c_] = star * (0.4 + 0.6 * tw[:, None])

    # the ash plume, lit orange from below by the lava
    p, h = plume(t)
    lit = np.exp(-h / 0.12) * pw
    ash = (np.array([96, 86, 92]) * (1 - lit[..., None])
           + np.array([255, 110, 40]) * lit[..., None])
    rgb = rgb * (1 - p[..., None]) + ash * p[..., None]
    lum = np.maximum(lum * (1 - p), p * (0.35 + 0.45 * lit))
    # volcanic lightning: a jagged bolt flickers inside the plume
    fl = np.exp(-((t - BOLT) / 0.12) ** 2)
    bx = 0.05 + 0.06 * np.sin(40 * y) + WIND * 0.5
    bolt = ((np.abs(x - bx) < 0.025) & (y > PEAK + 0.12)
            & (y < PEAK + 0.35))
    lum = np.where(bolt, np.maximum(lum, fl), lum)
    rgb = np.where(bolt[..., None] & (fl > 0.1),
                   np.array([220, 220, 255]), rgb)

    # the mountain: dark rock, its top lit by the crater's glow
    rock = y < ground(x)
    glow = np.exp(-np.hypot(x, y - PEAK) / 0.25) * pw
    lum = np.where(rock, 0.26 + 0.1 * S["crack"] + 0.35 * glow,
                   lum)
    stone = np.array([70, 50, 62]) + glow[..., None] * np.array(
        [150, 50, 15])
    rgb = np.where(rock[..., None], stone, rgb)

    # lava rivers: colour straight from temperature
    T = flows(t)
    lv, lc = lava_colour(T)
    hot = T > 0
    lum = np.where(hot, lv, lum)
    rgb = np.where(hot[..., None], lc, rgb)

    # the crater itself boils at vent temperature
    pool = ((np.abs(x) < RIM * 0.9)
            & (np.abs(y - PEAK + 0.025) < 0.02))
    flick = VENT - 120 + 120 * np.sin(13 * x + 7 * t) * (pw > 0.2)
    pv, pc = lava_colour(flick * (0.75 + 0.25 * pw))
    lum = np.where(pool, pv, lum)
    rgb = np.where(pool[..., None], pc, rgb)

    # lava bombs: each one a dot, coloured by how hot it still is
    bx_, by_, bT = bombs(t)
    col = np.clip(((bx_ * R / 2) + C / 2).astype(int), 0, C - 1)
    row = np.clip((R - 1 - by_ * R).astype(int), 0, R - 1)
    blv, blc = lava_colour(bT)
    lum[row, col] = np.maximum(lum[row, col], blv)
    rgb[row, col] = blc

    lum = lum * (0.45 + 0.55 * k)
    hud = [f"eruption {100 * max(pw, 0):3.0f} %",
           f"vent {VENT:.0f} C  end {VENT - COOL:.0f} C",
           "colour = temperature"]
    return lum, rgb, hud
