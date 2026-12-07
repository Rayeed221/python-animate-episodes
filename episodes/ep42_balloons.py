"""ep 42 - balloons lift off at sunrise. Hot air is a fifth lighter."""
import numpy as np

# A snowy valley at dawn. One big balloon fires its burner and lifts
# off, six more follow it up, the sun climbs over the peaks and paints
# them pink, and the mist in the valley thins as the morning warms.
TITLE = "ASCII Balloons at Sunrise"
STYLE = "scene"
DURATION = 24.0
FPS = 30
ACCENT = (255, 170, 90)       # sunrise orange
GLOW = 0.30
MUSIC = {"seed": 607, "mode": "bright"}

LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0
H = 106.0
WARM = np.array([255, 196, 120])
T_SUN = (5.0, 24.0)           # the sun climbs over the far peaks
T_LIFT = 1.4                  # the big balloon leaves the ground
T_BIRDS = 12.0                # geese cross the valley
VILLAGE = (8.0, 30.0, 80.5)   # huts in the valley: x from, x to, ground
WIND = 0.18                   # drift per unit of height: more wind up high
# x, ground y, radius, two gore colours, typed in at
BALLOONS = [(46, 98, 13, (212, 44, 54), (250, 192, 64), 0.3),
            (18, 90, 8, (34, 150, 160), (240, 228, 200), 2.5),
            (78, 92, 9, (118, 70, 168), (250, 212, 84), 4.0),
            (31, 81, 5, (240, 128, 40), (64, 104, 206), 5.5),
            (59, 80, 4.5, (90, 168, 92), (236, 236, 236), 7.0),
            (9, 79, 3.5, (214, 60, 60), (240, 240, 240), 8.5),
            (82, 78, 3.5, (60, 100, 210), (250, 210, 70), 10.0)]
T_IN = {f"b{k}": (b[5], 0.9) for k, b in enumerate(BALLOONS)}
S = {}

FOCUS = [(0.0, "sky"), (0.3, "balloon"), (0.6, "burner"),
         (1.4, "lift"), (2.5, "launch"), (5.0, "sunrise"),
         (6.5, "village"), (8.0, "mist"), (10.0, "shadows"),
         (12.0, "geese"), (21.5, "frame")]


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def C(*rgb):
    return np.array(rgb, float)


def put(img, lum, mask, col, l):
    img[mask] = col
    lum[mask] = l


def box(x0, y0, x1, y1):
    X, Y = S["X"], S["Y"]
    return (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)


def disc(cx, cy, r):
    return np.hypot(S["X"] - cx, S["Y"] - cy) < r


def typed_in(img, lum, t, name, draw):
    """draw a part, but only the rows the typing has reached so far"""
    a, b = img.copy(), lum.copy()
    out = draw(a, b, t)
    k = smooth((t - T_IN[name][0]) / T_IN[name][1])
    if k >= 1:
        img[:], lum[:] = a, b
        return out
    new = (np.abs(a - img).sum(-1) > 1) | (b != lum)
    rows = np.nonzero(new.any(1))[0]
    if k <= 0 or not len(rows):
        return out
    cut = rows[-1] + 1 - k * (rows[-1] + 1 - rows[0])   # bottom -> top
    i = np.arange(img.shape[0])[:, None]
    done = new & (i >= cut)
    img[done], lum[done] = a[done], b[done]
    edge = new & (np.abs(i - cut) < 1)       # the cursor line glows
    img[edge], lum[edge] = (255, 240, 200), 1.0
    return out


def setup(cols, rows):
    global H
    H = W * globals().get("ASPECT", H / W)
    i, j = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(607)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["stars"] = (rng.uniform(2, 88, 30), rng.uniform(2, 30, 30),
                  rng.uniform(0, 6.3, 30))


def sun_k(t):
    return smooth((t - T_SUN[0]) / (T_SUN[1] - T_SUN[0]))


def sky(img, lum, t):
    k = sun_k(t)
    y = np.clip(S["Y"] / 68, 0, 1)[..., None]
    top = C(22, 26, 72) * (1 - k) + C(56, 84, 160) * k
    mid = C(120, 74, 130) * (1 - k) + C(196, 120, 140) * k
    low = C(236, 150, 100) * (1 - k) + C(255, 186, 110) * k
    img[:] = top * (1 - y) ** 2 + mid * 2 * y * (1 - y) + low * y ** 2
    lum[:] = 0.3
    sx, sy, ph = S["stars"]
    for x, yy, p in zip(sx, sy, ph):
        b = (1 - smooth(t / 6)) * (0.5 + 0.5 * np.sin(t * 2 + p) ** 2)
        m = disc(x, yy, 0.5)
        img[m] = img[m] + b * (C(235, 235, 255) - img[m])


def sunrise(img, lum, t):
    k = sun_k(t)
    sx, sy = 65.0, 71.0 - 21.0 * k
    r = np.hypot(S["X"] - sx, S["Y"] - sy)
    glow = ((0.3 + 0.7 * k) * np.exp(-(r / 20) ** 2))[..., None]
    img[:] = img + glow * (C(255, 200, 130) - img)
    put(img, lum, r < 4.0, C(255, 242, 210), 1.0)


def mountains(img, lum, t):
    X, Y = S["X"], S["Y"]
    k = sun_k(t)
    ridge = 60 + 4 * np.sin(X / 6.5) + 3 * np.sin(X / 2.9 + 1.0)
    rock = C(74, 78, 128) * (1 - k) + C(118, 98, 146) * k
    put(img, lum, Y > ridge, rock, 0.4)
    snow = (Y > ridge) & (Y < ridge + 2.5 + 2 * np.sin(X * 1.7))
    glow = C(160, 164, 210) * (1 - k) + C(255, 196, 206) * k  # alpenglow
    put(img, lum, snow, glow, 0.7)
    hills = 71 + 3 * np.sin(X / 9 + 2) + 1.5 * np.sin(X / 3.3)
    put(img, lum, Y > hills, C(44, 50, 92) * (1 - k) + C(86, 76, 118) * k,
        0.35)


def mist(img, lum, t):
    """mist lies in the cold valley and thins as the sun warms it"""
    X, Y = S["X"], S["Y"]
    k = sun_k(t)
    wisp = 0.6 + 0.4 * np.sin(X / 6 + t * 0.5) * np.sin(X / 11 - t * 0.3)
    band = smooth(1 - np.abs(Y - 77) / 6)
    a = (0.6 * (1 - 0.55 * k) * wisp * band)[..., None]
    img[:] = img + a * (C(214, 204, 230) - img)


def village(img, lum, t):
    """a few huts wake up in the valley; their smoke rises and drifts"""
    X, Y = S["X"], S["Y"]
    k = sun_k(t)
    x0, x1, gy = VILLAGE
    for j, x in enumerate(np.arange(x0, x1, 5.5)):
        h = 2.6 + (j % 2) * 0.8
        hut = box(x, gy - h, x + 3.6, gy)
        put(img, lum, hut, C(70, 60, 80) * (0.8 + 0.4 * k), 0.4)
        roof = (Y > gy - h - 1.6) & (Y <= gy - h) & (
            np.abs(X - x - 1.8) < (Y - gy + h + 1.6) * 1.4)
        put(img, lum, roof, C(210, 214, 236), 0.7)
        on = smooth((t - 6.5 - j * 0.6) / 0.4) * (1 - 0.6 * k)
        put(img, lum, box(x + 1.4, gy - h + 0.8, x + 2.4, gy - 0.6),
            C(50, 46, 60) + on * (WARM - 50), 0.4 + 0.5 * on)
        for m in range(4):                      # smoke rises, wind bends it
            u = (t * 1.6 + m * 2.2 + j) % 9
            m_ = disc(x + 3 + u * 0.5, gy - h - 2 - u, 0.5 + u * 0.08)
            img[m_] = img[m_] + 0.45 * (1 - u / 9) * (
                C(200, 196, 214) - img[m_])


def shadows(img, lum, t):
    """the low sun throws each balloon's shadow across the snow"""
    X, Y = S["X"], S["Y"]
    k = sun_k(t)
    for j in (0, 1, 2):
        cx, cy = lift(j, t)
        r = BALLOONS[j][2]
        up = BALLOONS[j][1] - 2.1 * r - cy
        sx = cx - 6 - up * 0.5 * k             # sun on the right: long shadow
        sy = BALLOONS[j][1] + 2
        d = ((X - sx) / (r * 0.9)) ** 2 + ((Y - sy) / (r * 0.18)) ** 2
        a = (0.35 * k * np.exp(-up / 40) * np.exp(-d))[..., None]
        img[:] = img - a * img * 0.6


def ground(img, lum, t):
    X, Y = S["X"], S["Y"]
    k = sun_k(t)
    land = Y > 83 + 2 * np.sin(X / 13)
    depth = np.clip((Y - 83) / 23, 0, 1)[..., None]
    snow = C(120, 130, 190) * (1 - k) + C(196, 176, 206) * k
    put(img, lum, land, (snow * (0.75 + 0.25 * depth))[land], 0.5)
    rx = 46 + 9 * np.sin((106 - Y) / 13)           # the river winds away
    river = land & (np.abs(X - rx) < 0.8 + (Y - 83) * 0.12)
    shine = 0.7 + 0.3 * np.sin(t * 3 + S["grain"] * 30)
    sky_col = C(70, 70, 130) * (1 - k) + C(250, 176, 110) * k
    put(img, lum, river, (sky_col * shine[..., None])[river], 0.6)
    for x, base, h in ((3, 100, 17), (8, 103, 13), (84, 101, 16),
                       (88, 98, 12)):
        pine = (Y < base) & (Y > base - h) & (
            np.abs(X - x) < (Y - base + h) * 0.28)
        put(img, lum, pine, C(22, 52, 44), 0.35)


def lift(k, t):
    """hot air is a fifth lighter: the balloon climbs, the wind pushes"""
    x0, gy, r = BALLOONS[k][:3]
    go = T_LIFT if k == 0 else BALLOONS[k][5] + 1.1
    up = 2.4 * (r / 13) ** 0.6 * np.clip(t - go, 0, None) ** 0.85
    sway = 0.35 * (r / 13) * np.sin(t * 0.7 + k * 1.9) * (up > 0)
    return x0 + WIND * up + sway, gy - 2.1 * r - up


def burner(t, k):
    """bursts of flame; the big one roars while it fills"""
    t0 = BALLOONS[k][5]
    fill = smooth((t - t0) / 0.3) * (1 - smooth((t - t0 - 1.6) / 0.4))
    burst = smooth((np.sin(t * 1.1 + k * 2.3) - 0.55) / 0.3)
    return float(max(fill, burst)) * (t >= t0)


def balloon(img, lum, t, k):
    x0, gy, r, c1, c2, t0 = BALLOONS[k]
    cx, cy = lift(k, t)
    X, Y = S["X"], S["Y"]
    u, v = (X - cx) / r, (Y - cy) / r
    w = np.where(v < 0, np.sqrt(np.clip(1 - v * v, 0, 1)),
                 0.16 + 0.84 * np.cos(np.clip(v / 1.35, 0, 1) * np.pi / 2))
    env = (np.abs(u) < w) & (v > -1) & (v < 1.35)
    side = np.arcsin(np.clip(u / np.maximum(w, 1e-3), -1, 1))
    gore = (np.floor((side / np.pi + 0.5) * 10) % 2)[..., None]
    col = np.where(gore > 0, C(*c1), C(*c2))
    shade = 0.6 + 0.4 * np.clip(0.5 + 0.6 * u - 0.2 * v, 0, 1)
    col = col * shade[..., None]
    heat = burner(t, k) * np.clip(v / 1.35, 0, 1) * 0.55
    col = col + heat[..., None] * (WARM - col)
    put(img, lum, env, col[env], 0.75)
    rim = env & ~((np.abs(u) < w - 0.14) & (v > -0.88))
    put(img, lum, rim, (col * 0.45)[rim], 0.4)
    my = cy + 1.35 * r
    bw = max(0.22 * r, 0.8)
    for sg in (-1, 1):                                   # ropes
        xs = cx + sg * (0.16 * r + (bw - 0.16 * r) * (Y - my) / (0.45 * r))
        rope = (np.abs(X - xs) < 0.4) & (Y >= my) & (Y < my + 0.45 * r)
        put(img, lum, rope, C(70, 50, 40), 0.3)
    put(img, lum, box(cx - bw, my + 0.45 * r, cx + bw, my + 0.75 * r),
        C(126, 80, 42), 0.5)


def launch(img, lum, t, ks):
    for k in ks:
        if t >= BALLOONS[k][5]:
            typed_in(img, lum, t, f"b{k}",
                     lambda a, b, tt, k=k: balloon(a, b, tt, k))


def flames(img, lum, t):
    for k in range(len(BALLOONS)):
        f = burner(t, k)
        if f <= 0.05 or t < BALLOONS[k][5] + 0.9:
            continue
        cx, cy = lift(k, t)
        r = BALLOONS[k][2]
        my = cy + 1.35 * r                  # the flame licks into the mouth
        d = np.hypot(S["X"] - cx, S["Y"] - my - 0.2 * r)
        halo = (0.6 * f * np.exp(-(d / (0.45 * r + 1)) ** 2))[..., None]
        img[:] = img + halo * (C(255, 190, 90) - img)
        fl = np.hypot((S["X"] - cx) / (0.16 * r + 0.5),
                      (S["Y"] - my + 0.1 * r) / (0.42 * r * f + 0.4))
        put(img, lum, fl < 1, C(255, 150, 40), 0.9)
        put(img, lum, fl < 0.55, C(255, 248, 220), 1.0)


def geese(img, lum, t):
    if t < T_BIRDS:
        return
    for k in range(5):
        x = (t - T_BIRDS) * 4.5 - 6 - abs(k - 2) * 4.0
        y = 22 + abs(k - 2) * 2.6 + 0.4 * np.sin(t * 5 + k)
        flap = 0.5 + 0.4 * np.sin(t * 9 + k)
        for dx, dy in ((-1.4, -flap), (-0.7, -flap / 2), (0, 0),
                       (0.7, -flap / 2), (1.4, -flap)):
            put(img, lum, disc(x + dx, y + dy, 0.45), C(40, 36, 60), 0.4)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    sunrise(img, lum, t)
    mountains(img, lum, t)
    launch(img, lum, t, (6, 5, 4, 3))        # far ones first
    village(img, lum, t)
    mist(img, lum, t)
    ground(img, lum, t)
    shadows(img, lum, t)
    launch(img, lum, t, (2, 1, 0))
    flames(img, lum, t)                      # glows after the lighting
    geese(img, lum, t)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = (0.35 + 0.65 * smooth(t / 0.6)) * smooth((DURATION - t) / 0.8)
    up = int(10 * (BALLOONS[0][1] - 2.1 * 13 - lift(0, t)[1]))
    n = sum(t >= b[5] for b in BALLOONS)
    hud = [f"balloons {n}/7", f"altitude {up} m",
           f"burner {'on' if burner(t, 0) > 0.5 else 'off'}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
