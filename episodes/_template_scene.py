"""ep 00 - a template scene. A little house is typed in at dusk."""
import numpy as np

# Series 2 starter (BIBLE 2b). Copy to episodes/epNN_slug.py, keep the
# helpers, replace the parts. Render: python tools/ascii_scene.py FILE
TITLE = "Template Scene"
STYLE = "scene"               # Series 2: tools/ascii_scene.py
DURATION = 24.0
FPS = 30
ACCENT = (255, 190, 110)      # status dot and time stamp
GLOW = 0.30                   # 0.2 busy scenes .. 0.5 night scenes
MUSIC = {"seed": 900, "mode": "bright"}   # minor|bright|space|dark

# letters grouped by ink, dark -> bright: bright colours get dense ink
LEVELS = [" ", ".`'", ":;,-", "=+*~", "ixtlr/|", "oecnu()", "08B&%", "#@$W"]

W = 90.0                      # the scene is 90 units wide
H = 106.0                     # height follows the screen (setup)
WARM = np.array([255, 196, 120])
# when each part is typed in: (start, seconds to draw)
T_IN = {"hill": (0.3, 1.2), "house": (2.0, 1.6), "tree": (4.0, 1.4)}
T_DUSK = (6.0, 18.0)          # the sky goes from gold to night
S = {}

# the code panel arrives at each def when it happens on screen
FOCUS = [(0.0, "sky"), (0.3, "hill"), (2.0, "house"), (4.0, "tree"),
         (6.0, "windows"), (12.0, "stars"), (18.0, "typed_in"),
         (21.5, "frame")]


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
    rng = np.random.default_rng(900)
    S.update(cols=cols, rows=rows, grain=rng.random((rows, cols)),
             X=(j + 0.5) * W / cols, Y=(i + 0.5) * H / rows)
    S["stars"] = (rng.uniform(2, 88, 50), rng.uniform(2, 45, 50),
                  rng.uniform(0, 6.3, 50))


def dusk(t):
    return smooth((t - T_DUSK[0]) / (T_DUSK[1] - T_DUSK[0]))


def sky(img, lum, t):
    d = dusk(t)
    y = (S["Y"] / H)[..., None]
    day = C(250, 180, 110) * y + C(90, 120, 190) * (1 - y)
    night = C(40, 40, 90) * y + C(6, 8, 30) * (1 - y)
    img[:] = day * (1 - d) + night * d
    lum[:] = 0.3


def stars(img, lum, t):
    sx, sy, ph = S["stars"]
    for x, y, p in zip(sx, sy, ph):
        b = dusk(t) * (0.5 + 0.5 * np.sin(t * 2 + p))
        put(img, lum, disc(x, y, 0.5), C(230, 235, 255) * b, b)


def hill(img, lum, t):
    X, Y = S["X"], S["Y"]
    land = Y > 70 - 8 * np.cos((X - 45) / 30)
    shade = 1 - 0.6 * dusk(t)
    put(img, lum, land, C(70, 130, 60) * shade, 0.4)


def house(img, lum, t):
    X, Y = S["X"], S["Y"]
    shade = 1 - 0.5 * dusk(t)
    put(img, lum, box(34, 52, 56, 66), C(200, 160, 120) * shade, 0.5)
    roof = (Y > 40) & (Y < 52) & (np.abs(X - 45) < (Y - 40) * 1.1)
    put(img, lum, roof, C(160, 60, 50) * shade, 0.5)
    put(img, lum, box(43, 58, 47, 66), C(90, 60, 40) * shade, 0.4)


def windows(img, lum, t):
    on = smooth((t - 10) / 0.3)              # lights on as night falls
    for x in (37, 50):
        put(img, lum, box(x, 55, x + 4, 59),
            C(60, 60, 80) + on * (WARM - 60), 0.4 + 0.6 * on)


def tree(img, lum, t):
    sway = 0.6 * np.sin(t * 1.2)
    X, Y = S["X"], S["Y"]
    put(img, lum, box(69, 56, 71, 66), C(90, 60, 40), 0.4)
    crown = np.hypot(X - 70 - sway * (56 - Y) / 10, (Y - 52) * 1.2) < 7
    put(img, lum, crown, C(50, 110, 60) * (1 - 0.5 * dusk(t)), 0.5)


def frame(t):
    img = np.zeros((S["rows"], S["cols"], 3))
    lum = np.zeros((S["rows"], S["cols"]))
    sky(img, lum, t)
    stars(img, lum, t)
    typed_in(img, lum, t, "hill", hill)
    typed_in(img, lum, t, "house", house)
    if t > T_IN["house"][0] + T_IN["house"][1]:
        windows(img, lum, t)
    typed_in(img, lum, t, "tree", tree)
    luma = img @ np.array([0.30, 0.55, 0.15]) / 190    # bright = dense ink
    lum = 0.35 * lum + 0.65 * np.clip(luma, 0, 1) ** 0.8
    k = smooth(t / 0.6) * smooth((DURATION - t) / 0.8)
    hud = [f"dusk {dusk(t):.2f}", f"stars {int(50 * dusk(t))}"]
    return np.clip(lum * k, 0, 1), np.clip(img * k, 0, 255), hud
