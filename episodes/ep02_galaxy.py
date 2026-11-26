"""ep 02 - a galaxy of letters. 140,000 stars, one histogram."""
import numpy as np

TITLE = "ASCII Galaxy"
DURATION = 24.0
FPS = 30
ACCENT = (130, 170, 255)
GLOW = 0.9
MUSIC = {"seed": 21, "mode": "space"}

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

N = 140_000          # stars
ARMS = 2
FORM = (0.6, 7.0)    # seconds: a gas cloud collapses into a galaxy
S = {}               # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# stars: where they are, what colour, how bright

def setup(cols, rows):
    rng = np.random.default_rng(7)
    S.update(cols=cols, rows=rows)
    kind = rng.random(N)
    bulge = kind < 0.12                      # the round core
    field = (kind >= 0.12) & (kind < 0.20)   # between the arms
    r = np.where(bulge, rng.exponential(0.10, N),
                 0.10 + rng.exponential(0.30, N))
    r = np.minimum(r, 1.25)

    # a logarithmic spiral: radius grows exponentially with angle
    arm = rng.integers(0, ARMS, N)
    wind = 2.8 * np.log(np.maximum(r, 0.12) / 0.12)
    phase = 2 * np.pi * arm / ARMS + wind + rng.normal(0, 0.26, N)
    lost = bulge | field    # these ignore the arms
    phase = np.where(lost, rng.uniform(0, 6.28, N), phase)

    # colour by radius: warm core -> blue arms -> violet rim
    t = np.clip(r / 1.1, 0, 1)[:, None]
    core = np.array([255, 205, 130])
    mid = np.array([175, 195, 255])
    rim = np.array([135, 120, 255])
    tint = np.where(t < 0.35, core + (mid - core) * (t / 0.35),
                    mid + (rim - mid) * ((t - 0.35) / 0.65))
    pink = (rng.random(N) < 0.05) & ~bulge   # star-forming knots
    tint[pink] = (255, 120, 180)

    thick = 0.015 + 0.07 * np.exp(-r / 0.14)
    S.update(r=r, phase=phase, tint=tint, thick=thick,
             w=rng.lognormal(0, 0.5, N), z=rng.normal(0, 1, N),
             chaos=rng.uniform(-np.pi, np.pi, N))
    pick = np.where(~lost & (r > 0.3) & (r < 0.9))[0]
    S["flare"] = (rng.choice(pick, 7, replace=False),
                  np.linspace(7, 22, 7) + rng.uniform(-.6, .6, 7))
    S["bg"] = (rng.integers(0, rows, 90),
               rng.integers(0, cols, 90),
               rng.uniform(0, 6.3, 90), rng.uniform(0.8, 2.6, 90))


# one frame: move the stars, drop them into character cells

def frame(t):
    R, C = S["rows"], S["cols"]
    # k: 0 = gas cloud, 1 = finished galaxy
    k = smooth((t - FORM[0]) / (FORM[1] - FORM[0]))
    r0 = S["r"]
    r = r0 * (1 + 0.9 * (1 - k) ** 2)
    # clockwise, so the arms trail behind (inner stars are faster)
    spin = -(0.30 + 0.02 / (0.2 + r0)) * t
    ang = S["phase"] + (1 - k) ** 2 * S["chaos"] + spin
    x, y = r * np.cos(ang), r * np.sin(ang)
    z = S["z"] * S["thick"] * (1 + 7 * (1 - k) ** 2)

    tilt = 1.15 + 0.12 * np.sin(0.25 * t)     # camera orbit
    up = z * np.cos(tilt) + y * np.sin(tilt)
    zoom = 42 + 8 * t / DURATION              # slow push-in
    col = np.round(C / 2 + x * zoom).astype(int)
    row = np.round(R / 2 - up * zoom * 0.5).astype(int)

    # supernovae: a few stars flare up and fade
    w = S["w"] * (0.25 + 0.75 * k)
    idx, when = S["flare"]
    w[idx] += 2500 * np.exp(-((t - when) / 0.2) ** 2)

    # histogram: how much starlight lands in each cell?
    ok = (col >= 0) & (col < C) & (row >= 0) & (row < R)
    cell, wk = row[ok] * C + col[ok], w[ok]
    cnt = np.bincount(cell, wk, R * C)
    rgb = np.stack([np.bincount(cell, wk * S["tint"][ok, c], R * C)
                    for c in range(3)], -1)
    rgb /= np.maximum(cnt, 1e-6)[:, None]
    # log scale keeps the faint arms AND the bright core visible
    lum = np.clip(np.log1p(cnt) / np.log1p(900), 0, 1)
    rgb += (255 - rgb) * (lum ** 6)[:, None]  # dense core -> white
    rgb *= (0.5 + 0.5 * lum)[:, None]   # dim cell, dim colour
    lum, rgb = lum.reshape(R, C), rgb.reshape(R, C, 3)

    # twinkling background stars fill the empty cells
    r_, c_, ph, fr = S["bg"]
    tw = 0.5 + 0.5 * np.sin(t * fr + ph)
    bg = np.zeros((R, C), np.float32)
    bg[r_, c_] = 0.14 + 0.3 * tw ** 2
    sky = np.zeros((R, C, 3), np.float32)
    star = np.array([170, 185, 255])
    sky[r_, c_] = star * (0.35 + 0.65 * tw[:, None])
    empty = lum < 0.12
    lum = np.where(empty, bg, lum)
    rgb = np.where(empty[..., None], sky, rgb)

    hud = [f"collapse {100 * k:5.1f}%",
           f"stars {N:,}",
           f"tilt {np.degrees(tilt):5.1f} deg"]
    return lum, rgb, hud
