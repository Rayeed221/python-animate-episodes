"""ep 06 - a black hole of letters. One equation bends light."""
import numpy as np

TITLE = "ASCII Black Hole"
DURATION = 24.0
FPS = 30
ACCENT = (180, 120, 255)      # status stripe and time stamp
GLOW = 0.85                   # 0.55 dense .. 0.9 sparse scenes
MUSIC = {"seed": 34, "mode": "space"}   # minor|bright|space|dark

# letters grouped by how much ink they carry, dark -> bright
LEVELS = [" ", ".`'", ":;,-~", "=+*^", "ijltrxz/\\|",
          "oecnuv()", "0O8B&%", "#@$QW"]

# every distance is in horizons: 1 = the point of no return
CAM = 40.0            # how far away the camera sits
RIN, ROUT = 3.0, 7.0  # gas disk: last stable orbit .. outer edge
SCALE = 7.0           # letter columns per horizon
STEP, STEPS = 0.05, 170   # follow each ray 8.5 radians round
SPIN = 2.5            # how fast the gas orbits
EL = 0.30             # camera height above the disk (radians)
GAIN = 2.4            # disk brightness
BEAM = 1.8            # how lopsided the glow is (Doppler boost)
S = {}                # scene data, built once in setup()


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# colour: heat -> violet glow, white at the hottest

def palette(lum):
    xs = [0.0, 0.3, 0.7, 1.0]
    cols = [(30, 8, 80), (125, 65, 225), (205, 170, 255),
            (255, 248, 255)]
    return np.stack([np.interp(lum, xs, [c[i] for c in cols])
                     for i in range(3)], -1)


# setup: send one ray of light backwards out of every letter cell

def setup(cols, rows):
    i, j = np.mgrid[0:rows, 0:cols]
    x = ((j + 0.5 - cols / 2) / SCALE).ravel()
    y = (-(i + 0.5 - rows / 2) * 2 / SCALE).ravel()   # cells 1:2
    b = np.hypot(x, y)                 # how far off-centre it aims
    n, u0 = b.size, 1 / CAM
    # gravity bends light:  u'' = -u + 1.5 u^2,  u = 1 / distance
    u = np.full(n, u0)
    w = np.sqrt(1 / b ** 2 - u ** 2 + u ** 3)    # du / d(angle)
    U, W = [u], [w]
    for _ in range(STEPS):
        w = w + 0.5 * STEP * (1.5 * u * u - u)
        u = np.clip(u + STEP * w, 1e-3, 1.0)     # 1.0 = horizon
        w = w + 0.5 * STEP * (1.5 * u * u - u)
        U.append(u)
        W.append(w)
    U, W = np.array(U), np.array(W)

    # a ray ends when it falls in (u = 1) or flies back out
    gone = (U < u0 - 1e-9) | (U >= 1.0)
    gone[-1] = True
    end = gone.argmax(0)
    idx = np.arange(n)
    ue, we = U[end, idx], W[end, idx]
    fell, flew = ue >= 1.0, ue < u0 - 1e-9

    # the star it sees = the direction it was heading at the end
    c, s = np.cos(end * STEP), np.sin(end * STEP)
    ey, ez = x / b, y * np.cos(EL) / b
    py, pz = s * ey, c * np.sin(EL) + s * ez          # position
    qy, qz = c * ey, -s * np.sin(EL) + c * ez         # heading
    nn = np.hypot(we, ue)
    dy, dz = (ue * qy - we * py) / nn, (ue * qz - we * pz) / nn
    gx, gy = np.floor(dy * 250), np.floor(dz * 125)
    h = np.sin(gx * 12.9898 + gy * 78.233) * 43758.5453 % 1.0
    q = h / 0.012
    hud = ((i >= rows - 4) & (j < 32)).ravel()   # keep text clear
    S.update(cols=cols, rows=rows, x=x, y=y, b=b, U=U, W=W,
             end=end, idx=idx, star=(h < 0.012) & flew & ~hud,
             rate=1.5 + 3 * q, tph=237 * q,
             fall=100 * fell.mean())


# one frame: a pure function of time, no state between frames

def frame(t):
    R, C = S["rows"], S["cols"]
    x, y, b, idx = S["x"], S["y"], S["b"], S["idx"]
    U, W, end = S["U"], S["W"], S["end"]
    el = EL + 0.14 * np.sin(0.5 * t)         # slow camera sway
    se, ce = np.sin(el), np.cos(el)
    k = smooth(t / 3.0)              # the disk spreads outwards
    rim = RIN + 1.0 + (ROUT - RIN - 1.0) * k

    # at which angle does each ray cross the disk plane?
    node = np.arctan2(-se, y * ce / b) % np.pi
    heat = np.zeros(b.size)
    seen = np.zeros(b.size, bool)
    for m in range(3):         # the disk, then its lensed copies
        a = node + m * np.pi
        f = np.minimum(a / STEP, STEPS - 1e-6)
        n0 = f.astype(int)
        f = f - n0
        u = U[n0, idx] * (1 - f) + U[n0 + 1, idx] * f
        r = 1 / u
        p = np.nonzero(~seen & (a < end * STEP)
                       & (r > RIN) & (r < rim))[0]
        up, rp, ap, fp = u[p], r[p], a[p], f[p]
        wp = W[n0[p], p] * (1 - fp) + W[n0[p] + 1, p] * fp
        xp, yp, bp = x[p], y[p], b[p]

        # where on the disk? then spin it (inner gas is faster)
        sa, ca = np.sin(ap), np.cos(ap)
        psi = np.arctan2(sa * xp / bp, ca * ce - sa * yp * se / bp)
        ph = psi - SPIN * rp ** -1.5 * t
        arms = 1 + 0.4 * np.sin(3 * ph + 2 * np.log(rp))

        # gas rushing at us is brighter, gas leaving us is dimmer
        v = np.sqrt(0.5 / (rp - 1))
        los = up / np.hypot(wp, up) * xp * ce / bp
        g = np.sqrt(1 - 1.5 * up) / (1 + v * los)
        heat[p] = ((RIN * up) ** 1.4 * g ** BEAM * arms
                   * smooth((rim - rp) / 1.2))
        seen[p] = True

    disk = 1 - np.exp(-GAIN * heat)
    show = seen & (disk > 0.06)
    lum = np.where(show, disk, 0.0)
    rgb = palette(lum)

    # twinkling stars, bent by the same gravity
    tw = 0.5 + 0.5 * np.sin(t * S["rate"] + S["tph"])
    sk = S["star"] & ~show
    lum = np.where(sk, 0.14 + 0.3 * tw ** 2, lum)
    star = np.array([190, 180, 255]) * (0.3 + 0.7 * tw[:, None])
    rgb = np.where(sk[:, None], star, rgb)

    laps = SPIN * RIN ** -1.5 * t / (2 * np.pi)
    hud = [f"tilt {np.degrees(el):4.1f} deg",
           f"inner gas {laps:4.2f} laps",
           f"{b.size:,} rays, {S['fall']:.0f}% fall in"]
    return lum.reshape(R, C), rgb.reshape(R, C, 3), hud
