"""Builds the Dark Angel statue as voxels and writes a Bedrock .mcstructure.

Axes: x = left/right, y = up (0 = ground), z = front(-) / back(+).
Run: python3 generate.py  -> dark_angel.mcstructure + model.npz (for render.py)
"""
import math
import struct
import sys
import numpy as np

rng = np.random.default_rng(7)

# ---------------------------------------------------------------- grid
X0, X1 = -140, 140
Y0, Y1 = 0, 246
Z0, Z1 = -40, 80
GX, GY, GZ = X1 - X0, Y1 - Y0, Z1 - Z0
lab = np.zeros((GX, GY, GZ), np.uint8)
tone = np.zeros((GX, GY, GZ), np.int8)  # per-strand / per-feather shade offset

EMPTY, SKIN, LIGHT_SKIN, FEET, FACE, HAIR, W_COVERT, W_MID, W_PRIMARY, HALO, EYE, GLOW = range(12)


def gi(x, y, z):
    return int(round(x)) - X0, int(round(y)) - Y0, int(round(z)) - Z0


# ---------------------------------------------------------------- SDF helpers
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


class Field:
    """Signed-distance field over a sub-box, combined with smooth union."""

    def __init__(self, lo, hi):
        self.lo = np.array(lo)
        self.f = np.full(tuple(np.array(hi) - self.lo + 1), 1e3, np.float32)

    def _coords(self, bmin, bmax):
        a = np.maximum(np.floor(bmin).astype(int), self.lo)
        b = np.minimum(np.ceil(bmax).astype(int), self.lo + np.array(self.f.shape) - 1)
        if np.any(b < a):
            return None, None
        sl = tuple(slice(a[i] - self.lo[i], b[i] - self.lo[i] + 1) for i in range(3))
        g = np.meshgrid(*[np.arange(a[i], b[i] + 1, dtype=np.float32) for i in range(3)], indexing="ij")
        return sl, g

    def add(self, d_fn, bmin, bmax, k=3.0, sub=False):
        sl, g = self._coords(np.array(bmin), np.array(bmax))
        if sl is None:
            return
        d = d_fn(*g)
        if sub:
            self.f[sl] = np.maximum(self.f[sl], -d)
        elif k <= 0:
            self.f[sl] = np.minimum(self.f[sl], d)
        else:
            self.f[sl] = smin(self.f[sl], d, k)

    def ellipsoid(self, c, r, k=3.0, sub=False):
        c, r = np.array(c, float), np.array(r, float)

        def d(x, y, z):
            q = np.sqrt(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2)
            return (q - 1) * r.min()

        self.add(d, c - r - k, c + r + k, k, sub)

    def cone(self, a, b, ra, rb, k=3.0, sub=False):
        a, b = np.array(a, float), np.array(b, float)
        ab = b - a
        L2 = ab @ ab

        def d(x, y, z):
            t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1] + (z - a[2]) * ab[2]) / L2, 0, 1)
            r = ra + (rb - ra) * t
            return np.sqrt((x - a[0] - t * ab[0]) ** 2 + (y - a[1] - t * ab[1]) ** 2 + (z - a[2] - t * ab[2]) ** 2) - r

        m = max(ra, rb) + k
        self.add(d, np.minimum(a, b) - m, np.maximum(a, b) + m, k, sub)

    def mask(self):
        return self.f <= 0

    def paint(self, label, only_empty=False, where=None):
        m = self.mask()
        if where is not None:
            m &= where(*np.meshgrid(*[np.arange(self.lo[i], self.lo[i] + self.f.shape[i]) for i in range(3)], indexing="ij"))
        idx = np.nonzero(m)
        gx, gy, gz = idx[0] + self.lo[0] - X0, idx[1] + self.lo[1] - Y0, idx[2] + self.lo[2] - Z0
        ok = (gy >= 0) & (gy < GY)
        gx, gy, gz = gx[ok], gy[ok], gz[ok]
        if only_empty:
            e = lab[gx, gy, gz] == EMPTY
            gx, gy, gz = gx[e], gy[e], gz[e]
        lab[gx, gy, gz] = label


def stamp_points(pts, label, only_empty=False, t=0):
    """Fill the voxels containing the given float points."""
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    p = np.rint(pts).astype(int) - np.array([X0, Y0, Z0])
    ok = np.all((p >= 0) & (p < np.array([GX, GY, GZ])), axis=1)
    p = p[ok]
    if only_empty:
        p = p[lab[p[:, 0], p[:, 1], p[:, 2]] == EMPTY]
    lab[p[:, 0], p[:, 1], p[:, 2]] = label
    tone[p[:, 0], p[:, 1], p[:, 2]] = t


def tube(path, radii, label, only_empty=False, t=0):
    """Stamp spheres along a polyline (path: (N,3), radii: (N,))."""
    path = np.asarray(path, float)
    # resample at 0.5-block spacing
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(s[-1] / 0.5))
    ss = np.linspace(0, s[-1], n)
    P = np.stack([np.interp(ss, s, path[:, i]) for i in range(3)], 1)
    R = np.interp(ss, s, radii)
    offs = {}
    out = []
    for p, r in zip(P, R):
        rr = max(r, 0.55)
        key = round(rr * 4) / 4
        if key not in offs:
            m = int(math.ceil(key))
            g = np.mgrid[-m:m + 1, -m:m + 1, -m:m + 1].reshape(3, -1).T
            offs[key] = g
        g = offs[key]
        c = np.rint(p)
        d = np.linalg.norm(g + c - p, axis=1)
        out.append(g[d <= rr] + c)
    stamp_points(np.concatenate(out), label, only_empty, t)


def bezier(ctrl, n=60):
    ctrl = np.asarray(ctrl, float)
    t = np.linspace(0, 1, n)[:, None]
    k = len(ctrl) - 1
    out = np.zeros((n, 3))
    for i, c in enumerate(ctrl):
        out += math.comb(k, i) * (t ** i) * ((1 - t) ** (k - i)) * c
    return out


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ================================================================= BODY
body = Field((-48, 0, -40), (48, 240, 34))
B = body
HS = 1.3  # head scale about the neck top: a bigger head gives the face enough blocks for real features
HP = np.array([0.0, 179.0, 0.0])


def hp(p):
    return tuple(HP + (np.array(p, float) - HP) * HS)


def HE(c, r, k=3.0, sub=False):
    B.ellipsoid(hp(c), np.array(r, float) * HS, k=k * HS, sub=sub)


def HC_(a, b, ra, rb, k=3.0, sub=False):
    B.cone(hp(a), hp(b), ra * HS, rb * HS, k=k * HS, sub=sub)


# head: skull, then carved features (sculpted from the front, z negative)
HE((0, 192, 0), (10.8, 13.4, 12), k=0)
HE((0, 184, -3.5), (6.9, 8.5, 8.4), k=3)            # jaw
HE((0, 179.5, -7.5), (3.6, 2.8, 3.2), k=2)          # chin
for s in (-1, 1):
    HE((10.2 * s, 198, -5), (2.6, 4.5, 4.5), k=1.5, sub=True)   # temples (narrow the upper face)
    HE((6.8 * s, 189.5, -8.0), (3.8, 2.6, 3.2), k=2)     # cheekbones
    HE((5.8 * s, 185, -8.8), (2.6, 2.2, 2.0), k=1.5, sub=True)  # cheek hollows
    HC_((1.5 * s, 196.3, -11.4), (8.5 * s, 195.4, -8.8), 2.2, 1.6, k=1.2)  # brow ridge
    HE((5.0 * s, 192.4, -11.4), (4.0, 2.4, 3.4), k=1.0, sub=True)  # deep eye sockets
HC_((0, 196.5, -10.8), (0, 187.8, -13.6), 1.4, 2.1, k=1.2)   # nose bridge -> tip
HE((0, 187.2, -13.0), (2.3, 1.6, 1.8), k=1)           # nose tip
for s in (-1, 1):
    HE((2.2 * s, 186.8, -11.8), (1.3, 1.0, 1.4), k=0.8)     # nostril wings
    HE((1.1 * s, 186.0, -12.8), (0.6, 0.5, 0.8), k=0, sub=True)  # nostrils
HE((0, 184.3, -11.0), (0.7, 1.6, 0.8), k=0.6, sub=True)  # philtrum
HE((0, 182.9, -10.9), (3.2, 1.0, 1.3), k=0.8)         # upper lip
HE((0, 181.4, -10.7), (2.6, 1.0, 1.3), k=0.8)         # lower lip
HE((0, 182.15, -11.6), (3.0, 0.35, 0.9), k=0, sub=True)  # mouth line
HE((0, 180.0, -10.0), (2.4, 0.6, 1.2), k=0.6, sub=True)  # chin crease
# neck & shoulders
B.cone((0, 164, 1), (0, 183, 0), 6.2, 5.6, k=3)
B.cone((-19, 162, 1), (19, 162, 1), 6.5, 6.5, k=4)
for s in (-1, 1):
    B.cone((0, 167, 2), (12 * s, 164, 2), 5, 5, k=4)
    B.ellipsoid((20.5 * s, 159, 1), (7, 7.5, 7), k=3)
# torso
B.ellipsoid((0, 148, 1), (17, 18, 12), k=5)
for s in (-1, 1):
    B.ellipsoid((7.5 * s, 145, -7.5), (7, 6.5, 6), k=3)
B.ellipsoid((0, 126, 1), (13.5, 12, 10), k=8)
B.ellipsoid((0, 117, -2.5), (12.5, 9, 9), k=6)
B.ellipsoid((0, 104, 2), (21, 14, 13), k=8)
for s in (-1, 1):
    B.ellipsoid((8 * s, 100, 8), (10, 11, 9), k=4)
# legs
for s in (-1, 1):
    B.cone((11 * s, 100, 1), (9.5 * s, 58, 0), 12.5, 7.5, k=6)
    B.ellipsoid((9.5 * s, 58, -1), (7.3, 7.5, 7.3), k=3)
    B.cone((9.5 * s, 57, 0), (9 * s, 12, 2), 7, 4.5, k=3)
    B.ellipsoid((9.6 * s, 42, 3.5), (6.5, 13, 6.5), k=4)
    # feet
    B.ellipsoid((9 * s, 9, 2), (5, 5, 5), k=2)
    B.ellipsoid((9.2 * s, 4, 5), (5, 4, 5), k=2)
    B.ellipsoid((10.3 * s, 3.5, -6), (7, 4.2, 12), k=3)
    B.cone((9 * s, 10, 0), (10 * s, 5, -12), 4.5, 4, k=3)

toe_off = [-5.3, -1.8, 1.0, 3.6, 5.9]
toe_r = [1.6, 1.05, 1.0, 0.95, 0.9]
toe_tip = [-27.5, -26.5, -25.5, -24.0, -22.5]
for s in (-1, 1):
    for o, r, t in zip(toe_off, toe_r, toe_tip):
        x = 10.6 * s + o * s  # big toe (most negative offset) sits nearest the centre
        B.cone((x, 2.6, -15), (x, 1.8, t), r + 0.3, r, k=0)
    for a, b in zip(toe_off[:-1], toe_off[1:]):  # gaps between toes
        gx_ = 10.6 * s + 0.5 * (a + b) * s
        B.cone((gx_, 2, -19.5), (gx_, 2, -30), 0.55, 0.55, k=0, sub=True)

body.paint(SKIN)
# relabel feet / face
lab[:, :int(17 - Y0), :][lab[:, :int(17 - Y0), :] == SKIN] = FEET
sx, sy, sz = slice(-14 - X0, 15 - X0), slice(175 - Y0, 207 - Y0), slice(Z0 - Z0, -4 - Z0)
sub = lab[sx, sy, sz]
sub[sub == SKIN] = FACE

body_occ = lab != EMPTY

# ================================================================= ARMS (painted after hair)
arms = Field((-40, 120, -32), (40, 172, 14))
A = arms
for s in (-1, 1):
    A.cone((19 * s, 160, 2), (22 * s, 134, -1), 6, 4.6, k=2)
    A.ellipsoid((22 * s, 134, -1), (4.6, 4.6, 4.6), k=2)
    A.cone((22 * s, 134, -1), (4.4 * s, 149, -16), 4.4, 3.2, k=2)
    A.ellipsoid((2.1 * s, 153, -18), (2.2, 5, 4.6), k=1.5)          # palm
    for i, z in enumerate((-21.6, -19.6, -17.6, -15.6)):            # fingers
        top = 166 - abs(i - 1.2) * 1.6
        A.cone((2.0 * s, 156, z), (1.4 * s, top, z - 0.8), 1.15, 0.95, k=0.8)
    A.cone((2.7 * s, 151, -14), (1.6 * s, 158, -14.2), 1.25, 1.0, k=0.8)  # thumb

arm_occ = np.zeros_like(body_occ)
m = arms.mask()
idx = np.nonzero(m)
arm_occ[idx[0] + A.lo[0] - X0, idx[1] + A.lo[1] - Y0, idx[2] + A.lo[2] - Z0] = True

front_occ = body_occ | arm_occ


def col_extreme(occ, x, y, back=True):
    """Furthest-back (or front) occupied z of column (x,y); NaN if empty."""
    i, j = int(round(x)) - X0, int(round(y)) - Y0
    if not (0 <= i < GX and 0 <= j < GY):
        return np.nan
    zs = np.nonzero(occ[max(0, i - 1):i + 2, j, :].any(axis=0))[0]
    if len(zs) == 0:
        return np.nan
    return (zs.max() if back else zs.min()) + Z0


# ================================================================= HAIR
HC = np.array(hp((0.0, 192.0, 0.5)))
HR = np.array([12.4, 14.2, 13.0]) * HS


def scalp(theta, phi, extra=0.0):
    st = math.sin(theta)
    return HC + (HR + extra) * np.array([st * math.sin(phi), math.cos(theta), -st * math.cos(phi)])


def running_mean(a, w):
    if len(a) < w:
        return a
    k = np.ones(w) / w
    pad = np.pad(a, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def hair_strand(phi_start, phi_end, theta_exit, y_end, r0, layer, kind):
    """Returns (path, radii, tone)."""
    return _hair_strand(phi_start, phi_end, theta_exit, y_end, r0, layer, kind), layer


def _hair_strand(phi_start, phi_end, theta_exit, y_end, r0, layer, kind):
    """kind: 'back' hangs behind the body, 'front' falls forward over the shoulder."""
    side = 1 if math.sin(phi_end) >= 0 else -1
    pts = []
    for th in np.linspace(math.radians(4), theta_exit, 40):
        f = smoothstep(math.radians(8), math.radians(75), th)
        ph = phi_start + (phi_end - phi_start) * f
        pts.append(scalp(th, ph, extra=layer * 1.4))
    E = pts[-1]
    ys = np.arange(E[1] - 1, y_end, -0.5)
    n = len(ys)
    if n < 2:
        return np.array(pts), np.full(len(pts), r0)
    t = np.linspace(0, 1, n)
    wl = 22 + rng.uniform(-1.5, 1.5)
    ph0 = 0.9 * phi_end + rng.uniform(-0.25, 0.25)
    amp = 1.0 + 3.0 * t
    wave = amp * np.sin((E[1] - ys) / wl * 2 * math.pi + ph0)
    xs, zs = [], []
    for k, y in enumerate(ys):
        if kind == "back":
            spread = 1 + 1.1 * smoothstep(186, 145, y) - 0.45 * smoothstep(140, 100, y)
            x = E[0] * spread + wave[k]
            bz = col_extreme(body_occ, x, y, back=True)
            floor = 17.5 * smoothstep(186, 168, y) + E[2] * (1 - smoothstep(186, 168, y))
            z = floor if np.isnan(bz) else max(floor, bz + 1.3)
            z += layer * 1.6 + 0.7 * math.sin(y / 7 + ph0)
        else:
            x = E[0] + side * (2.5 + 6 * smoothstep(182, 152, y)) + 0.6 * wave[k]
            fz = col_extreme(front_occ, x, y, back=False)
            target = -4 - 6 * smoothstep(176, 150, y)
            z = target if np.isnan(fz) else min(target, fz - 1.3)
            z -= layer * 1.4
        xs.append(x)
        zs.append(z)
    xs = running_mean(np.array(xs), 5)
    zs = running_mean(np.array(zs), 9)
    # tip curl
    c = smoothstep(0.82, 1.0, t)
    cs = rng.choice([-1, 1])
    xs = xs + cs * 3.5 * c ** 1.5
    zs = zs + (1.5 if kind == "back" else -1.5) * c ** 2
    hang = np.stack([xs, ys, zs], 1)
    P = np.concatenate([np.array(pts), hang])
    R = np.concatenate([np.full(len(pts), r0), r0 * (1 - 0.55 * t ** 1.6)])
    return P, R


strands = []
# back hair: two layers
for layer, count, rbase in ((0, 30, 3.2), (1, 24, 2.4), (2, 14, 1.7)):
    phis = np.linspace(math.radians(96), math.radians(264), count) + rng.normal(0, 0.03, count)
    for ph in phis:
        y_end = rng.uniform(98, 120) if layer == 0 else rng.uniform(102, 135)
        strands.append(hair_strand(math.radians(180) + (ph - math.pi) * 0.2, ph, math.radians(108), y_end,
                                   rbase + rng.uniform(-0.3, 0.4), layer, "back"))
# side / front curtains (frame the face, fall over the shoulders)
for s in (-1, 1):
    for layer, count, rbase in ((0, 6, 2.7), (1, 5, 2.0)):
        for k in range(count):
            phs = math.radians(rng.uniform(6, 30)) * s
            phe = math.radians(rng.uniform(78, 96)) * s
            y_end = rng.uniform(128, 150)
            strands.append(hair_strand(phs, phe, math.radians(100), y_end, rbase + rng.uniform(-0.2, 0.3), layer, "front"))
for (P, R), layer in strands:
    tube(P, R, HAIR, t=(-2, 0, 2)[layer])

# hair cap so the scalp is fully covered
cap = Field((-22, 172, -22), (22, 220, 22))
cap.ellipsoid(HC, HR + 0.6, k=0)
cap.paint(HAIR, where=lambda x, y, z: ~((z < -4) & (np.abs(x) < 9.6 * HS) & (y < hp((0, 198.5, 0))[1] - 0.06 / HS * x * x)))

# curled locks beside the face
for s in (-1, 1):
    for c in ([(12, 194, -4), (16.5, 196, -5), (19.5, 195, -5), (20.5, 191.5, -5), (20, 189, -4.5)],
              [(13, 181, -4), (17.5, 182.5, -6), (20.5, 181, -6), (21.5, 177.5, -5.5), (21, 175.5, -5)]):
        P = bezier([hp((s * x, y, z)) for x, y, z in c], 50)
        tube(P, np.linspace(1.5, 0.6, len(P)) * HS, HAIR, t=1)

# keep the face clear
fx, fy, fz = np.meshgrid(np.arange(X0, X1), np.arange(Y0, Y1), np.arange(Z0, Z1), indexing="ij")
face_clear = (fz < -3) & (np.abs(fx) < 9.2 * HS) & (fy > 175) & (fy < hp((0, 198, 0))[1] - 0.06 / HS * fx * fx)
lab[face_clear & (lab == HAIR)] = EMPTY
del fx, fy, fz

# ================================================================= ARMS paint (over hair)
arms.paint(SKIN)
hx, hy, hz = np.nonzero(arm_occ)
light = (hz + Z0) < -6
lab[hx[light], hy[light], hz[light]] = LIGHT_SKIN

# ================================================================= WINGS
pre_wing = lab.copy()  # body, hair and arms stay in front of the wing roots
LE_CTRL = np.array([(0, 0), (8, 17), (18, 29), (30, 34), (48, 37), (66, 42), (80, 48), (90, 54), (96, 61)], float)


def catmull(ctrl, n):
    P = np.vstack([ctrl[0], ctrl, ctrl[-1]])
    out = []
    for i in range(1, len(P) - 2):
        for t in np.linspace(0, 1, n, endpoint=False):
            p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(ctrl[-1])
    return np.array(out)


LE = catmull(LE_CTRL, 40)
seg = np.linalg.norm(np.diff(LE, axis=0), axis=1)
LEs = np.concatenate([[0], np.cumsum(seg)])
LE_LEN = LEs[-1]


def le_at(s):
    return np.array([np.interp(s, LEs, LE[:, 0]), np.interp(s, LEs, LE[:, 1])])


def wing_z(u):
    return 9.5 + 0.26 * u + 0.0012 * u * u


ROOT = np.array([7.0, 160.0])


def to3d(side, u, v, n):
    return np.stack([side * (ROOT[0] + u), ROOT[1] + v, wing_z(u) + n], -1)


def feather(side, base_uv, ang, length, width, n_center, thick, label, bend=0.06, t=0):
    """Flat tapered feather in the wing plane, sampled densely and stamped."""
    d = np.array([math.sin(ang), -math.cos(ang)])  # ang 0 = straight down, + = outward
    perp = np.array([-d[1], d[0]])
    a = np.arange(0, 1.0, 0.35 / length)
    hw = 0.5 * width * np.clip(a / 0.12, 0, 1) * (1 - a) ** 0.55
    out = []
    for nn in np.arange(-thick / 2, thick / 2 + 0.01, 0.45):
        for ai, h in zip(a, hw):
            bs = np.arange(-h, h + 0.01, 0.4) if h > 0.2 else np.array([0.0])
            c = base_uv + d * ai * length + perp * (bend * length * ai * ai)
            uv = c[None, :] + bs[:, None] * perp[None, :]
            # slight dome so the feather centre sits proud of its edges
            nz = n_center + nn + 0.4 * (1 - (bs / max(h, 0.5)) ** 2)
            out.append(to3d(side, uv[:, 0], uv[:, 1], nz))
    stamp_points(np.concatenate(out), label, only_empty=False, t=t)


def lerp_table(t, table):
    xs, ys = zip(*table)
    return float(np.interp(t, xs, ys))


ANG = [(0, 6), (0.25, 18), (0.5, 32), (0.7, 50), (0.82, 70), (0.92, 110), (1.0, 150)]
LEN = [(0, 50), (0.35, 58), (0.6, 58), (0.78, 46), (0.9, 32), (1.0, 24)]

for side in (-1, 1):
    # flight feathers (back to front so front rows overwrite)
    rows = [  # (spacing, length factor, width, n offset, thickness, label, start t, end t)
        (4.2, 1.00, 7.5, 0.0, 2.0, W_PRIMARY, 0.0, 1.0),
        (4.0, 0.58, 7.0, 1.4, 1.6, W_MID, 0.0, 0.97),
        (4.0, 0.58, 7.0, -1.4, 1.6, W_MID, 0.0, 0.97),
        (3.6, 0.32, 6.0, 2.4, 1.4, W_COVERT, 0.0, 0.93),
        (3.6, 0.32, 6.0, -2.4, 1.4, W_COVERT, 0.0, 0.93),
        (3.0, 0.16, 5.0, 3.2, 1.2, W_COVERT, 0.0, 0.9),
        (3.0, 0.16, 5.0, -3.2, 1.2, W_COVERT, 0.0, 0.9),
    ]
    for spacing, lf, width, noff, thick, label, t0, t1 in rows:
        s_vals = np.arange(t0 * LE_LEN, t1 * LE_LEN, spacing)
        for s in s_vals[::-1]:
            t = s / LE_LEN
            ang = math.radians(lerp_table(t, ANG) + rng.normal(0, 1.5))
            length = lerp_table(t, LEN) * lf * rng.uniform(0.93, 1.05)
            base = le_at(s) - np.array([0, 1.5])
            feather(side, base, ang, length, width, noff, thick, label, t=int(rng.integers(-1, 2)))
    # rounded leading edge (the wing's 'arm')
    s = np.linspace(0, LE_LEN, 260)
    uv = np.array([le_at(v) for v in s])
    P = to3d(side, uv[:, 0], uv[:, 1], 0)
    r = 3.8 - 1.8 * (s / LE_LEN)
    tube(P, r, W_COVERT)

keep = pre_wing != EMPTY
lab[keep] = pre_wing[keep]
del pre_wing, keep

# ================================================================= EYES
ey = int(round(hp((0, 192.3, 0))[1]))
for s in (-1, 1):
    for x in range(int(round(2 * HS)), int(round(6.6 * HS)) + 1):
        i, j = x * s - X0, ey - Y0
        col = np.nonzero(lab[i, j, :] != EMPTY)[0]
        if len(col) == 0:
            continue
        k = col.min()
        lab[i, j, k] = EYE
        if k - 1 >= 0 and lab[i, j, k - 1] == EMPTY:
            lab[i, j, k - 1] = GLOW

# ================================================================= HALO
th = np.linspace(0, 2 * math.pi, 400)
R0, r0 = 15.0, 2.3
ring = np.stack([R0 * np.sin(th), np.full_like(th, hp((0, 222.0, 0))[1]), 3 + R0 * np.cos(th)], 1)
for P in (ring,):
    tube(np.vstack([P, P[:1]]), np.full(len(P) + 1, r0), HALO)

# ================================================================= HOLLOW the interior
occ = lab != EMPTY


def erode(o):
    e = o.copy()
    e[1:] &= o[:-1]; e[:-1] &= o[1:]
    e[:, 1:] &= o[:, :-1]; e[:, :-1] &= o[:, 1:]
    e[:, :, 1:] &= o[:, :, :-1]; e[:, :, :-1] &= o[:, :, 1:]
    e[0] = e[-1] = False
    return e


inner = erode(erode(occ))
lab[inner & (lab != GLOW) & (lab != EYE)] = EMPTY

# ================================================================= SHADING -> BLOCKS
BLOCKS = [  # name, states, avg colour (for previews)
    ("minecraft:blackstone", {}, (42, 35, 40)),                  # 0
    ("minecraft:polished_blackstone_bricks", {}, (48, 42, 49)),  # 1
    ("minecraft:deepslate_tiles", {}, (54, 54, 55)),             # 2
    ("minecraft:deepslate_bricks", {}, (70, 70, 71)),            # 3
    ("minecraft:polished_deepslate", {}, (72, 72, 73)),          # 4
    ("minecraft:cobbled_deepslate", {}, (77, 77, 80)),           # 5
    ("minecraft:deepslate", {"pillar_axis": "y"}, (80, 80, 82)), # 6
    ("minecraft:tuff", {}, (108, 109, 102)),                     # 7
    ("minecraft:stone_bricks", {}, (122, 121, 122)),             # 8
    ("minecraft:stone", {}, (125, 125, 125)),                    # 9
    ("minecraft:cobblestone", {}, (127, 127, 127)),              # 10
    ("minecraft:andesite", {}, (136, 136, 136)),                 # 11
    ("minecraft:polished_andesite", {}, (132, 134, 133)),        # 12
    ("minecraft:smooth_stone", {}, (158, 158, 158)),             # 13
    ("minecraft:amethyst_block", {}, (133, 97, 191)),            # 14
    ("minecraft:light_block_15", {}, (255, 255, 255)),           # 15
    ("minecraft:polished_tuff", {}, (97, 104, 99)),              # 16
]
RAMPS = {
    SKIN: [2, 4, 5, 6, 7, 16, 8, 9, 11],
    FACE: [4, 6, 7, 9],
    LIGHT_SKIN: [5, 7, 8, 9, 10, 11, 12, 13],
    FEET: [5, 7, 8, 9, 10, 11, 12, 13],
    HAIR: [1, 2, 3, 4, 5, 6, 7],
    W_PRIMARY: [0, 1, 2, 3, 4, 5, 6],
    W_MID: [2, 3, 4, 5, 6, 7, 8],
    W_COVERT: [4, 5, 6, 7, 8, 9, 11],
    HALO: [2, 3, 4, 5, 6, 7],
}

occ = lab != EMPTY
solid = (occ & (lab != GLOW)).astype(np.float32)


def box_blur(a, r):
    for ax in range(3):
        c = np.cumsum(np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in range(3)]), axis=ax)
        hi = np.take(c, np.arange(2 * r + 1, c.shape[ax]), axis=ax)
        lo = np.take(c, np.arange(0, c.shape[ax] - 2 * r - 1), axis=ax)
        a = (hi - lo) / (2 * r + 1)
    return a


sm = box_blur(box_blur(solid, 1), 1)
gx, gy, gz = np.gradient(sm)
nx, ny, nz = -gx, -gy, -gz
nl = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
Ldir = np.array([0.2, 0.9, -0.35])
Ldir /= np.linalg.norm(Ldir)
diffuse = np.clip((nx * Ldir[0] + ny * Ldir[1] + nz * Ldir[2]) / nl, 0, 1)
ao = 1 - box_blur(solid, 3)  # open space around the voxel
del gx, gy, gz, nx, ny, nz, nl, sm

blk = np.full(lab.shape, -1, np.int32)
for region, ramp in RAMPS.items():
    m = lab == region
    if not m.any():
        continue
    if region == FACE:  # face: light by surface angle, little ambient darkening from the hair around it
        b = 0.9 * diffuse[m] + 0.3 * ao[m]
    else:
        b = 0.5 * diffuse[m] + 0.9 * ao[m] + rng.normal(0, 0.025, m.sum())
    lo_, hi_ = np.percentile(b, [3, 97])
    q = np.clip((b - lo_) / (hi_ - lo_ + 1e-6), 0, 0.999)
    k = np.clip((q * len(ramp)).astype(int) + tone[m], 0, len(ramp) - 1)
    blk[m] = np.array(ramp)[k]
blk[lab == EYE] = 14
blk[lab == GLOW] = 15

# ================================================================= CROP + EXPORT
occ = blk >= 0
xs, ys, zs = [np.nonzero(occ.any(axis=a))[0] for a in ((1, 2), (0, 2), (0, 1))]
blk = blk[xs[0]:xs[-1] + 1, ys[0]:ys[-1] + 1, zs[0]:zs[-1] + 1]
lab_c = lab[xs[0]:xs[-1] + 1, ys[0]:ys[-1] + 1, zs[0]:zs[-1] + 1]
size = blk.shape
print("size (x,y,z):", size, "blocks:", int((blk >= 0).sum()))
print("statue centre x offset:", -X0 - xs[0], " front z offset:", 0 - Z0 - zs[0])

# compact the palette to used blocks only
used = sorted(set(np.unique(blk)) - {-1})
remap = np.full(len(BLOCKS) + 1, -1, np.int32)
for i, u in enumerate(used):
    remap[u] = i
idx = np.where(blk >= 0, remap[blk], -1).astype("<i4").ravel(order="C")  # x slowest, z fastest


# ---- little-endian NBT writer
def w_str(s):
    b = s.encode()
    return struct.pack("<H", len(b)) + b


def tag(t, name, payload):
    return bytes([t]) + w_str(name) + payload


def compound(items):
    return b"".join(items) + b"\x00"


def t_int(name, v):
    return tag(3, name, struct.pack("<i", v))


def t_str(name, v):
    return tag(8, name, w_str(v))


def t_comp(name, items):
    return tag(10, name, compound(items))


def list_ints(vals):
    return bytes([3]) + struct.pack("<i", len(vals)) + np.asarray(vals, "<i4").tobytes()


VERSION = 18168865  # 1.21.60.33 block-state version
palette = []
for u in used:
    name, states, _ = BLOCKS[u]
    st = [t_str(k, v) for k, v in states.items()]
    palette.append(compound([t_str("name", name), t_comp("states", st), t_int("version", VERSION)]))

n = idx.size
layer0 = bytes([3]) + struct.pack("<i", n) + idx.tobytes()
layer1 = bytes([3]) + struct.pack("<i", n) + np.full(n, -1, "<i4").tobytes()
block_indices = tag(9, "block_indices", bytes([9]) + struct.pack("<i", 2) + layer0 + layer1)
structure = t_comp("structure", [
    block_indices,
    tag(9, "entities", bytes([10]) + struct.pack("<i", 0)),
    t_comp("palette", [t_comp("default", [
        tag(9, "block_palette", bytes([10]) + struct.pack("<i", len(palette)) + b"".join(palette)),
        t_comp("block_position_data", []),
    ])]),
])
root = tag(10, "", compound([
    t_int("format_version", 1),
    tag(9, "size", list_ints(size)),
    structure,
    tag(9, "structure_world_origin", list_ints([0, 0, 0])),
]))
out = sys.argv[1] if len(sys.argv) > 1 else "dark_angel.mcstructure"
with open(out, "wb") as f:
    f.write(root)
cols = np.array([b[2] for b in BLOCKS] + [(0, 0, 0)], np.uint8)
np.savez_compressed("model.npz", blk=blk, cols=cols, lab=lab_c)
print("wrote", out, len(root) // 1024, "KiB;", "palette:", [BLOCKS[u][0] for u in used])
