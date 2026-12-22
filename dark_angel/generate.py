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
# ================================================================= HEAD (one continuous sculpted surface)
HCY, HRX, HRY, HRZ = 195.9, 14.0, 17.4, 15.6   # skull ellipsoid (centre y, radii)
HAIRLINE = 204.5


def g2(x, y, cx, cy, sx, sy):
    return np.exp(-0.5 * ((x - cx) / sx) ** 2 - 0.5 * ((y - cy) / sy) ** 2)


def head_hw(y):
    """Half-width of the head seen from the front: skull dome above, jaw tapering to the chin below."""
    dome = HRX * np.sqrt(np.clip(1 - ((y - HCY) / HRY) ** 2, 0, 1))
    jaw = 5.0 + 8.8 * smoothstep(176.0, 192.0, y) ** 0.85
    return np.where(y >= 191, dome, jaw)


def face_depth(x, y):
    """z of the face surface (negative = forward). Base oval plus smooth features, so it is one surface."""
    hw = np.maximum(head_hw(y), 1e-3)
    Df = np.interp(y, [176, 180, 186, 192, 200, 206], [10.8, 12.3, 13.3, 14.0, 14.6, 14.2])
    z = -Df * np.clip(1 - (x / hw) ** 2, 0, 1) ** 0.38
    f = np.zeros_like(x)
    for s in (-1, 1):
        f += 1.3 * g2(x, y, 4.6 * s, 196.7, 3.2, 1.1)      # brow
        f -= 2.2 * g2(x, y, 5.3 * s, 194.0, 2.0, 1.2)      # eye socket
        f += 1.5 * g2(x, y, 7.7 * s, 191.4, 2.8, 2.0)      # cheekbone
        f -= 0.8 * g2(x, y, 7.0 * s, 186.3, 2.4, 1.8)      # hollow under the cheekbone
        f += 1.1 * g2(x, y, 2.0 * s, 188.6, 1.0, 0.9)      # nostril wing
        f -= 0.8 * g2(x, y, 3.3 * s, 182.8, 0.8, 0.8)      # mouth corner
    f += 0.6 * g2(x, y, 0, 196.9, 6.0, 1.2)                # brow band
    f += 0.6 * g2(x, y, 0, 198.8, 2.0, 1.2)                # glabella: smooth bridge into the forehead
    ny = np.clip((197.0 - y) / 8.4, 0, 1)                  # nose: bridge -> tip
    amp = (0.8 + 3.6 * ny ** 1.6) * np.where(y < 188.6, np.exp(-((188.6 - y) / 0.9) ** 2), 1.0)
    amp *= np.where(y > 197.5, np.exp(-((y - 197.5) / 1.0) ** 2), 1.0)
    f += amp * np.exp(-0.5 * (x / (1.05 + 0.55 * ny)) ** 2)
    f -= 0.4 * g2(x, y, 0, 185.2, 0.6, 0.8)                # philtrum
    f += 1.5 * g2(x, y, 0, 183.6, 2.6, 0.75)               # upper lip
    f += 1.4 * g2(x, y, 0, 182.0, 2.1, 0.8)                # lower lip
    f -= 0.9 * g2(x, y, 0, 182.8, 2.4, 0.35)               # lip line
    f -= 0.7 * g2(x, y, 0, 180.7, 2.0, 0.6)                # groove under the lower lip
    f += 1.5 * g2(x, y, 0, 178.6, 2.4, 1.6)                # chin
    return z - f


hx_, hy_, hz_ = np.meshgrid(np.arange(-20, 21, dtype=float), np.arange(172, 218, dtype=float),
                            np.arange(-26, 22, dtype=float), indexing="ij")
hx2, hy2 = hx_[:, :, 0], hy_[:, :, 0]
skull = np.clip(1 - (hx2 / HRX) ** 2 - ((hy2 - HCY) / HRY) ** 2, 0, 1)
hw2 = head_hw(hy2)
m_face = (1 - smoothstep(0.72, 1.0, np.abs(hx2) / np.maximum(hw2, 1e-3))) * (1 - smoothstep(HAIRLINE - 1, HAIRLINE + 4, hy2))
m_face = np.where(hy2 < 191, 1.0, m_face)
front = m_face * face_depth(hx2, hy2) + (1 - m_face) * (-HRZ * np.sqrt(skull))
back = np.maximum(HRZ * np.sqrt(skull), 3.0)
inside2 = (np.abs(hx2) <= hw2) & (hy2 >= 175.8 + 0.12 * hx2 ** 2)
head = inside2[:, :, None] & (hz_ >= front[:, :, None]) & (hz_ <= back[:, :, None])
hi = np.nonzero(head)
lab[(hx_[hi] - X0).astype(int), (hy_[hi] - Y0).astype(int), (hz_[hi] - Z0).astype(int)] = SKIN
del hx_, hy_, hz_, head, hi

# relabel feet / face
lab[:, :int(17 - Y0), :][lab[:, :int(17 - Y0), :] == SKIN] = FEET
sx, sy, sz = slice(-15 - X0, 16 - X0), slice(174 - Y0, int(HAIRLINE) + 2 - Y0), slice(Z0 - Z0, -5 - Z0)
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
HC = np.array([0.0, HCY, 0.0])
HR = np.array([HRX, HRY, HRZ])


def running_mean(a, w):
    if len(a) < w:
        return a
    k = np.ones(w) / w
    pad = np.pad(a, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def slerp(a, b, t):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    om = math.acos(np.clip(a @ b, -1, 1))
    if om < 1e-4:
        return np.outer(1 - t, a) + np.outer(t, b)
    return (np.outer(np.sin((1 - t) * om), a) + np.outer(np.sin(t * om), b)) / math.sin(om)


def lock(p, side, layer, r0, y_end):
    """One lock: root on the parting at position p (0 = forehead, 1 = crown), lies on the skull,
    leaves the head at its own point on the side/back, then hangs."""
    beta = math.radians(-58 + 133 * p)                     # along the parting, front -> back
    root = np.array([side * 0.05, math.cos(beta), math.sin(beta)])
    phi = math.radians(68 + 112 * p ** 0.9)                # where it leaves the head, front-side -> back
    th = math.radians(104 if phi < math.radians(110) else 118)
    exitd = np.array([side * math.sin(th) * math.sin(phi), math.cos(th), -math.sin(th) * math.cos(phi)])
    dirs = slerp(root, exitd, np.linspace(0, 1, 50))
    lift = (1.4, 2.4, 4.2)[layer] * (0.45 + 0.55 * smoothstep(-0.7, 0.0, dirs[:, 2]))  # lies flatter at the forehead
    pts = HC + dirs * (HR + lift[:, None])
    kind = "front" if phi < math.radians(110) else "back"
    E = pts[-1]
    ys = np.arange(E[1] - 0.5, y_end, -0.5)
    n = len(ys)
    t = np.linspace(0, 1, n)
    ph0 = 0.9 * phi * side + rng.uniform(-0.25, 0.25)
    wave = (0.8 + 3.0 * t) * np.sin((E[1] - ys) / (22 + rng.uniform(-1.5, 1.5)) * 2 * math.pi + ph0)
    xs, zs = [], []
    for k, y in enumerate(ys):
        if kind == "back":
            spread = 1 + 0.9 * smoothstep(190, 150, y) - 0.4 * smoothstep(140, 100, y)
            x = E[0] * spread + wave[k]
            bz = col_extreme(body_occ, x, y, back=True)
            floor = E[2] + (17.5 - E[2]) * smoothstep(190, 168, y)
            z = floor if np.isnan(bz) else max(floor, bz + 1.3)
            z += layer * 1.4 + 0.6 * math.sin(y / 7 + ph0)
        else:  # falls beside the face, behind the jaw, then forward over the shoulder
            out = max(float(head_hw(min(y, 191.0))) + 2.0, abs(E[0])) if y > 175 else abs(E[0])
            x = side * (out + 6 * smoothstep(178, 152, y)) + 0.6 * wave[k]
            fz = col_extreme(front_occ, x, y, back=False)
            target = E[2] + (-9 - E[2]) * smoothstep(180, 152, y)
            z = target if np.isnan(fz) else min(target, fz - 1.3)
            z -= layer * 1.2
        xs.append(x)
        zs.append(z)
    xs = running_mean(np.array(xs), 7)
    zs = running_mean(np.array(zs), 9)
    c = smoothstep(0.85, 1.0, t)                           # tip turns slightly
    xs = xs + rng.choice([-1, 1]) * 3.0 * c ** 1.5
    # wind: locks fan out to their own side, more the further they fall, tips lifting toward horizontal
    w = ((E[1] - ys) / max(E[1] - y_end, 1.0)) ** 1.1
    wmax = (rng.uniform(34, 46) if kind == "back" else rng.uniform(26, 36)) * (1.0 - 0.12 * layer)
    xs = xs + side * wmax * w
    ys = ys + 0.3 * wmax * w ** 1.3
    hang = np.stack([xs, ys, zs], 1)
    P = np.concatenate([pts, hang])
    R = np.concatenate([np.full(len(pts), r0), r0 * (1 - 0.55 * t ** 1.6)])
    return P, R


# dark under-layer: hair volume over the whole scalp, outside the face
cap = Field((-22, 172, -22), (22, 220, 22))
cap.ellipsoid(HC, HR + 1.0, k=0)
cap.paint(HAIR, only_empty=True,
          where=lambda x, y, z: (z > -6) | (y > HAIRLINE + 0.5 - 0.03 * x * x))
tone[lab == HAIR] = -2
fr = lab[:, :, :-6 - Z0]
tone[:, :, :-6 - Z0][fr == HAIR] = 0  # no dark band along the hairline

for side in (-1, 1):
    # fewer, separate top locks over a darker mass, so the grooves between them show
    for layer, count, rbase in ((0, 18, 2.6), (1, 14, 2.1), (2, 12, 1.8)):
        ps = np.clip(np.linspace(0, 1, count) + rng.uniform(-0.35, 0.35, count) / count, 0, 1)
        for li, p in enumerate(ps):
            y_front = rng.uniform(132, 150)
            y_back = rng.uniform(98, 122) if layer == 0 else rng.uniform(104, 135)
            P, R = lock(p, side, layer, rbase + rng.uniform(-0.2, 0.3), y_back if p > 0.3 else y_front)
            tube(P, R, HAIR, only_empty=True, t=(-1, 1, 1 + li % 2)[layer])  # hair never replaces skin

# keep the face clear below the hairline
fx, fy, fz = np.meshgrid(np.arange(X0, X1), np.arange(Y0, Y1), np.arange(Z0, Z1), indexing="ij")
face_clear = (fz < -5) & (np.abs(fx) < head_hw(fy.astype(float)) * 0.97) & (fy > 174) & (fy < HAIRLINE - 0.03 * fx * fx)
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


ROOT = np.array([7.0, 150.0])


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
    r = 4.6 - 2.2 * (s / LE_LEN)
    tube(P, r, W_COVERT)

keep = pre_wing != EMPTY
lab[keep] = pre_wing[keep]
del pre_wing, keep

# ================================================================= EYES
ey = 194
for s in (-1, 1):
    for x in range(3, 9):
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
R0, r0 = 17.0, 2.4
ring = np.stack([R0 * np.sin(th), np.full_like(th, 224.0), 3 + R0 * np.cos(th)], 1)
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
    FACE: [4, 6, 7, 16, 9],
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
Lf = np.array([0.15, 0.5, -0.85]) / np.linalg.norm([0.15, 0.5, -0.85])
diffuse_face = np.clip((nx * Lf[0] + ny * Lf[1] + nz * Lf[2]) / nl, 0, 1)
ao = 1 - box_blur(solid, 3)  # open space around the voxel
del gx, gy, gz, nx, ny, nz, nl, sm

blk = np.full(lab.shape, -1, np.int32)
for region, ramp in RAMPS.items():
    m = lab == region
    if not m.any():
        continue
    if region == FACE:  # face: light by surface angle, little ambient darkening from the hair around it
        b = 1.0 * diffuse_face[m] + 0.25 * ao[m]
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
