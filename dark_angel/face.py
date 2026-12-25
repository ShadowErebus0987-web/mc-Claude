"""The Dark Angel's face (V6), proportioned from the winged statue in the reference video (0:08.6).

That face is 8 blocks wide and was measured block by block: eyes level and wide apart (the gap is 37% of the face),
bright 1-block eyes with a half-block inner corner, a nose ending one block below them, no drawn mouth, and a chin
5.5 blocks under the eyes. Here one of its blocks is 2.25 of ours.

x = left/right (0 = centre line), u = |x|, y = up. Depth is how far the surface sits forward of the head centre.
"""
import numpy as np

HCY, HRX, HRY, HRZ = 195.6, 11.4, 16.2, 14.0      # skull ellipsoid under the hair (centre y, radii)
XS, YS = np.arange(-20, 21), np.arange(172, 218)  # the head's block columns
CHIN = 179

# stone gradient, dark -> light (indices into generate.BLOCKS). The light half is smooth, so skin reads as polished.
TONES = [17, 19, 20, 20, 21, 21]

# eyes: (u, y). Level, wide apart, calm: a bright 2x2 core, a fine inner corner and a fine outer corner.
EYE_CORE = [(5, 191), (6, 191), (5, 190), (6, 190)]
EYE_EDGE = [(4, 190), (7, 191)]
LID = [(4, 191), (4, 192), (5, 192), (6, 192), (7, 192)]    # upper lid: overhangs the eye by one block


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def g2(x, y, cx, cy, sx, sy):
    return np.exp(-0.5 * ((x - cx) / sx) ** 2 - 0.5 * ((y - cy) / sy) ** 2)


def head_hw(y):
    """Half-width of the head from the front: skull dome, soft cheeks, jaw tapering to a short rounded chin."""
    dome = HRX * np.sqrt(np.clip(1 - ((y - HCY) / HRY) ** 2, 0, 1))
    jaw = np.interp(y, [179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 190, 193, 196],
                    [2.4, 3.6, 4.6, 5.5, 6.3, 7.0, 7.7, 8.3, 8.9, 9.4, 10.1, 10.8, 11.4])
    return np.where(y >= 196, dome, np.minimum(jaw, np.where(y > 190, dome, 99)))


def depth(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    u = np.abs(x)
    hw = np.maximum(head_hw(y), 1e-3)
    base = np.interp(y, [179, 181, 184, 187, 191, 195, 206], [11.4, 12.2, 12.6, 12.9, 13.0, 13.3, 13.2])
    d = base * np.clip(1 - (x / hw) ** 2, 0, 1) ** 0.40
    d -= 1.5 * g2(u, y, 5.6, 190.8, 2.0, 1.4)       # socket
    d += 0.5 * g2(x, y, 0, 190.5, 1.2, 2.2)         # low bridge
    d += 0.5 * g2(u, y, 6.0, 187.4, 1.9, 1.3)       # soft cheek
    return d


def surface():
    """Whole-block height map: the sculpture above, with exact lids, eyes, nose, mouth and chin."""
    X, Y = np.meshgrid(XS, YS, indexing="ij")
    H = np.floor(depth(X, Y)).astype(int)
    brow = [(3, 190), (3, 191), (3, 192), (3, 193), (4, 193), (5, 193), (6, 193), (7, 193)]  # no dark pockets around the lid
    for cells, h in ((EYE_CORE + EYE_EDGE, 10), (LID, 12), (brow, 12)):
        for u, y in cells:
            H[[u - XS[0], -u - XS[0]], y - YS[0]] = h
    # small nose tip, then only a soft ledge under the upper lip for a mouth: no slot, no outline
    for y, row in {193: (12, 12, 12), 192: (12, 12, 12), 191: (12, 12, 12), 190: (12, 12, 12), 189: (13, 12, 12),
                   188: (13, 13, 12), 187: (12, 12, 12), 186: (12, 12, 12), 185: (12, 12, 12),
                   184: (12, 12, 12), 183: (12, 12, 11), 182: (11, 11, 11), 181: (11, 11, 11), 180: (11, 11, 10),
                   179: (10, 10, 8)}.items():
        for u, h in enumerate(row):
            H[[u - XS[0], -u - XS[0]], y - YS[0]] = h
    return H


def tones():
    """Index into TONES for every column: light in the middle, darker toward the hair and jaw, as in the video."""
    X, Y = np.meshgrid(XS.astype(float), YS.astype(float), indexing="ij")
    U = np.abs(X)
    v = 0.92 - 0.80 * smoothstep(0.62, 1.05, U / np.maximum(head_hw(Y), 1e-3))
    v -= 0.22 * smoothstep(184, 179, Y) * smoothstep(1, 4, U)               # the jaw sinks into shadow
    v -= 0.25 * g2(U, Y, 5.6, 192.0, 1.6, 0.6)                              # soft lid shadow, not a frown
    t = np.clip(np.round(v * (len(TONES) - 1)), 0, len(TONES) - 1).astype(int)
    for u, y in LID:
        t[[u - XS[0], -u - XS[0]], y - YS[0]] = 1
    return t


# fringe: strands rooted along the parting that cover the forehead down to just above the eyes, with uneven tips.
# (points (x, y) from root to tip, half-width, height above the head, tone)
STRANDS = [
    (((1.0, 214), (8.5, 210), (12.4, 201), (10.0, 189.0)), 2.6, 1.0, 1),
    (((1.0, 212), (6.0, 209), (10.0, 201), (7.6, 193.2)), 2.4, 1.4, 0),
    (((1.0, 210), (4.0, 207), (7.2, 201), (4.8, 193.6)), 2.3, 1.7, 1),
    (((1.0, 208), (2.2, 205), (4.0, 200), (2.0, 193.6)), 2.0, 1.9, 0),
    (((1.0, 214), (-6.8, 211), (-12.6, 202), (-9.8, 190.0)), 2.7, 1.0, 1),
    (((1.0, 212), (-4.0, 210), (-10.2, 202), (-7.8, 193.6)), 2.4, 1.4, 0),
    (((1.0, 210), (-2.0, 207), (-7.0, 202), (-5.2, 193.2)), 2.4, 1.7, 1),
    (((1.0, 208), (0.0, 205), (-3.6, 200), (-1.6, 192.8)), 2.2, 2.0, 0),
]


def fringe():
    """Height map of the front hair (-99 = none) and its tone: rounded strands, darker in the grooves between them."""
    X, Y = np.meshgrid(XS.astype(float), YS.astype(float), indexing="ij")
    base = 13.6 * np.sqrt(np.clip(1 - (X / 14.6) ** 2 - ((Y - HCY) / 18.0) ** 2, 0, 1)) - 0.30 * np.maximum(198 - Y, 0)
    under = (Y >= 195.5) & (Y < 211) & (np.abs(X) < 12)  # a closed layer below the strands, so no skin shows through
    H, T = np.where(under, np.maximum(base, np.where(Y < 203, surface() + 1, 0)), -99.0), np.full(X.shape, -1)
    t = np.linspace(0, 1, 160)[:, None]
    for pts, w, lift, tn in STRANDS:
        a, b, c, d = np.array(pts, float)
        P = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d
        dist = np.hypot(X[..., None] - P[:, 0], Y[..., None] - P[:, 1])
        W = w * np.interp(t[:, 0], [0, 0.25, 0.7, 1], [0.75, 1, 1, 0.3])
        k, q = (dist / W).argmin(-1), (dist / W).min(-1)
        h = np.where(q <= 1, base + 0.5 * lift + 1.2 * (1 - q ** 2), -99)
        up = h > H
        H[up], T[up] = h[up], (tn - ((q > 0.75) & (t[k, 0] > 0.35)))[up]
    H = np.floor(H).astype(int)
    P = np.pad(H, 1, constant_values=-99)
    return np.minimum(H, np.max([P[2:, 1:-1], P[:-2, 1:-1], P[1:-1, 2:], P[1:-1, :-2]], 0)), T  # no lone spikes


if __name__ == "__main__":
    assert (surface() == surface()[::-1]).all() and (tones() == tones()[::-1]).all(), "the face must be symmetric"
    for y in range(200, CHIN - 1, -1):
        j = y - YS[0]
        print(y, " ".join(f"{h:2d}" for h in surface()[20:33, j]), "  ", "".join(str(k) for k in tones()[20:33, j]))
