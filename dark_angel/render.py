"""Preview renderer for model.npz (z-buffered voxel splats). Usage: python3 render.py out_prefix"""
import sys
import numpy as np
from PIL import Image, ImageDraw

d = np.load("model.npz")
blk, cols = d["blk"], d["cols"].astype(np.float32)
occ = blk >= 0
glow = blk == 15  # invisible light blocks
solid = occ & ~glow
SX, SY, SZ = blk.shape
cx = SX / 2

# surface voxels and normals
nb = np.zeros_like(solid)
for ax in range(3):
    for sh in (1, -1):
        nb |= ~np.roll(solid, sh, axis=ax)
surf = solid & nb
p = np.argwhere(surf).astype(np.float32)
c = cols[blk[surf]]
sm = solid.astype(np.float32)
for _ in range(2):
    s = sm.copy()
    for ax in range(3):
        s = (np.roll(s, 1, ax) + s + np.roll(s, -1, ax)) / 3
    sm = s
g = np.stack(np.gradient(sm), -1)[surf]
n = -g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-6)
L = np.array([0.35, 0.8, -0.5]); L /= np.linalg.norm(L)
light = 0.5 + 0.6 * np.clip(n @ L, 0, 1)
eye = blk[surf] == 14
light[eye] = 1.35
noise = np.random.default_rng(1).uniform(0.9, 1.1, len(p))
col = np.clip(c * (light * noise)[:, None], 0, 255)
pos = p + 0.5
pos[:, 0] -= cx  # x centred


def render(cam, target, fov=35, W=900, H=900, up=(0, 1, 0)):
    cam, target = np.array(cam, float), np.array(target, float)
    f = target - cam; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    rel = pos - cam
    z = rel @ f
    ok = z > 1
    x, y, z, cc = rel[ok] @ r, rel[ok] @ u, z[ok], col[ok]
    foc = (H / 2) / np.tan(np.radians(fov) / 2)
    px = W / 2 + foc * x / z
    py = H / 2 - foc * y / z
    rad = 0.62 * foc / z
    img = np.zeros((H, W, 3), np.float32)
    yy = np.linspace(0, 1, H)[:, None]
    img[:] = (np.array([150, 185, 230]) * (1 - yy) + np.array([205, 222, 238]) * yy)[:, :, None].transpose(0, 2, 1)
    zbuf = np.full(H * W, np.inf, np.float32)
    R = int(np.ceil(rad.max()))
    offs = [(dx, dy) for dx in range(-R, R + 1) for dy in range(-R, R + 1)]
    cand = []
    for dx, dy in offs:
        m = (np.abs(dx) <= rad + 0.5) & (np.abs(dy) <= rad + 0.5)
        ix = np.rint(px[m] + dx).astype(int); iy = np.rint(py[m] + dy).astype(int)
        ok2 = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        pix = iy[ok2] * W + ix[ok2]
        zz = z[m][ok2]
        np.minimum.at(zbuf, pix, zz)
        cand.append((pix, zz, np.nonzero(m)[0][ok2]))
    flat = img.reshape(-1, 3)
    for pix, zz, idx in cand:
        w = zz <= zbuf[pix] + 1e-4
        flat[pix[w]] = cc[idx[w]]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


H = SY
VIEWS = {
    "front": ((0, H * 0.48, -520), (0, H * 0.48, 0), 38),
    "front_left": ((-330, H * 0.5, -400), (0, H * 0.48, 10), 38),
    "side": ((-520, H * 0.5, 20), (0, H * 0.48, 20), 38),
    "back": ((0, H * 0.48, 560), (0, H * 0.48, 0), 38),
    "back_right": ((330, H * 0.5, 440), (0, H * 0.48, 10), 38),
    "ground": ((0, 8, -230), (0, H * 0.55, 0), 62),
    "face": ((0, 194, -105), (0, 192, 0), 30),
    "face_angle": ((-70, 200, -85), (0, 192, 0), 30),
    "head_side": ((-110, 196, 2), (0, 192, 2), 34),
    "head_back": ((25, 205, 110), (0, 195, 0), 36),
    "hair_back": ((0, 175, 175), (0, 165, 0), 45),
    "feet_front": ((0, 30, -75), (0, 18, 0), 45),
    "feet_side": ((-60, 28, -55), (0, 15, 0), 45),
    "wings_front": ((0, 190, -330), (0, 180, 0), 42),
    "wings_left": ((-260, 180, -260), (0, 180, 15), 42),
    "top": ((0, H + 420, 14), (0, H, 15), 36),
    "front_high": ((0, H + 190, -400), (0, H * 0.52, 0), 38),
    "back_high": ((0, H + 190, 440), (0, H * 0.52, 0), 38),
}

pref = sys.argv[1] if len(sys.argv) > 1 else "prev"
want = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VIEWS)
ims = []
for name in want:
    cam, tgt, fov = VIEWS[name]
    # SZ offset: model z index 0 is the front-most block; shift cameras so z=0 ~ body centre
    zc = float(np.median(np.argwhere(surf[int(cx) - 15:int(cx) + 15, 100:200, :])[:, 2]))
    cam = (cam[0], cam[1], cam[2] + zc); tgt = (tgt[0], tgt[1], tgt[2] + zc)
    im = render(cam, tgt, fov, 700, 700)
    ImageDraw.Draw(im).text((8, 8), name, fill=(0, 0, 0))
    ims.append(im)
cols_n = 3
rows = (len(ims) + cols_n - 1) // cols_n
sheet = Image.new("RGB", (700 * cols_n, 700 * rows), "white")
for i, im in enumerate(ims):
    sheet.paste(im, ((i % cols_n) * 700, (i // cols_n) * 700))
sheet.save(f"{pref}.png")
print("saved", f"{pref}.png")
