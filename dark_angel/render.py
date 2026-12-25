"""Draws a .mcstructure the way Minecraft shows it without shaders.

Reads the blocks straight from the structure file and ray-casts them with the real 16x16 textures, the game's
fixed per-side brightness, smooth lighting (corner shading), and flood-filled sky and block light.

Usage: python3 render.py statue.mcstructure texture_dir out.png view[,view...] [size]     (needs numpy, numba, Pillow)
"""
import struct
import sys

import numpy as np
from numba import njit, prange
from PIL import Image

ORIGIN = (127, 0, 29)  # where the statue's centre line stands inside the structure (generate.py prints it)
PILLAR = {"deepslate": ("deepslate", "deepslate_top"), "polished_basalt": ("polished_basalt_side", "polished_basalt_top"),
          "pearlescent_froglight": ("pearlescent_froglight_side", "pearlescent_froglight_top")}
EMIT = {"pearlescent_froglight": 15}
SEE_THROUGH = {"purple_stained_glass", "magenta_stained_glass"}


def read_structure(path):
    """Block index array [x, y, z] (-1 = nothing) and the palette as (name, states)."""
    b = open(path, "rb").read()

    def rd(o, t):
        if t == 1:
            return b[o], o + 1
        if t == 3:
            return struct.unpack_from("<i", b, o)[0], o + 4
        if t == 8:
            n = struct.unpack_from("<H", b, o)[0]
            return b[o + 2:o + 2 + n].decode(), o + 2 + n
        if t == 9:
            et, n = b[o], struct.unpack_from("<i", b, o + 1)[0]
            o += 5
            if et == 3:
                return np.frombuffer(b, "<i4", n, o), o + 4 * n
            out = []
            for _ in range(n):
                v, o = rd(o, et)
                out.append(v)
            return out, o
        if t == 10:
            d = {}
            while b[o]:
                tt, n = b[o], struct.unpack_from("<H", b, o + 1)[0]
                name = b[o + 3:o + 3 + n].decode()
                d[name], o = rd(o + 3 + n, tt)
            return d, o + 1
        raise ValueError(f"unexpected NBT tag {t}")

    root, end = rd(3, 10)
    assert end == len(b), "trailing bytes in the structure file"
    l0, l1 = root["structure"]["block_indices"]
    pal = root["structure"]["palette"]["default"]["block_palette"]
    size = [int(v) for v in root["size"]]
    assert len(l0) == len(l1) == np.prod(size) and l0.max() < len(pal) and (l1 == -1).all()
    return l0.reshape(size), [(p["name"].split(":")[1], p["states"]) for p in pal]


@njit(cache=True)
def flood(light, opaque):
    """Spread light one level per block through everything that is not opaque."""
    X, Y, Z = light.shape
    q = [(0, 0, 0)]
    q.clear()
    for x in range(X):
        for y in range(Y):
            for z in range(Z):
                if light[x, y, z] > 1:
                    q.append((x, y, z))
    h = 0
    while h < len(q):
        x, y, z = q[h]
        h += 1
        n = light[x, y, z] - 1
        if n <= 0:
            continue
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            a, b, c = x + dx, y + dy, z + dz
            if 0 <= a < X and 0 <= b < Y and 0 <= c < Z and not opaque[a, b, c] and light[a, b, c] < n:
                light[a, b, c] = n
                q.append((a, b, c))


@njit(cache=True)
def level(l):
    f = l / 15.0
    b = f / (4 - 3 * f)
    return 0.5 * b + 0.5 * (1 - (1 - b) ** 4)  # the game's default brightness setting


@njit(parallel=True, cache=True)
def cast(vox, faces, tex, opaque, sky, lamp, cam, f, r, u, k, W, H, night, ground):
    X, Y, Z = vox.shape
    img = np.zeros((H, W, 3), np.float32)
    dim = np.array([X, Y, Z])
    for py in prange(H):
        for px in range(W):
            a = ((px + .5) / W * 2 - 1) * k * W / H
            b = (1 - (py + .5) / H * 2) * k
            d = f + a * r + b * u
            d = d / np.sqrt((d ** 2).sum())
            up = min(max(d[1] * 1.2 + 0.25, 0.0), 1.0)
            if night:
                col = np.array([16. - 8 * up, 18. - 8 * up, 34. - 12 * up])
            else:
                col = np.array([196. - 70 * up, 214. - 46 * up, 240. - 4 * up])
            tg = 1e9
            if ground and d[1] < 0:  # flat grass at the statue's feet
                tg = (0 - cam[1]) / d[1]
                fade = np.exp(-tg / 900)
                gx, gz = int(np.floor((cam[0] + d[0] * tg))), int(np.floor(cam[2] + d[2] * tg))
                g = 0.94 + 0.12 * (((gx * 7349 + gz * 9151) ^ (gx * 31)) % 17) / 17
                base = np.array([96., 150., 62.]) * g * (0.13 if night else 1.0)
                col = col * (1 - fade) + base * fade
            thru = np.ones(3)
            acc = np.zeros(3)
            # enter the box
            t0, t1 = 0.0, tg
            ax = 0
            for i in range(3):
                di = d[i] if abs(d[i]) > 1e-9 else 1e-9
                ta, tb = (0 - cam[i]) / di, (dim[i] - cam[i]) / di
                if ta > tb:
                    ta, tb = tb, ta
                if ta > t0:
                    t0, ax = ta, i
                t1 = min(t1, tb)
            if t0 < t1:
                p = cam + d * (t0 + 1e-6)
                c = np.zeros(3, np.int64)
                st = np.zeros(3, np.int64)
                tm = np.zeros(3)
                td = np.zeros(3)
                for i in range(3):
                    di = d[i] if abs(d[i]) > 1e-9 else 1e-9
                    c[i] = min(max(int(np.floor(p[i])), 0), dim[i] - 1)
                    st[i] = 1 if di > 0 else -1
                    td[i] = abs(1 / di)
                    tm[i] = ((c[i] + (1 if di > 0 else 0)) - cam[i]) / di
                t = t0
                prev = -1
                while True:
                    v = vox[c[0], c[1], c[2]]
                    if v >= 0 and faces[v, 0] >= 0 and v != prev:
                        q = cam + d * t
                        fr = q - c
                        side = ax * 2 + (1 if st[ax] < 0 else 0)
                        if ax == 0:
                            uu, vv, A, B = fr[2], fr[1], 2, 1
                        elif ax == 1:
                            uu, vv, A, B = fr[0], fr[2], 0, 2
                        else:
                            uu, vv, A, B = fr[0], fr[1], 0, 1
                        uu, vv = min(max(uu, 0.), .9999), min(max(vv, 0.), .9999)
                        tx = tex[faces[v, side], int((1 - vv) * 16) % 16, int(uu * 16)]
                        # smooth lighting: average the four cells around each corner of this side
                        n = c.copy()
                        n[ax] -= st[ax]
                        inside = 0 <= n[ax] < dim[ax]
                        s0 = sky[n[0], n[1], n[2]] if inside else 15
                        b0 = lamp[n[0], n[1], n[2]] if inside else 0
                        ao = sl = bl = 0.0
                        for ia in (0, 1):
                            for ib in (0, 1):
                                w = (uu if ia else 1 - uu) * (vv if ib else 1 - vv)
                                occ1 = occ2 = False
                                ca, cs, cb = 1.0, float(s0), float(b0)
                                for m in range(3):
                                    e = n.copy()
                                    if m != 1:
                                        e[A] += 2 * ia - 1
                                    if m != 0:
                                        e[B] += 2 * ib - 1
                                    ok = inside and 0 <= e[0] < X and 0 <= e[1] < Y and 0 <= e[2] < Z
                                    o = ok and opaque[e[0], e[1], e[2]]
                                    if m == 0:
                                        occ1 = o
                                    elif m == 1:
                                        occ2 = o
                                    elif occ1 and occ2:
                                        o = True
                                    ca += 0.2 if o else 1.0
                                    cs += s0 if (o or not ok) else sky[e[0], e[1], e[2]]
                                    cb += b0 if (o or not ok) else lamp[e[0], e[1], e[2]]
                                ao += w * ca / 4
                                sl += w * cs / 4
                                bl += w * cb / 4
                        shade = 0.6 if ax == 0 else (0.8 if ax == 2 else (1.0 if st[1] < 0 else 0.5))
                        S, L = level(sl), level(bl)
                        for i in range(3):
                            sc = (0.16, 0.18, 0.27)[i] if night else 1.0
                            lc = (1.0, 0.95, 0.90)[i]
                            lm = min(1.0, 0.03 + S * sc + L * lc)
                            acc[i] += thru[i] * tx[3] * tx[i] * lm * shade * ao
                            thru[i] *= 1 - tx[3]
                        if tx[3] > 0.99:
                            break
                    prev = v
                    ax = 0 if tm[0] < tm[1] and tm[0] < tm[2] else (1 if tm[1] < tm[2] else 2)
                    t = tm[ax]
                    c[ax] += st[ax]
                    tm[ax] += td[ax]
                    if t > t1 or c[ax] < 0 or c[ax] >= dim[ax]:
                        break
            for i in range(3):
                img[py, px, i] = acc[i] + thru[i] * col[i]
    return img


class Scene:
    def __init__(self, path, texdir):
        raw, pal = read_structure(path)
        self.pal, self.raw = pal, raw
        pad = 16  # room for light to spread around the statue
        vox = np.full([s + 2 * pad for s in raw.shape], -1, np.int32)
        vox[pad:-pad, pad:-pad, pad:-pad] = raw
        self.vox, self.off = vox, np.array(ORIGIN) + pad + np.array([.5, 0, .5])
        names, faces = [], np.full((len(pal), 6), -1)

        def tid(n):
            if n not in names:
                names.append(n)
            return names.index(n)
        for i, (n, st) in enumerate(pal):
            if n.startswith("light_block"):
                continue
            side, end = PILLAR.get(n, (n, n))
            axis = "xyz".index(st.get("pillar_axis", "y"))
            faces[i] = [tid(end if j // 2 == axis else side) for j in range(6)]
        self.faces = faces
        tex = []
        for n in names:
            a = np.asarray(Image.open(f"{texdir}/{n}.png").convert("RGBA").crop((0, 0, 16, 16)), np.float64).copy()
            a[..., 3] /= 255
            tex.append(a)
        self.tex = np.array(tex)
        clear = [i for i, (n, _) in enumerate(pal) if n.startswith("light_block") or n in SEE_THROUGH]
        self.opaque = (vox >= 0) & ~np.isin(vox, clear)
        above = np.logical_or.accumulate(self.opaque[:, ::-1], axis=1)[:, ::-1]
        self.sky = np.where(above, 0, 15).astype(np.int8)
        self.sky[:, :pad] = 0
        flood(self.sky, self.opaque)
        self.lamp = np.zeros(vox.shape, np.int8)
        for i, (n, _) in enumerate(pal):
            e = int(n.rsplit("_", 1)[1]) if n.startswith("light_block_") else EMIT.get(n, 0)
            if e:
                self.lamp[vox == i] = e
        flood(self.lamp, self.opaque)

    def shot(self, cam, target, fov, W, H=None, night=False, ground=True, ss=2):
        H = H or W
        cam, target = np.array(cam, float), np.array(target, float)
        f = target - cam
        f /= np.linalg.norm(f)
        r = np.cross(f, (0, 1, 0))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        vox = self.vox
        pad_cam = cam + self.off + (0, 0, 0)
        # the ground plane sits at the pad height, so shift y by handing the caster a camera in box coordinates
        img = cast(vox[:, 16:], self.faces, self.tex, self.opaque[:, 16:], self.sky[:, 16:], self.lamp[:, 16:],
                   np.array([pad_cam[0], cam[1], pad_cam[2]]), f, r, u, np.tan(np.radians(fov / 2)),
                   W * ss, H * ss, night, ground)
        img = img.reshape(H, ss, W, ss, 3).mean((1, 3))
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


FACE = (0, 191, -6)


def around(deg, dist, dy=0, t=FACE):
    """Camera position circling the face: 0 = front, +90 = the statue's side on the viewer's right."""
    a = np.radians(deg)
    return (t[0] - dist * np.sin(a), t[1] + dy, t[2] - dist * np.cos(a))


VIEWS = {  # camera, target, field of view, night
    "face": (around(0, 80), FACE, 30, False),
    "left34": (around(-42, 84, 2), FACE, 30, False),
    "right34": (around(42, 84, 2), FACE, 30, False),
    "profile": (around(-90, 90, 0), (0, 191, -2), 32, False),
    "front": ((0, 118, -480), (0, 112, 0), 31, False),
    "back": ((0, 118, 510), (0, 112, 0), 31, False),
    "ground": ((58, 2, -180), (0, 101, 0), 62, False),
    "night": (around(0, 130, -6), (0, 186, -6), 34, True),
    "night_face": (around(0, 80), FACE, 30, True),
    "far": (around(0, 150, -4), (0, 196, 0), 26, False),
    "head_back": (around(180, 110, 8), (0, 190, 0), 40, False),
    "crown": ((0, 262, -90), (0, 200, 0), 30, False),
    "top": ((0, 560, -1), (0, 228, 0), 36, False),
}

if __name__ == "__main__":
    path, texdir, out, views = sys.argv[1:5]
    W = int(sys.argv[5]) if len(sys.argv) > 5 else 900
    scene = Scene(path, texdir)
    ims = [scene.shot(c, t, fov, W, night=n) for c, t, fov, n in (VIEWS[v] for v in views.split(","))]
    cols = min(3, len(ims))
    sheet = Image.new("RGB", (W * cols, W * -(-len(ims) // cols)), "white")
    for i, im in enumerate(ims):
        sheet.paste(im, (i % cols * W, i // cols * W))
    sheet.save(out)
    print("saved", out)
