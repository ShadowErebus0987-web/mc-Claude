"""The Dark Angel's face: one sculpted depth map, plus a hand-painted tone map at block resolution.

x = left/right (0 = centre line), y = up. depth() is how far the surface sits forward of the head centre.
Run `python3 face.py out.png texture_dir` for a quick front/profile preview without building the whole statue.
"""
import numpy as np

HCY, HRX, HRY, HRZ = 195.9, 14.0, 17.4, 15.6   # skull ellipsoid (centre y, radii)
XS, YS = np.arange(-20, 21), np.arange(172, 218)  # the head's block columns

# tones, dark -> light, then the line colour (indices into generate.BLOCKS)
DEEP, SHADOW, BASE, LIGHT, LINE = range(5)
TONE_BLOCKS = [5, 7, 9, 11, 0]  # cobbled deepslate, tuff, stone, andesite, blackstone


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def g2(x, y, cx, cy, sx, sy):
    return np.exp(-0.5 * ((x - cx) / sx) ** 2 - 0.5 * ((y - cy) / sy) ** 2)


def head_hw(y):
    """Half-width of the head seen from the front: skull dome above, jaw tapering to a narrow chin."""
    dome = HRX * np.sqrt(np.clip(1 - ((y - HCY) / HRY) ** 2, 0, 1))
    jaw = 4.4 + 9.4 * smoothstep(176.0, 192.5, y) ** 0.95
    return np.where(y >= 191.5, dome, jaw)


def in_window(x, y):
    """Part of the face the hair leaves open: a pointed arch under the centre parting, curtains at the sides."""
    u = np.abs(x)
    side = 9.7 + 0.6 * smoothstep(198.0, 190.0, y) - 0.35 * np.maximum(190.0 - y, 0)  # hair curtains at the sides
    return (u < np.minimum(head_hw(y) * 0.97, side)) & (y > 174) & (y < 206.5 - 0.55 * u - 0.02 * u * u)


def depth(x, y, base_weight=1.0):
    """Forward depth of the face surface. A smooth base oval plus features, so it stays one surface."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    u = np.abs(x)
    hw = np.maximum(head_hw(y), 1e-3)
    base = np.interp(y, [176, 180, 186, 192, 200, 206], [10.8, 12.3, 13.3, 14.0, 14.6, 14.2])
    d = base_weight * base * np.clip(1 - (x / hw) ** 2, 0, 1) ** 0.38

    # brow: a soft arched ridge over each eye, joined across the nose root
    brow_y = 199.2 - 0.04 * (u - 6.0) ** 2
    d += 1.0 * np.exp(-0.5 * ((y - brow_y) / 1.0) ** 2) * smoothstep(1.0, 3.0, u) * (1 - smoothstep(8.5, 11.0, u))
    d += 0.5 * g2(x, y, 0, 198.0, 2.0, 1.4)
    # eyes: a socket with the lid bulging back out of it
    d -= 2.3 * g2(u, y, 5.6, 194.6, 2.8, 1.7)
    d += 1.0 * g2(u, y, 5.6, 194.5, 2.0, 1.1)

    # nose: narrow at the root, widening and rising to the tip, with a clean underside
    ny = np.clip((196.5 - y) / 8.5, 0, 1)
    h = 0.5 + 3.2 * ny ** 1.6
    h = h * np.where(y < 188.0, np.exp(-((188.0 - y) / 1.6) ** 2), 1.0)
    h = h * np.where(y > 196.5, np.exp(-((y - 196.5) / 1.2) ** 2), 1.0)
    w = 2.0 + 1.0 * ny
    d += h * np.clip(1 - (x / w) ** 2, 0, 1) ** 2
    d += 1.0 * g2(u, y, 2.1, 187.7, 0.8, 0.9)             # nostril wings

    # cheeks
    d += 0.9 * g2(u, y, 8.0, 190.8, 2.6, 2.2)             # cheekbone
    d += 0.5 * g2(u, y, 5.0, 189.3, 2.2, 1.8)             # front of the cheek
    d -= 0.5 * g2(u, y, 7.5, 185.5, 2.2, 2.0)             # hollow below it

    # mouth and chin
    d += 0.6 * g2(x, y, 0, 183.6, 4.5, 2.4)               # the mouth sits on a slight swell
    d += 0.9 * g2(x, y, 0, 184.1, 2.6, 0.75)              # upper lip
    d -= 0.35 * g2(x, y, 0, 185.4, 0.7, 0.9)              # philtrum
    d += 1.1 * g2(x, y, 0, 182.1, 2.2, 0.85)              # lower lip
    d -= 0.7 * g2(x, y, 0, 183.1, 3.2, 0.4)               # lip line
    d -= 0.5 * g2(u, y, 3.6, 183.1, 0.8, 0.7)             # mouth corners
    d -= 0.6 * g2(x, y, 0, 180.5, 2.2, 0.7)               # groove under the lower lip
    d += 1.8 * g2(x, y, 0, 178.5, 2.5, 1.6)               # chin
    return d


# The face is drawn by hand, one character per block. Each row is one y level (top row = y 206) and runs from
# the centre line (x = 0) outwards; both sides mirror it. '=' deep, '-' shadow, '.' base, '+' light, '#' line, 'E' eye.
FACE_TOP = 206
FACE_ROWS = """
-
..-
...-
++...-
+++...-
+++....-
++..====-
...=....=-
.........-
+.-..++..-
+.-.####.-
+.--EEEE#-
+.-.EEEE.-
+........-
+....+++..-
+...+++++.-
+...++++..-
++.-.....-
++.-.....-
-=-.....--
......---
.-....---
---...---
===-..--
++....--
--...--
....--
++..--
++.--
..--
--
""".split("\n")[1:-1]
CODES = {"=": DEEP, "-": SHADOW, ".": BASE, "+": LIGHT, "#": LINE, "E": BASE}
EYE_CELLS = [(u, FACE_TOP - r) for r, row in enumerate(FACE_ROWS) for u, ch in enumerate(row) if ch == "E"]


def paint():
    """Tone of every head column, shape (len(XS), len(YS)). Columns outside the drawing stay in shadow."""
    t = np.full((len(XS), len(YS)), SHADOW, np.int8)
    for r, row in enumerate(FACE_ROWS):
        for u, ch in enumerate(row):
            for x in {u, -u}:
                t[x - XS[0], FACE_TOP - r - YS[0]] = CODES[ch]
    return t


if __name__ == "__main__":  # quick preview: front view with real textures, plus the centre profile
    import sys
    from PIL import Image
    TEX = sys.argv[2].rstrip("/") + "/"  # folder of Bedrock block textures (bedrock-samples)
    names = ["cobbled_deepslate", "tuff", "stone", "stone_andesite", "blackstone", "amethyst_block", "deepslate_tiles"]
    tex = [np.asarray(Image.open(TEX + n + ".png").convert("RGB").crop((0, 0, 16, 16)), float) for n in names]
    X, Y = np.meshgrid(XS.astype(float), YS.astype(float), indexing="ij")
    H = np.floor(depth(X, Y)).astype(int)
    T = paint().astype(int)
    for u, y in EYE_CELLS:
        T[u - XS[0], y - YS[0]] = T[-u - XS[0], y - YS[0]] = 5
    skull = 1 - (X / HRX) ** 2 - ((Y - HCY) / HRY) ** 2
    inside = (np.abs(X) <= head_hw(Y)) & (Y >= 175.8 + 0.12 * X ** 2)
    win = in_window(X, Y) & inside
    T[~win] = 6
    H[~win] = H.max() + 1                                          # hair stands proud of the skin
    S = 16
    img = np.zeros((len(YS) * S, (len(XS) + 30) * S, 3), float) + (150, 185, 230)
    for i in range(len(XS)):
        for j in range(len(YS)):
            if not (inside[i, j] or skull[i, j] > 0):
                continue
            nb = H[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]
            ao = 1 - 0.04 * min((nb > H[i, j]).sum(), 5)           # rough stand-in for smooth lighting
            r = len(YS) - 1 - j
            img[r * S:(r + 1) * S, i * S:(i + 1) * S] = tex[T[i, j]] * ao
    c = len(XS) // 2                                               # profile of the centre line, facing left
    for j in range(len(YS)):
        if inside[c, j]:
            r = len(YS) - 1 - j
            x0 = (len(XS) + 26 - H[c, j]) * S
            img[r * S:(r + 1) * S, x0:(len(XS) + 28) * S] = tex[T[c, j] if win[c, j] else 6].mean((0, 1))
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(sys.argv[1])
    assert (T == T[::-1]).all(), "face must be symmetric"
    print({n: int((T[win] == k).sum()) for k, n in enumerate(["deep", "shadow", "base", "light", "line", "eye"])})
