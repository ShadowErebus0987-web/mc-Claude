"""Proves that only the head and hair changed since V5: reads the finished file and compares it block by block.

Usage: python3 check.py new.mcstructure
"""
import sys

import numpy as np

from render import ORIGIN, read_structure

NAMES = ["", "torso and legs", "", "feet", "face", "hair", "wing coverts", "wing middle feathers", "wing long feathers",
         "halo", "eyes", "eyes"]
V5 = np.load("body_v5.npz")
lab = V5["lab"]
raw, pal = read_structure(sys.argv[1])
old_raw, old_pal = read_structure(sys.argv[2] if len(sys.argv) > 2 else "dark_angel.mcstructure")
assert raw.shape == old_raw.shape, "the statue's outer size changed"
crop = np.argwhere(lab != 0).min(0)
lab = lab[tuple(slice(c, c + n) for c, n in zip(crop, raw.shape))]
key = [f"{n} {sorted(s.items())}" for n, s in pal]
old_key = [f"{n} {sorted(s.items())}" for n, s in old_pal]
same = np.zeros(raw.shape, bool)
for i, k in enumerate(old_key):
    same |= (old_raw == i) & (raw == (key.index(k) if k in key else -2))
new_hair = np.load("model.npz")["lab"] == 5
head = np.zeros(raw.shape, bool)
head[ORIGIN[0] - 20:ORIGIN[0] + 21, 176:221] = True
bad = 0
for i in (1, 2, 3, 6, 7, 8, 9):
    m = (lab == i) & (old_raw >= 0)
    if i == 1:
        m &= ~head  # the skull and neck top are part of the new head
    hidden, changed = m & ~same & new_hair, m & ~same & ~new_hair
    bad += changed.sum()
    print(f"{NAMES[i] or 'arms and hands':22s} {m.sum():6d} blocks: {(m & same).sum():6d} identical, "
          f"{hidden.sum():4d} now under hair, {changed.sum():4d} changed")
extra = (raw >= 0) & (old_raw < 0) & ~head & ~new_hair
print("blocks added outside the head that are not hair:", extra.sum())
sys.exit(1 if bad else 0)
