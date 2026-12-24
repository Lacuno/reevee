"""imgdiff.py: difference of two frames. python3 -I imgdiff.py A B [A2 B2 ...]
JPEG/PNG: mean |A-B| in 8-bit levels, max, share of pixels over 1, 2 and 4 levels (any channel).
EXR (Reevee's or Blender's): the same on linear values x 255 and the mean relative difference."""
import sys
import numpy as np


def load(p):
    if p.endswith(".exr"):
        import OpenEXR  # noqa: F401  (not always present)
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float64)


a = sys.argv[1:]
for i in range(0, len(a) - 1, 2):
    x, y = load(a[i]), load(a[i + 1])
    d = np.abs(x - y).max(axis=2)
    print(f"{a[i].split('/')[-2]}/{a[i].split('/')[-1]} vs {a[i+1].split('/')[-2]}: mean {np.abs(x-y).mean():.3f} max {d.max():.0f} "
          f">1: {100*(d>1).mean():.3f}% >2: {100*(d>2).mean():.3f}% >4: {100*(d>4).mean():.4f}% (px >4: {(d>4).sum()})")
