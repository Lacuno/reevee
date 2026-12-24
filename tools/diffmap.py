"""diffmap.py A B OUT [gain]: where two frames differ: left A at a third of the size, right the largest |A-B| of each 3 x 3 px block, x gain (20)"""
import sys
import numpy as np
from PIL import Image
a, b = [np.asarray(Image.open(p).convert("RGB")).astype(float) for p in sys.argv[1:3]]
d = np.abs(a - b).max(axis=2); h, w = [x // 3 * 3 for x in d.shape]
m = d[:h, :w].reshape(h // 3, 3, w // 3, 3).max(axis=(1, 3)) * float(sys.argv[4] if len(sys.argv) > 4 else 20)
Image.fromarray(np.hstack([a[1:h:3, 1:w:3], np.repeat(np.clip(m, 0, 255)[..., None], 3, 2)]).astype(np.uint8)).save(sys.argv[3], quality=85)
