"""crops.py OUT.png x,y,w,h[,scale] label=IMG [label=IMG ...]: the same 1:1 crop of several frames, side by side."""
import sys
from PIL import Image, ImageDraw
v = [int(t) for t in sys.argv[2].split(",")]
x, y, w, h = v[:4]
k = v[4] if len(v) > 4 else 1
ims = [a.split("=", 1) for a in sys.argv[3:]]
o = Image.new("RGB", (len(ims) * (w * k + 6), h * k + 16), "white")
d = ImageDraw.Draw(o)
for i, (n, p) in enumerate(ims):
    c = Image.open(p).convert("RGB").crop((x, y, x + w, y + h)).resize((w * k, h * k), Image.NEAREST)
    o.paste(c, (i * (w * k + 6), 16))
    d.text((i * (w * k + 6) + 3, 2), n, fill="black")
o.save(sys.argv[1])
