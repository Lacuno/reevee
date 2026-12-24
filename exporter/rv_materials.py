# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene's images as files for Reevee (docs/SCENE_FORMAT.md, `textures`): each image is written once."""
import os

import numpy as np


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


class Images:
    def __init__(self, out):
        self.out, self.tex, self.known = out, [], {}

    def index(self, im, note):
        """-> (the number of the image's file in scene.json, whether parts of it are see-through)"""
        if im.source in ("SEQUENCE", "MOVIE"):
            note(f"the image '{im.name}' is a sequence or film: one picture of it is used for all frames")
        if im.source == "TILED":
            note(f"the image '{im.name}' has UDIM tiles: only the first is used")
        if im.name not in self.known:
            self.known[im.name] = self.write(im, note)
        return self.known[im.name]

    def write(self, im, note):
        """8-bit images become PNG, all others EXR with 16-bit floats. The colour is stored times the alpha, so that nothing from
        behind the holes shows at their edges when the picture is seen from afar."""
        w, h = im.size
        if w * h == 0:
            note(f"the image '{im.name}' is missing: it is drawn magenta, as in Blender")
            a, w, h = np.tile(np.array([1, 0, 1, 1], np.float32), 4), 2, 2
        else:
            a = np.empty(w * h * 4, np.float32)
            im.pixels.foreach_get(a)
        a = np.nan_to_num(a.reshape(h, w, 4)[::-1])            # Blender keeps the bottom row first
        space = im.colorspace_settings.name
        srgb = "sRGB" in space and not im.is_float
        if not srgb and not im.is_float and not im.colorspace_settings.is_data and "Linear" not in space:
            note(f"the image '{im.name}' has the colour space '{space}': its numbers are used as they are")
        if im.alpha_mode == "NONE":
            a[..., 3] = 1.0
        holes = bool(a[..., 3].min() < 1.0)
        if holes and im.alpha_mode == "STRAIGHT" and not im.is_float:
            rgb = to_linear(a[..., :3]) * a[..., 3:] if srgb else a[..., :3] * a[..., 3:]
            a[..., :3] = to_srgb(rgb) if srgb else rgb
        import OpenImageIO as oiio
        os.makedirs(os.path.join(self.out, "tex"), exist_ok=True)
        name = f"tex/{len(self.tex):04d}." + ("exr" if im.is_float else "png")
        path = os.path.join(self.out, name)
        f = oiio.ImageOutput.create(path)
        spec = oiio.ImageSpec(w, h, 4, "half" if im.is_float else "uint8")
        spec.attribute("oiio:UnassociatedAlpha", 1)            # the numbers go into the file as they are
        ok = f is not None and f.open(path, spec) and f.write_image(np.ascontiguousarray(a if im.is_float else (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)))
        if not ok or not f.close():
            raise RuntimeError(f"the image '{im.name}' could not be written to {path}: {f.geterror() if f else oiio.geterror()}")
        self.tex.append(dict(file=name, colorspace="sRGB" if srgb else "Non-Color"))
        return len(self.tex) - 1, holes
