# SPDX-License-Identifier: GPL-3.0-or-later
"""The sky as a picture seen all round, and Blender's colour management as a table."""
import contextlib
import math
import os

import bpy
import numpy as np
from mathutils import Matrix

LO, HI = -15.0, 6.0          # the colour table covers 2^-15 to 2^6


def write_exr(path, a):
    import OpenImageIO as oiio
    f = oiio.ImageOutput.create(path)
    f.open(path, oiio.ImageSpec(a.shape[1], a.shape[0], 3, "half"))
    f.write_image(np.ascontiguousarray(a, np.float32))
    f.close()


def read(path, fmt="float"):
    import OpenImageIO as oiio
    f = oiio.ImageInput.open(path)
    s = f.spec()
    a = np.asarray(f.read_image(0, 0, 0, s.nchannels, fmt)).reshape(s.height, s.width, s.nchannels)
    names = [c.rsplit(".", 1)[-1] for c in s.channelnames]
    f.close()
    return a[..., [names.index(c) for c in "RGB"]]


def flat_color(w):
    """The one colour of a plain world, or None."""
    if w.node_tree is None or not w.use_nodes:
        return [float(x) for x in w.color]
    o = next((n for n in w.node_tree.nodes if n.bl_idname == "ShaderNodeOutputWorld" and n.is_active_output), None)
    if o is None or not o.inputs["Surface"].is_linked:
        return [0.0] * 3
    b = o.inputs["Surface"].links[0].from_node
    if b.bl_idname != "ShaderNodeBackground" or any(s.is_linked for s in b.inputs):
        return None
    return [float(x) * b.inputs["Strength"].default_value for x in b.inputs["Color"].default_value[:3]]


def moves(x):
    a = x.animation_data
    return bool(a and (a.action or a.drivers or a.nla_tracks))


def all_round(sc, cd, cam, world, path, width):
    """Cycles draws the world as an all-round picture, in a scene of its own."""
    sc.collection.objects.link(cam)
    sc.camera, sc.world = cam, world
    sc.render.engine = "CYCLES"
    cd.type = "PANO"
    (cd if hasattr(cd, "panorama_type") else cd.cycles).panorama_type = "EQUIRECTANGULAR"
    # Blender's panorama looks along the camera's -Z with +Y up; the picture's centre must be +X with +Z up
    cam.matrix_world = Matrix(((0, 0, -1, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    cy, r = sc.cycles, sc.render
    cy.device, cy.samples, cy.use_adaptive_sampling, cy.use_denoising = "CPU", 16, False, False
    cy.pixel_filter_type, cy.sample_clamp_direct, cy.sample_clamp_indirect = "BOX", 0.0, 0.0
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, width // 2, 100
    r.film_transparent, r.use_motion_blur = False, False
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "OPEN_EXR", "RGB", "32"
    r.filepath = path
    bpy.ops.render.render(write_still=True, scene=sc.name)
    a = read(r.filepath).astype(np.float64)
    os.remove(r.filepath)
    return a


def sky(world, out, width, note, eevee):
    """Writes sky.exr -> (scene.json's world entries, a sun lamp cut out of the picture or None)."""
    if any(moves(x) for x in (world, world.node_tree) if x is not None):
        note("the world is animated: the sky stays as in the first frame")
    c = flat_color(world)
    if c is not None:
        if not any(c):
            return {}, None
        write_exr(os.path.join(out, "sky.exr"), np.tile(np.array(c, np.float32), (8, 16, 1)))
        return dict(sky="sky.exr", sky_strength=1.0), None
    kinds = {n.bl_idname for n in world.node_tree.nodes}
    if "ShaderNodeLightPath" in kinds:
        note("the world looks different to camera and light rays (Light Path): what the camera sees is used for both")
    if any(n.bl_idname == "ShaderNodeOutputWorld" and n.inputs["Volume"].is_linked for n in world.node_tree.nodes):
        note("the world's volume (fog) is not supported and left out")
    discs = [n for n in world.node_tree.nodes if n.bl_idname == "ShaderNodeTexSky" and getattr(n, "sun_disc", False)] if eevee else []
    if discs:
        note("the Sky Texture's sun disc is left out, as EEVEE does. For its sun, set the scene's render engine to Cycles before the export")
    for n in discs:
        n.sun_disc = False
    sc = bpy.data.scenes.new("reevee_sky")
    cd = bpy.data.cameras.new("reevee_sky")
    cam = bpy.data.objects.new("reevee_sky", cd)
    try:
        a = all_round(sc, cd, cam, world, os.path.join(out, "_sky_raw.exr"), width)
    finally:
        for n in discs:
            n.sun_disc = True
        bpy.data.scenes.remove(sc)
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cd)
    a = np.nan_to_num(a, posinf=1e6)
    lamp = cut_sun(a, world)
    write_exr(os.path.join(out, "sky.exr"), np.minimum(a, 60000))
    return dict(sky="sky.exr", sky_strength=1.0), lamp


def cut_sun(a, world):
    """What is brighter than the world's sun threshold becomes a sun lamp, as EEVEE does it. Changes a."""
    limit = float(getattr(world, "sun_threshold", 10.0)) or 1e9
    top = a.max(-1)
    k = np.where(top > limit, limit / np.maximum(top, 1e-9), 1.0)[..., None]
    if (k == 1).all():
        return None
    h, w = top.shape
    more = a * (1 - k)
    a *= k
    th, ph = math.pi * (0.5 - (np.arange(h) + 0.5) / h), math.pi * (1 - 2 * (np.arange(w) + 0.5) / w)
    more = more * (np.cos(th) * (2 * math.pi / w) * (math.pi / h))[:, None, None]       # light from each pixel, W/m2
    e = more.sum((0, 1))
    lum = more.sum(-1)
    d = np.array([(lum * np.cos(th)[:, None] * np.cos(ph)).sum(), (lum * np.cos(th)[:, None] * np.sin(ph)).sum(), (lum * np.sin(th)[:, None]).sum()])
    d /= max(np.linalg.norm(d), 1e-12)
    if e.max() < 1e-3:
        return None
    x = np.cross([0, 0, 1], d) if abs(d[2]) < 0.999 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    m = [x[0], y[0], d[0], 0, x[1], y[1], d[1], 0, x[2], y[2], d[2], 0, 0, 0, 0, 1]
    return dict(name="sun of the sky", type="SUN", color=[round(float(c / e.max()), 6) for c in e], energy=round(float(e.max()), 6),
                matrix=[round(float(q), 7) for q in m], angle=round(float(getattr(world, "sun_angle", 0.0092)), 6),
                shadow=bool(getattr(world, "use_sun_shadow", True)), visible=True)


@contextlib.contextmanager
def picture_format(s):
    """The output set to PNG with 16 bits. Afterwards, also after an error, it is what the user chose, be it a video format."""
    # (in the order in which they allow each other)
    keep = {k: getattr(s, k) for k in ("media_type", "file_format", "color_mode", "color_depth", "exr_codec", "compression", "quality") if hasattr(s, k)}
    try:
        if "media_type" in keep:
            s.media_type = "IMAGE"
        s.file_format, s.color_mode, s.color_depth = "PNG", "RGB", "16"
        yield
    finally:
        for k, v in keep.items():
            try:
                setattr(s, k, v)
            except TypeError:                                  # (a value that this format does not use)
                pass


def color_table(sc, out, n=65):
    """The scene's view transform, look, exposure, gamma and curves, asked from Blender itself -> scene.json's color."""
    x = 2.0 ** (LO + (HI - LO) * np.arange(n) / (n - 1))
    b, g, r = np.meshgrid(x, x, x, indexing="ij")
    px = np.stack([r.ravel(), g.ravel(), b.ravel(), np.ones(n ** 3)], -1).astype(np.float32)
    w = n * n
    im = bpy.data.images.new("reevee_table", w, n, alpha=False, float_buffer=True)
    im.pixels.foreach_set(px.ravel())
    p = os.path.join(out, "_table.png")
    try:
        with picture_format(sc.render.image_settings):
            im.save_render(p, scene=sc)
    finally:
        bpy.data.images.remove(im)
    t = read(p, "uint16")[::-1].reshape(-1, 3) / 65535.0
    os.remove(p)
    v = sc.view_settings
    with open(os.path.join(out, "view.cube"), "w", encoding="utf-8") as fh:
        fh.write(f"# {v.view_transform}, look {v.look}, exposure {v.exposure:g}, gamma {v.gamma:g}\nLUT_3D_SIZE {n}\n")
        fh.write("\n".join(f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f}" for q in t) + "\n")
    return dict(lut="view.cube", shaper=dict(type="log2", lo=LO, hi=HI, mid=1.0))
