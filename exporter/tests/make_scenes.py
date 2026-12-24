# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds the exporter's test scenes from nothing and saves them; optionally renders them with EEVEE.

  blender -b --factory-startup -P make_scenes.py -- DIR room|outdoor|moving|mixed|turn
  blender -b DIR/room.blend -P make_scenes.py -- DIR eevee FRAME        writes DIR/room_eevee_FRAME.png
"""
import math
import os
import random
import sys

import bpy
from mathutils import Vector

DIR, WHAT = sys.argv[sys.argv.index("--") + 1:][:2]


def nodes(name, **principled):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    b = next(n for n in t.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    for k, v in principled.items():
        b.inputs[k.replace("_", " ")].default_value = v
    return m, t, b


def node(t, kind, **inputs):
    n = t.nodes.new("ShaderNode" + kind)
    for k, v in inputs.items():
        n.inputs[k.replace("_", " ")].default_value = v
    return n


def put(ob, *mats):
    for m in mats:
        ob.data.materials.append(m)
    return ob


def shape(op, mat=None, **k):
    getattr(bpy.ops.mesh, "primitive_" + op + "_add")(**k)
    ob = bpy.context.object
    return put(ob, mat) if mat else ob


def box(name, lo, hi, mat):
    c, s = [(a + b) / 2 for a, b in zip(lo, hi)], [b - a for a, b in zip(lo, hi)]
    ob = shape("cube", mat, size=1, location=c)
    ob.name, ob.scale = name, s
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return ob


def camera(loc, at, lens=28, **k):
    d = bpy.data.cameras.new("Camera")
    d.lens = lens
    ob = bpy.data.objects.new("Camera", d)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = ob
    for a, v in k.items():
        setattr(d.dof, a, v)
    return ob


def lamp(kind, loc, energy, at=None, **k):
    d = bpy.data.lights.new(kind.title(), kind)
    d.energy = energy
    for a, v in k.items():
        setattr(d, a, v)
    ob = bpy.data.objects.new(d.name, d)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    if at:
        ob.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


def picture(name, w, h, f, data=False):
    """f(u, v) -> 3 or 4 numbers (the fourth is the alpha)"""
    im = bpy.data.images.new(name, w, h, is_data=data, alpha=True)
    px = []
    for y in range(h):
        for x in range(w):
            c = list(f(x / w, y / h))
            px += c if len(c) == 4 else c + [1.0]
    im.pixels = px
    im.pack()
    return im


def room():
    sc = bpy.context.scene
    tiles = picture("tiles", 256, 256, lambda u, v: (0.75, 0.72, 0.66) if min(u * 4 % 1, v * 4 % 1) > 0.04 else (0.3, 0.28, 0.26))
    # an arrow and a letter-like shape: shows at once when a picture is mirrored or turned
    poster = picture("poster", 192, 128, lambda u, v: (0.85, 0.2, 0.1) if abs(v - 0.5) < 0.08 and u < 0.6 or 0.6 <= u < 0.9 and abs(v - 0.5) < 0.9 - u
                     else (0.1, 0.3, 0.7) if u < 0.12 and v > 0.7 else (0.95, 0.9, 0.7))
    bumps = picture("bumps", 256, 256, lambda u, v: (0.5 + 0.25 * math.cos(u * 50.27), 0.5 + 0.25 * math.cos(v * 50.27), 0.93), True)
    m_floor, t, b = nodes("floor", Roughness=0.25)
    mp, im = node(t, "Mapping", Scale=(2, 2, 1), Rotation=(0, 0, 0.3)), node(t, "TexImage")
    im.image = tiles
    tint = node(t, "Mix")
    tint.data_type, tint.blend_type = "RGBA", "MULTIPLY"
    tint.inputs["Factor"].default_value = 1.0
    tint.inputs[7].default_value = (1.0, 0.75, 0.5, 1)
    t.links.new(node(t, "TexCoord").outputs["UV"], mp.inputs[0])
    t.links.new(mp.outputs[0], im.inputs[0])
    t.links.new(im.outputs[0], tint.inputs[6])
    t.links.new(tint.outputs[2], b.inputs["Base Color"])
    m_poster, t, b = nodes("poster", Roughness=0.6)
    im = node(t, "TexImage")
    im.image = poster
    t.links.new(im.outputs[0], b.inputs["Base Color"])
    m_block, t, b = nodes("block", Roughness=0.5)              # box projection from object coordinates
    im = node(t, "TexImage")
    im.image, im.projection = poster, "BOX"
    mp = node(t, "Mapping", Scale=(1.2, 1.2, 1.2))
    t.links.new(node(t, "TexCoord").outputs["Object"], mp.inputs[0])
    t.links.new(mp.outputs[0], im.inputs[0])
    t.links.new(im.outputs[0], b.inputs["Base Color"])
    m_wall, t, b = nodes("wall", Base_Color=(0.7, 0.72, 0.7, 1), Roughness=0.8)
    m_relief, t, b = nodes("relief", Base_Color=(0.75, 0.6, 0.3, 1), Metallic=1.0, Roughness=0.3)
    im, nm = node(t, "TexImage"), node(t, "NormalMap")
    im.image = bumps
    t.links.new(im.outputs[0], nm.inputs["Color"])
    t.links.new(nm.outputs[0], b.inputs["Normal"])
    m_glass, *_ = nodes("glass", Base_Color=(0.95, 1, 0.97, 1), Roughness=0.0, IOR=1.45, Transmission_Weight=1.0)
    m_glass.use_raytrace_refraction = True
    m_wax, *_ = nodes("wax", Base_Color=(0.8, 0.35, 0.25, 1), Subsurface_Weight=0.4)
    m_shade, *_ = nodes("lampshade", Base_Color=(1, 1, 1, 1), Emission_Color=(1, 0.75, 0.45, 1), Emission_Strength=6.0)
    shape("plane", m_floor, size=6, location=(0, 0, 0))
    box("ceiling", (-3, -3, 2.7), (3, 3, 2.8), m_wall)
    box("back", (-3, 3, 0), (3, 3.1, 2.7), m_wall)
    box("left", (-3.1, -3, 0), (-3, 3, 2.7), m_wall)
    box("right upper", (3, -3, 2.2), (3.1, 3, 2.7), m_wall)
    box("right lower", (3, -3, 0), (3.1, 3, 0.9), m_wall)
    box("behind", (-3, -3.1, 0), (3, -3, 2.7), m_wall)
    p = shape("plane", m_poster, size=1, location=(-0.9, 2.98, 1.6), rotation=(math.pi / 2, 0, 0))
    p.scale = (1.5, 1, 1)
    b = shape("cube", m_block, size=0.8, location=(1.7, 1.9, 0.4), rotation=(0, 0, 0.4))
    b.modifiers.new("bevel", "BEVEL").width = 0.03
    shape("uv_sphere", m_glass, radius=0.4, location=(0.3, 0.3, 0.4), segments=64, ring_count=32)
    bpy.ops.object.shade_smooth()
    shape("uv_sphere", m_relief, radius=0.4, location=(-1.1, 0.9, 0.4), segments=64, ring_count=32)
    bpy.ops.object.shade_smooth()
    m = shape("monkey", m_wax, size=0.8, location=(1.7, 1.9, 1.15), rotation=(0, 0, -0.5))
    m.modifiers.new("sub", "SUBSURF").render_levels = 2        # 1 in the viewport, 2 in the render
    shape("cylinder", m_shade, radius=0.16, depth=0.28, location=(-2.3, 2.2, 1.5))
    box("stand", (-2.32, 2.18, 0), (-2.28, 2.22, 1.36), m_wall)
    lamp("POINT", (-2.3, 1.9, 1.5), 40, color=(1, 0.75, 0.45), shadow_soft_size=0.1)
    lamp("AREA", (2.95, 0, 1.6), 90, at=(0, 0, 1), shape="RECTANGLE", size=4.0, size_y=1.2, color=(0.8, 0.9, 1))
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.25, 0.35, 0.5, 1)
    camera((0.4, -2.85, 1.5), (0, 1.5, 0.95), 24, use_dof=True, focus_distance=3.3, aperture_fstop=2.8)


def outdoor():
    sc = bpy.context.scene
    rnd = random.Random(4)
    m_grass, t, b = nodes("grass", Roughness=0.9)
    ns, rp, bp = node(t, "TexNoise", Scale=0.8, Detail=6.0), node(t, "ValToRGB"), node(t, "Bump", Strength=0.5, Distance=0.1)
    e = rp.color_ramp.elements
    e[0].position, e[0].color, e[1].position, e[1].color = 0.35, (0.05, 0.09, 0.02, 1), 0.68, (0.22, 0.24, 0.07, 1)
    t.links.new(node(t, "TexCoord").outputs["Object"], ns.inputs["Vector"])
    t.links.new(ns.outputs[0], rp.inputs[0])
    t.links.new(rp.outputs[0], b.inputs["Base Color"])
    t.links.new(ns.outputs[0], bp.inputs["Height"])
    t.links.new(bp.outputs[0], b.inputs["Normal"])
    m_brick, t, b = nodes("brick", Roughness=0.85)
    br, sx, cx = node(t, "TexBrick", Scale=1.0, Color1=(0.45, 0.13, 0.07, 1), Color2=(0.3, 0.08, 0.05, 1), Mortar=(0.55, 0.52, 0.47, 1), Mortar_Size=0.012,
                      Brick_Width=0.5, Row_Height=0.16), node(t, "SeparateXYZ"), node(t, "CombineXYZ")
    add = node(t, "Math")
    t.links.new(node(t, "TexCoord").outputs["Object"], sx.inputs[0])
    t.links.new(sx.outputs[0], add.inputs[0])
    t.links.new(sx.outputs[1], add.inputs[1])
    t.links.new(add.outputs[0], cx.inputs[0])
    t.links.new(sx.outputs[2], cx.inputs[1])
    t.links.new(cx.outputs[0], br.inputs["Vector"])
    t.links.new(br.outputs[0], b.inputs["Base Color"])
    m_roof, t, b = nodes("roof", Roughness=0.7)
    wv, rp = node(t, "TexWave", Scale=1.2), node(t, "ValToRGB")
    wv.bands_direction = "Z"
    rp.color_ramp.elements[0].color, rp.color_ramp.elements[1].color = (0.07, 0.07, 0.08, 1), (0.2, 0.19, 0.2, 1)
    t.links.new(node(t, "TexCoord").outputs["Object"], wv.inputs[0])
    t.links.new(wv.outputs[0], rp.inputs[0])
    t.links.new(rp.outputs[0], b.inputs["Base Color"])
    m_bark, *_ = nodes("bark", Base_Color=(0.12, 0.08, 0.05, 1), Roughness=0.9)
    m_leaf, t, b = nodes("leaves", Roughness=0.7)              # every tree its own green, by Object Info
    oi, hs = node(t, "ObjectInfo"), node(t, "HueSaturation", Color=(0.1, 0.2, 0.04, 1))
    mr = node(t, "MapRange", To_Min=0.42, To_Max=0.52)
    t.links.new(oi.outputs["Random"], mr.inputs[0])
    t.links.new(mr.outputs[0], hs.inputs["Hue"])
    t.links.new(hs.outputs[0], b.inputs["Base Color"])
    m_ball, t, b = nodes("generated checker", Roughness=0.15)
    ck = node(t, "TexChecker", Scale=6.0, Color1=(0.8, 0.8, 0.75, 1), Color2=(0.05, 0.12, 0.35, 1))
    t.links.new(node(t, "TexCoord").outputs["Generated"], ck.inputs["Vector"])
    t.links.new(ck.outputs[0], b.inputs["Base Color"])
    m_pane, *_ = nodes("pane", Base_Color=(0.03, 0.04, 0.05, 1), Roughness=0.03)
    shape("grid", m_grass, x_subdivisions=60, y_subdivisions=60, size=120)
    g = bpy.context.object
    for v in g.data.vertices:
        r = max(0.0, v.co.length - 14)
        v.co.z = 0.02 * r * (1 + math.sin(v.co.x * 0.2) * math.cos(v.co.y * 0.17))
    box("walls", (-3, -2.5, 0), (3, 2.5, 3), m_brick)
    for x in (-1.6, 1.6):
        box("window", (x - 0.6, -2.53, 1), (x + 0.6, -2.45, 2.2), m_pane)
    me = bpy.data.meshes.new("roof")
    me.from_pydata([(-3.4, -3, 2.9), (3.4, -3, 2.9), (3.4, 3, 2.9), (-3.4, 3, 2.9), (-3.4, 0, 4.9), (3.4, 0, 4.9)], [],
                   [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5), (3, 2, 1, 0)])
    ob = bpy.data.objects.new("roof", me)
    sc.collection.objects.link(ob)
    put(ob, m_roof)
    shape("uv_sphere", m_ball, radius=0.6, location=(4.3, -3.2, 0.6), segments=48, ring_count=24)
    bpy.ops.object.shade_smooth()
    col = bpy.data.collections.new("tree")                     # a tree as a collection, planted as instances
    trunk = shape("cylinder", m_bark, radius=0.12, depth=1.6, location=(0, 0, 0.8))
    crown = shape("ico_sphere", m_leaf, subdivisions=4, radius=1.0, location=(0, 0, 2.4))
    crown.scale = (1, 1, 1.4)
    for v in crown.data.vertices:
        v.co *= 1 + 0.12 * math.sin(v.co.x * 9) * math.sin(v.co.y * 8) * math.sin(v.co.z * 7)
    for ob in (trunk, crown):
        for c in ob.users_collection:
            c.objects.unlink(ob)
        col.objects.link(ob)
    for i in range(90):
        a, r = rnd.uniform(0, 2 * math.pi), rnd.uniform(8, 45)
        if -2.2 < a - math.pi * 1.5 + 0.0 < 0.55 and r < 16:
            continue
        e = bpy.data.objects.new(f"tree {i}", None)
        e.instance_type, e.instance_collection = "COLLECTION", col
        x, y = r * math.cos(a), r * math.sin(a)
        s = rnd.uniform(0.8, 1.5)
        q = max(0.0, math.hypot(x, y) - 14)
        e.location, e.scale, e.rotation_euler = (x, y, 0.02 * q * (1 + math.sin(x * 0.2) * math.cos(y * 0.17)) - 0.05), (s, s, s), (0, 0, a * 7)
        sc.collection.objects.link(e)
    w = sc.world.node_tree
    sky = w.nodes.new("ShaderNodeTexSky")
    sky.sun_elevation, sky.sun_rotation = math.radians(32), math.radians(140)
    w.links.new(sky.outputs[0], w.nodes["Background"].inputs["Color"])
    w.nodes["Background"].inputs["Strength"].default_value = 0.12
    camera((6.5, -10.5, 1.9), (0.3, 0, 1.9), 30)


def moving():
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 48
    sc.render.use_motion_blur = True
    m_floor, t, b = nodes("floor", Roughness=0.35)
    ck = node(t, "TexChecker", Scale=1.0, Color1=(0.55, 0.55, 0.52, 1), Color2=(0.3, 0.3, 0.32, 1))
    t.links.new(node(t, "TexCoord").outputs["Object"], ck.inputs["Vector"])
    t.links.new(ck.outputs[0], b.inputs["Base Color"])
    m_red, *_ = nodes("red", Base_Color=(0.7, 0.05, 0.03, 1), Roughness=0.3)
    m_flag, t, b = nodes("flag", Roughness=0.8)
    vo = node(t, "TexVoronoi", Scale=3.0)
    t.links.new(node(t, "TexCoord").outputs["Object"], vo.inputs["Vector"])
    t.links.new(vo.outputs["Color"], b.inputs["Base Color"])
    m_glow, t, b = nodes("glow", Base_Color=(0, 0, 0, 1), Emission_Color=(0.1, 0.6, 1.0, 1))
    s = b.inputs["Emission Strength"]
    for f, v in ((1, 0.0), (24, 8.0), (48, 0.0)):              # a material that changes
        s.default_value = v
        s.keyframe_insert("default_value", frame=f)
    m_net, t, b = nodes("half open")                           # Mix Shader with a hole, by a pattern
    mx, tr, ck = node(t, "MixShader"), node(t, "BsdfTransparent"), node(t, "TexChecker", Scale=8.0)
    out = next(n for n in t.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    t.links.new(node(t, "TexCoord").outputs["Object"], ck.inputs["Vector"])
    t.links.new(ck.outputs["Fac"], mx.inputs[0])
    t.links.new(b.outputs[0], mx.inputs[1])
    t.links.new(tr.outputs[0], mx.inputs[2])
    t.links.new(mx.outputs[0], out.inputs[0])
    shape("plane", m_floor, size=30)
    shape("torus", m_red, major_radius=0.7, minor_radius=0.25, location=(-1.5, 0, 1))
    bpy.ops.object.shade_smooth()
    ob = bpy.context.object
    for f, x, r in ((1, -2.5, 0), (48, 1.5, 6)):               # an object that moves and turns
        ob.location.x, ob.rotation_euler = x, (1.2, 0, r)
        ob.keyframe_insert("location", frame=f)
        ob.keyframe_insert("rotation_euler", frame=f)
    flag = shape("grid", m_flag, x_subdivisions=60, y_subdivisions=30, size=2, location=(1.8, 1.8, 1.7), rotation=(math.pi / 2, 0, 0))
    w = flag.modifiers.new("wave", "WAVE")                     # a mesh that changes shape
    w.use_y, w.height, w.width, w.narrowness, w.speed, w.time_offset = False, 0.18, 0.7, 2.5, 0.06, -100
    shape("uv_sphere", m_glow, radius=0.35, location=(0.2, -1.4, 0.35), segments=48, ring_count=24)
    bpy.ops.object.shade_smooth()
    late = shape("cube", m_net, size=0.9, location=(-2.2, -1.2, 0.45), rotation=(0, 0, 0.5))
    for f, h in ((1, True), (20, False)):                      # an object that appears
        late.hide_render = h
        late.keyframe_insert("hide_render", frame=f)
    bpy.ops.object.text_add(location=(-1.2, 2.6, 0), rotation=(math.pi / 2, 0, 0))
    tx = bpy.context.object
    tx.data.body, tx.data.extrude, tx.data.size = "TEXT", 0.08, 1.1
    put(tx, m_red)
    lamp("SUN", (0, 0, 5), 3.0, at=(1.5, 2, 0), angle=0.03, color=(1, 0.93, 0.82))
    sp = lamp("SPOT", (3.5, -2, 4), 900, at=(0, 0, 0.5), spot_size=0.6, spot_blend=0.4, shadow_soft_size=0.05, color=(1, 0.5, 0.2))
    for f, e in ((1, 900), (48, 100)):
        sp.data.energy = e
        sp.data.keyframe_insert("energy", frame=f)
    c = camera((-2, -7, 2.2), (0, 0, 1), 35)
    for f, p, l in ((1, (-2, -7, 2.2), 35), (48, (3, -6.2, 1.6), 45)):
        c.location, c.data.lens = p, l
        c.rotation_euler = (Vector((0, 0.3, 1)) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
        c.keyframe_insert("location", frame=f)
        c.keyframe_insert("rotation_euler", frame=f)
        c.data.keyframe_insert("lens", frame=f)


def link(t, a, out, b, sock):
    t.links.new(a.outputs[out], b.inputs[sock])


def image(t, im, **k):
    n = node(t, "TexImage")
    n.image = im
    for a, v in k.items():
        setattr(n, a, v)
    return n


def mix(t, kind="MIX", fac=1.0):
    """A colour Mix node: inputs 0 factor, 6 A, 7 B; output 2"""
    n = node(t, "Mix")
    n.data_type, n.blend_type = "RGBA", kind
    n.inputs[0].default_value = fac
    return n


def mixed():
    """Images and patterns in the same materials: several images and mappings, box projection, bump and normal map from images, cut-outs."""
    sc = bpy.context.scene
    joint = lambda u, v: min(u * 4 % 1, v * 4 % 1) > 0.05                                                      # noqa: E731
    tiles = picture("tiles", 256, 256, lambda u, v: (0.75, 0.72, 0.66) if joint(u, v) else (0.3, 0.28, 0.26))
    height = picture("tile height", 256, 256, lambda u, v: (min(1.0, min(u * 4 % 1, v * 4 % 1, 1 - u * 4 % 1, 1 - v * 4 % 1) * 12),) * 3, True)
    dots = picture("dots", 256, 256, lambda u, v: (max(0.0, 1 - 9 * ((u * 4 % 1 - 0.5) ** 2 + (v * 4 % 1 - 0.5) ** 2)),) * 3, True)
    arrow = picture("arrow", 192, 128, lambda u, v: (0.85, 0.2, 0.1) if abs(v - 0.5) < 0.08 and u < 0.6 or 0.6 <= u < 0.9 and abs(v - 0.5) < 0.9 - u
                    else (0.1, 0.3, 0.7) if u < 0.12 and v > 0.7 else (0.95, 0.9, 0.7))
    leaf = picture("leaf", 128, 128, lambda u, v: (0.12 + 0.1 * v, 0.35, 0.05, 1.0) if abs(u - 0.5) < 0.42 * math.sin(math.pi * v) * (0.75 + 0.25 * math.cos(v * 60))
                   else (1.0, 1.0, 1.0, 0.0))
    stamp = picture("stamp", 128, 128, lambda u, v: (0.05, 0.1, 0.5, 1.0 if 0.3 < math.hypot(u - 0.5, v - 0.5) < 0.42 or abs(u - 0.5) < 0.05 and abs(v - 0.5) < 0.2 else 0.0))
    bumps = picture("bumps", 256, 256, lambda u, v: (0.5 + 0.25 * math.cos(u * 50.27), 0.5 + 0.25 * math.cos(v * 50.27), 0.93), True)

    m_floor, t, b = nodes("floor")                             # tiles by UV, dirt by a noise, joints as bump, gloss by the noise
    co, mp, a, h = node(t, "TexCoord"), node(t, "Mapping", Scale=(3, 3, 1), Rotation=(0, 0, 0.3)), image(t, tiles), image(t, height)
    ns, mx, bp, mr = node(t, "TexNoise", Scale=1.3, Detail=5.0), mix(t, "MULTIPLY", 0.8), node(t, "Bump", Strength=1.0, Distance=0.01), node(t, "MapRange", To_Min=0.15, To_Max=0.6)
    link(t, co, "UV", mp, 0)
    link(t, mp, 0, a, 0)
    link(t, mp, 0, h, 0)
    link(t, co, "Object", ns, "Vector")
    link(t, a, 0, mx, 6)
    link(t, ns, "Color", mx, 7)
    link(t, mx, 2, b, "Base Color")
    link(t, h, 0, bp, "Height")
    link(t, bp, 0, b, "Normal")
    link(t, ns, 0, mr, 0)
    link(t, mr, 0, b, "Roughness")
    m_block, t, b = nodes("block", Roughness=0.5)              # box projection with soft edges, colour and bump
    co, mp, a, h, bp = node(t, "TexCoord"), node(t, "Mapping", Scale=(1.2, 1.2, 1.2)), image(t, arrow, projection="BOX", projection_blend=0.25), \
        image(t, dots, projection="BOX", projection_blend=0.25), node(t, "Bump", Strength=1.0, Distance=0.03)
    link(t, co, "Object", mp, 0)
    link(t, mp, 0, a, 0)
    link(t, mp, 0, h, 0)
    link(t, a, 0, b, "Base Color")
    link(t, h, 0, bp, "Height")
    link(t, bp, 0, b, "Normal")
    m_wall, t, b = nodes("wall", Roughness=0.85)               # a brick pattern with an image printed on it
    br, co, st, mp, mx = node(t, "TexBrick", Scale=1.0, Color1=(0.45, 0.13, 0.07, 1), Color2=(0.3, 0.08, 0.05, 1), Mortar=(0.55, 0.52, 0.47, 1), Mortar_Size=0.012,
                              Brick_Width=0.3, Row_Height=0.1), node(t, "TexCoord"), image(t, stamp, extension="CLIP"), node(t, "Mapping", Location=(0.9, -0.55, 0), Scale=(0.9, 0.9, 1)), mix(t)
    sx, cx = node(t, "SeparateXYZ"), node(t, "CombineXYZ")
    link(t, co, "Object", sx, 0)
    link(t, sx, 0, cx, 0)
    link(t, sx, 2, cx, 1)
    link(t, cx, 0, br, "Vector")
    link(t, cx, 0, mp, 0)
    link(t, mp, 0, st, 0)
    link(t, br, 0, mx, 6)
    link(t, st, 0, mx, 7)
    link(t, st, 1, mx, 0)
    link(t, mx, 2, b, "Base Color")
    m_relief, t, b = nodes("relief", Base_Color=(0.75, 0.6, 0.3, 1), Metallic=1.0, Roughness=0.3)     # normal map, and a noise bump on top of it
    im, nm, bp, ns = image(t, bumps), node(t, "NormalMap"), node(t, "Bump", Strength=0.4, Distance=0.02), node(t, "TexNoise", Scale=14.0)
    link(t, im, 0, nm, "Color")
    link(t, nm, 0, bp, "Normal")
    link(t, node(t, "TexCoord"), "Object", ns, "Vector")
    link(t, ns, 0, bp, "Height")
    link(t, bp, 0, b, "Normal")
    m_globe, t, b = nodes("globe", Roughness=0.4)              # wrapped round
    im = image(t, arrow, projection="SPHERE")
    link(t, node(t, "TexCoord"), "Generated", im, 0)
    link(t, im, 0, b, "Base Color")
    m_wavy, t, b = nodes("wavy", Roughness=0.6)                # an image bent by a noise
    im, co, ns, ad = image(t, tiles), node(t, "TexCoord"), node(t, "TexNoise", Scale=3.0), mix(t, "ADD", 0.15)
    link(t, co, "UV", ns, "Vector")
    link(t, co, "UV", ad, 6)
    link(t, ns, 0, ad, 7)
    link(t, ad, 2, im, 0)
    link(t, im, 0, b, "Base Color")
    m_leaf, t, b = nodes("leaf", Roughness=0.6)                # a cut-out
    im = image(t, leaf)
    link(t, im, 0, b, "Base Color")
    link(t, im, 1, b, "Alpha")
    shape("plane", m_floor, size=8, location=(0, 0, 0))
    box("wall", (-3, 2.5, 0), (3, 2.7, 2.6), m_wall)
    ob = shape("cube", m_block, size=0.9, location=(1.5, 0.9, 0.45), rotation=(0, 0, 0.5))
    ob.modifiers.new("bevel", "BEVEL").width, ob.modifiers["bevel"].segments = 0.1, 4
    bpy.ops.object.shade_smooth()
    for m, x, y in ((m_relief, -1.6, 0.9), (m_globe, 0.1, 1.2)):
        shape("uv_sphere", m, radius=0.45, location=(x, y, 0.45), segments=64, ring_count=32)
        bpy.ops.object.shade_smooth()
    shape("plane", m_wavy, size=1.1, location=(-0.7, -0.5, 0.02), rotation=(0, 0, 0.2))
    rnd = random.Random(2)
    for k in range(70):
        ob = shape("plane", m_leaf, size=0.22, location=(2.3 + rnd.uniform(-0.45, 0.45), 1.9 + rnd.uniform(-0.4, 0.4), 0.3 + rnd.uniform(0, 1.6)),
                   rotation=[rnd.uniform(0, 6.28) for _ in range(3)])
    lamp("SUN", (0, 0, 5), 3.5, at=(1.2, 2.2, 0), angle=0.02, color=(1, 0.95, 0.88))
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.45, 0.6, 1)
    camera((0.2, -3.6, 1.9), (0.1, 1.0, 0.65), 30)


def turn():
    """A camera that turns slowly over a fine image texture: does it shimmer?"""
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 24
    fine = picture("fine", 512, 512, lambda u, v: (0.08, 0.07, 0.06) if min(u * 16 % 1, (v * 32 + 0.0) % 1) < 0.12 else (0.5 + 0.35 * math.sin(int(u * 16) * 5.1 + int(v * 32) * 2.3), 0.45, 0.35))
    m, t, b = nodes("fine", Roughness=0.7)
    mp, im, ns, mx, bp = node(t, "Mapping", Scale=(1.0, 1.0, 1.0)), image(t, fine), node(t, "TexChecker", Scale=0.3, Color1=(1, 1, 1, 1), Color2=(0.4, 0.4, 0.4, 1)), mix(t, "MULTIPLY", 1.0), node(t, "Bump", Strength=0.5, Distance=0.01)
    link(t, node(t, "TexCoord"), "Object", mp, 0)
    link(t, mp, 0, im, 0)
    link(t, im, 0, mx, 6)
    link(t, mp, 0, ns, 0)
    link(t, ns, 0, mx, 7)
    link(t, mx, 2, b, "Base Color")
    link(t, im, 0, bp, "Height")
    link(t, bp, 0, b, "Normal")
    shape("plane", m, size=80)
    box("house", (-2, 9, 0), (3, 12, 3), m)
    lamp("SUN", (0, 0, 5), 3.0, at=(2, 2, 0), angle=0.02)
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.45, 0.6, 1)
    c = camera((0, 0, 1.7), (0, 9, 0.6), 35)
    z = c.rotation_euler.z
    for f, a in ((1, 0.0), (24, 0.012)):                       # about 0.65 pixels a frame at 1280 pixels
        c.rotation_euler.z = z + a
        c.keyframe_insert("rotation_euler", frame=f)
    for k in c.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
        for p in k.keyframe_points:
            p.interpolation = "LINEAR"


sc = bpy.context.scene
if WHAT == "eevee":
    f = int(sys.argv[-1])
    r = sc.render
    r.engine = "BLENDER_EEVEE"
    sc.eevee.use_raytracing = True
    r.image_settings.file_format = "PNG"
    r.filepath = os.path.join(DIR, os.path.basename(bpy.data.filepath)[:-6] + f"_eevee_{f:04d}.png")
    sc.frame_set(f)
    bpy.ops.render.render(write_still=True)
else:
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    sc.world = sc.world or bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    sc.render.resolution_x, sc.render.resolution_y = 1280, 720
    sc.frame_end = 1
    {"room": room, "outdoor": outdoor, "moving": moving, "mixed": mixed, "turn": turn}[WHAT]()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(DIR, WHAT + ".blend"))
