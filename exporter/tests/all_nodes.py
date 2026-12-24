# SPDX-License-Identifier: GPL-3.0-or-later
"""One cube for every shader node Blender has, in every setting of its menus and for every output, plus objects Reevee cannot draw.

  blender -b --factory-startup -P all_nodes.py -- FILE.blend
Export the file, then  reevee shaders SCENE_DIR  tells without a render whether Reevee accepts and compiles every graph.
"""
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
SKIP = {"ShaderNodeGroup", "ShaderNodeCustomGroup", "ShaderNodeTree", "ShaderNodeOutputMaterial", "ShaderNodeOutputWorld", "ShaderNodeOutputLight",
        "ShaderNodeOutputLineStyle", "ShaderNodeOutputAOV", "ShaderNodeScript"}
sc = bpy.context.scene
bpy.ops.mesh.primitive_cube_add(size=0.8)
me = bpy.context.object.data
me.color_attributes.new("Color", "FLOAT_COLOR", "CORNER")
im = bpy.data.images.new("grid", 32, 32)
im.generated_type = "COLOR_GRID"
n = [0]


def cube(m):
    ob = bpy.data.objects.new(m.name, me.copy())
    ob.data.materials.clear()
    ob.data.materials.append(m)
    ob.location = (n[0] % 50, n[0] // 50, 0)
    ob["speed"] = 0.4
    n[0] += 1
    sc.collection.objects.link(ob)


def make(kind, label, fix):
    """One cube with the node's outputs on a Principled shader's inputs, and one for each value output alone, as light: its picture shows the output's colours."""
    k = 0
    while build(kind, label, fix, k):
        k += 1


def build(kind, label, fix, only):
    """only 0: all outputs on one cube; only n: the n-th output alone. -> whether there are more"""
    m = bpy.data.materials.new(label)
    t = m.node_tree
    b = next(x for x in t.nodes if x.bl_idname == "ShaderNodeBsdfPrincipled")
    o = next(x for x in t.nodes if x.bl_idname == "ShaderNodeOutputMaterial")
    try:
        x = t.nodes.new(kind)
        for k, v in fix.items():
            setattr(x, k, v)
    except (RuntimeError, TypeError):
        bpy.data.materials.remove(m)
        return False
    if hasattr(x, "image"):
        x.image = im
    if kind == "ShaderNodeAttribute":
        x.attribute_name = "speed" if x.attribute_type == "OBJECT" else "Color"
    noise = t.nodes.new("ShaderNodeTexNoise")
    vals = [s for s in x.inputs if s.enabled and s.type in ("VALUE", "RGBA", "VECTOR")]
    if vals:
        t.links.new(noise.outputs["Fac" if vals[0].type == "VALUE" else "Color"], vals[0])
    outs = [s for s in x.outputs if s.enabled]
    values = [s for s in outs if s.type != "SHADER" and kind != "ShaderNodeDisplacement"]
    if only:
        e = t.nodes.new("ShaderNodeEmission")
        m.name = f"{label} > {values[only - 1].name}"
        t.links.new(values[only - 1], e.inputs["Color"])
        t.links.new(e.outputs[0], o.inputs["Surface"])
        cube(m)
        return only < len(values)
    for i, s in enumerate(outs):
        if s.type == "SHADER":
            t.links.new(s, o.inputs["Volume" if "Volume" in kind else "Surface"])
        elif kind == "ShaderNodeDisplacement":
            t.links.new(s, o.inputs["Displacement"])
        else:
            to = "Normal" if s.name == "Normal" else ("Base Color", "Roughness", "Metallic", "Emission Color", "Alpha", "Coat Weight", "IOR", "Sheen Weight")[min(i, 7)]
            t.links.new(s, b.inputs[to])
    cube(m)
    return bool(values)


for kind in sorted(x for x in dir(bpy.types) if x.startswith("ShaderNode") and x not in SKIP):
    cls = getattr(bpy.types, kind)
    try:
        cls.bl_rna.properties
        bpy.data.materials.new("try").node_tree.nodes.new(kind)
    except (RuntimeError, AttributeError):
        continue
    make(kind, kind[10:], {})
    for p in cls.bl_rna.properties:
        if p.type == "ENUM" and not p.is_readonly and not p.identifier.startswith("bl_") and p.identifier not in ("color_tag", "warning_propagation"):
            for e in p.enum_items:
                if e.identifier != p.default:
                    make(kind, f"{kind[10:]} {e.identifier}", {p.identifier: e.identifier})
        elif p.type == "BOOLEAN" and p.identifier in ("normalize", "invert", "clamp", "use_clamp", "clamp_result"):
            make(kind, f"{kind[10:]} {p.identifier}", {p.identifier: True})
# two lit shaders mixed, a group with a muted node, a loose object without material, objects that cannot be drawn
m = bpy.data.materials.new("two shaders")
t = m.node_tree
mx, a, g = [t.nodes.new("ShaderNode" + k) for k in ("MixShader", "BsdfDiffuse", "BsdfAnisotropic")]
t.links.new(t.nodes.new("ShaderNodeFresnel").outputs[0], mx.inputs[0])
t.links.new(a.outputs[0], mx.inputs[1])
t.links.new(g.outputs[0], mx.inputs[2])
t.links.new(mx.outputs[0], next(x for x in t.nodes if x.bl_idname == "ShaderNodeOutputMaterial").inputs[0])
cube(m)
sub = bpy.data.node_groups.new("sub", "ShaderNodeTree")
sub.interface.new_socket("in", in_out="INPUT", socket_type="NodeSocketColor")
sub.interface.new_socket("out", in_out="OUTPUT", socket_type="NodeSocketFloat")
i, o, h = [sub.nodes.new(k) for k in ("NodeGroupInput", "NodeGroupOutput", "ShaderNodeHueSaturation")]
h.mute = True
sub.links.new(i.outputs[0], h.inputs["Color"])
sub.links.new(h.outputs[0], o.inputs[0])
m = bpy.data.materials.new("group")
t = m.node_tree
gn = t.nodes.new("ShaderNodeGroup")
gn.node_tree = sub
t.links.new(t.nodes.new("ShaderNodeTexNoise").outputs["Color"], gn.inputs[0])
t.links.new(gn.outputs[0], next(x for x in t.nodes if x.bl_idname == "ShaderNodeBsdfPrincipled").inputs["Roughness"])
cube(m)
bpy.ops.mesh.primitive_ico_sphere_add(location=(0, -2, 0))
bpy.context.object.modifiers.new("hair", "PARTICLE_SYSTEM").particle_system.settings.type = "HAIR"
bpy.ops.object.volume_add(location=(3, -2, 0))
bpy.ops.curve.primitive_bezier_circle_add(location=(5, -2, 0))
bpy.context.object.data.bevel_depth = 0.1
bpy.ops.object.metaball_add(location=(8, -2, 0))
bpy.ops.surface.primitive_nurbs_surface_sphere_add(location=(11, -2, 0))
bpy.ops.object.text_add(location=(13, -2, 0))
bpy.ops.mesh.primitive_plane_add(location=(17, -2, 0))
gt = bpy.data.node_groups.new("scatter", "GeometryNodeTree")
gt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
N = lambda k: gt.nodes.new(k)                                                                                 # noqa: E731
grid, inst, cone, sm, go = N("GeometryNodeMeshGrid"), N("GeometryNodeInstanceOnPoints"), N("GeometryNodeMeshCone"), N("GeometryNodeSetMaterial"), N("NodeGroupOutput")
sm.inputs["Material"].default_value = bpy.data.materials["ObjectInfo"]
grid.inputs["Size X"].default_value, inst.inputs["Scale"].default_value = 3, (0.1, 0.1, 0.2)
for a, b in ((grid.outputs["Mesh"], inst.inputs["Points"]), (cone.outputs["Mesh"], sm.inputs["Geometry"]), (sm.outputs[0], inst.inputs["Instance"]),
             (inst.outputs[0], go.inputs[0])):
    gt.links.new(a, b)
bpy.context.object.modifiers.new("scatter", "NODES").node_group = gt
bpy.ops.object.camera_add(location=(24.5, 6.5, 30), rotation=(0, 0, 0))
bpy.context.object.data.type, bpy.context.object.data.ortho_scale = "ORTHO", 52
sc.camera, sc.frame_end = bpy.context.object, 1
sc.render.resolution_x, sc.render.resolution_y = 1280, 720
print("materials:", n[0])
bpy.ops.wm.save_as_mainfile(filepath=OUT)
