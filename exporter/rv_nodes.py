# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender node trees -> Reevee's material graphs (docs/SCENE_FORMAT.md, "Material graphs").

Two steps. `flatten` reads a node tree: groups are inlined, reroutes and muted nodes resolved. `Lower` rebuilds it from
the nodes Reevee knows; what has no exact match is approximated or replaced by a constant, and each such step is
reported in plain English through `note`. A shader tree becomes one surface: lit part, emission, see-through part.
"""
import math

import numpy as np

SKIP_PROPS = {"color", "color_tag", "dimensions", "height", "hide", "inputs", "internal_links", "label", "location",
              "location_absolute", "mute", "name", "outputs", "panel_states", "parent", "rna_type", "select",
              "show_options", "show_preview", "show_texture", "type", "use_custom_color", "warning_propagation",
              "width", "texture_mapping", "color_mapping", "image_user", "node_tree", "interface"}
ZERO = {"VALUE": 0.0, "INT": 0.0, "BOOLEAN": 0.0, "VECTOR": [0.0, 0.0, 0.0], "RGBA": [0.0, 0.0, 0.0, 1.0]}
LUMA = (0.2126, 0.7152, 0.0722)


def num(x):
    """The shortest number that gives the same 32-bit float."""
    x = float(x)
    if not math.isfinite(x):
        return 0.0 if x != x else math.copysign(1e11, x)
    x = max(-1e11, min(1e11, x))
    s = float(f"{x:.7g}")
    return s if np.float32(s) == np.float32(x) else float(f"{x:.9g}")


def plain(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, float)):
        return num(v)
    try:
        return [plain(x) for x in v]
    except TypeError:
        return str(v)


# ---------------------------------------------------------------------------------------------- 1. flatten
class Flat:
    """nodes: id -> {type, name, props, in, node}; links: (id, input) -> (id, output, output type)."""

    def __init__(self):
        self.nodes, self.links, self.ids = {}, {}, {}

    def source(self, stack, s):
        """What feeds the input s: ('link', id, output, type), ('const', value, type) or None (its own value)."""
        lk = next((x for x in s.links if x.is_valid and not x.is_muted), None) if s.is_linked else None
        return self.output(stack, lk.from_socket) if lk else None

    def through(self, stack, s):
        r = self.source(stack, s)
        return r if r is not None else ("const", plain(getattr(s, "default_value", None)), s.type)

    def output(self, stack, out):
        n, kind = out.node, out.node.bl_idname
        nothing = ("const", ZERO.get(out.type), out.type)
        if kind == "NodeReroute":
            return self.through(stack, n.inputs[0]) if n.inputs[0].is_linked else nothing
        if n.mute and kind != "NodeGroupInput":
            lk = next((x for x in n.internal_links if x.to_socket.identifier == out.identifier), None)
            return self.through(stack, lk.from_socket) if lk else nothing
        if kind == "ShaderNodeGroup":
            tree = n.node_tree
            outs = [x for x in tree.nodes if x.bl_idname == "NodeGroupOutput"] if tree else []
            go = next((x for x in outs if x.is_active_output), outs[0] if outs else None)
            s = next((x for x in go.inputs if x.identifier == out.identifier), None) if go else None
            return self.cast(self.through(stack + (n,), s), s.type) if s else nothing
        if kind == "NodeGroupInput":
            s = next((x for x in stack[-1].inputs if x.identifier == out.identifier), None) if stack else None
            return self.cast(self.through(stack[:-1], s), s.type) if s else nothing
        return ("link", self.emit(stack, n), out.identifier, out.type)

    def cast(self, r, to):
        """A colour or vector that passes a group's float socket becomes a float there."""
        if to not in ("VALUE", "INT", "BOOLEAN") or r[0] != "link" or r[3] not in ("RGBA", "VECTOR"):
            return r
        nid = f"c{len(self.nodes)}"
        self.nodes[nid] = dict(type="ShaderNodeMath", name="convert", props=dict(operation="ADD", use_clamp=False),
                               node=None, **{"in": {"Value_001": 0.0}}, types={"Value": "VALUE", "Value_001": "VALUE"})
        self.links[nid, "Value"] = r[1:]
        return ("link", nid, "Value", "VALUE")

    def emit(self, stack, n):
        key = tuple(g.name for g in stack) + (n.name,)
        if key in self.ids:
            return self.ids[key]
        nid = self.ids[key] = f"b{len(self.nodes)}"
        props = {}
        for p in n.bl_rna.properties:
            k = p.identifier
            if k not in SKIP_PROPS and not k.startswith("bl_") and p.type not in ("COLLECTION", "POINTER"):
                props[k] = plain(getattr(n, k, None))
        rec = self.nodes[nid] = dict(type=n.bl_idname, name=n.name, props=props, node=n, types={}, **{"in": {}})
        for s in n.inputs:
            if not s.enabled or getattr(s, "is_unavailable", False) or s.type == "CUSTOM":
                continue
            rec["types"][s.identifier] = s.type
            r = self.source(stack, s)
            if r is None:
                if s.type != "SHADER":
                    own = getattr(s, "hide_value", False) and s.type == "VECTOR"
                    rec["in"][s.identifier] = None if own else plain(getattr(s, "default_value", None))
            elif r[0] == "const":
                rec["in"][s.identifier] = r[1]
            else:
                self.links[nid, s.identifier] = r[1:]
        return nid


def output_node(tree, kind):
    outs = [n for n in tree.nodes if n.bl_idname == kind]
    for active in (True, False):
        for target in ("EEVEE", "ALL"):
            for n in outs:
                if n.target == target and (n.is_active_output or not active):
                    return n
    return outs[0] if outs else None


def flatten(tree):
    """-> (Flat, {'Surface': source, 'Displacement': .., 'Volume': ..})"""
    fl, o = Flat(), output_node(tree, "ShaderNodeOutputMaterial")
    return fl, {s.identifier: fl.source((), s) for s in o.inputs if s.enabled and s.identifier != "Thickness"} if o else {}


# ---------------------------------------------------------------------------------------------- 2. lower
MATH_OK = {"ADD": 2, "SUBTRACT": 2, "MULTIPLY": 2, "DIVIDE": 2, "MULTIPLY_ADD": 3, "POWER": 2, "LOGARITHM": 2, "SQRT": 1,
           "INVERSE_SQRT": 1, "ABSOLUTE": 1, "EXPONENT": 1, "MINIMUM": 2, "MAXIMUM": 2, "LESS_THAN": 2, "GREATER_THAN": 2,
           "SIGN": 1, "COMPARE": 3, "ROUND": 1, "FLOOR": 1, "CEIL": 1, "TRUNC": 1, "FRACT": 1, "MODULO": 2,
           "FLOORED_MODULO": 2, "WRAP": 3, "SNAP": 2, "PINGPONG": 2, "SINE": 1, "COSINE": 1, "TANGENT": 1, "ARCSINE": 1,
           "ARCCOSINE": 1, "ARCTANGENT": 1, "ARCTAN2": 2, "RADIANS": 1, "DEGREES": 1}
VMATH_OK = {"MULTIPLY": 2, "ADD": 2, "SUBTRACT": 2, "DIVIDE": 2, "CROSS_PRODUCT": 2, "DOT_PRODUCT": 2, "DISTANCE": 2,
            "LENGTH": 1, "NORMALIZE": 1}
VMATH_EACH = {"ABSOLUTE": ("ABSOLUTE", 1), "MINIMUM": ("MINIMUM", 2), "MAXIMUM": ("MAXIMUM", 2), "FLOOR": ("FLOOR", 1),
              "CEIL": ("CEIL", 1), "FRACTION": ("FRACT", 1), "MODULO": ("MODULO", 2), "WRAP": ("WRAP", 3),
              "SNAP": ("SNAP", 2), "SINE": ("SINE", 1), "COSINE": ("COSINE", 1), "TANGENT": ("TANGENT", 1),
              "SIGN": ("SIGN", 1), "POWER": ("POWER", 2)}
BLEND_OK = {"MIX", "MULTIPLY", "ADD", "SUBTRACT", "SCREEN", "DARKEN", "LIGHTEN", "DIFFERENCE", "OVERLAY", "DIVIDE"}
LIGHT_PATH = {"Is Camera Ray": 1.0, "Transparent Depth": 0.0}     # everything else is 0 for what the camera sees


def C(v, t="VALUE"):
    """A constant operand."""
    return ("c", v, t)


def L(nid, sock, t):
    """The output of a new node."""
    return ("l", nid, sock, t)


def blackbody(t):
    """The colour of a glowing body in linear RGB, brightness 1: Planck's law and the CIE 1931 curves (as fitted by
    Wyman, Sloan and Shirley, JCGT 2013)."""
    w = np.arange(380.0, 781.0, 5.0)
    p = w ** -5.0 / np.expm1(1.4388e7 / (w * max(t, 300.0)))
    g = lambda a, m, s1, s2: a * np.exp(-0.5 * ((w - m) / np.where(w < m, s1, s2)) ** 2)                      # noqa: E731
    x = g(1.056, 599.8, 37.9, 31.0) + g(0.362, 442.0, 16.0, 26.7) + g(-0.065, 501.1, 20.4, 26.2)
    y = g(0.821, 568.8, 46.9, 40.5) + g(0.286, 530.9, 16.3, 31.1)
    z = g(1.217, 437.0, 11.8, 36.0) + g(0.681, 459.0, 26.0, 13.8)
    X, Y, Z = [(c * p).sum() / (y * p).sum() for c in (x, y, z)]
    m = ((3.2406, -1.5372, -0.4986), (-0.9689, 1.8758, 0.0415), (0.0557, -0.2040, 1.0570))
    return [num(max(0.0, a * X + b * Y + c * Z)) for a, b, c in m] + [1.0]


def fixed(v):
    return v[1] if v[0] == "c" else None


GLASS = "flat glass panes do not refract: what is behind them shows straight through. Solid glass does"


class Lower:
    """ctx: texspace ((centre), (half size)); obj {random, location, color, index, attrs}; image(image, note) -> (number
    of the picture, whether parts of it are see-through); animated: values may change from frame to frame, so nothing is simplified away because of its value.
    `reads` tells afterwards what the graph took from ctx: 'texspace', 'obj'."""

    def __init__(self, flat, note, texspace=None, obj=None, image=None, animated=False):
        self.f, self.note, self.image, self.animated = flat, note, image, animated
        self.texspace = texspace or ((0, 0, 0), (1, 1, 1))
        self.obj = obj or dict(random=0.5, location=(0, 0, 0), color=(1, 1, 1, 1), index=0, attrs={})
        self.reads, self.nodes, self.links, self.memo, self.open = set(), [], [], {}, set()
        self.once = {}

    # ---- building
    def new(self, kind, props, **ins):
        """ins: input name -> (operand, socket type); in names '_S_' stands for a space."""
        key = repr((kind, props, sorted(ins.items())))
        if key in self.once:
            return self.once[key]
        nid = self.once[key] = f"n{len(self.nodes)}"
        rec = dict(id=nid, type=kind, name=nid, props=props, **{"in": {}})
        self.nodes.append(rec)
        for k, (v, t) in ins.items():
            k = k.replace("_S_", " ")
            if v[0] == "c":
                rec["in"][k] = plain(self.const(v[1], v[2], t))
            else:
                self.links.append([v[1], v[2], nid, k, v[3], t])
        return nid

    @staticmethod
    def const(v, a, b):
        """A constant of type a as type b."""
        if isinstance(v, (list, tuple)):
            v = list(v)
            if b in ("VALUE", "INT", "BOOLEAN"):
                return sum(v[:3]) / 3.0
            return v[:3] if b == "VECTOR" else (v[:3] + [v[3] if len(v) > 3 else 1.0])
        v = float(v or 0.0)
        return [v] * 3 if b == "VECTOR" else [v, v, v, 1.0] if b == "RGBA" else v

    def math(self, op, a, b=C(0.0), c=C(0.0), clamp=False):
        n = MATH_OK[op]
        ins = {k: (v, "VALUE") for k, v in list(zip(("Value", "Value_001", "Value_002"), (a, b, c)))[:n]}
        return L(self.new("ShaderNodeMath", dict(operation=op, use_clamp=bool(clamp)), **ins), "Value", "VALUE")

    def vmath(self, op, a, b=None):
        ins = dict(Vector=(a, "VECTOR"))
        if b is not None:
            ins["Vector_001"] = (b, "VECTOR")
        val = op in ("DOT_PRODUCT", "DISTANCE", "LENGTH")
        return L(self.new("ShaderNodeVectorMath", dict(operation=op), **ins), "Value" if val else "Vector",
                 "VALUE" if val else "VECTOR")

    def scale(self, v, s):
        return L(self.new("ShaderNodeVectorMath", dict(operation="SCALE"), Vector=(v, "VECTOR"), Scale=(s, "VALUE")), "Vector", "VECTOR")

    def sep(self, v):
        n = self.new("ShaderNodeSeparateXYZ", {}, Vector=(v, "VECTOR"))
        return [L(n, k, "VALUE") for k in "XYZ"]

    def comb(self, x, y, z):
        return L(self.new("ShaderNodeCombineXYZ", {}, X=(x, "VALUE"), Y=(y, "VALUE"), Z=(z, "VALUE")), "Vector", "VECTOR")

    def mix(self, t, a, b, kind="RGBA", blend="MIX", clamp_t=False, clamp_r=False):
        s = {"RGBA": "Color", "VECTOR": "Vector", "FLOAT": "Float"}[kind]
        ty = "VALUE" if kind == "FLOAT" else kind
        n = self.new("ShaderNodeMix", dict(data_type=kind, factor_mode="UNIFORM", blend_type=blend, clamp_factor=bool(clamp_t),
                                           clamp_result=bool(clamp_r)),
                     **{"Factor_Float": (t, "VALUE"), f"A_{s}": (a, ty), f"B_{s}": (b, ty)})
        return L(n, f"Result_{s}", ty)

    def remap(self, v, a, b, c=C(0.0), d=C(1.0), clamp=True):
        n = self.new("ShaderNodeMapRange", dict(data_type="FLOAT", interpolation_type="LINEAR", clamp=bool(clamp)),
                     Value=(v, "VALUE"), From_S_Min=(a, "VALUE"), From_S_Max=(b, "VALUE"), To_S_Min=(c, "VALUE"),
                     To_S_Max=(d, "VALUE"))
        return L(n, "Result", "VALUE")

    def mapping(self, v, loc, rot, scl):
        n = self.new("ShaderNodeMapping", dict(vector_type="POINT"), Vector=(v, "VECTOR"), Location=(loc, "VECTOR"),
                     Rotation=(rot, "VECTOR"), Scale=(scl, "VECTOR"))
        return L(n, "Vector", "VECTOR")

    def geometry(self, out, t="VECTOR"):
        return L(self.new("ShaderNodeNewGeometry", {}), out, t)

    def smooth(self, t):
        return self.math("MULTIPLY", self.math("MULTIPLY", t, t), self.math("SUBTRACT", C(3.0), self.math("MULTIPLY", C(2.0), t)))

    def attribute(self, name, out="Vector"):
        n = self.new("ShaderNodeAttribute", dict(attribute_type="GEOMETRY", attribute_name=name))
        return L(n, out, {"Vector": "VECTOR", "Color": "RGBA", "Fac": "VALUE"}[out])

    def coords(self, what):
        if what == "generated":
            self.reads.add("texspace")
            (cx, half) = self.texspace
            s = [0.5 / (h if abs(h) > 1e-6 else 1.0) for h in half]
            obj = L(self.new("ShaderNodeTexCoord", dict(object=None, from_instancer=False)), "Object", "VECTOR")
            return self.mapping(obj, C([0.5 - c * k for c, k in zip(cx, s)], "VECTOR"), C([0.0] * 3, "VECTOR"), C(s, "VECTOR"))
        if what == "uv":
            return L(self.new("ShaderNodeUVMap", dict(uv_map="", from_instancer=False)), "UV", "VECTOR")
        return L(self.new("ShaderNodeTexCoord", dict(object=None, from_instancer=False)), "Object", "VECTOR")

    # ---- reading the flat graph
    def inp(self, nid, sock, t=None):
        """An input of a Blender node as an operand; t = the type to read a constant as."""
        n = self.f.nodes[nid]
        t = t or n["types"].get(sock, "VALUE")
        t = {"INT": "VALUE", "BOOLEAN": "VALUE", "FLOAT": "VALUE"}.get(t, t)
        lk = self.f.links.get((nid, sock))
        if lk is not None:
            v = self.value(lk[0], lk[1], lk[2])
            return C(self.const(v[1], v[2], t), t) if v[0] == "c" else v
        v = n["in"].get(sock)
        if v is None:
            if t == "VECTOR":
                if sock in ("Normal", "Coat Normal"):
                    return self.geometry("Normal")
                return self.coords("uv" if n["type"] == "ShaderNodeTexImage" else "generated")
            v = 0.0
        return C(self.const(v, None, t), t)

    def value(self, nid, sock, t):
        t = {"INT": "VALUE", "BOOLEAN": "VALUE"}.get(t, t)
        if (nid, sock) in self.memo:
            return self.memo[nid, sock]
        if nid in self.open:
            return C(ZERO.get(t, 0.0), t)                    # a cycle: Blender cuts it as well
        self.open.add(nid)
        n = self.f.nodes[nid]
        fn = getattr(self, "n_" + n["type"].replace("ShaderNode", ""), None)
        v = fn(nid, n["props"], sock) if fn else None
        if v is None:
            v = self.unknown(n, sock, t)
        self.open.discard(nid)
        self.memo[nid, sock] = v
        return v

    def unknown(self, n, sock, t):
        self.note(f"the node {n['type'].replace('ShaderNode', '')} (or what is asked of it) is not supported: a plain medium value is used instead")
        return C({"VECTOR": [0.0] * 3, "RGBA": [0.5, 0.5, 0.5, 1.0]}.get(t, 0.5), t)

    # ---- values, arithmetic
    def n_Value(self, i, p, s):
        return C(num(self.f.nodes[i]["node"].outputs[0].default_value))

    def n_RGB(self, i, p, s):
        return C(plain(self.f.nodes[i]["node"].outputs[0].default_value), "RGBA")

    def n_Math(self, i, p, s):
        op, a = p["operation"], [self.inp(i, k, "VALUE") for k in ("Value", "Value_001", "Value_002") if k in self.f.nodes[i]["types"]]
        if op in MATH_OK:
            return self.math(op, *a[:MATH_OK[op]], clamp=p["use_clamp"])
        if op in ("SINH", "COSH", "TANH"):
            e, m = self.math("EXPONENT", a[0]), self.math("EXPONENT", self.math("MULTIPLY", a[0], C(-1.0)))
            up, dn = self.math("SUBTRACT", e, m), self.math("ADD", e, m)
            return self.math("DIVIDE", up, dn) if op == "TANH" else self.math("MULTIPLY", up if op == "SINH" else dn, C(0.5), clamp=p["use_clamp"])
        if op in ("SMOOTH_MIN", "SMOOTH_MAX"):
            sg = C(1.0 if op == "SMOOTH_MIN" else -1.0)
            x, y = self.math("MULTIPLY", a[0], sg), self.math("MULTIPLY", a[1], sg)
            k = self.math("MAXIMUM", a[2], C(1e-5))
            h = self.math("DIVIDE", self.math("MAXIMUM", self.math("SUBTRACT", k, self.math("ABSOLUTE", self.math("SUBTRACT", x, y))), C(0.0)), k)
            h3 = self.math("MULTIPLY", self.math("MULTIPLY", h, h), self.math("MULTIPLY", h, self.math("MULTIPLY", k, C(1 / 6))))
            return self.math("MULTIPLY", self.math("SUBTRACT", self.math("MINIMUM", x, y), h3), sg, clamp=p["use_clamp"])

    def n_VectorMath(self, i, p, s):
        op = p["operation"]
        v = [self.inp(i, k, "VECTOR") for k in ("Vector", "Vector_001", "Vector_002") if k in self.f.nodes[i]["types"]]
        if op == "SCALE":
            return self.scale(v[0], self.inp(i, "Scale", "VALUE"))
        if op == "MULTIPLY_ADD":
            return self.vmath("ADD", self.vmath("MULTIPLY", v[0], v[1]), v[2])
        if op in VMATH_OK:
            return self.vmath(op, *v[:VMATH_OK[op]])
        if op in VMATH_EACH:
            f, k = VMATH_EACH[op]
            return self.comb(*[self.math(f, *q) for q in zip(*[self.sep(x) for x in v[:k]])])
        if op == "REFLECT":
            n = self.vmath("NORMALIZE", v[1])
            return self.vmath("SUBTRACT", v[0], self.scale(n, self.math("MULTIPLY", C(2.0), self.vmath("DOT_PRODUCT", v[0], n))))
        if op == "PROJECT":
            k = self.math("DIVIDE", self.vmath("DOT_PRODUCT", v[0], v[1]), self.vmath("DOT_PRODUCT", v[1], v[1]))
            return self.scale(v[1], k)

    def n_Mix(self, i, p, s):
        kind, bt = p["data_type"], p["blend_type"]
        if kind == "ROTATION":
            return None
        su, ty = {"RGBA": ("Color", "RGBA"), "VECTOR": ("Vector", "VECTOR"), "FLOAT": ("Float", "VALUE")}[kind]
        a, b = self.inp(i, f"A_{su}", ty), self.inp(i, f"B_{su}", ty)
        if kind == "VECTOR" and p["factor_mode"] == "NON_UNIFORM":
            t = self.inp(i, "Factor_Vector", "VECTOR")
            return self.vmath("ADD", a, self.vmath("MULTIPLY", self.vmath("SUBTRACT", b, a), t))
        return self.blend(i, self.inp(i, "Factor_Float", "VALUE"), a, b, kind, bt if kind == "RGBA" else "MIX", p["clamp_factor"], p["clamp_result"])

    def blend(self, i, t, a, b, kind, bt, ct, cr):
        if bt == "LINEAR_LIGHT":                              # a + t (2b - 1)
            k = self.vmath("SUBTRACT", self.scale(b, C(2.0)), C([1.0] * 3, "VECTOR"))
            return self.mix(t, a, self.vmath("ADD", a, k), kind, "MIX", ct, cr)
        if bt == "EXCLUSION":                                 # a + b - 2ab
            k = self.vmath("SUBTRACT", self.vmath("ADD", a, b), self.scale(self.vmath("MULTIPLY", a, b), C(2.0)))
            return self.mix(t, a, k, kind, "MIX", ct, cr)
        if bt not in BLEND_OK:
            self.note(f"node '{self.f.nodes[i]['name']}': the blend mode {bt} is not supported, a plain mix is used")
            bt = "MIX"
        return self.mix(t, a, b, kind, bt, ct, cr)

    def n_MixRGB(self, i, p, s):
        return self.blend(i, self.inp(i, "Fac", "VALUE"), self.inp(i, "Color1", "RGBA"), self.inp(i, "Color2", "RGBA"), "RGBA",
                          p["blend_type"], True, p.get("use_clamp", False))

    def n_MapRange(self, i, p, s):
        def one(v, a, b, c, d, steps):
            ip = p["interpolation_type"]
            if ip == "LINEAR":
                return self.remap(v, a, b, c, d, p["clamp"])
            if ip == "STEPPED":
                t = self.remap(v, a, b, clamp=p["clamp"])
                t = self.math("DIVIDE", self.math("FLOOR", self.math("MULTIPLY", t, self.math("ADD", steps, C(1.0)))), steps, clamp=p["clamp"])
            else:
                t = self.remap(v, a, b)
                t2 = self.smooth(t)
                if ip == "SMOOTHERSTEP":                      # t^3 (6t^2 - 15t + 10)
                    q = self.math("MULTIPLY_ADD", t, self.math("MULTIPLY_ADD", t, C(6.0), C(-15.0)), C(10.0))
                    t2 = self.math("MULTIPLY", self.math("MULTIPLY", t, self.math("MULTIPLY", t, t)), q)
                t = t2
            return self.remap(t, C(0.0), C(1.0), c, d, False)
        if p["data_type"] == "FLOAT_VECTOR":
            v = [self.sep(self.inp(i, k, "VECTOR")) for k in ("Vector", "From_Min_FLOAT3", "From_Max_FLOAT3", "To_Min_FLOAT3", "To_Max_FLOAT3")]
            st = self.sep(self.inp(i, "Steps_FLOAT3", "VECTOR")) if "Steps_FLOAT3" in self.f.nodes[i]["types"] else [C(4.0)] * 3
            return self.comb(*[one(*q) for q in zip(*v, st)])
        return one(*[self.inp(i, k, "VALUE") for k in ("Value", "From Min", "From Max", "To Min", "To Max")],
                   self.inp(i, "Steps", "VALUE") if "Steps" in self.f.nodes[i]["types"] else C(4.0))

    def n_Clamp(self, i, p, s):
        n = self.new("ShaderNodeClamp", dict(clamp_type=p["clamp_type"]), **{k: (self.inp(i, k, "VALUE"), "VALUE") for k in ("Value", "Min", "Max")})
        return L(n, "Result", "VALUE")

    def n_SeparateXYZ(self, i, p, s):
        return self.sep(self.inp(i, "Vector", "VECTOR"))["XYZ".index(s)]

    def n_CombineXYZ(self, i, p, s):
        return self.comb(*[self.inp(i, k, "VALUE") for k in "XYZ"])

    def rgb_mode(self, i, p):
        if p.get("mode", "RGB") != "RGB":
            self.note(f"node '{self.f.nodes[i]['name']}': {p['mode']} mode is not supported, it is read as RGB")

    def n_SeparateColor(self, i, p, s):
        self.rgb_mode(i, p)
        return self.sep(self.inp(i, "Color", "RGBA"))[["Red", "Green", "Blue"].index(s)]

    def n_CombineColor(self, i, p, s):
        self.rgb_mode(i, p)
        return self.comb(*[self.inp(i, k, "VALUE") for k in ("Red", "Green", "Blue")])

    def n_HueSaturation(self, i, p, s):
        ins = {k: (self.inp(i, k, "VALUE"), "VALUE") for k in ("Hue", "Saturation", "Value", "Fac")}
        return L(self.new("ShaderNodeHueSaturation", {}, Color=(self.inp(i, "Color", "RGBA"), "RGBA"), **ins), "Color", "RGBA")

    def n_RGBToBW(self, i, p, s):
        return self.vmath("DOT_PRODUCT", self.inp(i, "Color", "RGBA"), C(list(LUMA), "VECTOR"))

    def n_Invert(self, i, p, s):
        c = self.inp(i, "Color", "RGBA")
        return self.mix(self.inp(i, "Fac", "VALUE"), c, self.vmath("SUBTRACT", C([1.0] * 3, "VECTOR"), c))

    def n_Gamma(self, i, p, s):
        g = self.inp(i, "Gamma", "VALUE")
        return self.comb(*[self.math("POWER", self.math("MAXIMUM", x, C(0.0)), g) for x in self.sep(self.inp(i, "Color", "RGBA"))])

    def n_BrightContrast(self, i, p, s):
        c, b, k = self.inp(i, "Color", "RGBA"), self.inp(i, "Bright" if "Bright" in self.f.nodes[i]["types"] else "Brightness", "VALUE"), self.inp(i, "Contrast", "VALUE")
        off = self.math("SUBTRACT", b, self.math("MULTIPLY", k, C(0.5)))
        return self.comb(*[self.math("MAXIMUM", self.math("MULTIPLY_ADD", x, self.math("ADD", k, C(1.0)), off), C(0.0)) for x in self.sep(c)])

    def ramp(self, x, stops, step=False, ease=False, kind="RGBA"):
        """Straight pieces between the stops [(position, value)]."""
        t = "RGBA" if kind == "RGBA" else "VALUE"
        out = C(stops[0][1], t)
        for (a, _), (b, v) in zip(stops, stops[1:]):
            k = self.math("SUBTRACT", C(1.0), self.math("LESS_THAN", x, C(b))) if step or b - a < 1e-5 else self.remap(x, C(a), C(b))
            out = self.mix(k if not ease else self.smooth(k), out, C(v, t), kind)
        return out

    def n_ValToRGB(self, i, p, s):
        r = self.f.nodes[i]["node"].color_ramp
        st = [(num(e.position), plain(e.color)) for e in r.elements]
        if r.color_mode != "RGB" or r.interpolation in ("CARDINAL", "B_SPLINE"):
            st = [(k / 12, plain(r.evaluate(k / 12))) for k in range(13)]
        if s == "Alpha":
            st = [(a, c[3]) for a, c in st]
        return self.ramp(self.inp(i, "Fac", "VALUE"), st, r.interpolation == "CONSTANT", r.interpolation == "EASE", "RGBA" if s == "Color" else "FLOAT")

    def curve(self, x, cm, c, lo, hi):
        cm.initialize()
        pts = sorted({lo + (hi - lo) * k / 12 for k in range(13)} | {float(q.location[0]) for q in c.points})
        return self.ramp(x, [(num(a), num(cm.evaluate(c, a))) for a in pts], kind="FLOAT")

    def n_FloatCurve(self, i, p, s):
        cm, x = self.f.nodes[i]["node"].mapping, self.inp(i, "Value", "VALUE")
        return self.mix(self.inp(i, "Factor", "VALUE"), x, self.curve(x, cm, cm.curves[0], 0.0, 1.0), "FLOAT")

    def n_RGBCurve(self, i, p, s):
        cm, c = self.f.nodes[i]["node"].mapping, self.inp(i, "Color", "RGBA")
        # curves 0-2 are R, G, B; 3 is the combined one, which Blender applies first
        out = [self.curve(self.curve(x, cm, cm.curves[3], 0.0, 1.0), cm, cm.curves[k], 0.0, 1.0) for k, x in enumerate(self.sep(c))]
        return self.mix(self.inp(i, "Fac", "VALUE"), c, self.comb(*out))

    def n_Blackbody(self, i, p, s):
        t = self.inp(i, "Temperature", "VALUE")
        if fixed(t) is not None and not self.animated:
            return C(blackbody(fixed(t)), "RGBA")
        return self.ramp(t, [(float(k), blackbody(k)) for k in (800, 1100, 1500, 2000, 2700, 3500, 4500, 6000, 8000, 12000)])

    # ---- coordinates, attributes, object and view
    def n_TexCoord(self, i, p, s):
        if s == "Generated":
            return self.coords("generated")
        if s == "UV":
            return self.coords("uv")
        if s == "Object":
            ob = self.f.nodes[i]["node"].object
            if ob is None:
                return self.coords("object")
            m, pos = ob.matrix_world.inverted_safe(), self.geometry("Position")
            return self.comb(*[self.math("ADD", self.vmath("DOT_PRODUCT", pos, C([num(x) for x in m[r][:3]], "VECTOR")), C(num(m[r][3]))) for r in range(3)])
        if s == "Normal":
            self.note("Texture Coordinate > Normal is read in world space, not object space")
            return self.geometry("Normal")

    def n_NewGeometry(self, i, p, s):
        if s in ("Position", "Normal", "True Normal", "Incoming"):
            return self.geometry(s)
        if s == "Backfacing":
            return self.geometry(s, "VALUE")
        if s == "Pointiness":
            self.note("Geometry > Pointiness is not supported: 0.5 (flat) is used")
            return C(0.5)

    def n_CameraData(self, i, p, s):
        if s == "View Distance":
            return L(self.new("ShaderNodeCameraData", {}), s, "VALUE")

    def n_UVMap(self, i, p, s):
        return L(self.new("ShaderNodeUVMap", dict(uv_map=p["uv_map"] or "", from_instancer=False)), "UV", "VECTOR")

    def n_VertexColor(self, i, p, s):
        if s == "Color":
            return self.attribute(p["layer_name"] or "@color", "Color")
        return C(1.0)

    def n_Attribute(self, i, p, s):
        name, kind = p["attribute_name"], p["attribute_type"]
        if kind == "GEOMETRY":
            return self.attribute(name, s) if s != "Alpha" else C(1.0)
        self.reads.add("obj")
        v = self.obj["attrs"].get(name) if kind == "OBJECT" else None
        if v is None:
            if kind != "OBJECT":
                self.note(f"the attribute '{name}' of type {kind} is not supported: 0 is used")
            v = 0.0
        t = {"Vector": "VECTOR", "Color": "RGBA"}.get(s, "VALUE")
        return C(self.const(v, None, t), t)

    def n_ObjectInfo(self, i, p, s):
        self.reads.add("obj")
        o = self.obj
        if s == "Location":
            return C(plain(o["location"]), "VECTOR")
        if s == "Color":
            return C(plain(o["color"]), "RGBA")
        return C(num({"Random": o["random"], "Object Index": o["index"], "Alpha": o["color"][3]}.get(s, 0.0)))

    def n_LightPath(self, i, p, s):
        self.note("Light Path: every ray sees what the camera sees")
        return C(LIGHT_PATH.get(s, 0.0))

    def n_LayerWeight(self, i, p, s):
        n = self.new("ShaderNodeLayerWeight", {}, Blend=(self.inp(i, "Blend", "VALUE"), "VALUE"), Normal=(self.inp(i, "Normal", "VECTOR"), "VECTOR"))
        return L(n, s, "VALUE")

    def n_Fresnel(self, i, p, s):                            # = Layer Weight's Fresnel at blend 1 - 1/IOR
        b = self.math("SUBTRACT", C(1.0), self.math("DIVIDE", C(1.0), self.math("MAXIMUM", self.inp(i, "IOR", "VALUE"), C(1.0001))))
        n = self.new("ShaderNodeLayerWeight", {}, Blend=(b, "VALUE"), Normal=(self.inp(i, "Normal", "VECTOR"), "VECTOR"))
        return L(n, "Fresnel", "VALUE")

    def n_AmbientOcclusion(self, i, p, s):
        self.note("Ambient Occlusion node: treated as unoccluded")
        return self.inp(i, "Color", "RGBA") if s == "Color" else C(1.0)

    def n_Bevel(self, i, p, s):
        self.note("Bevel node: the edges stay sharp")
        return self.inp(i, "Normal", "VECTOR")

    def n_Wireframe(self, i, p, s):
        self.note("Wireframe node is not supported: no wires are drawn")
        return C(0.0)

    def n_VectorTransform(self, i, p, s):
        self.note(f"Vector Transform ({p['convert_from']} to {p['convert_to']}) is not supported: the vector passes unchanged")
        return self.inp(i, "Vector", "VECTOR")

    def n_VectorRotate(self, i, p, s):
        v, c = self.inp(i, "Vector", "VECTOR"), self.inp(i, "Center", "VECTOR")
        kind = p["rotation_type"]
        if kind == "EULER_XYZ":
            rot = self.inp(i, "Rotation", "VECTOR")
        elif kind in ("X_AXIS", "Y_AXIS", "Z_AXIS"):
            a = self.inp(i, "Angle", "VALUE")
            rot = self.comb(*[a if kind[0] == k else C(0.0) for k in "XYZ"])
        else:
            return None
        if p["invert"]:
            self.note("Vector Rotate with Invert is not supported: it turns forwards")
        r = self.mapping(self.vmath("SUBTRACT", v, c), C([0.0] * 3, "VECTOR"), rot, C([1.0] * 3, "VECTOR"))
        return self.vmath("ADD", r, c)

    def n_Mapping(self, i, p, s):
        v, r, k = self.inp(i, "Vector", "VECTOR"), self.inp(i, "Rotation", "VECTOR"), self.inp(i, "Scale", "VECTOR")
        kind, z = p["vector_type"], C([0.0] * 3, "VECTOR")
        if kind == "POINT":
            return self.mapping(v, self.inp(i, "Location", "VECTOR"), r, k)
        if kind == "VECTOR":
            return self.mapping(v, z, r, k)
        if kind == "TEXTURE" and fixed(r) is not None and not any(fixed(r)):
            return self.vmath("DIVIDE", self.vmath("SUBTRACT", v, self.inp(i, "Location", "VECTOR")), k)
        return None

    # ---- patterns
    def noise(self, v, scale=C(1.0), detail=C(0.0), rough=C(0.5), lac=C(2.0)):
        n = self.new("ShaderNodeTexNoise", dict(noise_dimensions="3D", noise_type="FBM", normalize=True), Vector=(v, "VECTOR"),
                     Scale=(scale, "VALUE"), Detail=(detail, "VALUE"), Roughness=(rough, "VALUE"), Lacunarity=(lac, "VALUE"),
                     Distortion=(C(0.0), "VALUE"))
        return L(n, "Fac", "VALUE")

    def shift(self, v, k):
        return self.vmath("ADD", v, C([k, k * 0.37 + 11.3, 7.1 - k], "VECTOR"))

    def dims(self, i, d):
        """The coordinate of a 1D, 2D, 3D or 4D pattern as a 3D one."""
        w = self.inp(i, "W", "VALUE") if "W" in self.f.nodes[i]["types"] else C(0.0)
        if d == "1D":
            return self.comb(w, C(0.0), C(0.0))
        v = self.inp(i, "Vector", "VECTOR")
        if d == "2D":
            x, y, _ = self.sep(v)
            return self.comb(x, y, C(0.0))
        if d == "4D":
            self.note("4D patterns: W slides the pattern along instead of changing it")
            return self.vmath("ADD", v, self.comb(w, self.math("MULTIPLY", w, C(0.73)), self.math("MULTIPLY", w, C(1.31))))
        return v

    def n_TexNoise(self, i, p, s):
        v = self.dims(i, p["noise_dimensions"])
        if p["noise_type"] != "FBM":
            self.note(f"noise of type {p['noise_type']} is drawn as plain fBM noise")
        sc = self.inp(i, "Scale", "VALUE")
        d = self.inp(i, "Distortion", "VALUE")
        if self.animated or fixed(d) != 0.0:                 # push the coordinate by a coarse noise, in units of the scaled pattern
            sv = self.scale(v, sc)
            v = self.vmath("ADD", sv, self.scale(self.comb(*[self.math("MULTIPLY_ADD", self.noise(self.shift(sv, k)), C(2.0), C(-1.0))
                                                              for k in (13.5, 29.1, 41.7)]), d))
            sc = C(1.0)
        a = (sc, self.inp(i, "Detail", "VALUE"), self.inp(i, "Roughness", "VALUE"), self.inp(i, "Lacunarity", "VALUE"))

        def one(k):
            f = self.noise(self.shift(v, k) if k else v, *a)
            return f if p["normalize"] else self.math("MULTIPLY_ADD", f, C(2.0), C(-1.0))
        return self.comb(one(0), one(17.3), one(53.9)) if s == "Color" else one(0)

    def n_TexVoronoi(self, i, p, s):
        odd = [w for w, ok in ((p["feature"], p["feature"] == "F1"), (p["distance"], p["distance"] == "EUCLIDEAN" or p["feature"] in ("DISTANCE_TO_EDGE", "N_SPHERE_RADIUS"))) if not ok]
        if odd:
            self.note(f"Voronoi with {' and '.join(odd)} is drawn as plain F1 cells, so its look differs")
        if "Detail" in self.f.nodes[i]["types"] and fixed(self.inp(i, "Detail", "VALUE")) != 0.0:
            self.note("Voronoi with Detail above 0 is drawn with one layer")
        if s not in ("Distance", "Color"):
            return None
        n = self.new("ShaderNodeTexVoronoi", dict(voronoi_dimensions="3D", feature="F1", distance="EUCLIDEAN", normalize=False),
                     Vector=(self.dims(i, p["voronoi_dimensions"]), "VECTOR"), Scale=(self.inp(i, "Scale", "VALUE"), "VALUE"),
                     Detail=(C(0.0), "VALUE"), Randomness=(self.inp(i, "Randomness", "VALUE"), "VALUE"))
        return L(n, s, "RGBA" if s == "Color" else "VALUE")

    def white(self, v, s="Value"):
        n = self.new("ShaderNodeTexWhiteNoise", dict(noise_dimensions="3D"), Vector=(v, "VECTOR"))
        return L(n, s, "RGBA" if s == "Color" else "VALUE")

    def n_TexWhiteNoise(self, i, p, s):
        return self.white(self.dims(i, p["noise_dimensions"]), s)

    def n_TexGradient(self, i, p, s):
        x, y, z = self.sep(self.inp(i, "Vector", "VECTOR"))
        k, one = p["gradient_type"], C(1.0)
        clamp = lambda v: self.math("ADD", v, C(0.0), clamp=True)                                             # noqa: E731
        if k in ("LINEAR", "QUADRATIC", "EASING"):
            t = x
            if k == "QUADRATIC":
                t = self.math("MAXIMUM", x, C(0.0))
                t = self.math("MULTIPLY", t, t)
            elif k == "EASING":
                t = self.smooth(clamp(x))
        elif k == "DIAGONAL":
            t = self.math("MULTIPLY", self.math("ADD", x, y), C(0.5))
        elif k == "RADIAL":
            t = self.math("MULTIPLY_ADD", self.math("ARCTAN2", y, x), C(1 / (2 * math.pi)), C(0.5))
        else:
            t = self.math("MAXIMUM", self.math("SUBTRACT", one, self.vmath("LENGTH", self.comb(x, y, z))), C(0.0))
            t = self.math("MULTIPLY", t, t) if k == "QUADRATIC_SPHERE" else t
        t = clamp(t)
        return self.comb(t, t, t) if s == "Color" else t

    def n_TexChecker(self, i, p, s):
        v = self.sep(self.vmath("ADD", self.scale(self.inp(i, "Vector", "VECTOR"), self.inp(i, "Scale", "VALUE")), C([1e-6] * 3, "VECTOR")))
        f = [self.math("FLOOR", x) for x in v]
        odd = self.math("FLOORED_MODULO", self.math("ADD", self.math("ADD", f[0], f[1]), f[2]), C(2.0))
        if s == "Fac":
            return odd
        return self.mix(odd, self.inp(i, "Color2", "RGBA"), self.inp(i, "Color1", "RGBA"))

    def n_TexWave(self, i, p, s):
        v = self.scale(self.inp(i, "Vector", "VECTOR"), self.inp(i, "Scale", "VALUE"))
        x, y, z = self.sep(v)
        d = p["bands_direction"] if p["wave_type"] == "BANDS" else p["rings_direction"]
        if p["wave_type"] == "BANDS":
            n = self.math("MULTIPLY", {"X": x, "Y": y, "Z": z}[d], C(20.0)) if d in "XYZ" else \
                self.math("MULTIPLY", self.math("ADD", self.math("ADD", x, y), z), C(10.0))
        else:
            q = self.comb(*[C(0.0) if d == k else c for k, c in zip("XYZ", (x, y, z))])
            n = self.math("MULTIPLY", self.vmath("LENGTH", q), C(20.0))
        n = self.math("ADD", n, self.inp(i, "Phase Offset", "VALUE"))
        dist = self.inp(i, "Distortion", "VALUE")
        if self.animated or fixed(dist) != 0.0:
            w = self.noise(v, self.inp(i, "Detail Scale", "VALUE"), self.inp(i, "Detail", "VALUE"), self.inp(i, "Detail Roughness", "VALUE"))
            n = self.math("ADD", n, self.math("MULTIPLY", dist, self.math("MULTIPLY_ADD", w, C(2.0), C(-1.0))))
        if p["wave_profile"] == "SIN":
            f = self.math("MULTIPLY_ADD", self.math("SINE", self.math("SUBTRACT", n, C(math.pi / 2))), C(0.5), C(0.5))
        else:
            n = self.math("MULTIPLY", n, C(1 / (2 * math.pi)))
            if p["wave_profile"] == "SAW":
                f = self.math("SUBTRACT", n, self.math("FLOOR", n))
            else:
                f = self.math("MULTIPLY", self.math("ABSOLUTE", self.math("SUBTRACT", n, self.math("FLOOR", self.math("ADD", n, C(0.5))))), C(2.0))
        return self.comb(f, f, f) if s == "Color" else f

    def n_TexBrick(self, i, p, s):
        x, y, _ = self.sep(self.scale(self.inp(i, "Vector", "VECTOR"), self.inp(i, "Scale", "VALUE")))
        m, sm, bias, bw, rh = [self.inp(i, k, "VALUE") for k in ("Mortar Size", "Mortar Smooth", "Bias", "Brick Width", "Row Height")]
        row = self.math("FLOOR", self.math("DIVIDE", y, rh))
        off = C(0.0)

        def every(k):                                         # 1 in each k-th row, starting with row 0
            return self.math("LESS_THAN", self.math("FLOORED_MODULO", row, C(float(k))), C(0.5))
        if p["squash_frequency"] and abs(p["squash"] - 1) > 1e-6:
            bw = self.math("MULTIPLY", bw, self.mix(every(p["squash_frequency"]), C(1.0), C(p["squash"]), "FLOAT"))
        if p["offset_frequency"] and p["offset"]:
            off = self.math("MULTIPLY", bw, self.math("MULTIPLY", every(p["offset_frequency"]), C(p["offset"])))
        xo = self.math("ADD", x, off)
        col = self.math("FLOOR", self.math("DIVIDE", xo, bw))
        bx, by = self.math("SUBTRACT", xo, self.math("MULTIPLY", bw, col)), self.math("SUBTRACT", y, self.math("MULTIPLY", rh, row))
        edge = self.math("MINIMUM", self.math("MINIMUM", bx, by), self.math("MINIMUM", self.math("SUBTRACT", bw, bx), self.math("SUBTRACT", rh, by)))
        k = self.math("SUBTRACT", C(1.0), self.math("DIVIDE", edge, self.math("MAXIMUM", m, C(1e-6))))       # 1 at the edge, 0 where the brick starts
        soft = self.smooth(self.math("DIVIDE", k, self.math("MAXIMUM", sm, C(1e-4)), clamp=True))
        fac = self.math("MULTIPLY", soft, self.math("LESS_THAN", edge, m))
        if s == "Fac":
            return fac
        tint = self.math("ADD", self.white(self.comb(col, row, C(0.5))), bias, clamp=True)
        return self.mix(fac, self.mix(tint, self.inp(i, "Color1", "RGBA"), self.inp(i, "Color2", "RGBA")), self.inp(i, "Mortar", "RGBA"))

    def n_TexImage(self, i, p, s):
        im = self.f.nodes[i]["node"].image
        if im is None:
            self.note("an Image Texture has no image: it is black, as in Blender")
            return C([0.0, 0.0, 0.0, 1.0], "RGBA") if s == "Color" else C(0.0)
        v, pj = self.inp(i, "Vector", "VECTOR"), p["projection"]
        if pj in ("SPHERE", "TUBE"):                          # wrapped round the unit cube's middle (measured: Blender as a black box)
            x, y, z = self.sep(self.vmath("SUBTRACT", self.scale(v, C(2.0)), C([1.0] * 3, "VECTOR")))
            turn = self.math("MULTIPLY_ADD", self.math("ARCTAN2", x, y), C(-0.5 / math.pi), C(0.5))
            up = self.sep(v)[2] if pj == "TUBE" else \
                self.math("MULTIPLY_ADD", self.math("ARCCOSINE", self.math("DIVIDE", z, self.vmath("LENGTH", self.comb(x, y, z)))), C(-1 / math.pi), C(1.0))
            v, pj = self.comb(turn, up, C(0.0)), "FLAT"
        k, holes = self.image(im, self.note)
        n = self.new("ShaderNodeTexImage", dict(image=k, projection=pj, projection_blend=num(p["projection_blend"]) if pj == "BOX" else 0.0, extension=p["extension"],
                                                interpolation="Closest" if p["interpolation"] == "Closest" else "Linear"), Vector=(v, "VECTOR"))
        if s == "Alpha":
            return L(n, s, "VALUE") if holes else C(1.0)
        c = L(n, s, "RGBA")
        if holes and any(l[0] == i and l[1] == "Alpha" for l in self.f.links.values()):
            a = L(n, "Alpha", "VALUE")                        # the file holds colour x alpha; Blender hands out the plain colour when Alpha is in use as well
            return self.vmath("DIVIDE", c, self.comb(a, a, a))
        return c

    # ---- normals
    def n_Bump(self, i, p, s):
        if "bump" in self.open:
            return self.geometry("Normal")
        nrm = self.inp(i, "Normal", "VECTOR")
        self.open.add("bump")                                 # a bump inside a bump's height is not possible
        h = self.inp(i, "Height", "VALUE")
        self.open.discard("bump")
        if (i, "Height") not in self.f.links:
            return nrm
        n = self.new("ShaderNodeBump", dict(invert=p["invert"]), Strength=(self.inp(i, "Strength", "VALUE"), "VALUE"),
                     Distance=(self.inp(i, "Distance", "VALUE"), "VALUE"), Height=(h, "VALUE"), Normal=(nrm, "VECTOR"))
        return L(n, "Normal", "VECTOR")

    def n_NormalMap(self, i, p, s):
        if p["space"] != "TANGENT":
            self.note(f"a normal map in {p['space']} space is not supported: the surface stays smooth")
            return self.geometry("Normal")
        n = self.new("ShaderNodeNormalMap", dict(space="TANGENT", uv_map=p["uv_map"] or ""), Strength=(self.inp(i, "Strength", "VALUE"), "VALUE"), Color=(self.inp(i, "Color", "RGBA"), "RGBA"))
        return L(n, "Normal", "VECTOR")

    # ------------------------------------------------------------------------------------------ shaders
    def lit(self, kind, base, metallic=C(0.0), rough=C(0.5), ior=C(1.5), spec=C(0.5), trans=C(0.0), normal=None, glass=None):
        return dict(kind=kind, glass=glass, base=base, metallic=metallic, rough=rough, ior=ior, spec=spec, trans=trans, normal=normal or self.geometry("Normal"))

    @staticmethod
    def surf(lit=None, w=C(0.0), emission=None, hole=None):
        return dict(lit=lit, w=w, emission=emission, hole=hole)

    def times(self, a, b):
        if not self.animated:
            for x, y in ((a, b), (b, a)):
                if fixed(x) == 1.0:
                    return y
                if fixed(x) == 0.0:
                    return C(0.0)
        return self.math("MULTIPLY", a, b)

    def tint(self, c, w):
        if c is None or (fixed(w) == 0.0 and not self.animated):
            return None
        return c if fixed(w) == 1.0 and not self.animated else self.scale(c, w)

    def plus(self, a, b):
        return a if b is None else b if a is None else self.vmath("ADD", a, b)

    def shader(self, src):
        """A shader output -> a surface: one lit part and its weight, emission, and what is seen through it."""
        if src is None or src[0] != "link":
            return self.surf()
        nid = src[1]
        n = self.f.nodes[nid]
        if nid in self.open:
            return self.surf()
        self.open.add(nid)
        fn = getattr(self, "s_" + n["type"].replace("ShaderNode", ""), None)
        if fn is None:
            self.note(f"the shader {n['type'].replace('ShaderNode', '')} is not supported: a grey matt surface is used")
            r = self.surf(self.lit("Diffuse", C([0.5, 0.5, 0.5, 1.0], "RGBA"), rough=C(1.0), spec=C(0.0)), C(1.0))
        else:
            r = fn(nid, n["props"])
        self.open.discard(nid)
        return r

    def branch(self, nid, sock):
        lk = self.f.links.get((nid, sock))
        return self.shader(("link",) + lk) if lk else self.surf()

    def s_MixShader(self, i, p):
        t = self.inp(i, "Fac", "VALUE")
        t = C(min(1.0, max(0.0, t[1]))) if t[0] == "c" else self.math("ADD", t, C(0.0), clamp=True)
        if fixed(t) in (0.0, 1.0) and not self.animated:
            return self.branch(i, "Shader_001" if fixed(t) else "Shader")
        a, b = self.branch(i, "Shader"), self.branch(i, "Shader_001")
        return self.join(a, b, C(1.0 - t[1]) if t[0] == "c" and not self.animated else self.math("SUBTRACT", C(1.0), t), t)

    def s_AddShader(self, i, p):
        return self.join(self.branch(i, "Shader"), self.branch(i, "Shader_001"), C(1.0), C(1.0))

    def join(self, a, b, u, t):
        wa, wb = self.times(a["w"], u), self.times(b["w"], t)
        em = self.plus(self.tint(a["emission"], u), self.tint(b["emission"], t))
        hole = self.plus(self.tint(a["hole"], u), self.tint(b["hole"], t))
        if a["lit"] is None or b["lit"] is None:
            return self.surf(a["lit"] or b["lit"], wa if a["lit"] else wb, em, hole)
        w = self.math("ADD", wa, wb, clamp=True)
        k = self.math("DIVIDE", wb, self.math("MAXIMUM", self.math("ADD", wa, wb), C(1e-6)))
        if all(fixed(x["w"]) == 1.0 for x in (a, b)) and not self.animated and fixed(u) != 1.0:
            w, k = C(1.0), t
        x, y = a["lit"], b["lit"]
        kinds = {x["kind"], y["kind"]}
        if kinds == {"Diffuse", "Glossy"}:                    # the old way to make plastic or varnish
            d, g = (x, y) if x["kind"] == "Diffuse" else (y, x)
            c = fixed(k) if d is x else None if fixed(k) is None else 1 - fixed(k)
            if c is None or c <= 0.3:
                self.note("a mix of Diffuse and Glossy is drawn as one coated surface (Principled)")
                return self.surf(self.lit("Principled", d["base"], rough=g["rough"], normal=d["normal"]), w, em, hole)
        self.note(f"a mix of {x['kind']} and {y['kind']} is drawn as one surface with blended settings")
        out = dict(kind="Principled")
        for key in ("base", "metallic", "rough", "ior", "spec", "trans", "normal"):
            if x[key] == y[key]:
                out[key] = x[key]
            else:
                out[key] = self.mix(k, x[key], y[key], {"base": "RGBA", "normal": "VECTOR"}.get(key, "FLOAT"))
        return self.surf(out, w, em, hole)

    def s_BsdfPrincipled(self, i, p):
        for k, what, dflt in (("Subsurface Weight", "subsurface scattering", 0.0), ("Coat Weight", "the clear coat", 0.0),
                              ("Sheen Weight", "sheen", 0.0), ("Anisotropic", "anisotropic highlights", 0.0),
                              ("Diffuse Roughness", "diffuse roughness", 0.0), ("Thin Film Thickness", "thin film colours", 0.0)):
            if k in self.f.nodes[i]["types"] and fixed(self.inp(i, k, "VALUE")) != dflt:
                self.note(f"Principled: {what} is left out")
        if "Specular Tint" in self.f.nodes[i]["types"]:
            t = fixed(self.inp(i, "Specular Tint", "RGBA"))
            if t is None or any(abs(x - 1) > 1e-4 for x in t[:3]):
                self.note("Principled: the specular tint is left out")
        g = lambda k: self.inp(i, k, "VALUE")                                                                 # noqa: E731
        d = self.lit("Principled", self.inp(i, "Base Color", "RGBA"), g("Metallic"), g("Roughness"), g("IOR"), g("Specular IOR Level"),
                     g("Transmission Weight"), self.inp(i, "Normal", "VECTOR"))
        if fixed(g("Transmission Weight")) != 0.0:
            self.note(GLASS)
        a, em = g("Alpha"), None
        if a[0] == "c":
            a = C(min(1.0, max(0.0, a[1])))
        st = g("Emission Strength")
        if self.animated or fixed(st) != 0.0:
            em = self.tint(self.scale(self.inp(i, "Emission Color", "RGBA"), st), a)
        if fixed(a) == 1.0 and not self.animated:
            return self.surf(d, C(1.0), em)
        a = self.math("ADD", a, C(0.0), clamp=True) if a[0] == "l" else a
        return self.surf(d, a, em, self.scale(C([1.0] * 3, "VECTOR"), self.math("SUBTRACT", C(1.0), a)))

    def simple(self, i, kind, **k):
        return self.surf(self.lit(kind, self.inp(i, "Color", "RGBA"), normal=self.inp(i, "Normal", "VECTOR"), **k), C(1.0))

    def s_BsdfDiffuse(self, i, p):
        if fixed(self.inp(i, "Roughness", "VALUE")) != 0.0:
            self.note("Diffuse BSDF: its roughness is left out")
        return self.simple(i, "Diffuse", rough=C(1.0), spec=C(0.0))

    def s_BsdfGlossy(self, i, p):
        if "Anisotropy" in self.f.nodes[i]["types"] and fixed(self.inp(i, "Anisotropy", "VALUE")) != 0.0:
            self.note("Glossy BSDF: anisotropy is left out")
        return self.simple(i, "Glossy", metallic=C(1.0), rough=self.inp(i, "Roughness", "VALUE"))
    s_BsdfAnisotropic = s_BsdfGlossy

    def s_BsdfMetallic(self, i, p):
        c = self.inp(i, "Base Color", "RGBA") if "Base Color" in self.f.nodes[i]["types"] else C([0.8, 0.8, 0.8, 1.0], "RGBA")
        if p.get("fresnel_type") == "PHYSICAL_CONDUCTOR":
            self.note("Metallic BSDF by physical constants is drawn as grey metal")
        return self.surf(self.lit("Principled", c, C(1.0), self.inp(i, "Roughness", "VALUE"), normal=self.inp(i, "Normal", "VECTOR")), C(1.0))

    def s_BsdfGlass(self, i, p):
        self.note(GLASS)
        return self.simple(i, "Glass", glass="GLASS", rough=self.inp(i, "Roughness", "VALUE"), ior=self.inp(i, "IOR", "VALUE"), trans=C(1.0))

    def s_BsdfRefraction(self, i, p):
        self.note("Refraction BSDF: on flat glass panes it is drawn as glass, so it also reflects")
        r = self.s_BsdfGlass(i, p)
        r["lit"]["glass"] = "REFRACTION"
        return r

    def s_BsdfTransparent(self, i, p):
        return self.surf(hole=self.inp(i, "Color", "RGBA"))

    def s_Emission(self, i, p):
        return self.surf(emission=self.scale(self.inp(i, "Color", "RGBA"), self.inp(i, "Strength", "VALUE")))

    def matt(self, i, what):
        self.note(f"{what} is drawn as a matt surface")
        return self.simple(i, "Diffuse", rough=C(1.0), spec=C(0.0))

    def s_BsdfTranslucent(self, i, p):
        return self.matt(i, "Translucent BSDF (no light comes through)")

    def s_SubsurfaceScattering(self, i, p):
        return self.matt(i, "Subsurface Scattering")

    def s_BsdfSheen(self, i, p):
        return self.matt(i, "Sheen BSDF")

    def s_BsdfToon(self, i, p):
        return self.matt(i, "Toon BSDF")

    def s_Holdout(self, i, p):
        self.note("Holdout is drawn black")
        return self.surf(self.lit("Diffuse", C([0.0, 0.0, 0.0, 1.0], "RGBA"), rough=C(1.0), spec=C(0.0)), C(1.0))

    def s_Background(self, i, p):
        return self.s_Emission(i, p)

    # ------------------------------------------------------------------------------------------ the whole material
    def material(self, outs, displacement=True):
        r = self.shader(outs.get("Surface"))
        if outs.get("Volume"):
            d = r["lit"]
            if outs.get("Surface") and d and d["kind"] in ("Glass", "Principled") and (fixed(d["trans"]) or 0) > 0 and self.absorption(outs["Volume"]):
                d["absorb"] = self.absorption(outs["Volume"])
            elif outs.get("Surface"):
                self.note("volumes are not supported: only the surface is drawn")
            else:
                self.note("volumes are not supported: an object that is nothing but volume is left out")
                r = self.surf(hole=C([1.0, 1.0, 1.0, 1.0], "RGBA"))
        d = outs.get("Displacement")
        if d and d[0] == "link" and displacement:
            nid, k = d[1], self.f.nodes[d[1]]
            if r["lit"] and k["type"] == "ShaderNodeDisplacement" and r["lit"]["normal"] == self.geometry("Normal"):
                h = self.math("MULTIPLY", self.inp(nid, "Height", "VALUE"), self.inp(nid, "Scale", "VALUE"))
                n = self.new("ShaderNodeBump", dict(invert=False), Strength=(C(1.0), "VALUE"), Distance=(C(1.0), "VALUE"),
                             Height=(h, "VALUE"), Normal=(self.geometry("Normal"), "VECTOR"))
                r["lit"]["normal"] = L(n, "Normal", "VECTOR")
                self.note("displacement is drawn as a bump: the outline of the shape does not change")
            else:
                self.note("displacement is left out")
        return r

    def absorption(self, src):
        """What a metre of glass with a Volume Absorption node takes away (1/m), or None. Fixed values only."""
        if src[0] != "link" or self.f.nodes[src[1]]["type"] != "ShaderNodeVolumeAbsorption":
            return None
        c, k = fixed(self.inp(src[1], "Color", "RGBA")), fixed(self.inp(src[1], "Density", "VALUE"))
        return None if c is None or k is None else [max(0.0, (1.0 - x) * k) for x in c[:3]]

    def graph(self, r):
        """The surface as a graph for scene.json."""
        parts, d = [], r["lit"]
        N = lambda k, **ins: L(self.new(k, {"distribution": "GGX"} if k in ("ShaderNodeBsdfPrincipled", "ShaderNodeBsdfAnisotropic") else {}, **ins), "BSDF", "SHADER")  # noqa: E731,E501
        if d is not None:
            own = d["normal"] != self.geometry("Normal")
            if d["kind"] == "Diffuse" and not own:
                b = N("ShaderNodeBsdfDiffuse", Color=(d["base"], "RGBA"), Roughness=(C(0.0), "VALUE"))
            elif d["kind"] == "Glossy" and not own:
                b = N("ShaderNodeBsdfAnisotropic", Color=(d["base"], "RGBA"), Roughness=(d["rough"], "VALUE"), Anisotropy=(C(0.0), "VALUE"))
            else:
                b = N("ShaderNodeBsdfPrincipled", Base_S_Color=(d["base"], "RGBA"), Metallic=(d["metallic"], "VALUE"), Roughness=(d["rough"], "VALUE"),
                      IOR=(d["ior"], "VALUE"), Alpha=(C(1.0), "VALUE"), Normal=(d["normal"], "VECTOR"), Specular_S_IOR_S_Level=(d["spec"], "VALUE"),
                      Transmission_S_Weight=(d["trans"], "VALUE"), Emission_S_Color=(C([0.0, 0.0, 0.0, 1.0], "RGBA"), "RGBA"),
                      Emission_S_Strength=(C(0.0), "VALUE"))
                own = {k: d[v] for k, v in (("glass", "glass"), ("absorption", "absorb")) if d.get(v)}
                if own:                                       # (what Reevee's solid glass needs beside Blender's inputs)
                    next(n for n in self.nodes if n["id"] == b[1])["props"].update(own)
            if self.animated or fixed(r["w"]) != 1.0:
                b = N("ShaderNodeMixShader", Fac=(r["w"], "VALUE"), Shader_001=(b, "SHADER"))
            parts.append(b)
        if r["emission"] is not None:
            parts.append(N("ShaderNodeEmission", Color=(r["emission"], "RGBA"), Strength=(C(1.0), "VALUE")))
        if r["hole"] is not None:
            parts.append(N("ShaderNodeBsdfTransparent", Color=(r["hole"], "RGBA")))
        if not parts:                                         # no shader at all: black, as in Blender
            parts.append(N("ShaderNodeEmission", Color=(C([0.0, 0.0, 0.0, 1.0], "RGBA"), "RGBA"), Strength=(C(0.0), "VALUE")))
        out = parts[0]
        for b in parts[1:]:
            out = N("ShaderNodeAddShader", Shader=(out, "SHADER"), Shader_001=(b, "SHADER"))
        live, todo = set(), [out[1]]                          # drop what nothing reads
        while todo:
            k = todo.pop()
            if k not in live:
                live.add(k)
                todo += [l[0] for l in self.links if l[2] == k]
        return dict(v=1, nodes=[n for n in self.nodes if n["id"] in live], links=[l for l in self.links if l[2] in live], out=dict(surface=[out[1], out[2]]))
