//! From Blender's nodes to a plain list of steps: walks a material's graph from its output back to its inputs and writes one step for each node (`Lower`).
//! Runs once for each material at the start. A node or setting it does not know is an error with the material's name.
use super::*;

pub(super) struct Lower<'a> {
    max_attr: usize,
    images: usize,
    /// the shader knows how attributes and pictures change over the surface (ZN_IMAGES)
    slopes: bool,
    pub(super) nodes: HashMap<&'a str, &'a Value>,
    pub(super) links: HashMap<(&'a str, &'a str), (&'a str, &'a str, &'a str, &'a str)>,
    animated: &'a [String],
    pub(super) attributes: Vec<String>,
    pub(super) notes: Vec<String>,
    pub(super) glass: u32,
    pub(super) absorb: [f32; 3],
    pub(super) prog: Prog,
    memo: HashMap<(String, String), Arg>,
    in_height: bool,
    in_normal: bool,
    /// the nodes being evaluated: meeting one again is a cycle
    open: Vec<String>,
}

#[derive(Default)]
struct Closures {
    emission: Vec<(Arg, Arg)>,
    diffuse: Vec<(Arg, Arg)>,
    behind: Vec<(Arg, Arg)>,
    principled: Option<(Arg, Vec<Arg>)>,
    glossy: Option<(Arg, Arg, Arg)>,
}

/// Every input a node type may have. A link or value on another socket is an error: nothing is dropped silently.
/// (Principled lists its own in `shader`.)
fn sockets(kind: &str) -> Option<&'static [&'static str]> {
    Some(match kind {
        "ShaderNodeMath" => &["Value", "Value_001", "Value_002"],
        "ShaderNodeVectorMath" => &["Vector", "Vector_001", "Vector_002", "Scale"],
        "ShaderNodeMix" => &["Factor_Float", "Factor_Vector", "A_Float", "B_Float", "A_Vector", "B_Vector", "A_Color", "B_Color", "A_Rotation", "B_Rotation"],
        "ShaderNodeMapRange" => &["Value", "From Min", "From Max", "To Min", "To Max", "Steps", "Vector", "From_Min_FLOAT3", "From_Max_FLOAT3", "To_Min_FLOAT3", "To_Max_FLOAT3", "Steps_FLOAT3"],
        "ShaderNodeClamp" => &["Value", "Min", "Max"],
        "ShaderNodeSeparateXYZ" => &["Vector"],
        "ShaderNodeCombineXYZ" => &["X", "Y", "Z"],
        "ShaderNodeHueSaturation" => &["Hue", "Saturation", "Value", "Fac", "Color"],
        "ShaderNodeMapping" => &["Vector", "Location", "Rotation", "Scale"],
        "ShaderNodeTexNoise" => &["Vector", "Scale", "Detail", "Roughness", "Lacunarity", "Distortion"],
        "ShaderNodeTexVoronoi" => &["Vector", "Scale", "Detail", "Roughness", "Lacunarity", "Randomness"],
        "ShaderNodeTexWhiteNoise" => &["Vector"],
        "ShaderNodeLayerWeight" => &["Blend", "Normal"],
        "ShaderNodeTexImage" => &["Vector"],
        "ShaderNodeNormalMap" => &["Strength", "Color"],
        "ShaderNodeBump" => &["Strength", "Distance", "Filter Width", "Height", "Normal"],
        "ShaderNodeMixShader" => &["Fac", "Shader", "Shader_001"],
        "ShaderNodeAddShader" => &["Shader", "Shader_001"],
        "ShaderNodeEmission" => &["Color", "Strength"],
        "ShaderNodeBsdfTransparent" => &["Color"],
        "ShaderNodeBsdfDiffuse" => &["Color", "Roughness", "Normal"],
        "ShaderNodeBsdfAnisotropic" => &["Color", "Roughness", "Anisotropy", "Rotation", "Normal", "Tangent"],
        "ShaderNodeValue" | "ShaderNodeRGB" | "ShaderNodeTexCoord" | "ShaderNodeNewGeometry" | "ShaderNodeCameraData" | "ShaderNodeAttribute" | "ShaderNodeUVMap" => &[],
        _ => return None,
    })
}

const PRINCIPLED_IDLE: &[&str] = &["Tangent", "Anisotropic Rotation", "Subsurface Radius", "Subsurface Scale", "Subsurface Anisotropy", "Subsurface IOR", "Coat Roughness", "Coat IOR", "Coat Tint", "Coat Normal", "Sheen Roughness", "Sheen Tint", "Thin Film IOR"];

const PRINCIPLED_ZERO: &[&str] = &["Anisotropic", "Diffuse Roughness", "Subsurface Weight", "Coat Weight", "Sheen Weight", "Thin Film Thickness", "Thin Wall"];

const PRINCIPLED_USED: &[&str] = &["Base Color", "Metallic", "Roughness", "IOR", "Alpha", "Normal", "Specular IOR Level", "Transmission Weight", "Emission Color", "Emission Strength", "Specular Tint"];

const MATH: &[(&str, &str, usize)] = &[
    ("ADD", "zn_add", 2), ("SUBTRACT", "zn_sub", 2), ("MULTIPLY", "zn_mul", 2), ("DIVIDE", "zn_div", 2), ("MULTIPLY_ADD", "zn_muladd", 3),
    ("POWER", "zn_pow", 2), ("LOGARITHM", "zn_log", 2), ("SQRT", "zn_sqrt", 1), ("INVERSE_SQRT", "zn_invsqrt", 1), ("ABSOLUTE", "zn_abs", 1),
    ("EXPONENT", "zn_exp", 1), ("MINIMUM", "zn_min", 2), ("MAXIMUM", "zn_max", 2), ("LESS_THAN", "zn_less", 2), ("GREATER_THAN", "zn_greater", 2),
    ("SIGN", "zn_sign", 1), ("COMPARE", "zn_compare", 3), ("ROUND", "zn_round", 1), ("FLOOR", "zn_floor", 1), ("CEIL", "zn_ceil", 1),
    ("TRUNC", "zn_trunc", 1), ("FRACT", "zn_fract", 1), ("MODULO", "zn_modulo", 2), ("FLOORED_MODULO", "zn_floormod", 2), ("WRAP", "zn_wrap", 3),
    ("SNAP", "zn_snap", 2), ("PINGPONG", "zn_pingpong", 2), ("SINE", "zn_sin", 1), ("COSINE", "zn_cos", 1), ("TANGENT", "zn_tan", 1),
    ("ARCSINE", "zn_asin", 1), ("ARCCOSINE", "zn_acos", 1), ("ARCTANGENT", "zn_atan", 1), ("ARCTAN2", "zn_atan2", 2), ("RADIANS", "zn_radians", 1),
    ("DEGREES", "zn_degrees", 1),
];

const VMATH: &[(&str, &str, bool)] = &[
    ("MULTIPLY", "zn_vmul", true), ("ADD", "zn_vadd", true), ("SUBTRACT", "zn_vsub", true), ("DIVIDE", "zn_vdiv", true), ("CROSS_PRODUCT", "zn_vcross", true),
    ("DOT_PRODUCT", "zn_vdot", true), ("DISTANCE", "zn_vdistance", true), ("LENGTH", "zn_vlength", false), ("NORMALIZE", "zn_vnormalize", false),
];

const BLEND: &[(&str, &str)] = &[
    ("MIX", "zn_mix"), ("MULTIPLY", "zn_mix_multiply"), ("ADD", "zn_mix_add"), ("SUBTRACT", "zn_mix_subtract"), ("SCREEN", "zn_mix_screen"),
    ("DARKEN", "zn_mix_darken"), ("LIGHTEN", "zn_mix_lighten"), ("DIFFERENCE", "zn_mix_difference"), ("OVERLAY", "zn_mix_overlay"), ("DIVIDE", "zn_mix_divide"),
];

impl<'a> Lower<'a> {
    pub(super) fn new(g: &'a Value, animated: &'a [String], max_attr: usize, images: usize, slopes: bool) -> Res<Lower<'a>> {
        if g["v"].as_u64() != Some(1) {
            return Err(format!("graph format version {} (this build reads g1)", g["v"]));
        }
        let mut nodes = HashMap::new();
        for n in g["nodes"].as_array().ok_or("no nodes")? {
            nodes.insert(n["id"].as_str().ok_or("a node without id")?, n);
        }
        let mut links = HashMap::new();
        for l in g["links"].as_array().ok_or("no links")? {
            let s = |i: usize| l[i].as_str().ok_or_else(|| format!("a bad link {l}"));
            if !nodes.contains_key(s(0)?) || !nodes.contains_key(s(2)?) {
                return Err(format!("the link {l} names a node that is not there"));
            }
            links.insert((s(2)?, s(3)?), (s(0)?, s(1)?, s(4)?, s(5)?));
        }
        Ok(Lower { max_attr, images, slopes, nodes, links, animated, attributes: vec![], notes: vec![], glass: 0, absorb: [0.0; 3], prog: Prog::default(), memo: HashMap::new(), in_height: false, in_normal: false, open: vec![] })
    }

    /// Every value and link of a node goes to an input this build knows.
    fn known(&self, id: &str) -> Res<()> {
        let kind = self.kind(id);
        let Some(want) = sockets(kind) else { return Ok(()) }; // an unknown type has its own error; Principled checks itself
        let vals = self.nodes[id]["in"].as_object().into_iter().flatten().map(|(k, _)| &k[..]);
        for k in vals.chain(self.links.keys().filter(|k| k.0 == id).map(|k| k.1)) {
            if !want.contains(&k) {
                return self.err(id, format!("input '{k}' is unknown"));
            }
        }
        Ok(())
    }

    /// Runs `go` with the node marked open: a graph that comes back to it has a cycle.
    fn enter<T>(&mut self, id: &str, go: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        if self.open.iter().any(|x| x == id) {
            return Err(format!("the graph has a cycle: {} -> {id}", self.open.join(" -> ")));
        }
        self.known(id)?;
        self.open.push(id.to_string());
        let r = go(self);
        self.open.pop();
        r
    }

    fn kind(&self, id: &str) -> &'a str {
        self.nodes[id]["type"].as_str().unwrap_or("?")
    }

    fn err<T>(&self, id: &str, what: impl std::fmt::Display) -> Res<T> {
        Err(format!("node {id} ({}): {what}", self.kind(id)))
    }

    fn prop(&self, id: &str, key: &str) -> Res<&'a str> {
        match self.nodes[id]["props"][key].as_str() {
            Some(s) => Ok(s),
            None => self.err(id, format!("no setting '{key}'")),
        }
    }

    fn flag(&self, id: &str, key: &str) -> Res<bool> {
        match self.nodes[id]["props"][key].as_bool() {
            Some(s) => Ok(s),
            None => self.err(id, format!("no setting '{key}'")),
        }
    }

    /// The settings a node may have, and the values this build knows for them.
    fn expect(&self, id: &str, want: &[(&str, &[Value])]) -> Res<()> {
        for (k, v) in self.nodes[id]["props"].as_object().into_iter().flatten() {
            match want.iter().find(|w| w.0 == k) {
                Some((_, ok)) if ok.is_empty() || ok.contains(v) => {}
                _ => return self.err(id, format!("setting {k} = {v} is not implemented")),
            }
        }
        Ok(())
    }

    fn op(&mut self, name: &str, args: Vec<Arg>, ret: Ty) -> Arg {
        self.op_ctx(name, args, ret, false)
    }

    fn op_ctx(&mut self, name: &str, args: Vec<Arg>, ret: Ty, ctx: bool) -> Arg {
        if let Some(a) = simplify(name, &args, ret) {
            return a;
        }
        self.push(Instr { f: name.into(), args, ret, ctx, sub: None })
    }

    fn push(&mut self, i: Instr) -> Arg {
        let ret = i.ret;
        let k = self.prog.code.iter().position(|j| *j == i).unwrap_or_else(|| {
            self.prog.code.push(i);
            self.prog.code.len() - 1
        });
        Arg::Reg(k, ret)
    }

    fn convert(&mut self, a: Arg, to: Ty) -> Arg {
        let from = a.ty();
        if from == to {
            return a;
        }
        let name = match (from, to) {
            (Ty::F, Ty::V) => "zn_f2v",
            (Ty::F, Ty::C) => "zn_f2c",
            (Ty::V, Ty::F) => "zn_v2f",
            (Ty::V, Ty::C) => "zn_v2c",
            (Ty::C, Ty::F) => "zn_c2f",
            _ => "zn_c2v",
        };
        self.op(name, vec![a], to)
    }

    /// A node's input as `ty`: the link, or the constant.
    fn input(&mut self, id: &str, sock: &str, ty: Ty) -> Res<Arg> {
        if let Some(&(from, fs, t0, t1)) = self.links.get(&(id, sock)) {
            let a = self.value(from, fs)?;
            let a = self.convert(a, Ty::parse(t0)?); // the socket's declared type
            let a = self.convert(a, Ty::parse(t1)?);
            return Ok(self.convert(a, ty));
        }
        let v = &self.nodes[id]["in"][sock];
        if let Some(kind) = v["implicit"].as_str() {
            return match kind {
                "normal" => Ok(self.op_ctx("zn_normal", vec![], Ty::V, true)),
                "incoming" => Ok(self.op_ctx("zn_incoming", vec![], Ty::V, true)),
                _ => self.err(id, format!("implicit input {sock} = {kind} is not implemented")),
            };
        }
        let Some((c, t)) = constant(v) else {
            return self.err(id, format!("input '{sock}' has neither a link nor a value"));
        };
        let key = format!("{id}/in/{sock}");
        let key = self.animated.contains(&key).then_some(key);
        Ok(self.convert(Arg::Const { v: c, ty: t, key }, ty))
    }

    /// A constant that must not be linked, animated or other than `want`.
    fn neutral(&self, id: &str, sock: &str, want: f32) -> Res<()> {
        let v = &self.nodes[id]["in"][sock];
        if v.is_null() && !self.links.contains_key(&(id, sock)) {
            return Ok(()); // the socket does not exist in this Blender version
        }
        match constant(v) {
            Some((c, t)) if !self.links.contains_key(&(id, sock)) && c[..if t == Ty::F { 1 } else { 3 }].iter().all(|x| *x == want) => {
                let key = format!("{id}/in/{sock}");
                if self.animated.contains(&key) { self.err(id, format!("input '{sock}' is animated, which is not implemented")) } else { Ok(()) }
            }
            _ => self.err(id, format!("input '{sock}' is used (link or value other than {want}); not implemented")),
        }
    }

    fn attribute(&mut self, name: &str) -> Res<Arg> {
        if self.in_height && !self.slopes {
            self.notes.push(format!("the bump's height reads '{name}', held constant around the point: its slope is lost"));
        }
        let i = match self.attributes.iter().position(|a| a == name) {
            Some(i) => i,
            None => {
                self.attributes.push(name.into());
                self.attributes.len() - 1
            }
        };
        if i >= self.max_attr {
            return Err(format!("more than {} attributes in one material ({:?})", self.max_attr, self.attributes));
        }
        Ok(self.op_ctx(&format!("zn_attr{i}"), vec![], Ty::C, true))
    }

    /// How large one pixel is in this coordinate, as a multiple of ZnCtx's footprint. None: cannot be told, unfiltered.
    fn footprint(&self, id: &str, sock: &str) -> Option<(&'static str, f32)> {
        let &(from, fs, ..) = self.links.get(&(id, sock))?;
        let max3 = |v: &Value| constant(v).map(|c| c.0[..3].iter().fold(0f32, |a, b| a.max(b.abs())));
        match (self.kind(from), fs) {
            ("ShaderNodeTexCoord", "Object") => Some(("zn_footprint_object", 1.0)),
            ("ShaderNodeNewGeometry", "Position") => Some(("zn_footprint_world", 1.0)),
            ("ShaderNodeMapping", _) if !self.links.contains_key(&(from, "Scale")) => {
                let (n, k) = self.footprint(from, "Vector")?;
                Some((n, k * max3(&self.nodes[from]["in"]["Scale"])?))
            }
            ("ShaderNodeVectorMath", _) if self.nodes[from]["props"]["operation"] == "MULTIPLY" && !self.links.contains_key(&(from, "Vector_001")) => {
                let (n, k) = self.footprint(from, "Vector")?;
                Some((n, k * max3(&self.nodes[from]["in"]["Vector_001"])?))
            }
            _ => None,
        }
    }

    /// An input as a program of its own, to be evaluated at places beside this one -> its number in `Prog::subs`.
    fn sub_program(&mut self, id: &str, sock: &str, ty: Ty) -> Res<usize> {
        let (prog, memo) = (std::mem::take(&mut self.prog), std::mem::take(&mut self.memo));
        let r = self.input(id, sock, ty);
        let mut sub = std::mem::replace(&mut self.prog, prog);
        self.memo = memo;
        sub.out = vec![r?];
        Ok(match self.prog.subs.iter().position(|s| *s == sub) {
            Some(i) if ty == Ty::V => i,
            _ => {
                self.prog.subs.push(sub);
                self.prog.subs.len() - 1
            }
        })
    }

    /// Whether an input is a straight (affine) function of the place on a triangle: one step along the footprint tells its change exactly.
    fn straight(&self, id: &str, sock: &str) -> bool {
        let Some(&(from, fs, ..)) = self.links.get(&(id, sock)) else { return self.nodes[id]["in"][sock]["implicit"].is_null() };
        let p = &self.nodes[from]["props"];
        let fixed = |x: &str| !self.links.contains_key(&(from, x));
        let line = |x: &str| self.straight(from, x);
        match (self.kind(from), fs) {
            ("ShaderNodeValue" | "ShaderNodeRGB" | "ShaderNodeUVMap", _) | ("ShaderNodeTexCoord", "Object") | ("ShaderNodeNewGeometry", "Position") => true,
            ("ShaderNodeAttribute", o) => o != "Fac",
            ("ShaderNodeMapping", _) => fixed("Location") && fixed("Rotation") && fixed("Scale") && line("Vector"),
            ("ShaderNodeSeparateXYZ", _) => line("Vector"),
            ("ShaderNodeCombineXYZ", _) => line("X") && line("Y") && line("Z"),
            ("ShaderNodeVectorMath", _) => match p["operation"].as_str() {
                Some("ADD" | "SUBTRACT") => line("Vector") && line("Vector_001"),
                Some("MULTIPLY") => fixed("Vector_001") && line("Vector") || fixed("Vector") && line("Vector_001"),
                Some("DIVIDE") => fixed("Vector_001") && line("Vector"),
                Some("SCALE") => fixed("Scale") && line("Vector"),
                _ => false,
            },
            ("ShaderNodeMath", _) if p["use_clamp"] == false => match p["operation"].as_str() {
                Some("ADD" | "SUBTRACT") => line("Value") && line("Value_001"),
                Some("MULTIPLY") => fixed("Value_001") && line("Value") || fixed("Value") && line("Value_001"),
                Some("DIVIDE") => fixed("Value_001") && line("Value"),
                Some("MULTIPLY_ADD") => (fixed("Value_001") && line("Value") || fixed("Value") && line("Value_001")) && line("Value_002"),
                _ => false,
            },
            _ => false,
        }
    }

    fn value(&mut self, id: &str, sock: &str) -> Res<Arg> {
        let k = (id.to_string(), sock.to_string());
        if let Some(a) = self.memo.get(&k) {
            return Ok(a.clone());
        }
        let a = self.enter(id, |s| s.eval(id, sock))?;
        self.memo.insert(k, a.clone());
        Ok(a)
    }

    fn eval(&mut self, id: &str, sock: &str) -> Res<Arg> {
        use Ty::*;
        let no = |s: &Self| s.err(id, format!("output '{sock}' is not implemented"));
        let any: &[Value] = &[];
        let yes = [Value::Bool(true)];
        let nope = [Value::Bool(false)];
        let s = |x: &str| [Value::String(x.into())];
        match self.kind(id) {
            "ShaderNodeValue" => {
                self.expect(id, &[("value", any)])?;
                let Some((v, F)) = constant(&self.nodes[id]["props"]["value"]) else { return self.err(id, "no value") };
                let key = format!("{id}/props/value");
                let key = self.animated.contains(&key).then_some(key);
                Ok(Arg::Const { v, ty: F, key })
            }
            "ShaderNodeRGB" => {
                self.expect(id, &[("value", any)])?;
                let Some((v, C)) = constant(&self.nodes[id]["props"]["value"]) else { return self.err(id, "no colour") };
                let key = format!("{id}/props/value");
                let key = self.animated.contains(&key).then_some(key);
                Ok(Arg::Const { v, ty: C, key })
            }
            "ShaderNodeMath" => {
                self.expect(id, &[("operation", any), ("use_clamp", any)])?;
                let op = self.prop(id, "operation")?;
                let Some(&(_, name, n)) = MATH.iter().find(|m| m.0 == op) else { return self.err(id, format!("operation {op} is not implemented")) };
                let args = ["Value", "Value_001", "Value_002"][..n].iter().map(|x| self.input(id, x, F)).collect::<Res<Vec<_>>>()?;
                let r = self.op(name, args, F);
                Ok(if self.flag(id, "use_clamp")? { self.op("zn_clamp01", vec![r], F) } else { r })
            }
            "ShaderNodeVectorMath" => {
                self.expect(id, &[("operation", any)])?;
                let op = self.prop(id, "operation")?;
                let a = self.input(id, "Vector", V)?;
                if op == "SCALE" {
                    let b = self.input(id, "Scale", F)?;
                    return Ok(self.op("zn_vscale", vec![a, b], V));
                }
                let Some(&(_, name, two)) = VMATH.iter().find(|m| m.0 == op) else { return self.err(id, format!("operation {op} is not implemented")) };
                let mut args = vec![a];
                if two {
                    args.push(self.input(id, "Vector_001", V)?);
                }
                let ret = if ["DOT_PRODUCT", "DISTANCE", "LENGTH"].contains(&op) { F } else { V };
                if (ret == F) != (sock == "Value") {
                    return no(self);
                }
                Ok(self.op(name, args, ret))
            }
            "ShaderNodeMix" => {
                self.expect(id, &[("data_type", any), ("factor_mode", &s("UNIFORM")), ("blend_type", any), ("clamp_factor", any), ("clamp_result", any)])?;
                let mut t = self.input(id, "Factor_Float", F)?;
                if self.flag(id, "clamp_factor")? {
                    t = self.op("zn_clamp01", vec![t], F);
                }
                match self.prop(id, "data_type")? {
                    "FLOAT" => {
                        let (a, b) = (self.input(id, "A_Float", F)?, self.input(id, "B_Float", F)?);
                        Ok(self.op("zn_mix_float", vec![t, a, b], F))
                    }
                    "VECTOR" => {
                        let (a, b) = (self.input(id, "A_Vector", V)?, self.input(id, "B_Vector", V)?);
                        Ok(self.op("zn_mix_vector", vec![t, a, b], V))
                    }
                    "RGBA" => {
                        let bt = self.prop(id, "blend_type")?;
                        let Some(&(_, name)) = BLEND.iter().find(|m| m.0 == bt) else { return self.err(id, format!("blend type {bt} is not implemented")) };
                        let (a, b) = (self.input(id, "A_Color", C)?, self.input(id, "B_Color", C)?);
                        let r = self.op(name, vec![t, a, b], C);
                        Ok(if self.flag(id, "clamp_result")? { self.op("zn_clamp01c", vec![r], C) } else { r })
                    }
                    d => self.err(id, format!("data type {d} is not implemented")),
                }
            }
            "ShaderNodeMapRange" => {
                self.expect(id, &[("data_type", &s("FLOAT")), ("interpolation_type", &s("LINEAR")), ("clamp", any)])?;
                let args = ["Value", "From Min", "From Max", "To Min", "To Max"].iter().map(|x| self.input(id, x, F)).collect::<Res<Vec<_>>>()?;
                Ok(self.op(if self.flag(id, "clamp")? { "zn_maprange_clamp" } else { "zn_maprange" }, args, F))
            }
            "ShaderNodeClamp" => {
                self.expect(id, &[("clamp_type", any)])?;
                let args = ["Value", "Min", "Max"].iter().map(|x| self.input(id, x, F)).collect::<Res<Vec<_>>>()?;
                match self.prop(id, "clamp_type")? {
                    "MINMAX" => Ok(self.op("zn_clamp", args, F)),
                    "RANGE" => Ok(self.op("zn_clamp_range", args, F)),
                    t => self.err(id, format!("clamp type {t} is not implemented")),
                }
            }
            "ShaderNodeSeparateXYZ" => {
                self.expect(id, &[])?;
                let a = self.input(id, "Vector", V)?;
                match sock {
                    "X" => Ok(self.op("zn_x", vec![a], F)),
                    "Y" => Ok(self.op("zn_y", vec![a], F)),
                    "Z" => Ok(self.op("zn_z", vec![a], F)),
                    _ => no(self),
                }
            }
            "ShaderNodeCombineXYZ" => {
                self.expect(id, &[])?;
                let args = ["X", "Y", "Z"].iter().map(|x| self.input(id, x, F)).collect::<Res<Vec<_>>>()?;
                Ok(self.op("zn_xyz", args, V))
            }
            "ShaderNodeHueSaturation" => {
                self.expect(id, &[])?;
                let mut args = ["Hue", "Saturation", "Value", "Fac"].iter().map(|x| self.input(id, x, F)).collect::<Res<Vec<_>>>()?;
                args.push(self.input(id, "Color", C)?);
                Ok(self.op("zn_hsv", args, C))
            }
            "ShaderNodeMapping" => {
                self.expect(id, &[("vector_type", &s("POINT"))])?;
                let args = ["Vector", "Location", "Rotation", "Scale"].iter().map(|x| self.input(id, x, V)).collect::<Res<Vec<_>>>()?;
                Ok(self.op("zn_mapping_point", args, V))
            }
            "ShaderNodeTexNoise" => {
                self.expect(id, &[("noise_dimensions", &s("3D")), ("noise_type", &s("FBM")), ("normalize", &yes)])?;
                self.neutral(id, "Distortion", 0.0)?;
                if sock != "Fac" {
                    return no(self);
                }
                let mut args = vec![self.input(id, "Vector", V)?];
                for x in ["Scale", "Detail", "Roughness", "Lacunarity"] {
                    args.push(self.input(id, x, F)?);
                }
                args.push(match self.footprint(id, "Vector") {
                    Some((name, k)) => {
                        let p = self.op_ctx(name, vec![], F, true);
                        self.op("zn_mul", vec![p, f(k)], F)
                    }
                    None => {
                        self.notes.push(format!("{id}: the pixel's size in the noise's coordinate is not known, so it is not filtered"));
                        f(0.0)
                    }
                });
                Ok(self.op("zn_noise", args, F))
            }
            "ShaderNodeTexVoronoi" => {
                self.expect(id, &[("voronoi_dimensions", &s("3D")), ("feature", &s("F1")), ("distance", &s("EUCLIDEAN")), ("normalize", &nope)])?;
                self.neutral(id, "Detail", 0.0)?;
                let v = self.input(id, "Vector", V)?;
                let args = vec![v, self.input(id, "Scale", F)?, self.input(id, "Randomness", F)?];
                let r = self.op("zn_voronoi_f1", args, C); // distance, then the cell's colour
                match sock {
                    "Distance" => Ok(self.op("zn_voronoi_distance", vec![r], F)),
                    "Color" => Ok(self.op("zn_voronoi_color", vec![r], C)),
                    _ => no(self),
                }
            }
            "ShaderNodeTexWhiteNoise" => {
                self.expect(id, &[("noise_dimensions", &s("3D"))])?;
                let v = self.input(id, "Vector", V)?;
                match sock {
                    "Value" => Ok(self.op("zn_white_value", vec![v], F)),
                    "Color" => { let c = self.op("zn_white_color", vec![v], V); Ok(self.op("zn_v2c", vec![c], C)) },
                    _ => no(self),
                }
            }
            "ShaderNodeTexCoord" => {
                self.expect(id, &[("object", &[Value::Null]), ("from_instancer", &nope)])?;
                match sock {
                    "Object" => Ok(self.op_ctx("zn_object", vec![], V, true)),
                    _ => no(self),
                }
            }
            "ShaderNodeNewGeometry" => {
                self.expect(id, &[])?;
                match sock {
                    "Position" => Ok(self.op_ctx("zn_position", vec![], V, true)),
                    "Normal" => Ok(self.op_ctx("zn_normal", vec![], V, true)),
                    "True Normal" => Ok(self.op_ctx("zn_true_normal", vec![], V, true)),
                    "Incoming" => Ok(self.op_ctx("zn_incoming", vec![], V, true)),
                    "Backfacing" => Ok(self.op_ctx("zn_backfacing", vec![], F, true)),
                    _ => no(self),
                }
            }
            "ShaderNodeCameraData" => {
                self.expect(id, &[])?;
                match sock {
                    "View Distance" => Ok(self.op_ctx("zn_view_distance", vec![], F, true)),
                    _ => no(self),
                }
            }
            "ShaderNodeAttribute" => {
                self.expect(id, &[("attribute_type", &s("GEOMETRY")), ("attribute_name", any)])?;
                let a = self.attribute(self.prop(id, "attribute_name")?)?;
                match sock {
                    "Fac" => Ok(self.op("zn_attr_fac", vec![a], F)),
                    "Vector" => Ok(self.op("zn_c2v", vec![a], V)),
                    "Color" => Ok(a),
                    _ => no(self),
                }
            }
            "ShaderNodeUVMap" => {
                self.expect(id, &[("uv_map", any), ("from_instancer", &nope)])?;
                let a = self.attribute(&format!("uv:{}", self.prop(id, "uv_map")?))?;
                Ok(self.op("zn_c2v", vec![a], V))
            }
            "ShaderNodeLayerWeight" => {
                self.expect(id, &[])?;
                let args = vec![self.input(id, "Blend", F)?, self.input(id, "Normal", V)?];
                match sock {
                    "Fresnel" => Ok(self.op_ctx("zn_layer_fresnel", args, F, true)),
                    "Facing" => Ok(self.op_ctx("zn_layer_facing", args, F, true)),
                    _ => no(self),
                }
            }
            "ShaderNodeBump" => {
                self.expect(id, &[("invert", any)])?;
                if self.in_height {
                    return self.err(id, "a bump inside another bump's height is not implemented");
                }
                // Blender's filter width is the step of its own derivative; ours is the footprint, so only the default passes
                if !self.nodes[id]["in"]["Filter Width"].is_null() || self.links.contains_key(&(id, "Filter Width")) {
                    match constant(&self.nodes[id]["in"]["Filter Width"]) {
                        Some((v, F)) if (v[0] - 0.1).abs() < 1e-6 && !self.links.contains_key(&(id, "Filter Width")) => {}
                        _ => return self.err(id, "Filter Width other than the default 0.1 is not implemented"),
                    }
                }
                let strength = self.input(id, "Strength", F)?;
                let mut dist = self.input(id, "Distance", F)?;
                if self.flag(id, "invert")? {
                    dist = self.op("zn_mul", vec![dist, f(-1.0)], F);
                }
                let n = self.input(id, "Normal", V)?;
                // the height is its own program: it is evaluated at four points around this one
                self.in_height = true;
                let h = self.sub_program(id, "Height", F);
                self.in_height = false;
                let sub = Some(h?);
                Ok(self.push(Instr { f: "zn_bump".into(), args: vec![strength, dist, n], ret: V, ctx: true, sub }))
            }
            "ShaderNodeTexImage" => {
                let (repeat, pictures) = (["REPEAT", "EXTEND", "CLIP", "MIRROR"], ["Linear", "Closest"]);
                self.expect(id, &[("image", any), ("projection", any), ("projection_blend", any), ("extension", any), ("interpolation", any)])?;
                let p = &self.nodes[id]["props"];
                let Some(k) = p["image"].as_u64().or(p["image"]["ref"].as_u64()).filter(|k| (*k as usize) < self.images) else {
                    return self.err(id, format!("image {} of the scene's {}", p["image"], self.images));
                };
                let ext = self.prop(id, "extension")?;
                let Some(ext) = repeat.iter().position(|x| *x == ext) else { return self.err(id, format!("extension {ext} is not implemented")) };
                let smooth = p["interpolation"].as_str().unwrap_or("Linear");
                let Some(near) = pictures.iter().position(|x| *x == smooth) else { return self.err(id, format!("interpolation {smooth} is not implemented")) };
                let v = self.input(id, "Vector", V)?;
                // in a bump's height the four places lie half a pixel to either side already: each averages over half as much
                // A normal map's as wide as one of 16 samples is: the light on a groove is no straight function of its normal, so the pixel's samples have to be lit
                // one by one and averaged after (averaged before, grooves a pixel wide went flat, and a roof seen from the street too light)
                let size = f(if self.in_height { 0.5 } else if self.in_normal { 0.25 } else { 1.0 });
                let line = self.straight(id, "Vector");
                let sub = Some(self.sub_program(id, "Vector", V)?);
                let step = |s: &mut Self, w: &str| s.push(Instr { f: format!("{w}{}", if line { "" } else { "_bent" }), args: vec![v.clone(), size.clone()], ret: V, ctx: true, sub });
                let (a, b) = (step(self, "zn_axis1"), step(self, "zn_axis2"));
                let k = f(k as f32);
                let r = match self.prop(id, "projection")? {
                    "FLAT" => self.op_ctx(&format!("zn_image<{ext}, {}>", near == 1), vec![k, v, a, b], C, true),
                    "BOX" => {
                        let blend = f(p["projection_blend"].as_f64().unwrap_or(0.0).clamp(0.0, 1.0) as f32);
                        self.op_ctx(&format!("zn_image_box<{ext}, {}>", near == 1), vec![k, blend, v, a, b], C, true)
                    }
                    t => return self.err(id, format!("projection {t} is not implemented")),
                };
                match sock {
                    "Color" => Ok(r),
                    "Alpha" => Ok(self.op("zn_alpha", vec![r], F)),
                    _ => no(self),
                }
            }
            "ShaderNodeNormalMap" => {
                self.expect(id, &[("space", &s("TANGENT")), ("uv_map", any)])?;
                let strength = self.input(id, "Strength", F)?;
                // (a picture that is a colour as well is read for both)
                let (memo, was) = (std::mem::take(&mut self.memo), std::mem::replace(&mut self.in_normal, true));
                let color = self.input(id, "Color", C);
                (self.memo, self.in_normal) = (memo, was);
                let args = vec![strength, color?, self.attribute(&format!("tan:{}", self.prop(id, "uv_map")?))?];
                Ok(self.op_ctx("zn_normal_map", args, V, true))
            }
            t => self.err(id, format!("node type {t} is not implemented (as a value)")),
        }
    }

    /// Walks the closures: `w` is the weight of this branch.
    fn shader(&mut self, id: &str, w: Arg, out: &mut Closures) -> Res<()> {
        self.enter(id, |s| s.shader_at(id, w, out))
    }

    fn shader_at(&mut self, id: &str, w: Arg, out: &mut Closures) -> Res<()> {
        use Ty::*;
        if w.fixed().is_some_and(|x| x[0] == 0.0) {
            return Ok(());
        }
        let next = |s: &Self, sock: &str| s.links.get(&(id, sock)).map(|l| l.0.to_string());
        match self.kind(id) {
            "ShaderNodeMixShader" => {
                self.expect(id, &[])?;
                let t = self.input(id, "Fac", F)?;
                let t = self.op("zn_clamp01", vec![t], F);
                let u = self.op("zn_sub", vec![f(1.0), t.clone()], F);
                for (sock, k) in [("Shader", u), ("Shader_001", t)] {
                    if let Some(n) = next(self, sock) {
                        let wk = self.op("zn_mul", vec![w.clone(), k], F);
                        self.shader(&n, wk, out)?;
                    }
                }
                Ok(())
            }
            "ShaderNodeAddShader" => {
                self.expect(id, &[])?;
                for sock in ["Shader", "Shader_001"] {
                    if let Some(n) = next(self, sock) {
                        self.shader(&n, w.clone(), out)?;
                    }
                }
                Ok(())
            }
            "ShaderNodeEmission" => {
                self.expect(id, &[])?;
                let (c, s) = (self.input(id, "Color", V)?, self.input(id, "Strength", F)?);
                let k = self.op("zn_mul", vec![w, s], F);
                out.emission.push((k, c));
                Ok(())
            }
            "ShaderNodeBsdfTransparent" => {
                self.expect(id, &[])?;
                let c = self.input(id, "Color", V)?;
                out.behind.push((w, c));
                Ok(())
            }
            "ShaderNodeBsdfDiffuse" => {
                self.expect(id, &[])?;
                self.neutral(id, "Roughness", 0.0)?;
                if self.links.contains_key(&(id, "Normal")) {
                    return self.err(id, "a normal of its own is not implemented");
                }
                let c = self.input(id, "Color", V)?;
                out.diffuse.push((w, c));
                Ok(())
            }
            "ShaderNodeBsdfAnisotropic" => {
                self.expect(id, &[("distribution", &["GGX", "MULTI_GGX"].map(|x| Value::String(x.into())))])?;
                self.neutral(id, "Anisotropy", 0.0)?;
                if self.links.contains_key(&(id, "Normal")) {
                    return self.err(id, "a normal of its own is not implemented");
                }
                if out.glossy.is_some() {
                    return self.err(id, "a second glossy closure in one material is not implemented");
                }
                let (c, r) = (self.input(id, "Color", V)?, self.input(id, "Roughness", F)?);
                out.glossy = Some((w, c, r));
                Ok(())
            }
            "ShaderNodeBsdfPrincipled" => {
                self.expect(id, &[("distribution", &["GGX", "MULTI_GGX"].map(|x| Value::String(x.into()))), ("subsurface_method", &[]), ("glass", &["GLASS", "REFRACTION"].map(|x| Value::String(x.into()))), ("absorption", &[])])?;
                let pr = &self.nodes[id]["props"];
                self.glass = match pr["glass"].as_str() { Some("GLASS") => 1, Some("REFRACTION") => 2, _ => 0 };
                self.absorb = std::array::from_fn(|k| pr["absorption"][k].as_f64().unwrap_or(0.0).max(0.0) as f32);
                let vals = self.nodes[id]["in"].as_object().into_iter().flatten().map(|(k, _)| &k[..]);
                for k in vals.chain(self.links.keys().filter(|k| k.0 == id).map(|k| k.1)) {
                    // (the idle ones are unused while the weight they belong to is 0)
                    if ![PRINCIPLED_IDLE, PRINCIPLED_ZERO, PRINCIPLED_USED].iter().any(|l| l.contains(&k)) {
                        return self.err(id, format!("input '{k}' is unknown"));
                    }
                }
                for k in PRINCIPLED_ZERO {
                    self.neutral(id, k, 0.0)?;
                }
                self.neutral(id, "Specular Tint", 1.0)?;
                if out.principled.is_some() {
                    return self.err(id, "a second Principled closure in one material is not implemented");
                }
                let a = self.input(id, "Alpha", F)?;
                let a = self.op("zn_clamp01", vec![a], F);
                let hole = self.op("zn_sub", vec![f(1.0), a.clone()], F);
                let hole = self.op("zn_mul", vec![w.clone(), hole], F);
                if hole.fixed().is_none_or(|x| x[0] != 0.0) {
                    out.behind.push((hole, Arg::Const { v: [1.0; 4], ty: V, key: None }));
                }
                let w = self.op("zn_mul", vec![w, a], F);
                let s = self.input(id, "Emission Strength", F)?;
                if s.fixed().is_none_or(|x| x[0] != 0.0) {
                    let (c, k) = (self.input(id, "Emission Color", V)?, self.op("zn_mul", vec![w.clone(), s], F));
                    out.emission.push((k, c));
                }
                let mut p = vec![self.input(id, "Base Color", V)?];
                for x in ["Metallic", "Roughness", "IOR", "Specular IOR Level", "Transmission Weight"] {
                    p.push(self.input(id, x, F)?);
                }
                p.push(self.input(id, "Normal", V)?);
                out.principled = Some((w, p));
                Ok(())
            }
            t => self.err(id, format!("node type {t} is not implemented (as a shader)")),
        }
    }

    fn sum(&mut self, list: Vec<(Arg, Arg)>) -> Arg {
        let zero = Arg::Const { v: [0.0, 0.0, 0.0, 1.0], ty: Ty::V, key: None };
        let mut acc = zero.clone();
        for (w, c) in list {
            let x = self.op("zn_vscale", vec![c, w], Ty::V);
            acc = if acc == zero { x } else { self.op("zn_vadd", vec![acc, x], Ty::V) };
        }
        acc
    }

    pub(super) fn run(&mut self, g: &'a Value) -> Res<(bool, u32)> {
        let out = g["out"].as_object().ok_or("no outputs")?;
        if let Some(k) = out.keys().find(|k| *k != "surface" && !out[*k].is_null()) {
            return Err(format!("the output '{k}' is not implemented"));
        }
        let mut c = Closures::default();
        match out["surface"][0].as_str() {
            Some(id) if self.nodes.contains_key(id) => self.shader(id, f(1.0), &mut c)?,
            _ => return Err("no surface output".into()),
        }
        let n = self.op_ctx("zn_normal", vec![], Ty::V, true);
        let zero = Arg::Const { v: [0.0, 0.0, 0.0, 1.0], ty: Ty::V, key: None };
        let transparent = !c.behind.is_empty();
        let lobe = match (c.principled.is_some(), !c.diffuse.is_empty(), c.glossy.is_some()) {
            (_, false, false) => 0,
            (false, true, false) => 1,
            (false, false, true) => 2,
            _ => return Err("more than one of Principled, Diffuse and Glossy in one material is not implemented".into()),
        };
        let (w, p) = c.principled.unwrap_or_else(|| (f(0.0), vec![zero.clone(), f(0.0), f(1.0), f(1.5), f(0.0), f(0.0), n.clone()]));
        let [base, metallic, rough, ior, spec, transmission, np]: [Arg; 7] = p.try_into().unwrap();
        let (gw, gc, gr) = c.glossy.unwrap_or((f(0.0), zero, f(1.0)));
        let glossy = self.sum(vec![(gw, gc)]);
        let (diffuse, emission, behind) = (self.sum(c.diffuse), self.sum(c.emission), self.sum(c.behind));
        self.prog.out = vec![base, w, metallic, rough, ior, spec, transmission, np, diffuse, glossy, gr, emission, behind, n];
        self.prog.prune();
        if self.prog.constants().iter().any(|a| matches!(a, Arg::Const { v, .. } if !v.iter().all(|x| x.is_finite()))) {
            return Err("a constant is not finite".into());
        }
        Ok((transparent, lobe))
    }
}
