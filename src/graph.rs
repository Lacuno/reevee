//! Material graphs (format g1, docs/SCENE_FORMAT.md) turned into Metal functions.
//!
//! `compile` lowers every graph to a list of pure operations (dead nodes dropped, equal ones shared, constants folded),
//! groups materials whose lists have the same shape and writes one Metal function per shape. Constants that agree inside
//! a group become literals; the rest, and every value a track changes per frame, live in the parameter buffer.
//! Every operation is a function `zn_*` of shaders/nodes.metal. Anything not known is an error that names the material,
//! the node and the setting; nothing is replaced by a default.
#![allow(dead_code)]
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

/// The node functions; the generated source follows it in one Metal library.
pub const NODES_METAL: &str = include_str!("../shaders/nodes.metal");
/// `ZnCtx.attr` holds this many attributes (nodes.metal, ZN_MAX_ATTR).
pub const MAX_ATTR: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Ty {
    F,
    V,
    C,
}

impl Ty {
    fn metal(self) -> &'static str {
        ["float", "float3", "float4"][self as usize]
    }
    fn parse(s: &str) -> Result<Ty, String> {
        match s {
            "VALUE" => Ok(Ty::F),
            "VECTOR" => Ok(Ty::V),
            "RGBA" => Ok(Ty::C),
            _ => Err(format!("a link of type {s} is not supported")),
        }
    }
}

/// An operand: the result of an earlier operation, or a constant. `key` names a value that a track changes.
#[derive(Clone, PartialEq, Debug)]
pub enum Arg {
    Reg(usize, Ty),
    Const { v: [f32; 4], ty: Ty, key: Option<String> },
}

impl Arg {
    pub fn ty(&self) -> Ty {
        match self {
            Arg::Reg(_, t) => *t,
            Arg::Const { ty, .. } => *ty,
        }
    }
    fn fixed(&self) -> Option<[f32; 4]> {
        match self {
            Arg::Const { v, key: None, .. } => Some(*v),
            _ => None,
        }
    }
}

fn f(x: f32) -> Arg {
    Arg::Const { v: [x, x, x, 1.0], ty: Ty::F, key: None }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Instr {
    pub f: String,
    pub args: Vec<Arg>,
    pub ret: Ty,
    /// takes the shading point as its first argument
    pub ctx: bool,
    /// a bump: its height program in `Prog::subs`; the axis steps of a picture: its coordinate's program
    pub sub: Option<usize>,
}

/// One graph as straight-line code. `out` are the fields of ZnSurface, in the order of FIELDS.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Prog {
    pub code: Vec<Instr>,
    pub out: Vec<Arg>,
    pub subs: Vec<Prog>,
}

pub const FIELDS: [(&str, Ty); 14] = [
    ("base", Ty::V),
    ("bsdf", Ty::F),
    ("metallic", Ty::F),
    ("rough", Ty::F),
    ("ior", Ty::F),
    ("spec", Ty::F),
    ("transmission", Ty::F),
    ("N", Ty::V),
    ("diffuse", Ty::V),
    ("glossy", Ty::V),
    ("glossy_rough", Ty::F),
    ("emission", Ty::V),
    ("behind", Ty::V),
    ("Nd", Ty::V),
];

pub struct Input<'a> {
    pub name: &'a str,
    pub graph: &'a Value,
    /// how many pictures the scene has (an Image Texture's `image` is one's number)
    pub images: usize,
    /// the keys of every `graph_set` this material gets in tracks.json ("n7/props/value", "n3/in/Fac")
    pub animated: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Material {
    pub name: String,
    /// the case of `zn_material` that evaluates it
    pub func: u32,
    /// its first entry in the parameter buffer
    pub param_offset: u32,
    /// what `ZnCtx.attr[i]` must hold: a mesh attribute, or "uv:<map>" (uv0 where it is the mesh's uv0_name)
    pub attributes: Vec<String>,
    /// a track's key -> its entries in the parameter buffer
    pub slots: BTreeMap<String, Vec<u32>>,
    /// light passes through (`behind` can be above 0)
    pub transparent: bool,
    /// its surface may let the view through, like glass (a transmission above 0)
    pub clear: bool,
    /// 0 Principled, 1 a Glass node, 2 a Refraction node; and what a metre of the glass takes away (1/m)
    pub glass: u32,
    pub absorb: [f32; 3],
    /// the normal comes from a bump
    pub bump: bool,
    /// how many entries it has in the parameter buffer
    pub param_count: u32,
    /// nothing but `behind` = 1: rays need not stop here
    pub invisible: bool,
    /// the same at every point once the haze's view distance is 0 (no coordinate, attribute, noise or angle is read)
    pub uniform: bool,
    /// its lit closure: 0 Principled (or none), 1 Diffuse, 2 Glossy
    pub lobe: u32,
    /// the declared keys that change nothing (their node or input is not used)
    pub idle: Vec<String>,
    pub notes: Vec<String>,
}

pub struct Compiled {
    /// Metal source: append it to NODES_METAL
    pub source: String,
    /// `#define` lines to put in front of NODES_METAL (empty for a scene without pictures)
    pub defines: &'static str,
    pub materials: Vec<Material>,
    pub params: Vec<[f32; 4]>,
    /// Which of them the light passes never see (see `Prog::only_bumps`)
    pub only_bump: Vec<bool>,
    pub progs: Vec<Prog>,
    pub funcs: usize,
}

impl Compiled {
    /// What material `m` roughly throws back (colour, weight, metallic) and sends out, with these parameters: for the choice of what gets rays of its own, never for the picture.
    /// Whatever stands on a picture, a noise or an angle counts as a half.
    pub fn look(&self, m: usize, params: &[[f32; 4]]) -> ([f32; 3], f32, f32, [f32; 3]) {
        let (p, mt) = (&self.progs[m], &self.materials[m]);
        let mut regs: Vec<[f32; 4]> = Vec::with_capacity(p.code.len());
        let value = |a: &Arg, regs: &[[f32; 4]]| match a {
            Arg::Reg(i, _) => regs[*i],
            Arg::Const { v, key, .. } => key.as_ref().and_then(|k| mt.slots.get(k)).map_or(*v, |s| params[s[0] as usize]),
        };
        for c in &p.code {
            let args: Vec<Arg> = c.args.iter().map(|a| Arg::Const { v: value(a, &regs), ty: a.ty(), key: None }).collect();
            let known = if c.ctx || c.sub.is_some() { None } else { simplify(&c.f, &args, c.ret).and_then(|a| a.fixed()) };
            regs.push(known.unwrap_or([0.5, 0.5, 0.5, 1.0]));
        }
        let v = |k: usize| value(&p.out[k], &regs);
        let rgb = |k: usize| { let x = v(k); [x[0].max(0.0), x[1].max(0.0), x[2].max(0.0)] };
        match mt.lobe {
            1 => (rgb(8), 1.0, 0.0, rgb(11)),
            2 => (rgb(9), 1.0, 1.0, rgb(11)),
            _ => (rgb(0), v(1)[0], v(2)[0], rgb(11)),
        }
    }

    /// Whether light gets through in any frame: a hole, a part of it faded, or glass.
    pub fn lets_through(&self, m: usize) -> bool {
        self.materials[m].transparent || self.progs[m].out[6].fixed().is_none_or(|v| v[0] > 0.0)
    }

    /// Whether the material's track changes nothing but how strongly (and in what colour) it shines, in proportion to the values.
    pub fn only_shines(&self, m: usize) -> bool {
        let p = &self.progs[m];
        if p.subs.iter().any(|s| s.constants().iter().any(|a| matches!(a, Arg::Const { key: Some(_), .. }))) {
            return false;
        }
        let mut moves: Vec<bool> = Vec::with_capacity(p.code.len());
        let of = |a: &Arg, moves: &[bool]| match a { Arg::Reg(i, _) => moves[*i], Arg::Const { key, .. } => key.is_some() };
        for c in &p.code {
            let mv = c.args.iter().any(|a| of(a, &moves));
            if mv && !["zn_mul", "zn_vmul", "zn_vscale", "zn_add", "zn_vadd", "zn_sub", "zn_f2v", "zn_f2c", "zn_c2v", "zn_v2c"].contains(&&c.f[..]) {
                return false;
            }
            moves.push(mv);
        }
        of(&p.out[11], &moves) && p.out.iter().enumerate().all(|(k, a)| k == 11 || !of(a, &moves))
    }

    /// One entry of a frame's `graph_set`: the parameters it changes and their value.
    pub fn resolve(&self, material: usize, key: &str, value: &Value) -> Result<Vec<(usize, [f32; 4])>, String> {
        let m = self.materials.get(material).ok_or(format!("graph_set names material {material} of {}", self.materials.len()))?;
        if m.idle.iter().any(|k| k == key) {
            return Ok(vec![]);
        }
        let slots = m.slots.get(key).ok_or(format!("{}: {key} was not declared as animated", m.name))?;
        let v = constant(value).ok_or(format!("{}: {key}: not a number or colour", m.name))?.0;
        Ok(slots.iter().map(|s| (*s as usize, v)).collect())
    }

    /// The same, applied to `params`; the caller uploads them again.
    pub fn set(&mut self, material: usize, key: &str, value: &Value) -> Result<(), String> {
        for (s, v) in self.resolve(material, key, value)? {
            self.params[s] = v;
        }
        Ok(())
    }
}

fn constant(v: &Value) -> Option<([f32; 4], Ty)> {
    if let Some(b) = v.as_bool() {
        return Some(([b as u8 as f32; 4], Ty::F));
    }
    if let Some(x) = v.as_f64() {
        let x = x as f32;
        return Some(([x, x, x, 1.0], Ty::F));
    }
    let a: Vec<f32> = v.as_array()?.iter().map(|x| x.as_f64().map(|x| x as f32)).collect::<Option<_>>()?;
    match a[..] {
        [x, y, z] => Some(([x, y, z, 1.0], Ty::V)),
        [x, y, z, w] => Some(([x, y, z, w], Ty::C)),
        _ => None,
    }
}

struct Lower<'a> {
    max_attr: usize,
    images: usize,
    /// the shader knows how attributes and pictures change over the surface (ZN_IMAGES)
    slopes: bool,
    nodes: HashMap<&'a str, &'a Value>,
    links: HashMap<(&'a str, &'a str), (&'a str, &'a str, &'a str, &'a str)>,
    animated: &'a [String],
    attributes: Vec<String>,
    notes: Vec<String>,
    glass: u32,
    absorb: [f32; 3],
    prog: Prog,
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

type Res<T> = Result<T, String>;

impl<'a> Lower<'a> {
    fn new(g: &'a Value, animated: &'a [String], max_attr: usize, images: usize, slopes: bool) -> Res<Lower<'a>> {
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

    fn run(&mut self, g: &'a Value) -> Res<(bool, u32)> {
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

impl Prog {
    /// Drops operations nothing reads (folding leaves some behind).
    fn prune(&mut self) {
        for s in &mut self.subs {
            s.prune();
        }
        let mut live = vec![false; self.code.len()];
        let mark = |a: &Arg, live: &mut Vec<bool>| {
            if let Arg::Reg(i, _) = a {
                live[*i] = true
            }
        };
        self.out.iter().for_each(|a| mark(a, &mut live));
        for i in (0..self.code.len()).rev() {
            if live[i] {
                self.code[i].args.iter().for_each(|a| mark(a, &mut live));
            }
        }
        let mut to = vec![0; live.len()];
        let mut n = 0;
        for i in 0..live.len() {
            to[i] = n;
            n += live[i] as usize;
        }
        let mut k = 0;
        self.code.retain(|_| {
            k += 1;
            live[k - 1]
        });
        for a in self.code.iter_mut().flat_map(|c| c.args.iter_mut()).chain(self.out.iter_mut()) {
            if let Arg::Reg(i, _) = a {
                *i = to[*i];
            }
        }
        // the programs of bumps and pictures that are gone
        let mut used: Vec<usize> = vec![];
        for k in self.code.iter().filter_map(|c| c.sub) {
            if !used.contains(&k) {
                used.push(k);
            }
        }
        let subs = std::mem::take(&mut self.subs);
        self.subs = used.iter().map(|&i| subs[i].clone()).collect();
        for c in &mut self.code {
            if let Some(s) = &mut c.sub {
                *s = used.iter().position(|u| u == s).unwrap();
            }
        }
    }

    /// Whether the result is the same at every point (the view distance apart: the light cache passes 0).
    fn uniform(&self) -> bool {
        self.subs.is_empty() && self.code.iter().all(|c| !c.ctx || c.f == "zn_normal" || c.f == "zn_view_distance")
    }

    /// Nothing but `behind` = 1.
    fn invisible(&self) -> bool {
        let is = |k: usize, x: f32| self.out[k].fixed().is_some_and(|v| v[..if self.out[k].ty() == Ty::F { 1 } else { 3 }].iter().all(|q| *q == x));
        is(1, 0.0) && is(8, 0.0) && is(9, 0.0) && is(11, 0.0) && is(12, 1.0)
    }

    /// For every one of `constants` whether it goes into a bump or a normal map and nowhere else. The light passes take every surface as smooth (`ZnCtx.bump` is false
    /// there: `zn_bump` gives its third argument back, `zn_normal_map` the plain normal), so the stored light is the same to the bit whatever these are.
    fn only_bumps(&self) -> Vec<bool> {
        let reads = |c: &Instr, i: usize| match &c.f[..] { "zn_bump" => i == 2, "zn_normal_map" => false, _ => true };
        let mut live = vec![false; self.code.len()];
        let mark = |a: &Arg, live: &mut Vec<bool>| if let Arg::Reg(i, _) = a { live[*i] = true };
        self.out.iter().for_each(|a| mark(a, &mut live));
        for i in (0..self.code.len()).rev() {
            if live[i] { self.code[i].args.iter().enumerate().filter(|x| reads(&self.code[i], x.0)).for_each(|(_, a)| mark(a, &mut live)); }
        }
        let mut v = vec![]; // (in the order of `constants`)
        for (i, s) in self.subs.iter().enumerate() {
            v.resize(v.len() + s.constants().len(), !self.code.iter().zip(&live).any(|(c, l)| *l && c.sub == Some(i) && c.f != "zn_bump"));
        }
        for (c, l) in self.code.iter().zip(&live) {
            v.extend(c.args.iter().enumerate().filter(|a| matches!(a.1, Arg::Const { .. })).map(|(i, _)| !l || !reads(c, i)));
        }
        v.resize(v.len() + self.out.iter().filter(|a| matches!(a, Arg::Const { .. })).count(), false);
        v
    }

    /// Every constant in a fixed order, the height programs first.
    fn constants(&self) -> Vec<&Arg> {
        let mut v: Vec<&Arg> = self.subs.iter().flat_map(|s| s.constants()).collect();
        v.extend(self.code.iter().flat_map(|c| c.args.iter()).chain(self.out.iter()).filter(|a| matches!(a, Arg::Const { .. })));
        v
    }

    /// The program without its constants' values: materials with equal shapes share a function.
    pub fn shape(&self) -> String {
        let mut s = String::new();
        for p in &self.subs {
            let _ = write!(s, "{{{}}}", p.shape());
        }
        let arg = |a: &Arg| match a {
            Arg::Reg(i, _) => format!("r{i}"),
            Arg::Const { ty, .. } => format!("{ty:?}"),
        };
        for c in &self.code {
            let _ = write!(s, "{}({}){:?};", c.f, c.args.iter().map(arg).collect::<Vec<_>>().join(","), c.sub);
        }
        let _ = write!(s, "={}", self.out.iter().map(arg).collect::<Vec<_>>().join(","));
        s
    }

    /// The body as Metal; `lit` gives the text of the next constant.
    /// (`sub`: a program that a bump or a picture evaluates at places of its own; it returns one value)
    fn metal(&self, lit: &mut dyn FnMut(&Arg) -> String, name: &str, sub: bool) -> (String, String) {
        let mut pre = String::new();
        for (k, sub) in self.subs.iter().enumerate() {
            let (p, body) = sub.metal(lit, &format!("{name}h{k}"), true);
            let _ = write!(pre, "{p}static {} {name}h{k}(thread const ZnCtx& c, constant float4* P) {{\n{body}}}\n", sub.out[0].ty().metal());
        }
        let mut s = String::new();
        let mut arg = |a: &Arg| match a {
            Arg::Reg(i, _) => format!("v{i}"),
            c => lit(c),
        };
        for (i, c) in self.code.iter().enumerate() {
            let args: Vec<String> = c.args.iter().map(&mut arg).collect();
            if let Some(k) = c.sub {
                let h = format!("{name}h{k}");
                if c.f.starts_with("zn_axis") {
                    // how the picture's coordinate changes along one axis of the pixel's footprint
                    let (v, w) = (&args[0], format!("c.w{}", &c.f[7..8]));
                    let _ = if c.f.ends_with("_bent") {
                        writeln!(s, "  float3 v{i} = zn_smaller({h}(zn_moved(c, {w} * 0.125f), P) - {v}, {v} - {h}(zn_moved(c, {w} * -0.125f), P)) * (8.0f * ZN_IMAGE_WIDTH * {});", args[1])
                    } else {
                        writeln!(s, "  float3 v{i} = ({h}(zn_moved(c, {w}), P) - {v}) * (ZN_IMAGE_WIDTH * {});", args[1])
                    };
                    continue;
                }
                let _ = write!(
                    s,
                    "  float3 v{i} = {n};\n  if (c.bump && {st} > 0.0f) {{\n    ZnStep b = zn_bump_step(c);\n    float4 h = float4({h}(zn_moved(c, b.e1), P), {h}(zn_moved(c, -b.e1), P), {h}(zn_moved(c, b.e2), P), {h}(zn_moved(c, -b.e2), P));\n    v{i} = zn_bump(b, h, {st}, {d}, {n});\n  }}\n",
                    st = args[0],
                    d = args[1],
                    n = args[2]
                );
                continue;
            }
            let all = c.ctx.then(|| "c".to_string()).into_iter().chain(args).collect::<Vec<_>>().join(", ");
            let _ = writeln!(s, "  {} v{i} = {}({all});", c.ret.metal(), c.f);
        }
        let outs: Vec<String> = self.out.iter().map(&mut arg).collect();
        if sub {
            let _ = writeln!(s, "  return {};", outs[0]);
        } else {
            s.push_str("  ZnSurface s;\n");
            for ((field, _), v) in FIELDS.iter().zip(outs) {
                let _ = writeln!(s, "  s.{field} = {v};");
            }
            s.push_str("  return s;\n");
        }
        (pre, s)
    }
}

/// Folds an operation whose result is known: constants, and factors of 0 and 1 (most glow drivers are 0 all film long).
fn simplify(name: &str, a: &[Arg], ret: Ty) -> Option<Arg> {
    let is = |i: usize, x: f32| a.get(i).and_then(|q| q.fixed()).is_some_and(|v| v[..if a[i].ty() == Ty::F { 1 } else { 3 }].iter().all(|q| *q == x));
    let zero = || Arg::Const { v: [0.0, 0.0, 0.0, 1.0], ty: ret, key: None };
    match name {
        "zn_mul" | "zn_vmul" | "zn_vscale" if is(0, 0.0) || is(1, 0.0) => return Some(zero()),
        "zn_mul" | "zn_vmul" if is(0, 1.0) => return Some(a[1].clone()),
        "zn_mul" | "zn_vmul" | "zn_vscale" if is(1, 1.0) => return Some(a[0].clone()),
        "zn_add" | "zn_vadd" if is(0, 0.0) => return Some(a[1].clone()),
        "zn_add" | "zn_vadd" | "zn_sub" | "zn_vsub" if is(1, 0.0) => return Some(a[0].clone()),
        "zn_mix" | "zn_mix_vector" | "zn_mix_float" if is(0, 0.0) => return Some(a[1].clone()),
        "zn_mix" | "zn_mix_vector" | "zn_mix_float" if is(0, 1.0) => return Some(a[2].clone()),
        n if n.starts_with("zn_mix_") && is(0, 0.0) => return Some(a[1].clone()),
        _ => {}
    }
    if a.is_empty() {
        return None;
    }
    let v: Vec<[f32; 4]> = a.iter().map(|x| x.fixed()).collect::<Option<_>>()?;
    let x = v[0][0];
    let y = v.get(1).map_or(0.0, |y| y[0]);
    let r = match name {
        "zn_add" => x + y,
        "zn_sub" => x - y,
        "zn_mul" => x * y,
        "zn_div" if y != 0.0 => x / y,
        "zn_muladd" => x * y + v[2][0],
        "zn_min" => x.min(y),
        "zn_max" => x.max(y),
        "zn_floor" => x.floor(),
        "zn_exp" => x.exp(),
        "zn_clamp01" => x.clamp(0.0, 1.0),
        "zn_less" => (x < y) as u8 as f32,
        "zn_greater" => (x > y) as u8 as f32,
        "zn_f2v" | "zn_f2c" => return Some(Arg::Const { v: [x, x, x, 1.0], ty: ret, key: None }),
        "zn_c2v" | "zn_v2c" => return Some(Arg::Const { v: [x, v[0][1], v[0][2], 1.0], ty: ret, key: None }),
        "zn_vscale" => return Some(Arg::Const { v: [x * y, v[0][1] * y, v[0][2] * y, 1.0], ty: ret, key: None }),
        "zn_vmul" => return Some(Arg::Const { v: [x * y, v[0][1] * v[1][1], v[0][2] * v[1][2], 1.0], ty: ret, key: None }),
        "zn_vadd" => return Some(Arg::Const { v: [x + y, v[0][1] + v[1][1], v[0][2] + v[1][2], 1.0], ty: ret, key: None }),
        _ => return None,
    };
    Some(Arg::Const { v: [r, r, r, 1.0], ty: ret, key: None })
}

fn literal(v: [f32; 4], ty: Ty) -> String {
    let x = |a: f32| format!("{a:e}f");
    match ty {
        Ty::F => x(v[0]),
        Ty::V => format!("float3({}, {}, {})", x(v[0]), x(v[1]), x(v[2])),
        Ty::C => format!("float4({}, {}, {}, {})", x(v[0]), x(v[1]), x(v[2]), x(v[3])),
    }
}

/// Whether a graph reads pictures, or has a bump whose height reads an attribute: then the shading point carries what that needs.
fn needs_slopes(g: &Value) -> bool {
    let list = |k: &str| g[k].as_array().map_or(&[][..], |a| &a[..]);
    let kind = |id: &Value| list("nodes").iter().find(|n| n["id"] == *id).and_then(|n| n["type"].as_str()).unwrap_or("");
    if list("nodes").iter().any(|n| matches!(n["type"].as_str(), Some("ShaderNodeTexImage" | "ShaderNodeNormalMap"))) {
        return true;
    }
    let (mut todo, mut seen): (Vec<&Value>, Vec<&Value>) = (list("links").iter().filter(|l| l[3] == "Height" && kind(&l[2]) == "ShaderNodeBump").map(|l| &l[0]).collect(), vec![]);
    while let Some(id) = todo.pop() {
        if seen.contains(&id) {
            continue;
        }
        if matches!(kind(id), "ShaderNodeAttribute" | "ShaderNodeUVMap") {
            return true;
        }
        seen.push(id);
        todo.extend(list("links").iter().filter(|l| l[2] == *id).map(|l| &l[0]));
    }
    false
}

/// Compiles all materials of a scene. The error lists every material that failed, not only the first.
pub fn compile(inputs: &[Input]) -> Result<Compiled, String> {
    compile_with(inputs, MAX_ATTR)
}

/// The same for a ZN_MAX_ATTR other than the default (up to 8).
pub fn compile_with(inputs: &[Input], max_attr: usize) -> Result<Compiled, String> {
    let (mut materials, mut progs, mut bad) = (vec![], vec![], vec![]);
    let slopes = inputs.iter().any(|i| needs_slopes(i.graph));
    for i in inputs {
        let r = Lower::new(i.graph, &i.animated, max_attr, i.images, slopes).and_then(|mut l| {
            for k in &i.animated {
                let p: Vec<&str> = k.splitn(3, '/').collect();
                let ok = p.len() == 3 && l.nodes.get(p[0]).is_some_and(|n| match p[1] {
                    "in" => !n["in"][p[2]].is_null() || l.links.contains_key(&(p[0], p[2])),
                    "props" => !n["props"][p[2]].is_null(),
                    _ => false,
                });
                if !ok {
                    return Err(format!("the track changes '{k}', which the graph does not have"));
                }
                // a setting that is part of the code (an operation, a blend type) cannot change without a new compile
                if p[1] == "props" && p[2] != "value" {
                    return Err(format!("the track changes the setting '{k}'; only values can change per frame"));
                }
            }
            let (transparent, lobe) = l.run(i.graph)?;
            l.notes.sort();
            l.notes.dedup();
            Ok((l.prog, l.attributes, transparent, lobe, l.notes, (l.glass, l.absorb)))
        });
        match r {
            Ok((prog, attributes, transparent, lobe, notes, (glass, absorb))) => {
                materials.push(Material { name: i.name.into(), func: 0, param_offset: 0, attributes, slots: BTreeMap::new(), transparent, glass, absorb, clear: prog.out[6].fixed().is_none_or(|v| v[0] > 0.0), bump: prog.code.iter().any(|c| c.f == "zn_bump" || c.f == "zn_normal_map"), param_count: 0, invisible: prog.invisible(), uniform: prog.uniform(), lobe, idle: vec![], notes });
                progs.push(prog);
            }
            Err(e) => bad.push(format!("material {}: {e}", i.name)),
        }
    }
    if !bad.is_empty() {
        return Err(bad.join("\n"));
    }
    let mut groups: Vec<(String, Vec<usize>)> = vec![];
    for (i, p) in progs.iter().enumerate() {
        let s = p.shape();
        match groups.iter_mut().find(|g| g.0 == s) {
            Some(g) => g.1.push(i),
            None => groups.push((s, vec![i])),
        }
    }
    let mut source = String::new();
    let mut params: Vec<[f32; 4]> = vec![];
    let mut only_bump: Vec<bool> = vec![];
    for (func, (_, members)) in groups.iter().enumerate() {
        let consts: Vec<Vec<&Arg>> = members.iter().map(|&m| progs[m].constants()).collect();
        // which constants differ inside the group or are animated: those are parameters
        let mut slot: Vec<Option<usize>> = vec![];
        let mut n = 0;
        for k in 0..consts[0].len() {
            let same = consts.iter().all(|c| match (c[k], consts[0][k]) {
                (Arg::Const { v, ty, key: None }, Arg::Const { v: w, .. }) => {
                    let m = [1, 3, 4][*ty as usize];
                    v[..m].iter().zip(&w[..m]).all(|(a, b)| a.to_bits() == b.to_bits())
                }
                _ => false,
            });
            slot.push((!same).then_some(n));
            n += !same as usize;
        }
        for (&m, c) in members.iter().zip(&consts) {
            materials[m].func = func as u32;
            materials[m].param_offset = params.len() as u32;
            for ((a, s), d) in c.iter().zip(&slot).zip(progs[m].only_bumps()) {
                if let (Arg::Const { v, key, .. }, Some(_)) = (a, s) {
                    if let Some(key) = key {
                        materials[m].slots.entry(key.clone()).or_default().push(params.len() as u32);
                    }
                    params.push(*v);
                    only_bump.push(d);
                }
            }
            materials[m].param_count = params.len() as u32 - materials[m].param_offset;
            materials[m].idle = inputs[m].animated.iter().filter(|k| !materials[m].slots.contains_key(*k)).cloned().collect();
        }
        let mut k = 0;
        let mut lit = |a: &Arg| {
            let Arg::Const { v, ty, .. } = a else { unreachable!() };
            k += 1;
            match slot[k - 1] {
                Some(s) => format!("P[{s}]{}", [".x", ".xyz", ""][*ty as usize]),
                None => literal(*v, *ty),
            }
        };
        let name = format!("zn_m{func}");
        let (pre, body) = progs[members[0]].metal(&mut lit, &name, false);
        let list: Vec<&str> = members.iter().take(4).map(|&m| &materials[m].name[..]).collect();
        let _ = write!(source, "\n// {} material(s): {}\n{pre}static ZnSurface {name}(thread const ZnCtx& c, constant float4* P) {{\n{body}}}\n", members.len(), list.join(", "));
    }
    source.push_str("\n// P: the parameter buffer moved to the material's param_offset\nstatic ZnSurface zn_material(uint func, thread const ZnCtx& c, constant float4* P) {\n  switch (func) {\n");
    for i in 0..groups.len() {
        let _ = writeln!(source, "    case {i}: return zn_m{i}(c, P);");
    }
    source.push_str("  }\n  return zn_unset();\n}\n");
    // the part a shadow ray or an alpha test needs: the same code, of which only `behind` is read (the compiler drops the rest)
    source.push_str("static float3 zn_behind(uint func, thread const ZnCtx& c, constant float4* P) {\n  switch (func) {\n");
    for (i, g) in groups.iter().enumerate() {
        if g.1.iter().any(|&m| materials[m].transparent) {
            let _ = writeln!(source, "    case {i}: return zn_m{i}(c, P).behind;");
        }
    }
    source.push_str("  }\n  return float3(0.0f);\n}\n");
    if params.is_empty() {
        params.push([0.0; 4]);
        only_bump.push(false);
    }
    Ok(Compiled { source, defines: if slopes { "#define ZN_IMAGES 1\n" } else { "" }, materials, params, only_bump, progs, funcs: groups.len() })
}
