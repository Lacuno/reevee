//! Material graphs (format g1, docs/SCENE_FORMAT.md) turned into Metal functions.
//!
//! `compile` lowers every graph to a list of pure operations (dead nodes dropped, equal ones shared, constants folded),
//! groups materials whose lists have the same shape and writes one Metal function per shape. Constants that agree inside
//! a group become literals; the rest, and every value a track changes per frame, live in the parameter buffer.
//! Every operation is a function `zn_*` of shaders/nodes.metal. Anything not known is an error that names the material,
//! the node and the setting; nothing is replaced by a default.
#![allow(dead_code)]
mod lower;
mod prog;
use lower::*;
pub(crate) use prog::*;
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

type Res<T> = Result<T, String>;

