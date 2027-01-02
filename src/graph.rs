//! Blender's material graphs (format g1, docs/SCENE_FORMAT.md) turned into Metal functions.
//!
//! Each graph becomes a list of plain steps (`reader.rs` and the files of the nodes): what nobody reads is dropped,
//! equal steps are made once, and what is known beforehand is worked out at once. Materials whose lists have the same
//! shape share one Metal function (`compile.rs`). Constants that agree among them stand in the code; the others, and
//! every value that tracks.json changes, stand in a table of parameters. Every step is a function `zn_*` of
//! shaders/nodes.metal. What is not known is an error that names the material, the node and the setting; nothing is
//! replaced by a default.
mod closures;
mod compile;
mod fold;
mod node_tables;
mod questions;
mod reader;
mod scene_graphs;
mod steps;
mod value_nodes;
pub(crate) use compile::*;
pub(crate) use questions::*;
pub(crate) use scene_graphs::*;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use steps::*;

/// The functions of the nodes; the generated code follows them in one Metal library.
pub const NODES_METAL: &str = include_str!("../shaders/nodes.metal");
/// A material can read so many attributes of its mesh (nodes.metal, ZN_MAX_ATTRIBUTES).
const MOST_ATTRIBUTES: usize = 4;

/// Blender's three kinds of values; `Number` and `Vector` are as in its sockets, a colour has a fourth component.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ValueKind {
    Number,
    Vector,
    Color,
}

impl ValueKind {
    fn metal_type(self) -> &'static str {
        ["float", "float3", "float4"][self as usize]
    }

    fn component_count(self) -> usize {
        [1, 3, 4][self as usize]
    }

    /// Those that say something: a colour's fourth is mostly 1 for nothing.
    fn used_component_count(self) -> usize {
        self.component_count().min(3)
    }

    fn of_socket_type(name: &str) -> Result<ValueKind, String> {
        match name {
            "VALUE" => Ok(ValueKind::Number),
            "VECTOR" => Ok(ValueKind::Vector),
            "RGBA" => Ok(ValueKind::Color),
            _ => Err(format!("a link of type {name} is not supported")),
        }
    }
}

/// What a step takes.
#[derive(Clone, PartialEq, Debug)]
pub enum Operand {
    /// the result of an earlier step
    Step(usize, ValueKind),
    /// `track_key`: tracks.json changes it under this name ("n7/props/value", "n3/in/Fac")
    Constant {
        value: [f32; 4],
        kind: ValueKind,
        track_key: Option<String>,
    },
}

impl Operand {
    fn fixed_constant(value: [f32; 4], kind: ValueKind) -> Operand {
        Operand::Constant {
            value,
            kind,
            track_key: None,
        }
    }

    fn fixed_number(x: f32) -> Operand {
        Operand::fixed_constant([x, x, x, 1.0], ValueKind::Number)
    }

    fn fixed_zero(kind: ValueKind) -> Operand {
        Operand::fixed_constant([0.0, 0.0, 0.0, 1.0], kind)
    }

    fn kind(&self) -> ValueKind {
        match self {
            Operand::Step(_, value_kind) | Operand::Constant { kind: value_kind, .. } => *value_kind,
        }
    }

    /// Its value, if it is the same in every frame.
    fn fixed_value(&self) -> Option<[f32; 4]> {
        match self {
            Operand::Constant {
                value, track_key: None, ..
            } => Some(*value),
            _ => None,
        }
    }

    /// It is this number in every frame, in all its components.
    fn is_always(&self, x: f32) -> bool {
        let used_component_count = self.kind().used_component_count();
        self.fixed_value()
            .is_some_and(|value| value[..used_component_count].iter().all(|component| *component == x))
    }

    fn is_changed_by_track(&self) -> bool {
        matches!(self, Operand::Constant { track_key: Some(_), .. })
    }

    fn is_constant(&self) -> bool {
        matches!(self, Operand::Constant { .. })
    }
}

/// A constant as the scene's files write it: a switch, a number, a vector or a colour.
fn constant_from_json(json: &Value) -> Option<([f32; 4], ValueKind)> {
    if let Some(is_on) = json.as_bool() {
        return Some(([is_on as u8 as f32; 4], ValueKind::Number));
    }
    if let Some(number) = json.as_f64() {
        let x = number as f32;
        return Some(([x, x, x, 1.0], ValueKind::Number));
    }
    let components: Vec<f32> = json
        .as_array()?
        .iter()
        .map(|component| component.as_f64().map(|number| number as f32))
        .collect::<Option<_>>()?;
    match components[..] {
        [x, y, z] => Some(([x, y, z, 1.0], ValueKind::Vector)),
        [r, g, b, a] => Some(([r, g, b, a], ValueKind::Color)),
        _ => None,
    }
}
