//! Scene format v0 (docs/SCENE_FORMAT.md): scene.json, geom.bin, tracks.json, sky.exr, view LUT.
//! The loader is tolerant: unknown keys are ignored, most keys have defaults, ids may be indices or names.
mod json;
mod load;
pub(crate) use json::*;
pub(crate) use load::*;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub type M4 = [f32; 16]; // row-major, Blender's matrix_world

/// One object override in a frame of tracks.json.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjOverride {
    pub object: usize,
    pub matrix: Option<M4>,
    pub visible: Option<bool>,
    pub mesh: Option<usize>,
    pub materials: Option<Vec<Option<usize>>>,
}

#[derive(Clone, Debug)]
pub struct FrameTrack {
    pub frame: i32,
    pub camera: CameraDesc,
    pub cam_prev: Option<CameraDesc>,
    pub cam_next: Option<CameraDesc>,
    pub objects: Vec<ObjOverride>,
    pub materials: Vec<(usize, Value)>,
    pub lights: Vec<(usize, Value)>,
}

#[derive(Clone)]
pub struct Mesh {
    pub name: String,
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub idx: Vec<u32>,
    pub tmat: Vec<u16>,
    pub attrs: Vec<Attr>,
    pub uv0_name: Option<String>,
    /// The copy a mirrored object shows (`mirror_meshes`): wound the right way round in the world, the wrong way in its own space.
    pub mirrored: bool,
}

/// A mesh attribute: `comps` floats per vertex.
#[derive(Clone)]
pub struct Attr {
    pub name: String,
    pub comps: usize,
    pub data: Vec<f32>,
}

pub struct Texture {
    pub w: u32,
    pub h: u32,
    pub srgb: bool,
    /// RGBA8 (top row first) or RGBA32F
    pub rgba8: Option<Vec<u8>>,
    pub rgbaf: Option<Vec<f32>>,
    /// RGBA16F, where every number of the file is one (half the memory)
    pub rgbah: Option<Vec<u16>>,
    /// its contents, for a stored light cache's key
    pub key: [u64; 2],
    /// An earlier picture with the same file contents and colour space
    pub same: Option<usize>,
}

pub struct Equirect {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<f32>, // top row first
}

pub struct Lut {
    pub n: u32,
    pub rgba: Vec<f32>, // r fastest
    /// shaper: type (0 linear, 1 log2 stops, 2 sRGB OETF), lo, hi, mid
    pub shaper: [f32; 4],
}

/// Per-object state of one frame (scene.json plus that frame's track overrides).
#[derive(Clone, PartialEq)]
pub struct ObjState {
    pub mesh: Option<usize>,
    pub matrix: M4,
    pub visible: bool,
    pub mats: Vec<Option<usize>>,
}

pub struct Scene {
    pub json: SceneJson,
    pub meshes: Vec<Mesh>,
    pub mesh_of: Vec<Option<usize>>,        // per object
    pub mats_of: Vec<Vec<Option<usize>>>,  // per object, slot -> material
    pub textures: Vec<Texture>,
    pub tex_index: HashMap<String, usize>,
    pub tracks: Vec<FrameTrack>,
    pub sky: Option<Equirect>,
    pub lut: Option<Lut>,
    pub warnings: Vec<String>,
    pub raw_materials: Vec<Value>,
}

