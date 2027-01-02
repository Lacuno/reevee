//! A scene as it is in memory. Its folder (format v0, docs/SCENE_FORMAT.md) holds scene.json, geom.bin, tracks.json, and
//! maybe a sky (EXR), images and a table of colours. The reader is patient: unknown words are ignored, most words have
//! a value that stands for them, and a mesh or material may be named by its number or its name.
mod geometry_file;
mod images;
mod json;
mod load;
mod mirrored_meshes;
mod split_mesh;
mod tracks_file;
pub(crate) use images::*;
pub(crate) use json::*;
use serde::Deserialize;
use serde_json::Value;
pub(crate) use split_mesh::*;
use std::collections::HashMap;
use std::path::Path;

/// Blender's matrix_world, row by row.
pub type Matrix = [f32; 16];

pub struct Scene {
    /// scene.json
    pub description: SceneDescription,
    pub meshes: Vec<Mesh>,
    pub mesh_of_object: Vec<Option<usize>>,
    /// by object and material slot
    pub materials_of_object: Vec<Vec<Option<usize>>>,
    pub textures: Vec<Texture>,
    pub texture_index_by_file: HashMap<String, usize>,
    pub tracks: Vec<FrameTrack>,
    pub sky: Option<SkyImage>,
    pub color_table: Option<ColorTable>,
    pub warnings: Vec<String>,
    /// the materials as scene.json has them, for frames that change a word of them
    pub material_json: Vec<Value>,
}

/// One frame of tracks.json: the camera, and what differs from scene.json.
#[derive(Clone, Debug)]
pub struct FrameTrack {
    pub frame_number: i32,
    pub camera: CameraDescription,
    /// when the shutter opens and when it closes
    pub camera_before: Option<CameraDescription>,
    pub camera_after: Option<CameraDescription>,
    pub objects: Vec<ObjectChange>,
    /// by number, with the words that change
    pub materials: Vec<(usize, Value)>,
    pub lights: Vec<(usize, Value)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ObjectChange {
    pub object_index: usize,
    pub matrix: Option<Matrix>,
    pub visible: Option<bool>,
    pub mesh_index: Option<usize>,
    pub materials: Option<Vec<Option<usize>>>,
}

/// An object in one frame: scene.json with that frame's changes.
#[derive(Clone, PartialEq)]
pub struct ObjectState {
    pub mesh_index: Option<usize>,
    pub matrix: Matrix,
    pub is_visible: bool,
    /// by material slot
    pub material_of_slot: Vec<Option<usize>>,
}

#[derive(Clone)]
pub struct Mesh {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// three for each triangle
    pub indices: Vec<u32>,
    /// of each triangle
    pub material_slots: Vec<u16>,
    pub attributes: Vec<MeshAttribute>,
    pub uv_map_name: Option<String>,
    /// the copy that a mirrored object shows (`mirrored_meshes.rs`): wound the right way round in the world, the wrong
    /// way in its own space
    pub is_mirrored: bool,
}

#[derive(Clone)]
pub struct MeshAttribute {
    pub name: String,
    /// so many numbers for each vertex
    pub component_count: usize,
    pub vertex_values: Vec<f32>,
}

/// An image, four numbers a pixel, the top row first, in one of three forms.
#[derive(Default)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    /// its bytes are in sRGB
    pub is_srgb: bool,
    pub bytes: Option<Vec<u8>>,
    pub floats: Option<Vec<f32>>,
    /// where every number of the file is one: half the memory
    pub half_floats: Option<Vec<u16>>,
    /// of its pixels: part of the hash that stored light is found by
    pub content_hash: [u64; 2],
    /// an earlier image with the same file contents and colour space; then this one holds no pixels
    pub same_as_texture: Option<usize>,
}

pub struct SkyImage {
    pub width: u32,
    pub height: u32,
    /// four numbers each, the top row first
    pub rgba_values: Vec<f32>,
}

/// The view's look: a cube of colours.
pub struct ColorTable {
    /// of one side
    pub side_length: u32,
    /// four numbers each, red runs fastest
    pub rgba_values: Vec<f32>,
    /// how light becomes a place in the table: the kind (0 linear, 1 in log2 stops, 2 sRGB's curve), the lowest and the
    /// highest value, and middle grey
    pub shaper_values: [f32; 4],
}
