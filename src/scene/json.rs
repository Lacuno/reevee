//! The words of scene.json (format v0, docs/SCENE_FORMAT.md): what a mesh, a material, a texture, an object, a lamp, the
//! world and the camera may say, and the value that stands for what is missing. serde fills these records; nothing is
//! computed here. The fields have the names that the files use.
use super::*;

/// A mesh, material or texture: by its number, its name, or in a slot with more settings, of which only `tex` is read.
#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum Reference {
    Number(usize),
    Name(String),
    Slot { tex: usize },
}

/// Where an array lies in geom.bin: [offset in bytes, count] or {"offset": .., "count": ..}.
#[derive(Deserialize, Clone, Copy, Debug, Default)]
#[serde(from = "Value")]
pub struct ArrayPlace {
    pub offset: usize,
    pub count: usize,
}

impl From<Value> for ArrayPlace {
    fn from(json: Value) -> Self {
        let whole_number = |json: &Value| json.as_u64().unwrap_or(0) as usize;
        match &json {
            Value::Array(fields) if fields.len() >= 2 => ArrayPlace {
                offset: whole_number(&fields[0]),
                count: whole_number(&fields[1]),
            },
            Value::Object(fields) => {
                let number_named =
                    |name: &str, other_name: &str| fields.get(name).or(fields.get(other_name)).map_or(0, whole_number);
                ArrayPlace {
                    offset: number_named("offset", "byte_offset"),
                    count: number_named("count", "len"),
                }
            }
            _ => ArrayPlace::default(),
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct MeshDescription {
    #[serde(default)]
    pub name: String,
    pub positions: ArrayPlace,
    #[serde(default)]
    pub normals: ArrayPlace,
    #[serde(default, alias = "uv", alias = "uvs")]
    pub uv0: ArrayPlace,
    pub indices: ArrayPlace,
    #[serde(default, alias = "material_index", alias = "tri_materials")]
    pub tri_material: ArrayPlace,
    /// those that the materials read
    #[serde(default)]
    pub attributes: std::collections::BTreeMap<String, AttributeDescription>,
    #[serde(default)]
    pub uv0_name: Option<String>,
}

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct AttributeDescription {
    pub offset: usize,
    pub count: usize,
    pub components: usize,
}

fn one() -> f32 {
    1.0
}

fn yes() -> bool {
    true
}

fn light_grey() -> Vec<f32> {
    vec![0.8, 0.8, 0.8, 1.0]
}

fn ior_of_glass() -> f32 {
    1.5
}

fn one_half() -> f32 {
    0.5
}

#[derive(Deserialize, Clone, Debug)]
pub struct MaterialDescription {
    #[serde(default)]
    pub graph: Option<Value>,
    #[serde(default)]
    pub name: String,
    #[serde(default = "light_grey")]
    pub base_color: Vec<f32>,
    #[serde(default)]
    pub base_color_tex: Option<Reference>,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default)]
    pub metallic_tex: Option<Reference>,
    #[serde(default = "one_half")]
    pub roughness: f32,
    #[serde(default)]
    pub roughness_tex: Option<Reference>,
    #[serde(default = "ior_of_glass")]
    pub ior: f32,
    #[serde(default)]
    pub transmission: f32,
    #[serde(default = "one")]
    pub alpha: f32,
    #[serde(default)]
    pub alpha_tex: Option<Reference>,
    #[serde(default)]
    pub alpha_mode: Option<String>,
    #[serde(default)]
    pub normal_tex: Option<Reference>,
    #[serde(default = "one")]
    pub normal_strength: f32,
    #[serde(default)]
    pub emission: [f32; 3],
    #[serde(default)]
    pub emission_strength: f32,
    #[serde(default)]
    pub emission_tex: Option<Reference>,
    #[serde(default)]
    pub backface_cull: bool,
    #[serde(default = "one_half")]
    pub specular: f32,
    #[serde(default = "whole_weight")]
    pub bsdf_weight: Option<f32>,
    #[serde(default)]
    pub shadow_alpha: Option<f32>,
    #[serde(default)]
    pub transparent_shadow: bool,
    #[serde(default)]
    pub render_method: Option<String>,
    #[serde(default)]
    pub haze: bool,
}

fn whole_weight() -> Option<f32> {
    Some(1.0)
}

#[derive(Deserialize, Clone, Debug)]
pub struct TextureDescription {
    pub file: String,
    #[serde(default)]
    pub colorspace: String,
}

#[derive(Deserialize, Clone, Debug)]
pub struct ObjectDescription {
    #[serde(default)]
    pub name: String,
    pub mesh: Option<Reference>,
    #[serde(default)]
    pub materials: Vec<Option<Reference>>,
    pub matrix: Matrix,
    #[serde(default = "yes")]
    pub visible: bool,
    #[serde(default = "yes")]
    pub cast_shadow: bool,
    #[serde(default)]
    pub is_subject: bool,
    #[serde(default = "yes")]
    pub visible_camera: bool,
}

#[derive(Deserialize, Clone, Debug)]
pub struct LampDescription {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "white")]
    pub color: [f32; 3],
    #[serde(default)]
    pub energy: f32,
    pub matrix: Matrix,
    #[serde(default)]
    pub angle: f32,
    #[serde(default = "yes")]
    pub shadow: bool,
    #[serde(default, deserialize_with = "one_or_more_numbers")]
    pub size: Vec<f32>,
    #[serde(default)]
    pub shape: Option<String>,
    /// a hidden lamp gives no light
    #[serde(default = "yes")]
    pub visible: bool,
    /// an area: mirrors and shiny surfaces show the lamp itself (Blender: Ray Visibility > Glossy). Scenes written
    /// before 25.12.2026 do not say it; there they do not.
    #[serde(default)]
    pub glossy: bool,
    /// false: the lamp lights what it shines on, and that is all (Blender: a light's Max Bounces 0). For a small lamp
    /// that travels with a thing: the stored light, which would have to be worked out anew for every place it comes to,
    /// then takes no notice of it.
    #[serde(default = "yes")]
    pub bounces: bool,
    /// a spot: the whole angle of its cone in radians, and how soft its edge is (0 to 1)
    #[serde(default)]
    pub spot: Option<Vec<f32>>,
}

fn one_or_more_numbers<'de, D: serde::Deserializer<'de>>(reader: D) -> Result<Vec<f32>, D::Error> {
    Ok(match Value::deserialize(reader)? {
        Value::Number(number) => vec![number.as_f64().unwrap_or(0.0) as f32],
        Value::Array(numbers) => numbers
            .iter()
            .filter_map(Value::as_f64)
            .map(|number| number as f32)
            .collect(),
        _ => vec![],
    })
}

fn white() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct WorldDescription {
    #[serde(default)]
    pub sky: Option<String>,
    #[serde(default = "one")]
    pub sky_strength: f32,
    #[serde(default)]
    pub sun: Option<usize>,
    /// one radiance from all sides for every ray but the camera's, where the world differs by the kind of ray
    #[serde(default)]
    pub ambient: Option<[f32; 3]>,
    #[serde(default)]
    pub ambient_strength: Option<f32>,
    /// what lies between the camera and a surface
    #[serde(default)]
    pub haze: Option<HazeDescription>,
    #[serde(default)]
    pub sky_rays: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct HazeDescription {
    pub color: [f32; 3],
    #[serde(default = "one")]
    pub strength: f32,
    pub dist: f32,
    #[serde(default = "one")]
    pub max: f32,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct ColorDescription {
    #[serde(default)]
    pub lut: Option<String>,
    #[serde(default)]
    pub shaper: Value,
}

#[derive(Deserialize, Clone, Debug)]
pub struct SceneDescription {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub res: [u32; 2],
    #[serde(default)]
    pub samples: u32,
    pub meshes: Vec<MeshDescription>,
    pub materials: Vec<MaterialDescription>,
    #[serde(default)]
    pub textures: Vec<TextureDescription>,
    pub objects: Vec<ObjectDescription>,
    #[serde(default)]
    pub lights: Vec<LampDescription>,
    #[serde(default)]
    pub world: WorldDescription,
    #[serde(default)]
    pub color: ColorDescription,
    /// Blender's pixel filter, {type: "BLACKMAN_HARRIS", width: pixels}, or `filter_size`; 1.5 pixels where nothing is
    /// said
    #[serde(default)]
    pub pixel_filter: Option<Value>,
    #[serde(default)]
    pub filter_size: Option<f32>,
    /// EEVEE's settings of the film; `light_threshold` is read, for the option --light-threshold
    #[serde(default)]
    pub eevee: Option<Value>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct CameraDescription {
    pub matrix: Matrix,
    #[serde(default = "normal_lens_mm")]
    pub lens_mm: f32,
    #[serde(default = "full_frame_mm")]
    pub sensor_width_mm: f32,
    #[serde(default)]
    pub sensor_height_mm: Option<f32>,
    #[serde(default)]
    pub sensor_fit: String,
    #[serde(default)]
    pub shift_x: f32,
    #[serde(default)]
    pub shift_y: f32,
    #[serde(default = "ten_centimetres")]
    pub clip_start: f32,
    /// depth of field in Blender's own words: {use_dof, focus_distance (m), aperture_fstop, aperture_blades,
    /// aperture_rotation, aperture_ratio}; without it, or with use_dof false: a pinhole
    #[serde(default)]
    pub dof: Option<Value>,
}

fn normal_lens_mm() -> f32 {
    50.0
}

fn full_frame_mm() -> f32 {
    36.0
}

fn ten_centimetres() -> f32 {
    0.1
}
