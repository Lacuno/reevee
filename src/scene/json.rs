//! The words of scene.json: what a mesh, a material, a picture, an object, a lamp, the world and the camera may say, with the value that stands for what is missing.
//! serde fills these records; nothing is computed here.
use super::*;

#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum IdRef {
    Idx(usize),
    Name(String),
    /// A texture slot {tex, uv, scale, offset, channel, invert, flip_green}: v1 reads `tex` only
    Slot { tex: usize },
}

/// An array in geom.bin: [offset_bytes, count] or {"offset": .., "count": ..}.
#[derive(Deserialize, Clone, Copy, Debug, Default)]
#[serde(from = "Value")]
pub struct ArrRef {
    pub offset: usize,
    pub count: usize,
}

impl From<Value> for ArrRef {
    fn from(v: Value) -> Self {
        let g = |v: &Value| v.as_u64().unwrap_or(0) as usize;
        match &v {
            Value::Array(a) if a.len() >= 2 => ArrRef { offset: g(&a[0]), count: g(&a[1]) },
            Value::Object(o) => ArrRef {
                offset: o.get("offset").or(o.get("byte_offset")).map(g).unwrap_or(0),
                count: o.get("count").or(o.get("len")).map(g).unwrap_or(0),
            },
            _ => ArrRef::default(),
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct MeshDesc {
    #[serde(default)]
    pub name: String,
    pub positions: ArrRef,
    #[serde(default)]
    pub normals: ArrRef,
    #[serde(default, alias = "uv", alias = "uvs")]
    pub uv0: ArrRef,
    pub indices: ArrRef,
    #[serde(default, alias = "material_index", alias = "tri_materials")]
    pub tri_material: ArrRef,
    /// The vertex attributes the object's materials read
    #[serde(default)]
    pub attributes: std::collections::BTreeMap<String, AttrDesc>,
    #[serde(default)]
    pub uv0_name: Option<String>,
}

#[derive(Deserialize, Clone, Copy, Debug)]
pub struct AttrDesc {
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

fn white() -> Vec<f32> {
    vec![0.8, 0.8, 0.8, 1.0]
}

fn ior_default() -> f32 {
    1.5
}

fn half_() -> f32 {
    0.5
}

#[derive(Deserialize, Clone, Debug)]
pub struct MaterialDesc {
    #[serde(default)]
    pub graph: Option<Value>,
    #[serde(default)]
    pub name: String,
    #[serde(default = "white")]
    pub base_color: Vec<f32>,
    #[serde(default)]
    pub base_color_tex: Option<IdRef>,
    #[serde(default)]
    pub metallic: f32,
    #[serde(default)]
    pub metallic_tex: Option<IdRef>,
    #[serde(default = "half_")]
    pub roughness: f32,
    #[serde(default)]
    pub roughness_tex: Option<IdRef>,
    #[serde(default = "ior_default")]
    pub ior: f32,
    #[serde(default)]
    pub transmission: f32,
    #[serde(default = "one")]
    pub alpha: f32,
    #[serde(default)]
    pub alpha_tex: Option<IdRef>,
    #[serde(default)]
    pub alpha_mode: Option<String>,
    #[serde(default)]
    pub normal_tex: Option<IdRef>,
    #[serde(default = "one")]
    pub normal_strength: f32,
    #[serde(default)]
    pub emission: [f32; 3],
    #[serde(default)]
    pub emission_strength: f32,
    #[serde(default)]
    pub emission_tex: Option<IdRef>,
    #[serde(default)]
    pub backface_cull: bool,
    #[serde(default = "half_")]
    pub specular: f32,
    #[serde(default = "onef_opt")]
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

fn onef_opt() -> Option<f32> {
    Some(1.0)
}

#[derive(Deserialize, Clone, Debug)]
pub struct TextureDesc {
    pub file: String,
    #[serde(default)]
    pub colorspace: String,
}

#[derive(Deserialize, Clone, Debug)]
pub struct ObjectDesc {
    #[serde(default)]
    pub name: String,
    pub mesh: Option<IdRef>,
    #[serde(default)]
    pub materials: Vec<Option<IdRef>>,
    pub matrix: M4,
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
pub struct LightDesc {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "white3")]
    pub color: [f32; 3],
    #[serde(default)]
    pub energy: f32,
    pub matrix: M4,
    #[serde(default)]
    pub angle: f32,
    #[serde(default = "yes")]
    pub shadow: bool,
    #[serde(default, deserialize_with = "size_list")]
    pub size: Vec<f32>,
    #[serde(default)]
    pub shape: Option<String>,
    /// hide_render inverted; a hidden light emits nothing.
    #[serde(default = "yes")]
    pub visible: bool,
    /// AREA: mirrors and shiny surfaces show the lamp itself (Blender: Ray Visibility > Glossy). Without the key: not shown.
    #[serde(default)]
    pub glossy: bool,
    /// false: the lamp lights what it shines on, and that is all: its light is not thrown on by what it meets (Blender: a light's Max Bounces 0). For a small lamp that travels
    /// with a thing: the stored light, which would have to be worked out anew for every place it comes to, then takes no notice of it.
    #[serde(default = "yes")]
    pub bounces: bool,
    /// SPOT: [spot_size (full cone angle, rad), spot_blend].
    #[serde(default)]
    pub spot: Option<Vec<f32>>,
}

fn size_list<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<f32>, D::Error> {
    let v = Value::deserialize(d)?;
    Ok(match v {
        Value::Number(n) => vec![n.as_f64().unwrap_or(0.0) as f32],
        Value::Array(a) => a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect(),
        _ => vec![],
    })
}

fn white3() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct WorldDesc {
    #[serde(default)]
    pub sky: Option<String>,
    #[serde(default = "one")]
    pub sky_strength: f32,
    #[serde(default)]
    pub sun: Option<usize>,
    /// Optional: constant radiance seen by non-camera rays when the world splits by light path.
    #[serde(default)]
    pub ambient: Option<[f32; 3]>,
    #[serde(default)]
    pub ambient_strength: Option<f32>,
    /// Optional: aerial haze on camera-ray surface hits: {color, strength, dist, max}.
    #[serde(default)]
    pub haze: Option<HazeDesc>,
    #[serde(default)]
    pub sky_rays: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct HazeDesc {
    pub color: [f32; 3],
    #[serde(default = "one")]
    pub strength: f32,
    pub dist: f32,
    #[serde(default = "one")]
    pub max: f32,
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct ColorDesc {
    #[serde(default)]
    pub lut: Option<String>,
    #[serde(default)]
    pub shaper: Value,
}

#[derive(Deserialize, Clone, Debug)]
pub struct SceneJson {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub res: [u32; 2],
    #[serde(default)]
    pub samples: u32,
    pub meshes: Vec<MeshDesc>,
    pub materials: Vec<MaterialDesc>,
    #[serde(default)]
    pub textures: Vec<TextureDesc>,
    pub objects: Vec<ObjectDesc>,
    #[serde(default)]
    pub lights: Vec<LightDesc>,
    #[serde(default)]
    pub world: WorldDesc,
    #[serde(default)]
    pub color: ColorDesc,
    /// Optional: Blender's pixel filter, {type: "BLACKMAN_HARRIS", width: px} (or `filter_size`
    /// accepted too). Absent: Blackman-Harris 1.5 px.
    #[serde(default)]
    pub pixel_filter: Option<Value>,
    #[serde(default)]
    pub filter_size: Option<f32>,
    /// EEVEE's settings of the film (`light_threshold` is read for the --light-threshold option).
    #[serde(default)]
    pub eevee: Option<Value>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct CameraDesc {
    pub matrix: M4,
    #[serde(default = "lens_default")]
    pub lens_mm: f32,
    #[serde(default = "sensor_default")]
    pub sensor_width_mm: f32,
    #[serde(default)]
    pub sensor_height_mm: Option<f32>,
    #[serde(default)]
    pub sensor_fit: String,
    #[serde(default)]
    pub shift_x: f32,
    #[serde(default)]
    pub shift_y: f32,
    #[serde(default = "clip_default")]
    pub clip_start: f32,
    /// Optional: depth of field in Blender's own names, {use_dof, focus_distance (m), aperture_fstop,
    /// aperture_blades, aperture_rotation, aperture_ratio}; absent or use_dof false = pinhole.
    #[serde(default)]
    pub dof: Option<Value>,
}

fn lens_default() -> f32 {
    50.0
}

fn sensor_default() -> f32 {
    36.0
}

fn clip_default() -> f32 {
    0.1
}
