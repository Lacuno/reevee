//! Scene format v0 (docs/SCENE_FORMAT.md): scene.json, geom.bin, tracks.json, sky.exr, view LUT.
//! The loader is tolerant: unknown keys are ignored, most keys have defaults, ids may be indices or names.
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub type M4 = [f32; 16]; // row-major, Blender's matrix_world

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

fn rd<T: bytemuck::Pod + Default>(bin: &[u8], a: ArrRef, comps: usize, what: &str) -> Result<Vec<T>, String> {
    let sz = std::mem::size_of::<T>();
    let n = a.count * comps;
    let end = a.offset + n * sz;
    if end > bin.len() {
        return Err(format!("geom.bin: {what} [{}, {}] runs past the end ({} bytes)", a.offset, a.count, bin.len()));
    }
    let mut v = vec![T::default(); n];
    bytemuck::cast_slice_mut::<T, u8>(&mut v).copy_from_slice(&bin[a.offset..end]);
    Ok(v)
}

fn resolve(r: &Option<IdRef>, names: &HashMap<String, usize>) -> Option<usize> {
    match r {
        Some(IdRef::Idx(i)) => Some(*i),
        Some(IdRef::Name(s)) => names.get(s).copied(),
        Some(IdRef::Slot { tex }) => Some(*tex),
        None => None,
    }
}

pub fn read_exr_rgba(path: &Path) -> Result<Equirect, String> {
    use exr::prelude::*;
    let img = read_first_rgba_layer_from_file(
        path,
        |res, _| {
            let (w, h) = (res.width(), res.height());
            (w, h, vec![0f32; w * h * 4])
        },
        |(w, _h, data): &mut (usize, usize, Vec<f32>), pos, (r, g, b, a): (f32, f32, f32, f32)| {
            let i = (pos.y() * *w + pos.x()) * 4;
            data[i] = r;
            data[i + 1] = g;
            data[i + 2] = b;
            data[i + 3] = a;
        },
    )
    ;
    let img = match img {
        Ok(i) => i,
        Err(_) => return read_exr_any(path),
    };
    let (w, h, data) = img.layer_data.channel_data.pixels;
    Ok(Equirect { w: w as u32, h: h as u32, rgba: data })
}

/// Any EXR (e.g. Blender's "ViewLayer.Combined.R"): channels matched by their last name part R, G, B, A.
fn read_exr_any(path: &Path) -> Result<Equirect, String> {
    use exr::prelude::*;
    let img = read().no_deep_data().largest_resolution_level().all_channels().all_layers().all_attributes().from_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let layer = img.layer_data.first().ok_or("no layer")?;
    let (w, h) = (layer.size.width(), layer.size.height());
    let mut rgba = vec![0f32; w * h * 4];
    for i in 0..w * h {
        rgba[i * 4 + 3] = 1.0;
    }
    for ch in layer.channel_data.list.iter() {
        let name = ch.name.to_string();
        let c = match name.rsplit('.').next().unwrap_or("") {
            "R" => 0,
            "G" => 1,
            "B" => 2,
            "A" => 3,
            _ => continue,
        };
        for (i, v) in ch.sample_data.values_as_f32().enumerate().take(w * h) {
            rgba[i * 4 + c] = v;
        }
    }
    Ok(Equirect { w: w as u32, h: h as u32, rgba })
}

fn read_cube(path: &Path) -> Result<(u32, Vec<f32>), String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut n = 0u32;
    let mut v: Vec<f32> = Vec::new();
    for line in s.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        if let Some(rest) = l.strip_prefix("LUT_3D_SIZE") {
            n = rest.trim().parse().map_err(|_| "bad LUT_3D_SIZE".to_string())?;
            continue;
        }
        if l.chars().next().map_or(false, |c| c.is_ascii_alphabetic()) {
            continue; // TITLE, DOMAIN_MIN/MAX ...
        }
        let f: Vec<f32> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if f.len() == 3 {
            v.extend_from_slice(&[f[0], f[1], f[2], 1.0]);
        }
    }
    if n == 0 || v.len() != (n * n * n * 4) as usize {
        return Err(format!("{}: LUT size {n} but {} entries", path.display(), v.len() / 4));
    }
    Ok((n, v))
}

/// Shaper from scene.json color.shaper. Accepts {"type": "linear"|"log2"|"srgb", "min"/"lo", "max"/"hi", "mid"}.
fn parse_shaper(v: &Value) -> [f32; 4] {
    let t = v.get("type").and_then(|t| t.as_str()).unwrap_or("srgb").to_ascii_lowercase();
    let f = |keys: &[&str], d: f32| -> f32 {
        for k in keys {
            if let Some(x) = v.get(*k).and_then(|x| x.as_f64()) {
                return x as f32;
            }
        }
        d
    };
    let kind = if t.contains("log") { 1.0 } else if t.contains("lin") { 0.0 } else { 2.0 };
    if let (Some(a), Some(b)) = (v.get("xmin").and_then(|x| x.as_f64()), v.get("xmax").and_then(|x| x.as_f64())) {
        return [1.0, (a as f32).log2(), (b as f32).log2(), 1.0];
    }
    [kind, f(&["min", "lo", "log2_min"], if kind == 1.0 { -12.473931 } else { 0.0 }), f(&["max", "hi", "log2_max"], if kind == 1.0 { 12.526069 } else { 1.0 }), f(&["mid", "middle_grey"], 1.0)]
}

/// The largest picture Metal takes (Apple GPUs), in points a side.
const TEX_MAX: u32 = 16_384;

fn floats(w: u32, h: u32, v: Vec<f32>) -> Texture {
    use exr::prelude::f16;
    let exact = v.iter().all(|&x| f16::from_f32(x).to_f32().to_bits() == x.to_bits());
    let rgbah = exact.then(|| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect());
    Texture { w, h, srgb: false, rgba8: None, rgbaf: (!exact).then_some(v), rgbah, key: [0; 2] }
}

pub fn load_image(path: &Path, srgb: bool) -> Result<Texture, String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "exr" {
        let e = read_exr_rgba(path)?;
        return Ok(floats(e.w, e.h, e.rgba));
    }
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let is_float = matches!(img.color(), image::ColorType::Rgb32F | image::ColorType::Rgba32F);
    if is_float {
        let f = img.to_rgba32f();
        return Ok(floats(f.width(), f.height(), f.into_raw()));
    }
    let r = img.to_rgba8();
    Ok(Texture { w: r.width(), h: r.height(), srgb, rgba8: Some(r.into_raw()), rgbaf: None, rgbah: None, key: [0; 2] })
}

fn parse_cam(v: &Value) -> Option<CameraDesc> {
    if v.is_null() {
        return None;
    }
    if v.is_array() {
        // a bare matrix
        let m: M4 = serde_json::from_value(v.clone()).ok()?;
        return Some(CameraDesc { matrix: m, lens_mm: 50.0, sensor_width_mm: 36.0, sensor_height_mm: None, sensor_fit: String::new(), shift_x: 0.0, shift_y: 0.0, clip_start: 0.1, dof: None });
    }
    serde_json::from_value(v.clone()).ok()
}

fn parse_tracks(v: &Value, obj_names: &HashMap<String, usize>, mesh_names: &HashMap<String, usize>, mat_names: &HashMap<String, usize>, warnings: &mut Vec<String>) -> Vec<FrameTrack> {
    // accepted: {"frames": [ {...}, ... ]} or {"frames": {"208": {...}}} or a bare list
    let fv0 = match v.get("per_frame") {
        Some(x) => x,
        None => match v.get("frames") {
            Some(Value::Array(a)) if a.first().map_or(false, |x| x.is_object()) => v.get("frames").unwrap(),
            Some(Value::Object(_)) => v.get("frames").unwrap(),
            _ => v,
        },
    };
    let list: Vec<(Option<i32>, &Value)> = match fv0 {
        Value::Array(a) => a.iter().map(|x| (None, x)).collect(),
        Value::Object(o) => o.iter().map(|(k, x)| (k.parse().ok(), x)).collect(),
        _ => vec![],
    };
    let mut out = Vec::new();
    for (k, fv) in list {
        let frame = fv.get("frame").and_then(|x| x.as_i64()).map(|x| x as i32).or(k).unwrap_or(0);
        let cam = match fv.get("camera").and_then(parse_cam) {
            Some(c) => c,
            None => {
                warnings.push(format!("tracks: frame {frame} has no camera"));
                continue;
            }
        };
        let pick = |keys: &[&str]| -> Option<CameraDesc> {
            for kk in keys {
                if let Some(x) = fv.get(*kk).or(fv.get("camera").and_then(|c| c.get(*kk))) {
                    // the frame's camera with this matrix (and lens, when given)
                    let m: Option<M4> = if x.is_array() { serde_json::from_value(x.clone()).ok() } else { x.get("matrix").and_then(|m| serde_json::from_value(m.clone()).ok()) };
                    if let Some(m) = m {
                        let mut c = cam.clone();
                        c.matrix = m;
                        if let Some(l) = x.get("lens_mm").and_then(|l| l.as_f64()) {
                            c.lens_mm = l as f32;
                        }
                        return Some(c);
                    }
                }
            }
            None
        };
        let cam_prev = pick(&["camera_prev", "camera_open", "camera_minus", "prev", "shutter_open", "matrix_prev"]);
        let cam_next = pick(&["camera_next", "camera_close", "camera_plus", "next", "shutter_close", "matrix_next"]);
        let mut objs = Vec::new();
        let ov: Vec<(Option<String>, &Value)> = match fv.get("objects") {
            Some(Value::Array(a)) => a.iter().map(|x| (None, x)).collect(),
            Some(Value::Object(o)) => o.iter().map(|(k, x)| (Some(k.clone()), x)).collect(),
            _ => vec![],
        };
        for (key, o) in ov {
            let id = o.get("object").or(o.get("index")).or(o.get("name")).cloned();
            let idx = match (&id, &key) {
                (Some(Value::Number(n)), _) => n.as_u64().map(|x| x as usize),
                (Some(Value::String(s)), _) => obj_names.get(s).copied(),
                (None, Some(k)) => k.parse::<usize>().ok().or(obj_names.get(k).copied()),
                _ => None,
            };
            let Some(idx) = idx else {
                warnings.push(format!("tracks: frame {frame}: unknown object {:?}", id.or(key.map(Value::String))));
                continue;
            };
            let mesh = match o.get("mesh") {
                Some(Value::Number(n)) => n.as_u64().map(|x| x as usize),
                Some(Value::String(s)) => mesh_names.get(s).copied(),
                _ => None,
            };
            let materials = o.get("materials").and_then(|m| m.as_array()).map(|a| {
                a.iter()
                    .map(|x| match x {
                        Value::Number(n) => n.as_u64().map(|v| v as usize),
                        Value::String(s) => mat_names.get(s).copied(),
                        _ => None,
                    })
                    .collect()
            });
            objs.push(ObjOverride {
                object: idx,
                matrix: o.get("matrix").and_then(|m| serde_json::from_value(m.clone()).ok()),
                visible: o.get("visible").and_then(|x| x.as_bool()),
                mesh,
                materials,
            });
        }
        let idx_map = |key: &str| -> Vec<(usize, Value)> {
            match fv.get(key) {
                Some(Value::Object(o)) => o.iter().filter_map(|(k, x)| k.parse::<usize>().ok().map(|i| (i, x.clone()))).collect(),
                _ => vec![],
            }
        };
        let (materials, lights) = (idx_map("materials"), idx_map("lights"));
        out.push(FrameTrack { frame, camera: cam, cam_prev, cam_next, objects: objs, materials, lights });
    }
    out.sort_by_key(|t| t.frame);
    out
}

impl Scene {
    pub fn load(dir: &Path) -> Result<Scene, String> {
        let sj = std::fs::read_to_string(dir.join("scene.json")).map_err(|e| format!("{}: {e}", dir.join("scene.json").display()))?;
        let json: SceneJson = serde_json::from_str(&sj).map_err(|e| format!("scene.json: {e}"))?;
        let mut warnings = Vec::new();
        if json.version != 0 {
            warnings.push(format!("scene.json version {} (reader is v0)", json.version));
        }
        let bin = std::fs::read(dir.join("geom.bin")).map_err(|e| format!("{}: {e}", dir.join("geom.bin").display()))?;
        let mut meshes = Vec::with_capacity(json.meshes.len());
        for (mi, m) in json.meshes.iter().enumerate() {
            let pos: Vec<f32> = rd(&bin, m.positions, 3, "positions")?;
            let nv = m.positions.count;
            let nrm: Vec<f32> = if m.normals.count == nv { rd(&bin, m.normals, 3, "normals")? } else { vec![] };
            let uv: Vec<f32> = if m.uv0.count == nv { rd(&bin, m.uv0, 2, "uv0")? } else { vec![0.0; nv * 2] };
            // indices: count may be u32 values or triangles; decide by tri_material's count
            let ntri_hint = m.tri_material.count;
            let idx_vals = if ntri_hint > 0 && m.indices.count == ntri_hint { ntri_hint * 3 } else { m.indices.count };
            let idx: Vec<u32> = rd(&bin, ArrRef { offset: m.indices.offset, count: idx_vals }, 1, "indices")?;
            let ntri = idx.len() / 3;
            let tmat: Vec<u16> = if m.tri_material.count == ntri { rd(&bin, m.tri_material, 1, "tri_material")? } else { vec![0; ntri] };
            if let Some(bad) = idx.iter().find(|&&i| i as usize >= nv) {
                return Err(format!("mesh {mi} '{}': index {bad} >= {nv} vertices", m.name));
            }
            let mut nrm3: Vec<[f32; 3]> = nrm.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let pos3: Vec<[f32; 3]> = pos.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            if nrm3.len() != nv {
                nrm3 = face_normals(&pos3, &idx);
                warnings.push(format!("mesh '{}': no normals, flat normals made", m.name));
            }
            let mut attrs = Vec::new();
            for (name, a) in &m.attributes {
                if a.count != nv || !(1..=4).contains(&a.components) {
                    return Err(format!("mesh {mi} '{}': attribute '{name}' has {} values of {} floats for {nv} vertices", m.name, a.count, a.components));
                }
                attrs.push(Attr { name: name.clone(), comps: a.components, data: rd(&bin, ArrRef { offset: a.offset, count: a.count }, a.components, name)? });
            }
            meshes.push(Mesh {
                attrs,
                uv0_name: m.uv0_name.clone(),
                name: m.name.clone(),
                pos: pos3,
                nrm: nrm3,
                uv: uv.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
                idx,
                tmat,
                mirrored: false,
            });
        }
        let name_map = |names: Vec<&String>| -> HashMap<String, usize> { names.into_iter().enumerate().map(|(i, n)| (n.clone(), i)).collect() };
        let mesh_names = name_map(json.meshes.iter().map(|m| &m.name).collect());
        let mat_names = name_map(json.materials.iter().map(|m| &m.name).collect());
        let obj_names = name_map(json.objects.iter().map(|m| &m.name).collect());
        let mesh_of: Vec<Option<usize>> = json.objects.iter().map(|o| resolve(&o.mesh, &mesh_names).filter(|&i| i < meshes.len())).collect();
        let mats_of: Vec<Vec<Option<usize>>> = json.objects.iter().map(|o| o.materials.iter().map(|m| resolve(m, &mat_names).filter(|&i| i < json.materials.len())).collect()).collect();

        // textures (in parallel: decoding PNG/JPEG is the slow part)
        let mut tex_index = HashMap::new();
        for (i, t) in json.textures.iter().enumerate() {
            tex_index.insert(t.file.clone(), i);
        }
        let textures: Vec<Result<Texture, String>> = std::thread::scope(|s| {
            let hs: Vec<_> = json
                .textures
                .iter()
                .map(|t| {
                    let p = dir.join(&t.file);
                    let srgb = !t.colorspace.to_ascii_lowercase().contains("non");
                    s.spawn(move || match load_image(&p, srgb) {
                        Ok(t) if t.w.max(t.h) > TEX_MAX => Err(format!("{} is {} x {} points, more than the GPU's {TEX_MAX} a side: make it smaller", p.display(), t.w, t.h)),
                        t => t,
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut texs = Vec::new();
        for (i, t) in textures.into_iter().enumerate() {
            match t {
                Ok(t) => texs.push(t),
                Err(e) => {
                    warnings.push(format!("texture {i}: {e} (grey used)"));
                    texs.push(Texture { w: 1, h: 1, srgb: false, rgba8: Some(vec![128, 128, 128, 255]), rgbaf: None, rgbah: None, key: [0; 2] });
                }
            }
        }
        let tracks = match std::fs::read_to_string(dir.join("tracks.json")) {
            Ok(s) => {
                let v: Value = serde_json::from_str(&s).map_err(|e| format!("tracks.json: {e}"))?;
                sane(&v, "tracks.json")?;
                parse_tracks(&v, &obj_names, &mesh_names, &mat_names, &mut warnings)
            }
            Err(e) => return Err(format!("tracks.json: {e}")),
        };
        let (mut mesh_of, mut tracks) = (mesh_of, tracks);
        mirror_meshes(&json, &mut meshes, &mut mesh_of, &mut tracks);
        let sky = match &json.world.sky {
            Some(f) => match read_exr_rgba(&dir.join(f)) {
                Ok(e) => Some(e),
                Err(e) => {
                    warnings.push(format!("sky: {e} (no sky)"));
                    None
                }
            },
            None => None,
        };
        let lut = (|| -> Result<Option<Lut>, String> { Ok(match &json.color.lut {
            Some(f) => {
                let p = dir.join(f);
                let (n, rgba) = match read_cube(&p) {
                    Ok(x) => x,
                    Err(e) => {
                        warnings.push(format!("LUT: {e} (plain sRGB used)"));
                        return Ok(None);
                    }
                };
                let mut sh = json.color.shaper.clone();
                if let Ok(t) = std::fs::read_to_string(p.with_extension("json")) {
                    if let Ok(v) = serde_json::from_str::<Value>(&t) {
                        if let Some(x) = v.get("shaper") {
                            sh = x.clone();
                        }
                    }
                }
                Some(Lut { n, rgba, shaper: parse_shaper(&sh) })
            }
            None => None,
        }) })()?;
        let raw: Value = serde_json::from_str(&sj).map_err(|e| format!("scene.json: {e}"))?;
        sane(&raw, "scene.json")?;
        let raw_materials = raw.get("materials").and_then(|m| m.as_array()).cloned().unwrap_or_default();
        Ok(Scene { json, meshes, mesh_of, mats_of, textures: texs, tex_index, tracks, sky, lut, warnings, raw_materials })
    }

    pub fn tex_id(&self, r: &Option<IdRef>) -> i32 {
        match r {
            Some(IdRef::Idx(i)) if *i < self.textures.len() => *i as i32,
            Some(IdRef::Name(s)) => self.tex_index.get(s).map(|&i| i as i32).unwrap_or(-1),
            Some(IdRef::Slot { tex }) if *tex < self.textures.len() => *tex as i32,
            _ => -1,
        }
    }
}

/// An object whose matrix mirrors (negative determinant) shows a copy of its mesh with every triangle wound the other way round. In the world, where
/// the renderer reads a triangle's side from its winding, that is Blender's front again: for the light, the culling and the light points alike.
fn mirror_meshes(json: &SceneJson, meshes: &mut Vec<Mesh>, mesh_of: &mut [Option<usize>], tracks: &mut [FrameTrack]) {
    let mirrors = |m: &M4| glam::DMat3::from_cols_array(&[m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]].map(|x| x as f64)).determinant() < 0.0;
    let mut turned: HashMap<usize, usize> = HashMap::new();
    let mut turn = |mi: usize| *turned.entry(mi).or_insert_with(|| {
        let mut c = meshes[mi].clone();
        c.idx.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        c.mirrored = true;
        c.name += " (mirrored)";
        meshes.push(c);
        meshes.len() - 1
    });
    let plain = mesh_of.to_vec();
    let base: Vec<bool> = json.objects.iter().map(|o| mirrors(&o.matrix)).collect();
    for (m, _) in mesh_of.iter_mut().zip(&base).filter(|x| *x.1) {
        *m = m.map(&mut turn);
    }
    for ov in tracks.iter_mut().flat_map(|t| &mut t.objects).filter(|o| o.object < base.len()) {
        let now = ov.matrix.as_ref().map_or(base[ov.object], mirrors);
        if ov.mesh.is_some() || now != base[ov.object] {
            let m = ov.mesh.filter(|&m| m < json.meshes.len()).or(plain[ov.object]);
            ov.mesh = if now { m.map(&mut turn) } else { m };
        }
    }
}

/// Every number fits a 32-bit float and is one a scene can hold (below 1e12): anything else is an error with its place.
fn sane(v: &Value, at: &str) -> Result<(), String> {
    match v {
        Value::Number(n) if n.as_f64().is_none_or(|x| !(x.abs() < 1e12)) => Err(format!("{at}: {n} is not a sane number")),
        Value::Array(a) => a.iter().enumerate().try_for_each(|(i, x)| match x {
            Value::Number(n) if n.as_f64().is_some_and(|x| x.abs() < 1e12) => Ok(()),
            _ => sane(x, &format!("{at}[{i}]")),
        }),
        Value::Object(o) => o.iter().try_for_each(|(k, x)| match x {
            Value::Number(n) if n.as_f64().is_some_and(|x| x.abs() < 1e12) => Ok(()),
            Value::String(_) | Value::Bool(_) | Value::Null => Ok(()),
            _ => sane(x, &format!("{at}.{k}")),
        }),
        _ => Ok(()),
    }
}

fn face_normals(pos: &[[f32; 3]], idx: &[u32]) -> Vec<[f32; 3]> {
    let mut n = vec![[0f32; 3]; pos.len()];
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (glam::Vec3::from(pos[t[0] as usize]), glam::Vec3::from(pos[t[1] as usize]), glam::Vec3::from(pos[t[2] as usize]));
        let f = (b - a).cross(c - a);
        for &i in t {
            let v = glam::Vec3::from(n[i as usize]) + f;
            n[i as usize] = v.into();
        }
    }
    n.into_iter().map(|v| glam::Vec3::from(v).normalize_or(glam::Vec3::Z).into()).collect()
}
