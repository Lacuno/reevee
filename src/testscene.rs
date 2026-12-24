//! A small test scene in format v0: a gable house of boxes, a roof of instanced tiles, a glazed window,
//! a ground plane, a sun with an angle, a gradient sky EXR and an identity LUT. 48 frames orbiting the house.
use glam::Vec3;
use serde_json::json;
use std::path::Path;

#[derive(Default)]
struct MeshB {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    idx: Vec<u32>,
    tmat: Vec<u16>,
}
impl MeshB {
    fn quad(&mut self, p: [Vec3; 4], uvs: [[f32; 2]; 4], slot: u16) {
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        let b = self.pos.len() as u32;
        for k in 0..4 {
            self.pos.push(p[k].into());
            self.nrm.push(n.into());
            self.uv.push(uvs[k]);
        }
        self.idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        self.tmat.extend_from_slice(&[slot, slot]);
    }
    fn tri(&mut self, p: [Vec3; 3], slot: u16) {
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        let b = self.pos.len() as u32;
        for k in 0..3 {
            self.pos.push(p[k].into());
            self.nrm.push(n.into());
            self.uv.push([p[k].x * 0.5, p[k].z * 0.5]);
        }
        self.idx.extend_from_slice(&[b, b + 1, b + 2]);
        self.tmat.push(slot);
    }
    /// axis-aligned box, CCW outward faces, UVs in metres / uvs
    fn boxm(&mut self, lo: Vec3, hi: Vec3, slot: u16, uvs: f32) {
        let c = |x: f32, y: f32, z: f32| Vec3::new(if x > 0.0 { hi.x } else { lo.x }, if y > 0.0 { hi.y } else { lo.y }, if z > 0.0 { hi.z } else { lo.z });
        let s = hi - lo;
        let u = |a: f32, b: f32| [[0.0, 0.0], [a / uvs, 0.0], [a / uvs, b / uvs], [0.0, b / uvs]];
        self.quad([c(0., 0., 0.), c(1., 0., 0.), c(1., 0., 1.), c(0., 0., 1.)], u(s.x, s.z), slot); // -Y
        self.quad([c(1., 1., 0.), c(0., 1., 0.), c(0., 1., 1.), c(1., 1., 1.)], u(s.x, s.z), slot); // +Y
        self.quad([c(1., 0., 0.), c(1., 1., 0.), c(1., 1., 1.), c(1., 0., 1.)], u(s.y, s.z), slot); // +X
        self.quad([c(0., 1., 0.), c(0., 0., 0.), c(0., 0., 1.), c(0., 1., 1.)], u(s.y, s.z), slot); // -X
        self.quad([c(0., 0., 1.), c(1., 0., 1.), c(1., 1., 1.), c(0., 1., 1.)], u(s.x, s.y), slot); // +Z
        self.quad([c(0., 1., 0.), c(1., 1., 0.), c(1., 0., 0.), c(0., 0., 0.)], u(s.x, s.y), slot); // -Z
    }
}

fn mat_trs(t: Vec3, rot_x: f32) -> [f32; 16] {
    let (s, c) = rot_x.sin_cos();
    // rotation about X, then translation; row-major
    [1.0, 0.0, 0.0, t.x, 0.0, c, -s, t.y, 0.0, s, c, t.z, 0.0, 0.0, 0.0, 1.0]
}
fn ident() -> [f32; 16] {
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
}
fn look_at(eye: Vec3, target: Vec3) -> [f32; 16] {
    let z = (eye - target).normalize();
    let x = Vec3::Z.cross(z).normalize();
    let y = z.cross(x);
    [x.x, y.x, z.x, eye.x, x.y, y.y, z.y, eye.y, x.z, y.z, z.z, eye.z, 0.0, 0.0, 0.0, 1.0]
}

pub fn write(out: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut meshes: Vec<(String, MeshB)> = Vec::new();
    // 0 ground: 200 m, two triangles, checker texture
    let mut g = MeshB::default();
    let e = 100.0;
    g.quad([Vec3::new(-e, -e, 0.0), Vec3::new(e, -e, 0.0), Vec3::new(e, e, 0.0), Vec3::new(-e, e, 0.0)], [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], 0);
    meshes.push(("ground".into(), g));
    // 1 house body: walls with a window opening in the front (y = -3), a floor, a gable
    let mut hb = MeshB::default();
    let (wx, wy, wz, t) = (4.0f32, 3.0f32, 3.0f32, 0.25f32);
    hb.boxm(Vec3::new(-wx, -wy, 0.0), Vec3::new(-0.6, -wy + t, wz), 0, 1.0);
    hb.boxm(Vec3::new(0.6, -wy, 0.0), Vec3::new(wx, -wy + t, wz), 0, 1.0);
    hb.boxm(Vec3::new(-0.6, -wy, 0.0), Vec3::new(0.6, -wy + t, 1.0), 0, 1.0);
    hb.boxm(Vec3::new(-0.6, -wy, 2.2), Vec3::new(0.6, -wy + t, wz), 0, 1.0);
    hb.boxm(Vec3::new(-wx, wy - t, 0.0), Vec3::new(wx, wy, wz), 0, 1.0);
    hb.boxm(Vec3::new(-wx, -wy + t, 0.0), Vec3::new(-wx + t, wy - t, wz), 0, 1.0);
    hb.boxm(Vec3::new(wx - t, -wy + t, 0.0), Vec3::new(wx, wy - t, wz), 0, 1.0);
    hb.boxm(Vec3::new(-wx + t, -wy + t, 0.0), Vec3::new(wx - t, wy - t, 0.05), 1, 1.0); // floor
    hb.boxm(Vec3::new(-wx, -wy, wz), Vec3::new(wx, wy, wz + 0.2), 0, 1.0); // ceiling slab
    // gable ends (triangles) and the roof deck under the tiles
    let rh = 2.5f32;
    for &x in &[-wx, wx] {
        let s = if x > 0.0 { 1.0 } else { -1.0 };
        let (a, b, c) = (Vec3::new(x, -wy, wz + 0.2), Vec3::new(x, wy, wz + 0.2), Vec3::new(x, 0.0, wz + 0.2 + rh));
        if s > 0.0 { hb.tri([a, b, c], 0) } else { hb.tri([b, a, c], 0) }
    }
    let ov = 0.5f32;
    let ridge = Vec3::new(0.0, 0.0, wz + 0.2 + rh);
    for &side in &[-1.0f32, 1.0] {
        let eave = Vec3::new(0.0, side * (wy + ov), wz + 0.2 - rh * ov / wy);
        let p = [Vec3::new(-wx - 0.3, eave.y, eave.z), Vec3::new(wx + 0.3, eave.y, eave.z), Vec3::new(wx + 0.3, 0.0, ridge.z), Vec3::new(-wx - 0.3, 0.0, ridge.z)];
        if side < 0.0 { hb.quad(p, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], 2) } else { hb.quad([p[1], p[0], p[3], p[2]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], 2) }
    }
    meshes.push(("house".into(), hb));
    // 2 one roof tile (bevelled box: a box plus a nose)
    let mut tl = MeshB::default();
    tl.boxm(Vec3::new(-0.15, -0.21, 0.0), Vec3::new(0.15, 0.21, 0.018), 0, 0.3);
    tl.boxm(Vec3::new(-0.04, -0.21, 0.018), Vec3::new(0.04, 0.21, 0.035), 0, 0.3);
    meshes.push(("tile".into(), tl));
    // 3 glass pane
    let mut gl = MeshB::default();
    gl.boxm(Vec3::new(-0.6, -wy + 0.10, 1.0), Vec3::new(0.6, -wy + 0.11, 2.2), 0, 1.0);
    meshes.push(("glass".into(), gl));
    // 4 window frame (dark)
    let mut fr = MeshB::default();
    let ft = 0.06;
    fr.boxm(Vec3::new(-0.6, -wy + 0.08, 1.0), Vec3::new(0.6, -wy + 0.13, 1.0 + ft), 0, 1.0);
    fr.boxm(Vec3::new(-0.6, -wy + 0.08, 2.2 - ft), Vec3::new(0.6, -wy + 0.13, 2.2), 0, 1.0);
    fr.boxm(Vec3::new(-0.6, -wy + 0.08, 1.0), Vec3::new(-0.6 + ft, -wy + 0.13, 2.2), 0, 1.0);
    fr.boxm(Vec3::new(0.6 - ft, -wy + 0.08, 1.0), Vec3::new(0.6, -wy + 0.13, 2.2), 0, 1.0);
    fr.boxm(Vec3::new(-0.02, -wy + 0.08, 1.0), Vec3::new(0.02, -wy + 0.13, 2.2), 0, 1.0);
    meshes.push(("frame".into(), fr));

    // geom.bin
    let mut bin: Vec<u8> = Vec::new();
    let mut mjson = Vec::new();
    for (name, m) in &meshes {
        let mut put = |b: &[u8]| -> usize {
            let off = bin.len();
            bin.extend_from_slice(b);
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            off
        };
        let po = put(bytemuck::cast_slice(&m.pos));
        let no = put(bytemuck::cast_slice(&m.nrm));
        let uo = put(bytemuck::cast_slice(&m.uv));
        let io = put(bytemuck::cast_slice(&m.idx));
        let to = put(bytemuck::cast_slice(&m.tmat));
        let nv = m.pos.len();
        mjson.push(json!({"name": name, "positions": [po, nv], "normals": [no, nv], "uv0": [uo, nv], "indices": [io, m.idx.len()], "tri_material": [to, m.tmat.len()]}));
    }
    std::fs::write(out.join("geom.bin"), &bin).map_err(|e| e.to_string())?;

    // textures: a ground checker (sRGB) and a tile colour variation (sRGB)
    std::fs::create_dir_all(out.join("tex")).map_err(|e| e.to_string())?;
    let mut ck = image::RgbaImage::new(256, 256);
    for (x, y, p) in ck.enumerate_pixels_mut() {
        let c = ((x / 32) + (y / 32)) % 2 == 0;
        *p = if c { image::Rgba([96, 128, 60, 255]) } else { image::Rgba([120, 150, 72, 255]) };
    }
    ck.save(out.join("tex/ground.png")).map_err(|e| e.to_string())?;

    let materials = json!([
        {"name": "ground", "base_color": [1.0, 1.0, 1.0, 1.0], "base_color_tex": 0, "roughness": 0.9, "ior": 1.5},
        {"name": "plaster", "base_color": [0.75, 0.72, 0.66, 1.0], "roughness": 0.8, "ior": 1.5},
        {"name": "floor", "base_color": [0.35, 0.25, 0.18, 1.0], "roughness": 0.5, "ior": 1.5},
        {"name": "deck", "base_color": [0.3, 0.25, 0.2, 1.0], "roughness": 0.8, "ior": 1.5},
        {"name": "tile", "base_color": [0.45, 0.12, 0.06, 1.0], "roughness": 0.55, "ior": 1.5},
        {"name": "glass", "base_color": [0.95, 0.97, 0.97, 1.0], "roughness": 0.0, "ior": 1.5, "transmission": 1.0},
        {"name": "frame", "base_color": [0.08, 0.08, 0.08, 1.0], "roughness": 0.4, "ior": 1.5}
    ]);
    let mut objects = vec![
        json!({"name": "Ground", "mesh": 0, "materials": [0], "matrix": ident(), "visible": true, "cast_shadow": true, "is_subject": false}),
        json!({"name": "House", "mesh": 1, "materials": [1, 2, 3], "matrix": ident(), "visible": true, "cast_shadow": true, "is_subject": true}),
        json!({"name": "Glass", "mesh": 3, "materials": [5], "matrix": ident(), "visible": true, "cast_shadow": true, "is_subject": true}),
        json!({"name": "Frame", "mesh": 4, "materials": [6], "matrix": ident(), "visible": true, "cast_shadow": true, "is_subject": true}),
    ];
    // tiles on both slopes, each row lapping the one below
    let slope = (rh / wy).atan();
    let len = ((wy + ov).powi(2) + (rh * (wy + ov) / wy).powi(2)).sqrt();
    let rows = (len / 0.34).floor() as i32;
    let mut nt = 0;
    for &side in &[-1.0f32, 1.0] {
        for r in 0..rows {
            let s = 0.21 + r as f32 * 0.34;
            let y = side * ((wy + ov) - s * slope.cos());
            let z = (wz + 0.2 - rh * ov / wy) + s * slope.sin() + 0.02 + 0.012 * ((r % 2) as f32);
            let ang = if side < 0.0 { slope } else { -slope };
            let n = 29;
            for k in 0..n {
                let x = -wx - 0.15 + k as f32 * 0.3 + if r % 2 == 1 { 0.15 } else { 0.0 };
                objects.push(json!({"name": format!("Tile.{side}.{r}.{k}"), "mesh": 2, "materials": [4], "matrix": mat_trs(Vec3::new(x, y, z), ang), "visible": true, "cast_shadow": true, "is_subject": true}));
                nt += 1;
            }
        }
    }
    let (az, el) = (30f32.to_radians(), 35f32.to_radians());
    let sd = Vec3::new(el.cos() * az.sin(), -el.cos() * az.cos(), el.sin()); // toward the sun
    let sun_m = look_at(sd * 100.0, Vec3::ZERO); // local +Z toward the sun
    let scene = json!({
        "version": 0, "film": "testscene", "pass": "T01", "frames": [0, 47], "fps": 25, "res": [1280, 720], "samples": 16, "shutter": 0.5,
        "meshes": mjson, "materials": materials,
        "textures": [{"file": "tex/ground.png", "colorspace": "sRGB"}],
        "objects": objects,
        "lights": [{"name": "Sun", "type": "SUN", "color": [1.0, 0.96, 0.9], "energy": 3.4, "matrix": sun_m, "angle": 3f32.to_radians(), "shadow": true}],
        "world": {"sky": "sky.exr", "sky_strength": 1.0, "sun": 0},
        "color": {"view_transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0, "lut": "view_lut.cube", "shaper": {"type": "srgb"}}
    });
    std::fs::write(out.join("scene.json"), serde_json::to_string_pretty(&scene).unwrap()).map_err(|e| e.to_string())?;

    // tracks: an orbit, 48 frames, with the camera at +-shutter/2
    let cam_at = |f: f32| {
        let a = (f / 48.0) * 1.2 - 0.6 - std::f32::consts::FRAC_PI_2;
        let eye = Vec3::new(16.0 * a.cos(), 16.0 * a.sin(), 3.5 + f * 0.03);
        json!({"matrix": look_at(eye, Vec3::new(0.0, 0.0, 2.6)), "lens_mm": 35.0, "sensor_width_mm": 36.0, "sensor_fit": "AUTO", "shift_x": 0.0, "shift_y": 0.0, "clip_start": 0.1, "clip_end": 1000.0})
    };
    let frames: Vec<_> = (0..48).map(|f| json!({"frame": f, "camera": cam_at(f as f32), "camera_prev": cam_at(f as f32 - 0.25), "camera_next": cam_at(f as f32 + 0.25), "objects": []})).collect();
    std::fs::write(out.join("tracks.json"), serde_json::to_string(&json!({"frames": frames})).unwrap()).map_err(|e| e.to_string())?;

    // sky: gradient equirect, linear
    let (sw, sh) = (512usize, 256usize);
    exr::prelude::write_rgb_file(out.join("sky.exr"), sw, sh, |_x, y| {
        let v = 1.0 - (y as f32 + 0.5) / sh as f32; // 0 bottom .. 1 top
        let el = (v - 0.5) * std::f32::consts::PI;
        if el < 0.0 {
            (0.12f32, 0.11f32, 0.09f32)
        } else {
            let k = (el / std::f32::consts::FRAC_PI_2).powf(0.5);
            let hz = Vec3::new(0.85, 0.9, 1.0);
            let zn = Vec3::new(0.18, 0.35, 0.85);
            let c = hz.lerp(zn, k);
            (c.x, c.y, c.z)
        }
    })
    .map_err(|e| e.to_string())?;
    // identity LUT (33^3)
    let n = 33;
    let mut s = String::from("TITLE \"identity\"\nLUT_3D_SIZE 33\n");
    for b in 0..n {
        for g in 0..n {
            for r in 0..n {
                let f = |v: i32| v as f32 / (n - 1) as f32;
                s.push_str(&format!("{:.6} {:.6} {:.6}\n", f(r), f(g), f(b)));
            }
        }
    }
    std::fs::write(out.join("view_lut.cube"), s).map_err(|e| e.to_string())?;
    std::fs::write(out.join("report.txt"), format!("testscene: {} meshes, {} objects ({} tiles), 1 sun, gradient sky, identity LUT\n", meshes.len(), 4 + nt, nt)).map_err(|e| e.to_string())?;
    println!("testscene: {} meshes, {} tiles, written to {}", meshes.len(), nt, out.display());
    Ok(())
}
