//! `reevee testscene`: writes a small scene to try things with (format v0): a gable house of boxes, a roof of instanced
//! tiles, a glazed window, a ground plane, a sun, a gradient sky and a table of colours that changes nothing. 48 frames
//! around the house.
use glam::Vec3;
use serde_json::{Value, json};
use std::f32::consts::{FRAC_PI_2, PI};
use std::path::Path;

// the house in metres
const HALF_LENGTH: f32 = 4.0;
const HALF_WIDTH: f32 = 3.0;
const WALL_HEIGHT: f32 = 3.0;
const WALL_THICKNESS: f32 = 0.25;
const SLAB_THICKNESS: f32 = 0.2;
/// The ridge above the slab.
const ROOF_HEIGHT: f32 = 2.5;
/// How far the eaves stand out.
const EAVES_OVERHANG: f32 = 0.5;
const TILE_LENGTH: f32 = 0.34;
const TILE_WIDTH: f32 = 0.3;
const FRAME_COUNT: i32 = 48;

/// The meshes by their numbers in the scene.
const GROUND_MESH: usize = 0;
const HOUSE_MESH: usize = 1;
const TILE_MESH: usize = 2;
const GLASS_MESH: usize = 3;
const WINDOW_FRAME_MESH: usize = 4;

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];
const WHOLE_PICTURE_UVS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

/// `arguments`: --out DIR.
pub fn write_test_scene(arguments: &[String]) -> Result<(), String> {
    let out_index = arguments.iter().position(|argument| argument == "--out");
    let folder = out_index
        .and_then(|argument_index| arguments.get(argument_index + 1))
        .map_or("testscene", |folder| folder.as_str());
    let folder = Path::new(folder);
    std::fs::create_dir_all(folder.join("tex")).map_err(|error| error.to_string())?;
    let meshes = [
        ("ground", new_ground()),
        ("house", new_house()),
        ("tile", new_roof_tile()),
        ("glass", new_glass_pane()),
        ("frame", new_window_frame()),
    ];
    let mesh_descriptions = write_geometry(&folder.join("geom.bin"), &meshes)?;
    write_checker(&folder.join("tex/ground.png"))?;
    let mut objects = vec![
        describe_object("Ground", GROUND_MESH, &[0], IDENTITY, false),
        describe_object("House", HOUSE_MESH, &[1, 2, 3], IDENTITY, true),
        describe_object("Glass", GLASS_MESH, &[5], IDENTITY, true),
        describe_object("Frame", WINDOW_FRAME_MESH, &[6], IDENTITY, true),
    ];
    let untiled_object_count = objects.len();
    add_roof_tiles(&mut objects);
    let tile_count = objects.len() - untiled_object_count;
    let scene = describe_scene(mesh_descriptions, &objects);
    let scene = serde_json::to_string_pretty(&scene).unwrap();
    write_file(&folder.join("scene.json"), scene.as_bytes())?;
    write_file(&folder.join("tracks.json"), camera_track().to_string().as_bytes())?;
    write_sky(&folder.join("sky.exr"))?;
    write_file(&folder.join("view_lut.cube"), unchanged_colors().as_bytes())?;
    let report = format!(
        "testscene: {} meshes, {} objects ({tile_count} tiles), 1 sun, gradient sky, identity LUT\n",
        meshes.len(),
        objects.len()
    );
    write_file(&folder.join("report.txt"), report.as_bytes())?;
    println!(
        "testscene: {} meshes, {tile_count} tiles, written to {}",
        meshes.len(),
        folder.display()
    );
    Ok(())
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|error| error.to_string())
}

#[derive(Default)]
struct MeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    material_slots: Vec<u16>,
}

impl MeshBuilder {
    /// A flat face with three or four corners, counted so that its front is where they run against the clock.
    fn add_face(&mut self, corners: &[Vec3], uvs: &[[f32; 2]], material_slot: u16) {
        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalize();
        let first_vertex = self.positions.len() as u32;
        for (corner, uv) in corners.iter().zip(uvs) {
            self.positions.push((*corner).into());
            self.normals.push(normal.into());
            self.uvs.push(*uv);
        }
        for second_corner in 1..corners.len() as u32 - 1 {
            self.indices.extend([
                first_vertex,
                first_vertex + second_corner,
                first_vertex + second_corner + 1,
            ]);
            self.material_slots.push(material_slot);
        }
    }

    /// Between two corners, its sides along the axes. A picture covers so many metres.
    fn add_box(&mut self, low_corner: Vec3, high_corner: Vec3, material_slot: u16, picture_metres: f32) {
        let corner_at = |is_high: [u8; 3]| {
            let coordinate_on = |axis: usize| {
                if is_high[axis] == 1 {
                    high_corner[axis]
                } else {
                    low_corner[axis]
                }
            };
            Vec3::new(coordinate_on(0), coordinate_on(1), coordinate_on(2))
        };
        let box_size = high_corner - low_corner;
        for (corners, width, height) in [
            ([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], box_size.x, box_size.z), // front (-Y)
            ([[1, 1, 0], [0, 1, 0], [0, 1, 1], [1, 1, 1]], box_size.x, box_size.z), // back
            ([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]], box_size.y, box_size.z), // right
            ([[0, 1, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]], box_size.y, box_size.z), // left
            ([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], box_size.x, box_size.y), // top
            ([[0, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0]], box_size.x, box_size.y), // bottom
        ] {
            let (picture_right, picture_top) = (width / picture_metres, height / picture_metres);
            self.add_face(
                &corners.map(corner_at),
                &[
                    [0.0, 0.0],
                    [picture_right, 0.0],
                    [picture_right, picture_top],
                    [0.0, picture_top],
                ],
                material_slot,
            );
        }
    }
}

/// 200 m, with a picture of 2 m.
fn new_ground() -> MeshBuilder {
    const HALF_SIZE: f32 = 100.0;
    let mut mesh = MeshBuilder::default();
    mesh.add_face(
        &[
            Vec3::new(-HALF_SIZE, -HALF_SIZE, 0.0),
            Vec3::new(HALF_SIZE, -HALF_SIZE, 0.0),
            Vec3::new(HALF_SIZE, HALF_SIZE, 0.0),
            Vec3::new(-HALF_SIZE, HALF_SIZE, 0.0),
        ],
        &[[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]],
        0,
    );
    mesh
}

/// Walls with an opening for a window in the front (-Y), a floor, a slab, the gables and the deck under the tiles.
fn new_house() -> MeshBuilder {
    const WALL_SLOT: u16 = 0;
    const FLOOR_SLOT: u16 = 1;
    const DECK_SLOT: u16 = 2;
    let (half_length, half_width, wall_height, wall_thickness) = (HALF_LENGTH, HALF_WIDTH, WALL_HEIGHT, WALL_THICKNESS);
    let (inner_length, inner_width) = (half_length - wall_thickness, half_width - wall_thickness);
    let mut mesh = MeshBuilder::default();
    for (low_corner, high_corner, material_slot) in [
        // the front: left of the window, right of it, below, above
        (
            [-half_length, -half_width, 0.0],
            [-0.6, -half_width + wall_thickness, wall_height],
            WALL_SLOT,
        ),
        (
            [0.6, -half_width, 0.0],
            [half_length, -half_width + wall_thickness, wall_height],
            WALL_SLOT,
        ),
        (
            [-0.6, -half_width, 0.0],
            [0.6, -half_width + wall_thickness, 1.0],
            WALL_SLOT,
        ),
        (
            [-0.6, -half_width, 2.2],
            [0.6, -half_width + wall_thickness, wall_height],
            WALL_SLOT,
        ),
        // the back and the two ends
        (
            [-half_length, inner_width, 0.0],
            [half_length, half_width, wall_height],
            WALL_SLOT,
        ),
        (
            [-half_length, -half_width + wall_thickness, 0.0],
            [-half_length + wall_thickness, inner_width, wall_height],
            WALL_SLOT,
        ),
        (
            [inner_length, -half_width + wall_thickness, 0.0],
            [half_length, inner_width, wall_height],
            WALL_SLOT,
        ),
        (
            [-half_length + wall_thickness, -half_width + wall_thickness, 0.0],
            [inner_length, inner_width, 0.05],
            FLOOR_SLOT,
        ),
        (
            [-half_length, -half_width, wall_height],
            [half_length, half_width, wall_height + SLAB_THICKNESS],
            WALL_SLOT,
        ),
    ] {
        mesh.add_box(Vec3::from(low_corner), Vec3::from(high_corner), material_slot, 1.0);
    }
    let slab_top = wall_height + SLAB_THICKNESS;
    let ridge_height = slab_top + ROOF_HEIGHT;
    for x in [-half_length, half_length] {
        let (front_corner, back_corner, ridge_corner) = (
            Vec3::new(x, -half_width, slab_top),
            Vec3::new(x, half_width, slab_top),
            Vec3::new(x, 0.0, ridge_height),
        );
        let corners = if x > 0.0 {
            [front_corner, back_corner, ridge_corner]
        } else {
            [back_corner, front_corner, ridge_corner]
        };
        let uvs = corners.map(|corner| [corner.x * 0.5, corner.z * 0.5]);
        mesh.add_face(&corners, &uvs, WALL_SLOT);
    }
    let eave_height = slab_top - ROOF_HEIGHT * EAVES_OVERHANG / half_width;
    for slope_side in [-1.0f32, 1.0] {
        let (eave_y, roof_end) = (slope_side * (half_width + EAVES_OVERHANG), half_length + 0.3);
        let [left_eave, right_eave] = [-roof_end, roof_end].map(|x| Vec3::new(x, eave_y, eave_height));
        let [left_ridge, right_ridge] = [-roof_end, roof_end].map(|x| Vec3::new(x, 0.0, ridge_height));
        let corners = if slope_side < 0.0 {
            [left_eave, right_eave, right_ridge, left_ridge]
        } else {
            [right_eave, left_eave, left_ridge, right_ridge]
        };
        mesh.add_face(&corners, &WHOLE_PICTURE_UVS, DECK_SLOT);
    }
    mesh
}

/// A flat box with a rib on it.
fn new_roof_tile() -> MeshBuilder {
    let mut mesh = MeshBuilder::default();
    mesh.add_box(Vec3::new(-0.15, -0.21, 0.0), Vec3::new(0.15, 0.21, 0.018), 0, 0.3);
    mesh.add_box(Vec3::new(-0.04, -0.21, 0.018), Vec3::new(0.04, 0.21, 0.035), 0, 0.3);
    mesh
}

fn new_glass_pane() -> MeshBuilder {
    let mut mesh = MeshBuilder::default();
    mesh.add_box(
        Vec3::new(-0.6, -HALF_WIDTH + 0.10, 1.0),
        Vec3::new(0.6, -HALF_WIDTH + 0.11, 2.2),
        0,
        1.0,
    );
    mesh
}

fn new_window_frame() -> MeshBuilder {
    const BAR_WIDTH: f32 = 0.06;
    let (front, back) = (-HALF_WIDTH + 0.08, -HALF_WIDTH + 0.13);
    let mut mesh = MeshBuilder::default();
    for (left, right, bottom, top) in [
        (-0.6, 0.6, 1.0, 1.0 + BAR_WIDTH),
        (-0.6, 0.6, 2.2 - BAR_WIDTH, 2.2),
        (-0.6, -0.6 + BAR_WIDTH, 1.0, 2.2),
        (0.6 - BAR_WIDTH, 0.6, 1.0, 2.2),
        (-0.02, 0.02, 1.0, 2.2),
    ] {
        mesh.add_box(Vec3::new(left, front, bottom), Vec3::new(right, back, top), 0, 1.0);
    }
    mesh
}

/// Out: the meshes as scene.json names them.
fn write_geometry(path: &Path, meshes: &[(&str, MeshBuilder)]) -> Result<Vec<Value>, String> {
    let mut file_bytes: Vec<u8> = Vec::new();
    let mut append_bytes = |bytes: &[u8]| -> usize {
        let offset = file_bytes.len();
        file_bytes.extend_from_slice(bytes);
        file_bytes.resize(file_bytes.len().next_multiple_of(4), 0);
        offset
    };
    let descriptions = meshes
        .iter()
        .map(|(name, mesh)| {
            let vertex_count = mesh.positions.len();
            json!({
                "name": name,
                "positions": [append_bytes(bytemuck::cast_slice(&mesh.positions)), vertex_count],
                "normals": [append_bytes(bytemuck::cast_slice(&mesh.normals)), vertex_count],
                "uv0": [append_bytes(bytemuck::cast_slice(&mesh.uvs)), vertex_count],
                "indices": [append_bytes(bytemuck::cast_slice(&mesh.indices)), mesh.indices.len()],
                "tri_material": [append_bytes(bytemuck::cast_slice(&mesh.material_slots)), mesh.material_slots.len()],
            })
        })
        .collect();
    write_file(path, &file_bytes)?;
    Ok(descriptions)
}

fn write_checker(path: &Path) -> Result<(), String> {
    let light_or_dark = |x: u32, y: u32| {
        if (x / 32 + y / 32).is_multiple_of(2) {
            image::Rgba([96, 128, 60, 255])
        } else {
            image::Rgba([120, 150, 72, 255])
        }
    };
    image::RgbaImage::from_fn(256, 256, light_or_dark)
        .save(path)
        .map_err(|error| error.to_string())
}

fn describe_object(name: &str, mesh_index: usize, materials: &[usize], matrix: [f32; 16], is_subject: bool) -> Value {
    json!({
        "name": name,
        "mesh": mesh_index,
        "materials": materials,
        "matrix": matrix,
        "visible": true,
        "cast_shadow": true,
        "is_subject": is_subject,
    })
}

/// On both slopes, each row lapping the one below.
fn add_roof_tiles(objects: &mut Vec<Value>) {
    const TILE_MATERIAL: usize = 4;
    const TILES_IN_ROW: i32 = 29;
    let slope_angle = (ROOF_HEIGHT / HALF_WIDTH).atan();
    let half_roof_width = HALF_WIDTH + EAVES_OVERHANG;
    let slope_length = (half_roof_width.powi(2) + (ROOF_HEIGHT * half_roof_width / HALF_WIDTH).powi(2)).sqrt();
    let row_count = (slope_length / TILE_LENGTH).floor() as i32;
    let eave_height = WALL_HEIGHT + SLAB_THICKNESS - ROOF_HEIGHT * EAVES_OVERHANG / HALF_WIDTH;
    for slope_side in [-1.0f32, 1.0] {
        for row in 0..row_count {
            let is_odd = row % 2 == 1;
            let up_slope = 0.21 + row as f32 * TILE_LENGTH;
            let y = slope_side * (half_roof_width - up_slope * slope_angle.cos());
            let z = eave_height + up_slope * slope_angle.sin() + 0.02 + 0.012 * ((row % 2) as f32);
            let tilt = if slope_side < 0.0 { slope_angle } else { -slope_angle };
            for column in 0..TILES_IN_ROW {
                let x = -HALF_LENGTH - 0.15 + column as f32 * TILE_WIDTH + if is_odd { 0.15 } else { 0.0 };
                objects.push(describe_object(
                    &format!("Tile.{slope_side}.{row}.{column}"),
                    TILE_MESH,
                    &[TILE_MATERIAL],
                    tilted_matrix(Vec3::new(x, y, z), tilt),
                    true,
                ));
            }
        }
    }
}

/// Turned about X, then moved.
fn tilted_matrix(place: Vec3, angle: f32) -> [f32; 16] {
    let (sin, cos) = angle.sin_cos();
    [
        1.0, 0.0, 0.0, place.x, //
        0.0, cos, -sin, place.y, //
        0.0, sin, cos, place.z, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

/// As a camera or a lamp stands there: it looks along its own -Z, up is +Z of the world.
fn look_at(eye: Vec3, target: Vec3) -> [f32; 16] {
    let back = (eye - target).normalize();
    let right = Vec3::Z.cross(back).normalize();
    let up = back.cross(right);
    [
        right.x, up.x, back.x, eye.x, //
        right.y, up.y, back.y, eye.y, //
        right.z, up.z, back.z, eye.z, //
        0.0, 0.0, 0.0, 1.0,
    ]
}

fn describe_scene(meshes: Vec<Value>, objects: &[Value]) -> Value {
    let (sun_azimuth, sun_elevation) = (30f32.to_radians(), 35f32.to_radians());
    let to_sun = Vec3::new(
        sun_elevation.cos() * sun_azimuth.sin(),
        -sun_elevation.cos() * sun_azimuth.cos(),
        sun_elevation.sin(),
    );
    json!({
        "version": 0, "film": "testscene", "pass": "T01",
        "frames": [0, FRAME_COUNT - 1], "fps": 25, "res": [1280, 720], "samples": 16, "shutter": 0.5,
        "meshes": meshes,
        "materials": [
            {"name": "ground", "base_color": [1.0, 1.0, 1.0, 1.0], "base_color_tex": 0, "roughness": 0.9, "ior": 1.5},
            {"name": "plaster", "base_color": [0.75, 0.72, 0.66, 1.0], "roughness": 0.8, "ior": 1.5},
            {"name": "floor", "base_color": [0.35, 0.25, 0.18, 1.0], "roughness": 0.5, "ior": 1.5},
            {"name": "deck", "base_color": [0.3, 0.25, 0.2, 1.0], "roughness": 0.8, "ior": 1.5},
            {"name": "tile", "base_color": [0.45, 0.12, 0.06, 1.0], "roughness": 0.55, "ior": 1.5},
            {
                "name": "glass", "base_color": [0.95, 0.97, 0.97, 1.0], "roughness": 0.0, "ior": 1.5,
                "transmission": 1.0
            },
            {"name": "frame", "base_color": [0.08, 0.08, 0.08, 1.0], "roughness": 0.4, "ior": 1.5}
        ],
        "textures": [{"file": "tex/ground.png", "colorspace": "sRGB"}],
        "objects": objects,
        "lights": [{
            "name": "Sun", "type": "SUN", "color": [1.0, 0.96, 0.9], "energy": 3.4,
            "matrix": look_at(to_sun * 100.0, Vec3::ZERO), "angle": 3f32.to_radians(), "shadow": true
        }],
        "world": {"sky": "sky.exr", "sky_strength": 1.0, "sun": 0},
        "color": {
            "view_transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0,
            "lut": "view_lut.cube", "shaper": {"type": "srgb"}
        }
    })
}

/// Around the house, with the camera when the shutter opens and when it closes.
fn camera_track() -> Value {
    let camera_at = |frame: f32| {
        let angle = (frame / 48.0) * 1.2 - 0.6 - FRAC_PI_2;
        let eye = Vec3::new(16.0 * angle.cos(), 16.0 * angle.sin(), 3.5 + frame * 0.03);
        json!({
            "matrix": look_at(eye, Vec3::new(0.0, 0.0, 2.6)),
            "lens_mm": 35.0, "sensor_width_mm": 36.0, "sensor_fit": "AUTO", "shift_x": 0.0, "shift_y": 0.0,
            "clip_start": 0.1, "clip_end": 1000.0
        })
    };
    let frames: Vec<Value> = (0..FRAME_COUNT)
        .map(|frame_number| {
            json!({
                "frame": frame_number,
                "camera": camera_at(frame_number as f32),
                "camera_prev": camera_at(frame_number as f32 - 0.25),
                "camera_next": camera_at(frame_number as f32 + 0.25),
                "objects": []
            })
        })
        .collect();
    json!({"frames": frames})
}

/// Brown below the horizon; above it from pale to deep blue.
fn write_sky(path: &Path) -> Result<(), String> {
    const SKY_WIDTH: usize = 512;
    const SKY_HEIGHT: usize = 256;
    exr::prelude::write_rgb_file(path, SKY_WIDTH, SKY_HEIGHT, |_, y| {
        let from_bottom = 1.0 - (y as f32 + 0.5) / SKY_HEIGHT as f32;
        let elevation = (from_bottom - 0.5) * PI;
        if elevation < 0.0 {
            return (0.12f32, 0.11f32, 0.09f32);
        }
        let horizon = Vec3::new(0.85, 0.9, 1.0);
        let zenith = Vec3::new(0.18, 0.35, 0.85);
        horizon.lerp(zenith, (elevation / FRAC_PI_2).powf(0.5)).into()
    })
    .map_err(|error| error.to_string())
}

/// A table of colours in which each one is itself.
fn unchanged_colors() -> String {
    const TABLE_SIZE: i32 = 33;
    let color_level = |step: i32| step as f32 / (TABLE_SIZE - 1) as f32;
    let mut text = format!("TITLE \"identity\"\nLUT_3D_SIZE {TABLE_SIZE}\n");
    for blue in 0..TABLE_SIZE {
        for green in 0..TABLE_SIZE {
            for red in 0..TABLE_SIZE {
                text += &format!(
                    "{:.6} {:.6} {:.6}\n",
                    color_level(red),
                    color_level(green),
                    color_level(blue)
                );
            }
        }
    }
    text
}
