//! Does every part of the light store look through the picture's own window? No pictures are compared: a camera
//! looks straight down on a bare floor, so which light points it shows, and how far beside the picture each part still
//! reaches, follows from a line of arithmetic (`beside`, worked out here from lens and shift, not by the program). The
//! program writes its points to files (REEVEE_DUMP_CACHE), and each must be marked as the arithmetic says. A part that
//! forgets the shift, or turns its sign, is wrong for thousands of points. About 0.1 s a camera: python3 -I
//! ../tools/gpu_alone.py --wait 3600 -- cargo test --release --offline --test store_cameras -- --nocapture
//! --test-threads 1 REEVEE=/path/of/another/program tests that one (it must write open.bin too).
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Command;

const SQUARES_PER_SIDE: usize = 48; // the floor: so many along each side,
const SQUARE_SIZE_M: f64 = 0.25; // so large (metres)
const CAMERA_HEIGHT_M: f64 = 2.0; // the camera above it
const FITTED_SIDE_AT_DISTANCE_1: f64 = 0.6; // the fitted side at distance 1

struct TemporaryFolder(PathBuf);
impl Drop for TemporaryFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_floor_scene() -> TemporaryFolder {
    let folder_path = std::env::temp_dir().join(format!("reevee_store_cameras_{}", std::process::id()));
    std::fs::create_dir_all(folder_path.join("dump")).unwrap();
    let folder = TemporaryFolder(folder_path);
    assert!(
        Command::new(tested_program())
            .args(["testscene", "--out"])
            .arg(&folder.0)
            .output()
            .unwrap()
            .status
            .success()
    ); // (for its sky and its colours)
    let corners_per_side = SQUARES_PER_SIDE + 1;
    let positions: Vec<f32> = floor_corners()
        .iter()
        .flat_map(|corner| [corner[0] as f32, corner[1] as f32, 0.0])
        .collect();
    let normals: Vec<f32> = (0..corners_per_side * corners_per_side)
        .flat_map(|_| [0.0, 0.0, 1.0])
        .collect();
    let uvs: Vec<f32> = floor_corners()
        .iter()
        .flat_map(|corner| [corner[0] as f32, corner[1] as f32])
        .collect();
    let (mut geometry_bytes, mut offsets): (Vec<u8>, Vec<usize>) = (vec![], vec![]);
    for numbers in [positions, normals, uvs] {
        offsets.push(geometry_bytes.len());
        geometry_bytes.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
    }
    offsets.push(geometry_bytes.len());
    geometry_bytes.extend(
        floor_triangles()
            .iter()
            .flatten()
            .flat_map(|&corner_index| (corner_index as u32).to_le_bytes()),
    );
    offsets.push(geometry_bytes.len());
    geometry_bytes.extend(vec![0u8; floor_triangles().len() * 2]);
    std::fs::write(folder.0.join("geom.bin"), geometry_bytes).unwrap();
    let scene_file = folder.0.join("scene.json");
    let mut scene_json: Value = serde_json::from_slice(&std::fs::read(&scene_file).unwrap()).unwrap();
    scene_json["meshes"] = json!([{"name": "floor", "positions": [offsets[0], corners_per_side * corners_per_side], "normals": [offsets[1], corners_per_side * corners_per_side], "uv0": [offsets[2], corners_per_side * corners_per_side], "indices": [offsets[3], floor_triangles().len() * 3], "tri_material": [offsets[4], floor_triangles().len()]}]);
    scene_json["objects"] = json!([{"name": "Floor", "mesh": 0, "materials": [1], "matrix": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], "visible": true, "cast_shadow": true}]);
    std::fs::write(&scene_file, scene_json.to_string()).unwrap();
    folder
}
fn tested_program() -> PathBuf {
    std::env::var("REEVEE").map_or(env!("CARGO_BIN_EXE_reevee").into(), PathBuf::from)
}
fn floor_corners() -> Vec<[f64; 2]> {
    let half_squares = 0.5 * SQUARES_PER_SIDE as f64;
    (0..=SQUARES_PER_SIDE)
        .flat_map(|row| {
            (0..=SQUARES_PER_SIDE).map(move |column| {
                [
                    (column as f64 - half_squares) * SQUARE_SIZE_M,
                    (row as f64 - half_squares) * SQUARE_SIZE_M,
                ]
            })
        })
        .collect()
}
fn floor_triangles() -> Vec<[usize; 3]> {
    (0..SQUARES_PER_SIDE * SQUARES_PER_SIDE)
        .flat_map(|square_index| {
            let first_corner =
                square_index / SQUARES_PER_SIDE * (SQUARES_PER_SIDE + 1) + square_index % SQUARES_PER_SIDE;
            [
                [first_corner, first_corner + 1, first_corner + SQUARES_PER_SIDE + 2],
                [
                    first_corner,
                    first_corner + SQUARES_PER_SIDE + 2,
                    first_corner + SQUARES_PER_SIDE + 1,
                ],
            ]
        })
        .collect()
}

#[derive(Clone, Copy)]
struct TestCamera {
    x: f64,
    shift: (f64, f64),
    mirror: bool,
}
impl TestCamera {
    fn frame_json(&self, frame: usize) -> Value {
        let right_x = if self.mirror { -1.0 } else { 1.0 };
        json!({"frame": frame, "objects": [], "camera": {"matrix": [right_x, 0.0, 0.0, 0.1 + self.x, 0.0, 1.0, 0.0, -0.2, 0.0, 0.0, 1.0, CAMERA_HEIGHT_M, 0.0, 0.0, 0.0, 1.0], "lens_mm": 36.0 / FITTED_SIDE_AT_DISTANCE_1, "sensor_width_mm": 36.0, "sensor_height_mm": 36.0, "sensor_fit": "AUTO", "shift_x": self.shift.0, "shift_y": self.shift.1, "clip_start": 0.05}})
    }
    /// How far the floor's place p lies beside the picture of w x h pixels (less than 0: in it), along x and y; `is_at_least_square`:
    /// a picture at least as high as wide. Blender: a shift of 1 is the longer side (AUTO) to the right and up; a
    /// mirrored camera's right is the world's left.
    fn distance_beside_picture(
        &self,
        floor_place: [f64; 2],
        (width, height): (usize, usize),
        is_at_least_square: bool,
    ) -> [f64; 2] {
        let fitted_side_m = FITTED_SIDE_AT_DISTANCE_1 * CAMERA_HEIGHT_M;
        let longer_side_pixels = width.max(height) as f64;
        let picture_middle = [
            0.1 + self.x + fitted_side_m * self.shift.0 * if self.mirror { -1.0 } else { 1.0 },
            -0.2 + fitted_side_m * self.shift.1,
        ];
        let half_picture_size = [
            0.5 * fitted_side_m * width as f64 / longer_side_pixels,
            0.5 * fitted_side_m * if is_at_least_square { width.max(height) } else { height } as f64
                / longer_side_pixels,
        ];
        [
            (floor_place[0] - picture_middle[0]).abs() - half_picture_size[0],
            (floor_place[1] - picture_middle[1]).abs() - half_picture_size[1],
        ]
    }
    /// A margin m reaches so much further on the slanted axis
    fn slanted_axis_lengths(&self) -> [f64; 2] {
        [self.shift.0, self.shift.1].map(|shift| (1.0 + (FITTED_SIDE_AT_DISTANCE_1 * shift).powi(2)).sqrt())
    }
}

#[test]
fn every_part_of_the_store_looks_through_the_picture() {
    let folder = write_floor_scene();
    let (corners, triangles) = (floor_corners(), floor_triangles());
    let one_camera = |x: f64, y: f64, mirror: bool| {
        vec![TestCamera {
            x: 0.0,
            shift: (x, y),
            mirror,
        }]
    };
    let (wide_resolution, tall_resolution) = ((1280usize, 768usize), (768usize, 1280usize));
    let mut wrong_cases = vec![];
    for (case_name, resolution, cameras) in [
        ("no shift", wide_resolution, one_camera(0.0, 0.0, false)),
        ("5 % right", tall_resolution, one_camera(0.05, 0.0, false)),
        ("5 % up", tall_resolution, one_camera(0.0, 0.05, false)),
        ("right", wide_resolution, one_camera(0.9, 0.0, false)),
        ("left", wide_resolution, one_camera(-0.9, 0.0, false)),
        ("up", tall_resolution, one_camera(0.0, 0.9, false)),
        ("down", wide_resolution, one_camera(0.0, -0.9, false)),
        ("far right", wide_resolution, one_camera(1.5, 0.0, false)),
        ("far up", tall_resolution, one_camera(0.0, 1.5, false)),
        ("mirrored", wide_resolution, one_camera(0.7, 0.4, true)),
        ("mirrored", tall_resolution, one_camera(-0.7, -0.4, true)),
        (
            "moving",
            tall_resolution,
            (0..5)
                .map(|index| TestCamera {
                    x: 0.0,
                    shift: (0.15 * index as f64, -0.1 - 0.2 * index as f64),
                    mirror: false,
                })
                .collect(),
        ),
        // (more pictures than the store has cameras, 48 and 16. Straight along x, each camera's picture over the next
        // one's: what some of them show, spread over the shot, is what all show)
        (
            "long",
            tall_resolution,
            (0..150)
                .map(|index| {
                    let way_done = index as f64 / 149.0;
                    TestCamera {
                        x: -1.5 + 2.5 * way_done,
                        shift: (-0.5 + 1.2 * way_done, 0.2),
                        mirror: false,
                    }
                })
                .collect(),
        ),
    ] {
        std::fs::write(
            folder.0.join("tracks.json"),
            json!({"frames": cameras.iter().enumerate().map(|(index, camera)| camera.frame_json(index)).collect::<Vec<_>>()}).to_string(),
        )
        .unwrap();
        let run_output = Command::new(tested_program())
            .args(["render", "--scene"])
            .arg(&folder.0)
            .arg("--out")
            .arg(folder.0.join("out"))
            .args([
                "--frames",
                "0-0",
                "--samples",
                "1",
                "--bounces",
                "1",
                "--cache-rays",
                "64",
                "--res",
                &format!("{}x{}", resolution.0, resolution.1),
            ])
            .env("REEVEE_DUMP_CACHE", folder.0.join("dump"))
            .output()
            .unwrap();
        let messages =
            String::from_utf8_lossy(&run_output.stdout).into_owned() + &String::from_utf8_lossy(&run_output.stderr);
        assert!(run_output.status.success(), "{messages}");
        let (point_bytes_of_store, open_marks) = (
            std::fs::read(folder.0.join("dump/pts.bin")).unwrap(),
            std::fs::read(folder.0.join("dump/open.bin")).unwrap(),
        );
        // (name, looked at, wrong)
        let mut tallies = [
            ("seen", 0, 0),
            ("in the open", 0, 0),
            ("close", 0, 0),
            ("fine grid", 0, 0),
        ];
        let coarsest_grid = point_bytes_of_store
            .chunks_exact(16)
            .map(|point_bytes| point_bytes[12])
            .filter(|&cells_per_side| cells_per_side != 0xff)
            .min()
            .unwrap();
        for (point_bytes, &open_mark) in point_bytes_of_store.chunks_exact(16).zip(&open_marks) {
            let point_words: [u32; 4] = std::array::from_fn(|index| {
                u32::from_le_bytes(point_bytes[index * 4..index * 4 + 4].try_into().unwrap())
            });
            if point_words[0] == u32::MAX {
                continue;
            }
            let cells_per_side = (point_words[3] & 0xff) as f64;
            let (second_corner_share, third_corner_share) = (
                (point_words[2] & 0xffff) as f64 / cells_per_side,
                (point_words[2] >> 16 & 0x3fff) as f64 / cells_per_side,
            );
            let triangle_corners = triangles[point_words[1] as usize].map(|corner_index| corners[corner_index]);
            let floor_place: [f64; 2] = std::array::from_fn(|camera| {
                triangle_corners[0][camera]
                    + (triangle_corners[1][camera] - triangle_corners[0][camera]) * second_corner_share
                    + (triangle_corners[2][camera] - triangle_corners[0][camera]) * third_corner_share
            });
            let farthest_beside = |camera: &TestCamera, is_at_least_square: bool| {
                let beside = camera.distance_beside_picture(floor_place, resolution, is_at_least_square);
                beside[0].max(beside[1])
            };
            let nearest_beside = cameras
                .iter()
                .map(|camera| farthest_beside(camera, false))
                .fold(f64::MAX, f64::min);
            // (a margin of m metres, as the shaders take it: the nearest camera's rest of it. Within a tenth of a
            // millimetre either answer is right)
            let beside_margin = |margin_m: f64, is_at_least_square: bool| {
                cameras
                    .iter()
                    .map(|camera| {
                        let (beside, slant) = (
                            camera.distance_beside_picture(floor_place, resolution, is_at_least_square),
                            camera.slanted_axis_lengths(),
                        );
                        (beside[0] - margin_m * slant[0]).max(beside[1] - margin_m * slant[1])
                    })
                    .fold(f64::MAX, f64::min)
            };
            let mut check_mark = |index: usize, is_marked: bool, must_be_marked: bool, must_be_unmarked: bool| {
                if must_be_marked || must_be_unmarked {
                    tallies[index].1 += 1;
                    tallies[index].2 += (is_marked != must_be_marked) as u32;
                }
            };
            // light_mark: what the picture shows is seen, what lies more than a cell beside it is not (its rays reach 1
            // % further)
            check_mark(
                0,
                point_words[0] & 0x4000_0000 != 0,
                nearest_beside < -0.002,
                nearest_beside > 0.02 + SQUARE_SIZE_M / cells_per_side,
            );
            // light_need, pass 0: asked of what is not seen; four longest edges of a cell beside the picture count
            let margin_m = beside_margin(4.0 * SQUARE_SIZE_M * 2f64.sqrt() / cells_per_side, false);
            if open_mark != 0 {
                check_mark(1, open_mark == 2, margin_m < -1e-4, margin_m > 1e-4);
            }
            // is_cell_close: two cells beside it count (every cell here is large enough in the picture)
            let margin_m = beside_margin(2.0 * SQUARE_SIZE_M / cells_per_side, true);
            check_mark(2, point_words[2] >> 31 != 0, margin_m < -1e-4, margin_m > 1e-4);
            // layout.rs: what the picture shows gets a finer grid than what it does not (by whole triangles)
            check_mark(
                3,
                point_words[3] & 0xff > coarsest_grid as u32,
                nearest_beside < -0.002,
                nearest_beside > 2.5 * SQUARE_SIZE_M,
            );
        }
        let tally_text = tallies
            .iter()
            .map(|(name, checked_count, wrong_count)| format!("{name} {wrong_count} of {checked_count} wrong"))
            .collect::<Vec<_>>()
            .join(", ");
        let is_right = tallies.iter().all(|part| part.2 == 0 && part.1 > 1000)
            && !messages.contains("WARNING")
            && messages.contains("without light points: 0 of");
        println!(
            "{} {case_name} {}x{}: {tally_text}",
            if is_right { "ok   " } else { "WRONG" },
            resolution.0,
            resolution.1
        );
        if !is_right {
            wrong_cases.push(format!(
                "{case_name} {}x{}: {tally_text}{}",
                resolution.0,
                resolution.1,
                if messages.contains("WARNING") {
                    " (and the run warned)"
                } else {
                    ""
                }
            ));
        }
    }
    assert!(
        wrong_cases.is_empty(),
        "the light store looks elsewhere than the pictures:\n{}",
        wrong_cases.join("\n")
    );
}
