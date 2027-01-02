//! A shifted lens must give the very picture that part of a wider, unshifted one shows, its light too. Needs the
//! GPU, some 20 small pictures: python3 -I ../tools/gpu_alone.py --wait 3600 -- cargo test --release --offline --test
//! lens_shift -- --nocapture --test-threads 1 REEVEE=/path/of/another/program tests that one instead (the one of
//! 31.12.2026, before the mend, fails `light_is_that_of_a_wider_picture`).
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

fn program() -> PathBuf {
    std::env::var("REEVEE").map_or(env!("CARGO_BIN_EXE_reevee").into(), PathBuf::from)
}
/// (its folder goes when the test is over; a name of its own for every scene)
struct TestFolder(PathBuf);
impl Drop for TestFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
impl std::ops::Deref for TestFolder {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}
fn new_test_folder(name: &str) -> TestFolder {
    let folder_path = std::env::temp_dir().join(format!("reevee_lens_shift_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&folder_path).unwrap();
    TestFolder(folder_path)
}

/// The test scene's house (`reevee testscene`), its glass out, lit through its window alone: what no light point was
/// made for shows at once in here
fn write_house_scene(name: &str, lights: &[Value]) -> TestFolder {
    let scene_folder = new_test_folder(name);
    assert!(
        Command::new(program())
            .args(["testscene", "--out"])
            .arg(&*scene_folder)
            .output()
            .unwrap()
            .status
            .success()
    );
    let scene_file = scene_folder.join("scene.json");
    let mut scene_json: Value = serde_json::from_slice(&std::fs::read(&scene_file).unwrap()).unwrap();
    scene_json["objects"]
        .as_array_mut()
        .unwrap()
        .retain(|object| ["Ground", "House", "Frame"].contains(&object["name"].as_str().unwrap()));
    scene_json["world"]["sky_strength"] = json!(12.0);
    scene_json["lights"]
        .as_array_mut()
        .unwrap()
        .extend(lights.iter().cloned());
    std::fs::write(&scene_file, scene_json.to_string()).unwrap();
    scene_folder
}

/// Inside, near the back wall, looking at the window (along -Y); `fitted_side_at_distance_1`: the fitted side at distance 1
fn camera_json(fitted_side_at_distance_1: f64, sensor_fit: &str, shift: (f64, f64), mirror: bool) -> Value {
    let right_x = if mirror { 1.0 } else { -1.0 };
    let matrix = [
        right_x, 0.0, 0.0, 0.3, 0.0, 0.0, 1.0, 2.4, 0.0, 1.0, 0.0, 1.45, 0.0, 0.0, 0.0, 1.0,
    ];
    json!({"matrix": matrix, "lens_mm": 36.0 / fitted_side_at_distance_1, "sensor_width_mm": 36.0, "sensor_height_mm": 36.0, "sensor_fit": sensor_fit, "shift_x": shift.0, "shift_y": shift.1, "clip_start": 0.05})
}

struct Picture {
    width: usize,
    height: usize,
    levels: Vec<u8>,
}
/// One picture a camera, and what the program said; `changes`: what changes in each
fn draw_pictures(
    scene: &Path,
    cameras: &[Value],
    changes: &[Value],
    resolution: (usize, usize),
    more_options: &[&str],
    environment: &[(&str, &str)],
) -> (Vec<Picture>, String) {
    let frames: Vec<Value> = cameras
        .iter()
        .enumerate()
        .map(|(picture_index, camera)| {
            let mut frame = json!({"frame": picture_index, "camera": camera, "objects": []});
            frame.as_object_mut().unwrap().extend(
                changes
                    .get(picture_index)
                    .and_then(|frame_changes| frame_changes.as_object())
                    .cloned()
                    .unwrap_or_default(),
            );
            frame
        })
        .collect();
    std::fs::write(scene.join("tracks.json"), json!({"frames": frames}).to_string()).unwrap();
    let output_folder = scene.join("out");
    let _ = std::fs::remove_dir_all(&output_folder);
    let run_output = Command::new(program())
        .args(["render", "--scene"])
        .arg(scene)
        .arg("--out")
        .arg(&output_folder)
        .args([
            "--samples",
            "16",
            "--bounces",
            "4",
            "--cache-rays",
            "2048",
            "--cache-rays2",
            "1024",
            "--res",
            &format!("{}x{}", resolution.0, resolution.1),
        ])
        .args(more_options)
        .envs(environment.iter().copied())
        .output()
        .unwrap();
    let messages =
        String::from_utf8_lossy(&run_output.stdout).into_owned() + &String::from_utf8_lossy(&run_output.stderr);
    assert!(run_output.status.success(), "{messages}");
    let mut picture_files: Vec<_> = std::fs::read_dir(&output_folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|picture_path| picture_path.extension().is_some_and(|extension| extension == "jpg"))
        .collect();
    picture_files.sort();
    assert_eq!(picture_files.len(), cameras.len(), "{messages}");
    (
        picture_files
            .iter()
            .map(|picture_path| {
                let image = image::open(picture_path).unwrap().to_rgb8();
                Picture {
                    width: image.width() as usize,
                    height: image.height() as usize,
                    levels: image.into_raw(),
                }
            })
            .collect(),
        messages,
    )
}

/// The mean and the worst difference of 16 x 16 pixel blocks, in levels of 255; `part`: of the wide picture, from (x,
/// y) on, turned round or not
fn mean_and_worst_difference(
    picture: &Picture,
    wide_picture: &Picture,
    part_left: usize,
    part_top: usize,
    is_turned_round: bool,
) -> (f64, f64) {
    let (mut difference_sum, mut worst_difference, mut block_count) = (0.0, 0f64, 0.0);
    for block_row in 0..picture.height / 16 {
        for block_column in 0..picture.width / 16 {
            let mut channel_sums = [0i64; 3];
            for y in block_row * 16..block_row * 16 + 16 {
                for x in block_column * 16..block_column * 16 + 16 {
                    let wide_x = part_left + if is_turned_round { picture.width - 1 - x } else { x };
                    for channel in 0..3 {
                        channel_sums[channel] += picture.levels[(y * picture.width + x) * 3 + channel] as i64
                            - wide_picture.levels[((part_top + y) * wide_picture.width + wide_x) * 3 + channel] as i64;
                    }
                }
            }
            let block_difference = channel_sums
                .iter()
                .map(|difference_sum| difference_sum.abs() as f64 / 256.0)
                .fold(0.0, f64::max);
            (difference_sum, worst_difference, block_count) = (
                difference_sum + block_difference,
                worst_difference.max(block_difference),
                block_count + 1.0,
            );
        }
    }
    (difference_sum / block_count, worst_difference)
}

// Up to so far apart (levels of 255): the light points stand elsewhere in a wider picture. Measured 31.12.2026: 0.4 to
// 1.2 and up to 5; b18, before the mend: 77 and 102.
const MOST_MEAN_DIFFERENCE: f64 = 2.0;
const MOST_BLOCK_DIFFERENCE: f64 = 8.0;

#[test]
fn light_is_that_of_a_wider_picture() {
    let scene = write_house_scene("light", &[]);
    let mut wrong_cases = vec![];
    // (320 x 192 or 192 x 320 pixels, a third of the wide picture's longer side; the shifts are whole pixels)
    for (width, height) in [(320usize, 192usize), (192, 320)] {
        let longer_side = width.max(height);
        let wide_picture = &draw_pictures(
            &scene,
            &[camera_json(1.8, "HORIZONTAL", (0.0, 0.0), false)],
            &[],
            (3 * longer_side, 3 * longer_side),
            &[],
            &[],
        )
        .0[0];
        {
            let mut check_case = |case_name: &str, sensor_fit: &str, shifts: &[(f64, f64)], mirror: bool| {
                // (the fitted side has long pixels, or as many as the shorter side)
                let fitted_side = match sensor_fit {
                    "HORIZONTAL" => width,
                    "VERTICAL" => height,
                    _ => longer_side,
                };
                let cameras: Vec<Value> = shifts
                    .iter()
                    .map(|&shift| camera_json(0.6 * fitted_side as f64 / longer_side as f64, sensor_fit, shift, mirror))
                    .collect();
                let (pictures, messages) = draw_pictures(&scene, &cameras, &[], (width, height), &[], &[]);
                for (picture, shift) in pictures.iter().zip(shifts) {
                    let shift_x_pixels = if mirror { -shift.0 } else { shift.0 } * fitted_side as f64;
                    let (part_left, part_top) = (
                        1.5 * longer_side as f64 + shift_x_pixels - 0.5 * width as f64,
                        1.5 * longer_side as f64 - shift.1 * fitted_side as f64 - 0.5 * height as f64,
                    );
                    let (mean_difference, worst_difference) = mean_and_worst_difference(
                        picture,
                        wide_picture,
                        part_left.round() as usize,
                        part_top.round() as usize,
                        mirror,
                    );
                    let is_right = mean_difference < MOST_MEAN_DIFFERENCE
                        && worst_difference < MOST_BLOCK_DIFFERENCE
                        && !messages.contains("WARNING");
                    println!(
                        "{} {width}x{height} {case_name} {sensor_fit} shift {shift:?}: mean {mean_difference:.2}, worst block {worst_difference:.2}",
                        if is_right { "ok   " } else { "WRONG" }
                    );
                    if !is_right {
                        wrong_cases.push(format!("{width}x{height} {case_name} {sensor_fit} {shift:?}: {mean_difference:.2} / {worst_difference:.2}"));
                    }
                }
            };
            check_case("no shift", "AUTO", &[(0.0, 0.0)], false);
            check_case("right", "AUTO", &[(0.9, 0.0)], false);
            check_case("left", "AUTO", &[(-0.9, 0.0)], false);
            check_case("up", "AUTO", &[(0.0, 0.9)], false);
            check_case("down", "AUTO", &[(0.0, -0.9)], false);
            check_case("corner", "HORIZONTAL", &[(0.75, -0.75)], false);
            check_case("corner", "VERTICAL", &[(-0.75, 0.75)], false);
            // (each alone: a light store that took the sign the other way round would look at the other side)
            check_case("mirrored", "AUTO", &[(0.8, 0.5)], true);
            check_case("mirrored", "AUTO", &[(-0.8, -0.5)], true);
            // (never the opposite of one another: a wrong sign would else be hidden by the others' windows)
            check_case(
                "moving",
                "AUTO",
                &[(0.1, 0.2), (0.3, 0.35), (0.5, 0.5), (0.7, 0.65), (0.9, 0.8)],
                false,
            );
        }
    }
    assert!(
        wrong_cases.is_empty(),
        "not the light of the wider picture:\n{}",
        wrong_cases.join("\n")
    );
}

/// The same while a board crosses the room, a lamp comes on and the shift moves, with the light computed only where it
/// changes (--local-mix and its friends), against all light in every picture.
#[test]
fn local_light_under_a_moving_shift() {
    let lamp = json!({"name": "lamp", "type": "POINT", "color": [1.0, 0.6, 0.3], "energy": 0.0, "matrix": [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0], "size": 0.05, "shadow": true});
    let scene = write_house_scene("local", &[lamp]);
    let scene_file = scene.join("scene.json");
    let mut scene_json: Value = serde_json::from_slice(&std::fs::read(&scene_file).unwrap()).unwrap();
    let board_index = scene_json["objects"].as_array().unwrap().len();
    let board_matrix_at = |picture_index: usize| {
        json!([
            4.0,
            0.0,
            0.0,
            -2.2 + 0.25 * picture_index as f64,
            0.0,
            0.0,
            -4.0,
            -0.6,
            0.0,
            3.0,
            0.0,
            1.2,
            0.0,
            0.0,
            0.0,
            1.0
        ])
    };
    scene_json["objects"].as_array_mut().unwrap().push(
        json!({"name": "Board", "mesh": 2, "materials": [4], "matrix": board_matrix_at(0), "visible": true, "cast_shadow": true}),
    );
    std::fs::write(&scene_file, scene_json.to_string()).unwrap();
    let changes: Vec<Value> = (0..9).map(|picture_index| json!({"objects": [{"object": board_index, "matrix": board_matrix_at(picture_index)}], "lights": {"1": {"energy": 12.0 * (picture_index as f64 / 5.0).min(1.0)}}})).collect();
    let (width, height) = (192usize, 320usize);
    let shifts_pixels: Vec<(i64, i64)> = (0..9)
        .map(|picture_index| (32 * picture_index - 64, 24 * picture_index - 160))
        .collect(); // the shift in pixels, right and up
    let wide_pictures = draw_pictures(
        &scene,
        &vec![camera_json(1.8, "HORIZONTAL", (0.0, 0.0), false); 9],
        &changes,
        (3 * height, 3 * height),
        &["--cache-full"],
        &[],
    )
    .0;
    let cameras: Vec<Value> = shifts_pixels
        .iter()
        .map(|shift_pixels| {
            camera_json(
                0.6,
                "AUTO",
                (
                    shift_pixels.0 as f64 / height as f64,
                    shift_pixels.1 as f64 / height as f64,
                ),
                false,
            )
        })
        .collect();
    let mut wrong_cases = vec![];
    let film_options = [
        "--cache-every",
        "4",
        "--local-mix",
        "1",
        "--grow-max",
        "2000000",
        "--lamp-mix",
        "0.05",
    ];
    for options in [
        &film_options[..],
        &[&film_options[..], &["--move-mix", "0.01"]].concat(),
    ] {
        let (pictures, messages) = draw_pictures(&scene, &cameras, &changes, (width, height), options, &[]);
        for (picture_index, picture) in pictures.iter().enumerate() {
            let (mean_difference, worst_difference) = mean_and_worst_difference(
                picture,
                &wide_pictures[picture_index],
                (480 + shifts_pixels[picture_index].0 - 96) as usize,
                (480 - shifts_pixels[picture_index].1 - 160) as usize,
                false,
            );
            let is_right = mean_difference < MOST_MEAN_DIFFERENCE
                && worst_difference < MOST_BLOCK_DIFFERENCE
                && !messages.contains("WARNING");
            println!(
                "{} picture {picture_index}, {} options: mean {mean_difference:.2}, worst block {worst_difference:.2}",
                if is_right { "ok   " } else { "WRONG" },
                options.len()
            );
            if !is_right {
                wrong_cases.push(format!(
                    "picture {picture_index}, {options:?}: {mean_difference:.2} / {worst_difference:.2}"
                ));
            }
        }
    }
    assert!(wrong_cases.is_empty(), "{}", wrong_cases.join("\n"));
}

/// A list of two pictures far apart, as for proof stills: the first names no object, as the export leaves out what
/// stands as in scene.json. Its light must not be the second's.
#[test]
fn a_list_of_pictures_with_a_jump() {
    let scene = write_house_scene("list", &[]);
    let scene_file = scene.join("scene.json");
    let mut scene_json: Value = serde_json::from_slice(&std::fs::read(&scene_file).unwrap()).unwrap();
    let board_index = scene_json["objects"].as_array().unwrap().len();
    // (first behind the camera, then close before the window: a dark room)
    let board_matrix_at = |board_y: f64| {
        json!([
            4.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0, board_y, 0.0, 3.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.0
        ])
    };
    scene_json["objects"].as_array_mut().unwrap().push(
        json!({"name": "Board", "mesh": 2, "materials": [4], "matrix": board_matrix_at(2.6), "visible": true, "cast_shadow": true}),
    );
    std::fs::write(&scene_file, scene_json.to_string()).unwrap();
    let cameras = vec![camera_json(1.4, "AUTO", (0.0, 0.0), false); 2];
    let changes = [
        json!({}),
        json!({"objects": [{"object": board_index, "matrix": board_matrix_at(-1.9)}]}),
    ];
    let (fully_lit_pictures, _) = draw_pictures(&scene, &cameras, &changes, (320, 192), &["--cache-full"], &[]);
    let film_options = [
        "--cache-every",
        "4",
        "--local-mix",
        "1",
        "--grow-max",
        "2000000",
        "--lamp-mix",
        "0.05",
    ];
    let mut wrong_count = 0;
    for options in [&[][..], &film_options[..]] {
        let (pictures, _) = draw_pictures(&scene, &cameras, &changes, (320, 192), options, &[]);
        // (exact: whether the first picture names the board's place or leaves it out is the same scene)
        let (pictures_naming_board, _) = draw_pictures(
            &scene,
            &cameras,
            &[
                json!({"objects": [{"object": board_index, "matrix": board_matrix_at(2.6)}]}),
                changes[1].clone(),
            ],
            (320, 192),
            options,
            &[],
        );
        for picture_index in 0..2 {
            let is_same = pictures[picture_index].levels == pictures_naming_board[picture_index].levels;
            let (mean_difference, worst_difference) = mean_and_worst_difference(
                &pictures[picture_index],
                &fully_lit_pictures[picture_index],
                0,
                0,
                false,
            );
            println!(
                "list, picture {picture_index}, {} options: as if named: {is_same}; against all light anew: mean {mean_difference:.2}, worst block {worst_difference:.2}",
                options.len()
            );
            // (a dark room made light again from the dark one's store: up to 9 off, named or not; the fault was 53)
            wrong_count += (!is_same || worst_difference > 16.0) as u32;
        }
    }
    assert_eq!(wrong_count, 0);
}

/// Lens blur, and pictures made of their two neighbours while the shift moves.
#[test]
fn blur_and_pictures_between() {
    let scene = write_house_scene("blur", &[]);
    let (width, height) = (320usize, 192usize);
    // (the same opening in metres: the wide picture's lens is a third as long)
    let with_lens_blur = |mut camera: Value, f_number: f64| {
        camera["dof"] = json!({"use_dof": true, "focus_distance": 1.5, "aperture_fstop": f_number});
        camera
    };
    let wide_picture = &draw_pictures(
        &scene,
        &[with_lens_blur(camera_json(1.8, "HORIZONTAL", (0.0, 0.0), false), 0.4)],
        &[],
        (3 * width, 3 * width),
        &[],
        &[],
    )
    .0[0];
    let blurred_picture = &draw_pictures(
        &scene,
        &[with_lens_blur(camera_json(0.6, "AUTO", (0.25, -0.25), false), 1.2)],
        &[],
        (width, height),
        &[],
        &[],
    )
    .0[0];
    let (mean_difference, worst_difference) =
        mean_and_worst_difference(blurred_picture, wide_picture, 480 + 80 - 160, 480 + 80 - 96, false);
    println!("lens blur: mean {mean_difference:.2}, worst block {worst_difference:.2}");
    assert!(mean_difference < MOST_MEAN_DIFFERENCE && worst_difference < MOST_BLOCK_DIFFERENCE);
    let cameras: Vec<Value> = (0..9)
        .map(|picture_index| {
            camera_json(
                0.6,
                "AUTO",
                (-0.3 + 0.05 * picture_index as f64, 0.2 - 0.03 * picture_index as f64),
                false,
            )
        })
        .collect();
    let (pictures_drawn_in_full, _) = draw_pictures(&scene, &cameras, &[], (width, height), &[], &[]);
    let (pictures_between, messages) = draw_pictures(&scene, &cameras, &[], (width, height), &["--tween", "8"], &[]);
    println!(
        "{}",
        messages
            .lines()
            .find(|line| line.contains("--tween:"))
            .unwrap_or("--tween: none drawn in full")
    );
    for (picture_index, (between_picture, full_picture)) in
        pictures_between.iter().zip(&pictures_drawn_in_full).enumerate()
    {
        let (mean_difference, worst_difference) = mean_and_worst_difference(between_picture, full_picture, 0, 0, false);
        println!("between, picture {picture_index}: mean {mean_difference:.2}, worst block {worst_difference:.2}");
        assert!(mean_difference < 1.0 && worst_difference < 4.0);
    }
}

/// A lamp with `bounces` false that moves: its own light is there, the light store is made once.
#[test]
fn a_lamp_without_bounces_leaves_the_store_alone() {
    let lamp_matrix_at = |picture_index: usize| {
        [
            1.0,
            0.0,
            0.0,
            -1.0 + 0.3 * picture_index as f64,
            0.0,
            1.0,
            0.0,
            -1.2,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    };
    let lamp_json = |bounces: bool, energy: f64| json!({"name": "drop", "type": "POINT", "color": [0.2, 0.7, 1.0], "energy": energy, "matrix": lamp_matrix_at(0), "size": 0.02, "shadow": true, "bounces": bounces});
    let cameras = vec![camera_json(1.4, "AUTO", (0.0, 0.0), false); 5];
    let lamp_moves: Vec<Value> = (0..5)
        .map(|picture_index| json!({"lights": {"1": {"matrix": lamp_matrix_at(picture_index)}}}))
        .collect();
    let draw_with_lamp = |name: &str, bounces: bool, energy: f64| {
        draw_pictures(
            &write_house_scene(name, &[lamp_json(bounces, energy)]),
            &cameras,
            &lamp_moves,
            (320, 192),
            &["--timing"],
            &[],
        )
    };
    let (
        (pictures_with_bounces, messages_with_bounces),
        (pictures_without_bounces, messages_without_bounces),
        (pictures_lamp_off, _),
    ) = (
        draw_with_lamp("lamp_all", true, 15.0),
        draw_with_lamp("lamp_own", false, 15.0),
        draw_with_lamp("lamp_off", false, 0.0),
    );
    let mean_level =
        |picture: &Picture| picture.levels.iter().map(|&level| level as f64).sum::<f64>() / picture.levels.len() as f64;
    for picture_index in 0..5 {
        let (level_with_bounces, level_without_bounces, level_lamp_off) = (
            mean_level(&pictures_with_bounces[picture_index]),
            mean_level(&pictures_without_bounces[picture_index]),
            mean_level(&pictures_lamp_off[picture_index]),
        );
        println!(
            "picture {picture_index}: with bounces {level_with_bounces:.2}, without {level_without_bounces:.2}, lamp off {level_lamp_off:.2}"
        );
        assert!(
            level_without_bounces > level_lamp_off + 0.5 * (level_with_bounces - level_lamp_off)
                && level_without_bounces < level_with_bounces,
            "its own light is missing, or it bounces"
        );
    }
    let light_store_count = |messages: &str| {
        messages
            .split("cache hash ")
            .skip(1)
            .map(|text| text[..16].to_string())
            .collect::<std::collections::HashSet<_>>()
            .len()
    };
    println!(
        "light stores: {} with bounces, {} without",
        light_store_count(&messages_with_bounces),
        light_store_count(&messages_without_bounces)
    );
    assert!(
        light_store_count(&messages_without_bounces) <= 2
            && light_store_count(&messages_with_bounces) > light_store_count(&messages_without_bounces),
        "{messages_without_bounces}"
    );
}
