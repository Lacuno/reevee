use super::*;
use std::collections::BTreeSet;
use std::path::Path;

/// Looks along +Y, turned by 0.4 about Z.
fn turned_camera(sensor_fit: &str, shift: (f32, f32), mirror: bool) -> CameraDescription {
    let (sin, cos) = (0.4f32.sin(), 0.4f32.cos());
    let side = if mirror { -1.0 } else { 1.0 };
    camera_with(
        [
            [side * cos, 0.0, sin, 1.0],
            [side * sin, 0.0, -cos, 2.0],
            [0.0, 1.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        sensor_fit,
        shift,
    )
}

/// 36 mm behind a 40 mm lens: 0.9 wide at distance 1.
fn camera_with(matrix: [[f32; 4]; 4], sensor_fit: &str, shift: (f32, f32)) -> CameraDescription {
    serde_json::from_value(serde_json::json!({
        "matrix": matrix.as_flattened(),
        "lens_mm": 40.0,
        "sensor_width_mm": 36.0,
        "sensor_height_mm": 24.0,
        "sensor_fit": sensor_fit,
        "shift_x": shift.0,
        "shift_y": shift.1,
    }))
    .unwrap()
}

const TESTED_SHIFTS: [(f32, f32); 6] = [
    (0.0, 0.0),
    (0.8, 0.0),
    (-0.8, 0.0),
    (0.0, 1.1),
    (0.0, -1.1),
    (0.6, -0.7),
];
const SENSOR_FITS: [&str; 4] = ["AUTO", "HORIZONTAL", "VERTICAL", ""];

fn place_in_picture(window: &CameraWindow, across: f32, upward: f32, distance: f32) -> Vec3 {
    window.eye + window.ray_through(across, upward) * distance
}

#[test]
fn a_shifted_window_sees_its_own_picture_and_no_more() {
    for (width, height) in [(1280, 720), (720, 1280), (800, 800)] {
        for fit in SENSOR_FITS {
            for shift in TESTED_SHIFTS {
                for mirror in [false, true] {
                    let window = CameraWindow::of_camera(&turned_camera(fit, shift, mirror), width, height);
                    for distance in [0.3, 5.0, 200.0] {
                        let case = format!("{width}x{height} {fit} shift {shift:?} mirror {mirror} {distance} away");
                        check_edges(&window, distance, &case);
                    }
                }
            }
        }
    }
}

fn check_edges(window: &CameraWindow, distance: f32, case: &str) {
    for (across, upward, is_inside) in [
        (0.0, 0.0, true),
        (0.98, 0.98, true),
        (-0.98, 0.98, true),
        (0.98, -0.98, true),
        (-0.98, -0.98, true),
        (1.02, 0.0, false),
        (-1.02, 0.0, false),
        (0.0, 1.02, false),
        (0.0, -1.02, false),
    ] {
        let place = place_in_picture(window, across, upward, distance);
        assert_eq!(window.sees_ball(place, 0.0), is_inside, "{case} at {across} {upward}");
        // the shaders' numbers say the same
        assert_eq!(
            store_camera_shows(&window.for_light_store(false), place - window.eye),
            is_inside
        );
    }
    assert!(!window.sees_ball(place_in_picture(window, 0.0, 0.0, -distance), 0.0));
    // a ball that touches the edge from outside
    assert!(window.sees_ball(place_in_picture(window, 1.0, 0.0, distance) + window.right * 0.09, 0.1));
}

/// Blender's rule: 1 is the whole side that the lens is fitted to, along both axes. A mirrored camera's picture is
/// turned back later, so its shift is turned here.
#[test]
fn shift_counts_in_the_fitted_side() {
    for (width, height, fit, fitted_side) in [
        (1280, 720, "AUTO", 0.9),
        (720, 1280, "AUTO", 0.9),
        (720, 1280, "HORIZONTAL", 0.9),
        (1280, 720, "VERTICAL", 0.6),
        (720, 1280, "VERTICAL", 0.6),
    ] {
        let window = CameraWindow::of_camera(&turned_camera(fit, (0.5, -0.25), false), width, height);
        assert!(
            (window.shift_at_distance_1.0 - 0.5 * fitted_side).abs() < 1e-6
                && (window.shift_at_distance_1.1 + 0.25 * fitted_side).abs() < 1e-6,
            "{width}x{height} {fit}: {:?}",
            window.shift_at_distance_1
        );
        let mirrored = CameraWindow::of_camera(&turned_camera(fit, (0.5, -0.25), true), width, height);
        assert_eq!(
            (mirrored.shift_at_distance_1, mirrored.size_at_distance_1),
            (
                (-window.shift_at_distance_1.0, window.shift_at_distance_1.1),
                window.size_at_distance_1
            )
        );
    }
}

/// The picture's corners in numbers worked out by hand, not by `CameraWindow`. The camera looks along -Z.
#[test]
fn corners_by_hand() {
    const SHIFT: (f32, f32) = (0.5, -0.25);
    const JUST_BESIDE: f32 = 0.002;
    for (width, height, fit, mirror, [left, right, bottom, top]) in [
        (1280, 720, "AUTO", false, [0.0, 0.9, -0.478125, 0.028125]),
        (720, 1280, "AUTO", false, [0.196875, 0.703125, -0.675, 0.225]),
        (720, 1280, "VERTICAL", false, [0.13125, 0.46875, -0.45, 0.15]), // (the sensor is 24 mm high)
        (1280, 720, "AUTO", true, [-0.9, 0.0, -0.478125, 0.028125]),
    ] {
        let side = if mirror { -1.0 } else { 1.0 };
        let matrix = [
            [side, 0.0, 0.0, 5.0],
            [0.0, 1.0, 0.0, 6.0],
            [0.0, 0.0, 1.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let window = CameraWindow::of_camera(&camera_with(matrix, fit, SHIFT), width, height);
        let (middle_x, middle_y) = (0.5 * (left + right), 0.5 * (bottom + top));
        for (x, y, is_inside) in [
            (left + JUST_BESIDE, middle_y, true),
            (left - JUST_BESIDE, middle_y, false),
            (right - JUST_BESIDE, middle_y, true),
            (right + JUST_BESIDE, middle_y, false),
            (middle_x, bottom + JUST_BESIDE, true),
            (middle_x, bottom - JUST_BESIDE, false),
            (middle_x, top - JUST_BESIDE, true),
            (middle_x, top + JUST_BESIDE, false),
        ] {
            let place = Vec3::new(5.0 + 10.0 * x, 6.0 + 10.0 * y, -3.0);
            assert_eq!(
                window.sees_ball(place, 0.0),
                is_inside,
                "{width}x{height} {fit} mirror {mirror}: {x} {y}"
            );
            assert_eq!(
                store_camera_shows(&window.for_light_store(false), place - window.eye),
                is_inside
            );
        }
        // for the pictures between two others: middle and size
        let between = window.for_between_pictures();
        for (found, should_be) in [
            (between[0][3], middle_x),
            (between[3][3], middle_y),
            (between[1][3], right - left),
            (between[2][3], top - bottom),
        ] {
            assert!(
                (found - should_be).abs() < 1e-5,
                "{width}x{height} {fit}: {found}, not {should_be}"
            );
        }
    }
}

/// A margin beside the picture is measured along the slanted axis, right - forward * shift, which is longer than 1. It
/// has to grow with it, or less of it is left the more the lens is shifted.
#[test]
fn the_margin_grows_with_the_shift() {
    for shift in TESTED_SHIFTS {
        let window = CameraWindow::of_camera(&turned_camera("HORIZONTAL", shift, false), 1000, 1000);
        let [_, _, _, _, [_, _, length_x, length_y]] = window.for_light_store(false);
        let expected_length_x = (window.right - window.forward * window.shift_at_distance_1.0).length();
        let expected_length_y = (window.up - window.forward * window.shift_at_distance_1.1).length();
        assert!(
            (length_x - expected_length_x).abs() < 1e-5 && (length_y - expected_length_y).abs() < 1e-5,
            "{shift:?}: {length_x} {length_y}, not {expected_length_x} {expected_length_y}"
        );
        // a ball that touches a slanted side from outside, its middle straight away from that side
        for side in [1.0f32, -1.0] {
            let edge_x = window.shift_at_distance_1.0 + side * 0.5 * window.size_at_distance_1.0;
            let outward = (window.right - window.forward * edge_x).normalize() * side;
            let edge_place =
                window.eye + (window.forward + window.right * edge_x + window.up * window.shift_at_distance_1.1) * 5.0;
            assert!(
                window.sees_ball(edge_place + outward * 0.095, 0.1),
                "{shift:?}, side {side}"
            );
        }
    }
}

/// The store's pictures are spread over the whole shot, its first and its last among them. By hand, not by the
/// program's own formula.
#[test]
fn the_store_looks_at_the_whole_shot() {
    let chosen_pictures = |picture_count, camera_count_limit| {
        picture_indices_for_store(picture_count, camera_count_limit).collect::<Vec<_>>()
    };
    assert_eq!(chosen_pictures(200, 48)[..6], [0, 4, 8, 12, 16, 21]);
    assert_eq!(chosen_pictures(200, 48)[44..], [186, 190, 194, 199]);
    assert_eq!(chosen_pictures(100, 5), [0, 24, 49, 74, 99]);
    assert_eq!(chosen_pictures(4, 48), [0, 1, 2, 3]);
    assert_eq!(chosen_pictures(1, 48), [0]);
    assert_eq!(chosen_pictures(200, 1), [0]);
    assert!(chosen_pictures(0, 48).is_empty());
    for picture_count in [49, 100, 192, 1440] {
        for camera_count_limit in [16, 48] {
            let chosen_indices = chosen_pictures(picture_count, camera_count_limit);
            let steps: Vec<usize> = chosen_indices.windows(2).map(|pair| pair[1] - pair[0]).collect();
            let widest_allowed = (picture_count - 1).div_ceil(camera_count_limit - 1);
            assert!(
                chosen_indices.len() == camera_count_limit
                    && chosen_indices[0] == 0
                    && chosen_indices[camera_count_limit - 1] == picture_count - 1
                    && steps.iter().all(|&step| step > 0 && step <= widest_allowed),
                "{picture_count} pictures, {camera_count_limit} cameras: {chosen_indices:?}"
            );
        }
    }
}

fn tracks_of_shot(picture_count: usize, shift_at: impl Fn(usize) -> (f32, f32), mirror: bool) -> Vec<FrameTrack> {
    (0..picture_count)
        .map(|picture| FrameTrack {
            frame_number: picture as i32,
            camera: turned_camera("AUTO", shift_at(picture), mirror),
            camera_before: None,
            camera_after: None,
            objects: vec![],
            materials: vec![],
            lights: vec![],
        })
        .collect()
}

/// Cameras that lost the shift, or took the wrong sign, or those of other pictures are found out from 1 % on; the right
/// ones never.
#[test]
fn a_store_with_other_windows_is_found_out() {
    for (width, height) in [(1280, 720), (720, 1280), (540, 960)] {
        for mirror in [false, true] {
            for (picture_count, camera_count_limit) in [(1, 48), (7, 48), (200, 48), (200, 16)] {
                for shift in [(0.0, 0.0), (0.01, 0.0), (0.0, 0.05), (0.05, 0.0), (-0.3, 0.6)] {
                    let growing_shift = |picture: usize| (shift.0 * (1.0 + picture as f32 / 100.0), shift.1);
                    let tracks = tracks_of_shot(picture_count, growing_shift, mirror);
                    for is_at_least_square in [false, true] {
                        check_wrong_cameras(&tracks, camera_count_limit, (width, height), shift, is_at_least_square);
                    }
                }
            }
        }
    }
}

fn check_wrong_cameras(
    tracks: &[FrameTrack],
    camera_count_limit: usize,
    (width, height): (u32, u32),
    shift: (f32, f32),
    is_at_least_square: bool,
) {
    let case = format!(
        "{width}x{height}, {} pictures, {shift:?}, {is_at_least_square}",
        tracks.len()
    );
    let store_cameras_with = |change_window: &dyn Fn(CameraWindow) -> CameraWindow| -> Vec<StoreCamera> {
        camera_windows_of_shot(tracks, camera_count_limit, width, height)
            .into_iter()
            .map(|window| change_window(window).for_light_store(is_at_least_square))
            .collect()
    };
    let finds_wrong_camera = |store_cameras_with: &[StoreCamera]| {
        find_wrong_store_cameras("test", store_cameras_with, tracks, camera_count_limit, width, height).is_some()
    };
    let right_cameras = store_cameras_with(&|window| window);
    assert!(!finds_wrong_camera(&right_cameras), "a false alarm: {case}");
    // (where the cells of a wide picture are asked for in a square, a small shift up loses nothing)
    let loses_nothing = is_at_least_square && shift.0 == 0.0 && width > height;
    if shift != (0.0, 0.0) && !loses_nothing {
        let cameras_without_shift = store_cameras_with(&|window| CameraWindow {
            shift_at_distance_1: (0.0, 0.0),
            ..window
        });
        assert!(finds_wrong_camera(&cameras_without_shift), "not found: {case}");
    }
    if shift.0 != 0.0 {
        let cameras_with_wrong_sign = store_cameras_with(&|window| CameraWindow {
            shift_at_distance_1: (-window.shift_at_distance_1.0, window.shift_at_distance_1.1),
            ..window
        });
        assert!(finds_wrong_camera(&cameras_with_wrong_sign), "the sign: {case}");
    }
    assert!(
        finds_wrong_camera(&right_cameras[1..]),
        "the next pictures' cameras: {case}"
    );
}

/// All source files under a folder: their paths inside the project, and their text.
fn source_files(folder: &Path) -> Vec<(String, String)> {
    let mut files = vec![];
    for path in std::fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path()) {
        if path.is_dir() {
            files.extend(source_files(&path))
        } else if path
            .extension()
            .is_some_and(|extension| extension == "rs" || extension == "metal")
        {
            let inside = path.strip_prefix(env!("CARGO_MANIFEST_DIR")).unwrap();
            files.push((inside.display().to_string(), std::fs::read_to_string(&path).unwrap()));
        }
    }
    files
}

/// Nobody works a camera's window out by himself: the words of the lens are read in geometry.rs alone, but for the
/// lines named below.
#[test]
fn only_the_window_reads_the_lens() {
    const LENS_WORDS: [&str; 8] = [
        ".shift_x",
        ".shift_y",
        ".sensor_fit",
        ".lens_mm",
        ".sensor_width_mm",
        ".sensor_height_mm",
        "camera_eye_and_orientation",
        "Window {",
    ];
    /// the file, and how the line starts
    const ALLOWED_LINES: &[(&str, &str)] = &[
        // how large a thing is in the picture, wherever it stands
        (
            "src/render/motion.rs",
            "let magnification = camera.lens_mm / box_middle",
        ),
        ("src/render/motion.rs", "let sensor_area = camera.sensor_width_mm"),
        // the camera's way while the shutter is open
        (
            "src/render/camera_samples.rs",
            "match neighbour_camera.as_ref().map(camera_eye_and_orientation)",
        ),
        // the opening of the lens
        (
            "src/render/camera_samples.rs",
            "(camera.lens_mm * 1e-3 / (2.0 * f_number)",
        ),
        (
            "src/scene/tracks_file.rs",
            ".map_or(camera.lens_mm, |lens| lens as f32)",
        ),
    ];
    let is_allowed_line = |file: &str, line: &str| {
        ALLOWED_LINES
            .iter()
            .any(|(known_file, start)| *known_file == file && line.starts_with(start))
    };
    let is_code = |line: &str| !line.starts_with("//") && !line.starts_with("use ");
    let mut forbidden_lines = vec![];
    for (file, file_text) in source_files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src")) {
        if file.starts_with("src/geometry") {
            continue;
        }
        for (number, line) in file_text.lines().map(str::trim).enumerate() {
            let reads_lens = is_code(line) && LENS_WORDS.iter().any(|word| line.contains(word));
            if reads_lens && !is_allowed_line(&file, line) {
                forbidden_lines.push(format!("{file}:{}: {line}", number + 1));
            }
        }
    }
    assert!(
        forbidden_lines.is_empty(),
        "take geometry::Window instead (or name the line here, with the reason):\n{}",
        forbidden_lines.join("\n")
    );
}

/// The shaders' side: a camera of the store is asked through `ray_of_place_camera` and `place_camera_shows` alone, and
/// these two read the shift.
#[test]
fn the_shaders_ask_the_window_too() {
    let mut forbidden_lines = vec![];
    let (mut ray_users, mut view_users) = (0, 0);
    for (file, file_text) in source_files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders")) {
        let camera_names = names_of_type(&file_text, "PlaceCamera");
        let mut is_in_asked_function = false;
        for (number, line) in file_text.lines().enumerate() {
            let code = line.split("//").next().unwrap();
            is_in_asked_function |= code.starts_with("inline float3 ray_of_place_camera(")
                || code.starts_with("inline bool place_camera_shows(");
            if !is_in_asked_function {
                ray_users += code.contains("ray_of_place_camera(") as usize;
                view_users += code.contains("place_camera_shows(") as usize;
                let reads_axes =
                    |name: &&str| reads_member(code, name, &[".right", ".up", ".forward", ".shift_and_slant"]);
                if camera_names.iter().any(reads_axes) {
                    forbidden_lines.push(format!("{file}:{}: {}", number + 1, line.trim()));
                }
            }
            if code.starts_with('}') {
                is_in_asked_function = false;
            }
        }
    }
    assert!(
        forbidden_lines.is_empty(),
        "ask ray_of_place_camera or place_camera_shows instead:\n{}",
        forbidden_lines.join("\n")
    );
    assert_eq!(
        (ray_users, view_users),
        (1, 2),
        "ray_of_place_camera is asked by light_mark, place_camera_shows by light_need and is_cell_close"
    );
}

fn is_part_of_name(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

/// What a shader calls its things of this type (`Type name`, `Type* name`).
fn names_of_type<'a>(text: &'a str, type_name: &str) -> BTreeSet<&'a str> {
    text.split(type_name)
        .skip(1)
        .filter_map(|after| {
            after
                .trim_start_matches(['*', '&', ' '])
                .split(|character| !is_part_of_name(character))
                .next()
        })
        .filter(|name| !name.is_empty())
        .collect()
}

/// Does the code read one of these members of `name` (or of `name[..]`)?
fn reads_member(code: &str, name: &str, members: &[&str]) -> bool {
    code.match_indices(name).any(|(start, _)| {
        let before = code[..start].chars().last();
        if before.is_some_and(|character| is_part_of_name(character) || character == '.') {
            return false;
        }
        let mut after = &code[start + name.len()..];
        if after.starts_with('[') {
            after = after.split_once(']').map_or("", |(_, after)| after);
        }
        members.iter().any(|member| {
            after
                .strip_prefix(member)
                .is_some_and(|rest| !rest.starts_with(char::is_alphanumeric))
        })
    })
}

/// The window of a shifted picture is the same as that part of a wider one.
#[test]
fn a_shift_is_a_crop() {
    let wide = CameraWindow::of_camera(&turned_camera("HORIZONTAL", (0.0, 0.0), false), 3000, 3000);
    let mut camera = turned_camera("HORIZONTAL", (0.8, -0.5), false);
    camera.lens_mm *= 3.0;
    let part = CameraWindow::of_camera(&camera, 1000, 1000);
    for ((across, upward), (wide_across, wide_upward)) in
        [((0.0, 0.0), (1.6 / 3.0, -1.0 / 3.0)), ((1.0, 1.0), (2.6 / 3.0, 0.0))]
    {
        let in_wide = place_in_picture(&wide, wide_across, wide_upward, 7.0);
        let in_part = place_in_picture(&part, across, upward, 7.0);
        assert!((in_wide - in_part).length() < 1e-4);
    }
}
