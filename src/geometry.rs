//! Matrices, and what a camera looks at.
use crate::scene::{CameraDescription, FrameTrack, Matrix};
use glam::{Mat3, Quat, Vec3};
#[cfg(test)]
mod tests;

pub(crate) fn matrix_row(matrix: &Matrix, row_index: usize) -> [f32; 4] {
    std::array::from_fn(|column| matrix[row_index * 4 + column])
}

/// The matrix without the move: turn and size.
pub(crate) fn rotation_and_scale_of(matrix: &Matrix) -> Mat3 {
    let column_vector = |row_index: usize| Vec3::new(matrix[row_index], matrix[row_index + 4], matrix[row_index + 8]);
    Mat3::from_cols(column_vector(0), column_vector(1), column_vector(2))
}

pub(crate) fn transform_point(matrix: &Matrix, point: Vec3) -> Vec3 {
    rotation_and_scale_of(matrix) * point + Vec3::new(matrix[3], matrix[7], matrix[11])
}

/// What a camera looks at: its place, its axes and the window that it looks through. This is the only place that makes
/// a window of a camera's lens, sensor and shift. Whoever asks what a camera sees, or where a place lies in its
/// picture, asks here; the shaders' side of it is in shaders/40_points.metal. (When each user worked the window out by
/// itself, three of them forgot the shift, and what lay only in the shifted picture got no light.) The fields are
/// private, so that nobody can take a window and leave its shift out.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraWindow {
    eye: Vec3,
    orientation: Quat,
    /// unit vectors; a mirrored camera's `right` is turned round, see `is_mirrored_camera`
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    /// the picture's whole width and height at distance 1
    size_at_distance_1: (f32, f32),
    /// how far the picture's middle lies from the axis at distance 1, to the right and up (a shifted lens)
    shift_at_distance_1: (f32, f32),
    /// the picture's width and height in pixels
    size_pixels: (f32, f32),
}

/// A camera as the shaders of the light store take it: the eye and the pixels per length at distance 1; right, up (each
/// with half the picture's size at distance 1) and forward; the shift and the lengths of the two slanted axes.
pub(crate) type StoreCamera = [[f32; 4]; 5];

impl CameraWindow {
    pub(crate) fn eye(&self) -> Vec3 {
        self.eye
    }

    pub(crate) fn orientation(&self) -> Quat {
        self.orientation
    }

    pub(crate) fn size_at_distance_1(&self) -> (f32, f32) {
        self.size_at_distance_1
    }

    pub(crate) fn shift_at_distance_1(&self) -> (f32, f32) {
        self.shift_at_distance_1
    }

    /// As Blender fits the lens: AUTO takes the sensor's width (also for an upright picture) along the picture's longer
    /// side; the sensor's height counts only for VERTICAL. The shift counts in the side that the lens is fitted to,
    /// along both axes.
    pub(crate) fn of_camera(camera: &CameraDescription, width: u32, height: u32) -> CameraWindow {
        let (fits_height, sensor_mm) = match camera.sensor_fit.to_ascii_uppercase().as_str() {
            "VERTICAL" => (true, camera.sensor_height_mm.unwrap_or(camera.sensor_width_mm)),
            "HORIZONTAL" => (false, camera.sensor_width_mm),
            _ => (height > width, camera.sensor_width_mm),
        };
        let fitted_side_at_distance_1 = sensor_mm / camera.lens_mm;
        let view_size = if fits_height {
            (
                fitted_side_at_distance_1 * width as f32 / height as f32,
                fitted_side_at_distance_1,
            )
        } else {
            (
                fitted_side_at_distance_1,
                fitted_side_at_distance_1 * height as f32 / width as f32,
            )
        };
        let shift_x = if is_mirrored_camera(camera) {
            -camera.shift_x
        } else {
            camera.shift_x
        };
        let (eye, orientation) = camera_eye_and_orientation(camera);
        CameraWindow {
            eye,
            orientation,
            right: orientation * Vec3::X,
            up: orientation * Vec3::Y,
            forward: orientation * -Vec3::Z,
            size_at_distance_1: view_size,
            shift_at_distance_1: (
                shift_x * fitted_side_at_distance_1,
                camera.shift_y * fitted_side_at_distance_1,
            ),
            size_pixels: (width as f32, height as f32),
        }
    }

    /// Half the picture's width and height at distance 1. (The height by way of the width: half of `size.1` differs in
    /// the last bit for upright pictures, and then a few hundred pixels do.)
    fn half_size_at_distance_1(&self) -> (f32, f32) {
        let half_width = 0.5 * self.size_at_distance_1.0;
        (half_width, half_width * (self.size_pixels.1 / self.size_pixels.0))
    }

    /// Does a ball reach into the picture? Never no where it does.
    pub(crate) fn sees_ball(&self, ball_middle: Vec3, radius: f32) -> bool {
        let eye_to_middle = ball_middle - self.eye;
        let distance_along_view = eye_to_middle.dot(self.forward);
        let (half_width, half_height) = self.half_size_at_distance_1();
        let (shift_x, shift_y) = self.shift_at_distance_1;
        distance_along_view > -radius
            && (eye_to_middle.dot(self.right) - shift_x * distance_along_view).abs()
                < half_width * distance_along_view.max(0.0) + radius * (1.0 + shift_x.abs() + half_width)
            && (eye_to_middle.dot(self.up) - shift_y * distance_along_view).abs()
                < half_height * distance_along_view.max(0.0) + radius * (1.0 + shift_y.abs() + half_height)
    }

    /// `is_at_least_square`: as if the picture were at least as high as wide. Which cells count as close to a camera is
    /// asked so.
    pub(crate) fn for_light_store(&self, is_at_least_square: bool) -> StoreCamera {
        let (half_width, _) = self.half_size_at_distance_1();
        let half_height = if is_at_least_square {
            half_width * (self.size_pixels.1 / self.size_pixels.0).max(1.0)
        } else {
            half_width * self.size_pixels.1 / self.size_pixels.0
        };
        let (shift_x, shift_y) = self.shift_at_distance_1;
        [
            self.eye.extend(self.size_pixels.0 / self.size_at_distance_1.0).into(),
            self.right.extend(half_width).into(),
            self.up.extend(half_height).into(),
            self.forward.extend(0.0).into(),
            [
                shift_x,
                shift_y,
                (1.0 + shift_x * shift_x).sqrt(),
                (1.0 + shift_y * shift_y).sqrt(),
            ],
        ]
    }

    /// For the pictures between two finished ones (shaders/60_tween_read.metal).
    pub(crate) fn for_between_pictures(&self) -> [[f32; 4]; 4] {
        [
            self.eye.extend(self.shift_at_distance_1.0).into(),
            self.right.extend(self.size_at_distance_1.0).into(),
            self.up.extend(self.size_at_distance_1.1).into(),
            self.forward.extend(self.shift_at_distance_1.1).into(),
        ]
    }

    /// The direction of a place in the picture, as the picture's own rays have it: -1 to 1 from left to right and from
    /// the bottom to the top. Its length along the axis is 1.
    fn ray_through(&self, across: f32, upward: f32) -> Vec3 {
        self.forward
            + self.right * self.shift_at_distance_1.0
            + self.up * self.shift_at_distance_1.1
            + self.right * (across * 0.5 * self.size_at_distance_1.0)
            + self.up * (upward * 0.5 * self.size_at_distance_1.1)
    }
}

/// From which of the shot's pictures the light store takes its cameras: at most so many, evenly spread over all of
/// tracks.json, so that a picture comes out the same in any run.
fn picture_indices_for_store(picture_count: usize, camera_count_limit: usize) -> impl Iterator<Item = usize> {
    let camera_count = picture_count.min(camera_count_limit);
    (0..camera_count).map(move |camera_index| {
        if camera_count > 1 {
            camera_index * (picture_count - 1) / (camera_count - 1)
        } else {
            0
        }
    })
}

/// The windows of those cameras.
pub(crate) fn camera_windows_of_shot(
    tracks: &[FrameTrack],
    camera_count_limit: usize,
    width: u32,
    height: u32,
) -> Vec<CameraWindow> {
    picture_indices_for_store(tracks.len(), camera_count_limit)
        .map(|picture_index| CameraWindow::of_camera(&tracks[picture_index].camera, width, height))
        .collect()
}

/// Do the cameras that a part of the light store works with show what the pictures show? Each is held against the four
/// corners of its picture, so that a shift, a fit or a sign that got lost on the way (from a thousandth of the picture
/// on) is found before anything is rendered. Out: what is wrong, for the log.
pub(crate) fn find_wrong_store_cameras(
    store_part: &str,
    store_cameras: &[StoreCamera],
    tracks: &[FrameTrack],
    camera_count_limit: usize,
    width: u32,
    height: u32,
) -> Option<String> {
    const CLOSE_TO_CORNER: f32 = 0.998;
    let picture_indices: Vec<usize> = picture_indices_for_store(tracks.len(), camera_count_limit).collect();
    let camera_shows_its_picture = |camera_index: usize| {
        let window = CameraWindow::of_camera(&tracks[picture_indices[camera_index]].camera, width, height);
        store_cameras.get(camera_index).is_some_and(|store_camera| {
            let between_eyes = window.eye - Vec3::from_slice(&store_camera[0]);
            [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
                .iter()
                .all(|(across, upward)| {
                    let to_corner = window.ray_through(across * CLOSE_TO_CORNER, upward * CLOSE_TO_CORNER);
                    store_camera_shows(store_camera, between_eyes + to_corner)
                })
        })
    };
    let wrong_indices: Vec<usize> = (0..picture_indices.len())
        .filter(|&camera_index| !camera_shows_its_picture(camera_index))
        .collect();
    let first_wrong = *wrong_indices.first()?;
    Some(format!(
        "{store_part}: {} of its {} cameras do not see the whole picture that is drawn, first at frame {}",
        wrong_indices.len(),
        picture_indices.len(),
        tracks[picture_indices[first_wrong]].frame_number
    ))
}

/// Says so at once, before the first picture, and keeps it for the summary line.
pub(crate) fn print_store_camera_warning(fault_text: &str) {
    eprintln!(
        "WARNING: {fault_text}. Parts of the pictures may be without light points: stop here. (src/geometry.rs, \
         `fault_of_store_cameras`)"
    );
    HAS_WRONG_STORE_CAMERAS.store(true, std::sync::atomic::Ordering::SeqCst);
}
pub(crate) static HAS_WRONG_STORE_CAMERAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// As the shaders ask it, without a margin: does their camera show this place (from its eye)?
fn store_camera_shows(camera: &StoreCamera, from_eye: Vec3) -> bool {
    let [_, right, up, forward, shift] = camera;
    let distance_along_view = from_eye.dot(Vec3::from_slice(forward));
    let is_within_side = |half_axis: &[f32; 4], shift_along_axis: f32| {
        (from_eye.dot(Vec3::from_slice(half_axis)) - shift_along_axis * distance_along_view).abs()
            <= half_axis[3] * distance_along_view
    };
    distance_along_view > 0.0 && is_within_side(right, shift[0]) && is_within_side(up, shift[1])
}

/// A camera with a negative scale (or under a mirrored parent) shows its picture mirrored, as in Blender. It is
/// rendered by a camera whose right axis is turned round, and the finished picture is turned back (render/write.rs).
pub(crate) fn is_mirrored_camera(camera: &CameraDescription) -> bool {
    rotation_and_scale_of(&camera.matrix).determinant() < 0.0
}

/// (for `CameraWindow`, and for the way of a camera while the shutter is open)
pub(crate) fn camera_eye_and_orientation(camera: &CameraDescription) -> (Vec3, Quat) {
    let matrix = &camera.matrix;
    let axes = rotation_and_scale_of(matrix);
    let right = if is_mirrored_camera(camera) {
        -axes.x_axis
    } else {
        axes.x_axis
    };
    let axes = Mat3::from_cols(right.normalize(), axes.y_axis.normalize(), axes.z_axis.normalize());
    let eye = Vec3::new(matrix[3], matrix[7], matrix[11]);
    (eye, Quat::from_mat3(&axes).normalize())
}
