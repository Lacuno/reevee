//! Matrices, places and the camera's axes.
use crate::scene::{CameraDesc, M4};
use glam::{Mat3, Quat, Vec3};

pub(crate) fn row(m: &M4, r: usize) -> [f32; 4] {
    [m[r * 4], m[r * 4 + 1], m[r * 4 + 2], m[r * 4 + 3]]
}

pub(crate) fn mat3_of(m: &M4) -> Mat3 {
    // glam is column-major: columns are (m[0][c], m[1][c], m[2][c])
    Mat3::from_cols(Vec3::new(m[0], m[4], m[8]), Vec3::new(m[1], m[5], m[9]), Vec3::new(m[2], m[6], m[10]))
}

pub(crate) fn xf_point(m: &M4, p: Vec3) -> Vec3 {
    mat3_of(m) * p + Vec3::new(m[3], m[7], m[11])
}

/// The picture's width and height at distance 1, as Blender fits the lens: AUTO takes the sensor's WIDTH along the picture's longer side (an upright
/// picture took its height, 24 mm, and came out 1.5 x too close); the sensor's height counts only for VERTICAL.
pub(crate) fn extents(c: &CameraDesc, w: u32, h: u32) -> (f32, f32) {
    let (up, mm) = match c.sensor_fit.to_ascii_uppercase().as_str() {
        "VERTICAL" => (true, c.sensor_height_mm.unwrap_or(c.sensor_width_mm)),
        "HORIZONTAL" => (false, c.sensor_width_mm),
        _ => (h > w, c.sensor_width_mm),
    };
    let e = mm / c.lens_mm;
    if up { (e * w as f32 / h as f32, e) } else { (e, e * h as f32 / w as f32) }
}

/// A camera with a negative scale (or under a mirrored parent) shows its picture mirrored, as in Blender. It is rendered by the camera
/// `cam_basis` gives, whose x axis is turned round, and the finished picture is turned back (render.rs).
pub(crate) fn mirrored(c: &CameraDesc) -> bool {
    mat3_of(&c.matrix).determinant() < 0.0
}

pub(crate) fn cam_basis(c: &CameraDesc) -> (Vec3, Quat) {
    let m = &c.matrix;
    let r = mat3_of(m);
    let x = if mirrored(c) { -r.x_axis } else { r.x_axis };
    let r = Mat3::from_cols(x.normalize(), r.y_axis.normalize(), r.z_axis.normalize());
    (Vec3::new(m[3], m[7], m[11]), Quat::from_mat3(&r).normalize())
}
