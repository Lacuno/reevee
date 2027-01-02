//! The samples of a picture: for each where it looks through its pixel and the lens, at what moment the shutter is
//! open, and which points of the sun and the lamps it asks. The patterns are the same in every frame, so nothing
//! crawls.
use super::*;
use crate::scene::{CameraDescription, FrameTrack};

pub(super) struct CameraSampler {
    sample_count: usize,
    /// from an even number in 0..1 to a place under the pixel filter
    pixel_filter: Box<dyn Fn(f32) -> f32>,
    /// in which order each pattern goes through its strata, so that the patterns know nothing of each other
    shutter_order: Vec<usize>,
    sun_order: Vec<usize>,
    lamp_order: Vec<usize>,
    mirror_lobe_order: Vec<usize>,
    lens_order: Vec<usize>,
}

pub(super) struct CameraSamples {
    pub(super) samples: Vec<CameraSample>,
    pub(super) sample_buffer: GpuBuffer,
    /// 16 points round the sun's rim, which tell whether a place lies in a half shadow
    pub(super) sun_rim_directions: [[f32; 4]; 16],
    /// the width of a pixel at a distance of 1
    pub(super) pixel_angle: f32,
}

/// The sun as a disc in the sky.
struct SunDisc {
    direction: Vec3,
    x_axis: Vec3,
    y_axis: Vec3,
    radius_tangent: f32,
}

impl SunDisc {
    fn new(sun: &Sun) -> SunDisc {
        let direction = Vec3::from_slice(&sun.direction[..3]);
        let x_axis = if direction.z.abs() < 0.999 {
            Vec3::Z.cross(direction).normalize()
        } else {
            Vec3::X
        };
        SunDisc {
            direction,
            x_axis,
            y_axis: direction.cross(x_axis),
            radius_tangent: sun.radius_tangent,
        }
    }

    /// The direction to a point of the disc (its radius is 1).
    fn direction_to_point(&self, x: f32, y: f32) -> Vec3 {
        (self.direction + (self.x_axis * x + self.y_axis * y) * self.radius_tangent).normalize()
    }

    /// Point `sequence_position` of an even sequence over the disc (Roberts' R2 sequence).
    fn direction_to_sequence_point(&self, point_index: usize) -> [f32; 4] {
        let sequence_position = point_index as f64 + 0.5;
        let (x, y) = point_on_disc(
            (sequence_position * 0.754_877_666_246_692_7).fract() as f32,
            (sequence_position * 0.569_840_290_998_053_2).fract() as f32,
        );
        self.direction_to_point(x, y).extend(0.0).into()
    }
}

impl CameraSampler {
    /// The pixel filter: a Blackman-Harris window of 2 x Blender's filter_size px in all (the scene's pixel_filter /
    /// filter_size, else 1.5 px), or --filter-width (the whole window). Measured against EEVEE's lossless frame (median
    /// step/max-slope edge width over 2,100 edges): EEVEE 1.59 px; Reevee window 1.5 px 1.34, 2.25 px 1.49, 3.0 px
    /// 1.69. So Blender's 1.5 px is a radius: the window spans 3 px.
    pub(super) fn new(options: &Options, loaded_scene: &LoadedScene) -> CameraSampler {
        let scene = &loaded_scene.scene.description;
        let size_from_filter = scene.pixel_filter.as_ref().and_then(|filter_settings| {
            let filter_width = filter_settings.get("width").or(filter_settings.get("filter_size"))?;
            filter_width.as_f64().map(|filter_width| filter_width as f32)
        });
        let filter_size = size_from_filter.or(scene.filter_size).unwrap_or(1.5);
        let filter_window_pixels = options.filter_width_pixels.unwrap_or(FILTER_WINDOW_SCALE * filter_size);
        eprintln!("pixel filter: Blackman-Harris, window {filter_window_pixels:.2} px");
        let sample_count = loaded_scene.sample_count;
        CameraSampler {
            sample_count,
            pixel_filter: Box::new(new_blackman_harris_filter(filter_window_pixels)),
            shutter_order: shuffled_numbers(sample_count, 11),
            sun_order: shuffled_numbers(sample_count, 23),
            lamp_order: shuffled_numbers(sample_count, 37),
            mirror_lobe_order: shuffled_numbers(sample_count, 41),
            lens_order: shuffled_numbers(sample_count, 53),
        }
    }

    pub(super) fn samples_of_frame(
        &self,
        options: &Options,
        loaded_scene: &LoadedScene,
        track: &FrameTrack,
        sun: &Sun,
    ) -> CameraSamples {
        let camera_window = CameraWindow::of_camera(&track.camera, loaded_scene.width, loaded_scene.height);
        let sun_disc = SunDisc::new(sun);
        let mut camera_samples: Vec<CameraSample> = (0..self.sample_count)
            .map(|sample_index| self.camera_sample(sample_index, track, &camera_window, &sun_disc))
            .collect();
        let mut sun_rim_directions = [[0.0f32; 4]; 16];
        for (sample_index, camera_sample) in camera_samples.iter().enumerate() {
            sun_rim_directions[sample_index % 16] = camera_sample.rim_direction;
        }
        if self.sample_count >= 8 && !options.has_debug_word("lamps-all") {
            bring_lamp_corners_forward(&mut camera_samples);
        }
        CameraSamples {
            sample_buffer: loaded_scene.gpu.new_buffer_with(&camera_samples),
            samples: camera_samples,
            sun_rim_directions,
            pixel_angle: camera_window.size_at_distance_1().0 / loaded_scene.width as f32,
        }
    }

    /// The first number (0..1) of a sample in a pattern: the middle of its stratum, one of `sample_count` equal parts.
    fn first_number_in_pattern(&self, pattern_order: &[usize], sample_index: usize) -> f32 {
        (pattern_order[sample_index] as f32 + 0.5) / self.sample_count as f32
    }

    /// The second number of the same sample (Hammersley's point set, moved on by `sequence_shift`).
    fn second_number_in_pattern(&self, place_in_pattern: usize, sequence_shift: f32) -> f32 {
        (radical_inverse(place_in_pattern as u32) + 0.5 / self.sample_count as f32 + sequence_shift) % 1.0
    }

    fn camera_sample(
        &self,
        sample_index: usize,
        track: &FrameTrack,
        camera_window: &CameraWindow,
        sun_disc: &SunDisc,
    ) -> CameraSample {
        let sample_count = self.sample_count;
        let offset_in_pixel = [
            (self.pixel_filter)((sample_index as f32 + 0.5) / sample_count as f32),
            (self.pixel_filter)((radical_inverse(sample_index as u32) + 0.5 / sample_count as f32) % 1.0),
        ];
        // in [-1, 1]: how far into the half of the shutter's time before or after the frame
        let shutter_time = self.first_number_in_pattern(&self.shutter_order, sample_index) * 2.0 - 1.0;
        let (eye, orientation) = camera_at_shutter_time(track, camera_window, shutter_time);
        let (right, up, backward) = (orientation * Vec3::X, orientation * Vec3::Y, orientation * Vec3::Z);
        let forward =
            -backward + right * camera_window.shift_at_distance_1().0 + up * camera_window.shift_at_distance_1().1;
        let (picture_width, picture_height) = camera_window.size_at_distance_1();
        let (sun_x, sun_y) = point_on_disc(
            self.first_number_in_pattern(&self.sun_order, sample_index),
            self.second_number_in_pattern(self.sun_order[sample_index], 0.37),
        );
        let sun_direction = sun_disc.direction_to_point(sun_x, sun_y);
        // The penumbra test: 16 points round the sun's rim (measured against all 64 directions everywhere: 0.03 % of
        // pixels off by more than 4 levels; half of them inside the disc 0.05 %; 8 rays per pixel 0.2-0.8 %).
        let rim_angle = std::f32::consts::TAU * ((sample_index % 16) as f32 / 16.0 + 0.03);
        let rim_direction = sun_disc.direction_to_point(0.97 * rim_angle.cos(), 0.97 * rim_angle.sin());
        let (aperture_radius, focus_distance) = aperture_and_focus(&track.camera);
        let (lens_x, lens_y) = point_on_disc(
            self.first_number_in_pattern(&self.lens_order, sample_index),
            self.second_number_in_pattern(self.shutter_order[sample_index], 0.53),
        );
        let (lens_offset, focus_distance) = if aperture_radius > 0.0 {
            ((right * lens_x + up * lens_y) * aperture_radius, focus_distance)
        } else {
            (Vec3::ZERO, 0.0)
        };
        CameraSample {
            eye: eye.extend(1.0).into(),
            to_picture_middle: forward.extend(0.0).into(),
            picture_width_vector: (right * picture_width).extend(0.0).into(),
            picture_height_vector: (up * picture_height).extend(0.0).into(),
            pixel_offset_lamp_and_lobe_numbers: [
                offset_in_pixel[0],
                offset_in_pixel[1],
                self.first_number_in_pattern(&self.lamp_order, sample_index),
                self.first_number_in_pattern(&self.mirror_lobe_order, sample_index),
            ],
            sun_direction_and_lobe_number: sun_direction
                .extend(radical_inverse(self.lens_order[sample_index] as u32))
                .into(),
            // (the third: how far the time lies from the middle, for --tween)
            lamp_place_and_shutter_time: [
                self.first_number_in_pattern(&self.lamp_order, sample_index),
                self.second_number_in_pattern(self.lamp_order[sample_index], 0.21),
                shutter_time,
                0.0,
            ],
            lens_offset_and_focus_distance: lens_offset.extend(focus_distance).into(),
            view_direction: [-backward.x, -backward.y, -backward.z, 0.0],
            rim_direction: rim_direction.extend(0.0).into(),
            // The estimate in a half shadow: sample s takes points s, s + count, ... of one sequence, so each quarter
            // of them covers the disc too.
            penumbra_directions: std::array::from_fn(|point_index| {
                sun_disc.direction_to_sequence_point(sample_index + point_index * sample_count)
            }),
            wide_penumbra_directions: std::array::from_fn(|point_index| {
                sun_disc.direction_to_sequence_point(
                    sample_index + (point_index % 4) * sample_count + (point_index / 4) * 4 * sample_count,
                )
            }),
        }
    }
}

/// The camera on its way from the frame before to the frame after, while the shutter is open.
fn camera_at_shutter_time(track: &FrameTrack, camera_window: &CameraWindow, shutter_time: f32) -> (Vec3, glam::Quat) {
    let (eye, orientation) = (camera_window.eye(), camera_window.orientation());
    let (neighbour_camera, share_of_neighbour) = if shutter_time < 0.0 {
        (&track.camera_before, -shutter_time)
    } else {
        (&track.camera_after, shutter_time)
    };
    match neighbour_camera.as_ref().map(camera_eye_and_orientation) {
        Some((neighbour_eye, neighbour_orientation)) => (
            eye.lerp(neighbour_eye, share_of_neighbour),
            orientation.slerp(neighbour_orientation, share_of_neighbour),
        ),
        None => (eye, orientation),
    }
}

/// Depth of field (Blender's names): the radius of the aperture, focal length / f-number / 2, and the distance of what
/// is sharp, both in metres; 0: everything is sharp.
fn aperture_and_focus(camera: &CameraDescription) -> (f32, f32) {
    const ALL_SHARP: (f32, f32) = (0.0, 0.0);
    let Some(lens_settings) = &camera.dof else {
        return ALL_SHARP;
    };
    let is_lens_blur_on = lens_settings
        .get("use_dof")
        .or(lens_settings.get("use"))
        .and_then(|use_flag| use_flag.as_bool());
    if !is_lens_blur_on.unwrap_or(true) {
        return ALL_SHARP;
    }
    let number_of = |json_number: Option<&serde_json::Value>| {
        json_number.and_then(|json_number| json_number.as_f64()).unwrap_or(0.0) as f32
    };
    let f_number = number_of(lens_settings.get("aperture_fstop").or(lens_settings.get("fstop")));
    let focus_distance = number_of(lens_settings.get("focus_distance"));
    if f_number > 0.0 && focus_distance > 0.0 {
        (camera.lens_mm * 1e-3 / (2.0 * f_number), focus_distance)
    } else {
        ALL_SHARP
    }
}

/// The samples whose lamp points lie nearest the corners and the middle come first: the shader learns from them, and
/// the sum does not depend on the order.
fn bring_lamp_corners_forward(camera_samples: &mut [CameraSample]) {
    let corners_and_middle = [[0.0f32, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5]];
    for (place_index, lamp_target) in corners_and_middle.iter().enumerate() {
        let squared_distance = |camera_sample: &CameraSample| {
            (camera_sample.lamp_place_and_shutter_time[0] - lamp_target[0]).powi(2)
                + (camera_sample.lamp_place_and_shutter_time[1] - lamp_target[1]).powi(2)
        };
        let nearest_sample_index = (place_index..camera_samples.len())
            .min_by(|&a, &b| squared_distance(&camera_samples[a]).total_cmp(&squared_distance(&camera_samples[b])))
            .unwrap();
        camera_samples.swap(place_index, nearest_sample_index);
    }
}
