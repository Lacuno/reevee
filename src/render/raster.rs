//! The raster finds the first hit of every sample: which object, which triangle. Each sample is a picture of its own,
//! as it looks through the lens at its own moment.
use super::*;
use glam::Vec4;

pub(super) fn encode_first_hits(
    raster_textures: &RasterTextures,
    command: &gpu::CommandBuffer,
    shot: &ShotScene,
    loaded_scene: &LoadedScene,
    picture: &Picture,
) {
    let camera_samples = &picture.camera_samples.samples;
    let sample_records: Vec<&[u8]> = camera_samples.iter().map(bytemuck::bytes_of).collect();
    let mut mesh_draws = picture.shown_scene_state.mesh_draws.clone();
    if loaded_scene.sample_count <= 32 {
        find_samples_that_see_draws(&mut mesh_draws, loaded_scene, picture);
    }
    let scene_state_on_gpu = &picture.shown_scene_state.scene_state_on_gpu;
    let raster_work = gpu::RasterWork {
        targets: raster_textures,
        vertex_indices: &loaded_scene.index_buffer,
        draws: &mesh_draws,
        vertex_buffers: &[
            (1, &loaded_scene.position_buffer),
            (7, &scene_state_on_gpu.instance_buffer),
        ],
        fragment_buffers: &[
            (3, &loaded_scene.uv_buffer),
            (4, &loaded_scene.index_buffer),
            (5, &shot.ray_structures.material_slot_buffer),
            (6, &shot.mesh_record_buffer),
            (7, &scene_state_on_gpu.instance_buffer),
            (8, &scene_state_on_gpu.material_index_buffer),
            (9, &loaded_scene.material_buffer),
            (10, &loaded_scene.texture_table_buffer),
        ],
        material_textures: &loaded_scene.textures,
        frame_record: bytemuck::bytes_of(&picture.frame_record),
        sample_records: &sample_records,
    };
    gpu::encode_raster(&loaded_scene.gpu, command, &raster_work);
}

/// An object is not drawn for the samples in whose picture its box lies wholly outside one side.
fn find_samples_that_see_draws(mesh_draws: &mut [gpu::MeshDraw], loaded_scene: &LoadedScene, picture: &Picture) {
    const LEAST_DRAWS_FOR_SEVERAL_THREADS: usize = 1000;
    let camera_samples = &picture.camera_samples.samples;
    let clip_start = picture.track.camera.clip_start;
    let view_planes_of_samples: Vec<[Vec4; 5]> = camera_samples
        .iter()
        .map(|sample| view_planes_of_sample(sample, loaded_scene, clip_start))
        .collect();
    let box_corners_of_draw = &picture.shown_scene_state.box_corners_of_draw;
    let find_samples_that_see = |draw_index: usize, mesh_draw: &mut gpu::MeshDraw| {
        let corners = &box_corners_of_draw[draw_index];
        let is_seen_by = |(view_planes, sample): (&[Vec4; 5], &CameraSample)| {
            let eye = Vec3::from_slice(&sample.eye[..3]);
            // (a hair of room for the roundings)
            let is_outside = |view_plane: &Vec4, corner: &Vec3| {
                view_plane.dot(corner.extend(1.0)) < -1e-3 - 1e-4 * corner.distance(eye)
            };
            !view_planes
                .iter()
                .any(|view_plane| corners.iter().all(|corner| is_outside(view_plane, corner)))
        };
        mesh_draw.seeing_sample_bits = view_planes_of_samples
            .iter()
            .zip(camera_samples)
            .enumerate()
            .fold(0, |sample_bits, (sample_index, sample)| {
                sample_bits | (is_seen_by(sample) as u32) << sample_index
            });
    };
    if mesh_draws.len() < LEAST_DRAWS_FOR_SEVERAL_THREADS {
        mesh_draws
            .iter_mut()
            .enumerate()
            .for_each(|(draw_index, mesh_draw)| find_samples_that_see(draw_index, mesh_draw));
    } else {
        for_each_in_parallel(mesh_draws, &find_samples_that_see);
    }
}

/// The four sides of what a sample sees and the nearest plane, as `raster_vertex` in the shaders projects: of each the
/// normal and the distance.
fn view_planes_of_sample(sample: &CameraSample, loaded_scene: &LoadedScene, clip_start: f32) -> [Vec4; 5] {
    let vector_of = |four: &[f32; 4]| Vec3::from_slice(&four[..3]);
    let (eye, forward, view_direction) = (
        vector_of(&sample.eye),
        vector_of(&sample.to_picture_middle),
        vector_of(&sample.view_direction),
    );
    let (picture_width_vector, picture_height_vector) = (
        vector_of(&sample.picture_width_vector),
        vector_of(&sample.picture_height_vector),
    );
    let (picture_width, picture_height) = (picture_width_vector.length(), picture_height_vector.length());
    let (right, up) = (
        picture_width_vector / picture_width,
        picture_height_vector / picture_height,
    );
    // what a place's x and y in the raster are, each as the normal of a plane
    let raster_x_normal = (right - view_direction * forward.dot(right)) * (2.0 / picture_width)
        - view_direction * (2.0 * sample.pixel_offset_lamp_and_lobe_numbers[0] / loaded_scene.width as f32);
    let raster_y_normal = (up - view_direction * forward.dot(up)) * (2.0 / picture_height)
        + view_direction * (2.0 * sample.pixel_offset_lamp_and_lobe_numbers[1] / loaded_scene.height as f32);
    [
        view_direction + raster_x_normal,
        view_direction - raster_x_normal,
        view_direction + raster_y_normal,
        view_direction - raster_y_normal,
        view_direction,
    ]
    .map(|normal| {
        let nearest_distance = if normal == view_direction { clip_start } else { 0.0 };
        normal.extend(-normal.dot(eye) - nearest_distance)
    })
}
