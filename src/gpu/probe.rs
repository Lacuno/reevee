//! May several objects go to the raster as one draw of several instances? For that the GPU must count a draw's
//! triangles anew for each instance (`primitive_id`) and number the instances on from the first one. Apple documents
//! the second, not the first (Metal Shading Language Specification of June 2026: "the per-primitive identifier"), so
//! the GPU is asked once, with a picture of four pixels: two triangles, shown by the objects 1 and 2. Another answer
//! than expected: each object is a draw of its own, the same picture, only slower.
use super::*;
use crate::types::{CameraSample, FrameRecord, InstanceRecord};

const WIDTH: u32 = 4;

pub(super) fn can_draw_several_instances(gpu: &Gpu) -> bool {
    // (a test: as if the GPU had answered otherwise)
    if std::env::var("REEVEE_ONE_DRAW").is_ok_and(|setting| setting == "0") {
        return false;
    }
    let hits = draw_two_objects(gpu);
    let expected_hits = [[1, 0], [1, 1], [2, 0], [2, 1]]; // object and triangle in each pixel
    if hits != expected_hits {
        eprintln!(
            "note: this chip numbers the triangles of several instances in its own way ({hits:?}): every object is \
             drawn on its own"
        );
    }
    hits == expected_hits
}

fn draw_two_objects(gpu: &Gpu) -> Vec<[u32; 2]> {
    // triangle t covers the middle of pixel t; object 2 shows both two pixels further right
    let corners_of_triangle = |triangle_index: usize| {
        let x = triangle_index as f32 * 0.25 - 0.5;
        [[x, -2.0, 1.0], [x + 0.25, -2.0, 1.0], [x + 0.125, 2.0, 1.0]]
    };
    let positions: Vec<[f32; 3]> = (0..2).flat_map(corners_of_triangle).collect();
    let instance_moved_right_by = |x: f32| InstanceRecord {
        to_world: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        ..Default::default()
    };
    let (positions, indices, instances) = (
        gpu.new_buffer_with(&positions),
        gpu.new_buffer_with(&[0u32, 1, 2, 3, 4, 5]),
        gpu.new_buffer_with(&[
            instance_moved_right_by(9.0),
            instance_moved_right_by(0.0),
            instance_moved_right_by(0.5),
        ]),
    );
    let frame_record = FrameRecord {
        width: WIDTH,
        height: 1,
        clip_start: 0.5,
        ..bytemuck::Zeroable::zeroed()
    };
    let camera_sample = CameraSample {
        picture_width_vector: [1.0, 0.0, 0.0, 0.0],
        picture_height_vector: [0.0, 1.0, 0.0, 0.0],
        to_picture_middle: [0.0, 0.0, 1.0, 0.0],
        view_direction: [0.0, 0.0, 1.0, 0.0],
        ..Default::default()
    };
    let targets = RasterTextures::new(gpu, WIDTH, 1, 1);
    let work = RasterWork {
        targets: &targets,
        vertex_indices: &indices,
        draws: &[],
        vertex_buffers: &[(1, &positions), (7, &instances)],
        fragment_buffers: &[],
        material_textures: &[],
        frame_record: bytemuck::bytes_of(&frame_record),
        sample_records: &[],
    };
    let two_objects = MeshDraw {
        first_index: 0,
        triangle_count: 2,
        first_vertex: 0,
        instance_index: 1,
        needs_alpha_test: false,
        seeing_sample_bits: u32::MAX,
    };
    let command = gpu.queue.commandBuffer().unwrap();
    let render_pass = MTLRenderPassDescriptor::new();
    targets.attach_to_pass(&render_pass, 0);
    let encoder = command.renderCommandEncoderWithDescriptor(&render_pass).unwrap();
    encoder.setRenderPipelineState(&gpu.raster_pipelines.solid);
    bind_raster_resources(gpu, &encoder, &work, bytemuck::bytes_of(&camera_sample));
    draw_instances(&encoder, &indices, &two_objects, 2);
    encoder.endEncoding();
    let hits = gpu.new_shared_buffer(256);
    targets.copy_row_to_buffer(&command, WIDTH as usize, &hits);
    command.commit();
    command.waitUntilCompleted();
    exit_on_gpu_error(&command);
    Gpu::read_buffer(&hits, WIDTH as usize).to_vec()
}
