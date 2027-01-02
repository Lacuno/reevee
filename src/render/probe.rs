//! For tests: what lies at single pixels (--pick), and how far their stored light is from a reference computed with
//! very many rays (--ref-probe).
use super::*;

/// "x,y;x,y" as pixels; what is no pair of numbers is left out.
fn parse_pixel_list(pixel_list: &str) -> Vec<[u32; 2]> {
    let coordinate_pairs = pixel_list.split(';').map(|coordinate_pair| {
        coordinate_pair
            .split(',')
            .filter_map(|number| number.parse().ok())
            .collect::<Vec<u32>>()
    });
    coordinate_pairs
        .filter_map(|coordinate_pair| coordinate_pair.try_into().ok())
        .collect()
}

/// `first_hits`: per pixel the instance, the triangle and the distance of its first sample's first hit.
pub(super) fn print_picked_pixels(
    light_store: &LightStore,
    picture: &Picture,
    pixel_list: &str,
    first_hits: &GpuBuffer,
) {
    let loaded_scene = light_store.loaded_scene;
    let scene = &loaded_scene.scene.description;
    let hit_values: &[f32] = Gpu::read_buffer(first_hits, (loaded_scene.width * loaded_scene.height * 4) as usize);
    for [x, y] in parse_pixel_list(pixel_list) {
        if x >= loaded_scene.width || y >= loaded_scene.height {
            continue;
        }
        let hit_of_pixel = &hit_values[((y * loaded_scene.width + x) * 4) as usize..];
        let instance_index = hit_of_pixel[0] as usize;
        let object_index = light_store
            .shot
            .shot_plan
            .shot_objects
            .object_of_instance
            .get(instance_index);
        let object_name = object_index.map_or("?", |&object_index| scene.objects[object_index].name.as_str());
        let material_names = object_index.map(|&object_index| {
            let material_slots = picture.shown_scene_state.object_states[object_index]
                .material_of_slot
                .iter();
            let slot_names = material_slots.map(|material_index| {
                material_index.map_or("", |material_index| scene.materials[material_index].name.as_str())
            });
            slot_names.collect::<Vec<_>>().join("+")
        });
        println!(
            "pick {x},{y}: object {instance_index} '{object_name}' prim {} t {:.2} m, materials {}",
            hit_of_pixel[1] as u32,
            hit_of_pixel[2],
            material_names.unwrap_or_default()
        );
    }
}

/// What `reference_probe` writes for each pixel, in floats: the reference, the stored light, a sum for each of 64
/// groups of threads; then of the three light points round it their light and weights, and their places.
const FLOATS_PER_PIXEL: usize = 4 * (1 + 1 + 64 + 4 + 6);

pub(super) fn print_reference_light(light_store: &LightStore, picture: &Picture, pixel_list: &str) {
    let (options, loaded_scene, shot) = (light_store.options, light_store.loaded_scene, light_store.shot);
    let scene_state_on_gpu = &picture.shown_scene_state.scene_state_on_gpu;
    let picked_pixels = parse_pixel_list(pixel_list);
    let picked_count = picked_pixels.len();
    let pixel_buffer = loaded_scene.gpu.new_buffer_with(&picked_pixels);
    let probe_results = loaded_scene.gpu.new_shared_buffer(picked_count * FLOATS_PER_PIXEL * 4);
    let frame_record = FrameRecord {
        point_count: picked_count as u32,
        ray_count: options.reference_bounces,
        ..picture.frame_record
    };
    let mut buffers = shot.buffers_for_materials(
        scene_state_on_gpu,
        &loaded_scene.material_buffer,
        &loaded_scene.parameter_buffer,
    );
    buffers.extend([
        (12, &picture.shown_scene_state.picture_light.light_buffer),
        (14, &picture.camera_samples.sample_buffer),
        (16, &probe_results),
        (17, &pixel_buffer),
        (18, &shot.shot_plan.point_buffer),
        (22, &light_store.picture_lamp_buffer),
    ]);
    let kernel_arguments = gpu::KernelArguments {
        top_structure: &scene_state_on_gpu.top_structure.ray_structure,
        lower_structures: &shot.ray_structures.mesh_and_still_group_structures,
        material_textures: &loaded_scene.textures,
        buffers,
        small_records: vec![(13, bytemuck::bytes_of(&frame_record))],
        slot_textures: vec![(1, &loaded_scene.sky_light_texture)],
    };
    let command = loaded_scene.gpu.queue.commandBuffer().unwrap();
    gpu::encode_over_grid(
        &command,
        &loaded_scene.gpu.light_kernels.compute_reference_light,
        &kernel_arguments,
        gpu::threads_in_row(picked_count * 64),
        gpu::threads_in_row(64),
    );
    crate::profiler::run_and_wait(&command, "compute");
    let probe_results: &[f32] = Gpu::read_buffer(&probe_results, picked_count * FLOATS_PER_PIXEL);
    for (pixel_index, [x, y]) in picked_pixels.iter().enumerate() {
        let irradiance_over_pi = |irradiance: f32| irradiance / std::f32::consts::PI;
        let (reference_light, stored_light) = (
            &probe_results[pixel_index * 4..],
            &probe_results[(picked_count + pixel_index) * 4..],
        );
        println!(
            "ref {x},{y}: E/pi reference ({} bounces) {:.4} {:.4} {:.4} | cache {:.4} {:.4} {:.4} | t {:.2} m",
            options.reference_bounces,
            irradiance_over_pi(reference_light[0]),
            irradiance_over_pi(reference_light[1]),
            irradiance_over_pi(reference_light[2]),
            irradiance_over_pi(stored_light[0]),
            irradiance_over_pi(stored_light[1]),
            irradiance_over_pi(stored_light[2]),
            stored_light[3]
        );
        let nearby_point_light = &probe_results[(66 * picked_count + pixel_index * 4) * 4..][..16];
        println!(
            "    points: green {:.4} {:.4} {:.4} | open {:.0} {:.0} {:.0} | weight {:.2} {:.2} {:.2}",
            irradiance_over_pi(nearby_point_light[1]),
            irradiance_over_pi(nearby_point_light[5]),
            irradiance_over_pi(nearby_point_light[9]),
            nearby_point_light[3],
            nearby_point_light[7],
            nearby_point_light[11],
            nearby_point_light[12],
            nearby_point_light[13],
            nearby_point_light[14]
        );
        let point_places = &probe_results[(70 * picked_count + pixel_index * 6) * 4..][..24];
        for corner_index in 0..3 {
            let (point_place, point_surroundings) = (
                &point_places[corner_index * 4..],
                &point_places[12 + corner_index * 4..],
            );
            println!(
                "      at {:.3} {:.3} {:.3}, cell {:.3} m, closed {:.2} (within 2 cm {:.2}), moved {:.2} {:.2}",
                point_place[0],
                point_place[1],
                point_place[2],
                point_place[3],
                point_surroundings[0],
                point_surroundings[1],
                point_surroundings[2],
                point_surroundings[3]
            );
        }
    }
}
