//! What all the steps that draw one picture read: its scene state with its light, its camera samples and the record
//! that the shaders get of it.
use super::*;
use crate::scene::FrameTrack;

/// The scene state that the buffers hold; kept while nothing changes from picture to picture.
pub(super) struct ShownSceneState {
    pub(super) object_states: Vec<ObjectState>,
    /// the changes of materials and lights as tracks.json has them, to tell whether the next frame looks the same
    material_and_light_changes: String,
    pub(super) scene_state_on_gpu: SceneStateOnGpu,
    pub(super) picture_light: PictureLight,
    pub(super) sun: Sun,
    pub(super) lamp_count: u32,
    /// what the visibility raster draws
    pub(super) mesh_draws: Vec<gpu::MeshDraw>,
    /// the corners of each one's box, in the world
    pub(super) box_corners_of_draw: Vec<[Vec3; 8]>,
}

/// One picture while it is drawn.
pub(super) struct Picture<'p> {
    pub(super) frame_number: i32,
    pub(super) track: &'p FrameTrack,
    pub(super) shown_scene_state: &'p ShownSceneState,
    pub(super) camera_samples: &'p CameraSamples,
    /// the first hit of every sample comes from the raster, unless the lens needs rays
    pub(super) takes_first_hits_from_raster: bool,
    /// what the shaders know of it
    pub(super) frame_record: FrameRecord,
}

impl ShownSceneState {
    pub(super) fn still_fits(&self, object_states: &[ObjectState], track: &FrameTrack) -> bool {
        self.object_states == object_states && self.material_and_light_changes == changes_as_text(track)
    }

    /// Writes the frame's materials and lamps, builds its ray structure and brings its light.
    pub(super) fn new(
        light_updater: &mut LightUpdater,
        track_index: usize,
        order_index: usize,
    ) -> Result<ShownSceneState, String> {
        let (loaded_scene, shot, light_store) = (
            light_updater.loaded_scene,
            light_updater.shot,
            light_updater.light_store,
        );
        let scene_state = shot.scene_state_at(track_index)?;
        let materials_and_lights = &scene_state.materials_and_lights;
        Gpu::write_buffer(&loaded_scene.material_buffer, &materials_and_lights.material_records);
        Gpu::write_buffer(&loaded_scene.parameter_buffer, &materials_and_lights.graph_parameters);
        if !materials_and_lights.lamp_records.is_empty() {
            Gpu::write_buffer(&light_store.picture_lamp_buffer, &materials_and_lights.lamp_records);
        }
        let (mesh_draws, mesh_draw_corners) = mesh_draws_and_corners(shot, light_updater.motion_meter, &scene_state);
        let scene_state_on_gpu = shot.put_on_gpu(scene_state.view());
        let light_store = if light_store.is_in_use() {
            light_updater.light_for_picture(&scene_state, &scene_state_on_gpu, order_index)?
        } else {
            PictureLight {
                light_buffer: light_store.pass_buffers[0].clone(),
                points_of_picture_alone: vec![],
                has_own_light_where_seen: false,
                gpu_ms: 0.0,
                log_note: String::new(),
            }
        };
        Ok(ShownSceneState {
            material_and_light_changes: changes_as_text(&loaded_scene.scene.tracks[track_index]),
            scene_state_on_gpu,
            picture_light: light_store,
            sun: materials_and_lights.sun,
            lamp_count: materials_and_lights.lamp_records.len() as u32,
            mesh_draws,
            box_corners_of_draw: mesh_draw_corners,
            object_states: scene_state.object_states,
        })
    }

    /// The next picture shows the same scene state: nothing of its light was made for it.
    pub(super) fn clear_light_update_notes(&mut self) {
        self.picture_light.points_of_picture_alone.clear();
        self.picture_light.has_own_light_where_seen = false;
        self.picture_light.gpu_ms = 0.0;
    }
}

fn changes_as_text(track: &FrameTrack) -> String {
    let material_changes = track
        .materials
        .iter()
        .map(|(material_index, change)| format!("m{material_index}:{change};"));
    let light_changes = track
        .lights
        .iter()
        .map(|(light_index, change)| format!("l{light_index}:{change};"));
    material_changes.chain(light_changes).collect()
}

fn mesh_draws_and_corners(
    shot: &ShotScene,
    motion_meter: &MotionMeter,
    scene_state: &SceneState,
) -> (Vec<gpu::MeshDraw>, Vec<[Vec3; 8]>) {
    const CAMERA_RAY_BITS: u32 = 3;
    const ALPHA_TEST_BIT: u32 = 0x8000_0000;
    let Instances {
        instance_records,
        placed_structure_of_instance: descriptors,
        ..
    } = &scene_state.instances;
    let is_visible = |&instance_index: &usize| descriptors[instance_index].ray_mask & CAMERA_RAY_BITS != 0;
    (0..instance_records.len())
        .filter(is_visible)
        .map(|instance_index| {
            let instance_record = &instance_records[instance_index];
            let mesh = &shot.mesh_records[instance_record.mesh_index as usize];
            let mesh_draw = gpu::MeshDraw {
                first_index: mesh.first_index as usize,
                triangle_count: mesh.triangle_count as usize,
                first_vertex: mesh.first_vertex as isize,
                instance_index,
                needs_alpha_test: instance_record.material_count_and_hit_bits & ALPHA_TEST_BIT != 0,
                seeing_sample_bits: u32::MAX,
            };
            let object_index = shot.shot_plan.shot_objects.object_of_instance[instance_index];
            (
                mesh_draw,
                motion_meter.box_corners_in_world(
                    instance_record.mesh_index as usize,
                    &scene_state.object_states[object_index].matrix,
                ),
            )
        })
        .unzip()
}

/// The record of a picture for the shaders.
pub(super) fn frame_record_of_picture(
    light_store: &LightStore,
    camera: &crate::scene::CameraDescription,
    shown_scene_state: &ShownSceneState,
    camera_samples: &CameraSamples,
    lean_way_bits: u32,
) -> Result<FrameRecord, String> {
    let (options, loaded_scene, shot) = (light_store.options, light_store.loaded_scene, light_store.shot);
    let map_to_show = ["shade-map", "lamp-rays", "lean-map"]
        .iter()
        .position(|debug_word| options.has_debug_word(debug_word))
        .map_or(0, |map_index| map_index as u32 + 1);
    let mut frame_record = FrameRecord {
        width: loaded_scene.width,
        height: loaded_scene.height,
        sample_count: loaded_scene.sample_count as u32,
        flags: loaded_scene.shader_flags | if light_store.is_in_use() { F_STORED_LIGHT } else { 0 },
        sun_irradiance: shown_scene_state.sun.irradiance,
        sun_direction: shown_scene_state.sun.direction,
        ambient_light: loaded_scene.ambient_light,
        haze_color: loaded_scene.haze_color,
        color_shaper: loaded_scene.color_shaper,
        haze_distance: loaded_scene.haze_distance,
        sky_strength: loaded_scene.scene.description.world.sky_strength,
        pixel_angle: camera_samples.pixel_angle,
        color_table_size: loaded_scene.color_table_size,
        sun_radius_tangent: shown_scene_state.sun.radius_tangent,
        clip_start: camera.clip_start,
        roughest_mirror: options.mirror_roughness_limit,
        nearness_limit: 0.25,
        texture_count: loaded_scene.texture_ids.len() as u32,
        point_count: shot.shot_plan.point_count as u32,
        ray_count: map_to_show,
        lamp_count: if options.has_debug_word("nolamps") {
            0
        } else {
            shown_scene_state.lamp_count
        },
        lamp_slot_count: loaded_scene.lamps_and_changes.lamp_slot_count as u32,
        tolerance_or_is_listed: (options.shade_tolerance * 16.0) as u32,
        attribute_count: loaded_scene.attribute_names.len() as u32,
        coincident_cells_start: shot.ray_structures.coincident_cells_start,
        coincident_bits_start: shot.ray_structures.coincident_bits_start,
        lean_bits: lean_way_bits,
        ..Default::default()
    };
    for left_out_kind in options.left_out_light_kinds.split(',') {
        match left_out_kind {
            "sun" => frame_record.flags &= !F_SUN,
            "lamps" => frame_record.lamp_count = 0,
            "reflections" => frame_record.flags |= F_NO_REFLECTIONS,
            _ => {}
        }
    }
    loaded_scene.compiled_flags_of_libraries[0].check_frame_flags(frame_record.flags)?;
    Ok(frame_record)
}
