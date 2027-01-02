//! The stored light: for every light point, pass after pass (pass 0: sky, sun and lamps; each later pass one bounce
//! more), in buffers on the GPU. Here the buffers themselves; the files light_*.rs beside this one fill and change
//! them: light_seen.rs (which points matter), light_passes.rs (the passes), light_bright.rs (small bright surfaces),
//! light_difference.rs (how two scene states differ), light_reach.rs (which points a change reaches). What changes from
//! picture to picture lies in `Cell`s, because the passes read it while others hold the store.
use super::*;
use std::cell::{Cell, RefCell};

pub(super) struct LightStore<'a> {
    pub(super) options: &'a Options,
    pub(super) loaded_scene: &'a LoadedScene,
    pub(super) timeline: &'a Timeline<'a>,
    pub(super) shot: &'a ShotScene<'a>,
    /// pass 0 and the bounces
    pub(super) pass_count: usize,
    /// lamp slots of a saved scene state. Lamps with one common factor keep each bounce's part apart, as local updates
    /// need them
    pub(super) saved_slot_count: usize,
    /// lamp slots of a light keyframe that is mixed: lamps with one common factor as one sum
    pub(super) mixed_slot_count: usize,
    /// by how many powers of two fewer rays an unseen point gets, one byte per pass; 0: all points get the same
    pub(super) ray_halvings_of_unseen_points: u32,
    pub(super) light_pass_flags: u32,
    pub(super) has_rough_mirrors: bool,

    // ---- cameras, to find out what is seen
    /// up to 16 of the shot's cameras, for cells that get more rays close to one
    pub(super) close_cell_cameras: Vec<StoreCamera>,
    pub(super) close_cell_camera_count: u32,
    pub(super) refines_close_cells: bool,
    /// up to 48 of the shot's cameras, which mark the points they see
    pub(super) seen_camera_count: usize,
    pub(super) seen_camera_buffer: GpuBuffer,
    /// three planes of a byte per point: seen; in cells that are not small in the picture; looked at in any way
    pub(super) seen_marks_buffer: GpuBuffer,
    /// Per point: how far its light is looked up by what the cameras see. 0: by nothing; p: its light up to pass p - 1,
    /// by the rays of pass p; `pass_count`: seen itself, or beside something seen. Local updates compute no more than
    /// that.
    pub(super) needed_passes: RefCell<Vec<u8>>,
    /// the scene states with changing objects that `mark_seen_points_of_shot` looked at, until `find_needed_passes` has used
    /// them
    pub(super) scene_states_for_needed_passes: RefCell<Vec<SceneStateForNeededPasses>>,

    // ---- the light, 8 bytes per point
    pub(super) pass_buffers: Vec<GpuBuffer>,
    /// direct light of sun and lamps
    pub(super) sun_and_lamp_buffer: GpuBuffer,
    /// the bounced light of each lamp slot
    pub(super) bounced_slot_buffer: GpuBuffer,
    /// the direct light of each lamp slot
    pub(super) direct_slot_buffer: GpuBuffer,
    /// this frame's lamps at every point
    pub(super) lamp_buffer: GpuBuffer,
    /// this frame's light with its lamp slots added up
    pub(super) combined_buffer: GpuBuffer,

    // ---- what the passes read
    pub(super) light_material_buffer: GpuBuffer,
    /// the lamps as the picture sees them
    pub(super) picture_lamp_buffer: GpuBuffer,
    /// the lamps as the passes see them; behind them BRIGHT_PLACES_ROOM places on bright surfaces, then the table of
    /// their densities
    pub(super) light_source_buffer: RefCell<GpuBuffer>,
    /// how many bright places there are, and where they start in `light_source_buffer` (in the upper 16 bits)
    pub(super) packed_bright_places: Cell<u32>,
    /// rays that a seen point sends to bright places it chooses itself, where glowing things are a good part of the
    /// light
    pub(super) emitter_ray_count: Cell<u32>,
    pub(super) emitter_ray_limit: u32,
    /// --later-rays does not count for now
    pub(super) ignores_later_rays: Cell<bool>,
    /// some surface changes what it emits in this shot
    pub(super) emission_changes: Cell<bool>,
    /// So many points are seen that it pays to weigh the bright places (with 20,000 the weighing costs more)
    pub(super) weighs_bright_places: Cell<bool>,
    /// what pass 1 takes for the light of pass 0, instead of that pass's own buffer
    pub(super) first_pass_light_override: RefCell<Option<GpuBuffer>>,
    /// A point's rays are added up thread by thread, so how many threads share it decides the last digit of its light.
    /// The one list that used to hold every point twice (`add_whole_blocks`) is shared out as if it still did: 2 for
    /// it, else 1.
    pub(super) thread_share_repeats: Cell<usize>,
    /// where threads that share a point's rays add up, and its size in bytes
    pub(super) ray_sum_buffer: RefCell<GpuBuffer>,
    pub(super) ray_sum_byte_count: Cell<usize>,
    pub(super) shares_rays_between_threads: bool,
    /// for a slot of a shader that it does not read
    pub(super) unused_buffer: GpuBuffer,

    // ---- points that no ray of `find_needed_passes` met
    /// objects whose points were written since the last `fill_gaps`
    pub(super) instances_with_new_points: RefCell<Vec<usize>>,
    pub(super) light_sources_of_gaps: RefCell<Option<GapSources>>,
    /// all light is computed more than once in this shot; else a pass's list of sources goes as soon as it was used
    pub(super) recomputes_all_light_later: Cell<bool>,

    // ---- small bright surfaces
    /// per lamp slot: how bright it ever gets
    pub(super) greatest_slot_strengths: Vec<f32>,
    /// mean brightness of what is seen, as `find_bright_places` found it last, and in the base frame
    pub(super) mean_seen_brightness: Cell<f32>,
    pub(super) mean_seen_brightness_at_base_frame: Cell<f32>,
    /// points that only the base frame's bright surfaces need
    pub(super) points_needed_for_bright_places_only: std::sync::RwLock<std::collections::HashSet<u32>>,
    pub(super) base_frame_bright_places: RefCell<Option<BrightPlaces>>,
    /// the instance that --local-mix last named as growing
    pub(super) last_reported_growing_instance: RefCell<Option<usize>>,
}

/// A scene state as the rays meet it.
#[derive(Clone)]
pub(super) struct SceneStateOnGpu {
    pub(super) top_structure: TopStructure,
    pub(super) instance_buffer: GpuBuffer,
    pub(super) material_index_buffer: GpuBuffer,
}

impl<'a> LightStore<'a> {
    pub(super) fn new(
        options: &'a Options,
        loaded_scene: &'a LoadedScene,
        timeline: &'a Timeline<'a>,
        shot: &'a ShotScene<'a>,
    ) -> Result<LightStore<'a>, String> {
        let gpu = &loaded_scene.gpu;
        let (slot_count, has_lamp_group) = (
            loaded_scene.lamps_and_changes.lamp_slot_count,
            loaded_scene.lamps_and_changes.lamp_group_brightest_track.is_some(),
        );
        let point_count = shot.shot_plan.point_count;
        let pass_count = 1 + options.bounce_count.max(1) as usize;
        let ray_halvings_of_unseen_points = find_ray_halvings_of_unseen_points(options);
        let close_cell_cameras = find_close_cell_cameras(options, loaded_scene);
        let (seen_camera_count, seen_camera_buffer) = upload_seen_cameras(options, loaded_scene);
        let is_in_use = !options.ignores_stored_light && point_count > 0;
        // 8 bytes per point where the store is in use
        let new_light_buffer = |values_per_point: usize| {
            gpu.new_shared_buffer(if is_in_use && values_per_point > 0 {
                point_count * 8 * values_per_point
            } else {
                16
            })
        };
        let light_pass_flags = loaded_scene.shader_flags & !(F_ONE_SHADOW_WALK | F_ASK_ALL_LAMPS | F_SHADE_ONCE);
        loaded_scene.compiled_flags_of_libraries[1].check_frame_flags(light_pass_flags)?;
        let lamp_capacity = loaded_scene.lamps_and_changes.lamps_that_can_shine.len().max(1);
        Ok(LightStore {
            options,
            loaded_scene,
            timeline,
            shot,
            pass_count,
            saved_slot_count: if has_lamp_group { pass_count - 1 } else { slot_count },
            mixed_slot_count: if has_lamp_group { 1 } else { slot_count },
            ray_halvings_of_unseen_points,
            light_pass_flags,
            has_rough_mirrors: loaded_scene.compiled_flags_of_libraries[0].has_rough_mirrors,
            close_cell_camera_count: close_cell_cameras.len() as u32,
            refines_close_cells: !options.has_debug_word("no-close") && !close_cell_cameras.is_empty(),
            close_cell_cameras,
            seen_camera_count,
            seen_camera_buffer,
            seen_marks_buffer: gpu.new_shared_buffer(
                if options.ignores_stored_light || ray_halvings_of_unseen_points == 0 {
                    16
                } else {
                    point_count * 3
                },
            ),
            needed_passes: RefCell::new(vec![
                pass_count as u8;
                if options.ignores_stored_light { 0 } else { point_count }
            ]),
            scene_states_for_needed_passes: Default::default(),
            pass_buffers: (0..if is_in_use { pass_count } else { 1 })
                .map(|_| new_light_buffer(1))
                .collect(),
            sun_and_lamp_buffer: new_light_buffer(1),
            bounced_slot_buffer: new_light_buffer(slot_count * pass_count.saturating_sub(1).clamp(1, 3)),
            direct_slot_buffer: new_light_buffer(slot_count + 1),
            lamp_buffer: new_light_buffer(1),
            combined_buffer: new_light_buffer(slot_count.min(1)),
            light_material_buffer: gpu.new_buffer_with(&loaded_scene.unanimated_materials.records),
            picture_lamp_buffer: gpu.new_shared_buffer(lamp_capacity * std::mem::size_of::<LampRecord>()),
            // (the first size: `use_bright_places` makes room where a scene needs more)
            light_source_buffer: RefCell::new(gpu.new_shared_buffer(
                (lamp_capacity + BRIGHT_PLACE_CAPACITY) * std::mem::size_of::<LampRecord>()
                    + first_density_table_word_count(shot) * 4,
            )),
            packed_bright_places: Cell::new(0),
            emitter_ray_count: Cell::new(0),
            emitter_ray_limit: if slot_count == 0 && ray_halvings_of_unseen_points != 0 {
                number_from_environment("REEVEE_GLOW_RAYS", RAYS_TO_EMITTERS as f32) as u32
            } else {
                0
            },
            ignores_later_rays: Cell::new(false),
            emission_changes: Cell::new(false),
            weighs_bright_places: Cell::new(false),
            first_pass_light_override: Default::default(),
            thread_share_repeats: Cell::new(1),
            ray_sum_buffer: RefCell::new(gpu.new_shared_buffer(16)),
            ray_sum_byte_count: Cell::new(16),
            shares_rays_between_threads: !options.has_debug_word("no-split"),
            unused_buffer: gpu.new_shared_buffer(16),
            instances_with_new_points: Default::default(),
            light_sources_of_gaps: Default::default(),
            recomputes_all_light_later: Cell::new(true),
            greatest_slot_strengths: find_greatest_slot_strengths(loaded_scene, timeline)?,
            mean_seen_brightness: Cell::new(0.0),
            mean_seen_brightness_at_base_frame: Cell::new(0.0),
            points_needed_for_bright_places_only: Default::default(),
            base_frame_bright_places: Default::default(),
            last_reported_growing_instance: Default::default(),
        })
    }

    pub(super) fn is_in_use(&self) -> bool {
        !self.options.ignores_stored_light && self.shot.shot_plan.point_count > 0
    }

    /// The light points of an instance.
    pub(super) fn point_range_of_instance(&self, instance_index: usize) -> std::ops::Range<usize> {
        self.shot.shot_plan.point_layout.point_range_of_instance(instance_index)
    }

    pub(super) fn point_records(&self) -> &[[u32; 4]] {
        Gpu::read_buffer(&self.shot.shot_plan.point_buffer, self.shot.shot_plan.point_count)
    }

    /// Moves the points first..end of the grid out of the solids that stand on their faces (`light_place`): once all
    /// points in the base frame, and those of an object that shows another mesh at its own scene state. Out: the GPU's
    /// ms.
    pub(super) fn move_points_out_of_solids(
        &self,
        scene_state_on_gpu: &SceneStateOnGpu,
        first_point: usize,
        end_point: usize,
    ) -> f64 {
        if self.shot.shot_plan.leaves_points_in_solids {
            return 0.0;
        }
        let lower_structures = self.shot.ray_structures.with_covered_faces();
        let mut total_ms = 0.0;
        for (block_start, block_end) in gpu::split_into_blocks(first_point..end_point, 1 << 20) {
            let point_range = [block_start as u32, block_end as u32];
            let mut buffers = self.shot.buffers_for_rays(scene_state_on_gpu);
            buffers.push((17, &self.shot.shot_plan.point_buffer));
            let camera_bytes: &[u8] = if self.refines_close_cells {
                bytemuck::cast_slice(&self.close_cell_cameras)
            } else {
                bytemuck::bytes_of(&point_range)
            };
            let camera_count = if self.refines_close_cells {
                self.close_cell_camera_count
            } else {
                0
            };
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &scene_state_on_gpu.top_structure.ray_structure,
                lower_structures: &lower_structures,
                material_textures: &[],
                buffers,
                small_records: vec![
                    (19, bytemuck::bytes_of(&point_range)),
                    (12, camera_bytes),
                    (14, bytemuck::bytes_of(&camera_count)),
                ],
                slot_textures: vec![],
            };
            total_ms += self.loaded_scene.gpu.run_kernel_and_wait(
                &self.loaded_scene.gpu.light_kernels.move_points_out_of_solids,
                &kernel_arguments,
                block_end - block_start,
            );
        }
        total_ms
    }

    /// Room to keep `count` points of a scene state: every pass, sun and lamps, the lamp slots, the slots' direct
    /// light.
    pub(super) fn new_buffers_for_saved_points(&self, saved_count: usize) -> Vec<GpuBuffer> {
        let gpu = &self.loaded_scene.gpu;
        let slot_counts = [
            self.saved_slot_count.max(1),
            self.loaded_scene.lamps_and_changes.lamp_slot_count + 1,
        ];
        (0..self.pass_count + 1)
            .map(|_| gpu.new_shared_buffer(saved_count * 8))
            .chain(slot_counts.map(|slot_count| gpu.new_shared_buffer(saved_count * 8 * slot_count)))
            .collect()
    }

    /// Saves every light buffer at a list of points, or puts the saved values back. Only sent: whoever reads or writes
    /// these values on the CPU waits first (`profiler::wait_for_sent_ms`).
    pub(super) fn save_or_restore_points(
        &self,
        point_list: &GpuBuffer,
        saved_count: usize,
        saved_buffers: &[GpuBuffer],
        restores: bool,
    ) {
        let gpu = &self.loaded_scene.gpu;
        let slot_count = self.loaded_scene.lamps_and_changes.lamp_slot_count;
        let pass_count = self.pass_count;
        let command = gpu.queue.commandBuffer().unwrap();
        // (sun and lamps twice: with the slots, then with the slots' direct light)
        let light_buffers = self
            .pass_buffers
            .iter()
            .chain([&self.sun_and_lamp_buffer, &self.sun_and_lamp_buffer]);
        for (buffer_index, light_buffer) in light_buffers.enumerate() {
            let is_direct_slots = buffer_index > pass_count;
            let copied_slot_count = if is_direct_slots {
                slot_count as u32 + 1
            } else if buffer_index == pass_count {
                self.saved_slot_count as u32
            } else {
                0
            };
            let copy_parameters = [
                saved_count as u32,
                restores as u32,
                copied_slot_count,
                self.shot.shot_plan.point_count as u32,
            ];
            let slots_buffer = if is_direct_slots {
                &self.direct_slot_buffer
            } else {
                &self.bounced_slot_buffer
            };
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &self.shot.ray_structures.mesh_and_still_group_structures[0],
                lower_structures: &[],
                material_textures: &[],
                buffers: vec![
                    (1, point_list),
                    (2, light_buffer),
                    (3, &saved_buffers[buffer_index.min(pass_count)]),
                    (4, slots_buffer),
                    (5, &saved_buffers[pass_count + 1 + is_direct_slots as usize]),
                ],
                small_records: vec![(6, bytemuck::cast_slice(&copy_parameters))],
                slot_textures: vec![],
            };
            gpu::encode_over_grid_without_rays(
                &command,
                &gpu.light_kernels.save_or_restore_points,
                &kernel_arguments,
                gpu::threads_in_row(saved_count.max(1)),
                gpu::threads_in_row(256),
            );
        }
        crate::profiler::send_to_gpu(&command, "compute");
    }
}

impl ShotScene<'_> {
    /// What every kernel reads that follows rays through a scene state.
    pub(super) fn buffers_for_rays<'b>(
        &'b self,
        scene_state_on_gpu: &'b SceneStateOnGpu,
    ) -> Vec<(usize, &'b GpuBuffer)> {
        vec![
            (1, &self.loaded_scene.position_buffer),
            (2, &self.loaded_scene.normal_buffer),
            (4, &self.loaded_scene.index_buffer),
            (5, &self.ray_structures.material_slot_buffer),
            (6, &self.mesh_record_buffer),
            (7, &scene_state_on_gpu.instance_buffer),
            (11, &self.shot_plan.triangle_grid_buffer),
            (20, &scene_state_on_gpu.top_structure.entry_starts),
            (21, &scene_state_on_gpu.top_structure.instance_indices),
        ]
    }

    /// The same, and what it needs to know the materials that the rays meet.
    pub(super) fn buffers_for_materials<'b>(
        &'b self,
        scene_state_on_gpu: &'b SceneStateOnGpu,
        material_buffer: &'b GpuBuffer,
        parameter_buffer: &'b GpuBuffer,
    ) -> Vec<(usize, &'b GpuBuffer)> {
        let mut buffers = self.buffers_for_rays(scene_state_on_gpu);
        buffers.extend([
            (3, &self.loaded_scene.uv_buffer),
            (8, &scene_state_on_gpu.material_index_buffer),
            (9, material_buffer),
            (10, &self.loaded_scene.texture_table_buffer),
            (23, &self.loaded_scene.attribute_value_buffer),
            (25, &self.loaded_scene.attribute_layout_table_buffer),
            (28, &self.loaded_scene.reflectance_table_buffer),
            (30, parameter_buffer),
        ]);
        buffers
    }
}

/// More --cache-rays go to what is seen: with each doubling beyond 256 the unseen points get half of them.
fn find_ray_halvings_of_unseen_points(options: &Options) -> u32 {
    if options.has_debug_word("no-coarse") {
        return 0;
    }
    std::env::var("REEVEE_COARSE")
        .ok()
        .and_then(|hexadecimal| u32::from_str_radix(&hexadecimal, 16).ok())
        .unwrap_or(RAY_HALVINGS_OF_UNSEEN_POINTS + 0x0101_0101 * (options.rays_first_pass / 256).max(1).ilog2())
}

/// Taken from all of tracks.json, so a frame renders the same in any run.
fn find_close_cell_cameras(options: &Options, loaded_scene: &LoadedScene) -> Vec<StoreCamera> {
    let (tracks, width, height) = (&loaded_scene.scene.tracks, loaded_scene.width, loaded_scene.height);
    let store_cameras: Vec<StoreCamera> = camera_windows_of_shot(tracks, 16, width, height)
        .iter()
        .map(|camera_window| camera_window.for_light_store(true))
        .collect();
    if !options.ignores_stored_light {
        let camera_fault = crate::geometry::find_wrong_store_cameras(
            "the cells close to a camera",
            &store_cameras,
            tracks,
            16,
            width,
            height,
        );
        if let Some(camera_fault) = camera_fault {
            crate::geometry::print_store_camera_warning(&camera_fault);
        }
    }
    store_cameras
}

fn upload_seen_cameras(options: &Options, loaded_scene: &LoadedScene) -> (usize, GpuBuffer) {
    let (tracks, width, height) = (&loaded_scene.scene.tracks, loaded_scene.width, loaded_scene.height);
    let camera_count = tracks.len().min(48);
    let store_cameras: Vec<_> = camera_windows_of_shot(tracks, camera_count, width, height)
        .iter()
        .map(|camera_window| camera_window.for_light_store(false))
        .collect();
    let camera_buffer = loaded_scene.gpu.new_buffer_with(&store_cameras);
    if !options.ignores_stored_light {
        let uploaded_cameras = Gpu::read_buffer(&camera_buffer, camera_count);
        let camera_fault = crate::geometry::find_wrong_store_cameras(
            "what the shot's cameras see",
            uploaded_cameras,
            tracks,
            camera_count,
            width,
            height,
        );
        if let Some(camera_fault) = camera_fault {
            crate::geometry::print_store_camera_warning(&camera_fault);
        }
    }
    (camera_count, camera_buffer)
}

/// Words that the table of the bright places' densities gets at the start: a word per instance and per triangle, as far
/// as they fit, then the cells.
fn first_density_table_word_count(shot: &ShotScene) -> usize {
    let instance_records = &shot.base_frame_instances.instance_records;
    let triangle_count: usize = instance_records
        .iter()
        .map(|instance_record| shot.mesh_records[instance_record.mesh_index as usize].triangle_count as usize)
        .sum();
    instance_records.len() + triangle_count.min(DENSITY_TABLE_CAPACITY) + DENSITY_TABLE_CAPACITY
}

fn find_greatest_slot_strengths(loaded_scene: &LoadedScene, timeline: &Timeline) -> Result<Vec<f32>, String> {
    let mut greatest_strengths = vec![0f32; loaded_scene.lamps_and_changes.lamp_slot_count];
    if greatest_strengths.is_empty() {
        return Ok(greatest_strengths);
    }
    for track in &loaded_scene.scene.tracks {
        let slot_strengths = timeline.materials_and_lights_at(track)?.slot_strengths;
        for (greatest_strength, slot_color) in greatest_strengths.iter_mut().zip(slot_strengths) {
            *greatest_strength =
                greatest_strength.max(0.2126 * slot_color[0] + 0.7152 * slot_color[1] + 0.0722 * slot_color[2]);
        }
    }
    Ok(greatest_strengths)
}
