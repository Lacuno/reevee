//! Which light points the shot's cameras see, and how far the light of the others is looked up by those. Unseen points
//! get fewer rays; what nobody looks up is not computed again. Taken from cameras of all of tracks.json, so every run
//! of the shot marks the same.
use super::*;

/// A scene state that some of the shot's cameras look at.
pub(super) struct SceneStateForNeededPasses {
    pub(super) scene_state_on_gpu: SceneStateOnGpu,
    pub(super) material_buffer: GpuBuffer,
    pub(super) parameter_buffer: GpuBuffer,
    pub(super) camera_indices: std::iter::StepBy<std::ops::Range<usize>>,
    /// also ask at this scene state which points lie close to something seen
    pub(super) marks_nearby_points: bool,
}

/// How many points are seen, copy a neighbour, and lie in cells of a few pixels.
pub(super) struct SeenCounts {
    pub(super) seen_count: usize,
    pub(super) copy_count: usize,
    pub(super) small_cell_count: usize,
}

impl LightStore<'_> {
    /// Marks the points first..end that the scene states show as seen, or as copies of a neighbour. `includes_faint_mirrors`: also
    /// those that only faint and rough mirror images show (for `find_needed_passes`). Out: the GPU's ms.
    pub(super) fn mark_points(
        &self,
        scene_states: &[SceneStateForNeededPasses],
        point_range: std::ops::Range<usize>,
        includes_faint_mirrors: bool,
    ) -> (f64, SeenCounts) {
        let point_count = self.shot.shot_plan.point_count;
        for plane_index in 0..3 {
            let plane_start = plane_index * point_count;
            Gpu::buffer_bytes_mut(&self.seen_marks_buffer, point_count * 3)
                [plane_start + point_range.start..plane_start + point_range.end]
                .fill(0);
        }
        let mut total_ms = 0.0;
        for scene_state in scene_states {
            total_ms += self.mark_points_seen_by_cameras(scene_state, includes_faint_mirrors);
        }
        let seen_planes = Gpu::read_buffer::<u8>(&self.seen_marks_buffer, point_count * 2);
        let (seen_marks, is_in_large_cell) = seen_planes.split_at(point_count);
        let point_records: &mut [[u32; 4]] = bytemuck::cast_slice_mut(Gpu::buffer_bytes_mut(
            &self.shot.shot_plan.point_buffer,
            point_count * 16,
        ));
        let seen_points: Vec<u32> = point_range
            .clone()
            .filter(|&point_index| {
                point_records[point_index][0] != u32::MAX
                    && (seen_marks[point_index] == 1 || point_records[point_index][0] & POINT_IS_SEEN != 0)
            })
            .map(|point_index| point_index as u32)
            .collect();
        if !seen_points.is_empty() {
            let point_stride = if scene_states.len() > 1 {
                number_from_environment("REEVEE_REACH_STEP", 4.0) as u32
            } else {
                1
            };
            for (scene_state_index, scene_state) in scene_states
                .iter()
                .filter(|scene_state| scene_state.marks_nearby_points)
                .enumerate()
            {
                total_ms +=
                    self.mark_points_near_seen(scene_state, &seen_points, point_stride, scene_state_index as u32 + 1);
            }
        }
        let seen_counts = write_seen_marks(
            &mut point_records[point_range.clone()],
            &seen_marks[point_range.clone()],
            &is_in_large_cell[point_range],
        );
        (total_ms, seen_counts)
    }

    fn mark_points_seen_by_cameras(
        &self,
        scene_state: &SceneStateForNeededPasses,
        includes_faint_mirrors: bool,
    ) -> f64 {
        let (loaded_scene, ray_structures) = (self.loaded_scene, &self.shot.ray_structures);
        let width = number_from_environment("REEVEE_MARK_W", 960.0) as u32;
        let height = (width * loaded_scene.height / loaded_scene.width).max(1);
        let grid_size = [width, height, self.seen_camera_count as u32, 0];
        let pixel_count = width as usize * height as usize;
        let frame_record = FrameRecord {
            point_splitting: includes_faint_mirrors as u32,
            flags: self.light_pass_flags,
            pixel_angle: 1e-3,
            clip_start: loaded_scene.scene.tracks[0].camera.clip_start,
            roughest_mirror: self.options.mirror_roughness_limit,
            point_count: self.shot.shot_plan.point_count as u32,
            attribute_count: loaded_scene.attribute_names.len() as u32,
            coincident_cells_start: ray_structures.coincident_cells_start,
            coincident_bits_start: ray_structures.coincident_bits_start,
            ..Default::default()
        };
        // neighbouring cameras together, at most eight in one go
        let mut pixel_ranges: Vec<(usize, usize)> = Vec::new();
        for camera_index in scene_state.camera_indices.clone() {
            match pixel_ranges.last_mut() {
                Some(pixel_range)
                    if pixel_range.1 == camera_index * pixel_count
                        && pixel_range.1 - pixel_range.0 < 8 * pixel_count =>
                {
                    pixel_range.1 += pixel_count
                }
                _ => pixel_ranges.push((camera_index * pixel_count, (camera_index + 1) * pixel_count)),
            }
        }
        let mut total_ms = 0.0;
        for (list_start, list_end) in pixel_ranges {
            let pixel_range = [list_start as u32, list_end as u32];
            let mut buffers = self.shot.buffers_for_materials(
                &scene_state.scene_state_on_gpu,
                &scene_state.material_buffer,
                &scene_state.parameter_buffer,
            );
            buffers.extend([(17, &self.seen_camera_buffer), (18, &self.seen_marks_buffer)]);
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &scene_state.scene_state_on_gpu.top_structure.ray_structure,
                lower_structures: &ray_structures.mesh_and_still_group_structures,
                material_textures: &loaded_scene.textures,
                buffers,
                small_records: vec![
                    (13, bytemuck::bytes_of(&frame_record)),
                    (14, bytemuck::bytes_of(&grid_size)),
                    (19, bytemuck::bytes_of(&pixel_range)),
                ],
                slot_textures: vec![],
            };
            total_ms += loaded_scene.gpu.run_kernel_and_wait(
                &loaded_scene.gpu.light_kernels.mark_seen_points,
                &kernel_arguments,
                list_end - list_start,
            );
        }
        total_ms
    }

    /// Marks the points close to those that are seen.
    fn mark_points_near_seen(
        &self,
        scene_state: &SceneStateForNeededPasses,
        seen_points: &[u32],
        point_stride: u32,
        scene_state_index: u32,
    ) -> f64 {
        let (loaded_scene, ray_structures) = (self.loaded_scene, &self.shot.ray_structures);
        let list_buffer = loaded_scene.gpu.new_buffer_with(seen_points);
        let frame_record = FrameRecord {
            point_splitting: point_stride,
            flags: self.light_pass_flags,
            pixel_angle: 1e-3,
            clip_start: loaded_scene.scene.tracks[0].camera.clip_start,
            roughest_mirror: self.options.mirror_roughness_limit,
            point_count: self.shot.shot_plan.point_count as u32,
            attribute_count: loaded_scene.attribute_names.len() as u32,
            coincident_cells_start: ray_structures.coincident_cells_start,
            coincident_bits_start: ray_structures.coincident_bits_start,
            ray_count: 64,
            nearness_limit: NEAR_SEEN_POINT_M,
            first_sample: scene_state_index,
            ..Default::default()
        };
        let mut total_ms = 0.0;
        for (list_start, list_end) in gpu::split_into_blocks(0..seen_points.len(), 1 << 20) {
            let list_range = [list_start as u32, list_end as u32];
            let mut buffers = self.shot.buffers_for_rays(&scene_state.scene_state_on_gpu);
            buffers.extend([
                (17, &self.shot.shot_plan.point_buffer),
                (18, &self.seen_marks_buffer),
                (27, &list_buffer),
            ]);
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &scene_state.scene_state_on_gpu.top_structure.ray_structure,
                lower_structures: &ray_structures.mesh_and_still_group_structures,
                material_textures: &[],
                buffers,
                small_records: vec![
                    (13, bytemuck::bytes_of(&frame_record)),
                    (19, bytemuck::bytes_of(&list_range)),
                ],
                slot_textures: vec![],
            };
            total_ms += loaded_scene.gpu.run_kernel_and_wait(
                &loaded_scene.gpu.light_kernels.mark_nearby_points,
                &kernel_arguments,
                list_end - list_start,
            );
        }
        total_ms
    }

    /// Marks the points of the whole shot: every camera sees it without the objects that change; eight cameras see the
    /// base frame; and where something changes, five parts of the shot are each seen at one frame's scene state.
    pub(super) fn mark_seen_points_of_shot(&self, base_frame_state: &SceneStateOnGpu) -> Result<f64, String> {
        if self.ray_halvings_of_unseen_points == 0 {
            return Ok(0.0);
        }
        let scene_states = self.choose_scene_states_to_mark(base_frame_state)?;
        let point_count = self.shot.shot_plan.point_count;
        let (mark_ms, seen_counts) = self.mark_points(&scene_states, 0..point_count, true);
        *self.scene_states_for_needed_passes.borrow_mut() = scene_states;
        eprintln!(
            "cache points: of {point_count}, {} seen by the shot's cameras ({mark_ms:.0} ms), {} of them in cells of \
             a few pixels, {} copy a neighbour",
            seen_counts.seen_count, seen_counts.small_cell_count, seen_counts.copy_count
        );
        if self.options.prints_timing {
            self.print_most_seen_objects();
        }
        Ok(mark_ms)
    }

    fn choose_scene_states_to_mark(
        &self,
        base_frame_state: &SceneStateOnGpu,
    ) -> Result<Vec<SceneStateForNeededPasses>, String> {
        let (shot, loaded_scene, gpu) = (self.shot, self.loaded_scene, &self.loaded_scene.gpu);
        let (shot_objects, tracks) = (&shot.shot_plan.shot_objects, &loaded_scene.scene.tracks);
        let camera_count = self.seen_camera_count;
        let base_frame_seen_by =
            |placed_structure_of_instance: &[PlacedStructure], camera_indices| SceneStateForNeededPasses {
                scene_state_on_gpu: SceneStateOnGpu {
                    top_structure: shot.top_structure(placed_structure_of_instance),
                    ..base_frame_state.clone()
                },
                material_buffer: self.light_material_buffer.clone(),
                parameter_buffer: loaded_scene.light_parameter_buffer.clone(),
                camera_indices,
                marks_nearby_points: true,
            };
        let mut structures_without_changing = shot.base_frame_instances.placed_structure_of_instance.clone();
        for (placed_structure, &object_index) in structures_without_changing
            .iter_mut()
            .zip(&shot_objects.object_of_instance)
        {
            if self.timeline.is_changing_object[object_index] {
                placed_structure.ray_mask = 0;
            }
        }
        let mut scene_states = vec![base_frame_seen_by(
            &structures_without_changing,
            (0..camera_count).step_by(1),
        )];
        if !self.timeline.is_changing_object.contains(&true) {
            return Ok(scene_states);
        }
        // A mesh that grows is left out below unless it is the base frame's, and that one was often shown at none of
        // the five: a tape being laid counted as unseen (an eighth of the rays) and looked quilted. So the base frame
        // itself too.
        let eight_cameras = (0..camera_count).step_by(camera_count.div_ceil(8));
        scene_states.push(base_frame_seen_by(
            &shot.base_frame_instances.placed_structure_of_instance,
            eight_cameras,
        ));
        let part_count = camera_count.min(5);
        for part_index in 0..part_count {
            let camera_indices = part_index * camera_count / part_count..(part_index + 1) * camera_count / part_count;
            // (the first and the last frame themselves; else the middle of the part)
            let track_index = if part_index == 0 {
                0
            } else if part_index + 1 == part_count {
                tracks.len() - 1
            } else {
                ((camera_indices.start + camera_indices.end) / 2) * (tracks.len() - 1) / (camera_count - 1).max(1)
            };
            let materials_and_lights = self.timeline.materials_and_lights_at(&tracks[track_index])?;
            let mut instances = shot.instances_at(
                &self.timeline.object_states_at(&tracks[track_index]),
                &materials_and_lights,
            );
            // (a mesh with another grid than the base frame's has its points marked when it is shown)
            for (instance_index, instance_record) in instances.instance_records.iter().enumerate() {
                let grid_owner_of = |mesh_index: usize| shot_objects.grid_owner_of_mesh[mesh_index];
                if grid_owner_of(instance_record.mesh_index as usize)
                    != grid_owner_of(shot_objects.base_frame_meshes[instance_index])
                {
                    instances.placed_structure_of_instance[instance_index].ray_mask = 0;
                }
            }
            scene_states.push(SceneStateForNeededPasses {
                scene_state_on_gpu: SceneStateOnGpu {
                    top_structure: shot.top_structure(&instances.placed_structure_of_instance),
                    instance_buffer: gpu.new_buffer_with(&instances.instance_records),
                    material_index_buffer: gpu.new_buffer_with(&instances.material_indices),
                },
                material_buffer: gpu.new_buffer_with(&materials_and_lights.material_records),
                parameter_buffer: gpu.new_buffer_with(&materials_and_lights.graph_parameters),
                camera_indices: camera_indices.step_by(1),
                marks_nearby_points: part_index % 2 == 0,
            });
        }
        Ok(scene_states)
    }

    fn print_most_seen_objects(&self) {
        let object_of_instance = &self.shot.shot_plan.shot_objects.object_of_instance;
        let point_records = self.point_records();
        let mut seen_counts_of_instances: Vec<(usize, usize)> = (0..object_of_instance.len())
            .map(|instance_index| {
                let instance_points = point_records[self.point_range_of_instance(instance_index)].iter();
                let is_in_larger_cell = |point_record: &&[u32; 4]| {
                    point_record[0] != u32::MAX && point_record[0] & (POINT_IS_SEEN | POINT_IS_SMALL) == POINT_IS_SEEN
                };
                (instance_points.filter(is_in_larger_cell).count(), instance_index)
            })
            .collect();
        seen_counts_of_instances.sort_unstable_by(|a, b| b.cmp(a));
        let object_names_and_counts: Vec<String> = seen_counts_of_instances
            .iter()
            .take(8)
            .map(|&(seen_count, instance_index)| {
                format!(
                    "{} {seen_count}",
                    self.loaded_scene.scene.description.objects[object_of_instance[instance_index]].name
                )
            })
            .collect();
        eprintln!(
            "cache points: most seen, larger: {}",
            object_names_and_counts.join(", ")
        );
    }

    /// Follows the rays of `need` from a list of points and marks in `mark_buffer` what they meet. Out: the GPU's ms.
    fn mark_points_met_by_rays(
        &self,
        scene_state_on_gpu: &SceneStateOnGpu,
        frame_record: &FrameRecord,
        mark_buffer: &GpuBuffer,
        point_list: &GpuBuffer,
        (list_start, list_end): (usize, usize),
    ) -> f64 {
        let list_range = [list_start as u32, list_end as u32];
        let mut buffers = self.shot.buffers_for_rays(scene_state_on_gpu);
        buffers.extend([
            (12, &self.pass_buffers[0]),
            (17, &self.shot.shot_plan.point_buffer),
            (18, mark_buffer),
            (22, &self.seen_camera_buffer),
            (27, point_list),
        ]);
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &scene_state_on_gpu.top_structure.ray_structure,
            lower_structures: &self.shot.ray_structures.mesh_and_still_group_structures,
            material_textures: &[],
            buffers,
            small_records: vec![
                (13, bytemuck::bytes_of(frame_record)),
                (19, bytemuck::bytes_of(&list_range)),
            ],
            slot_textures: vec![],
        };
        self.loaded_scene.gpu.run_kernel_and_wait(
            &self.loaded_scene.gpu.light_kernels.find_needed_passes,
            &kernel_arguments,
            list_end - list_start,
        )
    }

    /// Fills `needed_passes`, once a shot, so a frame renders the same in any run: from the points that the cameras
    /// see, with their runs of 16, through the rays of the last pass, of the one before and so on, at the scene states
    /// that `mark_seen_points_of_shot` looked at. `compute_sky_light` computes pass 0 of the points it is given, each before
    /// its own rays are followed: which side it looks to is known then. Out: the GPU's ms.
    pub(super) fn find_needed_passes(&self, compute_sky_light: &mut dyn FnMut(&[u32])) -> f64 {
        const LARGE_POINT_COUNT: u32 = 50_000;
        let (gpu, pass_count, point_count) = (&self.loaded_scene.gpu, self.pass_count, self.shot.shot_plan.point_count);
        let mut scene_states = self.scene_states_for_needed_passes.take();
        if self.ray_halvings_of_unseen_points == 0 || scene_states.is_empty() || self.options.has_debug_word("no-need")
        {
            return 0.0;
        }
        let point_records = self.point_records();
        let is_used_point = |point_index: usize| point_records[point_index][0] != u32::MAX;
        let is_copy = |point_index: usize| point_records[point_index][0] & POINT_IS_COPY != 0;
        let mark_buffer = gpu.new_shared_buffer(point_count);
        let needed_passes = Gpu::buffer_bytes_mut(&mark_buffer, point_count);
        needed_passes.fill(0);
        let all_passes = pass_count as u8;
        let looked_up_marks: &[u8] =
            &Gpu::read_buffer::<u8>(&self.seen_marks_buffer, point_count * 3)[2 * point_count..];
        for point_index in indices_where(point_count, &|point_index| {
            is_used_point(point_index)
                && (point_records[point_index][0] & POINT_IS_SEEN != 0 || looked_up_marks[point_index] != 0)
        }) {
            let point_index = point_index as usize;
            needed_passes[point_index & !15..(point_index | 15).min(point_count - 1) + 1].fill(all_passes);
        }
        // What changes in the shot, all but the largest: it may be anywhere at a frame that was not looked at. (All
        // points of the largest too would cost a test shot's light 29 % more.)
        let point_layout = &self.shot.shot_plan.point_layout;
        let changing_instances: Vec<usize> = (0..self.shot.shot_plan.shot_objects.object_of_instance.len())
            .filter(|&instance_index| {
                self.timeline.is_changing_object[self.shot.shot_plan.shot_objects.object_of_instance[instance_index]]
            })
            .collect();
        for &instance_index in changing_instances
            .iter()
            .filter(|&&instance_index| point_layout.point_capacity_of_instance[instance_index] <= LARGE_POINT_COUNT)
        {
            needed_passes[self.point_range_of_instance(instance_index)].fill(all_passes);
        }
        let large_changing_instances: Vec<usize> = changing_instances
            .into_iter()
            .filter(|&instance_index| point_layout.point_capacity_of_instance[instance_index] > LARGE_POINT_COUNT)
            .collect();
        let (open_points, mut total_ms) =
            self.find_open_points(&scene_states, needed_passes, &large_changing_instances);
        let mut open_count = 0;
        for point_index in open_points {
            for_each_in_block(point_index, point_records, |point_in_block| {
                needed_passes[point_in_block] = all_passes;
                open_count += 1
            });
        }
        if scene_states.len() > 1 {
            scene_states.remove(0);
        }
        for point_index in indices_where(point_count, &|point_index| {
            needed_passes[point_index] == all_passes && is_used_point(point_index) && is_copy(point_index)
        }) {
            needed_passes[source_of_copy(point_index, &point_records[point_index as usize]) as usize] = all_passes;
        }
        let mut count_per_pass = vec![0usize; pass_count];
        let mut has_sky_light = vec![false; point_count];
        let mut compute_sky_light_of_new_points = |needed_passes: &[u8]| {
            let new_points = indices_where(point_count, &|point_index| {
                needed_passes[point_index] != 0 && !has_sky_light[point_index]
            });
            new_points
                .iter()
                .for_each(|&point_index| has_sky_light[point_index as usize] = true);
            compute_sky_light(&new_points);
        };
        for pass_index in (1..pass_count).rev() {
            compute_sky_light_of_new_points(needed_passes);
            crate::profiler::set_pass_note(|| format!("need {pass_index}"));
            let points_sending_rays = indices_where(point_count, &|point_index| {
                needed_passes[point_index] as usize > pass_index
            });
            count_per_pass[pass_index] = points_sending_rays.len();
            let list_buffer = gpu.new_buffer_with(&points_sending_rays);
            let default_ray_step = if scene_states.len() > 1 { 16.0 } else { 4.0 };
            let frame_record = FrameRecord {
                flags: self.light_pass_flags,
                ray_count: self.rays_of_pass(pass_index),
                light_pass_index: pass_index as u32,
                nearness_limit: 0.25,
                point_count: point_count as u32,
                ray_halvings_of_unseen: self.ray_halvings_of_unseen_points,
                last_pass: pass_count as u32 - 1,
                attribute_count: self.loaded_scene.attribute_names.len() as u32,
                coincident_cells_start: self.shot.ray_structures.coincident_cells_start,
                coincident_bits_start: self.shot.ray_structures.coincident_bits_start,
                point_splitting: number_from_environment("REEVEE_NEED_STEP", default_ray_step) as u32,
                ..Default::default()
            };
            for (scene_state_index, scene_state) in scene_states.iter().enumerate() {
                let frame_record = FrameRecord {
                    first_sample: scene_state_index as u32,
                    ..frame_record
                };
                for list_block in gpu::split_into_blocks(0..points_sending_rays.len(), 1 << 20) {
                    total_ms += self.mark_points_met_by_rays(
                        &scene_state.scene_state_on_gpu,
                        &frame_record,
                        &mark_buffer,
                        &list_buffer,
                        list_block,
                    );
                }
            }
        }
        compute_sky_light_of_new_points(needed_passes);
        crate::profiler::set_pass_note(String::new);
        self.needed_passes.borrow_mut().copy_from_slice(needed_passes);
        count_per_pass[0] = indices_where(point_count, &|point_index| needed_passes[point_index] != 0).len();
        eprintln!(
            "cache points: {open_count} more in the open; looked up by what is seen, up to pass 0, 1, ...: \
             {count_per_pass:?} ({total_ms:.0} ms)"
        );
        total_ms
    }

    /// The points that stand in the open, in sight of a camera, where no camera looked: without the objects that
    /// change, which hide nothing for good. Those of the largest changing objects at the scene states that were looked
    /// at.
    fn find_open_points(
        &self,
        scene_states: &[SceneStateForNeededPasses],
        needed_passes: &[u8],
        large_changing_instances: &[usize],
    ) -> (Vec<u32>, f64) {
        let (gpu, point_count) = (&self.loaded_scene.gpu, self.shot.shot_plan.point_count);
        let point_records = self.point_records();
        let all_passes = self.pass_count as u8;
        let needs_test = |point_index: usize| {
            needed_passes[point_index] != all_passes
                && point_records[point_index][0] != u32::MAX
                && point_records[point_index][0] & POINT_IS_COPY == 0
        };
        let tested_points = indices_where(point_count, &needs_test);
        let mark_buffer = gpu.new_shared_buffer(point_count);
        let camera_step = self
            .seen_camera_count
            .div_ceil(number_from_environment("REEVEE_OPEN_CAMS", 48.0) as usize);
        let frame_record = FrameRecord {
            flags: self.light_pass_flags,
            ray_count: self.seen_camera_count.div_ceil(camera_step) as u32,
            nearness_limit: number_from_environment("REEVEE_OPEN_M", 0.03),
            point_splitting: camera_step as u32,
            clip_start: self.loaded_scene.scene.tracks[0].camera.clip_start,
            point_count: point_count as u32,
            ..Default::default()
        };
        let mut total_ms = 0.0;
        let list_buffer = gpu.new_buffer_with(&tested_points);
        for list_block in gpu::split_into_blocks(0..tested_points.len(), 1 << 20) {
            total_ms += self.mark_points_met_by_rays(
                &scene_states[0].scene_state_on_gpu,
                &frame_record,
                &mark_buffer,
                &list_buffer,
                list_block,
            );
        }
        let points_of_large_instances: Vec<u32> = large_changing_instances
            .iter()
            .flat_map(|&instance_index| self.point_range_of_instance(instance_index))
            .filter(|&point_index| needs_test(point_index))
            .map(|point_index| point_index as u32)
            .collect();
        let large_instance_list_buffer = gpu.new_buffer_with(if points_of_large_instances.is_empty() {
            &[0]
        } else {
            &points_of_large_instances
        });
        for scene_state in scene_states.iter().skip(1) {
            for list_block in gpu::split_into_blocks(0..points_of_large_instances.len(), 1 << 20) {
                total_ms += self.mark_points_met_by_rays(
                    &scene_state.scene_state_on_gpu,
                    &frame_record,
                    &mark_buffer,
                    &large_instance_list_buffer,
                    list_block,
                );
            }
        }
        let open_marks: &[u8] = Gpu::read_buffer(&mark_buffer, point_count);
        if let Ok(dump_folder) = std::env::var("REEVEE_DUMP_CACHE") {
            // (for tests: 0 = not asked whether it stands in the open, 1 = it does not, 2 = it does)
            let mut test_results = vec![0u8; point_count];
            for &point_index in &tested_points {
                test_results[point_index as usize] = 1 + (open_marks[point_index as usize] != 0) as u8;
            }
            let _ = std::fs::write(format!("{dump_folder}/open.bin"), test_results);
        }
        let open_points = tested_points
            .into_iter()
            .filter(|&point_index| open_marks[point_index as usize] != 0)
            .collect();
        (open_points, total_ms)
    }
}

/// Writes into the points what the cameras saw of them: seen, in a small cell, near something seen, or a copy of the
/// middle point of its block.
fn write_seen_marks(point_records: &mut [[u32; 4]], seen_marks: &[u8], large_cell_marks: &[u8]) -> SeenCounts {
    let points_per_thread = point_records.len().div_ceil(12).max(1);
    let mark_block = |point_records: &mut [[u32; 4]], seen_marks: &[u8], large_cell_marks: &[u8]| {
        let mut mark_counts = [0usize; 3];
        for ((point_record, &seen_mark), &large_cell_mark) in
            point_records.iter_mut().zip(seen_marks).zip(large_cell_marks)
        {
            if point_record[0] == u32::MAX {
                continue;
            }
            if seen_mark == 1 {
                point_record[0] |= POINT_IS_SEEN;
                if large_cell_mark == 0 {
                    point_record[0] |= POINT_IS_SMALL;
                    mark_counts[2] += 1;
                }
            }
            let grid_rows = point_record[3] & 0xff;
            let place_in_grid = (point_record[2] & 0xffff, (point_record[2] >> 16) & 0x3fff);
            if point_record[0] & POINT_IS_SEEN != 0 {
                mark_counts[0] += 1;
            } else if seen_mark != 0 {
                point_record[0] |= POINT_IS_NEAR_SEEN;
            } else if grid_rows != 0
                && computed_place_of_block(grid_rows, place_in_grid.0, place_in_grid.1) != place_in_grid
            {
                point_record[0] |= POINT_IS_COPY;
                mark_counts[1] += 1;
            }
        }
        mark_counts
    };
    let [seen_count, copy_count, small_count] = std::thread::scope(|scope| {
        let threads: Vec<_> = point_records
            .chunks_mut(points_per_thread)
            .zip(seen_marks.chunks(points_per_thread))
            .zip(large_cell_marks.chunks(points_per_thread))
            .map(|((point_records, seen_marks), large_cell_marks)| {
                scope.spawn(move || mark_block(point_records, seen_marks, large_cell_marks))
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .fold([0; 3], |count_sums, thread_counts| {
                [0, 1, 2].map(|kind_index| count_sums[kind_index] + thread_counts[kind_index])
            })
    });
    SeenCounts {
        seen_count,
        copy_count,
        small_cell_count: small_count,
    }
}
