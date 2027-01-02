//! The passes that compute the stored light, for all points or for a list of them, and the filling of the points that
//! no pass reaches from their neighbours.
use super::*;

/// What one run of the passes computes.
pub(super) struct PassRun<'a> {
    pub(super) scene_state_on_gpu: &'a SceneStateOnGpu,
    /// a list of points and how many it holds; none: all points
    pub(super) point_list: Option<(&'a GpuBuffer, usize)>,
    pub(super) passes: std::ops::Range<usize>,
    pub(super) sun: Sun,
    pub(super) lamp_count: u32,
    /// in pass 0 of a local update: what changed, so that what it does not touch stays
    pub(super) light_change: Option<&'a LightChange>,
    /// wait for the GPU and measure; else the commands are only sent
    pub(super) waits_for_gpu: bool,
}

/// What a change touches of a point (bits of `LightChange::change_reach_bits_of_point`): what it sees of the sky, or whether it is free at all;
pub(super) const CHANGE_MEETS_SKY_LIGHT: u8 = 1;
/// its bounced rays;
pub(super) const CHANGE_MEETS_BOUNCES: u8 = 2;
/// its direct light from the sun or a lamp;
pub(super) const CHANGE_MEETS_DIRECT_LIGHT: u8 = 4;
/// the surface that it lies on;
pub(super) const CHANGE_MEETS_OWN_SURFACE: u8 = 8;
/// something close to it.
pub(super) const CHANGE_IS_NEARBY: u8 = 16;
pub(super) const CHANGE_MEETS_ANYTHING: u8 = 31;

/// What a change is, for pass 0 of a local update (KEEP_ in the shaders).
pub(super) struct LightChange {
    /// the changed triangles, as they were and as they are
    pub(super) triangles_before_and_after: RayStructure,
    pub(super) changed_mesh_structures: Vec<RayStructure>,
    /// their box
    pub(super) box_low: [f32; 4],
    pub(super) box_high: [f32; 4],
    /// per point: which of its rays the change touches, as the kernel `touch` says
    pub(super) change_reach_bits_of_point: Vec<u8>,
    /// The lamps' strengths change too, so every point gets their light anew; the sky's stays where nothing moved.
    pub(super) lamp_strengths_change: bool,
}
const KEEP_SKY_LIGHT: u32 = 0x8000_0000;
const KEEP_SURFACE_SIDE: u32 = 0x4000_0000;

/// Whose light the points take that no ray looked up, for as long as the needs and the meshes stay as they are.
pub(super) struct GapSources {
    needed_passes: Vec<u8>,
    shown_meshes: Vec<usize>,
    /// per pass: for each point the one whose light it takes
    source_points_of_pass: Vec<Option<GpuBuffer>>,
    /// per pass and object: the sources must be worked out again
    is_outdated: Vec<Vec<bool>>,
}

/// Points sorted by their number of rays, so that no group of threads waits for one long point.
struct PointsByRayCount {
    sorted_points: Vec<u32>,
    /// where the seen points start, and where those start that copy another
    first_seen_index: usize,
    first_copy_index: usize,
}

impl LightStore<'_> {
    pub(super) fn rays_of_pass(&self, pass_index: usize) -> u32 {
        match pass_index {
            0 => self.options.rays_first_pass,
            1 => (self.options.rays_first_pass / 2).max(16),
            later_pass => (self.options.rays_later_passes >> (later_pass - 2)).max(16),
        }
    }

    /// `listed_points`: a list of points, or all.
    fn sort_points_by_ray_count(&self, listed_points: Option<&[u32]>) -> PointsByRayCount {
        const COPY_CLASS: usize = 4;
        const SMALL_CLASS: usize = 5;
        let point_records = self.point_records();
        let ray_class_of = |point_index: u32| {
            let point_record = &point_records[point_index as usize];
            if point_record[0] == u32::MAX {
                0
            } else if point_record[0] & POINT_IS_SMALL != 0 {
                SMALL_CLASS
            } else if point_record[0] & POINT_IS_SEEN != 0 {
                2 + (point_record[2] >> 31) as usize // (3: close to a camera)
            } else if point_record[0] & POINT_IS_COPY != 0 {
                COPY_CLASS
            } else {
                1
            }
        };
        let listed_count = listed_points.map_or(point_records.len(), |point_list| point_list.len());
        let points_per_thread = listed_count.div_ceil(12).max(1);
        let classes_of_threads: Vec<[Vec<u32>; 6]> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..listed_count)
                .step_by(points_per_thread)
                .map(|list_start| {
                    scope.spawn(move || {
                        let mut points_by_class: [Vec<u32>; 6] = Default::default();
                        for list_index in list_start..(list_start + points_per_thread).min(listed_count) {
                            let point_index =
                                listed_points.map_or(list_index as u32, |point_list| point_list[list_index]);
                            points_by_class[ray_class_of(point_index)].push(point_index);
                        }
                        points_by_class
                    })
                })
                .collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        let mut sorted_points = Vec::with_capacity(listed_count);
        let mut class_starts = [0; 6];
        for ray_class in [0, 1, SMALL_CLASS, 2, 3, COPY_CLASS] {
            class_starts[ray_class] = sorted_points.len();
            classes_of_threads
                .iter()
                .for_each(|classes_of_thread| sorted_points.extend_from_slice(&classes_of_thread[ray_class]));
        }
        PointsByRayCount {
            sorted_points,
            first_seen_index: class_starts[SMALL_CLASS],
            first_copy_index: class_starts[COPY_CLASS],
        }
    }

    fn frame_record_of_pass(&self, pass_run: &PassRun, pass_index: usize, is_listed: bool) -> FrameRecord {
        let (loaded_scene, ray_structures) = (self.loaded_scene, &self.shot.ray_structures);
        FrameRecord {
            // Light that passes transparent things: an any-hit ray against opaque ones, then the walk through the
            // transparent ones (pass 0 of a test shot: 2.7 s; one closest-hit walk over both: 4.7 s; any-hit over both
            // first: 2.8 s). The pictures use the any-hit ray over both (F_ONE_SHADOW_WALK).
            flags: self.light_pass_flags,
            sun_irradiance: pass_run.sun.irradiance,
            sun_direction: pass_run.sun.direction,
            ambient_light: loaded_scene.ambient_light,
            sky_strength: loaded_scene.scene.description.world.sky_strength,
            point_count: self.shot.shot_plan.point_count as u32,
            ray_count: self.rays_of_pass(pass_index),
            light_pass_index: pass_index as u32,
            pixel_angle: 1e-3,
            nearness_limit: 0.25,
            lamp_count: pass_run.lamp_count,
            bright_place_start_and_count: self.packed_bright_places.get(),
            tween_mode_or_later_rays: if self.ignores_later_rays.get() {
                0
            } else {
                self.options.later_rays_factor
            },
            lamp_slot_count: loaded_scene.lamps_and_changes.lamp_slot_count as u32,
            tolerance_or_is_listed: is_listed as u32,
            ray_halvings_of_unseen: self.ray_halvings_of_unseen_points,
            last_pass: self.pass_count as u32 - 1,
            attribute_count: loaded_scene.attribute_names.len() as u32,
            coincident_cells_start: ray_structures.coincident_cells_start,
            coincident_bits_start: ray_structures.coincident_bits_start,
            point_splitting: self.emitter_ray_count.get() << 16,
            ..Default::default()
        }
    }

    /// Computes some passes. Out: the GPU's ms of each pass.
    pub(super) fn run_passes(&self, pass_run: PassRun) -> Vec<f64> {
        let mut pass_ms = vec![0f64; self.pass_count];
        let log_label = if pass_run.point_list.is_some() {
            "update"
        } else if crate::profiler::current_frame() < 0 {
            "key"
        } else {
            "full"
        };
        for pass_index in pass_run.passes.clone() {
            crate::profiler::set_pass_note(|| format!("{log_label} pass {pass_index}"));
            let light_change = pass_run.light_change.filter(|_| pass_index == 0);
            let point_count = pass_run
                .point_list
                .map_or(self.shot.shot_plan.point_count, |(_, listed_count)| listed_count);
            let (sorted_points, listed_count, first_seen, first_copy) = if self.ray_halvings_of_unseen_points != 0 {
                let Some(sorted_points) = self.points_to_compute(&pass_run, pass_index, light_change) else {
                    continue;
                };
                if self.options.prints_timing {
                    eprintln!(
                        "  {log_label} pass {pass_index}: {} points computed, {} seen, {} copies",
                        sorted_points.first_seen_index,
                        sorted_points.first_copy_index - sorted_points.first_seen_index,
                        sorted_points.sorted_points.len() - sorted_points.first_copy_index
                    );
                }
                let list_buffer = self.loaded_scene.gpu.new_buffer_with(&sorted_points.sorted_points);
                (
                    Some(list_buffer),
                    sorted_points.sorted_points.len(),
                    sorted_points.first_seen_index,
                    sorted_points.first_copy_index,
                )
            } else {
                (None, point_count, 0, point_count)
            };
            let point_list_buffer = sorted_points
                .as_ref()
                .or(pass_run.point_list.map(|(point_list_buffer, _)| point_list_buffer));
            let frame_record = FrameRecord {
                changed_box_low: light_change.map_or([0.0; 4], |light_change| light_change.box_low),
                changed_box_high: light_change.map_or([0.0; 4], |light_change| light_change.box_high),
                ..self.frame_record_of_pass(&pass_run, pass_index, point_list_buffer.is_some())
            };
            let lower_structures: Option<Vec<RayStructure>> = light_change.map(|light_change| {
                let all_structures = self.shot.ray_structures.mesh_and_still_group_structures.iter();
                all_structures
                    .chain(&light_change.changed_mesh_structures)
                    .cloned()
                    .collect()
            });
            let pass_dispatch = PassDispatch {
                log_label,
                pass_index,
                pass_run: &pass_run,
                light_change,
                lower_structures: lower_structures.as_deref(),
                point_list: point_list_buffer,
            };
            let mut list_start = 0;
            while list_start < listed_count {
                let class_end = [first_seen, first_copy, listed_count]
                    .into_iter()
                    .find(|&list_end| list_start < list_end)
                    .unwrap();
                let list_end = (list_start + (1 << 20)).min(class_end);
                // where there are few seen points, up to 2^19 threads share their rays
                let are_seen_points = list_start >= first_seen && list_start < first_copy;
                let threads_per_point =
                    if self.ray_halvings_of_unseen_points != 0 && are_seen_points && self.shares_rays_between_threads {
                        ((1usize << 19) / ((list_end - list_start) * self.thread_share_repeats.get()))
                            .clamp(1, 16)
                            .next_power_of_two()
                            .min(16)
                    } else {
                        1
                    };
                pass_ms[pass_index] += self.compute_listed_points(
                    &pass_dispatch,
                    &frame_record,
                    (list_start, list_end),
                    threads_per_point,
                    list_start >= first_copy,
                );
                list_start = list_end;
            }
        }
        crate::profiler::set_pass_note(String::new);
        pass_ms
    }

    /// The points whose light is needed up to this pass, with the marks of what stays; none: nothing to do.
    fn points_to_compute(
        &self,
        pass_run: &PassRun,
        pass_index: usize,
        light_change: Option<&LightChange>,
    ) -> Option<PointsByRayCount> {
        let needed_passes = self.needed_passes.borrow();
        let mut remaining_points: Option<Vec<u32>> = pass_run.point_list.map(|(point_list, listed_count)| {
            let listed_points = Gpu::read_buffer::<u32>(point_list, listed_count).iter().copied();
            listed_points
                .filter(|&point_index| needed_passes[point_index as usize] as usize > pass_index)
                .collect()
        });
        // pass 0 of a change: nothing to do where neither the sky's light nor the sun's or a lamp's changed (the other
        // points of a block; copies follow theirs)
        if let (Some(light_change), Some(remaining_points)) = (light_change, &mut remaining_points) {
            let point_records = self.point_records();
            remaining_points.retain(|&point_index| {
                light_change.lamp_strengths_change
                    || point_records[point_index as usize][0] & POINT_IS_COPY != 0
                    || light_change.change_reach_bits_of_point[point_index as usize] & 13 != 0
            });
        }
        if remaining_points
            .as_ref()
            .is_some_and(|remaining_points| remaining_points.is_empty())
        {
            return None;
        }
        let mut sorted_points = self.sort_points_by_ray_count(remaining_points.as_deref());
        if let Some(light_change) = light_change {
            for point_index in &mut sorted_points.sorted_points[..sorted_points.first_copy_index] {
                let change_reach_bits = light_change.change_reach_bits_of_point[*point_index as usize];
                if change_reach_bits & 24 == 0 {
                    *point_index |= KEEP_SURFACE_SIDE | if change_reach_bits & 1 == 0 { KEEP_SKY_LIGHT } else { 0 };
                }
            }
        }
        Some(sorted_points)
    }

    /// Computes the entries start..end of a pass's list. Out: the GPU's ms, 0 where nobody waits.
    fn compute_listed_points(
        &self,
        pass_dispatch: &PassDispatch,
        frame_record: &FrameRecord,
        (list_start, list_end): (usize, usize),
        threads_per_point: usize,
        are_copies: bool,
    ) -> f64 {
        const ADD_UP_SHARED_RAYS: u32 = 256;
        let (gpu, pass_index, scene_state_on_gpu) = (
            &self.loaded_scene.gpu,
            pass_dispatch.pass_index,
            pass_dispatch.pass_run.scene_state_on_gpu,
        );
        let slot_count = self.loaded_scene.lamps_and_changes.lamp_slot_count;
        let listed_count = list_end - list_start;
        let list_range = [list_start as u32, list_end as u32];
        let frame_for_shared_rays = FrameRecord {
            point_splitting: frame_record.point_splitting | threads_per_point as u32,
            ..*frame_record
        };
        let frame_for_sums = FrameRecord {
            point_splitting: frame_for_shared_rays.point_splitting | ADD_UP_SHARED_RAYS,
            ..*frame_record
        };
        let kernel_runs = if threads_per_point > 1 {
            self.enlarge_ray_sum_buffer(listed_count * threads_per_point * (1 + slot_count) * 16);
            vec![
                (
                    &frame_for_shared_rays,
                    listed_count * threads_per_point,
                    ", shared rays",
                ),
                (&frame_for_sums, listed_count, ", sums"),
            ]
        } else {
            vec![(frame_record, listed_count, if are_copies { ", copies" } else { "" })]
        };
        let pipeline = if slot_count > 0 {
            &gpu.light_kernels.compute_pass_with_own_lamps
        } else if pass_index > 0 && self.emitter_ray_count.get() > 0 && self.packed_bright_places.get() & 0xffff > 0 {
            &gpu.light_kernels.compute_pass_with_emitters
        } else if self.ray_halvings_of_unseen_points != 0 {
            &gpu.light_kernels.compute_pass
        } else {
            &gpu.light_kernels.compute_pass_old_way
        };
        let first_light_override = self.first_pass_light_override.borrow();
        let light_before = first_light_override
            .as_ref()
            .filter(|_| pass_index == 1)
            .unwrap_or(&self.pass_buffers[pass_index.max(1) - 1]);
        let ray_sums = self.ray_sum_buffer.borrow().clone();
        let light_sources = self.light_source_buffer.borrow().clone();
        let command = gpu.queue.commandBuffer().unwrap();
        for (frame_record, thread_count, log_suffix) in kernel_runs {
            crate::profiler::set_pass_note(|| format!("{} pass {pass_index}{log_suffix}", pass_dispatch.log_label));
            let mut buffers = self.shot.buffers_for_materials(
                scene_state_on_gpu,
                &self.light_material_buffer,
                &self.loaded_scene.light_parameter_buffer,
            );
            buffers.extend([
                (12, light_before),
                (29, &self.pass_buffers[pass_index.max(2) - 2]),
                (17, &self.shot.shot_plan.point_buffer),
                (18, &self.pass_buffers[pass_index]),
                (22, &light_sources),
                (24, &self.bounced_slot_buffer),
                (14, &self.direct_slot_buffer),
                (26, &self.sun_and_lamp_buffer),
                (15, &ray_sums),
                (27, pass_dispatch.point_list.unwrap_or(&self.unused_buffer)),
            ]);
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &scene_state_on_gpu.top_structure.ray_structure,
                lower_structures: pass_dispatch
                    .lower_structures
                    .unwrap_or(&self.shot.ray_structures.mesh_and_still_group_structures),
                material_textures: &self.loaded_scene.textures,
                buffers,
                small_records: vec![
                    (13, bytemuck::bytes_of(frame_record)),
                    (19, bytemuck::bytes_of(&list_range)),
                ],
                slot_textures: vec![(1, &self.loaded_scene.sky_light_texture)],
            };
            let changed_triangles = pass_dispatch
                .light_change
                .map_or(&scene_state_on_gpu.top_structure.ray_structure, |light_change| {
                    &light_change.triangles_before_and_after
                });
            gpu::encode_with_more_structures(
                &command,
                pipeline,
                &kernel_arguments,
                &[(16, changed_triangles)],
                gpu::threads_in_row(thread_count),
                gpu::threads_in_row(64),
            );
        }
        if pass_dispatch.pass_run.waits_for_gpu {
            crate::profiler::run_and_wait(&command, "compute");
            gpu::gpu_ms(&command)
        } else {
            crate::profiler::send_to_gpu(&command, "compute");
            0.0
        }
    }

    fn enlarge_ray_sum_buffer(&self, byte_count: usize) {
        if self.ray_sum_byte_count.get() < byte_count {
            self.ray_sum_byte_count.set(byte_count.next_power_of_two());
            *self.ray_sum_buffer.borrow_mut() = self.loaded_scene.gpu.new_shared_buffer(byte_count.next_power_of_two());
        }
    }

    /// Some rays of the next pass meet points that no ray of `find_needed_passes` met: they take a neighbour's light.
    /// Each pass has its own sources: what is needed for the first passes only has no later ones. Who takes whose is
    /// worked out again object by object, where needs, mesh or places changed since the last time; the GPU does the
    /// copying (a value taken from is never one that takes).
    pub(super) fn fill_gaps(&self, needed_passes: &[u8], pass_index: usize, shown_meshes: &[usize]) {
        let (gpu, point_count) = (&self.loaded_scene.gpu, self.shot.shot_plan.point_count);
        let point_layout = &self.shot.shot_plan.point_layout;
        let mut stored_sources = self.light_sources_of_gaps.borrow_mut();
        let gap_sources = stored_sources.get_or_insert_with(|| GapSources {
            needed_passes: needed_passes.to_vec(),
            shown_meshes: shown_meshes.to_vec(),
            source_points_of_pass: vec![None; self.pass_count],
            is_outdated: vec![vec![true; shown_meshes.len()]; self.pass_count],
        });
        let mut changed_instances = self.instances_with_new_points.take();
        if gap_sources.shown_meshes != shown_meshes || gap_sources.needed_passes != needed_passes {
            let differing_instances = indices_where(shown_meshes.len(), &|instance_index| {
                let instance_points = point_layout.point_range_of_instance(instance_index);
                gap_sources.shown_meshes[instance_index] != shown_meshes[instance_index]
                    || gap_sources.needed_passes[instance_points.clone()] != needed_passes[instance_points]
            });
            changed_instances.extend(
                differing_instances
                    .iter()
                    .map(|&instance_index| instance_index as usize),
            );
            for &instance_index in &changed_instances {
                let instance_points = point_layout.point_range_of_instance(instance_index);
                gap_sources.needed_passes[instance_points.clone()].copy_from_slice(&needed_passes[instance_points]);
            }
            gap_sources.shown_meshes.copy_from_slice(shown_meshes);
        }
        for is_outdated in &mut gap_sources.is_outdated {
            changed_instances
                .iter()
                .for_each(|&instance_index| is_outdated[instance_index] = true);
        }
        let source_of_point = gap_sources.source_points_of_pass[pass_index].get_or_insert_with(|| {
            let source_buffer = gpu.new_shared_buffer(point_count * 4);
            Gpu::buffer_bytes_mut(&source_buffer, point_count * 4).fill(0xff);
            source_buffer
        });
        let instances_to_search: Vec<usize> = (0..shown_meshes.len())
            .filter(|&instance_index| {
                std::mem::take(&mut gap_sources.is_outdated[pass_index][instance_index])
                    && point_layout.point_capacity_of_instance[instance_index] > 0
            })
            .collect();
        // (no command that reads the list is running: `profiler::run_and_wait` below waits)
        let source_search = SourceSearch {
            point_layout,
            point_records: self.point_records(),
            positions: self.loaded_scene.positions(),
            normals: self.loaded_scene.normals(),
            indices: self.loaded_scene.indices(),
            mesh_records: &self.shot.mesh_records,
            mesh_of_instance: shown_meshes,
            needed_passes,
            pass_index,
        };
        source_search.find_sources(
            &instances_to_search,
            bytemuck::cast_slice_mut(Gpu::buffer_bytes_mut(source_of_point, point_count * 4)),
        );
        self.copy_from_sources(source_of_point, pass_index);
        if !self.recomputes_all_light_later.get() {
            gap_sources.source_points_of_pass[pass_index] = None;
            gap_sources.is_outdated[pass_index].fill(true);
        }
    }

    fn copy_from_sources(&self, source_of_point: &GpuBuffer, pass_index: usize) {
        let (gpu, point_count) = (&self.loaded_scene.gpu, self.shot.shot_plan.point_count);
        let slot_count = self.loaded_scene.lamps_and_changes.lamp_slot_count;
        // the light buffers that this pass writes, and which of the point lists in each
        let mut light_buffers_and_slots: Vec<(&GpuBuffer, usize)> = vec![(&self.pass_buffers[pass_index], 0)];
        if pass_index == 0 {
            light_buffers_and_slots.push((&self.sun_and_lamp_buffer, 0));
            light_buffers_and_slots.extend((0..slot_count + 1).map(|lamp_slot| (&self.direct_slot_buffer, lamp_slot)));
        } else {
            let first_slot = slot_buffer_part_of_pass(pass_index) * slot_count;
            light_buffers_and_slots
                .extend((0..slot_count).map(|lamp_slot| (&self.bounced_slot_buffer, first_slot + lamp_slot)));
        }
        let command = gpu.queue.commandBuffer().unwrap();
        for (light_buffer, slot_index) in light_buffers_and_slots {
            let fill_parameters = [(slot_index * point_count) as u32, point_count as u32];
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &self.shot.ray_structures.mesh_and_still_group_structures[0],
                lower_structures: &[],
                material_textures: &[],
                buffers: vec![(1, source_of_point), (2, light_buffer)],
                small_records: vec![(14, bytemuck::bytes_of(&fill_parameters))],
                slot_textures: vec![],
            };
            gpu::encode_over_grid_without_rays(
                &command,
                &gpu.light_kernels.fill_copied_points,
                &kernel_arguments,
                gpu::threads_in_row(point_count),
                gpu::threads_in_row(256),
            );
        }
        crate::profiler::run_and_wait(&command, "compute");
    }

    /// Adds what a pass gave to the light of the lamp slots to the sum of all passes. Out: the GPU's ms.
    pub(super) fn add_to_slot_sum(&self, pass_index: usize) -> f64 {
        let gpu = &self.loaded_scene.gpu;
        let value_count =
            (self.shot.shot_plan.point_count * self.loaded_scene.lamps_and_changes.lamp_slot_count) as u32;
        let addition_parameters = [
            0u32,
            slot_buffer_part_of_pass(pass_index) as u32 * value_count,
            value_count,
            0,
        ];
        let command = gpu.queue.commandBuffer().unwrap();
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &self.shot.ray_structures.mesh_and_still_group_structures[0],
            lower_structures: &[],
            material_textures: &[],
            buffers: vec![(24, &self.bounced_slot_buffer)],
            small_records: vec![(14, bytemuck::bytes_of(&addition_parameters))],
            slot_textures: vec![],
        };
        gpu::encode_over_grid_without_rays(
            &command,
            &gpu.light_kernels.add_values,
            &kernel_arguments,
            gpu::threads_in_row(value_count as usize),
            gpu::threads_in_row(256),
        );
        crate::profiler::run_and_wait(&command, "compute");
        gpu::gpu_ms(&command)
    }
}

struct PassDispatch<'a> {
    log_label: &'a str,
    pass_index: usize,
    pass_run: &'a PassRun<'a>,
    light_change: Option<&'a LightChange>,
    lower_structures: Option<&'a [RayStructure]>,
    point_list: Option<&'a GpuBuffer>,
}

/// Which third of `bounced_slot_buffer` a pass writes: the sum, or one of two parts in turn (as SLOTS_OF_PASS in the shaders).
fn slot_buffer_part_of_pass(pass_index: usize) -> usize {
    if pass_index < 2 { 0 } else { 1 + (pass_index & 1) }
}
