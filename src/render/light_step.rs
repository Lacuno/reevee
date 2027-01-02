//! From the base frame's light (or the second base's) to a light keyframe's: puts back what an earlier light keyframe
//! changed, places the points of objects that show another mesh now, asks which points the change reaches, and computes
//! their light.
use super::*;
use std::collections::VecDeque;
use std::rc::Rc;

#[derive(Clone, Copy, PartialEq)]
enum StepKind {
    /// from the base frame to the whole scene state
    WholeSceneState,
    /// from the base frame to its light with the scene state's emitters
    SecondBase,
    /// from the second base to the scene state
    BesideSecondBase,
}

/// One step of an update: the scene state that it leads to, and what differs there from where it starts.
struct UpdateStep {
    step_kind: StepKind,
    /// the scene state; for the second base with the things that move in the base frame's place
    object_states: Vec<ObjectState>,
    instance_records: Vec<InstanceRecord>,
    placed_structure_of_instance: Vec<PlacedStructure>,
    /// the scene state as the stored light sees it, with the attached objects in the base frame's place
    instances_for_light: Vec<InstanceRecord>,
    placed_structure_for_light_of_instance: Vec<PlacedStructure>,
    scene_state_for_light_on_gpu: SceneStateOnGpu,
    changed_instances: Vec<usize>,
    has_same_materials: Vec<bool>,
    /// how far from what changed it can matter, in metres
    reach_m: f32,
    /// the instances that differ from the base frame by the end of the step
    instances_unlike_base_frame: Vec<usize>,
    geometry_signature: Vec<u8>,
    all_light_changes: bool,
}

/// Computes points at the scene state of a step.
pub(super) struct StepRun<'a> {
    light_store: &'a LightStore<'a>,
    scene_state_on_gpu: SceneStateOnGpu,
    sun: Sun,
    lamp_count: u32,
    /// none: all light changes
    pub(super) light_change: Option<Rc<LightChange>>,
    /// Beside the second base each bounce takes the bright places that the base's own took, or the test of what has
    /// changed finds the difference between them everywhere: those of the first two passes, and of the later ones.
    bright_places_by_pass: Option<[Option<Rc<BrightPlaces>>; 2]>,
    pub(super) pass_ms: Vec<f64>,
}

impl StepRun<'_> {
    pub(super) fn compute_points(
        &mut self,
        point_buffer: &GpuBuffer,
        point_count: usize,
        pass_range: std::ops::Range<usize>,
    ) {
        let pass_ranges = if self.bright_places_by_pass.is_some() && pass_range.start < 2 && pass_range.end > 2 {
            vec![pass_range.start..2, 2..pass_range.end]
        } else {
            vec![pass_range]
        };
        for pass_range in pass_ranges {
            if let Some([after_first_pass, after_first_bounce]) = &self.bright_places_by_pass {
                let bright_places = if pass_range.start < 2 {
                    after_first_pass
                } else {
                    after_first_bounce
                };
                self.light_store.use_bright_places(bright_places.as_deref());
            }
            let pass_ms = self.light_store.run_passes(PassRun {
                scene_state_on_gpu: &self.scene_state_on_gpu,
                point_list: Some((point_buffer, point_count)),
                passes: pass_range,
                sun: self.sun,
                lamp_count: self.lamp_count,
                light_change: self.light_change.as_deref(),
                waits_for_gpu: true,
            });
            self.pass_ms
                .iter_mut()
                .zip(pass_ms)
                .for_each(|(sum_ms, ms)| *sum_ms += ms);
        }
    }

    pub(super) fn compute_point_list(&mut self, point_indices: &[u32], pass_range: std::ops::Range<usize>) {
        let point_buffer = self.light_store.loaded_scene.gpu.new_buffer_with(point_indices);
        self.compute_points(&point_buffer, point_indices.len(), pass_range);
    }
}

/// What an update did, for the log.
struct UpdateCounts {
    reached_points: usize,
    change_test_ms: f64,
    /// points whose light was computed or saved (counted with --timing only, where few are)
    computed_points: usize,
    /// per pass: how many points followed when their neighbours changed
    followers_by_pass: Vec<usize>,
}

/// The bright places of a scene state whose light is computed as a whole.
#[derive(Default)]
struct FoundBrightPlaces {
    after_first_pass: Option<Rc<BrightPlaces>>,
    after_first_bounce: Option<Option<Rc<BrightPlaces>>>,
}

impl LightUpdater<'_> {
    /// Brings the buffers to a scene state's light.
    pub(super) fn bring_light_to_scene_state(
        &mut self,
        scene_state: &SceneState,
        scene_state_on_gpu: &SceneStateOnGpu,
    ) -> Result<(), String> {
        let scene_difference = self.light_store.difference_from_base_frame(scene_state.view());
        let changed_emitters = self.find_changed_emitters(scene_state, &scene_difference)?;
        if self.light_signature_in_buffers.as_ref() == Some(&scene_difference.light_signature) {
            return Ok(());
        }
        let mut step_kinds = VecDeque::from(match &changed_emitters.emitter_signature {
            None => vec![StepKind::WholeSceneState],
            Some(emitter_signature)
                if self
                    .second_base
                    .as_ref()
                    .is_some_and(|second_base| second_base.emitter_signature == *emitter_signature) =>
            {
                vec![StepKind::BesideSecondBase]
            }
            Some(_) => vec![StepKind::SecondBase, StepKind::BesideSecondBase],
        });
        while let Some(step_kind) = step_kinds.pop_front() {
            let update_step = self.plan_update_step(
                step_kind,
                scene_state,
                scene_state_on_gpu,
                &scene_difference,
                &changed_emitters,
            );
            self.saved_points
                .drain(..)
                .for_each(|saved_points| saved_points.restore_points(self.light_store));
            if step_kind != StepKind::BesideSecondBase {
                self.leave_second_base();
            }
            if step_kind == StepKind::BesideSecondBase && self.moves_bright_places(&update_step) {
                // (all light after all, and for the other scene states with these emitters too)
                self.forbid_second_base(changed_emitters.emitter_signature.as_ref().unwrap());
                step_kinds.push_back(StepKind::WholeSceneState);
                continue;
            }
            let newly_placed_points = self.place_points_on_changed_meshes(&update_step);
            self.need_all_points_of_new_objects(&update_step);
            if self.has_filled_gaps && !update_step.all_light_changes {
                self.gpu_ms += crate::profiler::wait_for_sent_ms();
                let needed_passes = self.light_store.needed_passes.borrow();
                (0..self.light_store.pass_count).for_each(|pass_index| {
                    self.light_store
                        .fill_gaps(&needed_passes, pass_index, &self.placed_meshes)
                });
                self.has_filled_gaps = false;
            }
            let mut found_bright_places = FoundBrightPlaces::default();
            if update_step.all_light_changes || !update_step.changed_instances.is_empty() {
                found_bright_places = self.run_update_step(&update_step, scene_state, newly_placed_points);
            }
            if scene_difference.attached_instance_count > 0 && self.options.prints_timing {
                self.log_note.push_str(&format!(
                    " ({} objects attached)",
                    scene_difference.attached_instance_count
                ));
            }
            if step_kind == StepKind::SecondBase {
                self.keep_as_second_base(
                    changed_emitters.emitter_signature.clone().unwrap(),
                    found_bright_places.after_first_pass,
                    found_bright_places.after_first_bounce,
                );
            }
        }
        self.light_signature_in_buffers = Some(scene_difference.light_signature);
        self.combined_slot_strengths = None;
        self.gpu_ms += crate::profiler::wait_for_sent_ms();
        Ok(())
    }

    fn plan_update_step(
        &self,
        step_kind: StepKind,
        scene_state: &SceneState,
        scene_state_on_gpu: &SceneStateOnGpu,
        scene_difference: &SceneDifference,
        changed_emitters: &ChangedEmitters,
    ) -> UpdateStep {
        let shot = self.shot;
        let moves_beside = |instance_index: &usize| !changed_emitters.changed_instances.contains(instance_index);
        let belongs_to_step = |instance_index: &usize| match step_kind {
            StepKind::WholeSceneState => true,
            StepKind::SecondBase => !moves_beside(instance_index),
            StepKind::BesideSecondBase => moves_beside(instance_index),
        };
        let chosen_changes: Vec<usize> = (0..scene_difference.changed_instances.len())
            .filter(|&change_index| belongs_to_step(&scene_difference.changed_instances[change_index]))
            .collect();
        let changed_instances: Vec<usize> = chosen_changes
            .iter()
            .map(|&change_index| scene_difference.changed_instances[change_index])
            .collect();
        let mut object_states = scene_state.object_states.clone();
        let Instances {
            mut instance_records,
            mut placed_structure_of_instance,
            ..
        } = scene_state.instances.clone();
        let (mut instances_for_light, mut placed_structure_for_light_of_instance) = (
            scene_difference.instances_for_light.clone(),
            scene_difference.placed_structure_for_light_of_instance.clone(),
        );
        let mut scene_state_for_light_on_gpu = scene_state_on_gpu.clone();
        if step_kind == StepKind::SecondBase {
            let (base_frame_instances, shot_objects) = (&shot.base_frame_instances, &shot.shot_plan.shot_objects);
            let moving_instances = || scene_difference.changed_instances.iter().copied().filter(moves_beside);
            for instance_index in moving_instances() {
                let object_index = shot_objects.object_of_instance[instance_index];
                object_states[object_index] = shot_objects.base_frame_object_states[object_index].clone();
                let (instance_record, base_frame_record) = (
                    &mut instance_records[instance_index],
                    &base_frame_instances.instance_records[instance_index],
                );
                (
                    instance_record.to_world,
                    instance_record.normals_to_world,
                    instance_record.mesh_index,
                ) = (
                    base_frame_record.to_world,
                    base_frame_record.normals_to_world,
                    base_frame_record.mesh_index,
                );
                placed_structure_of_instance[instance_index] =
                    base_frame_instances.placed_structure_of_instance[instance_index];
                instances_for_light[instance_index] = *instance_record;
                placed_structure_for_light_of_instance[instance_index] = placed_structure_of_instance[instance_index];
            }
            if scene_difference.attached_instance_count == 0 {
                scene_state_for_light_on_gpu.top_structure = shot.top_structure(&placed_structure_of_instance);
                scene_state_for_light_on_gpu.instance_buffer = self.loaded_scene.gpu.new_buffer_with(&instance_records);
            }
        }
        if scene_difference.attached_instance_count > 0 {
            scene_state_for_light_on_gpu.top_structure = shot.top_structure(&placed_structure_for_light_of_instance);
            scene_state_for_light_on_gpu.instance_buffer = self.loaded_scene.gpu.new_buffer_with(&instances_for_light);
        }
        let is_beside_second_base = step_kind == StepKind::BesideSecondBase;
        UpdateStep {
            step_kind,
            object_states,
            instance_records,
            placed_structure_of_instance,
            instances_for_light,
            placed_structure_for_light_of_instance,
            scene_state_for_light_on_gpu,
            has_same_materials: chosen_changes
                .iter()
                .map(|&change_index| scene_difference.has_same_materials[change_index])
                .collect(),
            reach_m: chosen_changes
                .iter()
                .map(|&change_index| scene_difference.reach_m[change_index])
                .fold(0f32, f32::max),
            instances_unlike_base_frame: if step_kind == StepKind::SecondBase {
                changed_emitters.changed_instances.clone()
            } else {
                scene_difference.changed_instances.clone()
            },
            changed_instances,
            geometry_signature: if is_beside_second_base {
                [&scene_difference.light_signature[..], b"second base"].concat()
            } else {
                scene_difference.geometry_signature.clone()
            },
            all_light_changes: (scene_difference.all_light_changes || !changed_emitters.changed_instances.is_empty())
                && !is_beside_second_base,
        }
    }

    fn moves_bright_places(&self, update_step: &UpdateStep) -> bool {
        let second_base = self.second_base.as_ref();
        second_base
            .and_then(|second_base| second_base.bright_places.as_ref())
            .is_some_and(|bright_places| {
                update_step
                    .changed_instances
                    .iter()
                    .any(|&instance_index| bright_places.is_important_instance[instance_index])
            })
    }

    /// Writes the points of every object that shows another mesh than the one its points lie on. Out: the points that
    /// have to be moved out of solids and looked at.
    fn place_points_on_changed_meshes(&mut self, update_step: &UpdateStep) -> Vec<std::ops::Range<usize>> {
        let shot_objects = &self.shot.shot_plan.shot_objects;
        let point_layout = &self.shot.shot_plan.point_layout;
        let grid_owner_of = |mesh_index: usize| shot_objects.grid_owner_of_mesh[mesh_index];
        let mut newly_placed_points = Vec::new();
        for (instance_index, &base_frame_mesh) in shot_objects.base_frame_meshes.iter().enumerate() {
            let differs_from_base_frame = update_step.instances_unlike_base_frame.contains(&instance_index);
            let shown_mesh = if differs_from_base_frame {
                update_step.instance_records[instance_index].mesh_index as usize
            } else {
                base_frame_mesh
            };
            let mesh_index = if grid_owner_of(shown_mesh) == grid_owner_of(base_frame_mesh) {
                base_frame_mesh
            } else {
                shown_mesh
            };
            let was_hidden_before = mesh_index == base_frame_mesh
                && shot_objects.hidden_at_base_frame[instance_index]
                && differs_from_base_frame;
            if self.placed_meshes[instance_index] == mesh_index
                && !(was_hidden_before && self.was_never_looked_at[instance_index])
            {
                continue;
            }
            let first_point = point_layout.first_point_of_instance[instance_index] as usize;
            self.light_store
                .instances_with_new_points
                .borrow_mut()
                .push(instance_index);
            let base_frame_points = self
                .base_frame_points
                .get(&instance_index)
                .filter(|_| mesh_index == base_frame_mesh && !was_hidden_before);
            if let Some(instance_points) = base_frame_points {
                Gpu::write_buffer_at(&self.shot.shot_plan.point_buffer, first_point, instance_points);
                self.was_never_looked_at[instance_index] = shot_objects.hidden_at_base_frame[instance_index];
            } else {
                let object_index = shot_objects.object_of_instance[instance_index];
                let may_move_out_of_solids = self.light_store.timeline.is_changing_object[object_index]
                    && !self.shot.shot_plan.leaves_points_in_solids;
                self.write_points_of_mesh(instance_index, mesh_index, may_move_out_of_solids);
                newly_placed_points
                    .push(first_point..first_point + point_layout.point_count_of_mesh[mesh_index] as usize);
                self.was_never_looked_at[instance_index] = false;
            }
            self.placed_meshes[instance_index] = mesh_index;
        }
        newly_placed_points
    }

    /// `may_move_out_of_solids`: the points may have to be moved out of solids.
    pub(super) fn write_points_of_mesh(&self, instance_index: usize, mesh_index: usize, may_move_out_of_solids: bool) {
        let shot_plan = &self.shot.shot_plan;
        let point_records = shot_plan.point_layout.point_records_of_instance(
            &shot_plan.mesh_facts,
            &self.shot.mesh_records,
            &shot_plan.shot_objects.grid_owner_of_mesh,
            instance_index,
            mesh_index,
            may_move_out_of_solids,
        );
        let first_point = shot_plan.point_layout.first_point_of_instance[instance_index] as usize;
        Gpu::write_buffer_at(&shot_plan.point_buffer, first_point, &point_records);
    }

    /// All points of an object count that stands there with other points than the base frame's, or was hidden then.
    fn need_all_points_of_new_objects(&mut self, update_step: &UpdateStep) {
        let shot_objects = &self.shot.shot_plan.shot_objects;
        let grid_owner_of = |mesh_index: usize| shot_objects.grid_owner_of_mesh[mesh_index];
        let has_new_points = |&instance_index: &usize| {
            grid_owner_of(update_step.instance_records[instance_index].mesh_index as usize)
                != grid_owner_of(shot_objects.base_frame_meshes[instance_index])
                || shot_objects.hidden_at_base_frame[instance_index]
        };
        let mut needed_passes = self.light_store.needed_passes.borrow_mut();
        for former_need in self.former_needed_passes.drain(..) {
            needed_passes[former_need.first_point..][..former_need.needed_passes.len()]
                .copy_from_slice(&former_need.needed_passes);
        }
        for &instance_index in update_step
            .changed_instances
            .iter()
            .filter(|&instance_index| has_new_points(instance_index))
        {
            if update_step.placed_structure_of_instance[instance_index].ray_mask != 0 {
                let instance_points = self.light_store.point_range_of_instance(instance_index);
                self.former_needed_passes.push(FormerNeed {
                    first_point: instance_points.start,
                    needed_passes: needed_passes[instance_points.clone()].to_vec(),
                });
                needed_passes[instance_points].fill(self.light_store.pass_count as u8);
            }
        }
    }

    fn run_update_step(
        &mut self,
        update_step: &UpdateStep,
        scene_state: &SceneState,
        newly_placed_points: Vec<std::ops::Range<usize>>,
    ) -> FoundBrightPlaces {
        let light_store = self.light_store;
        let materials_and_lights = &scene_state.materials_and_lights;
        let started_at = Instant::now();
        light_store.write_materials_and_lamps(materials_and_lights);
        match &self.second_base {
            Some(second_base) => light_store.use_bright_places(second_base.bright_places.as_deref()),
            None => light_store.use_bright_places(light_store.base_frame_bright_places.borrow().as_ref()),
        }
        for placed_points in newly_placed_points {
            self.free_and_look_at_points(update_step, materials_and_lights, placed_points);
        }
        let (light_change, change_test_ms) = self.find_light_change(update_step, materials_and_lights);
        self.gpu_ms += change_test_ms;
        let mut update_counts = UpdateCounts {
            reached_points: light_change
                .as_ref()
                .map_or(self.shot.shot_plan.point_count, |light_change| {
                    let change_bits = &light_change.change_reach_bits_of_point;
                    indices_where(change_bits.len(), &|point_index| change_bits[point_index] != 0).len()
                }),
            change_test_ms,
            computed_points: self.shot.shot_plan.point_count,
            followers_by_pass: vec![0; light_store.pass_count],
        };
        let second_base = self
            .second_base
            .as_ref()
            .filter(|_| update_step.step_kind == StepKind::BesideSecondBase);
        let mut step_run = StepRun {
            light_store,
            scene_state_on_gpu: update_step.scene_state_for_light_on_gpu.clone(),
            sun: materials_and_lights.sun,
            lamp_count: materials_and_lights.lamp_records_for_light.len() as u32,
            bright_places_by_pass: second_base.and_then(|second_base| {
                Some([
                    second_base.bright_places.clone(),
                    second_base.later_bright_places.clone()?,
                ])
            }),
            pass_ms: vec![0.0; light_store.pass_count],
            light_change,
        };
        let mut found_bright_places = FoundBrightPlaces::default();
        match step_run.light_change.clone() {
            None => {
                found_bright_places =
                    self.compute_all_light(update_step, scene_state, &mut step_run, &mut update_counts)
            }
            Some(light_change) => {
                let needed_passes = light_store.needed_passes.borrow();
                let needed_passes: &[u8] = &needed_passes;
                let needed_points = indices_where(needed_passes.len(), &|point_index| needed_passes[point_index] != 0);
                if update_counts.reached_points * 10 > needed_points.len() * 9 {
                    let saved_points = SavedPoints::save_points(light_store, &needed_points);
                    step_run.compute_points(
                        &saved_points.point_buffer,
                        saved_points.point_count,
                        0..light_store.pass_count,
                    );
                    self.saved_points.push(saved_points);
                } else {
                    let mut local_update = LocalUpdate {
                        light_store,
                        saved_points: &mut self.saved_points,
                        sample_groups: &self.sample_groups,
                        base_sample_light: &self.base_sample_light,
                        slot_strengths: &materials_and_lights.slot_strengths,
                        visible_light_floor: self.visible_light_floor,
                        visible_light_share: self.visible_light_share,
                        point_records: light_store.point_records(),
                        needed_passes,
                        needed_points,
                        update_state_bits_of_point: vec![0; needed_passes.len()],
                        followers_by_pass: std::mem::take(&mut update_counts.followers_by_pass),
                        gpu_ms: 0.0,
                    };
                    local_update.compute_reached_points(&light_change.change_reach_bits_of_point, &mut step_run);
                    self.gpu_ms += local_update.gpu_ms;
                    update_counts.computed_points = if self.options.prints_timing {
                        local_update
                            .update_state_bits_of_point
                            .iter()
                            .filter(|&&update_state| update_state != 0)
                            .count()
                    } else {
                        0
                    };
                    update_counts.followers_by_pass = local_update.followers_by_pass;
                }
            }
        }
        self.gpu_ms += step_run.pass_ms.iter().sum::<f64>();
        self.log_note.push_str(&format!(
            " (local update: {} objects, {} points; {} touched in {:.0} ms, then {:?}, passes {} ms, {:.0} ms in all)",
            update_step.changed_instances.len(),
            update_counts.computed_points,
            update_counts.reached_points,
            update_counts.change_test_ms,
            &update_counts.followers_by_pass[..],
            join_ms(&step_run.pass_ms),
            started_at.elapsed().as_secs_f64() * 1e3
        ));
        found_bright_places
    }

    /// Moves new points out of solids and asks eight of the shot's cameras, at this scene state, what they see of them.
    fn free_and_look_at_points(
        &mut self,
        update_step: &UpdateStep,
        materials_and_lights: &MaterialsAndLights,
        point_range: std::ops::Range<usize>,
    ) {
        let light_store = self.light_store;
        let scene_state_with_covered_faces = SceneStateOnGpu {
            top_structure: self
                .shot
                .top_structure_with_covered_faces(&update_step.placed_structure_for_light_of_instance),
            ..update_step.scene_state_for_light_on_gpu.clone()
        };
        self.gpu_ms +=
            light_store.move_points_out_of_solids(&scene_state_with_covered_faces, point_range.start, point_range.end);
        if light_store.ray_halvings_of_unseen_points != 0 {
            let camera_count = light_store.seen_camera_count;
            let eight_cameras = (0..camera_count).step_by(camera_count.div_ceil(8));
            self.gpu_ms += light_store.look_at_points_from_cameras(
                &update_step.scene_state_for_light_on_gpu,
                materials_and_lights,
                point_range,
                eight_cameras,
            );
        }
    }

    /// Which points the change reaches: asked once per distinct geometry of the change. None: all light changes. Out:
    /// also the GPU's ms.
    fn find_light_change(
        &mut self,
        update_step: &UpdateStep,
        materials_and_lights: &MaterialsAndLights,
    ) -> (Option<Rc<LightChange>>, f64) {
        if update_step.all_light_changes || self.options.recomputes_all_light {
            return (None, 0.0);
        }
        if let Some((geometry_signature, light_change)) = &self.last_geometry_change {
            if *geometry_signature == update_step.geometry_signature {
                return (Some(light_change.clone()), 0.0);
            }
        }
        let (light_change, change_test_ms) = self
            .light_store
            .reach_of_change(self.reach_question_of(update_step, materials_and_lights));
        let light_change = Rc::new(light_change);
        self.last_geometry_change = Some((update_step.geometry_signature.clone(), light_change.clone()));
        (Some(light_change), change_test_ms)
    }

    fn reach_question_of<'q>(
        &'q self,
        update_step: &'q UpdateStep,
        materials_and_lights: &'q MaterialsAndLights,
    ) -> SceneChange<'q> {
        SceneChange {
            state_before: self.shot.base_frame_view(),
            state_after: SceneStateView {
                instance_records: &update_step.instance_records,
                placed_structure_of_instance: &update_step.placed_structure_of_instance,
                object_states: &update_step.object_states,
                material_indices: &[],
                materials_and_lights,
            },
            instance_buffer_for_light: &update_step.scene_state_for_light_on_gpu.instance_buffer,
            placed_structure_for_light_of_instance: &update_step.placed_structure_for_light_of_instance,
            changed_instances: &update_step.changed_instances,
            has_same_materials: &update_step.has_same_materials,
            reach_m: update_step.reach_m,
            least_ray_share: 0.0,
            least_needed_passes: 1,
            instances_not_tested: &[],
        }
    }

    /// Every needed point anew, as in the base frame: pass 0 first, then the small bright surfaces of this very scene
    /// state. What no point needs takes its neighbour's light, pass by pass, or it would keep the base frame's, that
    /// of a lamp that is off by now.
    fn compute_all_light(
        &mut self,
        update_step: &UpdateStep,
        scene_state: &SceneState,
        step_run: &mut StepRun,
        update_counts: &mut UpdateCounts,
    ) -> FoundBrightPlaces {
        let light_store = self.light_store;
        let needed_points = || {
            let needed_passes = light_store.needed_passes.borrow();
            let needed_passes: &[u8] = &needed_passes;
            indices_where(needed_passes.len(), &|point_index| needed_passes[point_index] != 0)
        };
        let leaves_points_out = self.leaves_unneeded_points_out();
        let scene_state_for_light = SceneStateView {
            instance_records: &update_step.instances_for_light,
            placed_structure_of_instance: &update_step.placed_structure_for_light_of_instance,
            object_states: &update_step.object_states,
            material_indices: &scene_state.instances.material_indices,
            materials_and_lights: &scene_state.materials_and_lights,
        };
        let saved_points = SavedPoints::save_points(light_store, &needed_points());
        self.compute_first_pass(
            update_step,
            &scene_state.materials_and_lights,
            step_run,
            &saved_points,
            update_counts,
        );
        self.saved_points.push(saved_points);
        let mut found_bright_places = FoundBrightPlaces::default();
        let former_need = |&point_index: &u32| FormerNeed {
            first_point: point_index as usize,
            needed_passes: vec![0],
        };
        // (the points that only bright places need: saved, and computed so far)
        let mut find_and_use_bright_places = |step_run: &mut StepRun, is_after_first_bounce: bool| {
            let (bright_places, new_points) =
                light_store.find_bright_places(is_after_first_bounce, scene_state_for_light, &mut |point_list| {
                    if !point_list.is_empty() {
                        let saved_points = SavedPoints::save_points(light_store, point_list);
                        step_run.compute_points(
                            &saved_points.point_buffer,
                            saved_points.point_count,
                            0..1 + is_after_first_bounce as usize,
                        );
                        self.saved_points.push(saved_points);
                    }
                });
            light_store.use_bright_places(bright_places.as_ref());
            self.former_needed_passes.extend(new_points.iter().map(former_need));
            bright_places.map(Rc::new)
        };
        found_bright_places.after_first_pass = find_and_use_bright_places(step_run, false);
        let bright_places_emit_light = light_store.pass_count > 2
            && found_bright_places
                .after_first_pass
                .as_ref()
                .is_some_and(|bright_places| bright_places.emits_light);
        if bright_places_emit_light {
            // pass 1, then what stands out for the later ones
            if leaves_points_out {
                light_store.fill_gaps(&light_store.needed_passes.borrow(), 0, &self.placed_meshes);
            }
            step_run.compute_point_list(&needed_points(), 1..2);
            found_bright_places.after_first_bounce = Some(find_and_use_bright_places(step_run, true));
        }
        let needed_points = needed_points();
        let point_list = self.loaded_scene.gpu.new_buffer_with(&needed_points);
        self.gpu_ms += crate::profiler::wait_for_sent_ms();
        let needed_passes = light_store.needed_passes.borrow();
        for pass_index in 0..light_store.pass_count {
            if pass_index > bright_places_emit_light as usize {
                step_run.compute_points(&point_list, needed_points.len(), pass_index..pass_index + 1);
            }
            if leaves_points_out {
                light_store.fill_gaps(&needed_passes, pass_index, &self.placed_meshes);
            }
        }
        self.has_filled_gaps |= leaves_points_out;
        found_bright_places
    }

    /// Where the sun stands still and the lamps do but for their strength, the sky's light of the base frame stays
    /// wherever nothing moved.
    fn compute_first_pass(
        &mut self,
        update_step: &UpdateStep,
        materials_and_lights: &MaterialsAndLights,
        step_run: &mut StepRun,
        needed_points: &SavedPoints,
        update_counts: &mut UpdateCounts,
    ) {
        let base_frame_materials_and_lights = &self.shot.base_frame_materials_and_lights;
        let keeps_sky_light = self.options.updates_only_reached_points
            && self.light_store.ray_halvings_of_unseen_points != 0
            && update_step.step_kind == StepKind::WholeSceneState
            && !update_step.changed_instances.is_empty()
            && materials_and_lights.sun.irradiance == base_frame_materials_and_lights.sun.irradiance
            && materials_and_lights.sun.direction == base_frame_materials_and_lights.sun.direction
            && lamps_differ_in_strength_only(
                &materials_and_lights.lamp_records_for_light,
                &base_frame_materials_and_lights.lamp_records_for_light,
            );
        if !keeps_sky_light {
            step_run.compute_points(&needed_points.point_buffer, needed_points.point_count, 0..1);
            return;
        }
        let (mut light_change, change_test_ms) = self
            .light_store
            .reach_of_change(self.reach_question_of(update_step, materials_and_lights));
        light_change.lamp_strengths_change = true;
        update_counts.change_test_ms += change_test_ms;
        let first_pass_ms = self.light_store.run_passes(PassRun {
            scene_state_on_gpu: &update_step.scene_state_for_light_on_gpu,
            point_list: Some((&needed_points.point_buffer, needed_points.point_count)),
            passes: 0..1,
            sun: materials_and_lights.sun,
            lamp_count: materials_and_lights.lamp_records_for_light.len() as u32,
            light_change: Some(&light_change),
            waits_for_gpu: true,
        })[0];
        self.gpu_ms += change_test_ms;
        self.gpu_ms += first_pass_ms;
        let point_indices: &[u32] = Gpu::read_buffer(&needed_points.point_buffer, needed_points.point_count);
        let keeps_sky_light_at = |point_index: &&u32| {
            light_change.change_reach_bits_of_point[**point_index as usize]
                & (CHANGE_MEETS_SKY_LIGHT | CHANGE_MEETS_OWN_SURFACE | CHANGE_IS_NEARBY)
                == 0
        };
        self.log_note.push_str(&format!(
            " (the sky's light kept at {} of {} points: test {change_test_ms:.0} ms, pass 0 {first_pass_ms:.0} ms)",
            point_indices.iter().filter(keeps_sky_light_at).count(),
            point_indices.len()
        ));
    }
}

impl LightStore<'_> {
    /// Asks cameras what they see of some points at a scene state. Out: the GPU's ms.
    pub(super) fn look_at_points_from_cameras(
        &self,
        scene_state_on_gpu: &SceneStateOnGpu,
        materials_and_lights: &MaterialsAndLights,
        point_range: std::ops::Range<usize>,
        camera_indices: std::iter::StepBy<std::ops::Range<usize>>,
    ) -> f64 {
        let state_to_look_at = SceneStateForNeededPasses {
            scene_state_on_gpu: scene_state_on_gpu.clone(),
            material_buffer: self
                .loaded_scene
                .gpu
                .new_buffer_with(&materials_and_lights.material_records),
            parameter_buffer: self
                .loaded_scene
                .gpu
                .new_buffer_with(&materials_and_lights.graph_parameters),
            camera_indices,
            marks_nearby_points: true,
        };
        self.mark_points(&[state_to_look_at], point_range, false).0
    }
}
