//! A picture between two light keyframes: its light is mixed from theirs. Where a mix is wrong (a place that was
//! covered or uncovered on the way, a fan that turned, a thing that grows, a shadow that falls there at neither end),
//! the light is computed for this very picture, with the later light keyframe's light around it: that light keyframe is
//! always the one in the buffers.
use super::*;

/// The points that two light keyframes disagree on. The same for all pictures between them.
pub(super) struct Disagreement {
    /// earlier and later light keyframe, and whether the mix goes by the lamps' strengths
    compared_keyframes: (usize, usize, bool),
    differing_points: Vec<u32>,
}

/// What mixing a picture leaves to know.
#[derive(Default)]
pub(super) struct MixedPicture {
    pub(super) points_of_picture_alone: Vec<std::ops::Range<usize>>,
    pub(super) has_own_light_where_seen: bool,
}

/// How much moves between two light keyframes (--move-mix).
#[derive(Default)]
struct Movement {
    /// all that is seen has to be looked at for this picture
    affects_seen: bool,
    /// so much moves that the picture is drawn in full too
    is_large: bool,
}

/// A picture while it is mixed.
struct PictureMix<'m> {
    scene_state: &'m SceneState,
    scene_state_on_gpu: &'m SceneStateOnGpu,
    earlier_keyframe: KeptLightKeyframe,
    later_keyframe: KeptLightKeyframe,
    earlier_object_states: Vec<ObjectState>,
    later_object_states: Vec<ObjectState>,
    share_of_later: f32,
    /// the share is that of the lamps' strengths: lamps or shining materials change on the way
    follows_lamp_strengths: bool,
    /// the mixed light and the mixed light of the lamp slots
    mixed_light_and_slots: (GpuBuffer, GpuBuffer),
    /// instances that grow: they have other points here than at the light keyframes
    growing_instances: Vec<usize>,
    movement: Movement,
    /// the points that are computed for this picture
    points_to_compute: Vec<u32>,
    /// what differs from the later light keyframe, where pass 0 may keep what did not change since
    light_change: Option<LightChange>,
    gpu_ms: f64,
}

/// What the buffers say of a growing thing's points for the later light keyframe.
struct PointsAtLightKeyframe {
    first_point: usize,
    point_records: Vec<[u32; 4]>,
    needed_passes: Vec<u8>,
}

impl LightUpdater<'_> {
    /// Mixes the picture's light into `mixed_buffers` and `lamp_buffer`.
    pub(super) fn mix_light_keyframes(
        &mut self,
        scene_state: &SceneState,
        scene_state_on_gpu: &SceneStateOnGpu,
        keyframe_pair: LightKeyframePair,
    ) -> Result<MixedPicture, String> {
        let started_at = Instant::now();
        let share_of_later = match keyframe_pair.share_of_later {
            Some(share_of_later) => share_of_later,
            None => self.motion_meter.progress_between(
                keyframe_pair.earlier_track,
                scene_state.track_index,
                keyframe_pair.later_track,
            )?,
        };
        let kept_keyframe = |track_index: usize| {
            self.kept_light_keyframes
                .iter()
                .find(|kept_keyframe| kept_keyframe.track_index == track_index)
                .unwrap()
                .clone()
        };
        let object_states_at = |track_index: usize| {
            self.light_store
                .timeline
                .object_states_at(&self.loaded_scene.scene.tracks[track_index])
        };
        let (earlier_keyframe, later_keyframe) = (
            kept_keyframe(keyframe_pair.earlier_track),
            kept_keyframe(keyframe_pair.later_track),
        );
        let light_buffer_byte_count = self.shot.shot_plan.point_count * 8;
        let mixed_buffers = match &self.mixed_light_and_slots {
            Some(mixed_buffers) => mixed_buffers.clone(),
            None => (
                self.loaded_scene.gpu.new_shared_buffer(light_buffer_byte_count),
                self.new_buffer_for_mixed_slots(),
            ),
        };
        self.mixed_light_and_slots = Some(mixed_buffers.clone());
        let mut picture_mix = PictureMix {
            scene_state,
            scene_state_on_gpu,
            earlier_object_states: object_states_at(keyframe_pair.earlier_track),
            later_object_states: object_states_at(keyframe_pair.later_track),
            earlier_keyframe,
            later_keyframe,
            share_of_later,
            follows_lamp_strengths: keyframe_pair.share_of_later.is_some(),
            mixed_light_and_slots: mixed_buffers,
            growing_instances: vec![],
            movement: Movement::default(),
            points_to_compute: vec![],
            light_change: None,
            gpu_ms: 0.0,
        };
        self.mix_light_at_all_points(&picture_mix);
        picture_mix.points_to_compute = self.points_that_cannot_be_mixed(&picture_mix)?;
        self.add_points_of_turned_objects(&mut picture_mix);
        picture_mix.growing_instances = self.find_growing_instances(&picture_mix);
        picture_mix.movement = self.measure_movement(&picture_mix)?;
        self.add_points_affected_by_movement(&mut picture_mix)?;
        self.leave_out_unseen_points(&mut picture_mix);
        if !picture_mix.points_to_compute.is_empty() || !picture_mix.growing_instances.is_empty() {
            self.compute_light_of_picture(&mut picture_mix)?;
        }
        self.gpu_ms += picture_mix.gpu_ms;
        self.log_note.push_str(&format!(
            " (mixed {share_of_later:.3} of the way from f{} to f{}, {} points computed, {:.0} ms GPU, {:.0} ms in all)",
            self.frame_number_of(keyframe_pair.earlier_track),
            self.frame_number_of(keyframe_pair.later_track),
            picture_mix.points_to_compute.len(),
            picture_mix.gpu_ms,
            started_at.elapsed().as_secs_f64() * 1e3
        ));
        self.combined_slot_strengths = None;
        Ok(MixedPicture {
            points_of_picture_alone: picture_mix
                .growing_instances
                .iter()
                .map(|&instance_index| self.light_store.point_range_of_instance(instance_index))
                .collect(),
            has_own_light_where_seen: picture_mix.movement.affects_seen && picture_mix.movement.is_large,
        })
    }

    fn mix_light_at_all_points(&self, picture_mix: &PictureMix) {
        let gpu = &self.loaded_scene.gpu;
        let point_count = self.shot.shot_plan.point_count;
        let frame_record = FrameRecord {
            point_count: point_count as u32,
            lamp_slot_count: self.light_store.mixed_slot_count as u32,
            ..Default::default()
        };
        let command = gpu.queue.commandBuffer().unwrap();
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &self.shot.ray_structures.mesh_and_still_group_structures[0],
            lower_structures: &[],
            material_textures: &[],
            buffers: vec![
                (11, &picture_mix.later_keyframe.light_buffer),
                (12, &picture_mix.earlier_keyframe.light_buffer),
                (18, &picture_mix.mixed_light_and_slots.0),
                (24, &picture_mix.earlier_keyframe.slot_buffer),
                (26, &picture_mix.later_keyframe.slot_buffer),
                (27, &picture_mix.mixed_light_and_slots.1),
            ],
            small_records: vec![
                (13, bytemuck::bytes_of(&frame_record)),
                (14, bytemuck::bytes_of(&picture_mix.share_of_later)),
            ],
            slot_textures: vec![],
        };
        gpu::encode_over_grid_without_rays(
            &command,
            &gpu.light_kernels.mix_scene_states,
            &kernel_arguments,
            gpu::threads_in_row(point_count),
            gpu::threads_in_row(256),
        );
        self.light_store.add_up_lamps(
            &command,
            &picture_mix.earlier_keyframe.direct_slot_buffer,
            &picture_mix.later_keyframe.direct_slot_buffer,
            picture_mix.share_of_later,
            &picture_mix.scene_state.materials_and_lights.slot_strengths,
        );
        crate::profiler::send_to_gpu(&command, "compute");
    }

    /// The points that were covered or uncovered on the way, or whose light changed by more than a twelfth.
    fn points_that_cannot_be_mixed(&mut self, picture_mix: &PictureMix) -> Result<Vec<u32>, String> {
        let compared_keyframes = (
            picture_mix.earlier_keyframe.track_index,
            picture_mix.later_keyframe.track_index,
            picture_mix.follows_lamp_strengths,
        );
        if let Some(last_disagreement) = self
            .disagreement
            .as_ref()
            .filter(|last_disagreement| last_disagreement.compared_keyframes == compared_keyframes)
        {
            return Ok(last_disagreement.differing_points.clone());
        }
        let mixable_share = if self.only_emission_differs(picture_mix)? && !self.options.has_debug_word("no-idle") {
            number_from_environment("REEVEE_APART_GLOW", 3.0)
        } else {
            self.mixable_light_share
        };
        let slot_buffers = self.lamps_share_one_strength().then_some([
            &picture_mix.earlier_keyframe.slot_buffer,
            &picture_mix.later_keyframe.slot_buffer,
        ]);
        let tolerance = Tolerance {
            // (a lamp's change is no error of the mix)
            relative_share: if picture_mix.follows_lamp_strengths {
                f32::INFINITY
            } else {
                mixable_share
            },
            absolute_floor: self.visible_light_floor,
        };
        let light_buffers = [
            &picture_mix.earlier_keyframe.light_buffer,
            &picture_mix.later_keyframe.light_buffer,
        ];
        let differing_points =
            points_that_differ(light_buffers, slot_buffers, self.shot.shot_plan.point_count, tolerance);
        self.disagreement = Some(Disagreement {
            compared_keyframes,
            differing_points: differing_points.clone(),
        });
        Ok(differing_points)
    }

    /// Where only the glow of things differs between the two light keyframes (and what goes round in its place),
    /// nothing is covered or uncovered, and light adds up: a mix is as right as the light keyframes stand close. Of a
    /// pattern running along a pipe half a million points were computed for every picture.
    fn only_emission_differs(&self, picture_mix: &PictureMix) -> Result<bool, String> {
        let track_of = |keyframe: &KeptLightKeyframe| &self.loaded_scene.scene.tracks[keyframe.track_index];
        let values_before = self
            .motion_meter
            .objects_and_materials_at(track_of(&picture_mix.earlier_keyframe))?;
        let values_after = self
            .motion_meter
            .objects_and_materials_at(track_of(&picture_mix.later_keyframe))?;
        let material_pairs = || values_before.material_values.iter().zip(&values_after.material_values);
        let object_of_instance = &self.shot.shot_plan.shot_objects.object_of_instance;
        Ok(
            material_pairs().any(|(material_before, material_after)| material_before.1 != material_after.1)
                && material_pairs().all(|(material_before, material_after)| {
                    material_before.1 == material_after.1 || has_emission(&material_before.1, &material_after.1)
                })
                && values_before.object_box_corners.len() == values_after.object_box_corners.len()
                && values_before
                    .object_box_corners
                    .iter()
                    .zip(&values_after.object_box_corners)
                    .all(|(box_before, box_after)| {
                        box_before.0 == box_after.0 && stays_in_place(&box_before.1, &box_after.1)
                    })
                && object_of_instance
                    .iter()
                    .enumerate()
                    .all(|(instance_index, &object_index)| {
                        !self.light_store.timeline.is_changing_object[object_index]
                            || self.shot.shot_plan.shot_motion.is_attached_instance[instance_index]
                            || picture_mix.earlier_object_states[object_index].mesh_index
                                == picture_mix.later_object_states[object_index].mesh_index
                    }),
        )
    }

    /// Every point of an object that has turned by more than 10 degrees since either light keyframe (a fan).
    fn add_points_of_turned_objects(&self, picture_mix: &mut PictureMix) {
        let is_turned = |axes_before: &Matrix, axes_after: &Matrix| {
            let (axes_before, axes_after) = (rotation_and_scale_of(axes_before), rotation_and_scale_of(axes_after));
            let unit_axis =
                |object_matrix: &glam::Mat3, axis_index: usize| object_matrix.col(axis_index).normalize_or_zero();
            (0..3).any(|axis_index| unit_axis(&axes_before, axis_index).dot(unit_axis(&axes_after, axis_index)) < 0.985)
        };
        let mut some_turned = false;
        for (instance_index, &object_index) in self.shot.shot_plan.shot_objects.object_of_instance.iter().enumerate() {
            let object_matrix = &picture_mix.scene_state.object_states[object_index].matrix;
            if self.light_store.timeline.is_changing_object[object_index]
                && !self.shot.shot_plan.shot_motion.is_attached_instance[instance_index]
                && picture_mix.scene_state.instances.placed_structure_of_instance[instance_index].ray_mask != 0
                && (is_turned(&picture_mix.earlier_object_states[object_index].matrix, object_matrix)
                    || is_turned(&picture_mix.later_object_states[object_index].matrix, object_matrix))
            {
                let instance_points = self.light_store.point_range_of_instance(instance_index);
                picture_mix
                    .points_to_compute
                    .extend(instance_points.start as u32..instance_points.end as u32);
                some_turned = true;
            }
        }
        if some_turned {
            picture_mix.points_to_compute.sort_unstable();
            picture_mix.points_to_compute.dedup();
        }
    }

    /// An object that grows between the light keyframes has other points here than there: all of them are computed, on
    /// this frame's mesh.
    fn find_growing_instances(&self, picture_mix: &PictureMix) -> Vec<usize> {
        let shot_objects = &self.shot.shot_plan.shot_objects;
        let instances = &picture_mix.scene_state.instances;
        let is_growing = |&instance_index: &usize| {
            let object_index = shot_objects.object_of_instance[instance_index];
            let point_grid_in = |object_states: &[ObjectState]| {
                object_states[object_index]
                    .mesh_index
                    .map(|mesh_index| shot_objects.grid_owner_of_mesh[mesh_index])
            };
            let point_grid_now = point_grid_in(&picture_mix.scene_state.object_states);
            self.light_store.timeline.is_changing_object[object_index]
                && instances.placed_structure_of_instance[instance_index].ray_mask != 0
                && self.shot.mesh_records[instances.instance_records[instance_index].mesh_index as usize].triangle_count
                    > 0
                && (point_grid_in(&picture_mix.earlier_object_states) != point_grid_now
                    || point_grid_in(&picture_mix.later_object_states) != point_grid_now)
        };
        (0..shot_objects.object_of_instance.len()).filter(is_growing).collect()
    }

    /// A board that falls past a wall shades it in this picture and at neither end, and that the ends agree says
    /// nothing of it. Where that much moves, all that is seen is looked at for this picture, and the inside of a gap
    /// that has just opened with it.
    fn measure_movement(&self, picture_mix: &PictureMix) -> Result<Movement, String> {
        let largest_mixed_share = self.options.largest_mixed_picture_share;
        if largest_mixed_share <= 0.0 || self.light_store.ray_halvings_of_unseen_points == 0 {
            return Ok(Movement::default());
        }
        let track_at = |track_index: usize| &self.loaded_scene.scene.tracks[track_index];
        let (earlier_track, picture_track, later_track) = (
            track_at(picture_mix.earlier_keyframe.track_index),
            track_at(picture_mix.scene_state.track_index),
            track_at(picture_mix.later_keyframe.track_index),
        );
        let share_of_later = if picture_mix.follows_lamp_strengths {
            picture_mix.share_of_later
        } else {
            (picture_track.frame_number - earlier_track.frame_number) as f32
                / (later_track.frame_number - earlier_track.frame_number).max(1) as f32
        };
        let mix_error = self.motion_meter.light_mix_error(
            &self.motion_meter.objects_and_materials_at(earlier_track)?,
            &self.motion_meter.objects_and_materials_at(picture_track)?,
            &self.motion_meter.objects_and_materials_at(later_track)?,
            share_of_later,
            &picture_track.camera,
        );
        if self.options.prints_timing {
            eprintln!(
                "  moves between {} and {}: {:.4} off the way, {:.4} of the picture",
                earlier_track.frame_number, later_track.frame_number, mix_error.error_share, mix_error.movement_share
            );
        }
        let moved_share = mix_error.error_share + 0.25 * mix_error.movement_share;
        // (beside a fading lamp nothing says where the two ends differ: a fiftieth is enough there)
        let (affects_seen_from, is_large_from) = if picture_mix.follows_lamp_strengths {
            (0.02 * largest_mixed_share, 0.02 * largest_mixed_share)
        } else if self.options.updates_only_reached_points {
            (0.1 * largest_mixed_share, 0.5 * largest_mixed_share)
        } else {
            (largest_mixed_share, largest_mixed_share)
        };
        Ok(Movement {
            affects_seen: moved_share > affects_seen_from,
            is_large: moved_share > is_large_from,
        })
    }

    fn add_points_affected_by_movement(&self, picture_mix: &mut PictureMix) -> Result<(), String> {
        if !picture_mix.movement.affects_seen {
            return Ok(());
        }
        if self.options.updates_only_reached_points {
            self.add_points_reached_by_movement(picture_mix)?;
            picture_mix.points_to_compute.sort_unstable();
            picture_mix.points_to_compute.dedup();
        } else {
            picture_mix.points_to_compute = (0..self.shot.shot_plan.point_count as u32).collect();
        }
        Ok(())
    }

    /// Of all that is seen only what a moving thing reaches differently here than at one of the two ends (its own rays
    /// tell); the rest is as right mixed.
    fn add_points_reached_by_movement(&self, picture_mix: &mut PictureMix) -> Result<(), String> {
        let light_store = self.light_store;
        let (pass_count, point_count) = (light_store.pass_count, self.shot.shot_plan.point_count);
        let materials_and_lights = &picture_mix.scene_state.materials_and_lights;
        self.use_standing_bright_places(picture_mix.scene_state);
        light_store.write_lamps(materials_and_lights);
        let difference_here = light_store.difference_from_base_frame(picture_mix.scene_state.view());
        let instance_buffer_for_light = self
            .loaded_scene
            .gpu
            .new_buffer_with(&difference_here.instances_for_light);
        let listed_before = picture_mix.points_to_compute.clone();
        let leaves_out_lamps = number_from_environment("REEVEE_LAMP_BIT", 0.0) == 0.0;
        let least_needed_passes =
            (number_from_environment("REEVEE_NEED", pass_count as f32) as usize).clamp(1, pass_count) as u8;
        for keyframe_track in [
            picture_mix.earlier_keyframe.track_index,
            picture_mix.later_keyframe.track_index,
        ] {
            let keyframe_state = self.shot.scene_state_at(keyframe_track)?;
            let difference_at_keyframe = light_store.difference_from_base_frame(keyframe_state.view());
            let view_of_keyframe = SceneStateView {
                instance_records: &difference_at_keyframe.instances_for_light,
                placed_structure_of_instance: &difference_at_keyframe.placed_structure_for_light_of_instance,
                ..keyframe_state.view()
            };
            let view_of_picture = SceneStateView {
                instance_records: &difference_here.instances_for_light,
                placed_structure_of_instance: &difference_here.placed_structure_for_light_of_instance,
                ..picture_mix.scene_state.view()
            };
            let movement = light_store.movement_between(view_of_keyframe, view_of_picture);
            if movement.changed_instances.is_empty() {
                picture_mix.light_change = None;
                continue;
            }
            let (mut light_change, change_test_ms) = light_store.reach_of_change(SceneChange {
                state_before: view_of_keyframe,
                state_after: view_of_picture,
                instance_buffer_for_light: &instance_buffer_for_light,
                placed_structure_for_light_of_instance: &difference_here.placed_structure_for_light_of_instance,
                changed_instances: &movement.changed_instances,
                has_same_materials: &movement.has_same_materials,
                reach_m: movement.reach_m,
                least_ray_share: number_from_environment("REEVEE_LEAST", 0.01),
                least_needed_passes,
                instances_not_tested: &picture_mix.growing_instances,
            });
            picture_mix.gpu_ms += change_test_ms;
            // (the sun or a lamp alone: the picture traces those itself)
            let counted_reach_bits = if leaves_out_lamps {
                CHANGE_MEETS_SKY_LIGHT | CHANGE_MEETS_BOUNCES | CHANGE_MEETS_OWN_SURFACE
            } else {
                u8::MAX
            };
            let change_reach_bits = &light_change.change_reach_bits_of_point;
            let needed_passes = light_store.needed_passes.borrow();
            let needed_passes: &[u8] = &needed_passes;
            let reached_points = indices_where(point_count, &|point_index| {
                change_reach_bits[point_index] & counted_reach_bits != 0
                    && needed_passes[point_index] >= least_needed_passes
            });
            if self.options.prints_timing {
                eprintln!(
                    "  reached from {}: {} things, {} points, {} of them seen, {change_test_ms:.0} ms",
                    self.frame_number_of(keyframe_track),
                    movement.changed_instances.len(),
                    indices_where(point_count, &|point_index| change_reach_bits[point_index]
                        & counted_reach_bits
                        != 0)
                    .len(),
                    reached_points.len()
                );
            }
            picture_mix.points_to_compute.extend(reached_points);
            // A point listed for another reason gets its lamps' shadows and strengths of this picture too, not the
            // later light keyframe's. (The later light keyframe's change is the one that stays: it is in the buffers,
            // so pass 0 may keep what did not change since.)
            let (lamps_at_keyframe, lamps_of_picture) = (
                &keyframe_state.materials_and_lights.lamp_records_for_light,
                &materials_and_lights.lamp_records_for_light,
            );
            light_change.lamp_strengths_change = bytemuck::cast_slice::<LampRecord, u8>(lamps_at_keyframe)
                != bytemuck::cast_slice::<LampRecord, u8>(lamps_of_picture);
            picture_mix.light_change = Some(light_change).filter(|_| {
                movement.mixed_instance_count == 0 && lamps_differ_in_strength_only(lamps_at_keyframe, lamps_of_picture)
            });
        }
        // (what is computed for another reason gets all of its light anew)
        if let Some(light_change) = &mut picture_mix.light_change {
            for point_index in listed_before {
                light_change.change_reach_bits_of_point[point_index as usize] = CHANGE_MEETS_ANYTHING;
            }
            for &instance_index in &picture_mix.growing_instances {
                light_change.change_reach_bits_of_point[light_store.point_range_of_instance(instance_index)]
                    .fill(CHANGE_MEETS_ANYTHING);
            }
        }
        Ok(())
    }

    /// What no camera sees may stay a mix; but not close to a seen point, it would lend the later light keyframe's
    /// light.
    fn leave_out_unseen_points(&self, picture_mix: &mut PictureMix) {
        let light_store = self.light_store;
        if light_store.ray_halvings_of_unseen_points == 0 {
            return;
        }
        let (point_records, needed_passes) = (light_store.point_records(), light_store.needed_passes.borrow());
        let keeps_all_needed_points = picture_mix.movement.affects_seen && !self.options.updates_only_reached_points;
        picture_mix.points_to_compute.retain(|&point_index| {
            let point_index = point_index as usize;
            if keeps_all_needed_points {
                needed_passes[point_index] as usize >= light_store.pass_count
            } else {
                point_records[point_index][0] & (POINT_IS_SEEN | POINT_IS_NEAR_SEEN) != 0
                    && needed_passes[point_index] != 0
            }
        });
    }

    /// The small bright surfaces of the light keyframes, if they stand still: what is computed for a few points alone
    /// takes those.
    fn use_standing_bright_places(&self, scene_state: &SceneState) {
        let base_frame_bright_places = self.light_store.base_frame_bright_places.borrow();
        let bright_places = match &self.second_base {
            Some(second_base) => second_base.bright_places.as_deref(),
            None => base_frame_bright_places.as_ref(),
        };
        let (base_frame_instances, instances_here) = (&self.shot.base_frame_instances, &scene_state.instances);
        let stand_still = |candidate_places: &&BrightPlaces| {
            (0..candidate_places.is_important_instance.len()).all(|instance_index| {
                let (base_frame_record, instance_record) = (
                    &base_frame_instances.instance_records[instance_index],
                    &instances_here.instance_records[instance_index],
                );
                !candidate_places.is_important_instance[instance_index]
                    || (instance_record.to_world == base_frame_record.to_world
                        && instance_record.mesh_index == base_frame_record.mesh_index
                        && instances_here.placed_structure_of_instance[instance_index].ray_mask
                            == base_frame_instances.placed_structure_of_instance[instance_index].ray_mask)
            })
        };
        self.light_store.use_bright_places(bright_places.filter(stand_still));
    }

    /// Computes the listed points and those of growing things at the picture's own scene state, and puts them into the
    /// mix. The buffers hold the later light keyframe's light again afterwards.
    fn compute_light_of_picture(&mut self, picture_mix: &mut PictureMix) -> Result<(), String> {
        let light_store = self.light_store;
        let pass_count = light_store.pass_count;
        let materials_and_lights = &picture_mix.scene_state.materials_and_lights;
        let difference_here = light_store.difference_from_base_frame(picture_mix.scene_state.view());
        let scene_state_on_gpu = SceneStateOnGpu {
            top_structure: self
                .shot
                .top_structure(&difference_here.placed_structure_for_light_of_instance),
            instance_buffer: self
                .loaded_scene
                .gpu
                .new_buffer_with(&difference_here.instances_for_light),
            material_index_buffer: picture_mix.scene_state_on_gpu.material_index_buffer.clone(),
        };
        let points_at_light_keyframe = self.place_points_of_growing_things(
            picture_mix,
            &scene_state_on_gpu,
            &difference_here.placed_structure_for_light_of_instance,
        );
        let saved_points = SavedPoints::save_points(light_store, &picture_mix.points_to_compute);
        light_store.write_materials_and_lamps(materials_and_lights);
        self.use_standing_bright_places(picture_mix.scene_state);
        let run_light_passes = |pass_range: std::ops::Range<usize>| {
            light_store.run_passes(PassRun {
                scene_state_on_gpu: &scene_state_on_gpu,
                point_list: Some((&saved_points.point_buffer, saved_points.point_count)),
                passes: pass_range,
                sun: materials_and_lights.sun,
                lamp_count: materials_and_lights.lamp_records_for_light.len() as u32,
                light_change: picture_mix.light_change.as_ref(),
                waits_for_gpu: false,
            })
        };
        // (beside a glow the later bounces here still aim at what is bright at first, as only a light keyframe looks
        // for what is bright by then; with --later-rays 2 a wall was 9 levels off)
        let bright_places_emit_light = match &self.second_base {
            Some(second_base) => second_base
                .bright_places
                .as_ref()
                .is_some_and(|bright_places| bright_places.emits_light),
            None => light_store
                .base_frame_bright_places
                .borrow()
                .as_ref()
                .is_some_and(|bright_places| bright_places.emits_light),
        };
        light_store.ignores_later_rays.set(bright_places_emit_light);
        if picture_mix.follows_lamp_strengths && pass_count > 1 {
            run_light_passes(0..1);
            picture_mix.gpu_ms += crate::profiler::wait_for_sent_ms();
            light_store
                .first_pass_light_override
                .replace(Some(self.first_pass_around_computed_points(picture_mix)));
            run_light_passes(1..pass_count);
            picture_mix.gpu_ms += crate::profiler::wait_for_sent_ms();
            light_store.first_pass_light_override.replace(None);
        } else {
            run_light_passes(0..pass_count);
            picture_mix.gpu_ms += crate::profiler::wait_for_sent_ms();
        }
        light_store.ignores_later_rays.set(false);
        self.copy_computed_points_into_mix(picture_mix);
        saved_points.restore_points(light_store);
        for former_points in points_at_light_keyframe {
            Gpu::write_buffer_at(
                &self.shot.shot_plan.point_buffer,
                former_points.first_point,
                &former_points.point_records,
            );
            light_store.needed_passes.borrow_mut()[former_points.first_point..][..former_points.needed_passes.len()]
                .copy_from_slice(&former_points.needed_passes);
        }
        Ok(())
    }

    /// Puts the points of growing things onto this frame's meshes and lists them. Out: what the buffers said of them.
    fn place_points_of_growing_things(
        &mut self,
        picture_mix: &mut PictureMix,
        scene_state_on_gpu: &SceneStateOnGpu,
        placed_structure_for_light_of_instance: &[PlacedStructure],
    ) -> Vec<PointsAtLightKeyframe> {
        let mut points_at_light_keyframe = Vec::new();
        if picture_mix.growing_instances.is_empty() {
            return points_at_light_keyframe;
        }
        let (light_store, shot) = (self.light_store, self.shot);
        let shot_objects = &shot.shot_plan.shot_objects;
        let growing_points: Vec<_> = picture_mix
            .growing_instances
            .iter()
            .map(|&instance_index| light_store.point_range_of_instance(instance_index))
            .collect();
        picture_mix.points_to_compute.retain(|&point_index| {
            !growing_points
                .iter()
                .any(|point_range| point_range.contains(&(point_index as usize)))
        });
        let scene_state_with_covered_faces = SceneStateOnGpu {
            top_structure: shot.top_structure_with_covered_faces(placed_structure_for_light_of_instance),
            ..scene_state_on_gpu.clone()
        };
        // (computed for this frame alone: the three of the shot's cameras that stand closest to it look)
        let (track_count, camera_count) = (self.loaded_scene.scene.tracks.len(), light_store.seen_camera_count);
        let nearest_camera = if track_count > 1 {
            (picture_mix.scene_state.track_index * (camera_count - 1) + (track_count - 1) / 2) / (track_count - 1)
        } else {
            0
        };
        let nearest_cameras = (nearest_camera.saturating_sub(1)..(nearest_camera + 2).min(camera_count)).step_by(1);
        for (&instance_index, instance_points) in picture_mix.growing_instances.iter().zip(growing_points) {
            let first_point = instance_points.start;
            let shown_mesh = picture_mix.scene_state.instances.instance_records[instance_index].mesh_index as usize;
            let base_frame_mesh = shot_objects.base_frame_meshes[instance_index];
            let grid_owner_of = |mesh_index: usize| shot_objects.grid_owner_of_mesh[mesh_index];
            let mesh_index = if grid_owner_of(shown_mesh) == grid_owner_of(base_frame_mesh) {
                base_frame_mesh
            } else {
                shown_mesh
            };
            let mut needed_passes = light_store.needed_passes.borrow_mut();
            points_at_light_keyframe.push(PointsAtLightKeyframe {
                first_point,
                point_records: light_store.point_records()[instance_points.clone()].to_vec(),
                needed_passes: needed_passes[instance_points.clone()].to_vec(),
            });
            needed_passes[instance_points].fill(light_store.pass_count as u8);
            drop(needed_passes);
            let filled_points =
                first_point..first_point + shot.shot_plan.point_layout.point_count_of_mesh[mesh_index] as usize;
            // On the base frame's grid its points stand where they were placed there, as in a light keyframe's update:
            // placed anew on the bent mesh, a tape's points in the corner lay in the dark again.
            let stood_as_in_base_frame =
                mesh_index == base_frame_mesh && !shot_objects.hidden_at_base_frame[instance_index];
            if let Some(point_range) = self
                .base_frame_points
                .get(&instance_index)
                .filter(|_| stood_as_in_base_frame)
            {
                Gpu::write_buffer_at(&shot.shot_plan.point_buffer, first_point, point_range);
            } else {
                self.write_points_of_mesh(instance_index, mesh_index, !shot.shot_plan.leaves_points_in_solids);
                picture_mix.gpu_ms += light_store.move_points_out_of_solids(
                    &scene_state_with_covered_faces,
                    filled_points.start,
                    filled_points.end,
                );
                picture_mix.gpu_ms += light_store.look_at_points_from_cameras(
                    scene_state_on_gpu,
                    &picture_mix.scene_state.materials_and_lights,
                    filled_points.clone(),
                    nearest_cameras.clone(),
                );
            }
            let point_range = light_store.point_records();
            let is_used_point = |&point_index: &usize| point_range[point_index][0] != u32::MAX;
            picture_mix.points_to_compute.extend(
                filled_points
                    .filter(is_used_point)
                    .map(|point_index| point_index as u32),
            );
        }
        points_at_light_keyframe
    }

    /// Pass 0's light with what it lacks at the points around those that are computed. Where lamps or shining materials
    /// change on the way, the later light keyframe's light there is too weak or too strong: a wall that grew while the
    /// lamps faded out fell 13 levels short just behind each light keyframe. Light adds up, so what the mix differs by
    /// from the light keyframe is what they lack (a negative number is right too).
    fn first_pass_around_computed_points(&self, picture_mix: &PictureMix) -> GpuBuffer {
        let light_store = self.light_store;
        let point_count = self.shot.shot_plan.point_count;
        let corrected_light = self.loaded_scene.gpu.new_shared_buffer(point_count * 8);
        copy_stored_light(&corrected_light, &light_store.pass_buffers[0], point_count);
        let mut is_computed = vec![0u64; point_count.div_ceil(64)];
        for &point_index in &picture_mix.points_to_compute {
            is_computed[point_index as usize / 64] |= 1 << (point_index % 64);
        }
        let is_not_computed = |point_index: usize| is_computed[point_index / 64] >> (point_index % 64) & 1 == 0;
        let half_with_sign = |corrected_value: f32| {
            half_from_float(corrected_value.abs()) | if corrected_value < 0.0 { 0x8000 } else { 0 }
        };
        let corrected_values: &mut [[u16; 4]] =
            bytemuck::cast_slice_mut(Gpu::buffer_bytes_mut(&corrected_light, point_count * 8));
        let light_of_pass_before_last = |keyframe: &KeptLightKeyframe| {
            let before_last_pass = self
                .kept_passes_before_last
                .iter()
                .find(|before_last_pass| before_last_pass.track_index == keyframe.track_index);
            before_last_pass
                .map(|before_last_pass| Gpu::read_buffer::<[u16; 4]>(&before_last_pass.light_buffer, point_count))
        };
        if let (Some(earlier_light), Some(later_light)) = (
            light_of_pass_before_last(&picture_mix.earlier_keyframe),
            light_of_pass_before_last(&picture_mix.later_keyframe),
        ) {
            // Where all that is seen is computed this counts for much more: the light of the pass before the last, and
            // what the lamps themselves throw there, which is kept apart and is the later light keyframe's too. Without
            // the one a room under a fading glow was up to 4 levels too bright, without the other one under fading
            // lamps 2.4 too dark.
            let first_value_without_slot = self.loaded_scene.lamps_and_changes.lamp_slot_count * point_count;
            let earlier_direct_light: &[[u16; 4]] = &Gpu::read_buffer(
                &picture_mix.earlier_keyframe.direct_slot_buffer,
                first_value_without_slot + point_count,
            )[first_value_without_slot..];
            let later_direct_light: &[[u16; 4]] = &Gpu::read_buffer(
                &picture_mix.later_keyframe.direct_slot_buffer,
                first_value_without_slot + point_count,
            )[first_value_without_slot..];
            let share_of_earlier = 1.0 - picture_mix.share_of_later;
            for_each_in_parallel(corrected_values, &|point_index, corrected_value| {
                let keyframes_differ = || {
                    earlier_light[point_index] != later_light[point_index]
                        || earlier_direct_light[point_index] != later_direct_light[point_index]
                };
                if is_not_computed(point_index) && keyframes_differ() {
                    let first_pass_light = color_from_halves(corrected_value);
                    let (earlier_light, later_light) = (
                        color_from_halves(&earlier_light[point_index]),
                        color_from_halves(&later_light[point_index]),
                    );
                    let (earlier_direct_light, later_direct_light) = (
                        color_from_halves(&earlier_direct_light[point_index]),
                        color_from_halves(&later_direct_light[point_index]),
                    );
                    for channel in 0..3 {
                        corrected_value[channel] = half_with_sign(
                            first_pass_light[channel]
                                + share_of_earlier
                                    * (earlier_light[channel] - later_light[channel] + earlier_direct_light[channel]
                                        - later_direct_light[channel]),
                        );
                    }
                }
            });
        } else {
            let mixed_light: &[[u16; 4]] = Gpu::read_buffer(&picture_mix.mixed_light_and_slots.0, point_count);
            let later_light: &[[u16; 4]] = Gpu::read_buffer(&picture_mix.later_keyframe.light_buffer, point_count);
            for_each_in_parallel(corrected_values, &|point_index, corrected_value| {
                if mixed_light[point_index] != later_light[point_index] && is_not_computed(point_index) {
                    let (first_pass_light, mixed_light, later_light) = (
                        color_from_halves(corrected_value),
                        color_from_halves(&mixed_light[point_index]),
                        color_from_halves(&later_light[point_index]),
                    );
                    for channel in 0..3 {
                        corrected_value[channel] =
                            half_with_sign(first_pass_light[channel] + mixed_light[channel] - later_light[channel]);
                    }
                }
            });
        }
        corrected_light
    }

    /// Takes the computed points' light from the buffers into the mix.
    fn copy_computed_points_into_mix(&self, picture_mix: &PictureMix) {
        let light_store = self.light_store;
        let point_count = self.shot.shot_plan.point_count;
        let lamp_slot_count = self.loaded_scene.lamps_and_changes.lamp_slot_count;
        let copy_computed_points = |mixed_values: &GpuBuffer, computed_values: &GpuBuffer, first_value: usize| {
            let computed_values: &[u64] = Gpu::read_buffer(computed_values, first_value + point_count);
            let mixed_values: &mut [u64] =
                bytemuck::cast_slice_mut(Gpu::buffer_bytes_mut(mixed_values, (first_value + point_count) * 8));
            for &point_index in &picture_mix.points_to_compute {
                mixed_values[first_value + point_index as usize] = computed_values[first_value + point_index as usize];
            }
        };
        copy_computed_points(
            &picture_mix.mixed_light_and_slots.0,
            &light_store.pass_buffers[light_store.pass_count - 1],
            0,
        );
        if self.lamps_share_one_strength() {
            let slot_values: &[[u16; 4]] = Gpu::read_buffer(
                &light_store.bounced_slot_buffer,
                point_count * light_store.saved_slot_count,
            );
            let slot_sums: &mut [[u16; 4]] = bytemuck::cast_slice_mut(Gpu::buffer_bytes_mut(
                &picture_mix.mixed_light_and_slots.1,
                point_count * 8,
            ));
            for &point_index in &picture_mix.points_to_compute {
                let mut color_sum = [0f32; 3];
                for lamp_slot in 0..light_store.saved_slot_count {
                    let color = color_from_halves(&slot_values[lamp_slot * point_count + point_index as usize]);
                    (0..3).for_each(|channel| color_sum[channel] += color[channel]);
                }
                slot_sums[point_index as usize] = [
                    half_from_float(color_sum[0]),
                    half_from_float(color_sum[1]),
                    half_from_float(color_sum[2]),
                    0,
                ];
            }
        } else {
            (0..lamp_slot_count).for_each(|lamp_slot| {
                copy_computed_points(
                    &picture_mix.mixed_light_and_slots.1,
                    &light_store.bounced_slot_buffer,
                    lamp_slot * point_count,
                )
            });
        }
        if lamp_slot_count == 0 {
            copy_computed_points(&light_store.lamp_buffer, &light_store.direct_slot_buffer, 0);
        } else if !picture_mix.scene_state.materials_and_lights.lamp_records.is_empty() {
            // the lamps' own sum, their slots times this frame's strengths, and which are blocked
            let direct_slot_values: &[[u16; 4]] =
                Gpu::read_buffer(&light_store.direct_slot_buffer, point_count * (lamp_slot_count + 1));
            let lamp_light: &mut [[u16; 4]] =
                bytemuck::cast_slice_mut(Gpu::buffer_bytes_mut(&light_store.lamp_buffer, point_count * 8));
            let slot_strengths = &picture_mix.scene_state.materials_and_lights.slot_strengths;
            for &point_index in &picture_mix.points_to_compute {
                let point_index = point_index as usize;
                let light_without_slot = &direct_slot_values[lamp_slot_count * point_count + point_index];
                let mut color_sum = color_from_halves(light_without_slot);
                for lamp_slot in 0..lamp_slot_count {
                    let color = color_from_halves(&direct_slot_values[lamp_slot * point_count + point_index]);
                    (0..3)
                        .for_each(|channel| color_sum[channel] += slot_strengths[lamp_slot][channel] * color[channel]);
                }
                lamp_light[point_index] = [
                    half_from_float(color_sum[0]),
                    half_from_float(color_sum[1]),
                    half_from_float(color_sum[2]),
                    light_without_slot[3],
                ];
            }
        }
    }
}
