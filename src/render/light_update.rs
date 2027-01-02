//! Brings the stored light from picture to picture. The base frame's light is computed once (light_base.rs). For each
//! light keyframe only what differs from the base frame is computed again (light_step.rs, light_local.rs), and where
//! changed emitters stand for several light keyframes, its light is kept as a second base (light_emitters.rs). A
//! picture between two light keyframes mixes their light (light_mix.rs).
use super::*;
use std::collections::HashMap;
use std::rc::Rc;

/// A picture's light, as its shaders read it.
pub(super) struct PictureLight {
    pub(super) light_buffer: GpuBuffer,
    /// the points of things that grow: computed for this picture alone and given back since
    pub(super) points_of_picture_alone: Vec<std::ops::Range<usize>>,
    /// --move-mix computed what is seen for this very picture
    pub(super) has_own_light_where_seen: bool,
    pub(super) gpu_ms: f64,
    /// for the log: what was done
    pub(super) log_note: String,
}

/// The light at the sample groups' samples: per pass, and per lamp slot, one value for each group.
#[derive(Clone)]
pub(super) struct SampleLight {
    pub(super) values_by_pass: Vec<Vec<[u16; 4]>>,
    pub(super) values_by_slot: Vec<Vec<[u16; 4]>>,
}

/// The light at some points as it was before they were computed again.
pub(super) struct SavedPoints {
    pub(super) point_buffer: GpuBuffer,
    pub(super) point_count: usize,
    pub(super) saved_values: Vec<GpuBuffer>,
}

/// What `needed_passes` said of some points before they were needed for more.
pub(super) struct FormerNeed {
    pub(super) first_point: usize,
    pub(super) needed_passes: Vec<u8>,
}

/// A light keyframe's finished light.
#[derive(Clone)]
pub(super) struct KeptLightKeyframe {
    pub(super) track_index: usize,
    pub(super) light_buffer: GpuBuffer,
    pub(super) slot_buffer: GpuBuffer,
    /// the lamps' direct light
    pub(super) direct_slot_buffer: GpuBuffer,
}

/// Light keyframes' light as the pass before the last left it.
pub(super) struct KeptPassBeforeLast {
    pub(super) track_index: usize,
    pub(super) light_buffer: GpuBuffer,
}

pub(super) struct LightUpdater<'a> {
    pub(super) options: &'a Options,
    pub(super) loaded_scene: &'a LoadedScene,
    pub(super) shot: &'a ShotScene<'a>,
    pub(super) light_store: &'a LightStore<'a>,
    pub(super) motion_meter: &'a MotionMeter<'a>,
    pub(super) light_plan: &'a LightPlan,
    pub(super) picture_order: &'a PictureOrder,

    // ---- the base frame
    /// of the base frame's light; none until it is computed
    pub(super) base_light_hash: Option<u64>,
    /// instance -> its points in the base frame, where it ever shows another mesh
    pub(super) base_frame_points: HashMap<usize, Vec<[u32; 4]>>,
    pub(super) sample_groups: Vec<SampleGroup>,
    /// the light at the samples in the base frame, or at the second base while there is one
    pub(super) base_sample_light: SampleLight,
    /// a change of light smaller than this is never seen
    pub(super) visible_light_floor: f32,
    /// so far apart, as a part of the smaller one, two values count as changed
    pub(super) visible_light_share: f32,
    /// so far apart two light keyframes' values may be for a mix
    pub(super) mixable_light_share: f32,

    // ---- what lies in the light buffers now
    pub(super) light_keyframe_in_buffers: Option<usize>,
    /// of that light keyframe; empty for the base frame's own light
    pub(super) light_signature_in_buffers: Option<Vec<u8>>,
    /// what has to be put back to get to the base frame's light (or the second base's) again
    pub(super) saved_points: Vec<SavedPoints>,
    pub(super) former_needed_passes: Vec<FormerNeed>,
    /// points that nothing looks up took the light of others; with the next local update they get the base frame's
    /// back
    pub(super) has_filled_gaps: bool,
    /// per instance: the mesh that its points lie on
    pub(super) placed_meshes: Vec<usize>,
    /// per instance: no camera was asked yet what it sees of it
    pub(super) was_never_looked_at: Vec<bool>,
    pub(super) second_base: Option<SecondBase>,
    /// the lamp slots' strengths with which `combined_buffer` was last added up
    pub(super) combined_slot_strengths: Option<[[f32; 4]; LAMP_SLOT_LIMIT]>,

    // ---- of the whole shot
    pub(super) states_per_emitters: Option<StatesPerEmitters>,
    /// the last geometry that the light was asked about, and what it reaches
    pub(super) last_geometry_change: Option<(Vec<u8>, Rc<LightChange>)>,

    // ---- to mix from
    pub(super) kept_light_keyframes: Vec<KeptLightKeyframe>,
    pub(super) kept_passes_before_last: Vec<KeptPassBeforeLast>,
    pub(super) keeps_pass_before_last: bool,
    /// the mixed light and the mixed light of the lamp slots
    pub(super) mixed_light_and_slots: Option<(GpuBuffer, GpuBuffer)>,
    pub(super) disagreement: Option<Disagreement>,

    // ---- of this picture
    pub(super) gpu_ms: f64,
    pub(super) log_note: String,
}

impl<'a> LightUpdater<'a> {
    pub(super) fn new(
        light_store: &'a LightStore<'a>,
        motion_meter: &'a MotionMeter<'a>,
        light_plan: &'a LightPlan,
        picture_order: &'a PictureOrder,
    ) -> LightUpdater<'a> {
        let (options, shot) = (light_store.options, light_store.shot);
        let sample_groups = shot.shot_plan.base_frame_sample_groups.clone();
        let no_light_at_samples = vec![[0u16; 4]; sample_groups.len()];
        LightUpdater {
            options,
            loaded_scene: light_store.loaded_scene,
            shot,
            light_store,
            motion_meter,
            light_plan,
            picture_order,
            base_light_hash: None,
            base_frame_points: HashMap::new(),
            base_sample_light: SampleLight {
                values_by_pass: vec![no_light_at_samples.clone(); light_store.pass_count],
                values_by_slot: vec![no_light_at_samples; light_store.saved_slot_count],
            },
            sample_groups,
            visible_light_floor: 0.0,
            visible_light_share: number_from_environment("REEVEE_TOUCH_REL", VISIBLE_SHARE_OF_LIGHT),
            mixable_light_share: if light_store.ray_halvings_of_unseen_points != 0 {
                number_from_environment("REEVEE_APART", 0.08)
            } else {
                0.08
            },
            light_keyframe_in_buffers: None,
            light_signature_in_buffers: None,
            saved_points: Vec::new(),
            former_needed_passes: Vec::new(),
            has_filled_gaps: false,
            placed_meshes: shot.shot_plan.shot_objects.base_frame_meshes.clone(),
            was_never_looked_at: shot.shot_plan.shot_objects.hidden_at_base_frame.clone(),
            second_base: None,
            combined_slot_strengths: None,
            states_per_emitters: None,
            last_geometry_change: None,
            kept_light_keyframes: Vec::new(),
            kept_passes_before_last: Vec::new(),
            keeps_pass_before_last: options.largest_mixed_picture_share > 0.0
                && light_store.pass_count > 1
                && light_plan
                    .light_keyframes_of_frame
                    .values()
                    .any(|keyframe_pair| keyframe_pair.share_of_later.is_some()),
            mixed_light_and_slots: None,
            disagreement: None,
            gpu_ms: 0.0,
            log_note: String::new(),
        }
    }

    /// `order_index`: the picture's place in the order of rendering.
    pub(super) fn light_for_picture(
        &mut self,
        scene_state: &SceneState,
        scene_state_on_gpu: &SceneStateOnGpu,
        order_index: usize,
    ) -> Result<PictureLight, String> {
        (self.gpu_ms, self.log_note) = (0.0, String::new());
        let LightKeyframePair {
            earlier_track,
            later_track,
            share_of_later,
        } = self.light_plan.light_keyframes_of_frame[&self.frame_number_of(scene_state.track_index)];
        let is_mixed = earlier_track != later_track;
        // (a frame whose two light keyframes are one has that scene state's light: its own)
        let keyframe_tracks = if is_mixed {
            vec![earlier_track, later_track]
        } else {
            vec![scene_state.track_index]
        };
        for keyframe_track in keyframe_tracks {
            let is_ready = self
                .kept_light_keyframes
                .iter()
                .any(|kept_keyframe| kept_keyframe.track_index == keyframe_track)
                && (keyframe_track == earlier_track || self.light_keyframe_in_buffers == Some(keyframe_track));
            if !(is_mixed && is_ready) {
                self.compute_light_keyframe(keyframe_track, scene_state, scene_state_on_gpu)?;
                // (--tween: also a light keyframe that is a picture of its own; the frames mixed from it come later)
                let is_mixed_later = self.options.tween_group > 1
                    && self
                        .picture_order
                        .last_use_of_light_keyframe
                        .contains_key(&keyframe_track);
                if (is_mixed || is_mixed_later)
                    && !self
                        .kept_light_keyframes
                        .iter()
                        .any(|kept_keyframe| kept_keyframe.track_index == keyframe_track)
                {
                    self.keep_light_keyframe(keyframe_track, (earlier_track, later_track), order_index);
                }
            }
        }
        let mut mixed_picture = MixedPicture::default();
        if is_mixed {
            mixed_picture = self.mix_light_keyframes(
                scene_state,
                scene_state_on_gpu,
                LightKeyframePair {
                    earlier_track,
                    later_track,
                    share_of_later,
                },
            )?;
        } else if !scene_state.materials_and_lights.lamp_records.is_empty() {
            let direct_slot_buffer = &self.light_store.direct_slot_buffer;
            let command = self.loaded_scene.gpu.queue.commandBuffer().unwrap();
            self.light_store.add_up_lamps(
                &command,
                direct_slot_buffer,
                direct_slot_buffer,
                0.0,
                &scene_state.materials_and_lights.slot_strengths,
            );
            crate::profiler::send_to_gpu(&command, "compute");
        }
        let light_buffer = self.combine_light_with_slots(scene_state, is_mixed);
        if self.options.prints_timing && !self.log_note.is_empty() {
            self.gpu_ms += crate::profiler::wait_for_sent_ms();
            let light_hash = hash_of_stored_light(&light_buffer, self.shot.shot_plan.point_count);
            self.log_note.push_str(&format!(" [cache hash {light_hash:016x}]"));
        }
        Ok(PictureLight {
            light_buffer,
            points_of_picture_alone: mixed_picture.points_of_picture_alone,
            has_own_light_where_seen: mixed_picture.has_own_light_where_seen,
            gpu_ms: self.gpu_ms,
            log_note: self.log_note.clone(),
        })
    }

    pub(super) fn frame_number_of(&self, track_index: usize) -> i32 {
        self.loaded_scene.scene.tracks[track_index].frame_number
    }

    pub(super) fn lamps_share_one_strength(&self) -> bool {
        self.loaded_scene.lamps_and_changes.lamp_group_brightest_track.is_some()
    }

    /// Points that nothing looks up are not computed, they take the light of others.
    pub(super) fn leaves_unneeded_points_out(&self) -> bool {
        self.light_store.ray_halvings_of_unseen_points != 0
            && !self.options.has_debug_word("no-need")
            && !self.options.recomputes_all_light
    }

    fn compute_light_keyframe(
        &mut self,
        keyframe_track: usize,
        picture_scene_state: &SceneState,
        picture_scene_state_on_gpu: &SceneStateOnGpu,
    ) -> Result<(), String> {
        let keyframe_scene_state;
        let (scene_state, scene_state_on_gpu) = if keyframe_track == picture_scene_state.track_index {
            (picture_scene_state, picture_scene_state_on_gpu)
        } else {
            let scene_state = self.shot.scene_state_at(keyframe_track)?;
            keyframe_scene_state = (self.shot.put_on_gpu(scene_state.view()), scene_state);
            (&keyframe_scene_state.1, &keyframe_scene_state.0)
        };
        crate::profiler::start_phase("light update, CPU");
        if self.base_light_hash.is_none() {
            self.compute_base_light()?;
            crate::profiler::set_frame(self.frame_number_of(picture_scene_state.track_index));
            crate::profiler::start_phase("light update, CPU");
            self.light_signature_in_buffers = Some(Vec::new());
            self.combined_slot_strengths = None;
            self.give_back_unused_light_memory();
            self.loaded_scene.log_memory("light");
        }
        self.bring_light_to_scene_state(scene_state, scene_state_on_gpu)?;
        self.light_keyframe_in_buffers = Some(keyframe_track);
        Ok(())
    }

    /// Where the light is the same in the whole shot, only its last pass is asked from here on: the memory of the
    /// others goes back before the buffers of the picture's size are made. (Metal's `MTLPurgeableState::Empty`: the
    /// buffers stay, their contents and their memory do not.)
    fn give_back_unused_light_memory(&mut self) {
        if self.light_plan.light_changes || self.options.recomputes_all_light || self.options.reference_pixels.is_some()
        {
            return;
        }
        crate::profiler::wait_for_sent_ms();
        let light_store = self.light_store;
        light_store.light_sources_of_gaps.borrow_mut().take();
        let unused_buffers = || {
            light_store.pass_buffers[..light_store.pass_count - 1].iter().chain([
                &light_store.sun_and_lamp_buffer,
                &self.shot.shot_plan.point_buffer,
                &light_store.seen_marks_buffer,
            ])
        };
        for buffer in unused_buffers() {
            MTLResource::setPurgeableState(&**buffer, MTLPurgeableState::Empty);
        }
        // The driver keeps what the GPU has just used for about a second more, longer than it takes to reach the first
        // picture. A residency set that ends asks for it sooner (measured in a scene with 20 million points: 900 MB
        // back within half a second)
        self.loaded_scene.gpu.end_residency(unused_buffers());
    }

    /// Keeps the light in the buffers, in the place of a light keyframe that is no longer needed.
    fn keep_light_keyframe(
        &mut self,
        keyframe_track: usize,
        (earlier_track, later_track): (usize, usize),
        order_index: usize,
    ) {
        let (light_store, gpu) = (self.light_store, &self.loaded_scene.gpu);
        let point_count = self.shot.shot_plan.point_count;
        let lamp_slot_count = self.loaded_scene.lamps_and_changes.lamp_slot_count;
        let is_no_longer_needed = |kept_keyframe: &KeptLightKeyframe| {
            let is_used_later = || {
                self.picture_order
                    .last_use_of_light_keyframe
                    .get(&kept_keyframe.track_index)
                    .is_some_and(|&last_order_index| last_order_index >= order_index)
            };
            kept_keyframe.track_index != earlier_track
                && kept_keyframe.track_index != later_track
                && (self.options.tween_group < 2 || self.kept_light_keyframes.len() > 4 || !is_used_later())
        };
        let kept_keyframe = match self.kept_light_keyframes.iter().position(is_no_longer_needed) {
            Some(unneeded_index) => KeptLightKeyframe {
                track_index: keyframe_track,
                ..self.kept_light_keyframes.swap_remove(unneeded_index)
            },
            None => KeptLightKeyframe {
                track_index: keyframe_track,
                light_buffer: gpu.new_shared_buffer(point_count * 8),
                slot_buffer: self.new_buffer_for_mixed_slots(),
                direct_slot_buffer: gpu.new_shared_buffer(point_count * 8 * (lamp_slot_count + 1)),
            },
        };
        copy_stored_light(
            &kept_keyframe.light_buffer,
            &light_store.pass_buffers[light_store.pass_count - 1],
            point_count,
        );
        copy_stored_light(
            &kept_keyframe.direct_slot_buffer,
            &light_store.direct_slot_buffer,
            point_count * (lamp_slot_count + 1),
        );
        if self.lamps_share_one_strength() {
            self.add_up_slots_of_lamp_group(&kept_keyframe.slot_buffer);
        } else if lamp_slot_count > 0 {
            copy_stored_light(
                &kept_keyframe.slot_buffer,
                &light_store.bounced_slot_buffer,
                point_count * lamp_slot_count,
            );
        }
        self.kept_light_keyframes.push(kept_keyframe);
        if self.keeps_pass_before_last {
            let is_no_longer_needed = |pass_before_last: &KeptPassBeforeLast| {
                !self
                    .kept_light_keyframes
                    .iter()
                    .any(|kept_keyframe| kept_keyframe.track_index == pass_before_last.track_index)
            };
            let light_buffer = match self.kept_passes_before_last.iter().position(is_no_longer_needed) {
                Some(unneeded_index) => self.kept_passes_before_last.swap_remove(unneeded_index).light_buffer,
                None => gpu.new_shared_buffer(point_count * 8),
            };
            copy_stored_light(
                &light_buffer,
                &light_store.pass_buffers[light_store.pass_count - 2],
                point_count,
            );
            self.kept_passes_before_last.push(KeptPassBeforeLast {
                track_index: keyframe_track,
                light_buffer,
            });
        }
        self.disagreement = None;
    }

    pub(super) fn new_buffer_for_mixed_slots(&self) -> GpuBuffer {
        self.loaded_scene
            .gpu
            .new_shared_buffer(if self.loaded_scene.lamps_and_changes.lamp_slot_count > 0 {
                self.shot.shot_plan.point_count * 8 * self.light_store.mixed_slot_count
            } else {
                16
            })
    }

    /// The bounces' parts of lamps with one common factor, as one sum.
    fn add_up_slots_of_lamp_group(&mut self, sum_buffer: &GpuBuffer) {
        use objc2_metal::{MTLBlitCommandEncoder, MTLCommandEncoder};
        let gpu = &self.loaded_scene.gpu;
        let point_count = self.shot.shot_plan.point_count;
        let command = gpu.queue.commandBuffer().unwrap();
        let fill_encoder = command.blitCommandEncoder().unwrap();
        fill_encoder.fillBuffer_range_value(sum_buffer, objc2_foundation::NSRange::new(0, point_count * 8), 0);
        fill_encoder.endEncoding();
        let frame_record = FrameRecord {
            point_count: point_count as u32,
            lamp_slot_count: self.light_store.saved_slot_count as u32,
            ..Default::default()
        };
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &self.shot.ray_structures.mesh_and_still_group_structures[0],
            lower_structures: &[],
            material_textures: &[],
            buffers: vec![
                (12, sum_buffer),
                (18, sum_buffer),
                (24, &self.light_store.bounced_slot_buffer),
            ],
            small_records: vec![
                (13, bytemuck::bytes_of(&frame_record)),
                (25, bytemuck::cast_slice(&[[1f32; 4]; LAMP_SLOT_LIMIT])),
            ],
            slot_textures: vec![],
        };
        gpu::encode_over_grid_without_rays(
            &command,
            &gpu.light_kernels.add_scaled_slots,
            &kernel_arguments,
            gpu::threads_in_row(point_count),
            gpu::threads_in_row(256),
        );
        crate::profiler::run_and_wait(&command, "compute");
        self.gpu_ms += gpu::gpu_ms(&command);
    }

    /// The light without slots plus that of each lamp slot times its strength in this frame. Out: the buffer that holds
    /// the picture's light.
    fn combine_light_with_slots(&mut self, scene_state: &SceneState, is_mixed: bool) -> GpuBuffer {
        let (light_store, gpu) = (self.light_store, &self.loaded_scene.gpu);
        let (light_without_slots, slot_buffer) = match &self.mixed_light_and_slots {
            Some(mixed_buffers) if is_mixed => mixed_buffers.clone(),
            _ => (
                light_store.pass_buffers[light_store.pass_count - 1].clone(),
                light_store.bounced_slot_buffer.clone(),
            ),
        };
        if self.loaded_scene.lamps_and_changes.lamp_slot_count == 0 {
            return light_without_slots;
        }
        let slot_strengths = scene_state.materials_and_lights.slot_strengths;
        if self.combined_slot_strengths != Some(slot_strengths) {
            let point_count = self.shot.shot_plan.point_count;
            let lamp_slot_count = if is_mixed {
                light_store.mixed_slot_count
            } else {
                light_store.saved_slot_count
            };
            let frame_record = FrameRecord {
                point_count: point_count as u32,
                lamp_slot_count: lamp_slot_count as u32,
                ..Default::default()
            };
            let command = gpu.queue.commandBuffer().unwrap();
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &self.shot.ray_structures.mesh_and_still_group_structures[0],
                lower_structures: &[],
                material_textures: &[],
                buffers: vec![
                    (12, &light_without_slots),
                    (18, &light_store.combined_buffer),
                    (24, &slot_buffer),
                ],
                small_records: vec![
                    (13, bytemuck::bytes_of(&frame_record)),
                    (25, bytemuck::cast_slice(&slot_strengths)),
                ],
                slot_textures: vec![],
            };
            gpu::encode_over_grid(
                &command,
                &gpu.light_kernels.add_scaled_slots,
                &kernel_arguments,
                gpu::threads_in_row(point_count),
                gpu::threads_in_row(256),
            );
            crate::profiler::send_to_gpu(&command, "compute");
            self.log_note.push_str(" (slots combined)");
            self.combined_slot_strengths = Some(slot_strengths);
        }
        light_store.combined_buffer.clone()
    }
}

impl LightStore<'_> {
    /// The direct light of a frame's lamps at every point (`lamp_buffer`): each slot times its strength, mixed from two
    /// light keyframes. Only encoded.
    pub(super) fn add_up_lamps(
        &self,
        command: &gpu::CommandBuffer,
        earlier_direct_slots: &GpuBuffer,
        later_direct_slots: &GpuBuffer,
        share_of_later: f32,
        slot_strengths: &[[f32; 4]; LAMP_SLOT_LIMIT],
    ) {
        let point_count = self.shot.shot_plan.point_count;
        let frame_record = FrameRecord {
            point_count: point_count as u32,
            lamp_slot_count: self.loaded_scene.lamps_and_changes.lamp_slot_count as u32,
            ..Default::default()
        };
        let point_range = [0, point_count as u32];
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &self.shot.ray_structures.mesh_and_still_group_structures[0],
            lower_structures: &[],
            material_textures: &[],
            buffers: vec![
                (12, earlier_direct_slots),
                (11, later_direct_slots),
                (18, &self.lamp_buffer),
            ],
            small_records: vec![
                (13, bytemuck::bytes_of(&frame_record)),
                (14, bytemuck::bytes_of(&share_of_later)),
                (25, bytemuck::cast_slice(slot_strengths)),
                (19, bytemuck::cast_slice(&point_range)),
            ],
            slot_textures: vec![],
        };
        let grid_size = gpu::threads_in_row(point_count);
        gpu::encode_over_grid_without_rays(
            command,
            &self.loaded_scene.gpu.light_kernels.sum_lamps,
            &kernel_arguments,
            grid_size,
            gpu::threads_in_row(256),
        );
    }

    /// Writes what the passes read of a scene state: its materials, their graphs' parameters and its lamps.
    pub(super) fn write_materials_and_lamps(&self, materials_and_lights: &MaterialsAndLights) {
        Gpu::write_buffer(&self.light_material_buffer, &materials_and_lights.materials_for_light);
        Gpu::write_buffer(
            &self.loaded_scene.light_parameter_buffer,
            &materials_and_lights.graph_parameters_for_light,
        );
        self.write_lamps(materials_and_lights);
    }

    pub(super) fn write_lamps(&self, materials_and_lights: &MaterialsAndLights) {
        if !materials_and_lights.lamp_records_for_light.is_empty() {
            Gpu::write_buffer(
                &self.light_source_buffer.borrow(),
                &materials_and_lights.lamp_records_for_light,
            );
        }
    }
}

impl SampleLight {
    pub(super) fn read_at_samples(light_store: &LightStore, sample_groups: &[SampleGroup]) -> SampleLight {
        let point_count = light_store.shot.shot_plan.point_count;
        let values_at_samples = |light_values: &[[u16; 4]]| {
            sample_groups
                .iter()
                .map(|sample_group| light_values[sample_group.sample_point as usize])
                .collect()
        };
        let pass_buffers = light_store.pass_buffers.iter();
        let slot_values: &[[u16; 4]] = Gpu::read_buffer(
            &light_store.bounced_slot_buffer,
            point_count * light_store.saved_slot_count,
        );
        SampleLight {
            values_by_pass: pass_buffers
                .map(|pass_buffer| values_at_samples(Gpu::read_buffer(pass_buffer, point_count)))
                .collect(),
            values_by_slot: (0..light_store.saved_slot_count)
                .map(|lamp_slot| values_at_samples(&slot_values[lamp_slot * point_count..][..point_count]))
                .collect(),
        }
    }
}

impl SavedPoints {
    pub(super) fn save_points(light_store: &LightStore, point_indices: &[u32]) -> SavedPoints {
        let point_buffer = light_store.loaded_scene.gpu.new_buffer_with(point_indices);
        let saved_values = light_store.new_buffers_for_saved_points(point_indices.len());
        light_store.save_or_restore_points(&point_buffer, point_indices.len(), &saved_values, false);
        SavedPoints {
            point_buffer,
            point_count: point_indices.len(),
            saved_values,
        }
    }

    pub(super) fn restore_points(&self, light_store: &LightStore) {
        light_store.save_or_restore_points(&self.point_buffer, self.point_count, &self.saved_values, true);
    }
}
