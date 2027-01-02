//! For which frames the stored light is computed ("light keyframes"), and from which two of them each other frame's is
//! mixed.
//!
//! While something changes from frame to frame (a fade, a window gliding in, a flowing streak), the light from around
//! changes slowly: it is computed at light keyframes, at most --cache-every frames apart, and mixed in between. Both
//! ends of every change are light keyframes, so is every frame beside a step (an object that comes, goes or grows, a
//! change of sun or lamps). Taken from tracks.json alone, so a frame renders the same in any run.
use super::*;
use std::collections::HashMap;

/// The two light keyframes that a frame's light is mixed from, as entries of `scene.tracks`; one and the same: no mix.
#[derive(Clone, Copy)]
pub(super) struct LightKeyframePair {
    pub(super) earlier_track: usize,
    pub(super) later_track: usize,
    /// how far from the earlier to the later, where that is known from the lamps' strengths
    pub(super) share_of_later: Option<f32>,
}

#[derive(Default)]
pub(super) struct LightPlan {
    /// by frame number
    pub(super) light_keyframes_of_frame: HashMap<i32, LightKeyframePair>,
    /// by entry of `scene.tracks`: which light it has, counted up at every change
    pub(super) light_change_count_at_track: HashMap<usize, usize>,
    /// some emitter of the shot changes: its light is computed as a whole again and again
    pub(super) emission_changes: bool,
    /// some frame of the shot has another light than the base frame
    pub(super) light_changes: bool,
}

/// What of a frame decides how its light is made.
#[derive(Clone)]
struct LightFingerprint {
    /// of all that its stored light depends on
    light_hash: u64,
    /// sun and lamps, where they differ from the base frame's: a change of them cannot be mixed
    changed_sun_and_lamp_bytes: Vec<u8>,
    /// per instance its grid of points + 1; 0: hidden
    shown_point_grids: Vec<u32>,
    /// the hash without the strengths of those lamps and materials that change in nothing else
    light_hash_without_strengths: u64,
    changing_strengths: Vec<f32>,
}

/// All frames in the order of the film, and the rules by which their light is planned.
struct KeyframePlanner<'a> {
    options: &'a Options,
    loaded_scene: &'a LoadedScene,
    light_store: &'a LightStore<'a>,
    motion_meter: &'a MotionMeter<'a>,
    /// entries of `scene.tracks`
    track_indices: Vec<usize>,
    fingerprints: Vec<LightFingerprint>,
    /// each strength's greatest over the shot
    greatest_strengths: Vec<f32>,
}

impl LightPlan {
    pub(super) fn new(
        options: &Options,
        loaded_scene: &LoadedScene,
        light_store: &LightStore,
        motion_meter: &MotionMeter,
    ) -> Result<LightPlan, String> {
        let mut light_plan = LightPlan::default();
        if !light_store.is_in_use() {
            return Ok(light_plan);
        }
        let mut track_indices: Vec<usize> = (0..loaded_scene.scene.tracks.len()).collect();
        track_indices.sort_by_key(|&track_index| loaded_scene.scene.tracks[track_index].frame_number);
        let fingerprints =
            light_plan.fingerprint_frame_lights(loaded_scene, light_store, motion_meter, &track_indices)?;
        if options.recomputes_all_light {
            eprintln!(
                "note: --cache-full computes all light anew in every picture whose light changes: --cache-every, \
                 --local-mix, --grow-max and --lamp-mix save nothing beside it"
            );
        }
        let greatest_strengths = (0..fingerprints[0].changing_strengths.len())
            .map(|strength_index| {
                fingerprints
                    .iter()
                    .map(|fingerprint| fingerprint.changing_strengths[strength_index])
                    .fold(1e-12, f32::max)
            })
            .collect();
        let keyframe_planner = KeyframePlanner {
            options,
            loaded_scene,
            light_store,
            motion_meter,
            track_indices,
            fingerprints,
            greatest_strengths,
        };
        let pairs_by_strength = keyframe_planner.pair_frames_by_strength();
        let is_light_keyframe = keyframe_planner.choose_light_keyframes()?;
        light_plan.assign_light_keyframes(&keyframe_planner, &pairs_by_strength, &is_light_keyframe);
        keyframe_planner.print_light_plan(&pairs_by_strength, &is_light_keyframe);
        Ok(light_plan)
    }

    fn fingerprint_frame_lights(
        &mut self,
        loaded_scene: &LoadedScene,
        light_store: &LightStore,
        motion_meter: &MotionMeter,
        track_indices: &[usize],
    ) -> Result<Vec<LightFingerprint>, String> {
        let shot = light_store.shot;
        let has_no_changes = |track_index: usize| {
            let track = &loaded_scene.scene.tracks[track_index];
            track.objects.is_empty() && track.materials.is_empty() && track.lights.is_empty()
        };
        let mut fingerprints: Vec<LightFingerprint> = Vec::new();
        for (frame_index, &track_index) in track_indices.iter().enumerate() {
            if frame_index > 0 && has_no_changes(track_index) && has_no_changes(track_indices[frame_index - 1]) {
                fingerprints.push(fingerprints[frame_index - 1].clone());
                continue;
            }
            let mut scene_state = shot.scene_state_at(track_index)?;
            let mut scene_difference = light_store.difference_from_base_frame(scene_state.view());
            self.light_changes |= !scene_difference.light_signature.is_empty();
            self.emission_changes = self.emission_changes
                || motion_meter
                    .emission_differs(&shot.base_frame_materials_and_lights, &scene_state.materials_and_lights);
            let light_hash = hash_of_bytes(&scene_difference.light_signature);
            let changing_strengths = changing_strengths_of(loaded_scene, &scene_state.materials_and_lights);
            if !changing_strengths.is_empty() {
                clear_changing_strengths(loaded_scene, &mut scene_state.materials_and_lights);
                scene_difference = light_store.difference_from_base_frame(scene_state.view());
            }
            let changed_sun_and_lamp_bytes = if scene_difference.all_light_changes {
                let sun_vectors = [
                    scene_state.materials_and_lights.sun.irradiance,
                    scene_state.materials_and_lights.sun.direction,
                ];
                let sun_bytes: &[u8] = bytemuck::cast_slice(&sun_vectors);
                [
                    sun_bytes,
                    bytemuck::cast_slice(&scene_state.materials_and_lights.lamp_records_for_light),
                ]
                .concat()
            } else {
                vec![]
            };
            let placed_instances = scene_state
                .instances
                .placed_structure_of_instance
                .iter()
                .zip(&scene_state.instances.instance_records);
            let grid_owner_of = |instance_record: &InstanceRecord| {
                shot.shot_plan.shot_objects.grid_owner_of_mesh[instance_record.mesh_index as usize] as u32
            };
            fingerprints.push(LightFingerprint {
                light_hash,
                changed_sun_and_lamp_bytes,
                shown_point_grids: placed_instances
                    .map(|(placed_structure, instance_record)| {
                        if placed_structure.ray_mask != 0 {
                            grid_owner_of(instance_record) + 1
                        } else {
                            0
                        }
                    })
                    .collect(),
                light_hash_without_strengths: hash_of_bytes(&scene_difference.light_signature),
                changing_strengths,
            });
        }
        Ok(fingerprints)
    }

    fn assign_light_keyframes(
        &mut self,
        keyframe_planner: &KeyframePlanner,
        pairs_by_strength: &[Option<LightKeyframePair>],
        is_light_keyframe: &[bool],
    ) {
        let track_indices = &keyframe_planner.track_indices;
        let mut earlier_frame = 0;
        let mut light_change_count = 0;
        for frame_index in 0..track_indices.len() {
            if is_light_keyframe[frame_index] {
                earlier_frame = frame_index;
            }
            let later_frame = (frame_index..track_indices.len())
                .find(|&later_frame| is_light_keyframe[later_frame])
                .unwrap();
            let strengths_change = keyframe_planner.fingerprints[earlier_frame].changing_strengths
                != keyframe_planner.fingerprints[later_frame].changing_strengths;
            let keyframe_pair = pairs_by_strength[frame_index].unwrap_or(LightKeyframePair {
                earlier_track: earlier_frame,
                later_track: later_frame,
                share_of_later: strengths_change.then(|| {
                    keyframe_planner
                        .share_and_error_between(earlier_frame, frame_index, later_frame)
                        .0
                }),
            });
            self.light_keyframes_of_frame.insert(
                keyframe_planner.loaded_scene.scene.tracks[track_indices[frame_index]].frame_number,
                LightKeyframePair {
                    earlier_track: track_indices[keyframe_pair.earlier_track],
                    later_track: track_indices[keyframe_pair.later_track],
                    ..keyframe_pair
                },
            );
            if frame_index > 0 && !keyframe_planner.has_same_light_as_next(frame_index - 1) {
                light_change_count += 1;
            }
            self.light_change_count_at_track
                .insert(track_indices[frame_index], light_change_count);
        }
    }
}

fn hash_of_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(bytes.len() as u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3).rotate_left(23)
    })
}

/// Where in the list of lamps those stand that only dim. With slots of their own they need no light keyframes.
fn lamps_changing_strength_only(loaded_scene: &LoadedScene) -> Vec<usize> {
    let lamps_and_changes = &loaded_scene.lamps_and_changes;
    if lamps_and_changes.lamp_slot_count > 0 {
        return vec![];
    }
    let lamp_index_of = |light_index: &usize| {
        lamps_and_changes
            .lamps_that_can_shine
            .iter()
            .position(|lamp_index| lamp_index == light_index)
    };
    lamps_and_changes
        .lights_changing_strength_only
        .iter()
        .filter_map(lamp_index_of)
        .collect()
}

/// How strongly the lamps and materials shine that change in nothing else.
fn changing_strengths_of(loaded_scene: &LoadedScene, materials_and_lights: &MaterialsAndLights) -> Vec<f32> {
    let mut changing_strengths = Vec::new();
    for lamp_index in lamps_changing_strength_only(loaded_scene) {
        changing_strengths
            .extend_from_slice(&materials_and_lights.lamp_records_for_light[lamp_index].radiance_and_blend[..3]);
    }
    for &material_index in &loaded_scene.lamps_and_changes.materials_changing_emission_only {
        changing_strengths.extend_from_slice(&materials_and_lights.materials_for_light[material_index].emission[..3]);
    }
    changing_strengths
}

fn clear_changing_strengths(loaded_scene: &LoadedScene, materials_and_lights: &mut MaterialsAndLights) {
    for lamp_index in lamps_changing_strength_only(loaded_scene) {
        let lamp_record = &mut materials_and_lights.lamp_records_for_light[lamp_index];
        (
            lamp_record.radiance_and_blend[0],
            lamp_record.radiance_and_blend[1],
            lamp_record.radiance_and_blend[2],
            lamp_record.slot_area_and_cutoff[3],
        ) = (0.0, 0.0, 0.0, 0.0);
    }
    for &material_index in &loaded_scene.lamps_and_changes.materials_changing_emission_only {
        materials_and_lights.materials_for_light[material_index].emission = [0.0; 4];
        let compiled_graphs = loaded_scene.material_graphs.as_ref();
        if let Some(material_graph) =
            compiled_graphs.and_then(|compiled_graphs| compiled_graphs.materials.get(material_index))
        {
            let first_parameter = material_graph.first_parameter as usize;
            materials_and_lights.graph_parameters_for_light
                [first_parameter..first_parameter + material_graph.parameter_count as usize]
                .fill([0.0; 4]);
        }
    }
}

impl KeyframePlanner<'_> {
    /// (here and below a frame is its number in the order of the film)
    fn track_of_frame(&self, frame_index: usize) -> &crate::scene::FrameTrack {
        &self.loaded_scene.scene.tracks[self.track_indices[frame_index]]
    }

    fn longest_keyframe_gap(&self) -> usize {
        if self.options.recomputes_all_light {
            1
        } else {
            self.options.light_keyframe_interval.max(1)
        }
    }

    fn has_same_light_as_next(&self, frame_index: usize) -> bool {
        self.fingerprints[frame_index].light_hash == self.fingerprints[frame_index + 1].light_hash
    }

    /// Between this frame and the next only the strengths change.
    fn only_strengths_change_after(&self, frame_index: usize) -> bool {
        let (this_light, next_light) = (&self.fingerprints[frame_index], &self.fingerprints[frame_index + 1]);
        this_light.light_hash_without_strengths == next_light.light_hash_without_strengths
            && this_light.changing_strengths != next_light.changing_strengths
    }

    /// Between this frame and the next lies a change that cannot be mixed.
    fn has_unmixable_change_after(&self, frame_index: usize) -> bool {
        self.only_strengths_change_after(frame_index)
            || self.fingerprints[frame_index].changed_sun_and_lamp_bytes
                != self.fingerprints[frame_index + 1].changed_sun_and_lamp_bytes
            || self.has_mesh_swap_after(frame_index)
            || self.track_of_frame(frame_index + 1).frame_number != self.track_of_frame(frame_index).frame_number + 1
    }

    /// An object comes or goes, or shows another mesh once. One that shows another mesh in frame after frame grows
    /// (plaster, foam, tape): the light around it is mixed, and all its own points are computed in every frame (at most
    /// --grow-max of them). With a light keyframe at each such frame its own points, which are others in every frame,
    /// were up to 28 levels off.
    fn has_mesh_swap_after(&self, frame_index: usize) -> bool {
        let growing_is_mixed = number_from_environment("REEVEE_GROW_MIX", 1.0) > 0.0
            && self.light_store.ray_halvings_of_unseen_points != 0;
        let point_limit = if self.options.growing_object_point_limit > 0 {
            self.options.growing_object_point_limit
        } else {
            MOST_POINTS_OF_GROWING_OBJECT
        };
        let point_capacity = &self.light_store.shot.shot_plan.point_layout.point_capacity_of_instance;
        (0..self.fingerprints[frame_index].shown_point_grids.len()).any(|instance_index| {
            let point_grid_at = |frame_index: usize| self.fingerprints[frame_index].shown_point_grids[instance_index];
            let (grid_now, next_grid) = (point_grid_at(frame_index), point_grid_at(frame_index + 1));
            if grid_now == next_grid {
                return false;
            }
            let swaps_before =
                frame_index > 0 && point_grid_at(frame_index - 1) != 0 && point_grid_at(frame_index - 1) != grid_now;
            let swaps_again = frame_index + 2 < self.fingerprints.len()
                && point_grid_at(frame_index + 2) != 0
                && point_grid_at(frame_index + 2) != next_grid;
            let grid_changes_again = swaps_before || swaps_again;
            !growing_is_mixed
                || grid_now == 0
                || next_grid == 0
                || point_capacity[instance_index] > point_limit
                || !grid_changes_again
        })
    }

    /// Each strength as a part of its greatest.
    fn relative_strengths(&self, frame_index: usize) -> Vec<f32> {
        let strengths_and_greatest = self.fingerprints[frame_index]
            .changing_strengths
            .iter()
            .zip(&self.greatest_strengths);
        strengths_and_greatest
            .map(|(strength, greatest_strength)| strength / greatest_strength)
            .collect()
    }

    /// Where between two frames the strengths of a third lie (0 to 1), and how far off the straight way.
    fn share_and_error_between(&self, earlier_frame: usize, frame_index: usize, later_frame: usize) -> (f32, f32) {
        let (earlier_strengths, frame_strengths, later_strengths) = (
            self.relative_strengths(earlier_frame),
            self.relative_strengths(frame_index),
            self.relative_strengths(later_frame),
        );
        let projection: f32 = (0..earlier_strengths.len())
            .map(|strength_index| {
                (frame_strengths[strength_index] - earlier_strengths[strength_index])
                    * (later_strengths[strength_index] - earlier_strengths[strength_index])
            })
            .sum();
        let share_of_later =
            (projection / squared_distance(&earlier_strengths, &later_strengths).max(1e-20)).clamp(0.0, 1.0);
        let largest_error = (0..earlier_strengths.len())
            .map(|strength_index| {
                (earlier_strengths[strength_index]
                    + share_of_later * (later_strengths[strength_index] - earlier_strengths[strength_index])
                    - frame_strengths[strength_index])
                    .abs()
            })
            .fold(0.0, f32::max);
        (share_of_later, largest_error)
    }

    /// Of frames that differ in the strengths alone as many as possible are mixed from two of them, wherever these
    /// stand.
    fn pair_frames_by_strength(&self) -> Vec<Option<LightKeyframePair>> {
        let frame_count = self.fingerprints.len();
        let mut pairs_by_strength: Vec<Option<LightKeyframePair>> = vec![None; frame_count];
        let mut first_frame = 0;
        while first_frame < frame_count {
            let mut last_frame = first_frame;
            while last_frame + 1 < frame_count
                && self.fingerprints[last_frame + 1].light_hash_without_strengths
                    == self.fingerprints[first_frame].light_hash_without_strengths
            {
                last_frame += 1;
            }
            let mut start_frame = first_frame;
            while start_frame <= last_frame
                && (first_frame..last_frame).any(|frame_index| self.only_strengths_change_after(frame_index))
            {
                let fits_until = |end_frame: usize| {
                    let (earlier_frame, later_frame) = self.frames_with_furthest_strengths(start_frame, end_frame);
                    (start_frame..=end_frame).all(|frame_index| {
                        self.share_and_error_between(earlier_frame, frame_index, later_frame).1
                            < self.options.lamp_mix_tolerance
                    })
                };
                let mut end_frame = start_frame;
                while end_frame < last_frame && fits_until(end_frame + 1) {
                    end_frame += 1;
                }
                let (earlier_frame, later_frame) = self.frames_with_furthest_strengths(start_frame, end_frame);
                for frame_index in start_frame..=end_frame {
                    let is_constant = self.fingerprints[earlier_frame].changing_strengths
                        == self.fingerprints[later_frame].changing_strengths;
                    pairs_by_strength[frame_index] = Some(if is_constant {
                        LightKeyframePair {
                            earlier_track: frame_index,
                            later_track: frame_index,
                            share_of_later: Some(0.0),
                        }
                    } else {
                        LightKeyframePair {
                            earlier_track: earlier_frame,
                            later_track: later_frame,
                            share_of_later: Some(
                                self.share_and_error_between(earlier_frame, frame_index, later_frame).0,
                            ),
                        }
                    });
                }
                start_frame = end_frame + 1;
            }
            first_frame = last_frame + 1;
        }
        pairs_by_strength
    }

    /// Two frames of start..=end whose strengths lie far apart, in the order of the film.
    fn frames_with_furthest_strengths(&self, start_frame: usize, end_frame: usize) -> (usize, usize) {
        let frame_furthest_from = |frame_index: usize| {
            let strengths = self.relative_strengths(frame_index);
            let distance_to = |other_frame: usize| squared_distance(&self.relative_strengths(other_frame), &strengths);
            (start_frame..=end_frame)
                .max_by(|&left_frame, &right_frame| {
                    distance_to(left_frame)
                        .total_cmp(&distance_to(right_frame))
                        .then(right_frame.cmp(&left_frame))
                })
                .unwrap()
        };
        let one_frame = frame_furthest_from(start_frame);
        let other_frame = frame_furthest_from(one_frame);
        (one_frame.min(other_frame), one_frame.max(other_frame))
    }

    fn choose_light_keyframes(&self) -> Result<Vec<bool>, String> {
        let frame_count = self.fingerprints.len();
        let mut is_light_keyframe = vec![false; frame_count];
        let mut first_frame = 0;
        while first_frame < frame_count {
            // a run in which every frame differs from the one before, without a step
            let mut last_frame = first_frame;
            while last_frame + 1 < frame_count
                && !self.has_same_light_as_next(last_frame)
                && !self.has_unmixable_change_after(last_frame)
            {
                last_frame += 1;
            }
            let mut segment_ends = vec![first_frame];
            if self.longest_keyframe_gap() > 1 && last_frame > first_frame + 1 {
                segment_ends.extend(self.find_direction_reversals(first_frame, last_frame)?);
            }
            segment_ends.push(last_frame);
            for segment in segment_ends.windows(2) {
                let (start_frame, end_frame) = (segment[0], segment[1]);
                let part_count = (end_frame - start_frame).div_ceil(self.longest_keyframe_gap()).max(1);
                for part_index in 0..=part_count {
                    is_light_keyframe
                        [start_frame + (part_index * (end_frame - start_frame) + part_count / 2) / part_count] = true;
                }
                self.add_light_keyframes_for_strengths(start_frame, end_frame, &mut is_light_keyframe);
            }
            first_frame = last_frame + 1;
        }
        Ok(is_light_keyframe)
    }

    /// Where the strengths change along with the rest: more light keyframes, until the frames between lie on the way
    /// from one to the next.
    fn add_light_keyframes_for_strengths(&self, start_frame: usize, end_frame: usize, is_light_keyframe: &mut [bool]) {
        let strengths_change = self.fingerprints[start_frame..=end_frame]
            .iter()
            .any(|fingerprint| fingerprint.changing_strengths != self.fingerprints[start_frame].changing_strengths);
        let mut earlier_frame = start_frame;
        while earlier_frame < end_frame && strengths_change {
            let later_frame = (earlier_frame + 1..=end_frame)
                .find(|&frame_index| is_light_keyframe[frame_index])
                .unwrap();
            let worst_error_and_frame = (earlier_frame + 1..later_frame)
                .map(|frame_index| {
                    (
                        self.share_and_error_between(earlier_frame, frame_index, later_frame).1,
                        frame_index,
                    )
                })
                .max_by(|left, right| left.0.total_cmp(&right.0));
            match worst_error_and_frame {
                Some((largest_error, frame_index)) if largest_error >= self.options.lamp_mix_tolerance => {
                    is_light_keyframe[frame_index] = true
                }
                _ => earlier_frame = later_frame,
            }
        }
    }

    /// Where anything turns back is a light keyframe too: an object whose way leaves the direction it set out in by
    /// more than 90 degrees, a value of a material that rises and falls. Between two light keyframes everything goes
    /// one way.
    fn find_direction_reversals(&self, first_frame: usize, last_frame: usize) -> Result<Vec<usize>, String> {
        let mut reversal_frames = vec![];
        let mut object_movements: HashMap<usize, [Vec3; 8]> = Default::default();
        let mut material_movements: HashMap<(usize, usize), f32> = Default::default();
        let mut state_now = self
            .motion_meter
            .objects_and_materials_at(self.track_of_frame(first_frame))?;
        for frame_index in first_frame..last_frame {
            let state_next = self
                .motion_meter
                .objects_and_materials_at(self.track_of_frame(frame_index + 1))?;
            let object_reverses = self.has_object_reversal(
                frame_index,
                (first_frame, last_frame),
                &state_now,
                &state_next,
                &mut object_movements,
            );
            let material_reverses =
                self.has_material_reversal(frame_index, &state_now, &state_next, &mut material_movements);
            if (object_reverses || material_reverses) && frame_index > first_frame {
                reversal_frames.push(frame_index);
            }
            state_now = state_next;
        }
        Ok(reversal_frames)
    }

    fn has_object_reversal(
        &self,
        frame_index: usize,
        (first_frame, last_frame): (usize, usize),
        state_now: &ChangingObjectsAndMaterials,
        state_next: &ChangingObjectsAndMaterials,
        last_movements: &mut HashMap<usize, [Vec3; 8]>,
    ) -> bool {
        let mut has_reversal = false;
        // Where a glow changes from picture to picture each light keyframe computes all light anew, and a fan that goes
        // round in its place asked for one at every quarter turn. Its own points are computed for every picture anyway,
        // so there it asks for none.
        let emission_changes =
            state_now
                .material_values
                .iter()
                .zip(&state_next.material_values)
                .any(|(material_now, material_next)| {
                    material_now.1 != material_next.1 && has_emission(&material_now.1, &material_next.1)
                });
        let leaves_out_spinning_objects = emission_changes && !self.options.has_debug_word("no-idle");
        // With --move-mix no reason for light everywhere: what moves is weighed picture by picture. But where a lamp's
        // strength changes close by, that cannot tell a lamp's change from a shadow's and would keep a stale shadow, so
        // there it asks as before. (--local-mix asks the rays themselves, lamps or not)
        let longest_gap = self.longest_keyframe_gap();
        let strengths_stay_constant = || {
            let (start_frame, end_frame) = (
                frame_index.saturating_sub(longest_gap).max(first_frame),
                (frame_index + longest_gap).min(last_frame),
            );
            (start_frame..end_frame).all(|frame_index_nearby| {
                self.fingerprints[frame_index_nearby].changing_strengths
                    == self.fingerprints[frame_index_nearby + 1].changing_strengths
            })
        };
        let is_weighed_elsewhere = self.options.largest_mixed_picture_share > 0.0
            && (self.options.updates_only_reached_points || strengths_stay_constant());
        for (object_index, corners_next) in &state_next.object_box_corners {
            let Some((_, corners_now)) = state_now
                .object_box_corners
                .iter()
                .find(|object_and_corners| object_and_corners.0 == *object_index)
            else {
                continue;
            };
            let corner_movements: [Vec3; 8] =
                std::array::from_fn(|corner_index| corners_next[corner_index] - corners_now[corner_index]);
            if corner_movements
                .iter()
                .map(|corner_movement| corner_movement.length_squared())
                .sum::<f32>()
                < 1e-10
                || leaves_out_spinning_objects && stays_in_place(corners_now, corners_next)
            {
                continue;
            }
            if let Some(movements_before) = last_movements.get(object_index) {
                let direction_products = corner_movements
                    .iter()
                    .zip(movements_before)
                    .map(|(corner_movement, movement_before)| corner_movement.dot(*movement_before));
                if direction_products.sum::<f32>() >= 0.0 {
                    continue;
                }
                if self.options.prints_timing && !is_weighed_elsewhere {
                    let object_size = (0..4)
                        .map(|corner_index| corners_next[corner_index].distance(corners_next[7 - corner_index]))
                        .fold(0f32, f32::max);
                    let object_name = &self.loaded_scene.scene.description.objects[*object_index].name;
                    eprintln!(
                        "  turns at {}: {object_name} {object_size:.3} m",
                        self.track_of_frame(frame_index).frame_number
                    );
                }
                has_reversal |= !is_weighed_elsewhere;
            }
            last_movements.insert(*object_index, corner_movements);
        }
        has_reversal
    }

    fn has_material_reversal(
        &self,
        frame_index: usize,
        state_now: &ChangingObjectsAndMaterials,
        state_next: &ChangingObjectsAndMaterials,
        last_changes: &mut HashMap<(usize, usize), f32>,
    ) -> bool {
        let mut has_reversal = false;
        for (material_index, values_next) in &state_next.material_values {
            let Some((_, values_now)) = state_now
                .material_values
                .iter()
                .find(|material_values| material_values.0 == *material_index)
            else {
                continue;
            };
            for (value_index, (value_now, value_next)) in values_now.iter().zip(values_next).enumerate() {
                let value_change = value_next - value_now;
                if value_change.abs() <= 1e-6 * (value_now.abs() + value_next.abs()) + 1e-9 {
                    continue;
                }
                let value_reverses = last_changes
                    .insert((*material_index, value_index), value_change)
                    .is_some_and(|change_before| change_before * value_change < 0.0);
                has_reversal |= value_reverses;
                if self.options.prints_timing && value_reverses {
                    let material_name = &self.loaded_scene.scene.description.materials[*material_index].name;
                    eprintln!(
                        "  turns at {}: material {material_name}",
                        self.track_of_frame(frame_index).frame_number
                    );
                }
            }
        }
        has_reversal
    }

    fn print_light_plan(&self, pairs_by_strength: &[Option<LightKeyframePair>], is_light_keyframe: &[bool]) {
        let frame_count = self.fingerprints.len();
        if pairs_by_strength.iter().any(|keyframe_pair| keyframe_pair.is_some()) {
            let used_keyframes: std::collections::BTreeSet<usize> = pairs_by_strength
                .iter()
                .flatten()
                .flat_map(|keyframe_pair| [keyframe_pair.earlier_track, keyframe_pair.later_track])
                .collect();
            eprintln!(
                "cache: lamps or shining materials change their strength alone on {} of {frame_count} frames; mixed from \
                 {} of them",
                pairs_by_strength.iter().flatten().count(),
                used_keyframes.len()
            );
        }
        if self.options.prints_timing {
            let frame_marks: Vec<String> = (0..frame_count)
                .map(|frame_index| {
                    let has_next = frame_index + 1 < frame_count;
                    let change_mark = if has_next && self.has_unmixable_change_after(frame_index) {
                        "S"
                    } else if has_next && self.has_same_light_as_next(frame_index) {
                        "="
                    } else {
                        ""
                    };
                    if is_light_keyframe[frame_index] {
                        format!("[{}]{change_mark}", self.track_of_frame(frame_index).frame_number)
                    } else {
                        format!(".{change_mark}")
                    }
                })
                .collect();
            eprintln!("cache: anchors {}", frame_marks.concat());
        }
        let has_new_unpaired_light = |frame_index: &usize| {
            !self.has_same_light_as_next(frame_index - 1) && pairs_by_strength[*frame_index].is_none()
        };
        let changing_count = (1..frame_count).filter(has_new_unpaired_light).count();
        let computed_count = (1..frame_count)
            .filter(has_new_unpaired_light)
            .filter(|&frame_index| is_light_keyframe[frame_index])
            .count();
        if changing_count > 0 {
            eprintln!(
                "cache: the light changes on {changing_count} of {frame_count} frames; computed at {computed_count} of them, mixed \
                 between (--cache-every {})",
                self.longest_keyframe_gap()
            );
        }
    }
}

fn squared_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}
