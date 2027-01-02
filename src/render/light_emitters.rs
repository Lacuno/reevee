//! Where a small bright surface moves or shines otherwise than in the base frame, all light has to be computed anew. If
//! such an emitter (or another sun, or other lamps) stands for several light keyframes while other things move on
//! beside it, its light is computed once, with these things in the base frame's place, and kept as a second base. What
//! moves is then computed locally from there.
use super::*;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub(super) struct StatesPerEmitters {
    /// instances that stand in more than two ways at the shot's light keyframes
    moving_instances: Vec<usize>,
    /// by the signature of changed emitters: for how many different scene states it stands
    state_count_by_signature: HashMap<Vec<u8>, usize>,
}

/// What shines otherwise in a scene state than in the base frame.
pub(super) struct ChangedEmitters {
    /// the instances that belong to it; not empty: all light is another than in the base frame
    pub(super) changed_instances: Vec<usize>,
    /// of these and the lamps; none where a second base would be of no use
    pub(super) emitter_signature: Option<Vec<u8>>,
}

/// The light of the base frame, but with other emitters.
pub(super) struct SecondBase {
    pub(super) emitter_signature: Vec<u8>,
    pub(super) bright_places: Option<Rc<BrightPlaces>>,
    /// what the look after pass 1 found for the later bounces (or nothing); none: there was no such look
    pub(super) later_bright_places: Option<Option<Rc<BrightPlaces>>>,
    /// how to get back to the base frame's light
    saved_base_frame_points: Vec<SavedPoints>,
    former_needed_passes: Vec<FormerNeed>,
    has_filled_gaps: bool,
    base_frame_sample_light: SampleLight,
}

impl LightUpdater<'_> {
    fn can_have_second_base(&self) -> bool {
        (self.light_plan.emission_changes || self.options.updates_only_reached_points)
            && self.loaded_scene.lamps_and_changes.lamp_slot_count == 0
            && self.light_store.ray_halvings_of_unseen_points != 0
            && !self.options.recomputes_all_light
            && !self.options.has_debug_word("no-idle")
    }

    /// What shines otherwise in a scene state; its signature only if it stands for several scene states.
    pub(super) fn find_changed_emitters(
        &mut self,
        scene_state: &SceneState,
        scene_difference: &SceneDifference,
    ) -> Result<ChangedEmitters, String> {
        if !self.can_have_second_base() {
            return Ok(ChangedEmitters {
                emitter_signature: None,
                ..self.changed_emitters_of(&[], scene_state, scene_difference)
            });
        }
        if self.states_per_emitters.is_none() {
            self.states_per_emitters = Some(self.count_states_per_emitters()?);
        }
        let states_per_emitters = self.states_per_emitters.as_ref().unwrap();
        let ChangedEmitters {
            changed_instances,
            emitter_signature,
        } = self.changed_emitters_of(&states_per_emitters.moving_instances, scene_state, scene_difference);
        let stands_for_several_states = |emitter_signature: &Vec<u8>| {
            states_per_emitters
                .state_count_by_signature
                .get(emitter_signature)
                .is_some_and(|&state_count| state_count > 1)
        };
        Ok(ChangedEmitters {
            changed_instances,
            emitter_signature: emitter_signature.filter(stands_for_several_states),
        })
    }

    /// What moves is itself a bright emitter here: no second base for it from now on.
    pub(super) fn forbid_second_base(&mut self, emitter_signature: &[u8]) {
        self.states_per_emitters
            .as_mut()
            .unwrap()
            .state_count_by_signature
            .insert(emitter_signature.to_vec(), 0);
    }

    /// An object that is bright in the base frame, that shines so brightly there or here that it lights others, or
    /// whose strength alone changes: a lamp to what sees it.
    fn is_bright_emitter(&self, instance_index: usize, scene_state: &SceneState) -> bool {
        let is_important = |bright_places: &BrightPlaces| bright_places.is_important_instance[instance_index];
        if self
            .light_store
            .base_frame_bright_places
            .borrow()
            .as_ref()
            .is_some_and(is_important)
        {
            return true;
        }
        let object_index = self.shot.shot_plan.shot_objects.object_of_instance[instance_index];
        [self.shot.base_frame_view(), scene_state.view()]
            .iter()
            .any(|scene_state| {
                scene_state.placed_structure_of_instance[instance_index].ray_mask != 0
                    && scene_state.object_states[object_index]
                        .material_of_slot
                        .iter()
                        .flatten()
                        .any(|&material_index| {
                            let material_emission =
                                scene_state.materials_and_lights.materials_for_light[material_index].emission;
                            let luminance = 0.2126 * material_emission[0]
                                + 0.7152 * material_emission[1]
                                + 0.0722 * material_emission[2];
                            self.loaded_scene
                                .lamps_and_changes
                                .materials_changing_emission_only
                                .contains(&material_index)
                                || luminance > 12.0 * self.light_store.mean_seen_brightness_at_base_frame.get()
                        })
            })
    }

    fn changed_emitters_of(
        &self,
        moving_instances: &[usize],
        scene_state: &SceneState,
        scene_difference: &SceneDifference,
    ) -> ChangedEmitters {
        let changed_instances = scene_difference.changed_instances.iter().copied();
        let bright_instances: Vec<usize> = changed_instances
            .filter(|&instance_index| self.is_bright_emitter(instance_index, scene_state))
            .collect();
        // Other lamps or another sun than in the base frame, as long as it stands so for several light keyframes, is a
        // base of its own too: after the last lamp of a walk through the house had come on, all light was computed anew
        // at each of 40 light keyframes though only three people moved.
        let all_light_changes = scene_difference.all_light_changes;
        if !all_light_changes && bright_instances.is_empty()
            || all_light_changes && !self.options.updates_only_reached_points
        {
            return ChangedEmitters {
                changed_instances: bright_instances,
                emitter_signature: None,
            };
        }
        let mut emitter_signature: Vec<u8> = vec![];
        if all_light_changes {
            emitter_signature.extend_from_slice(b"lamps");
            emitter_signature.extend_from_slice(bytemuck::bytes_of(&scene_state.materials_and_lights.sun.irradiance));
            emitter_signature.extend_from_slice(bytemuck::bytes_of(&scene_state.materials_and_lights.sun.direction));
            emitter_signature.extend_from_slice(bytemuck::cast_slice(
                &scene_state.materials_and_lights.lamp_records_for_light,
            ));
        }
        if bright_instances.is_empty() {
            return ChangedEmitters {
                changed_instances: bright_instances,
                emitter_signature: Some(emitter_signature),
            };
        }
        // with whatever has another material than in the base frame, a dim glow beside the bright ones, and what only
        // comes or goes: all but the things that move on
        let emitter_instances: Vec<usize> = scene_difference
            .changed_instances
            .iter()
            .zip(&scene_difference.has_same_materials)
            .filter(|(instance_index, has_same_materials)| {
                !**has_same_materials
                    || bright_instances.contains(instance_index)
                    || !moving_instances.contains(instance_index)
            })
            .map(|(&instance_index, _)| instance_index)
            .collect();
        for &instance_index in &emitter_instances {
            self.add_instance_to_signature(&mut emitter_signature, instance_index, scene_state);
        }
        ChangedEmitters {
            changed_instances: emitter_instances,
            emitter_signature: Some(emitter_signature),
        }
    }

    fn add_instance_to_signature(
        &self,
        emitter_signature: &mut Vec<u8>,
        instance_index: usize,
        scene_state: &SceneState,
    ) {
        let instance_record = &scene_state.instances.instance_records[instance_index];
        emitter_signature.extend_from_slice(&(instance_index as u32).to_le_bytes());
        emitter_signature.extend_from_slice(bytemuck::bytes_of(instance_record));
        emitter_signature.extend_from_slice(
            &scene_state.instances.placed_structure_of_instance[instance_index]
                .ray_mask
                .to_le_bytes(),
        );
        let material_slots = instance_record.first_material as usize
            ..(instance_record.first_material + (instance_record.material_count_and_hit_bits & 0x1fff_ffff)) as usize;
        for &material_index in &scene_state.instances.material_indices[material_slots] {
            let material_index = material_index as usize;
            emitter_signature.extend_from_slice(bytemuck::bytes_of(
                &scene_state.materials_and_lights.materials_for_light[material_index],
            ));
            let compiled_graphs = self.loaded_scene.material_graphs.as_ref();
            if let Some(material_graph) =
                compiled_graphs.and_then(|compiled_graphs| compiled_graphs.materials.get(material_index))
            {
                let parameter_range = material_graph.first_parameter as usize
                    ..(material_graph.first_parameter + material_graph.parameter_count) as usize;
                emitter_signature.extend_from_slice(bytemuck::cast_slice(
                    &scene_state.materials_and_lights.graph_parameters_for_light[parameter_range],
                ));
            }
        }
    }

    /// From the whole shot's light keyframes, so that a picture does not hang on which others are rendered.
    fn count_states_per_emitters(&self) -> Result<StatesPerEmitters, String> {
        let keyframe_pairs = self.light_plan.light_keyframes_of_frame.values();
        let mut keyframe_tracks: Vec<usize> = keyframe_pairs
            .flat_map(|keyframe_pair| [keyframe_pair.earlier_track, keyframe_pair.later_track])
            .collect();
        keyframe_tracks.sort_unstable();
        keyframe_tracks.dedup();
        let moving_instances = self.find_moving_instances(&keyframe_tracks)?;
        let mut states_by_signature: HashMap<Vec<u8>, HashSet<Vec<u8>>> = Default::default();
        for track_index in keyframe_tracks {
            let scene_state = self.shot.scene_state_at(track_index)?;
            let scene_difference = self.light_store.difference_from_base_frame(scene_state.view());
            if let Some(emitter_signature) = self
                .changed_emitters_of(&moving_instances, &scene_state, &scene_difference)
                .emitter_signature
            {
                states_by_signature
                    .entry(emitter_signature)
                    .or_default()
                    .insert(scene_difference.light_signature);
            }
        }
        let state_signatures = states_by_signature.into_iter();
        let state_count_by_signature: HashMap<Vec<u8>, usize> = state_signatures
            .map(|(emitter_signature, state_signatures)| (emitter_signature, state_signatures.len()))
            .collect();
        eprintln!(
            "cache: {} glows other than the key stage's, {} of them for several stages: computed once, what moves \
             beside them locally",
            state_count_by_signature.len(),
            state_count_by_signature
                .values()
                .filter(|&&state_count| state_count > 1)
                .count()
        );
        Ok(StatesPerEmitters {
            moving_instances,
            state_count_by_signature,
        })
    }

    fn find_moving_instances(&self, keyframe_tracks: &[usize]) -> Result<Vec<usize>, String> {
        let object_of_instance = &self.shot.shot_plan.shot_objects.object_of_instance;
        let mut placements_of_instances: HashMap<usize, HashSet<Vec<u8>>> = Default::default();
        for &track_index in keyframe_tracks {
            let Instances {
                instance_records,
                placed_structure_of_instance,
                ..
            } = self.shot.scene_state_at(track_index)?.instances;
            for (instance_index, instance_record) in instance_records.iter().enumerate() {
                if self.light_store.timeline.is_changing_object[object_of_instance[instance_index]] {
                    let matrix_bytes = bytemuck::bytes_of(&instance_record.to_world);
                    let ray_mask = placed_structure_of_instance[instance_index].ray_mask;
                    let placement_bytes = [
                        matrix_bytes,
                        &instance_record.mesh_index.to_le_bytes()[..],
                        &ray_mask.to_le_bytes()[..],
                    ]
                    .concat();
                    placements_of_instances
                        .entry(instance_index)
                        .or_default()
                        .insert(placement_bytes);
                }
            }
        }
        let placements_of_instances = placements_of_instances.into_iter();
        Ok(placements_of_instances
            .filter(|(_, placements_of_instances)| placements_of_instances.len() > 2)
            .map(|(instance_index, _)| instance_index)
            .collect())
    }

    /// Takes the light in the buffers as the second base: from now on this is what local updates start from and go back
    /// to.
    pub(super) fn keep_as_second_base(
        &mut self,
        emitter_signature: Vec<u8>,
        bright_places: Option<Rc<BrightPlaces>>,
        later_bright_places: Option<Option<Rc<BrightPlaces>>>,
    ) {
        self.gpu_ms += crate::profiler::wait_for_sent_ms();
        let sample_light = SampleLight::read_at_samples(self.light_store, &self.sample_groups);
        self.second_base = Some(SecondBase {
            emitter_signature,
            bright_places,
            later_bright_places,
            saved_base_frame_points: std::mem::take(&mut self.saved_points),
            former_needed_passes: std::mem::take(&mut self.former_needed_passes),
            has_filled_gaps: std::mem::take(&mut self.has_filled_gaps),
            base_frame_sample_light: std::mem::replace(&mut self.base_sample_light, sample_light),
        });
    }

    /// Goes back from the second base to the base frame's light.
    pub(super) fn leave_second_base(&mut self) {
        if let Some(second_base) = self.second_base.take() {
            second_base
                .saved_base_frame_points
                .iter()
                .for_each(|saved_points| saved_points.restore_points(self.light_store));
            self.former_needed_passes.extend(second_base.former_needed_passes);
            self.has_filled_gaps |= second_base.has_filled_gaps;
            self.base_sample_light = second_base.base_frame_sample_light;
        }
    }
}
