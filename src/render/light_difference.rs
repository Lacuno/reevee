//! How two scene states differ, as the stored light sees them.
use super::*;

/// How a scene state differs from the base frame.
pub(super) struct SceneDifference {
    /// sun or lamps are others, so all light changes
    pub(super) all_light_changes: bool,
    /// the instances that differ; and of each: its materials are the same, and how far from it that can matter in
    /// metres
    pub(super) changed_instances: Vec<usize>,
    pub(super) has_same_materials: Vec<bool>,
    pub(super) reach_m: Vec<f32>,
    /// how many instances only rattle and stay in the base frame's place
    pub(super) attached_instance_count: usize,
    /// the scene state as the stored light sees it, with the attached instances in the base frame's place: so a
    /// frame's light depends on what counts as changed and on nothing else
    pub(super) instances_for_light: Vec<InstanceRecord>,
    pub(super) placed_structure_for_light_of_instance: Vec<PlacedStructure>,
    /// bytes that are the same for two scene states exactly if their geometry, or all that their light depends on, is
    /// the same
    pub(super) geometry_signature: Vec<u8>,
    pub(super) light_signature: Vec<u8>,
}

/// A scene state as it is before anything is on the GPU.
#[derive(Clone, Copy)]
pub(super) struct SceneStateView<'a> {
    pub(super) instance_records: &'a [InstanceRecord],
    pub(super) placed_structure_of_instance: &'a [PlacedStructure],
    pub(super) object_states: &'a [ObjectState],
    pub(super) material_indices: &'a [u32],
    pub(super) materials_and_lights: &'a MaterialsAndLights,
}

/// What differs between two scene states between which the light is mixed.
pub(super) struct MovementBetween {
    pub(super) changed_instances: Vec<usize>,
    pub(super) has_same_materials: Vec<bool>,
    /// how far from them it can matter, in metres
    pub(super) reach_m: f32,
    /// instances that only change their material or grow: what they do to the light is mixed
    pub(super) mixed_instance_count: usize,
}

/// "No limit": how far a light source matters.
const UNLIMITED_REACH: f32 = 1e20;

impl LightStore<'_> {
    /// An instance's materials as the stored light sees them: the records and the graphs' parameters, as bytes.
    fn material_bytes_of_instance(
        &self,
        instance_record: &InstanceRecord,
        material_indices: &[u32],
        materials_and_lights: &MaterialsAndLights,
    ) -> Vec<u8> {
        let first_material = instance_record.first_material as usize;
        let material_count = (instance_record.material_count_and_hit_bits & 0x1fff_ffff) as usize;
        let mut material_bytes = Vec::new();
        for &material_index in &material_indices[first_material..first_material + material_count] {
            material_bytes.extend_from_slice(bytemuck::bytes_of(
                &materials_and_lights.materials_for_light[material_index as usize],
            ));
            let compiled_graphs = self.loaded_scene.material_graphs.as_ref();
            if let Some(material_graph) =
                compiled_graphs.and_then(|compiled_graphs| compiled_graphs.materials.get(material_index as usize))
            {
                let first_parameter = material_graph.first_parameter as usize;
                let graph_parameters = &materials_and_lights.graph_parameters_for_light
                    [first_parameter..first_parameter + material_graph.parameter_count as usize];
                material_bytes.extend_from_slice(bytemuck::cast_slice(graph_parameters));
            }
        }
        material_bytes
    }

    fn emits_light(&self, object_state: &ObjectState, materials_and_lights: &MaterialsAndLights) -> bool {
        object_state.material_of_slot.iter().flatten().any(|&material_index| {
            let material_record = &materials_and_lights.materials_for_light[material_index];
            material_record.emission[..3].iter().any(|&emission| emission > 0.0) || material_record.emission_slot >= 0
        })
    }

    /// Which instances differ from the base frame.
    pub(super) fn difference_from_base_frame(&self, scene_state: SceneStateView) -> SceneDifference {
        let SceneStateView {
            instance_records,
            placed_structure_of_instance,
            object_states,
            material_indices,
            materials_and_lights,
        } = scene_state;
        let (shot, base_frame_materials_and_lights, base_frame_instances) = (
            self.shot,
            &self.shot.base_frame_materials_and_lights,
            &self.shot.base_frame_instances,
        );
        let grid_owner_of = |mesh_index: u32| shot.shot_plan.shot_objects.grid_owner_of_mesh[mesh_index as usize];
        let lamp_bytes_of = |lamp_records: &[LampRecord]| bytemuck::cast_slice::<LampRecord, u8>(lamp_records).to_vec();
        let mut scene_difference = SceneDifference {
            all_light_changes: materials_and_lights.sun.irradiance != base_frame_materials_and_lights.sun.irradiance
                || materials_and_lights.sun.direction != base_frame_materials_and_lights.sun.direction
                || lamp_bytes_of(&materials_and_lights.lamp_records_for_light)
                    != lamp_bytes_of(&base_frame_materials_and_lights.lamp_records_for_light),
            changed_instances: Vec::new(),
            has_same_materials: Vec::new(),
            reach_m: Vec::new(),
            attached_instance_count: 0,
            instances_for_light: instance_records.to_vec(),
            placed_structure_for_light_of_instance: placed_structure_of_instance.to_vec(),
            geometry_signature: Vec::new(),
            light_signature: Vec::new(),
        };
        for (instance_index, &object_index) in shot.shot_plan.shot_objects.object_of_instance.iter().enumerate() {
            let (base_frame_record, instance_record) = (
                &base_frame_instances.instance_records[instance_index],
                &instance_records[instance_index],
            );
            let (base_frame_ray_mask, ray_mask) = (
                base_frame_instances.placed_structure_of_instance[instance_index].ray_mask,
                placed_structure_of_instance[instance_index].ray_mask,
            );
            if !self.timeline.is_changing_object[object_index] || (base_frame_ray_mask == 0 && ray_mask == 0) {
                continue;
            }
            let material_bytes =
                self.material_bytes_of_instance(instance_record, material_indices, materials_and_lights);
            let same_materials = self.material_bytes_of_instance(
                base_frame_record,
                &base_frame_instances.material_indices,
                base_frame_materials_and_lights,
            ) == material_bytes;
            let differs_in_place_only = same_materials && base_frame_ray_mask == ray_mask;
            if differs_in_place_only
                && base_frame_record.to_world == instance_record.to_world
                && base_frame_record.mesh_index == instance_record.mesh_index
            {
                continue;
            }
            let mut distance_from_base_frame = f32::MAX;
            if differs_in_place_only
                && grid_owner_of(base_frame_record.mesh_index) == grid_owner_of(instance_record.mesh_index)
            {
                distance_from_base_frame = shot
                    .distance_from_base_frame_place(instance_index, &object_states[object_index])
                    .unwrap_or(f32::MAX);
                if shot.shot_plan.shot_motion.is_attached_instance[instance_index] {
                    scene_difference.attached_instance_count += 1;
                    let attached_instance = &mut scene_difference.instances_for_light[instance_index];
                    (
                        attached_instance.to_world,
                        attached_instance.normals_to_world,
                        attached_instance.mesh_index,
                    ) = (
                        base_frame_record.to_world,
                        base_frame_record.normals_to_world,
                        base_frame_record.mesh_index,
                    );
                    let (attached_structure, base_frame_structure) = (
                        &mut scene_difference.placed_structure_for_light_of_instance[instance_index],
                        &base_frame_instances.placed_structure_of_instance[instance_index],
                    );
                    (attached_structure.transform, attached_structure.structure_index) =
                        (base_frame_structure.transform, base_frame_structure.structure_index);
                    continue;
                }
            }
            // How far from it a moved surface can matter: REACH_OF_A_MOVE times its move. (One ray in 128 further out
            // carries too little to see; the points that are sampled still look everywhere.) No limit for a light
            // source.
            let reach_m = if self.emits_light(&object_states[object_index], materials_and_lights)
                || distance_from_base_frame == f32::MAX
            {
                UNLIMITED_REACH
            } else {
                (distance_from_base_frame * REACH_PER_METRE_MOVED).max(0.1)
            };
            scene_difference.changed_instances.push(instance_index);
            scene_difference.has_same_materials.push(same_materials);
            scene_difference.reach_m.push(reach_m);
            let instance_number_bytes = (instance_index as u32).to_le_bytes();
            let geometry_signature = &mut scene_difference.geometry_signature;
            geometry_signature.extend_from_slice(&reach_m.to_le_bytes());
            geometry_signature.extend_from_slice(&instance_number_bytes);
            geometry_signature.extend_from_slice(bytemuck::cast_slice(&instance_record.to_world));
            geometry_signature.extend_from_slice(
                &[instance_record.mesh_index, ray_mask, same_materials as u32]
                    .map(u32::to_le_bytes)
                    .concat(),
            );
            let light_signature = &mut scene_difference.light_signature;
            light_signature.extend_from_slice(&instance_number_bytes);
            light_signature.extend_from_slice(bytemuck::bytes_of(instance_record));
            light_signature.extend_from_slice(&ray_mask.to_le_bytes());
            light_signature.extend(material_bytes);
        }
        if scene_difference.all_light_changes {
            let light_signature = &mut scene_difference.light_signature;
            light_signature.extend_from_slice(b"all");
            light_signature.extend_from_slice(bytemuck::cast_slice(&materials_and_lights.sun.irradiance));
            light_signature.extend_from_slice(bytemuck::cast_slice(&materials_and_lights.sun.direction));
            light_signature.extend_from_slice(bytemuck::cast_slice(&materials_and_lights.lamp_records_for_light));
        }
        scene_difference
    }

    /// What moved between two scene states. An instance of which only the materials differ is left out and counted:
    /// materials change step by step, which the mix follows. (Plaster that spreads over a wall reached all that is
    /// seen.) So is a large one that grows, another mesh in picture after picture: its own points are computed anyway,
    /// and what it does to the rest is mixed. Only a large one: a hose that comes to a halt with other meshes turned
    /// points of a foil beside it dark a picture too late.
    pub(super) fn movement_between(
        &self,
        state_before: SceneStateView,
        state_after: SceneStateView,
    ) -> MovementBetween {
        let (shot, shot_objects) = (self.shot, &self.shot.shot_plan.shot_objects);
        let meshes = &self.loaded_scene.scene.meshes;
        let grid_owner_of = |mesh_index: u32| shot_objects.grid_owner_of_mesh[mesh_index as usize];
        let mut movement = MovementBetween {
            changed_instances: vec![],
            has_same_materials: vec![],
            reach_m: 0.1,
            mixed_instance_count: 0,
        };
        for (instance_index, &object_index) in shot_objects.object_of_instance.iter().enumerate() {
            let (ray_mask_before, ray_mask_after) = (
                state_before.placed_structure_of_instance[instance_index].ray_mask,
                state_after.placed_structure_of_instance[instance_index].ray_mask,
            );
            if !self.timeline.is_changing_object[object_index] || ray_mask_before | ray_mask_after == 0 {
                continue;
            }
            let (record_before, record_after) = (
                &state_before.instance_records[instance_index],
                &state_after.instance_records[instance_index],
            );
            let has_same_materials = self.material_bytes_of_instance(
                record_before,
                state_before.material_indices,
                state_before.materials_and_lights,
            ) == self.material_bytes_of_instance(
                record_after,
                state_after.material_indices,
                state_after.materials_and_lights,
            );
            let has_same_grid = grid_owner_of(record_before.mesh_index) == grid_owner_of(record_after.mesh_index);
            let point_capacity = shot.shot_plan.point_layout.point_capacity_of_instance[instance_index];
            let grows_every_picture =
                !has_same_grid && point_capacity as f32 > number_from_environment("REEVEE_GROWS", 50_000.0);
            if grows_every_picture
                && self.last_reported_growing_instance.borrow_mut().replace(instance_index) != Some(instance_index)
            {
                eprintln!(
                    "--local-mix: {} has another mesh in every picture and {point_capacity} light points: taken as \
                     growing, what it does to the light round it is mixed",
                    self.loaded_scene.scene.description.objects[object_index].name
                );
            }
            if ray_mask_before == ray_mask_after
                && record_before.to_world == record_after.to_world
                && (record_before.mesh_index == record_after.mesh_index || grows_every_picture)
            {
                let lets_light_through = (ray_mask_before | ray_mask_after) & (8 | 32) != 0;
                movement.mixed_instance_count +=
                    ((!has_same_materials || grows_every_picture) && lets_light_through) as usize;
                continue;
            }
            let emits_light = [state_before, state_after].iter().any(|scene_state| {
                self.emits_light(
                    &scene_state.object_states[object_index],
                    scene_state.materials_and_lights,
                )
            });
            let reach_m = if !emits_light && has_same_materials && ray_mask_before == ray_mask_after && has_same_grid {
                let positions_before = meshes[record_before.mesh_index as usize].positions.iter();
                let positions_after = &meshes[record_after.mesh_index as usize].positions;
                let (matrix_before, matrix_after) = (
                    &state_before.object_states[object_index].matrix,
                    &state_after.object_states[object_index].matrix,
                );
                let largest_distance = positions_before
                    .zip(positions_after)
                    .map(|(position_before, position_after)| {
                        transform_point(matrix_before, Vec3::from(*position_before))
                            .distance(transform_point(matrix_after, Vec3::from(*position_after)))
                    })
                    .fold(0f32, f32::max);
                if largest_distance == f32::MAX {
                    UNLIMITED_REACH
                } else {
                    largest_distance * REACH_PER_METRE_MOVED
                }
            } else {
                UNLIMITED_REACH
            };
            movement.reach_m = movement.reach_m.max(reach_m);
            movement.changed_instances.push(instance_index);
            movement.has_same_materials.push(has_same_materials);
        }
        movement
    }
}

/// The lamps differ in their strength at most. One without a shadow, whose light pass 0 adds to the sky's, not even in
/// that.
pub(super) fn lamps_differ_in_strength_only(lamps_before: &[LampRecord], lamps_after: &[LampRecord]) -> bool {
    let without_strength = |lamp_without_strength: &LampRecord| {
        let mut lamp_without_strength = *lamp_without_strength;
        lamp_without_strength.radiance_and_blend = [0.0; 4];
        lamp_without_strength.slot_area_and_cutoff[3] = 0.0;
        lamp_without_strength
    };
    lamps_before.len() == lamps_after.len()
        && lamps_before.iter().zip(lamps_after).all(|(lamp_before, lamp_after)| {
            if lamp_before.slot_area_and_cutoff[2] <= 0.5 {
                bytemuck::bytes_of(&without_strength(lamp_before)) == bytemuck::bytes_of(&without_strength(lamp_after))
            } else {
                bytemuck::bytes_of(lamp_before) == bytemuck::bytes_of(lamp_after)
            }
        })
}
