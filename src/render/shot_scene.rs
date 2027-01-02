//! The shot on the GPU, as far as it stands still: the plan of the shot, the mesh records, the ray structures and the
//! base frame. Gives the instances of any frame and the ray structure above them.
use super::*;

pub(super) struct ShotScene<'a> {
    pub(super) options: &'a Options,
    pub(super) loaded_scene: &'a LoadedScene,
    pub(super) timeline: &'a Timeline<'a>,
    pub(super) shot_plan: ShotPlan,
    pub(super) mesh_records: Vec<MeshRecord>,
    pub(super) mesh_record_buffer: GpuBuffer,
    /// per triangle: its object's material slot, and marks where faces of two objects coincide
    pub(super) triangle_material_slots: Vec<u16>,
    pub(super) ray_structures: RayStructures,
    pub(super) base_frame_materials_and_lights: MaterialsAndLights,
    pub(super) base_frame_instances: Instances,
}

/// The instances of a frame, each list in the order of `object_of_instance`.
#[derive(Clone)]
pub(super) struct Instances {
    /// what the shaders read of each
    pub(super) instance_records: Vec<InstanceRecord>,
    /// what the ray structure needs of each: place, ray mask, mesh
    pub(super) placed_structure_of_instance: Vec<PlacedStructure>,
    /// the materials in the slots of all instances, one instance after the other
    pub(super) material_indices: Vec<u32>,
}

/// The ray structure of a whole frame.
#[derive(Clone)]
pub(super) struct TopStructure {
    pub(super) ray_structure: RayStructure,
    /// per entry of the structure: where its instances start in `instance_indices`
    pub(super) entry_starts: GpuBuffer,
    pub(super) instance_indices: GpuBuffer,
}

impl<'a> ShotScene<'a> {
    /// Plans the shot and builds its ray structures. Out: also the GPU's time for them in ms.
    pub(super) fn new(
        options: &'a Options,
        loaded_scene: &'a LoadedScene,
        timeline: &'a Timeline<'a>,
        mut mesh_records: Vec<MeshRecord>,
        mut triangle_material_slots: Vec<u16>,
    ) -> Result<(ShotScene<'a>, f64), String> {
        let mesh_record_buffer = loaded_scene.gpu.new_buffer_with(&mesh_records);
        let shot_plan = plan_shot(options, loaded_scene, timeline, &mut mesh_records, &mesh_record_buffer)?;
        let base_frame_track = loaded_scene
            .scene
            .tracks
            .iter()
            .find(|track| track.frame_number == shot_plan.shot_objects.base_frame_number)
            .unwrap();
        let base_frame_materials_and_lights = timeline.materials_and_lights_at(base_frame_track)?;
        let base_frame_instances = make_instances(
            options,
            loaded_scene,
            &shot_plan,
            &mesh_records,
            &shot_plan.shot_objects.base_frame_object_states,
            &base_frame_materials_and_lights,
        );
        let ray_structures = StillObjects {
            options,
            loaded_scene,
            timeline,
            shot_plan: &shot_plan,
            mesh_records: &mesh_records,
            base_frame_instances: &base_frame_instances,
            is_kept_as_instance: &find_instances_of_common_meshes(&shot_plan.shot_objects, &mesh_records),
        }
        .build_ray_structures(&mut triangle_material_slots);
        let build_ms = ray_structures.build_ms;
        let shot = ShotScene {
            options,
            loaded_scene,
            timeline,
            shot_plan,
            mesh_records,
            mesh_record_buffer,
            triangle_material_slots,
            ray_structures,
            base_frame_materials_and_lights,
            base_frame_instances,
        };
        Ok((shot, build_ms))
    }

    /// The instances of a scene state. An object without a mesh in this frame keeps its base frame mesh, hidden.
    pub(super) fn instances_at(
        &self,
        object_states: &[ObjectState],
        materials_and_lights: &MaterialsAndLights,
    ) -> Instances {
        make_instances(
            self.options,
            self.loaded_scene,
            &self.shot_plan,
            &self.mesh_records,
            object_states,
            materials_and_lights,
        )
    }

    /// The ray structure of a scene state.
    pub(super) fn top_structure(&self, placed_structure_of_instance: &[PlacedStructure]) -> TopStructure {
        self.top_structure_over(
            placed_structure_of_instance,
            &self.ray_structures.mesh_and_still_group_structures,
        )
    }

    /// The same with the faces that another object covers: `light_place` needs them to tell a solid's inside from its
    /// outside.
    pub(super) fn top_structure_with_covered_faces(
        &self,
        placed_structure_of_instance: &[PlacedStructure],
    ) -> TopStructure {
        self.top_structure_over(placed_structure_of_instance, &self.ray_structures.with_covered_faces())
    }

    /// The merged groups of still objects, then every other instance that some ray can meet.
    fn top_structure_over(
        &self,
        placed_structure_of_instance: &[PlacedStructure],
        lower_structures: &[RayStructure],
    ) -> TopStructure {
        let gpu = &self.loaded_scene.gpu;
        let mut top_entries: Vec<PlacedStructure> = Vec::new();
        let mut entry_starts: Vec<u32> = Vec::new();
        let mut instance_indices: Vec<u32> = Vec::new();
        let mut is_in_group = vec![false; placed_structure_of_instance.len()];
        for (group_index, (ray_mask, group_objects)) in self.ray_structures.still_groups.iter().enumerate() {
            top_entries.push(PlacedStructure {
                transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
                options: gpu::options_for_ray_mask(*ray_mask),
                ray_mask: *ray_mask,
                function_table_offset: 0,
                structure_index: (self.ray_structures.mesh_structures.len() + group_index) as u32,
            });
            entry_starts.push(instance_indices.len() as u32);
            for object_index in group_objects {
                let instance_index = self.shot_plan.shot_objects.instance_of_object[object_index];
                is_in_group[instance_index] = true;
                instance_indices.push(instance_index as u32);
            }
        }
        for (instance_index, placed_structure) in placed_structure_of_instance.iter().enumerate() {
            if !is_in_group[instance_index] && placed_structure.ray_mask != 0 {
                top_entries.push(*placed_structure);
                entry_starts.push(instance_indices.len() as u32);
                instance_indices.push(instance_index as u32);
            }
        }
        let top_entry_buffer = gpu.new_buffer_with(&top_entries);
        TopStructure {
            ray_structure: gpu.build_top_structure(lower_structures, &top_entry_buffer, top_entries.len()),
            entry_starts: gpu.new_buffer_with(&entry_starts),
            instance_indices: gpu.new_buffer_with(&instance_indices),
        }
    }

    /// The furthest that a vertex of an instance is from its place in the base frame, in metres; none where the mesh
    /// has another grid of points.
    pub(super) fn distance_from_base_frame_place(
        &self,
        instance_index: usize,
        object_state: &ObjectState,
    ) -> Option<f32> {
        distance_from_base_frame_place(
            &self.loaded_scene.scene.meshes,
            &self.shot_plan.shot_objects,
            instance_index,
            object_state,
        )
    }
}

/// For tests (REEVEE_INSTANCE=n): still objects whose mesh stands in the scene at least n times stay instances of one
/// structure. 0, the default: all still objects are written out into the merged ones.
fn find_instances_of_common_meshes(shot_objects: &ShotObjects, mesh_records: &[MeshRecord]) -> Vec<bool> {
    let least_instance_count = number_from_environment("REEVEE_INSTANCE", 0.0) as usize;
    let mut instance_count_of_mesh = vec![0usize; mesh_records.len()];
    shot_objects
        .base_frame_meshes
        .iter()
        .for_each(|&mesh_index| instance_count_of_mesh[mesh_index] += 1);
    shot_objects
        .base_frame_meshes
        .iter()
        .map(|&mesh_index| {
            least_instance_count > 0
                && instance_count_of_mesh[mesh_index] >= least_instance_count
                && mesh_records[mesh_index].triangle_count >= 1000
        })
        .collect()
}

fn make_instances(
    options: &Options,
    loaded_scene: &LoadedScene,
    shot_plan: &ShotPlan,
    mesh_records: &[MeshRecord],
    object_states: &[ObjectState],
    materials_and_lights: &MaterialsAndLights,
) -> Instances {
    let mut instance_records: Vec<InstanceRecord> = Vec::new();
    let mut placed_structure_of_instance: Vec<PlacedStructure> = Vec::new();
    let mut material_indices: Vec<u32> = Vec::new();
    for (instance_index, &object_index) in shot_plan.shot_objects.object_of_instance.iter().enumerate() {
        let object_state = &object_states[object_index];
        let (mesh_index, is_shown) = match object_state.mesh_index {
            Some(mesh_index) if mesh_index < mesh_records.len() && mesh_records[mesh_index].triangle_count > 0 => {
                (mesh_index, object_state.is_visible)
            }
            _ => (shot_plan.shot_objects.base_frame_meshes[instance_index], false),
        };
        let first_material = material_indices.len();
        if object_state.material_of_slot.is_empty() {
            material_indices.push(loaded_scene.default_material);
        } else {
            let materials = object_state.material_of_slot.iter();
            material_indices.extend(materials.map(|slot_material| {
                slot_material.map_or(loaded_scene.default_material, |material_index| material_index as u32)
            }));
        }
        let instance_materials = &material_indices[first_material..];
        let needs_alpha_test = instance_materials.iter().any(|&material_index| {
            materials_and_lights.material_records[material_index as usize].flags & (MF_ALPHA | MF_CULLS_BACK) != 0
        });
        let is_flat_glass = loaded_scene
            .bending_glass
            .as_ref()
            .is_some_and(|solid_glass| !solid_glass.object_has_solid_glass[object_index]);
        let needs_coincidence_check = shot_plan.shot_motion.needs_coincidence_check[object_index];
        let ray_mask = if is_shown {
            ray_mask_of_object(
                options,
                loaded_scene,
                object_index,
                &object_state.material_of_slot,
                instance_materials,
                materials_and_lights,
            )
        } else {
            0
        };
        let matrix = &object_state.matrix;
        let normal_matrix = rotation_and_scale_of(matrix).inverse().transpose();
        instance_records.push(InstanceRecord {
            to_world: [matrix_row(matrix, 0), matrix_row(matrix, 1), matrix_row(matrix, 2)],
            normals_to_world: [
                normal_matrix.row(0).extend(0.0).into(),
                normal_matrix.row(1).extend(0.0).into(),
                normal_matrix.row(2).extend(0.0).into(),
            ],
            mesh_index: mesh_index as u32,
            first_material: first_material as u32,
            material_count_and_hit_bits: instance_materials.len() as u32
                | if needs_alpha_test { 0x8000_0000 } else { 0 }
                | if needs_coincidence_check { 0x4000_0000 } else { 0 }
                | if is_flat_glass { 0x2000_0000 } else { 0 },
            first_point: shot_plan.point_layout.first_point_of_instance[instance_index],
        });
        placed_structure_of_instance.push(PlacedStructure {
            transform: [
                [matrix[0], matrix[4], matrix[8]],
                [matrix[1], matrix[5], matrix[9]],
                [matrix[2], matrix[6], matrix[10]],
                [matrix[3], matrix[7], matrix[11]],
            ],
            options: gpu::options_for_ray_mask(ray_mask),
            ray_mask,
            function_table_offset: 0,
            structure_index: mesh_index as u32,
        });
    }
    Instances {
        instance_records,
        placed_structure_of_instance,
        material_indices,
    }
}

/// Which rays meet an object: from the camera 1 (opaque) or 2 (with transparency), for shadows 4 or 8, for light from
/// around 16 or 32. An object that is invisible everywhere (a proxy) gets no bits for camera and light, and none for
/// shadows where its shadow is transparent too: no ray stops at it, which halved the cost of a pass with a proxy over a
/// roof.
fn ray_mask_of_object(
    options: &Options,
    loaded_scene: &LoadedScene,
    object_index: usize,
    material_slots: &[Option<usize>],
    material_indices: &[u32],
    materials_and_lights: &MaterialsAndLights,
) -> u32 {
    let object_description = &loaded_scene.scene.description.objects[object_index];
    let material_records_of_object = || {
        material_indices
            .iter()
            .map(|&material_index| &materials_and_lights.material_records[material_index as usize])
    };
    let has_slots = !material_slots.is_empty();
    let is_transparent = has_slots
        && material_indices
            .iter()
            .any(|&material_index| materials_and_lights.lets_light_through[material_index as usize]);
    let is_invisible = has_slots
        && material_records_of_object().all(|material_record| {
            material_record.alpha < 1e-4
                && material_record.alpha_texture < 0
                && material_record.emission[..3]
                    .iter()
                    .all(|&emitted_light| emitted_light == 0.0)
        });
    let casts_no_shadow = has_slots
        && material_records_of_object()
            .all(|material_record| material_record.flags & MF_SHADOW_ALPHA != 0 && material_record.shadow_alpha < 1e-4);
    let mut ray_mask = 0u32;
    if object_description.visible_camera && !is_invisible {
        ray_mask |= if is_transparent { 2 } else { 1 };
    }
    if object_description.cast_shadow && !casts_no_shadow {
        let is_solid_glass = loaded_scene
            .bending_glass
            .as_ref()
            .is_some_and(|solid_glass| solid_glass.object_has_solid_glass[object_index]);
        ray_mask |= if is_transparent || is_solid_glass { 8 } else { 4 };
    }
    if !is_invisible {
        ray_mask |= if is_transparent { 32 } else { 16 };
        // A mirror ray goes straight through an object of panes alone (`coverage` in the shaders), so it need not stop
        // at each face (MASK_MIRROR_CLEAR)
        let has_only_panes = material_records_of_object().all(|material_record| {
            material_record.graph_lobe == 2
                && material_record.flags & MF_GRAPH != 0
                && material_record.flags & MF_ALPHA != 0
        });
        if options.uses_lean_way && is_transparent && !has_only_panes {
            ray_mask |= 128;
        }
    }
    ray_mask
}
