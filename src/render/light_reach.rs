//! Which light points a change from one scene state to another reaches: a kernel (`touch`) sends a point's rays against
//! the triangles that are in one of the two scene states and not in the other.
use super::*;

/// What is asked of a change.
pub(super) struct SceneChange<'a> {
    pub(super) state_before: SceneStateView<'a>,
    pub(super) state_after: SceneStateView<'a>,
    /// the later scene state as the stored light sees it: its instances on the GPU, and its descriptors
    pub(super) instance_buffer_for_light: &'a GpuBuffer,
    pub(super) placed_structure_for_light_of_instance: &'a [PlacedStructure],
    /// the instances that differ, whether their materials are the same, and how far from them that can matter in metres
    pub(super) changed_instances: &'a [usize],
    pub(super) has_same_materials: &'a [bool],
    pub(super) reach_m: f32,
    /// what part of a point's rays must meet the change (0: one ray is enough)
    pub(super) least_ray_share: f32,
    /// only points that are needed up to so many passes
    pub(super) least_needed_passes: u8,
    /// instances whose own points are not asked
    pub(super) instances_not_tested: &'a [usize],
}

/// The triangles that are in one of two scene states and not in the other.
struct ChangedTriangles {
    box_low: Vec3,
    box_high: Vec3,
    /// entries of two ray structures, over `geometries`
    structures_before: Vec<PlacedStructure>,
    structures_after: Vec<PlacedStructure>,
    indices: Vec<u32>,
    /// first vertex, first index, number of triangles
    geometries_of_structures: Vec<Vec<Geometry>>,
    some_let_light_through: bool,
    some_change_material: bool,
}

impl LightStore<'_> {
    /// Out: the change, with what it touches at every point, and the GPU's ms.
    pub(super) fn reach_of_change(&self, scene_change: SceneChange) -> (LightChange, f64) {
        let (loaded_scene, gpu, shot) = (self.loaded_scene, &self.loaded_scene.gpu, self.shot);
        let changed_triangles = self.changed_triangles(&scene_change);
        let mut structures_without_changed = scene_change.placed_structure_for_light_of_instance.to_vec();
        scene_change
            .changed_instances
            .iter()
            .for_each(|&instance_index| structures_without_changed[instance_index].ray_mask = 0);
        let unchanged_scene_state = SceneStateOnGpu {
            top_structure: shot.top_structure(&structures_without_changed),
            instance_buffer: scene_change.instance_buffer_for_light.clone(),
            material_index_buffer: self.unused_buffer.clone(),
        };
        let index_buffer = gpu.new_buffer_with(&changed_triangles.indices);
        let (changed_mesh_structures, _) = gpu.build_structures(
            &loaded_scene.position_buffer,
            &index_buffer,
            &changed_triangles.geometries_of_structures,
            false,
        );
        let build_structure_over = |placed_structure_of_instance: &[PlacedStructure]| {
            gpu.build_top_structure(
                &changed_mesh_structures,
                &gpu.new_buffer_with(placed_structure_of_instance),
                placed_structure_of_instance.len(),
            )
        };
        let (structure_before, structure_after) = (
            build_structure_over(&changed_triangles.structures_before),
            build_structure_over(&changed_triangles.structures_after),
        );
        // both states together: one ray through it tells that most rays meet no change at all
        let structure_of_both = build_structure_over(
            &[
                changed_triangles.structures_before.clone(),
                changed_triangles.structures_after.clone(),
            ]
            .concat(),
        );
        let change_parameters = ChangeTestParameters {
            box_low_and_ray_reach: (changed_triangles.box_low - Vec3::splat(1e-3))
                .extend(scene_change.reach_m)
                .into(),
            box_high_and_least_ray_share: (changed_triangles.box_high + Vec3::splat(1e-3))
                .extend(scene_change.least_ray_share)
                .into(),
            rays_of_first_set: self.rays_of_pass(0),
            rays_of_second_set: self.rays_of_pass(1),
            some_let_light_through: changed_triangles.some_let_light_through as u32,
            some_change_material: changed_triangles.some_change_material as u32,
        };
        let frame_record = FrameRecord {
            flags: self.light_pass_flags,
            sun_irradiance: scene_change.state_after.materials_and_lights.sun.irradiance,
            sun_direction: scene_change.state_after.materials_and_lights.sun.direction,
            nearness_limit: 0.25,
            lamp_count: scene_change
                .state_after
                .materials_and_lights
                .lamp_records_for_light
                .len() as u32,
            bright_place_start_and_count: self.packed_bright_places.get(),
            point_count: shot.shot_plan.point_count as u32,
            ray_halvings_of_unseen: self.ray_halvings_of_unseen_points,
            last_pass: self.pass_count as u32 - 1,
            ..Default::default()
        };
        let touched_buffer = gpu.new_shared_buffer(shot.shot_plan.point_count);
        let tested_points = self.points_to_test(&scene_change);
        let tested_point_buffer = gpu.new_buffer_with(&tested_points);
        let all_structures: Vec<RayStructure> = shot
            .ray_structures
            .mesh_and_still_group_structures
            .iter()
            .chain(&changed_mesh_structures)
            .cloned()
            .collect();
        let mut total_ms = 0.0;
        for (list_start, list_end) in gpu::split_into_blocks(0..tested_points.len(), 1 << 21) {
            let list_range = [list_start as u32, list_end as u32];
            let light_sources = self.light_source_buffer.borrow().clone();
            let mut buffers = shot.buffers_for_rays(&unchanged_scene_state);
            buffers.extend([
                (12, &self.pass_buffers[0]),
                (17, &shot.shot_plan.point_buffer),
                (18, &touched_buffer),
                (22, &light_sources),
                (27, &tested_point_buffer),
            ]);
            let kernel_arguments = gpu::KernelArguments {
                top_structure: &unchanged_scene_state.top_structure.ray_structure,
                lower_structures: &all_structures,
                material_textures: &[],
                buffers,
                small_records: vec![
                    (13, bytemuck::bytes_of(&frame_record)),
                    (14, bytemuck::bytes_of(&change_parameters)),
                    (19, bytemuck::bytes_of(&list_range)),
                ],
                slot_textures: vec![],
            };
            let command = gpu.queue.commandBuffer().unwrap();
            gpu::encode_with_more_structures(
                &command,
                &gpu.light_kernels.find_changed_points,
                &kernel_arguments,
                &[(15, &structure_before), (16, &structure_after), (3, &structure_of_both)],
                gpu::threads_in_row(list_end - list_start),
                gpu::threads_in_row(64),
            );
            crate::profiler::run_and_wait(&command, "compute");
            total_ms += gpu::gpu_ms(&command);
        }
        let mut change_reach_bits = Gpu::read_buffer::<u8>(&touched_buffer, shot.shot_plan.point_count).to_vec();
        self.mark_points_on_moved_surfaces(&scene_change, &mut change_reach_bits);
        let needed_passes = self.needed_passes.borrow();
        let needed_passes: &[u8] = &needed_passes;
        for_each_in_parallel(&mut change_reach_bits, &|point_index, bits_of_point| {
            if needed_passes[point_index] == 0 {
                *bits_of_point = 0
            }
        });
        let light_change = LightChange {
            triangles_before_and_after: structure_of_both,
            changed_mesh_structures,
            box_low: change_parameters.box_low_and_ray_reach,
            box_high: change_parameters.box_high_and_least_ray_share,
            change_reach_bits_of_point: change_reach_bits,
            lamp_strengths_change: false,
        };
        (light_change, total_ms)
    }

    fn points_to_test(&self, scene_change: &SceneChange) -> Vec<u32> {
        let needed_passes = self.needed_passes.borrow();
        let needed_passes: &[u8] = &needed_passes;
        let least_needed_passes = scene_change.least_needed_passes;
        let mut point_indices = indices_where(needed_passes.len(), &|point_index| {
            needed_passes[point_index] >= least_needed_passes
        });
        if !scene_change.instances_not_tested.is_empty() {
            point_indices.retain(|&point_index| {
                let skipped_instances = scene_change.instances_not_tested.iter();
                !skipped_instances.clone().any(|&instance_index| {
                    self.point_range_of_instance(instance_index)
                        .contains(&(point_index as usize))
                })
            });
        }
        point_indices
    }

    /// Only the triangles that are in one of the two scene states and not in the other (a wall whose reveal moves, a
    /// tape being laid); all of them where the material or the visibility changed.
    fn changed_triangles(&self, scene_change: &SceneChange) -> ChangedTriangles {
        let (state_before, state_after) = (&scene_change.state_before, &scene_change.state_after);
        let meshes = &self.loaded_scene.scene.meshes;
        let mut changed_triangles = ChangedTriangles {
            box_low: Vec3::splat(f32::MAX),
            box_high: Vec3::splat(f32::MIN),
            structures_before: Vec::new(),
            structures_after: Vec::new(),
            indices: Vec::new(),
            geometries_of_structures: Vec::new(),
            some_let_light_through: false,
            some_change_material: false,
        };
        for (&instance_index, &has_same_materials) in scene_change
            .changed_instances
            .iter()
            .zip(scene_change.has_same_materials)
        {
            let object_index = self.shot.shot_plan.shot_objects.object_of_instance[instance_index];
            let placed_before_and_after = [
                &state_before.placed_structure_of_instance[instance_index],
                &state_after.placed_structure_of_instance[instance_index],
            ];
            let meshes_and_matrices = [
                (
                    state_before.instance_records[instance_index].mesh_index as usize,
                    &state_before.object_states[object_index].matrix,
                ),
                (
                    state_after.instance_records[instance_index].mesh_index as usize,
                    &state_after.object_states[object_index].matrix,
                ),
            ];
            let bits_of_triangles: [Vec<[[u32; 3]; 3]>; 2] =
                if has_same_materials && placed_before_and_after[0].ray_mask == placed_before_and_after[1].ray_mask {
                    meshes_and_matrices.map(|(mesh_index, matrix)| world_triangles_as_bits(&meshes[mesh_index], matrix))
                } else {
                    [vec![], vec![]]
                };
            let known_triangles: [std::collections::HashSet<&[[u32; 3]; 3]>; 2] = [
                bits_of_triangles[0].iter().collect(),
                bits_of_triangles[1].iter().collect(),
            ];
            for before_or_after in 0..2 {
                let mut placed_structure = *placed_before_and_after[before_or_after];
                let (mesh_index, matrix) = meshes_and_matrices[before_or_after];
                let first_index = changed_triangles.indices.len();
                if placed_structure.ray_mask != 0 {
                    for (triangle_index, corners) in meshes[mesh_index].indices.chunks_exact(3).enumerate() {
                        if bits_of_triangles[before_or_after]
                            .get(triangle_index)
                            .is_some_and(|triangle_bits| known_triangles[1 - before_or_after].contains(triangle_bits))
                        {
                            continue;
                        }
                        changed_triangles.indices.extend_from_slice(corners);
                        for &corner_index in corners {
                            let corner_in_world = transform_point(
                                matrix,
                                Vec3::from(meshes[mesh_index].positions[corner_index as usize]),
                            );
                            changed_triangles.box_low = changed_triangles.box_low.min(corner_in_world);
                            changed_triangles.box_high = changed_triangles.box_high.max(corner_in_world);
                        }
                    }
                }
                let triangle_count = (changed_triangles.indices.len() - first_index) / 3;
                if triangle_count == 0 {
                    placed_structure.ray_mask = 0;
                }
                placed_structure.structure_index = changed_triangles.geometries_of_structures.len() as u32;
                let first_vertex = self.shot.mesh_records[mesh_index].first_vertex as usize;
                changed_triangles.geometries_of_structures.push(vec![Geometry {
                    first_vertex,
                    first_index,
                    triangle_count,
                }]);
                changed_triangles.some_let_light_through |= placed_structure.ray_mask & (8 | 32) != 0;
                if !has_same_materials && placed_structure.ray_mask & RAY_MASK_OF_INDIRECT_RAYS != 0 {
                    placed_structure.ray_mask |= 64;
                    changed_triangles.some_change_material = true;
                }
                if before_or_after == 0 {
                    &mut changed_triangles.structures_before
                } else {
                    &mut changed_triangles.structures_after
                }
                .push(placed_structure);
            }
        }
        if changed_triangles.indices.is_empty() {
            // (all hidden: a triangle for the structure's sake, which no ray meets, as the masks are 0)
            changed_triangles.indices.extend([0, 0, 0]);
            changed_triangles.geometries_of_structures[0] = vec![Geometry {
                triangle_count: 1,
                ..Default::default()
            }];
        }
        changed_triangles
    }

    /// The changed objects' own points, where their surface moved or is another mesh: all their rays count as touched.
    fn mark_points_on_moved_surfaces(&self, scene_change: &SceneChange, change_reach_bits: &mut [u8]) {
        const ALL_RAYS: u8 = 15;
        let (state_before, state_after) = (&scene_change.state_before, &scene_change.state_after);
        let shot_objects = &self.shot.shot_plan.shot_objects;
        let point_layout = &self.shot.shot_plan.point_layout;
        for &instance_index in scene_change.changed_instances {
            let object_index = shot_objects.object_of_instance[instance_index];
            let mesh_before = state_before.instance_records[instance_index].mesh_index as usize;
            let mesh_after = state_after.instance_records[instance_index].mesh_index as usize;
            if state_after.placed_structure_of_instance[instance_index].ray_mask == 0 {
                continue;
            }
            let has_new_grid =
                shot_objects.grid_owner_of_mesh[mesh_before] != shot_objects.grid_owner_of_mesh[mesh_after];
            if has_new_grid || state_before.placed_structure_of_instance[instance_index].ray_mask == 0 {
                change_reach_bits[self.point_range_of_instance(instance_index)].fill(ALL_RAYS);
                if self.options.prints_timing {
                    let object_name = &self.loaded_scene.scene.description.objects[object_index].name;
                    eprintln!(
                        "  own points of {object_name}: all {}",
                        point_layout.point_capacity_of_instance[instance_index]
                    );
                }
                continue;
            }
            let (mesh_shape_before, mesh_shape_after) = (
                &self.loaded_scene.scene.meshes[mesh_before],
                &self.loaded_scene.scene.meshes[mesh_after],
            );
            let (matrix_before, matrix_after) = (
                &state_before.object_states[object_index].matrix,
                &state_after.object_states[object_index].matrix,
            );
            let vertex_has_moved: Vec<bool> = mesh_shape_before
                .positions
                .iter()
                .zip(&mesh_shape_after.positions)
                .map(|(position_before, position_after)| {
                    let position_before = transform_point(matrix_before, Vec3::from(*position_before));
                    position_before.distance(transform_point(matrix_after, Vec3::from(*position_after))) > 1e-5
                })
                .collect();
            let mut moved_points: Vec<u32> = Vec::new();
            for (triangle_index, corners) in mesh_shape_before.indices.chunks_exact(3).enumerate() {
                if corners
                    .iter()
                    .any(|&corner_index| vertex_has_moved[corner_index as usize])
                {
                    point_layout.add_points_of_triangle(
                        &self.shot.mesh_records,
                        self.loaded_scene.indices(),
                        point_layout.first_point_of_instance[instance_index],
                        mesh_before,
                        triangle_index,
                        &mut moved_points,
                    );
                }
            }
            moved_points
                .iter()
                .for_each(|&point_index| change_reach_bits[point_index as usize] = ALL_RAYS);
        }
    }
}
