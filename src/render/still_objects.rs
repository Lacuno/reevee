//! The objects that never change in the shot, merged into one ray structure per ray mask. The export's objects are
//! large merged meshes whose boxes all overlap the subject, so that with one structure each every ray walked many of
//! them. Also marks where faces of two objects coincide, so that only there a hit is checked a second time.
use super::*;
use crate::coincident_faces::{CoincidentFaceSearch, FaceMarks, FaceOwner, MovingObject, find_face_marks};

/// The ray structures of the shot, and the material slots of all triangles with their marks.
pub(super) struct RayStructures {
    /// per mesh; of the meshes that only still objects show, a stand-in that no ray asks for
    pub(super) mesh_structures: Vec<RayStructure>,
    /// per group of still objects, with the faces that another object covers, which tell a solid's inside from its
    /// outside. Needed only to place light points, and dropped once none are placed any more
    pub(super) still_groups_with_covered_faces: std::cell::RefCell<Vec<RayStructure>>,
    /// those of the meshes, then per group of still objects one without the faces that another object covers
    pub(super) mesh_and_still_group_structures: Vec<RayStructure>,
    /// per group: the ray mask, and its objects
    pub(super) still_groups: Vec<(u32, Vec<usize>)>,
    /// per triangle its material slot and marks; behind them a word per triangle and bits for the cells where faces
    /// coincide
    pub(super) material_slot_buffer: GpuBuffer,
    pub(super) coincident_cells_start: u32,
    pub(super) coincident_bits_start: u32,
    pub(super) build_ms: f64,
}

impl RayStructures {
    /// The meshes' structures, then the still groups with their covered faces.
    pub(super) fn with_covered_faces(&self) -> Vec<RayStructure> {
        let still_groups = self.still_groups_with_covered_faces.borrow();
        self.mesh_structures
            .iter()
            .chain(still_groups.iter())
            .cloned()
            .collect()
    }
}

/// First vertex, first index, number of triangles: one geometry of a ray structure.

/// What is known of the shot before its ray structures are built.
pub(super) struct StillObjects<'a> {
    pub(super) options: &'a Options,
    pub(super) loaded_scene: &'a LoadedScene,
    pub(super) timeline: &'a Timeline<'a>,
    pub(super) shot_plan: &'a ShotPlan,
    pub(super) mesh_records: &'a [MeshRecord],
    pub(super) base_frame_instances: &'a Instances,
    /// per instance: one of so many with the same mesh that it stays an instance of that mesh's structure
    pub(super) is_kept_as_instance: &'a [bool],
}

impl StillObjects<'_> {
    pub(super) fn build_ray_structures(&self, material_slots: &mut [u16]) -> RayStructures {
        let loaded_scene = self.loaded_scene;
        let objects_by_mask = self.objects_by_ray_mask();
        let (world_positions, group_geometries) = self.world_positions_and_geometries(&objects_by_mask);
        crate::profiler::start_phase("coincident triangles");
        let coincident_faces = self.find_coincident_faces(&objects_by_mask, material_slots);
        let (reduced_indices, geometries_without_covered) =
            self.indices_without_covered_faces(&objects_by_mask, &group_geometries, &coincident_faces);
        coincident_faces.print_counts(self);
        crate::profiler::start_phase("lights and stage tables");
        let position_buffer = loaded_scene.gpu.new_buffer_with(&world_positions);
        let reduced_index_buffer = loaded_scene.gpu.new_buffer_with(&reduced_indices);
        drop((world_positions, reduced_indices));
        let (structure_of_still_group, groups_ms) = loaded_scene.gpu.build_structures(
            &position_buffer,
            &reduced_index_buffer,
            &geometries_without_covered,
            true,
        );
        drop(reduced_index_buffer);
        // a group without a covered face is the same with and without them
        let has_no_covered_face: Vec<bool> = objects_by_mask
            .values()
            .map(|group_objects| {
                !group_objects
                    .iter()
                    .any(|&object_index| coincident_faces.has_covered_faces(object_index, self))
            })
            .collect();
        let geometries_with_covered: Vec<Vec<Geometry>> = group_geometries
            .iter()
            .zip(&has_no_covered_face)
            .filter(|(_, has_no_covered_face)| !**has_no_covered_face)
            .map(|(geometries, _)| geometries.clone())
            .collect();
        let (mut structures_with_covered, _) = loaded_scene.gpu.build_structures(
            &position_buffer,
            &loaded_scene.index_buffer,
            &geometries_with_covered,
            false,
        );
        let still_groups_with_covered_faces: Vec<RayStructure> = has_no_covered_face
            .iter()
            .zip(&structure_of_still_group)
            .map(|(&is_same_structure, structure)| {
                if is_same_structure {
                    structure.clone()
                } else {
                    structures_with_covered.remove(0)
                }
            })
            .collect();
        eprintln!(
            "static objects merged: {} objects into {} BLAS (by ray mask), {:.1} ms GPU",
            objects_by_mask
                .values()
                .map(|group_objects| group_objects.len())
                .sum::<usize>(),
            structure_of_still_group.len(),
            groups_ms
        );
        loaded_scene.log_memory("merged BLAS");
        let (mesh_structures, meshes_ms) = self.build_mesh_structures(&structure_of_still_group);
        loaded_scene.log_memory("BLAS per mesh");
        let triangle_slot_count = material_slots.len() as u32;
        RayStructures {
            mesh_and_still_group_structures: mesh_structures
                .iter()
                .chain(structure_of_still_group.iter())
                .cloned()
                .collect(),
            mesh_structures,
            still_groups_with_covered_faces: std::cell::RefCell::new(still_groups_with_covered_faces),
            still_groups: objects_by_mask.into_iter().collect(),
            material_slot_buffer: coincident_faces.material_slot_buffer,
            coincident_cells_start: triangle_slot_count / 2,
            coincident_bits_start: triangle_slot_count / 2 + triangle_slot_count,
            build_ms: groups_ms + meshes_ms,
        }
    }

    fn is_merged(&self, instance_index: usize) -> bool {
        let object_index = self.shot_plan.shot_objects.object_of_instance[instance_index];
        !self.timeline.is_changing_object[object_index]
            && self.base_frame_instances.placed_structure_of_instance[instance_index].ray_mask != 0
            && !self.is_kept_as_instance[instance_index]
    }

    /// Ray mask -> the still objects with it.
    fn objects_by_ray_mask(&self) -> std::collections::BTreeMap<u32, Vec<usize>> {
        let mut objects_by_mask: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
        for (instance_index, &object_index) in self.shot_plan.shot_objects.object_of_instance.iter().enumerate() {
            if self.is_merged(instance_index) {
                let ray_mask = self.base_frame_instances.placed_structure_of_instance[instance_index].ray_mask;
                objects_by_mask.entry(ray_mask).or_default().push(object_index);
            }
        }
        objects_by_mask
    }

    /// The vertices of all merged objects in world space, and per group where each object's geometry lies.
    fn world_positions_and_geometries(
        &self,
        objects_by_mask: &std::collections::BTreeMap<u32, Vec<usize>>,
    ) -> (Vec<[f32; 3]>, Vec<Vec<Geometry>>) {
        let shot_objects = &self.shot_plan.shot_objects;
        let mut world_positions: Vec<[f32; 3]> = Vec::new();
        let mut group_geometries: Vec<Vec<Geometry>> = Vec::new();
        for group_objects in objects_by_mask.values() {
            let mut geometries = Vec::new();
            for object_index in group_objects {
                let mesh_index = shot_objects.base_frame_meshes[shot_objects.instance_of_object[object_index]];
                let mesh_record = &self.mesh_records[mesh_index];
                geometries.push(Geometry {
                    first_vertex: world_positions.len(),
                    first_index: mesh_record.first_index as usize,
                    triangle_count: mesh_record.triangle_count as usize,
                });
                let matrix = &shot_objects.base_frame_object_states[*object_index].matrix;
                let positions = &self.loaded_scene.scene.meshes[mesh_index].positions;
                world_positions.extend(
                    positions
                        .iter()
                        .map(|position| <[f32; 3]>::from(transform_point(matrix, Vec3::from(*position)))),
                );
            }
            group_geometries.push(geometries);
        }
        (world_positions, group_geometries)
    }

    fn triangle_count_of(&self, instances: impl Iterator<Item = usize>) -> usize {
        instances
            .map(|instance_index| {
                self.loaded_scene.scene.meshes[self.shot_plan.shot_objects.base_frame_meshes[instance_index]]
                    .indices
                    .len()
                    / 3
            })
            .sum()
    }

    /// Where on which triangles a hit needs a second query (coincident_faces.rs), as bits 12 to 15 of their material
    /// slots. An object that moves is not looked at here: all its hits are checked (bit 30 of `material_count_and_hit_bits`), or its
    /// places are known. Taken from the base frame and all of tracks.json, so it is the same in any run.
    fn find_coincident_faces(
        &self,
        objects_by_mask: &std::collections::BTreeMap<u32, Vec<usize>>,
        material_slots: &mut [u16],
    ) -> CoincidentFaces {
        let started_at = Instant::now();
        let (loaded_scene, mesh_records, shot_objects, shot_motion) = (
            self.loaded_scene,
            self.mesh_records,
            &self.shot_plan.shot_objects,
            &self.shot_plan.shot_motion,
        );
        let meshes = &loaded_scene.scene.meshes;
        let prints_coincident_objects = std::env::var("REEVEE_TIE_LIST").is_ok();
        let gets_marks = |instance_index: usize| {
            shot_motion.uses_coincidence_marks
                && !shot_motion.is_moving_object[shot_objects.object_of_instance[instance_index]]
        };
        let still_triangle_count = self.triangle_count_of(
            (0..shot_objects.object_of_instance.len()).filter(|&instance_index| gets_marks(instance_index)),
        );
        // (all their room at once: a list that grows is there twice for a moment)
        let mut triangles: Vec<[Vec3; 3]> = Vec::with_capacity(still_triangle_count);
        let mut scene_triangle_indices: Vec<u32> = Vec::with_capacity(still_triangle_count);
        // per triangle: its instance, and its group's number + 1 if it may be left out of the rays' geometry (0: may
        // not)
        let mut face_owners: Vec<FaceOwner> = Vec::with_capacity(still_triangle_count);
        let mut first_triangle_of_object: std::collections::HashMap<usize, usize> = Default::default();
        for (instance_index, &object_index) in shot_objects.object_of_instance.iter().enumerate() {
            if !gets_marks(instance_index) {
                continue;
            }
            let mesh = &meshes[shot_objects.base_frame_meshes[instance_index]];
            let first_triangle = mesh_records[shot_objects.base_frame_meshes[instance_index]].first_triangle;
            let ray_mask = self.base_frame_instances.placed_structure_of_instance[instance_index].ray_mask;
            let is_solid = self.base_frame_instances.instance_records[instance_index].material_count_and_hit_bits
                & 0x8000_0000
                == 0;
            let may_be_left_out = !self.timeline.is_changing_object[object_index]
                && is_solid
                && !self.is_kept_as_instance[instance_index];
            let group_index = objects_by_mask
                .keys()
                .position(|&group_mask| group_mask == ray_mask)
                .filter(|_| may_be_left_out)
                .map_or(0, |group_index| group_index as u32 + 1);
            first_triangle_of_object.insert(object_index, triangles.len());
            face_owners.resize(
                triangles.len() + mesh.indices.len() / 3,
                FaceOwner {
                    instance_index: instance_index as u32,
                    group_index,
                },
            );
            triangles.extend(world_triangles(
                mesh,
                &shot_objects.base_frame_object_states[object_index].matrix,
            ));
            scene_triangle_indices
                .extend((0..mesh.indices.len() as u32 / 3).map(|triangle_index| first_triangle + triangle_index));
        }
        if prints_coincident_objects {
            for (place_index, places_of_mesh) in shot_motion.places_of_moving_meshes.iter().enumerate() {
                let object_name = &loaded_scene.scene.description.objects[places_of_mesh.object_index].name;
                eprintln!(
                    "  mover {place_index} = {object_name} ({})",
                    meshes[places_of_mesh.mesh_index].name
                );
            }
        }
        let moving_meshes: Vec<MovingObject> = shot_motion
            .places_of_moving_meshes
            .iter()
            .map(|places_of_mesh| {
                let mesh_record = &mesh_records[places_of_mesh.mesh_index];
                scene_triangle_indices.extend(
                    (0..mesh_record.triangle_count).map(|triangle_index| mesh_record.first_triangle + triangle_index),
                );
                let squared_stretch_of =
                    |matrix: &Matrix| rotation_and_scale_of(matrix).transpose() * rotation_and_scale_of(matrix);
                let first_squared_stretch = squared_stretch_of(&places_of_mesh.place_matrices[0]);
                MovingObject {
                    triangles_of_place: places_of_mesh
                        .place_matrices
                        .iter()
                        .map(|matrix| world_triangles(&meshes[places_of_mesh.mesh_index], matrix).collect())
                        .collect(),
                    is_rigid: places_of_mesh
                        .place_matrices
                        .iter()
                        .all(|matrix| squared_stretch_of(matrix).abs_diff_eq(first_squared_stretch, 1e-5)),
                }
            })
            .collect();
        if prints_coincident_objects {
            for (instance_index, &object_index) in shot_objects.object_of_instance.iter().enumerate() {
                eprintln!(
                    "  #{instance_index} {}",
                    loaded_scene.scene.description.objects[object_index].name
                );
            }
        }
        let mut coincidence_marks = find_face_marks(CoincidentFaceSearch {
            triangles: &triangles,
            owners: &face_owners,
            leaves_out_covered: !self.options.has_debug_word("tie-keep"),
            movers: &moving_meshes,
            places_seen_together: &shot_motion.place_pairs_seen_together,
        });
        drop((triangles, face_owners, moving_meshes));
        let cells_of_triangles = write_marks(material_slots, &coincidence_marks, &scene_triangle_indices);
        // behind the slots, from the next word on: a word per triangle (Marks::cells), then the cells' bits
        let slot_word_count = material_slots.len() / 2;
        let material_slot_buffer = loaded_scene.gpu.new_shared_buffer(
            material_slots.len() * 2 + (cells_of_triangles.len() + coincidence_marks.cell_bits.len()) * 4,
        );
        Gpu::write_buffer(&material_slot_buffer, material_slots);
        Gpu::write_buffer_at(&material_slot_buffer, slot_word_count, &cells_of_triangles);
        Gpu::write_buffer_at(
            &material_slot_buffer,
            slot_word_count + cells_of_triangles.len(),
            &coincidence_marks.cell_bits,
        );
        (
            coincidence_marks.rim_class_and_mark_of_triangle,
            coincidence_marks.cell_locations,
        ) = Default::default();
        CoincidentFaces {
            coincidence_marks,
            still_triangle_count,
            first_triangle_of_object,
            material_slot_buffer,
            started_at,
        }
    }

    /// The indices of the merged objects, where a face that another object covers is a triangle without an area, so
    /// that the others keep their numbers; and per group where each object's geometry lies.
    fn indices_without_covered_faces(
        &self,
        objects_by_mask: &std::collections::BTreeMap<u32, Vec<usize>>,
        group_geometries: &[Vec<Geometry>],
        coincident_faces: &CoincidentFaces,
    ) -> (Vec<u32>, Vec<Vec<Geometry>>) {
        let all_instances = 0..self.shot_plan.shot_objects.object_of_instance.len();
        let merged_triangle_count =
            self.triangle_count_of(all_instances.filter(|&instance_index| self.is_merged(instance_index)));
        let scene_indices = self.loaded_scene.indices();
        let mut reduced_indices: Vec<u32> = Vec::with_capacity(3 * merged_triangle_count);
        let mut reduced_group_geometries: Vec<Vec<Geometry>> = Vec::new();
        for (group_objects, geometries) in objects_by_mask.values().zip(group_geometries) {
            let mut reduced_geometries = Vec::with_capacity(geometries.len());
            for (object_index, geometry) in group_objects.iter().zip(geometries) {
                let first_reduced_index = reduced_indices.len();
                let first_index = geometry.first_index;
                reduced_indices
                    .extend_from_slice(&scene_indices[first_index..first_index + geometry.triangle_count * 3]);
                for triangle_index in 0..geometry.triangle_count {
                    if coincident_faces.is_covered(*object_index, triangle_index) {
                        reduced_indices[first_reduced_index + triangle_index * 3 + 1] =
                            reduced_indices[first_reduced_index + triangle_index * 3];
                        reduced_indices[first_reduced_index + triangle_index * 3 + 2] =
                            reduced_indices[first_reduced_index + triangle_index * 3];
                    }
                }
                reduced_geometries.push(Geometry {
                    first_index: first_reduced_index,
                    ..*geometry
                });
            }
            reduced_group_geometries.push(reduced_geometries);
        }
        (reduced_indices, reduced_group_geometries)
    }

    /// A mesh gets a structure of its own only where an object that moves or changes shows it. The others are in the
    /// merged ones alone and get the first of those as a stand-in. Out: one structure per mesh, and the GPU's ms.
    fn build_mesh_structures(&self, structure_of_still_group: &[RayStructure]) -> (Vec<RayStructure>, f64) {
        let loaded_scene = self.loaded_scene;
        let mut needs_own_structure = vec![structure_of_still_group.is_empty(); self.mesh_records.len()];
        for (instance_index, instance_meshes) in self.shot_plan.shot_objects.meshes_of_instance.iter().enumerate() {
            if !self.is_merged(instance_index) {
                instance_meshes
                    .iter()
                    .for_each(|&mesh_index| needs_own_structure[mesh_index] = true);
            }
        }
        let geometries: Vec<Vec<Geometry>> = loaded_scene
            .mesh_geometries
            .iter()
            .zip(&needs_own_structure)
            .filter(|(_, needs_own_structure)| **needs_own_structure)
            .map(|(geometry, _)| vec![*geometry])
            .collect();
        let (own_structures, build_ms) = loaded_scene.gpu.build_structures(
            &loaded_scene.position_buffer,
            &loaded_scene.index_buffer,
            &geometries,
            true,
        );
        let mut own_structures = own_structures.into_iter();
        let mesh_structures = needs_own_structure
            .iter()
            .map(|&needs_own_structure| {
                if needs_own_structure {
                    own_structures.next().unwrap()
                } else {
                    structure_of_still_group[0].clone()
                }
            })
            .collect();
        (mesh_structures, build_ms)
    }
}

/// Where faces of two objects coincide.
struct CoincidentFaces {
    coincidence_marks: FaceMarks,
    still_triangle_count: usize,
    /// object -> its first triangle in `marks`
    first_triangle_of_object: std::collections::HashMap<usize, usize>,
    material_slot_buffer: GpuBuffer,
    started_at: Instant,
}
impl CoincidentFaces {
    fn is_covered(&self, object_index: usize, triangle_index: usize) -> bool {
        self.first_triangle_of_object
            .get(&object_index)
            .is_some_and(|first_triangle| self.coincidence_marks.is_covered[first_triangle + triangle_index])
    }
    fn has_covered_faces(&self, object_index: usize, still_objects: &StillObjects) -> bool {
        let shot_objects = &still_objects.shot_plan.shot_objects;
        let mesh_index = shot_objects.base_frame_meshes[shot_objects.instance_of_object[&object_index]];
        (0..still_objects.mesh_records[mesh_index].triangle_count as usize)
            .any(|triangle_index| self.is_covered(object_index, triangle_index))
    }
    fn print_counts(&self, still_objects: &StillObjects) {
        let (coincidence_marks, shot_motion) = (&self.coincidence_marks, &still_objects.shot_plan.shot_motion);
        let count_objects_where = |is_counted: &dyn Fn(usize) -> bool| {
            let objects = still_objects.shot_plan.shot_objects.object_of_instance.iter();
            objects.filter(|&&object_index| is_counted(object_index)).count()
        };
        eprintln!(
            "coincident: {} faces covered by another object's are left out; {} of {} still triangles marked ({} \
             touching pairs, {} KB of cells), {} moving objects ({} places) looked at, {} checked always, {:.0} ms CPU",
            coincidence_marks
                .is_covered
                .iter()
                .filter(|&&is_covered| is_covered)
                .count(),
            coincidence_marks.marked_count,
            self.still_triangle_count,
            coincidence_marks.pair_count,
            coincidence_marks.cell_bits.len() / 256,
            count_objects_where(&|object_index| shot_motion.is_moving_object[object_index]
                && !shot_motion.needs_coincidence_check[object_index]),
            shot_motion
                .places_of_moving_meshes
                .iter()
                .map(|places_of_mesh| places_of_mesh.place_matrices.len())
                .sum::<usize>(),
            count_objects_where(&|object_index| shot_motion.needs_coincidence_check[object_index]),
            self.started_at.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// Writes the marks into the bits 12 to 15 of the material slots. Out: per triangle of the scene the word for its
/// cells. A mesh that several objects show gets the widest rim, and is marked as a whole if one of them is.
fn write_marks(material_slots: &mut [u16], coincidence_marks: &FaceMarks, scene_triangle_indices: &[u32]) -> Vec<u32> {
    const SLOT_BITS: u16 = 0xfff;
    const RIM_BITS: u16 = 0x7000;
    const WHOLE_TRIANGLE_BIT: u16 = 0x8000;
    let mut is_marked_before = vec![false; material_slots.len()];
    let mut cells_word_of_triangle = vec![0u32; material_slots.len()];
    for ((&new_mark_bits, &triangle_index), &cells_word) in coincidence_marks
        .rim_class_and_mark_of_triangle
        .iter()
        .zip(scene_triangle_indices)
        .zip(&coincidence_marks.cell_locations)
    {
        let triangle_index = triangle_index as usize;
        let material_slot = &mut material_slots[triangle_index];
        let mark_bits_before = if is_marked_before[triangle_index] {
            *material_slot
        } else {
            RIM_BITS
        };
        cells_word_of_triangle[triangle_index] = if is_marked_before[triangle_index] {
            0
        } else {
            cells_word
        };
        is_marked_before[triangle_index] = true;
        *material_slot = (*material_slot & SLOT_BITS)
            | (mark_bits_before & RIM_BITS).min(new_mark_bits & RIM_BITS)
            | ((mark_bits_before | new_mark_bits) & WHOLE_TRIANGLE_BIT);
    }
    cells_word_of_triangle
}

fn world_triangles<'a>(mesh: &'a crate::scene::Mesh, matrix: &Matrix) -> impl Iterator<Item = [Vec3; 3]> + 'a {
    let corners: Vec<Vec3> = mesh
        .positions
        .iter()
        .map(|corner| transform_point(matrix, Vec3::from(*corner)))
        .collect();
    mesh.indices
        .chunks_exact(3)
        .map(move |triangle| [0, 1, 2].map(|corner_index| corners[triangle[corner_index] as usize]))
}
