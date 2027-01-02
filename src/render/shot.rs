//! The shot as a whole, once, before its first light: which objects it shows, the base frame (the middle frame, for
//! which the light is worked out first), where the light points lie, and what moves. In: the scene and the options.
//! Out: `ShotPlan`, the same for every run of a shot, whichever frames are asked for. "Instance" is the number of an
//! object among those that are ever shown with a mesh.
use super::*;

/// The shot as a whole: its objects, where each stands in the base frame, and the light points' places.
pub(super) struct ShotPlan {
    pub(super) shot_objects: ShotObjects,
    pub(super) mesh_facts: ShotFacts,
    pub(super) point_layout: PointLayout,
    pub(super) point_count: usize,
    /// per triangle: where its points start in its instance's block; its rows of points and its kind of solid
    pub(super) triangle_grids: Vec<[u32; 2]>,
    pub(super) triangle_grid_buffer: GpuBuffer,
    /// --debug no-place: points stay where they are, also inside solids
    pub(super) leaves_points_in_solids: bool,
    pub(super) point_buffer: GpuBuffer,
    /// groups of neighbouring points, as the base frame's meshes have them
    pub(super) base_frame_sample_groups: Vec<SampleGroup>,
    pub(super) shot_motion: ShotMotion,
}

/// The objects that the shot ever shows, and how they stand in the base frame.
pub(super) struct ShotObjects {
    pub(super) base_frame_number: i32,
    pub(super) object_of_instance: Vec<usize>,
    pub(super) instance_of_object: std::collections::HashMap<usize, usize>,
    pub(super) base_frame_object_states: Vec<ObjectState>,
    /// per instance: its mesh in the base frame
    pub(super) base_frame_meshes: Vec<usize>,
    /// per instance: an object that the base frame does not show. No camera was asked about its points there, so they
    /// are looked at when it is shown, as those of every other mesh are
    pub(super) hidden_at_base_frame: Vec<bool>,
    /// per instance: every mesh that it shows in the shot, the base frame's first
    pub(super) meshes_of_instance: Vec<Vec<usize>>,
    /// per mesh: the mesh whose grid of light points it uses. A deformed copy, with the same triangles, uses the base
    /// mesh's
    pub(super) grid_owner_of_mesh: Vec<usize>,
    /// every object shows meshes with one and the same grid of points in the whole shot (an empty mesh in between
    /// counts as another)
    pub(super) every_object_keeps_its_point_grid: bool,
}

/// What moves in the shot.
pub(super) struct ShotMotion {
    /// per instance: it only rattles, never further than --cache-attach from its place in the base frame, so the stored
    /// light leaves it there
    pub(super) is_attached_instance: Vec<bool>,
    /// per object: ever in another place or shape than in the base frame (a change of material or visibility is none)
    pub(super) is_moving_object: Vec<bool>,
    /// where faces of two objects coincide is looked up once and marked (--debug tie-old: every hit is checked)
    pub(super) uses_coincidence_marks: bool,
    /// per object: every hit on it is checked for a second face at the same place. Only where it shares a mesh with
    /// another one or has too many places to look at
    pub(super) needs_coincidence_check: Vec<bool>,
    pub(super) places_of_moving_meshes: Vec<PlacesOfMesh>,
    /// pairs of places (entry of `places`, number of the place) that are ever in the picture together
    pub(super) place_pairs_seen_together: Vec<[(usize, usize); 2]>,
}

/// Where an object that moves stands with one of its meshes over the whole shot.
pub(super) struct PlacesOfMesh {
    pub(super) object_index: usize,
    pub(super) mesh_index: usize,
    pub(super) place_matrices: Vec<Matrix>,
}

/// Plans the shot. Writes into `mesh_records` which grid of points each mesh has.
pub(super) fn plan_shot(
    options: &Options,
    loaded_scene: &LoadedScene,
    timeline: &Timeline,
    mesh_records: &mut [MeshRecord],
    mesh_record_buffer: &GpuBuffer,
) -> Result<ShotPlan, String> {
    let shot_objects = find_objects(loaded_scene, timeline, mesh_records)?;
    loaded_scene.log_memory("before layout");
    let layout_started_at = Instant::now();
    let (mesh_facts, point_layout, point_spacing_m) =
        lay_out_points(options, loaded_scene, mesh_records, &shot_objects);
    let point_count = point_layout.point_count;
    let stands_still =
        |instance_index: &usize| !timeline.is_changing_object[shot_objects.object_of_instance[*instance_index]];
    crate::memory_need::check_shot_fits_memory(
        &loaded_scene.gpu.device,
        &crate::memory_need::ShotSize {
            light_points: if options.ignores_stored_light { 0 } else { point_count },
            light_passes: 1 + options.bounce_count.max(1) as usize,
            lamp_slots: loaded_scene.lamps_and_changes.lamp_slot_count,
            placed_triangles: (0..shot_objects.base_frame_meshes.len())
                .filter(stands_still)
                .map(|instance_index| {
                    mesh_records[shot_objects.base_frame_meshes[instance_index]].triangle_count as usize
                })
                .sum(),
            pixels: loaded_scene.pixel_count(),
            takes_pictures_from_others: options.tween_group > 1,
            light_changes: timeline.is_changing_object.contains(&true),
            keeps_late_rays: has_only_rectangle_lamps(&loaded_scene.scene.description)
                && loaded_scene.material_graphs.is_some(),
        },
    )?;
    print_layout(
        loaded_scene,
        mesh_records,
        &shot_objects,
        &mesh_facts,
        &point_layout,
        point_spacing_m,
        layout_started_at,
    );
    for (mesh_index, mesh_record) in mesh_records.iter_mut().enumerate() {
        let is_two_sided = point_layout.is_two_sided[mesh_index];
        mesh_record.has_points_at_vertices = point_layout.has_points_at_vertices[mesh_index] as u32;
        mesh_record.is_two_sided = is_two_sided as u32;
        mesh_record.point_count_of_one_side = if is_two_sided {
            point_layout.point_count_of_mesh[mesh_index] / 2
        } else {
            0
        };
    }
    Gpu::write_buffer(mesh_record_buffer, mesh_records);
    let triangle_grids =
        triangle_grids_with_solids(loaded_scene, mesh_records, &shot_objects, &mesh_facts, &point_layout);
    let triangle_grid_buffer = loaded_scene.gpu.new_buffer_with(&triangle_grids);
    // written object by object into the Metal buffer (as one list first, it cost 550 MB more for a moment)
    let leaves_points_in_solids = options.has_debug_word("no-place");
    let point_buffer = loaded_scene.gpu.new_shared_buffer(if options.ignores_stored_light {
        16
    } else {
        point_count * 16
    });
    if !options.ignores_stored_light {
        for (instance_index, &base_frame_mesh) in shot_objects.base_frame_meshes.iter().enumerate() {
            let object_index = shot_objects.object_of_instance[instance_index];
            let instance_points = point_layout.point_records_of_instance(
                &mesh_facts,
                mesh_records,
                &shot_objects.grid_owner_of_mesh,
                instance_index,
                base_frame_mesh,
                timeline.is_changing_object[object_index] && !leaves_points_in_solids,
            );
            Gpu::write_buffer_at(
                &point_buffer,
                point_layout.first_point_of_instance[instance_index] as usize,
                &instance_points,
            );
        }
    }
    loaded_scene.log_memory("points");
    let base_frame_sample_groups = sample_groups(
        &point_layout,
        mesh_records,
        &shot_objects.base_frame_meshes,
        number_from_environment("REEVEE_REP_GROUP", POINTS_IN_SAMPLE_GROUP as f32) as u32,
    );
    let shot_motion = find_motion(options, loaded_scene, timeline, mesh_records, &shot_objects);
    Ok(ShotPlan {
        shot_objects,
        mesh_facts,
        point_layout,
        point_count,
        triangle_grids,
        triangle_grid_buffer,
        leaves_points_in_solids,
        point_buffer,
        base_frame_sample_groups,
        shot_motion,
    })
}

/// Chooses the base frame, the middle one of the shot, and finds every object and mesh that the shot shows.
fn find_objects(
    loaded_scene: &LoadedScene,
    timeline: &Timeline,
    mesh_records: &[MeshRecord],
) -> Result<ShotObjects, String> {
    let has_triangles =
        |mesh_index: usize| mesh_index < mesh_records.len() && mesh_records[mesh_index].triangle_count > 0;
    let mut meshes_of_object: Vec<std::collections::BTreeSet<usize>> =
        vec![Default::default(); loaded_scene.scene.description.objects.len()];
    for (object_index, object_state) in timeline.unanimated_object_states.iter().enumerate() {
        if let Some(mesh_index) = object_state.mesh_index {
            meshes_of_object[object_index].insert(mesh_index);
        }
    }
    for track in &loaded_scene.scene.tracks {
        for object_change in &track.objects {
            if let (Some(mesh_index), true) = (
                object_change.mesh_index,
                object_change.object_index < loaded_scene.scene.description.objects.len(),
            ) {
                meshes_of_object[object_change.object_index].insert(mesh_index);
            }
        }
    }
    let object_of_instance: Vec<usize> = (0..loaded_scene.scene.description.objects.len())
        .filter(|&object_index| {
            meshes_of_object[object_index]
                .iter()
                .any(|&mesh_index| has_triangles(mesh_index))
        })
        .collect();
    let mut frame_numbers: Vec<i32> = loaded_scene
        .scene
        .tracks
        .iter()
        .map(|track| track.frame_number)
        .collect();
    frame_numbers.sort_unstable();
    let Some(&base_frame_number) = frame_numbers.get(frame_numbers.len() / 2) else {
        return Err("tracks.json has no frames".into());
    };
    let base_frame_track = loaded_scene
        .scene
        .tracks
        .iter()
        .find(|track| track.frame_number == base_frame_number)
        .unwrap();
    let mut base_frame_object_states = timeline.object_states_at(base_frame_track);
    let base_frame_meshes: Vec<usize> = object_of_instance
        .iter()
        .map(|&object_index| {
            base_frame_object_states[object_index]
                .mesh_index
                .filter(|&mesh_index| has_triangles(mesh_index))
                .unwrap_or_else(|| {
                    let mut object_meshes = meshes_of_object[object_index].iter();
                    *object_meshes.find(|&&mesh_index| has_triangles(mesh_index)).unwrap()
                })
        })
        .collect();
    for (&object_index, &base_frame_mesh) in object_of_instance.iter().zip(&base_frame_meshes) {
        if base_frame_object_states[object_index].mesh_index != Some(base_frame_mesh) {
            base_frame_object_states[object_index].mesh_index = Some(base_frame_mesh);
            base_frame_object_states[object_index].is_visible = false;
        }
    }
    let mut grid_owner_of_mesh: Vec<usize> = (0..mesh_records.len()).collect();
    for (&object_index, &base_frame_mesh) in object_of_instance.iter().zip(&base_frame_meshes) {
        for &mesh_index in &meshes_of_object[object_index] {
            if mesh_index != base_frame_mesh
                && mesh_index < mesh_records.len()
                && grid_owner_of_mesh[mesh_index] == mesh_index
                && grid_owner_of_mesh[base_frame_mesh] == base_frame_mesh
                && mesh_records[mesh_index].triangle_count == mesh_records[base_frame_mesh].triangle_count
                && mesh_records[mesh_index].vertex_count == mesh_records[base_frame_mesh].vertex_count
                && loaded_scene.scene.meshes[mesh_index].indices == loaded_scene.scene.meshes[base_frame_mesh].indices
            {
                grid_owner_of_mesh[mesh_index] = base_frame_mesh;
            }
        }
    }
    let every_object_keeps_its_point_grid =
        object_of_instance
            .iter()
            .zip(&base_frame_meshes)
            .all(|(&object_index, &base_frame_mesh)| {
                meshes_of_object[object_index].iter().all(|&mesh_index| {
                    mesh_index < mesh_records.len()
                        && grid_owner_of_mesh[mesh_index] == grid_owner_of_mesh[base_frame_mesh]
                })
            });
    let meshes_of_instance: Vec<Vec<usize>> = object_of_instance
        .iter()
        .zip(&base_frame_meshes)
        .map(|(&object_index, &base_frame_mesh)| {
            let other_meshes = meshes_of_object[object_index].iter().copied();
            let mut object_meshes = vec![base_frame_mesh];
            object_meshes
                .extend(other_meshes.filter(|&mesh_index| mesh_index != base_frame_mesh && has_triangles(mesh_index)));
            object_meshes
        })
        .collect();
    Ok(ShotObjects {
        base_frame_number,
        instance_of_object: object_of_instance
            .iter()
            .enumerate()
            .map(|(instance_index, &object_index)| (object_index, instance_index))
            .collect(),
        hidden_at_base_frame: object_of_instance
            .iter()
            .map(|&object_index| !base_frame_object_states[object_index].is_visible)
            .collect(),
        object_of_instance,
        base_frame_object_states,
        base_frame_meshes,
        meshes_of_instance,
        grid_owner_of_mesh,
        every_object_keeps_its_point_grid,
    })
}

/// Chooses how far the light points lie apart, so that they fit the budget (--cache-budget).
/// Out: what the layout rests on, the layout, and the distance near the subject in metres.
fn lay_out_points(
    options: &Options,
    loaded_scene: &LoadedScene,
    mesh_records: &[MeshRecord],
    shot_objects: &ShotObjects,
) -> (ShotFacts, PointLayout, f32) {
    let grid_owner_of_mesh = &shot_objects.grid_owner_of_mesh;
    let mut objects_using_grid: Vec<Vec<usize>> = vec![vec![]; mesh_records.len()];
    for (&object_index, object_meshes) in shot_objects
        .object_of_instance
        .iter()
        .zip(&shot_objects.meshes_of_instance)
    {
        for &mesh_index in object_meshes
            .iter()
            .filter(|&&mesh_index| grid_owner_of_mesh[mesh_index] == mesh_index)
        {
            objects_using_grid[mesh_index].push(object_index);
        }
    }
    let unanimated_materials = &loaded_scene.unanimated_materials;
    // what light can pass in any frame of the shot
    let lets_light_through: Vec<bool> = unanimated_materials
        .lets_light_through
        .iter()
        .enumerate()
        .map(|(material_index, record_lets_through)| {
            let graph_lets_through = || {
                material_index < loaded_scene.scene.description.materials.len()
                    && loaded_scene
                        .material_graphs
                        .as_ref()
                        .is_some_and(|graphs| graphs.lets_light_through(material_index))
            };
            *record_lets_through
                || unanimated_materials.records[material_index].transmission > 0.0
                || graph_lets_through()
        })
        .collect();
    let hides_back_faces: Vec<bool> = unanimated_materials
        .records
        .iter()
        .map(|material_record| material_record.flags & MF_CULLS_BACK != 0)
        .collect();
    let mesh_facts = gather_shot_facts(MeshStudy {
        scene: &loaded_scene.scene,
        normals: loaded_scene.normals(),
        mesh_records,
        base_frame_object_states: &shot_objects.base_frame_object_states,
        object_of_instance: &shot_objects.object_of_instance,
        objects_showing_mesh: &objects_using_grid,
        largest_subject_m: options.largest_subject_m,
        picture_size: (loaded_scene.width, loaded_scene.height),
        lets_light_through: &lets_light_through,
        hides_back_faces: &hides_back_faces,
    });
    let layout_with = |point_spacing_m: f32, every_triangle_counts_the_same: bool, widest_cell_share: f32| {
        PointLayout::new(
            &mesh_facts,
            mesh_records,
            grid_owner_of_mesh,
            &shot_objects.meshes_of_instance,
            GridFineness {
                point_spacing_m,
                ignores_triangle_area: every_triangle_counts_the_same,
                widest_cell_share,
            },
        )
    };
    let mut point_spacing_m = options.point_spacing_m;
    let mut point_layout = layout_with(point_spacing_m, true, f32::MAX);
    for _ in 0..8 {
        if point_layout.point_count <= options.light_point_budget {
            break;
        }
        point_spacing_m *= (point_layout.point_count as f32 / options.light_point_budget as f32)
            .sqrt()
            .max(1.1);
        point_layout = layout_with(point_spacing_m, true, f32::MAX);
    }
    // The budget is met by the plain rule for meshes with points at their vertices; the 0.3 to 0.5 million points of
    // the finer rule come on top. Counted in, they made the cells of a test shot 8.1 cm instead of 7.4, and the shifted
    // points left dark dabs at the foot of a wall. (--debug vtx-mean: the plain rule alone)
    let every_triangle_counts_the_same = options.has_debug_word("vtx-mean");
    if !every_triangle_counts_the_same {
        point_layout = layout_with(point_spacing_m, false, f32::MAX);
    }
    // No cell wider than this part of the picture where a camera comes close, for up to MOST_POINTS_NEAR_CAMERAS points
    // more: 0.7 m from a wall, cells of 6.5 cm were 270 pixels wide. REEVEE_NEAR_CELL=0 turns it off.
    let widest_cell_share = number_from_environment("REEVEE_NEAR_CELL", 1.0 / 64.0);
    if widest_cell_share > 0.0 {
        let (count_without_limit, mut widest_cell_share) = (point_layout.point_count, widest_cell_share);
        for _ in 0..12 {
            let finer_layout = layout_with(point_spacing_m, every_triangle_counts_the_same, widest_cell_share);
            if finer_layout.point_count <= count_without_limit + MOST_POINTS_NEAR_CAMERAS {
                eprintln!(
                    "cache: cells at most 1/{:.0} of the picture wide: {} points more",
                    1.0 / widest_cell_share,
                    finer_layout.point_count - count_without_limit
                );
                point_layout = finer_layout;
                break;
            }
            widest_cell_share *= 1.4;
        }
    }
    (mesh_facts, point_layout, point_spacing_m)
}

fn print_layout(
    loaded_scene: &LoadedScene,
    mesh_records: &[MeshRecord],
    shot_objects: &ShotObjects,
    mesh_facts: &ShotFacts,
    point_layout: &PointLayout,
    point_spacing_m: f32,
    layout_started_at: Instant,
) {
    let mut point_counts_of_meshes: Vec<(u64, usize)> = shot_objects
        .base_frame_meshes
        .iter()
        .map(|&mesh_index| (point_layout.point_count_of_mesh[mesh_index] as u64, mesh_index))
        .collect();
    point_counts_of_meshes.sort_unstable_by(|a, b| b.cmp(a));
    eprintln!(
        "cache: key stage = frame {base_frame}; subject box {:?}..{:?} m",
        mesh_facts.subject_bounds[0].to_array().map(|metres| metres.round()),
        mesh_facts.subject_bounds[1].to_array().map(|metres| metres.round()),
        base_frame = shot_objects.base_frame_number
    );
    eprintln!(
        "cache: largest blocks {}",
        point_counts_of_meshes
            .iter()
            .take(4)
            .map(|(mesh_point_count, mesh_index)| format!(
                "{}={}{}",
                loaded_scene.scene.meshes[*mesh_index].name,
                mesh_point_count,
                if point_layout.has_points_at_vertices[*mesh_index] {
                    "v"
                } else {
                    ""
                }
            ))
            .collect::<Vec<_>>()
            .join(" ")
    );
    eprintln!("cache texel near the subject: {:.1} cm", point_spacing_m * 100.0);
    eprintln!(
        "cache layout: {} points ({} vertex-mode meshes of {}), {} open meshes with a back-side copy, {} closed \
         shells turned inside out (their outside is cached), {} mesh variants on their key mesh's grid, {:.0} ms CPU",
        point_layout.point_count,
        point_layout
            .has_points_at_vertices
            .iter()
            .filter(|&&is_set| is_set)
            .count(),
        mesh_records.len(),
        point_layout.is_two_sided.iter().filter(|&&is_set| is_set).count(),
        mesh_facts.flipped_shell_count(),
        (0..mesh_records.len())
            .filter(|&mesh_index| shot_objects.grid_owner_of_mesh[mesh_index] != mesh_index)
            .count(),
        layout_started_at.elapsed().as_secs_f64() * 1e3
    );
}

/// The grid of every triangle, with its kind of solid in the high bits (the shaders read them in `light_place`).
fn triangle_grids_with_solids(
    loaded_scene: &LoadedScene,
    mesh_records: &[MeshRecord],
    shot_objects: &ShotObjects,
    mesh_facts: &ShotFacts,
    point_layout: &PointLayout,
) -> Vec<[u32; 2]> {
    const GLASS_THAT_BENDS: u32 = 0x2000_0000;
    let mut triangle_grids = point_layout.triangle_grids.clone();
    for (mesh_index, mesh_record) in mesh_records.iter().enumerate() {
        let first_triangle = mesh_record.first_triangle as usize;
        // (a deformed copy has its base frame mesh's marks, as it has its grid)
        for (triangle_index, &solid_kind_bits) in mesh_facts.mesh_facts[shot_objects.grid_owner_of_mesh[mesh_index]]
            .solid_bits_of_triangle
            .iter()
            .enumerate()
        {
            triangle_grids[first_triangle + triangle_index][1] |= solid_kind_bits;
        }
        for (triangle_index, &bends_light) in loaded_scene
            .bending_glass
            .iter()
            .flat_map(|solid_glass| solid_glass.solid_triangles_by_mesh[mesh_index].iter().enumerate())
        {
            if bends_light {
                triangle_grids[first_triangle + triangle_index][1] |= GLASS_THAT_BENDS;
            }
        }
    }
    triangle_grids
}

/// The furthest that a vertex of an instance is from its place in the base frame, in metres; none where the mesh has
/// another grid.
pub(super) fn distance_from_base_frame_place(
    meshes: &[crate::scene::Mesh],
    shot_objects: &ShotObjects,
    instance_index: usize,
    object_state: &ObjectState,
) -> Option<f32> {
    let (object_index, mesh_index, base_frame_mesh) = (
        shot_objects.object_of_instance[instance_index],
        object_state.mesh_index?,
        shot_objects.base_frame_meshes[instance_index],
    );
    if mesh_index >= meshes.len()
        || shot_objects.grid_owner_of_mesh[mesh_index] != shot_objects.grid_owner_of_mesh[base_frame_mesh]
    {
        return None;
    }
    let base_frame_matrix = &shot_objects.base_frame_object_states[object_index].matrix;
    let distance_between = |(base_frame_position, current_position): (&[f32; 3], &[f32; 3])| {
        (transform_point(base_frame_matrix, Vec3::from(*base_frame_position))
            - transform_point(&object_state.matrix, Vec3::from(*current_position)))
        .length()
    };
    let vertex_pairs = meshes[base_frame_mesh]
        .positions
        .iter()
        .zip(&meshes[mesh_index].positions);
    Some(vertex_pairs.map(distance_between).fold(0f32, f32::max))
}

fn find_motion(
    options: &Options,
    loaded_scene: &LoadedScene,
    timeline: &Timeline,
    mesh_records: &[MeshRecord],
    shot_objects: &ShotObjects,
) -> ShotMotion {
    let is_attached_instance = find_attached_instances(options, loaded_scene, timeline, shot_objects);
    let is_moving_object = find_moving_objects(loaded_scene, timeline, shot_objects);
    let uses_coincidence_marks = !options.has_debug_word("tie-old");
    let mut needs_coincidence_check = if uses_coincidence_marks {
        is_moving_object.clone()
    } else {
        vec![true; is_moving_object.len()]
    };
    let places_of_moving_meshes = if uses_coincidence_marks && !options.has_debug_word("tie-movers") {
        find_places_of_moving_meshes(
            loaded_scene,
            timeline,
            mesh_records,
            shot_objects,
            &is_moving_object,
            &mut needs_coincidence_check,
        )
    } else {
        vec![]
    };
    let moving_objects_without_check: Vec<usize> = shot_objects
        .object_of_instance
        .iter()
        .copied()
        .filter(|&object_index| is_moving_object[object_index] && !needs_coincidence_check[object_index])
        .collect();
    let place_pairs_seen_together = find_place_pairs_seen_together(
        loaded_scene,
        timeline,
        shot_objects,
        &is_attached_instance,
        &places_of_moving_meshes,
        &moving_objects_without_check,
    );
    ShotMotion {
        is_attached_instance,
        is_moving_object,
        uses_coincidence_marks,
        needs_coincidence_check,
        places_of_moving_meshes,
        place_pairs_seen_together,
    }
}

/// Decided for the shot, not for each frame: an object that travels further than --cache-attach is followed from its
/// first millimetre, so nothing jumps when it passes the limit.
fn find_attached_instances(
    options: &Options,
    loaded_scene: &LoadedScene,
    timeline: &Timeline,
    shot_objects: &ShotObjects,
) -> Vec<bool> {
    let tracks = &loaded_scene.scene.tracks;
    let stays_near = |instance_index: usize, object_state: &ObjectState| {
        distance_from_base_frame_place(&loaded_scene.scene.meshes, shot_objects, instance_index, object_state)
            .is_some_and(|distance| distance <= options.attached_motion_limit_m)
    };
    let mut is_attached_instance = vec![!options.recomputes_all_light; shot_objects.object_of_instance.len()];
    for track in tracks {
        let object_states = timeline.object_states_at(track);
        for object_change in &track.objects {
            if let Some(&instance_index) = shot_objects.instance_of_object.get(&object_change.object_index) {
                is_attached_instance[instance_index] = is_attached_instance[instance_index]
                    && (object_change.mesh_index.is_none() && object_change.matrix.is_none()
                        || object_states[object_change.object_index].mesh_index.is_none()
                        || stays_near(instance_index, &object_states[object_change.object_index]));
            }
        }
    }
    // A frame that gives an object no place shows it at scene.json's, which may be far from the base frame's: the
    // export leaves out what stands as in its first frame. (Without this, that frame kept the light of the base frame,
    // where the object lay elsewhere; seen in lists of frames with jumps)
    for (instance_index, &object_index) in shot_objects.object_of_instance.iter().enumerate() {
        if !is_attached_instance[instance_index] || !timeline.is_changing_object[object_index] {
            continue;
        }
        let unanimated_object_state = &timeline.unanimated_object_states[object_index];
        let is_shown_without_place = tracks.iter().any(|track| {
            let mut object_changes = track
                .objects
                .iter()
                .filter(|object_change| object_change.object_index == object_index)
                .peekable();
            let is_shown = object_changes
                .clone()
                .filter_map(|object_change| object_change.visible)
                .last()
                .unwrap_or(unanimated_object_state.is_visible);
            is_shown
                && (object_changes.peek().is_none()
                    || object_changes
                        .all(|object_change| object_change.mesh_index.is_none() && object_change.matrix.is_none()))
        });
        is_attached_instance[instance_index] = !is_shown_without_place
            || unanimated_object_state.mesh_index.is_none()
            || stays_near(instance_index, unanimated_object_state);
    }
    is_attached_instance
}

fn find_moving_objects(loaded_scene: &LoadedScene, timeline: &Timeline, shot_objects: &ShotObjects) -> Vec<bool> {
    let base_frame_object_states = &shot_objects.base_frame_object_states;
    let mut is_moving_object = vec![false; loaded_scene.scene.description.objects.len()];
    for object_change in loaded_scene.scene.tracks.iter().flat_map(|track| &track.objects) {
        if let Some(&instance_index) = shot_objects.instance_of_object.get(&object_change.object_index) {
            is_moving_object[object_change.object_index] |= object_change
                .matrix
                .is_some_and(|matrix| matrix != base_frame_object_states[object_change.object_index].matrix)
                || object_change
                    .mesh_index
                    .is_some_and(|mesh_index| mesh_index != shot_objects.base_frame_meshes[instance_index]);
        }
    }
    // (a change in some frames only leaves the others at scene.json's place, so that is compared too)
    for &object_index in &shot_objects.object_of_instance {
        let (unanimated_state, base_frame_state) = (
            &timeline.unanimated_object_states[object_index],
            &base_frame_object_states[object_index],
        );
        is_moving_object[object_index] |= unanimated_state.mesh_index.is_some()
            && (unanimated_state.matrix != base_frame_state.matrix
                || unanimated_state.mesh_index != base_frame_state.mesh_index);
    }
    is_moving_object
}

/// Every place of the moving objects, mesh by mesh. An object whose places are all known need not be checked at every
/// hit; that is noted in `needs_coincidence_check`.
fn find_places_of_moving_meshes(
    loaded_scene: &LoadedScene,
    timeline: &Timeline,
    mesh_records: &[MeshRecord],
    shot_objects: &ShotObjects,
    is_moving_object: &[bool],
    needs_coincidence_check: &mut [bool],
) -> Vec<PlacesOfMesh> {
    let unanimated_object_states = &timeline.unanimated_object_states;
    let mut places_of_moving_meshes: Vec<PlacesOfMesh> = Vec::new();
    let mut instance_count_of_mesh = vec![0u32; mesh_records.len()];
    for &mesh_index in shot_objects.meshes_of_instance.iter().flatten() {
        instance_count_of_mesh[mesh_index] += 1;
    }
    let mut triangle_budget_left = 1_500_000usize;
    for (instance_index, &object_index) in shot_objects.object_of_instance.iter().enumerate() {
        if !is_moving_object[object_index] {
            continue;
        }
        let mut own_places: Vec<PlacesOfMesh> = Vec::new();
        let mut add_place = |placed_mesh: Option<usize>, place_matrix: &Matrix| {
            let Some(mesh_index) = placed_mesh
                .filter(|&mesh_index| mesh_index < mesh_records.len() && mesh_records[mesh_index].triangle_count > 0)
            else {
                return;
            };
            match own_places
                .iter_mut()
                .find(|places_of_mesh| places_of_mesh.mesh_index == mesh_index)
            {
                Some(places_of_mesh) if places_of_mesh.place_matrices.contains(place_matrix) => {}
                Some(places_of_mesh) => places_of_mesh.place_matrices.push(*place_matrix),
                None => own_places.push(PlacesOfMesh {
                    object_index,
                    mesh_index,
                    place_matrices: vec![*place_matrix],
                }),
            }
        };
        add_place(
            Some(shot_objects.base_frame_meshes[instance_index]),
            &shot_objects.base_frame_object_states[object_index].matrix,
        );
        add_place(
            unanimated_object_states[object_index].mesh_index,
            &unanimated_object_states[object_index].matrix,
        );
        let object_changes = loaded_scene.scene.tracks.iter().flat_map(|track| &track.objects);
        for object_change in object_changes.filter(|object_change| object_change.object_index == object_index) {
            add_place(
                object_change
                    .mesh_index
                    .or(unanimated_object_states[object_index].mesh_index),
                &object_change
                    .matrix
                    .unwrap_or(unanimated_object_states[object_index].matrix),
            );
        }
        let placed_triangle_count: usize = own_places
            .iter()
            .map(|places_of_mesh| {
                mesh_records[places_of_mesh.mesh_index].triangle_count as usize * places_of_mesh.place_matrices.len()
            })
            .sum();
        if placed_triangle_count <= triangle_budget_left
            && own_places
                .iter()
                .all(|places_of_mesh| instance_count_of_mesh[places_of_mesh.mesh_index] == 1)
        {
            triangle_budget_left -= placed_triangle_count;
            needs_coincidence_check[object_index] = false;
            places_of_moving_meshes.extend(own_places);
        }
    }
    places_of_moving_meshes
}

/// An object that only rattles is also seen by the light at its place in the base frame.
fn find_place_pairs_seen_together(
    loaded_scene: &LoadedScene,
    timeline: &Timeline,
    shot_objects: &ShotObjects,
    is_attached_instance: &[bool],
    places_of_moving_meshes: &[PlacesOfMesh],
    moving_objects_without_check: &[usize],
) -> Vec<[(usize, usize); 2]> {
    if moving_objects_without_check.len() < 2 {
        return vec![];
    }
    let index_of_place = |object_index: usize, object_state: &ObjectState| -> Option<(usize, usize)> {
        let mesh_entry = places_of_moving_meshes.iter().position(|places_of_mesh| {
            places_of_mesh.object_index == object_index && Some(places_of_mesh.mesh_index) == object_state.mesh_index
        })?;
        let place_index = places_of_moving_meshes[mesh_entry]
            .place_matrices
            .iter()
            .position(|matrix| *matrix == object_state.matrix)?;
        Some((mesh_entry, place_index))
    };
    let mut place_pairs: std::collections::BTreeSet<[(usize, usize); 2]> = Default::default();
    for track in &loaded_scene.scene.tracks {
        let object_states = timeline.object_states_at(track);
        let mut shown_places: Vec<(usize, (usize, usize))> = Vec::new();
        for &object_index in moving_objects_without_check {
            let current_place = index_of_place(object_index, &object_states[object_index]);
            let base_frame_place = index_of_place(object_index, &shot_objects.base_frame_object_states[object_index])
                .filter(|_| is_attached_instance[shot_objects.instance_of_object[&object_index]]);
            shown_places.extend(
                [current_place, base_frame_place]
                    .into_iter()
                    .flatten()
                    .map(|place| (object_index, place)),
            );
        }
        for (shown_index, first_shown) in shown_places.iter().enumerate() {
            for second_shown in shown_places[shown_index + 1..]
                .iter()
                .filter(|second_shown| second_shown.0 != first_shown.0)
            {
                place_pairs.insert([first_shown.1.min(second_shown.1), first_shown.1.max(second_shown.1)]);
            }
        }
    }
    place_pairs.into_iter().collect()
}
