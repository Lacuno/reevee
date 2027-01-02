//! --tween: a picture between two finished ones takes its pixels from them where they agree. First every picture of
//! such a run finds out what each pixel shows and what is special there (`tween_seen`). A picture between two others
//! then fetches each place from its neighbours, tests whether they agree, and marks the pixels that must be drawn all
//! the same.
use super::*;
use std::collections::{BTreeMap, HashMap};

/// A picture that others still take from.
#[derive(Clone)]
pub(super) struct SourcePicture {
    pub(super) eight_bit_picture: Arc<gpu::LentBuffer>,
    /// what each of its pixels shows; none: with depth of field nothing can be taken from it
    pub(super) visible_surfaces: Option<Arc<gpu::LentBuffer>>,
    /// what lies behind a pane and what it mirrors
    pub(super) glass_layers: Option<Arc<gpu::LentBuffer>>,
    /// with --exr: before the view transform
    pub(super) linear_picture: Option<GpuBuffer>,
}

pub(super) struct PicturesBetween<'a> {
    light_store: &'a LightStore<'a>,
    picture_order: &'a PictureOrder,
    visible_surface_pool: gpu::BufferPool,
    glass_layer_pool: gpu::BufferPool,
    /// per pixel: what its mirror image shows
    mirror_hits: Option<GpuBuffer>,
    /// per pixel: the light of its mirror image alone
    mirror_images: Option<GpuBuffer>,
    blend_buffers: Option<BlendBuffers>,
    finished_pictures: HashMap<i32, SourcePicture>,
    /// why pictures between two others were drawn in full all the same, and how many
    drawn_in_full_by_reason: BTreeMap<&'static str, usize>,
}

/// Made with the first picture that is taken from others.
struct BlendBuffers {
    /// per pixel: the colours that the neighbours give
    neighbour_colors: GpuBuffer,
    /// per pixel: whether it is taken, or how it is drawn
    draw_mask: GpuBuffer,
    /// with --exr: where in the neighbours each pixel was found
    found_places: GpuBuffer,
}

/// What a picture of a --tween run knows of its own pixels.
pub(super) struct SeenPicture {
    pub(super) visible_surfaces: Arc<gpu::LentBuffer>,
    pub(super) glass_layers: Arc<gpu::LentBuffer>,
    /// some objects jump, turn far or change unevenly: nothing is taken from the neighbours there
    some_objects_not_taken: bool,
    /// what lies behind a pane and what it mirrors is kept apart
    pub(super) keeps_glass_layers: bool,
}

/// Objects that the shaders treat otherwise, as a list of numbers: how many look otherwise than in the neighbours, and
/// up to 32 of them; from 33 on the same for those that stand elsewhere; from 66 on a bit for each object that moves
/// somewhere in the shot.
struct ObjectsNotTaken([u32; 130]);

impl ObjectsNotTaken {
    const ELSEWHERE: usize = 33;
    const MOVING_BITS: usize = 66;
    const MOST_BITS: usize = 2048;

    fn add_to_list(&mut self, list_index: usize, instance_index: usize) {
        self.0[list_index] += 1;
        if self.0[list_index] <= 32 {
            self.0[list_index + self.0[list_index] as usize] = instance_index as u32;
        }
    }

    fn mark_moving(&mut self, instance_index: usize) {
        if instance_index < ObjectsNotTaken::MOST_BITS {
            self.0[ObjectsNotTaken::MOVING_BITS + instance_index / 32] |= 1 << (instance_index % 32);
        }
    }

    fn has_any(&self) -> bool {
        self.0[0] + self.0[ObjectsNotTaken::ELSEWHERE] > 0
    }
}

impl<'a> PicturesBetween<'a> {
    pub(super) fn new(light_store: &'a LightStore<'a>, picture_order: &'a PictureOrder) -> PicturesBetween<'a> {
        let (width, height) = (light_store.loaded_scene.width, light_store.loaded_scene.height);
        let pixel_count = (width * height) as usize;
        let quarter_pixel_count = (width.div_ceil(2) * height.div_ceil(2)) as usize;
        PicturesBetween {
            light_store,
            picture_order,
            visible_surface_pool: gpu::BufferPool::new(pixel_count * 28 + 16 + quarter_pixel_count * 16, false),
            glass_layer_pool: gpu::BufferPool::new(pixel_count * 16, false),
            mirror_hits: None,
            mirror_images: None,
            blend_buffers: None,
            finished_pictures: HashMap::new(),
            drawn_in_full_by_reason: BTreeMap::new(),
        }
    }

    pub(super) fn mirror_images(&self) -> Option<&GpuBuffer> {
        self.mirror_images.as_ref()
    }

    fn track_of_frame(&self, frame_number: i32) -> &crate::scene::FrameTrack {
        let tracks = &self.light_store.loaded_scene.scene.tracks;
        tracks.iter().find(|track| track.frame_number == frame_number).unwrap()
    }

    fn object_states_at(&self, frame_number: i32) -> Vec<ObjectState> {
        self.light_store
            .timeline
            .object_states_at(self.track_of_frame(frame_number))
    }

    /// Encodes what finds out what each pixel shows and mirrors. `first_hits`: the raster's texture.
    pub(super) fn encode_visible_surfaces(
        &mut self,
        command: &gpu::CommandBuffer,
        picture: &Picture,
        first_hits: &GpuTexture,
        keeps_glass_layers: bool,
    ) -> SeenPicture {
        let light_store = self.light_store;
        let (loaded_scene, shot) = (light_store.loaded_scene, light_store.shot);
        let pixel_count = (loaded_scene.width * loaded_scene.height) as usize;
        let visible_surfaces = self.visible_surface_pool.take_buffer(&loaded_scene.gpu);
        let (rule_bits, mut change_boxes) = self.boxes_of_what_moves(picture.frame_number, keeps_glass_layers);
        change_boxes.resize(change_boxes.len().max(2), [0.0; 4]);
        let objects_not_taken = self.find_objects_not_taken(picture.frame_number);
        let mirror_hits = self
            .mirror_hits
            .get_or_insert_with(|| loaded_scene.gpu.new_private_buffer(pixel_count * 16));
        let mirror_images = self
            .mirror_images
            .get_or_insert_with(|| loaded_scene.gpu.new_private_buffer(pixel_count * 8));
        let scene_state_on_gpu = &picture.shown_scene_state.scene_state_on_gpu;
        let mut buffers = shot.buffers_for_materials(
            scene_state_on_gpu,
            &loaded_scene.material_buffer,
            &loaded_scene.parameter_buffer,
        );
        buffers.extend([
            (12, &picture.shown_scene_state.picture_light.light_buffer),
            (14, &picture.camera_samples.sample_buffer),
            (16, &**visible_surfaces),
            (17, &*mirror_hits),
            (22, &light_store.picture_lamp_buffer),
            (26, &light_store.lamp_buffer),
            (27, &*mirror_images),
        ]);
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &scene_state_on_gpu.top_structure.ray_structure,
            lower_structures: &shot.ray_structures.mesh_and_still_group_structures,
            material_textures: &loaded_scene.textures,
            buffers,
            small_records: vec![
                (13, bytemuck::bytes_of(&picture.frame_record)),
                (18, bytemuck::bytes_of(&rule_bits)),
                (19, bytemuck::cast_slice(&change_boxes)),
                (24, bytemuck::cast_slice(&objects_not_taken.0)),
            ],
            slot_textures: vec![
                (0, &loaded_scene.sky_texture),
                (1, &loaded_scene.sky_light_texture),
                (2, &loaded_scene.color_table_texture),
                (3, first_hits),
            ],
        };
        gpu::encode_over_grid(
            command,
            &loaded_scene.gpu.tween_kernels.note_visible_surfaces,
            &kernel_arguments,
            gpu::thread_grid(loaded_scene.width as usize, loaded_scene.height as usize),
            gpu::thread_grid(8, 8),
        );
        SeenPicture {
            glass_layers: self.glass_layer_pool.take_buffer(&loaded_scene.gpu),
            some_objects_not_taken: objects_not_taken.has_any(),
            visible_surfaces,
            keeps_glass_layers,
        }
    }

    /// The boxes of all that moves in the picture's group, for shadows; behind them those of what moves between its two
    /// neighbours, nearer, for what a rough mirror shows. Out: the rules for the shader (bits, and how many boxes of
    /// each kind), and the boxes as their lowest and highest corners.
    fn boxes_of_what_moves(&self, frame_number: i32, keeps_glass_layers: bool) -> (u32, Vec<[f32; 4]>) {
        const MIRROR_IMAGES: u32 = 1;
        const SHADOWS: u32 = 2;
        const KEEPS_LAYERS: u32 = 4;
        // For tests: REEVEE_TW_OFF leaves a rule out, to see what it costs: 8 rough or curved mirrors of what moves, 16
        // curved mirrors, 32 shadows in mirrors, 64 half clear things, 128 strong mirror images.
        const RULES_LEFT_OUT: u32 = 0xf8;
        let scene = &self.light_store.loaded_scene.scene;
        let object_states_at = |track: &_| self.light_store.timeline.object_states_at(track);
        let wanted_rule_bits = number_from_environment("REEVEE_TW_ASK", 3.0) as u32 & (MIRROR_IMAGES | SHADOWS);
        let mut change_boxes = if wanted_rule_bits & SHADOWS != 0 {
            boxes_of_changes(
                scene,
                &self.picture_order.frames_of_same_groups(frame_number),
                &object_states_at,
            )
        } else {
            vec![]
        };
        let nearby_change_boxes = match self.picture_order.source_frames_of.get(&frame_number) {
            Some(&(frame_before, frame_after)) if wanted_rule_bits & MIRROR_IMAGES != 0 => {
                let frame_numbers = self.picture_order.frame_numbers.iter().copied();
                let frames_between: Vec<i32> = frame_numbers
                    .filter(|frame_number| (frame_before..=frame_after).contains(frame_number))
                    .collect();
                boxes_of_changes(scene, &frames_between, &object_states_at)
            }
            _ => vec![],
        };
        let rule_bits = wanted_rule_bits
            | number_from_environment("REEVEE_TW_OFF", 0.0) as u32 & RULES_LEFT_OUT
            | if keeps_glass_layers { KEEPS_LAYERS } else { 0 }
            | (change_boxes.len() as u32 / 2) << 8
            | (nearby_change_boxes.len() as u32 / 2) << 16;
        change_boxes.extend(nearby_change_boxes);
        (rule_bits, change_boxes)
    }

    fn find_objects_not_taken(&self, frame_number: i32) -> ObjectsNotTaken {
        let object_of_instance = &self.light_store.shot.shot_plan.shot_objects.object_of_instance;
        let mut objects_not_taken = ObjectsNotTaken([0; 130]);
        for (instance_index, &object_index) in object_of_instance.iter().enumerate() {
            if self.light_store.timeline.is_changing_object[object_index] {
                objects_not_taken.mark_moving(instance_index);
            }
        }
        let Some(&(frame_before, frame_after)) = self.picture_order.source_frames_of.get(&frame_number) else {
            return objects_not_taken;
        };
        let uneven_materials = find_uneven_materials(
            &self.light_store.loaded_scene.scene,
            frame_before,
            frame_number,
            frame_after,
        );
        let (object_states, states_before, states_after) = (
            self.object_states_at(frame_number),
            self.object_states_at(frame_before),
            self.object_states_at(frame_after),
        );
        for (instance_index, &object_index) in object_of_instance.iter().enumerate() {
            let (state_now, states_beside) = (
                &object_states[object_index],
                [&states_before[object_index], &states_after[object_index]],
            );
            if let Some(mesh_index) = state_now.mesh_index {
                let stands_elsewhere = |state_beside: &&ObjectState| {
                    let has_other_shape =
                        |other_mesh: usize| other_mesh != mesh_index && !self.has_same_shape(other_mesh, mesh_index);
                    state_beside.matrix != state_now.matrix || state_beside.mesh_index.is_some_and(has_other_shape)
                };
                if states_beside.iter().any(stands_elsewhere) {
                    objects_not_taken.add_to_list(ObjectsNotTaken::ELSEWHERE, instance_index);
                }
            }
            let has_uneven_material = state_now
                .material_of_slot
                .iter()
                .flatten()
                .any(|material_index| uneven_materials.contains(material_index));
            if has_uneven_material
                || states_beside
                    .iter()
                    .any(|state_beside| has_turned(&state_beside.matrix, &state_now.matrix))
            {
                objects_not_taken.add_to_list(0, instance_index);
            }
        }
        objects_not_taken
    }

    /// Another mesh, yet every point where it was: plaster that is written anew each frame.
    fn has_same_shape(&self, mesh_index: usize, other_mesh: usize) -> bool {
        let mesh_records = &self.light_store.shot.mesh_records;
        let (mesh_record, other_mesh_record) = (&mesh_records[mesh_index], &mesh_records[other_mesh]);
        let positions = self.light_store.loaded_scene.positions();
        let positions_of = |mesh: &MeshRecord| {
            let first_vertex = mesh.first_vertex as usize;
            bytemuck::cast_slice::<_, f32>(&positions[first_vertex..first_vertex + mesh.vertex_count as usize])
        };
        mesh_record.vertex_count == other_mesh_record.vertex_count
            && mesh_record.triangle_count == other_mesh_record.triangle_count
            && positions_of(mesh_record)
                .iter()
                .zip(positions_of(other_mesh_record))
                .all(|(coordinate, other_coordinate)| (coordinate - other_coordinate).abs() < 1e-3)
    }

    /// Whether the picture is one between two others that can be taken from them. If such a one cannot, the reason is
    /// counted for the end of the run.
    pub(super) fn can_be_taken_from_neighbours(&mut self, picture: &Picture) -> bool {
        let frame_number = picture.frame_number;
        let Some(&(frame_before, frame_after)) = self.picture_order.source_frames_of.get(&frame_number) else {
            return false;
        };
        let (first_frame, last_frame) = self.picture_order.group_ends_of[&frame_number];
        let scene = &self.light_store.loaded_scene.scene;
        let has_visible_surfaces = |source_frame_number: &i32| {
            self.finished_pictures
                .get(source_frame_number)
                .is_some_and(|source_picture| source_picture.visible_surfaces.is_some())
        };
        let changes_emission_only = |material_index: &usize| {
            self.light_store
                .loaded_scene
                .lamps_and_changes
                .materials_changing_emission_only
                .contains(material_index)
        };
        let reason_to_draw = if !picture.takes_first_hits_from_raster
            || ![frame_before, frame_after, first_frame, last_frame]
                .iter()
                .all(has_visible_surfaces)
        {
            "depth of field"
        } else if picture.shown_scene_state.picture_light.has_own_light_where_seen {
            // (--tween compares the two neighbours, and these agree where a shadow passed between them: 12 levels off)
            "big things that move, their light computed for each picture (--move-mix)"
        } else if picture.shown_scene_state.lamp_count > 31 {
            "more than 31 lamps"
        } else if !lamps_change_evenly(scene, frame_before, frame_number, frame_after) {
            "lamps that change unevenly"
        } else if find_uneven_materials(scene, frame_before, frame_number, frame_after)
            .iter()
            .any(changes_emission_only)
        {
            "shining materials that change unevenly"
        } else {
            return true;
        };
        *self.drawn_in_full_by_reason.entry(reason_to_draw).or_default() += 1;
        false
    }

    pub(super) fn make_blend_buffers(&mut self) {
        let loaded_scene = self.light_store.loaded_scene;
        let pixel_count = (loaded_scene.width * loaded_scene.height) as usize;
        let found_places_byte_count = if self.light_store.options.writes_exr {
            pixel_count * 16
        } else {
            16
        };
        self.blend_buffers.get_or_insert_with(|| BlendBuffers {
            neighbour_colors: loaded_scene.gpu.new_private_buffer(pixel_count * 48),
            draw_mask: loaded_scene.gpu.new_private_buffer(pixel_count * 4),
            found_places: loaded_scene.gpu.new_private_buffer(found_places_byte_count),
        });
    }

    /// Plans how a picture is made from its neighbours.
    pub(super) fn plan_blend<'b>(
        &'b self,
        picture: &'b Picture,
        seen_picture: &'b SeenPicture,
        blend_target: BlendTarget<'b>,
    ) -> BlendPasses<'b> {
        let loaded_scene = self.light_store.loaded_scene;
        let frame_number = picture.frame_number;
        let (frame_before, frame_after) = self.picture_order.source_frames_of[&frame_number];
        let (first_frame, last_frame) = self.picture_order.group_ends_of[&frame_number];
        let ends_are_not_neighbours = (first_frame, last_frame) != (frame_before, frame_after);
        if std::env::var("REEVEE_TW_SAY").is_ok() {
            self.print_what_changed(picture, frame_before);
        }
        let object_states = self.object_states_at(frame_number);
        let uneven_materials = find_uneven_materials(&loaded_scene.scene, frame_before, frame_number, frame_after);
        let placed_objects_at =
            |frame_number: i32| self.placed_objects_at(frame_number, &object_states, &uneven_materials);
        let (objects_before, objects_after) = (placed_objects_at(frame_before), placed_objects_at(frame_after));
        let (objects_first, objects_last) = if ends_are_not_neighbours {
            (placed_objects_at(first_frame), placed_objects_at(last_frame))
        } else {
            (objects_before.clone(), objects_after.clone())
        };
        let window_of_camera =
            |camera| CameraWindow::of_camera(camera, loaded_scene.width, loaded_scene.height).for_between_pictures();
        let neighbour_at = |frame_number: i32, placed_objects: GpuBuffer| Neighbour {
            picture: self.finished_pictures[&frame_number].clone(),
            placed_objects,
        };
        BlendPasses {
            loaded_scene,
            picture,
            frame_record: picture.frame_record,
            seen_picture,
            blend_target,
            mesh_record_buffer: &self.light_store.shot.mesh_record_buffer,
            mirror_hits: self.mirror_hits.as_ref().unwrap(),
            blend_buffers: self.blend_buffers.as_ref().unwrap(),
            reason_counts: loaded_scene.gpu.new_shared_buffer(80),
            camera_windows: [
                window_of_camera(&picture.track.camera),
                window_of_camera(&self.track_of_frame(frame_before).camera),
                window_of_camera(&self.track_of_frame(frame_after).camera),
                window_of_camera(&self.track_of_frame(first_frame).camera),
                window_of_camera(&self.track_of_frame(last_frame).camera),
            ],
            blend_settings: read_blend_settings(
                (frame_number - frame_before) as f32 / (frame_after - frame_before) as f32,
            ),
            group_settings: read_group_settings(GroupPlace {
                share_of_group: (frame_number - first_frame) as f32 / (last_frame - first_frame) as f32,
                ends_are_not_neighbours,
                starts_group: frame_before == first_frame,
                ends_group: frame_after == last_frame,
                some_objects_not_taken: seen_picture.some_objects_not_taken,
                keeps_glass_layers: seen_picture.keeps_glass_layers,
                writes_linear_picture: self.light_store.options.writes_exr,
            }),
            neighbour_before: neighbour_at(frame_before, objects_before),
            neighbour_after: neighbour_at(frame_after, objects_after),
            group_start: neighbour_at(first_frame, objects_first),
            group_end: neighbour_at(last_frame, objects_last),
        }
    }

    /// Where every object stands in a frame. `mesh`: the mesh it has there; its highest bit: it looks otherwise there
    /// than now (another material, one that changes unevenly), and nothing is taken from it.
    fn placed_objects_at(
        &self,
        frame_number: i32,
        states_now: &[ObjectState],
        uneven_materials: &std::collections::HashSet<usize>,
    ) -> GpuBuffer {
        const LOOKS_OTHERWISE: u32 = 0x8000_0000;
        let object_states = self.object_states_at(frame_number);
        let object_of_instance = self.light_store.shot.shot_plan.shot_objects.object_of_instance.iter();
        let instance_records: Vec<InstanceRecord> = object_of_instance
            .map(|&object_index| {
                let (state_there, state_now) = (&object_states[object_index], &states_now[object_index]);
                let looks_otherwise = has_turned(&state_there.matrix, &state_now.matrix)
                    || state_there.material_of_slot != state_now.material_of_slot
                    || state_now
                        .material_of_slot
                        .iter()
                        .flatten()
                        .any(|material_index| uneven_materials.contains(material_index));
                let mesh_index = state_there.mesh_index.or(state_now.mesh_index).unwrap_or(0) as u32;
                InstanceRecord {
                    to_world: [
                        matrix_row(&state_there.matrix, 0),
                        matrix_row(&state_there.matrix, 1),
                        matrix_row(&state_there.matrix, 2),
                    ],
                    mesh_index: mesh_index | if looks_otherwise { LOOKS_OTHERWISE } else { 0 },
                    ..Default::default()
                }
            })
            .collect();
        self.light_store.loaded_scene.gpu.new_buffer_with(&instance_records)
    }

    /// For tests (REEVEE_TW_SAY).
    fn print_what_changed(&self, picture: &Picture, frame_before: i32) {
        let (states_before, object_states) = (
            self.object_states_at(frame_before),
            self.object_states_at(picture.frame_number),
        );
        let object_of_instance = &self.light_store.shot.shot_plan.shot_objects.object_of_instance;
        let instance_records: &[InstanceRecord] = Gpu::read_buffer(
            &picture.shown_scene_state.scene_state_on_gpu.instance_buffer,
            object_of_instance.len(),
        );
        for (instance_index, &object_index) in object_of_instance.iter().enumerate() {
            let (state_before, state_now) = (&states_before[object_index], &object_states[object_index]);
            let (mesh_before, mesh_index) = (
                state_before.mesh_index.or(state_now.mesh_index).unwrap_or(0),
                instance_records[instance_index].mesh_index,
            );
            if mesh_before as u32 != mesh_index || state_before.material_of_slot != state_now.material_of_slot {
                eprintln!(
                    "say {} inst {instance_index} {} mesh {mesh_before} / {mesh_index} state {:?} mats {:?} {:?}",
                    picture.frame_number,
                    self.light_store.loaded_scene.scene.description.objects[object_index].name,
                    state_now.mesh_index,
                    state_before.material_of_slot,
                    state_now.material_of_slot
                )
            }
        }
    }

    /// Encodes what keeps apart what lies behind a pane and what it mirrors, for the pictures between; at the end of a
    /// picture's commands. `is_taken_from_neighbours`: only the pixels that were drawn, the others have it from the neighbours.
    pub(super) fn encode_saving_layers(
        &self,
        command: &gpu::CommandBuffer,
        frame_record: &FrameRecord,
        seen_picture: &SeenPicture,
        linear_picture: &GpuBuffer,
        is_taken_from_neighbours: bool,
    ) {
        if !seen_picture.keeps_glass_layers {
            return;
        }
        let loaded_scene = self.light_store.loaded_scene;
        let takes_all_pixels = !is_taken_from_neighbours as u32;
        let glass_layers: &GpuBuffer = &seen_picture.glass_layers;
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &self.light_store.shot.ray_structures.mesh_and_still_group_structures[0],
            lower_structures: &[],
            material_textures: &[],
            buffers: vec![
                (16, linear_picture),
                (
                    17,
                    self.blend_buffers
                        .as_ref()
                        .map_or(glass_layers, |blend_buffers| &blend_buffers.draw_mask),
                ),
                (27, self.mirror_images.as_ref().unwrap()),
                (29, glass_layers),
            ],
            small_records: vec![
                (13, bytemuck::bytes_of(frame_record)),
                (18, bytemuck::bytes_of(&takes_all_pixels)),
            ],
            slot_textures: vec![],
        };
        gpu::encode_over_grid_without_rays(
            command,
            &loaded_scene.gpu.tween_kernels.save_picture_layers,
            &kernel_arguments,
            gpu::thread_grid(loaded_scene.width as usize, loaded_scene.height as usize),
            gpu::thread_grid(8, 8),
        );
    }

    /// With --exr: the linear picture with half the bits, for the pictures between. Out: also the GPU's ms.
    pub(super) fn keep_linear_picture(
        &self,
        frame_record: &FrameRecord,
        linear_picture: &GpuBuffer,
    ) -> (GpuBuffer, f64) {
        let loaded_scene = self.light_store.loaded_scene;
        let half_float_picture = loaded_scene
            .gpu
            .new_private_buffer((loaded_scene.width * loaded_scene.height) as usize * 8);
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &self.light_store.shot.ray_structures.mesh_and_still_group_structures[0],
            lower_structures: &[],
            material_textures: &[],
            buffers: vec![(16, linear_picture), (17, &half_float_picture)],
            small_records: vec![(13, bytemuck::bytes_of(frame_record))],
            slot_textures: vec![],
        };
        let command = loaded_scene.gpu.queue.commandBuffer().unwrap();
        gpu::encode_over_grid_without_rays(
            &command,
            &loaded_scene.gpu.tween_kernels.round_to_half_floats,
            &kernel_arguments,
            gpu::thread_grid(loaded_scene.width as usize, loaded_scene.height as usize),
            gpu::thread_grid(8, 8),
        );
        crate::profiler::run_and_wait(&command, "compute");
        let gpu_ms = gpu::gpu_ms(&command);
        (half_float_picture, gpu_ms)
    }

    /// Keeps a finished picture, and lets go of those that no picture still to come takes from: what belongs to one is
    /// some 48 bytes a pixel.
    pub(super) fn keep_finished_picture(&mut self, frame_number: i32, finished_picture: SourcePicture) {
        self.finished_pictures.insert(frame_number, finished_picture);
        let order_index_now = self.picture_order.order_index_of[&frame_number];
        let last_taken_at = &self.picture_order.last_use_as_source;
        self.finished_pictures.retain(|finished_frame_number, _| {
            last_taken_at
                .get(finished_frame_number)
                .is_some_and(|&last_order_index| last_order_index > order_index_now)
        });
    }

    pub(super) fn print_pictures_drawn_in_full(&self) {
        if self.drawn_in_full_by_reason.is_empty() {
            return;
        }
        let has_several = self.drawn_in_full_by_reason.len() > 1;
        let reasons: Vec<String> = self
            .drawn_in_full_by_reason
            .iter()
            .map(|(reason, frame_count)| {
                if has_several {
                    format!("{reason} ({frame_count})")
                } else {
                    reason.to_string()
                }
            })
            .collect();
        eprintln!(
            "--tween: {} of the {} frames between two others were drawn in full: {}",
            self.drawn_in_full_by_reason.values().sum::<usize>(),
            self.picture_order.source_frames_of.len(),
            reasons.join(", ")
        );
    }
}

/// How the shaders weigh two neighbours and when they count as different (`BlendSettings` in the shaders, in its
/// order). `share_of_way`: how far from the one to the other.
fn read_blend_settings(share_of_way: f32) -> [f32; 12] {
    [
        share_of_way,
        number_from_environment("REEVEE_TW_HI", 20.0),
        number_from_environment("REEVEE_TW_LO", 4.0),
        number_from_environment("REEVEE_TW_SPREAD", 0.6),
        number_from_environment("REEVEE_TW_LO2", 6.0),
        (number_from_environment("REEVEE_TW_ONLY", 0.0) - 1.0).max(0.0),
        number_from_environment("REEVEE_TW_SHARP", 0.2),
        number_from_environment("REEVEE_TW_PANE", 0.3),
        number_from_environment("REEVEE_TW_ENDS", 6.0).max(1e-3),
        number_from_environment("REEVEE_TW_SHARP1", 0.4),
        number_from_environment("REEVEE_TW_SAME", 4.0),
        number_from_environment("REEVEE_TW_BOUND", 0.0),
    ]
}

struct GroupPlace {
    /// how far from the group's first picture to its last
    share_of_group: f32,
    /// the group's ends are not the two pictures beside this one
    ends_are_not_neighbours: bool,
    starts_group: bool,
    ends_group: bool,
    some_objects_not_taken: bool,
    keeps_glass_layers: bool,
    writes_linear_picture: bool,
}

/// `GroupSettings` in the shaders.
fn read_group_settings(group_place: GroupPlace) -> [f32; 4] {
    let treats_all_as_ends = number_from_environment("REEVEE_TW_RIM", 1.0) == 0.0;
    let compares_ends = group_place.ends_are_not_neighbours && number_from_environment("REEVEE_TW_ENDS", 6.0) > 0.0;
    let group_bits = group_place.keeps_glass_layers as u32
        | (group_place.some_objects_not_taken as u32) << 1
        | ((group_place.starts_group || treats_all_as_ends) as u32) << 2
        | ((group_place.ends_group || treats_all_as_ends) as u32) << 3
        | (group_place.writes_linear_picture as u32) << 4;
    [
        group_place.share_of_group,
        f32::from_bits(compares_ends as u32),
        f32::from_bits(group_bits),
        number_from_environment("REEVEE_TW_PANE2", 0.7),
    ]
}

/// Where the passes write to, and the raster's texture.
pub(super) struct BlendTarget<'b> {
    pub(super) eight_bit_picture: &'b GpuBuffer,
    pub(super) linear_picture: &'b GpuBuffer,
    pub(super) first_hits: &'b GpuTexture,
    /// where the quick way reads which pixels are left to it
    pub(super) pixels_to_draw_buffer: GpuBuffer,
}

struct Neighbour {
    picture: SourcePicture,
    /// where the objects stood in it
    placed_objects: GpuBuffer,
}

/// The passes that make a picture from its neighbours. What they write, the drawing reads and writes over: a picture
/// that is drawn again needs them again.
pub(super) struct BlendPasses<'b> {
    loaded_scene: &'b LoadedScene,
    picture: &'b Picture<'b>,
    frame_record: FrameRecord,
    seen_picture: &'b SeenPicture,
    blend_target: BlendTarget<'b>,
    mesh_record_buffer: &'b GpuBuffer,
    mirror_hits: &'b GpuBuffer,
    blend_buffers: &'b BlendBuffers,
    reason_counts: GpuBuffer,
    camera_windows: [[[f32; 4]; 4]; 5],
    blend_settings: [f32; 12],
    group_settings: [f32; 4],
    neighbour_before: Neighbour,
    neighbour_after: Neighbour,
    group_start: Neighbour,
    group_end: Neighbour,
}

impl BlendPasses<'_> {
    pub(super) fn encode_all_passes(&self, command: &gpu::CommandBuffer) {
        Gpu::write_buffer(&self.reason_counts, &[0u32; 20]);
        let tween_kernels = &self.loaded_scene.gpu.tween_kernels;
        let BlendBuffers {
            neighbour_colors: colors,
            draw_mask: mask,
            found_places: places,
        } = self.blend_buffers;
        let linear_picture = self.blend_target.linear_picture;
        self.encode_taking_from_neighbours(command);
        self.encode_pass(
            command,
            &tween_kernels.compare_neighbours,
            vec![
                (11, &self.reason_counts),
                (12, &self.seen_picture.visible_surfaces),
                (15, self.blend_target.eight_bit_picture),
                (16, colors),
                (17, mask),
                (18, linear_picture),
            ],
        );
        if let (Some(linear_before), Some(linear_after)) = (
            &self.neighbour_before.picture.linear_picture,
            &self.neighbour_after.picture.linear_picture,
        ) {
            let buffers = vec![
                (16, places),
                (17, mask),
                (18, linear_picture),
                (19, linear_before),
                (20, linear_after),
            ];
            self.encode_pass(command, &tween_kernels.make_linear_picture, buffers);
        }
        // the pixels round each that has to be drawn, first along the rows, then along the columns
        self.encode_pass(
            command,
            &tween_kernels.widen_mask_along_rows,
            vec![(17, mask), (16, colors)],
        );
        self.encode_pass(
            command,
            &tween_kernels.widen_mask_along_columns,
            vec![
                (11, &self.reason_counts),
                (12, &self.seen_picture.visible_surfaces),
                (16, colors),
                (18, &self.blend_target.pixels_to_draw_buffer),
            ],
        );
    }

    /// Fetches each pixel from the neighbours, and from the group's ends.
    fn encode_taking_from_neighbours(&self, command: &gpu::CommandBuffer) {
        let loaded_scene = self.loaded_scene;
        let visible_surfaces = |neighbour: &'_ Neighbour| neighbour.picture.visible_surfaces.clone().unwrap();
        let glass_layers = |neighbour: &'_ Neighbour| neighbour.picture.glass_layers.clone().unwrap();
        let neighbours = [
            &self.neighbour_before,
            &self.neighbour_after,
            &self.group_start,
            &self.group_end,
        ];
        let (visible_surfaces, glass_layers) = (neighbours.map(visible_surfaces), neighbours.map(glass_layers));
        self.encode_pass(
            command,
            &loaded_scene.gpu.tween_kernels.take_from_neighbours,
            vec![
                (1, &loaded_scene.position_buffer),
                (2, &self.neighbour_before.placed_objects),
                (3, &self.neighbour_after.placed_objects),
                (4, &loaded_scene.index_buffer),
                (5, &self.neighbour_before.picture.eight_bit_picture),
                (6, self.mesh_record_buffer),
                (7, &self.picture.shown_scene_state.scene_state_on_gpu.instance_buffer),
                (8, &self.neighbour_after.picture.eight_bit_picture),
                (11, &self.seen_picture.visible_surfaces),
                (12, &visible_surfaces[0]),
                (14, &self.picture.camera_samples.sample_buffer),
                (15, &visible_surfaces[1]),
                (16, &self.blend_buffers.neighbour_colors),
                (17, self.mirror_hits),
                (18, &self.group_start.placed_objects),
                (19, &self.group_end.placed_objects),
                (20, &self.group_start.picture.eight_bit_picture),
                (21, &self.group_end.picture.eight_bit_picture),
                (22, &visible_surfaces[2]),
                (23, &visible_surfaces[3]),
                (25, &glass_layers[0]),
                (26, &glass_layers[1]),
                (27, &glass_layers[2]),
                (28, &glass_layers[3]),
                (29, &self.seen_picture.glass_layers),
                (30, &self.blend_buffers.found_places),
            ],
        );
    }

    fn encode_pass(&self, command: &gpu::CommandBuffer, kernel: &gpu::Pipeline, buffers: Vec<(usize, &GpuBuffer)>) {
        let loaded_scene = self.loaded_scene;
        let kernel_arguments = gpu::KernelArguments {
            top_structure: &self
                .picture
                .shown_scene_state
                .scene_state_on_gpu
                .top_structure
                .ray_structure,
            lower_structures: &[],
            material_textures: &[],
            buffers,
            small_records: vec![
                (9, bytemuck::bytes_of(&self.camera_windows)),
                (10, bytemuck::bytes_of(&self.blend_settings)),
                (13, bytemuck::bytes_of(&self.frame_record)),
                (24, bytemuck::bytes_of(&self.group_settings)),
            ],
            slot_textures: vec![
                (2, &loaded_scene.color_table_texture),
                (3, self.blend_target.first_hits),
            ],
        };
        gpu::encode_over_grid_without_rays(
            command,
            kernel,
            &kernel_arguments,
            gpu::thread_grid(loaded_scene.width as usize, loaded_scene.height as usize),
            gpu::thread_grid(8, 8),
        );
    }

    /// For the log: how much of the picture was drawn after all, and why.
    pub(super) fn report_drawn_pixels(&self) -> String {
        let reason_counts: &[u32] = Gpu::read_buffer(&self.reason_counts, 20);
        let picture_pixels = (self.loaded_scene.width * self.loaded_scene.height) as f64;
        let percent = |pixel_count: u32| pixel_count as f64 * 100.0 / picture_pixels;
        let reasons: Vec<String> = reason_counts[4..]
            .iter()
            .map(|&pixel_count| format!("{:.2}", percent(pixel_count)))
            .collect();
        format!(
            " [between: drawn {:.2} %, four samples {:.2} %, first rays {:.2} %] [why {}]",
            percent(reason_counts[0]),
            percent(reason_counts[1]),
            percent(reason_counts[2]),
            reasons.join(" ")
        )
    }
}
