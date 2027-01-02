//! The base frame's light, once per run, from which every other scene state's is made: computed, or read from
//! --cache-dir.
use super::*;

/// The store on disk, and under which hash this shot's light lies there.
struct LightOnDisk {
    light_folder: LightFolder,
    folder_entry_hash: [u64; 2],
}

/// The passes in the base frame.
struct BaseLightRun<'a> {
    light_store: &'a LightStore<'a>,
    scene_state_on_gpu: SceneStateOnGpu,
    pass_ms: Vec<f64>,
    /// the light came from the disk: nothing is computed
    is_loaded_from_disk: bool,
}

impl BaseLightRun<'_> {
    /// `listed_points`: a list of points, or all.
    fn compute_passes(&mut self, listed_points: Option<&[u32]>, passes: std::ops::Range<usize>) {
        let point_list = listed_points.map(|listed_points| {
            (
                self.light_store.loaded_scene.gpu.new_buffer_with(listed_points),
                listed_points.len(),
            )
        });
        let base_frame_materials_and_lights = &self.light_store.shot.base_frame_materials_and_lights;
        let pass_ms = self.light_store.run_passes(PassRun {
            scene_state_on_gpu: &self.scene_state_on_gpu,
            point_list: point_list
                .as_ref()
                .map(|(listed_points, point_count)| (listed_points, *point_count)),
            passes,
            sun: base_frame_materials_and_lights.sun,
            lamp_count: base_frame_materials_and_lights.lamp_records_for_light.len() as u32,
            light_change: None,
            waits_for_gpu: true,
        });
        self.pass_ms
            .iter_mut()
            .zip(pass_ms)
            .for_each(|(pass_sum, new_ms)| *pass_sum += new_ms);
    }

    fn compute_first_pass(&mut self, points: &[u32]) {
        if !self.is_loaded_from_disk && !points.is_empty() {
            self.compute_passes(Some(points), 0..1);
        }
    }
}

impl LightUpdater<'_> {
    pub(super) fn compute_base_light(&mut self) -> Result<(), String> {
        let (options, light_store, shot) = (self.options, self.light_store, self.shot);
        crate::profiler::set_frame(-1);
        crate::profiler::start_phase("key light, CPU");
        light_store.write_materials_and_lamps(&shot.base_frame_materials_and_lights);
        let scene_state_on_gpu = shot.put_on_gpu(shot.base_frame_view());
        let started_at = Instant::now();
        let place_ms = self.place_and_mark_base_frame_points(&scene_state_on_gpu)?;
        self.gpu_ms += place_ms;
        let light_on_disk = self.find_light_on_disk();
        // a shot whose light never leaves the base frame's needs only the finished pass
        let needs_all_passes = self.light_plan.light_changes || options.recomputes_all_light;
        light_store
            .recomputes_all_light_later
            .set(needs_all_passes && !self.lamps_share_one_strength());
        let buffers_on_disk = light_store.buffers_kept_on_disk(needs_all_passes);
        let hash_from_disk = light_on_disk.as_ref().and_then(|light_on_disk| {
            let mut buffer_bytes: Vec<&mut [u8]> = buffers_on_disk
                .iter()
                .map(|&(buffer, byte_count)| Gpu::buffer_bytes_mut(buffer, byte_count))
                .collect();
            light_on_disk
                .light_folder
                .load_light(light_on_disk.folder_entry_hash, needs_all_passes, &mut buffer_bytes)
        });
        let mut base_light_run = BaseLightRun {
            light_store,
            scene_state_on_gpu,
            pass_ms: vec![0.0; light_store.pass_count],
            is_loaded_from_disk: hash_from_disk.is_some(),
        };
        self.run_base_light_passes(&mut base_light_run);
        self.gpu_ms += base_light_run.pass_ms.iter().sum::<f64>();
        self.dump_base_light()?;
        let base_frame_number = shot.shot_plan.shot_objects.base_frame_number;
        self.log_note = if base_light_run.is_loaded_from_disk {
            let load_ms = started_at.elapsed().as_secs_f64() * 1e3;
            format!(" (key stage f{base_frame_number}: from --cache-dir in {load_ms:.0} ms)")
        } else {
            let pass_ms = join_ms(&base_light_run.pass_ms);
            format!(" (key stage f{base_frame_number}: points placed in {place_ms:.0} ms, passes {pass_ms} ms)")
        };
        crate::profiler::start_phase("key light, checksum and store");
        self.choose_sample_points();
        self.base_sample_light = SampleLight::read_at_samples(light_store, &self.sample_groups);
        self.find_visible_light_floor();
        let base_light_hash = hash_from_disk.unwrap_or_else(|| self.hash_of_all_light());
        self.base_light_hash = Some(base_light_hash);
        if let (Some(light_on_disk), None) = (&light_on_disk, hash_from_disk) {
            // (ends the program if the GPU failed: such light must not be stored)
            self.gpu_ms += crate::profiler::wait_for_sent_ms();
            let about_light = LightFileFacts {
                has_all_passes: needs_all_passes,
                finished_light_checksum: base_light_hash,
            };
            let buffer_bytes: Vec<&[u8]> = buffers_on_disk
                .iter()
                .map(|&(buffer, byte_count)| Gpu::read_buffer::<u8>(buffer, byte_count))
                .collect();
            match light_on_disk
                .light_folder
                .save_light(light_on_disk.folder_entry_hash, &about_light, &buffer_bytes)
            {
                Ok(stored_byte_count) => self
                    .log_note
                    .push_str(&format!(" (stored, {} MB)", stored_byte_count >> 20)),
                Err(error) => eprintln!("warn: the cache is not stored: {error}"),
            }
        }
        Ok(())
    }

    /// Moves the points out of solids, marks what is seen, and keeps the points of objects that show other meshes
    /// later. Out: the GPU's ms.
    fn place_and_mark_base_frame_points(&mut self, scene_state_on_gpu: &SceneStateOnGpu) -> Result<f64, String> {
        let (light_store, shot) = (self.light_store, self.shot);
        let shot_objects = &shot.shot_plan.shot_objects;
        let scene_state_with_covered_faces = SceneStateOnGpu {
            top_structure: shot
                .top_structure_with_covered_faces(&shot.base_frame_instances.placed_structure_of_instance),
            ..scene_state_on_gpu.clone()
        };
        let place_ms =
            light_store.move_points_out_of_solids(&scene_state_with_covered_faces, 0, shot.shot_plan.point_count)
                + light_store.mark_seen_points_of_shot(scene_state_on_gpu)?;
        if self.options.prints_timing {
            let (mut moved_count, mut close_count) = (0usize, 0usize);
            for point_record in light_store
                .point_records()
                .iter()
                .filter(|point_record| point_record[0] != u32::MAX)
            {
                moved_count += (point_record[3] > 0xff) as usize;
                close_count += (point_record[2] >> 31) as usize;
            }
            eprintln!(
                "cache points: {moved_count} moved out of a solid, {close_count} close to the camera (more rays)"
            );
        }
        // Points are placed again only where an object shows a mesh with another grid, or appears later
        if !shot_objects.hidden_at_base_frame.contains(&true) && shot_objects.every_object_keeps_its_point_grid {
            shot.ray_structures.still_groups_with_covered_faces.borrow_mut().clear();
        }
        for (instance_index, instance_meshes) in shot_objects.meshes_of_instance.iter().enumerate() {
            if instance_meshes
                .iter()
                .any(|&mesh_index| mesh_index != shot_objects.base_frame_meshes[instance_index])
            {
                let instance_points =
                    light_store.point_records()[light_store.point_range_of_instance(instance_index)].to_vec();
                self.base_frame_points.insert(instance_index, instance_points);
            }
        }
        Ok(place_ms)
    }

    fn run_base_light_passes(&mut self, base_light_run: &mut BaseLightRun) {
        let (light_store, shot) = (self.light_store, self.shot);
        let leaves_gaps = self.leaves_unneeded_points_out();
        // also with light from the disk, if it changes later: what is needed and what is bright does not lie there
        let finds_needs_and_bright_places = !base_light_run.is_loaded_from_disk || self.light_plan.light_changes;
        if leaves_gaps && finds_needs_and_bright_places {
            self.gpu_ms += light_store.find_needed_passes(&mut |points| base_light_run.compute_first_pass(points));
        }
        if !base_light_run.is_loaded_from_disk && !leaves_gaps {
            base_light_run.compute_passes(None, 0..1);
        }
        if finds_needs_and_bright_places {
            let (bright_places, new_points) =
                light_store.find_bright_places(false, shot.base_frame_view(), &mut |points| {
                    base_light_run.compute_first_pass(points)
                });
            *light_store.base_frame_bright_places.borrow_mut() = bright_places;
            light_store
                .mean_seen_brightness_at_base_frame
                .set(light_store.mean_seen_brightness.get());
            light_store
                .points_needed_for_bright_places_only
                .write()
                .unwrap()
                .extend(new_points);
            light_store.use_bright_places(light_store.base_frame_bright_places.borrow().as_ref());
        }
        if base_light_run.is_loaded_from_disk {
            return;
        }
        if !leaves_gaps && self.loaded_scene.lamps_and_changes.lamp_slot_count == 0 {
            base_light_run.compute_passes(None, 1..light_store.pass_count);
            return;
        }
        for pass_index in 0..light_store.pass_count {
            self.run_base_light_pass(base_light_run, pass_index, leaves_gaps);
        }
    }

    /// One pass and what belongs to it (pass 0 itself is done by then).
    fn run_base_light_pass(&self, base_light_run: &mut BaseLightRun, pass_index: usize, leaves_gaps: bool) {
        let (light_store, shot) = (self.light_store, self.shot);
        let pass_count = light_store.pass_count;
        let needed_points = {
            let needed_passes = light_store.needed_passes.borrow();
            let needed_passes: &[u8] = &needed_passes;
            indices_where(shot.shot_plan.point_count, &|point_index| {
                needed_passes[point_index] != 0
            })
        };
        if pass_index > 0 {
            base_light_run.compute_passes(
                Some(&needed_points[..]).filter(|_| leaves_gaps),
                pass_index..pass_index + 1,
            );
        }
        let bright_places_emit_light = || {
            light_store
                .base_frame_bright_places
                .borrow()
                .as_ref()
                .is_some_and(|bright_places| bright_places.emits_light)
        };
        if pass_index == 1 && pass_count > 2 && bright_places_emit_light() {
            let (bright_places, new_points) =
                light_store.find_bright_places(true, shot.base_frame_view(), &mut |points| {
                    if !points.is_empty() {
                        base_light_run.compute_passes(Some(points), 0..2)
                    }
                });
            light_store
                .points_needed_for_bright_places_only
                .write()
                .unwrap()
                .extend(new_points);
            light_store.use_bright_places(bright_places.as_ref());
        }
        if pass_index + 1 == pass_count && std::env::var("REEVEE_MARK_SKIPPED").is_ok() {
            self.mark_gaps_magenta(pass_index);
            return;
        }
        if leaves_gaps {
            light_store.fill_gaps(&light_store.needed_passes.borrow(), pass_index, &self.placed_meshes);
        }
        if !self.lamps_share_one_strength() && self.loaded_scene.lamps_and_changes.lamp_slot_count > 0 {
            if pass_index > 2 {
                base_light_run.pass_ms[pass_index] += light_store.add_to_slot_sum(pass_index - 1);
            }
            if pass_index > 1 && pass_index + 1 == pass_count {
                base_light_run.pass_ms[pass_index] += light_store.add_to_slot_sum(pass_index);
            }
        }
    }

    /// For tests: what was left out glows magenta; a picture must show none of it.
    fn mark_gaps_magenta(&self, pass_index: usize) {
        const MAGENTA: [u16; 4] = [0x5640, 0, 0x5640, 0x3c00];
        let (light_store, shot, loaded_scene) = (self.light_store, self.shot, self.loaded_scene);
        let point_count = shot.shot_plan.point_count;
        let light_values: &mut [[u16; 4]] = bytemuck::cast_slice_mut(Gpu::buffer_bytes_mut(
            &light_store.pass_buffers[pass_index],
            point_count * 8,
        ));
        let all_instances: Vec<usize> = (0..shot.shot_plan.point_layout.point_capacity_of_instance.len()).collect();
        let mut source_points = vec![u32::MAX; point_count];
        let source_search = SourceSearch {
            point_layout: &shot.shot_plan.point_layout,
            point_records: light_store.point_records(),
            positions: loaded_scene.positions(),
            normals: loaded_scene.normals(),
            indices: loaded_scene.indices(),
            mesh_records: &shot.mesh_records,
            mesh_of_instance: &shot.shot_plan.shot_objects.base_frame_meshes,
            needed_passes: &light_store.needed_passes.borrow(),
            pass_index,
        };
        source_search.find_sources(&all_instances, &mut source_points);
        for (source_point, light_value) in source_points.iter().zip(light_values) {
            if *source_point != u32::MAX {
                *light_value = MAGENTA;
            }
        }
    }

    /// For tests: the base frame's buffers as files, to compare two processes.
    fn dump_base_light(&self) -> Result<(), String> {
        let Ok(dump_folder) = std::env::var("REEVEE_DUMP_CACHE") else {
            return Ok(());
        };
        let point_count = self.shot.shot_plan.point_count;
        let write_file = |file_name: &str, file_bytes: &[u8]| {
            std::fs::write(format!("{dump_folder}/{file_name}"), file_bytes).map_err(|error| error.to_string())
        };
        for (pass_index, buffer) in self.light_store.pass_buffers.iter().enumerate() {
            write_file(
                &format!("pass{pass_index}.bin"),
                Gpu::read_buffer::<u8>(buffer, point_count * 8),
            )?;
        }
        write_file(
            "esun.bin",
            Gpu::read_buffer::<u8>(&self.light_store.sun_and_lamp_buffer, point_count * 8),
        )?;
        write_file("pts.bin", bytemuck::cast_slice(self.light_store.point_records()))?;
        let objects = &self.loaded_scene.scene.description.objects;
        let instances = self.shot.shot_plan.shot_objects.object_of_instance.iter();
        let object_names: Vec<&str> = instances
            .map(|&object_index| objects[object_index].name.as_str())
            .collect();
        write_file("names.txt", object_names.join("\n").as_bytes())
    }

    /// Chooses for each sample group a point that is computed.
    fn choose_sample_points(&mut self) {
        let light_store = self.light_store;
        let point_records = light_store.point_records();
        let first_pass: &[[u16; 4]] = Gpu::read_buffer(&light_store.pass_buffers[0], point_records.len());
        for sample_group in &mut self.sample_groups {
            let point_record = &point_records[sample_group.sample_point as usize];
            if point_record[0] != u32::MAX && point_record[0] & POINT_IS_COPY != 0 {
                let source_point = source_of_copy(sample_group.sample_point, point_record);
                // (1 or 3 in the fourth channel: a point whose light counts)
                if matches!(first_pass[source_point as usize][3], 0x3c00 | 0x4200) {
                    sample_group.sample_point = source_point;
                }
            }
        }
        if !self.light_plan.light_changes || light_store.ray_halvings_of_unseen_points == 0 {
            return;
        }
        // one that is needed as far as any of the group is
        let needed_passes = light_store.needed_passes.borrow();
        let needed_passes_of = |point_index: u32| needed_passes[point_index as usize];
        for sample_group in &mut self.sample_groups {
            if needed_passes_of(sample_group.sample_point) >= light_store.pass_count as u8 {
                continue;
            }
            let most_needed_point = (sample_group.first_point..sample_group.first_point + sample_group.point_count)
                .filter(|&point_index| {
                    point_records[point_index as usize][0] != u32::MAX
                        && point_records[point_index as usize][0] & POINT_IS_COPY == 0
                })
                .max_by_key(|&point_index| needed_passes_of(point_index));
            if let Some(point_index) = most_needed_point
                .filter(|&point_index| needed_passes_of(point_index) > needed_passes_of(sample_group.sample_point))
            {
                sample_group.sample_point = point_index;
            }
        }
    }

    /// The light level below which a change is not visible: a share of the mean over the shot.
    fn find_visible_light_floor(&mut self) {
        let light_store = self.light_store;
        let last_pass = light_store.pass_count - 1;
        let brightness = |sample_value: &[u16; 4]| color_from_halves(sample_value).iter().sum::<f32>() as f64 / 3.0;
        let sample_light = &self.base_sample_light.values_by_pass[last_pass];
        let finite_brightness = sample_light
            .iter()
            .map(brightness)
            .filter(|brightness| brightness.is_finite());
        let mean_light = finite_brightness.sum::<f64>() / self.sample_groups.len().max(1) as f64;
        self.visible_light_floor =
            number_from_environment("REEVEE_TOUCH_FLOOR", VISIBLE_SHARE_OF_MEAN_LIGHT) * mean_light as f32;
        if !self.options.prints_timing {
            return;
        }
        let needed_passes = light_store.needed_passes.borrow();
        let point_records = light_store.point_records();
        let mean_brightness_where = |pass_index: usize, is_counted: &dyn Fn(usize) -> bool| {
            let brightness_values: Vec<f64> = self
                .sample_groups
                .iter()
                .zip(&self.base_sample_light.values_by_pass[pass_index])
                .filter(|(sample_group, _)| is_counted(sample_group.sample_point as usize))
                .map(|(_, sample_value)| brightness(sample_value))
                .collect();
            mean_of(&brightness_values)
        };
        eprintln!(
            "cache floor: {:.5}, mean light of all samples {mean_light:.4} (sky only {:.4}), of the needed {:.4}, of \
             the seen {:.4}",
            self.visible_light_floor,
            mean_brightness_where(0, &|_| true),
            mean_brightness_where(last_pass, &|point_index| needed_passes[point_index] as usize
                == light_store.pass_count),
            mean_brightness_where(last_pass, &|point_index| point_records[point_index][0] & POINT_IS_SEEN
                != 0)
        );
    }

    fn hash_of_all_light(&self) -> u64 {
        let light_store = self.light_store;
        let point_count = self.shot.shot_plan.point_count;
        let light_buffers = light_store
            .pass_buffers
            .iter()
            .chain([&light_store.sun_and_lamp_buffer]);
        let mut buffer_hashes: Vec<u64> = light_buffers
            .map(|buffer| hash_of_stored_light(buffer, point_count))
            .collect();
        buffer_hashes.push(hash_of_stored_light(
            &light_store.bounced_slot_buffer,
            point_count * light_store.saved_slot_count,
        ));
        buffer_hashes
            .iter()
            .fold(0u64, |hash, &next_hash| hash.rotate_left(9) ^ next_hash)
    }

    /// The store of --cache-dir, and its entry's name: a hash of all that the passes read. So light is only found again
    /// where it would come out the same.
    fn find_light_on_disk(&self) -> Option<LightOnDisk> {
        let (options, loaded_scene, light_store, shot) = (self.options, self.loaded_scene, self.light_store, self.shot);
        let folder_path = options.light_folder.as_ref()?;
        let (base_frame_materials_and_lights, lamps_and_changes) =
            (&shot.base_frame_materials_and_lights, &loaded_scene.lamps_and_changes);
        let mut input_checksum = Checksum::new();
        // the very program: every build has its own caches (ray counts and the order of the passes are Rust code)
        match std::env::current_exe().and_then(std::fs::read) {
            Ok(program) => input_checksum.add_part("program", &program),
            Err(error) => {
                eprintln!("warn: --cache-dir: cannot read this program ({error}); no cache is kept");
                return None;
            }
        }
        let compiled_graphs = loaded_scene.material_graphs.as_ref();
        let graph_source = compiled_graphs
            .map(|compiled_graphs| format!("{}{}", crate::graph::NODES_METAL, compiled_graphs.metal_source));
        input_checksum.add_part("graphs", graph_source.unwrap_or_default().as_bytes());
        input_checksum.add_part("machine", loaded_scene.gpu.gpu_and_system_version().as_bytes());
        let layout_numbers = [
            shot.shot_plan.point_count as u32,
            light_store.pass_count as u32,
            lamps_and_changes.lamp_slot_count as u32 | (self.lamps_share_one_strength() as u32) << 16,
            light_store.light_pass_flags,
            options.rays_first_pass,
            options.rays_later_passes,
            base_frame_materials_and_lights.lamp_records_for_light.len() as u32,
            loaded_scene.attribute_names.len() as u32,
        ];
        input_checksum.add_part("layout", bytemuck::cast_slice(&layout_numbers));
        if options.bright_place_count > 0 || options.later_rays_factor > 0 {
            let bright_places = [options.bright_place_count as u32, options.later_rays_factor];
            input_checksum.add_part("bright places", bytemuck::cast_slice(&bright_places));
        }
        let world_light = [
            base_frame_materials_and_lights.sun.irradiance,
            base_frame_materials_and_lights.sun.direction,
            loaded_scene.ambient_light,
            [loaded_scene.scene.description.world.sky_strength, 0.0, 0.0, 0.0],
        ];
        input_checksum.add_part("world", bytemuck::cast_slice(&world_light));
        input_checksum.add_part("skyl", bytemuck::cast_slice(&loaded_scene.sky_hash.finish()));
        input_checksum.add_part("pos", bytemuck::cast_slice(loaded_scene.positions()));
        input_checksum.add_part("nrm", bytemuck::cast_slice(loaded_scene.normals()));
        input_checksum.add_part("uv", bytemuck::cast_slice(loaded_scene.uvs()));
        input_checksum.add_part("idx", bytemuck::cast_slice(loaded_scene.indices()));
        input_checksum.add_part("tmat", bytemuck::cast_slice(&shot.triangle_material_slots));
        // (every test switch: some leave points out, or mark them)
        let mut test_switches: Vec<String> = std::env::vars()
            .filter(|(entry_name, _)| entry_name.starts_with("REEVEE_"))
            .map(|(entry_name, setting)| format!("{entry_name}={setting}"))
            .collect();
        test_switches.sort();
        let fills_as_before = number_from_environment("REEVEE_OLD_FILL", 0.0) > 0.0;
        let debug_switches = (
            options.has_debug_word("no-need"),
            fills_as_before,
            options.has_debug_word("no-slots"),
        );
        let test_switches = format!(
            "{test_switches:?} {debug_switches:?} {}",
            options.has_debug_word("no-hot")
        );
        input_checksum.add_part("switches", test_switches.as_bytes());
        let coincidence_switches = [
            options.has_debug_word("tie-keep"),
            options.has_debug_word("no-tiebreak"),
            shot.shot_plan.shot_motion.uses_coincidence_marks,
        ];
        input_checksum.add_part("cut", &coincidence_switches.map(|is_switched_on| is_switched_on as u8));
        input_checksum.add_part("gm", bytemuck::cast_slice(&shot.mesh_records));
        input_checksum.add_part("ctri", bytemuck::cast_slice(&shot.shot_plan.triangle_grids));
        input_checksum.add_part("pts", bytemuck::cast_slice(light_store.point_records()));
        input_checksum.add_part(
            "inst",
            bytemuck::cast_slice(&shot.base_frame_instances.instance_records),
        );
        input_checksum.add_part(
            "desc",
            bytemuck::cast_slice(&shot.base_frame_instances.placed_structure_of_instance),
        );
        input_checksum.add_part(
            "imat",
            bytemuck::cast_slice(&shot.base_frame_instances.material_indices),
        );
        for (ray_mask, object_numbers) in &shot.ray_structures.still_groups {
            let object_numbers: Vec<u64> = object_numbers.iter().map(|&object_index| object_index as u64).collect();
            input_checksum.add_part(&format!("group {ray_mask}"), bytemuck::cast_slice(&object_numbers));
        }
        input_checksum.add_part(
            "mats",
            bytemuck::cast_slice(&base_frame_materials_and_lights.materials_for_light),
        );
        input_checksum.add_part(
            "params",
            bytemuck::cast_slice(&base_frame_materials_and_lights.graph_parameters_for_light),
        );
        input_checksum.add_part(
            "lights",
            bytemuck::cast_slice(&base_frame_materials_and_lights.lamp_records_for_light),
        );
        input_checksum.add_part("attr", bytemuck::cast_slice(loaded_scene.attribute_values()));
        input_checksum.add_part("attrtab", bytemuck::cast_slice(&loaded_scene.attribute_layout_table));
        for texture in &loaded_scene.scene.textures {
            let entry_name = format!("tex {} {} {}", texture.width, texture.height, texture.is_srgb);
            input_checksum.add_part(&entry_name, bytemuck::cast_slice(&texture.content_hash));
        }
        let folder_path = LightFolder {
            folder_path: folder_path.clone(),
            folder_byte_limit: (options.light_folder_limit_gb * 1e9) as u64,
        };
        Some(LightOnDisk {
            light_folder: folder_path,
            folder_entry_hash: input_checksum.finish(),
        })
    }
}

impl LightStore<'_> {
    /// The buffers that lie on the disk, and their sizes in bytes.
    fn buffers_kept_on_disk(&self, includes_all_passes: bool) -> Vec<(&GpuBuffer, usize)> {
        let bytes_per_light_buffer = self.shot.shot_plan.point_count * 8;
        let slot_count = self.loaded_scene.lamps_and_changes.lamp_slot_count;
        let mut buffers_and_sizes: Vec<(&GpuBuffer, usize)> = if includes_all_passes {
            let pass_and_lamp_buffers = self.pass_buffers.iter().chain([&self.sun_and_lamp_buffer]);
            pass_and_lamp_buffers
                .map(|buffer| (buffer, bytes_per_light_buffer))
                .collect()
        } else {
            vec![(&self.pass_buffers[self.pass_count - 1], bytes_per_light_buffer)]
        };
        buffers_and_sizes.push((&self.direct_slot_buffer, bytes_per_light_buffer * (slot_count + 1)));
        if slot_count > 0 {
            buffers_and_sizes.push((
                &self.bounced_slot_buffer,
                bytes_per_light_buffer * self.saved_slot_count,
            ));
        }
        buffers_and_sizes
    }
}

pub(super) fn join_ms(all_ms: &[f64]) -> String {
    all_ms
        .iter()
        .map(|ms| format!("{ms:.0}"))
        .collect::<Vec<_>>()
        .join(" + ")
}
