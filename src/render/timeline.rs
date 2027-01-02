//! tracks.json as functions: where everything stands in a frame, and what its materials, its sun and its lamps are.
//! Nothing here depends on the frame before or on what was rendered, so a frame looks the same in any run.
use super::*;
use crate::scene::FrameTrack;

pub(super) struct Timeline<'a> {
    options: &'a Options,
    loaded_scene: &'a LoadedScene,
    /// the objects as scene.json has them
    pub(super) unanimated_object_states: Vec<ObjectState>,
    /// per object: some frame of the shot changes it or one of its materials. Taken from all of tracks.json, not from
    /// the rendered frames. The objects that stand still are merged into one ray structure.
    pub(super) is_changing_object: Vec<bool>,
    /// for tests: every lamp casts shadows (shows whether the exported shadow flags explain a difference)
    all_lamps_cast_shadows: bool,
    /// for tests: every light but the sun times this
    lamp_strength_factor: f32,
    /// with --light-threshold: EEVEE's threshold below which a lamp ends, else 0
    eevee_light_threshold: f32,
}

/// What a frame looks like, apart from where the objects stand.
pub(super) struct MaterialsAndLights {
    pub(super) material_records: Vec<MaterialRecord>,
    /// per material: light can pass it
    pub(super) lets_light_through: Vec<bool>,
    /// as the stored light sees them: without the changes that leave it as it is
    pub(super) materials_for_light: Vec<MaterialRecord>,
    pub(super) graph_parameters: Vec<[f32; 4]>,
    pub(super) graph_parameters_for_light: Vec<[f32; 4]>,
    /// what the light in each lamp slot is multiplied with
    pub(super) slot_strengths: [[f32; 4]; LAMP_SLOT_LIMIT],
    pub(super) sun: Sun,
    pub(super) lamp_records: Vec<LampRecord>,
    /// as the stored light sees them: those with a slot of their own at full strength, those without a bounce switched
    /// off
    pub(super) lamp_records_for_light: Vec<LampRecord>,
}

impl<'a> Timeline<'a> {
    pub(super) fn new(options: &'a Options, loaded_scene: &'a LoadedScene) -> Timeline<'a> {
        let unanimated_object_states = loaded_scene
            .scene
            .description
            .objects
            .iter()
            .enumerate()
            .map(|(object_index, object)| ObjectState {
                mesh_index: loaded_scene.scene.mesh_of_object[object_index],
                matrix: object.matrix,
                is_visible: object.visible,
                material_of_slot: loaded_scene.scene.materials_of_object[object_index].clone(),
            })
            .collect();
        let lamp_strength_factor = std::env::var("REEVEE_LIGHT_SCALE")
            .ok()
            .and_then(|factor_text| factor_text.parse().ok())
            .unwrap_or(1.0);
        Timeline {
            options,
            loaded_scene,
            unanimated_object_states,
            is_changing_object: find_changing_objects(loaded_scene),
            all_lamps_cast_shadows: std::env::var("REEVEE_FORCE_LIGHT_SHADOW").is_ok(),
            lamp_strength_factor,
            eevee_light_threshold: find_eevee_light_threshold(options, loaded_scene),
        }
    }

    /// Place, mesh, visibility and materials of every object in a frame.
    pub(super) fn object_states_at(&self, track: &FrameTrack) -> Vec<ObjectState> {
        let mut object_states = self.unanimated_object_states.clone();
        for object_change in &track.objects {
            if object_change.object_index >= object_states.len() {
                continue;
            }
            let object_state = &mut object_states[object_change.object_index];
            if let Some(new_matrix) = object_change.matrix {
                object_state.matrix = new_matrix;
            }
            if let Some(is_visible) = object_change.visible {
                object_state.is_visible = is_visible;
            }
            if let Some(new_mesh_index) = object_change.mesh_index {
                object_state.mesh_index = Some(new_mesh_index);
            }
            if let Some(new_materials) = &object_change.materials {
                object_state.material_of_slot = new_materials.clone();
            }
        }
        object_states
    }

    /// Materials, sun and lamps of a frame.
    pub(super) fn materials_and_lights_at(&self, track: &FrameTrack) -> Result<MaterialsAndLights, String> {
        let (mut changed_materials, mut graph_parameters, mut graph_parameters_for_light) =
            self.materials_with_changes(track)?;
        if !self.options.has_debug_word("no-idle") {
            self.reset_idle_parameters(track, &mut graph_parameters_for_light);
        }
        self.set_surfaces_from_graphs(&graph_parameters, &mut changed_materials.records);
        let mut materials_for_light = changed_materials.records.clone();
        if !self.options.has_debug_word("no-idle") {
            self.reset_idle_records(
                track,
                &graph_parameters_for_light,
                &changed_materials.records,
                &mut materials_for_light,
            );
        }
        let (lamp_records, lamp_records_for_light, slot_strengths) = self.lamps_at(track);
        Ok(MaterialsAndLights {
            material_records: changed_materials.records,
            lets_light_through: changed_materials.lets_light_through,
            materials_for_light,
            graph_parameters: std::mem::take(&mut graph_parameters),
            graph_parameters_for_light,
            slot_strengths,
            sun: self.sun_at(track),
            lamp_records,
            lamp_records_for_light,
        })
    }

    /// The material records and the graphs' parameters with the frame's changes: as the picture sees them, and the
    /// parameters once more as the stored light sees them.
    #[allow(clippy::type_complexity)]
    fn materials_with_changes(
        &self,
        track: &FrameTrack,
    ) -> Result<(MaterialSet, Vec<[f32; 4]>, Vec<[f32; 4]>), String> {
        let loaded_scene = self.loaded_scene;
        let mut graph_parameters = loaded_scene.unanimated_parameters.clone();
        let mut graph_parameters_for_light = loaded_scene.unanimated_parameters.clone();
        let mut changed_materials = loaded_scene.unanimated_materials.clone();
        for (material_index, material_change) in &track.materials {
            if *material_index >= loaded_scene.scene.description.materials.len() {
                continue;
            }
            let graph_values = material_change
                .get("graph_set")
                .and_then(|graph_values| graph_values.as_object());
            if let (Some(compiled_graphs), Some(graph_values)) = (&loaded_scene.material_graphs, graph_values) {
                for (value_name, new_value) in graph_values {
                    let changed_parameters = compiled_graphs
                        .parameters_changed_by(*material_index, value_name, new_value)
                        .map_err(|error| format!("frame {}: {error}", track.frame_number))?;
                    for (parameter_slot, new_parameter_value) in changed_parameters {
                        graph_parameters[parameter_slot] = new_parameter_value;
                        // ripples that drift change nothing in the stored light, which knows no bumps
                        if !compiled_graphs.parameter_is_only_for_bumps[parameter_slot] {
                            graph_parameters_for_light[parameter_slot] = new_parameter_value;
                        }
                    }
                }
            }
            let mut material_json = loaded_scene.scene.material_json[*material_index].clone();
            if let (Some(material_json), Some(material_change)) =
                (material_json.as_object_mut(), material_change.as_object())
            {
                for (value_name, new_value) in material_change {
                    material_json.insert(value_name.clone(), new_value.clone());
                }
            }
            match serde_json::from_value::<crate::scene::MaterialDescription>(material_json) {
                Ok(description) => {
                    (
                        changed_materials.records[*material_index],
                        changed_materials.lets_light_through[*material_index],
                    ) = new_material_record(
                        &loaded_scene.scene,
                        &description,
                        loaded_scene.graph_and_attributes_of(*material_index),
                    );
                }
                Err(error) => eprintln!(
                    "frame {}: material {material_index} override: {error}",
                    track.frame_number
                ),
            }
        }
        Ok((changed_materials, graph_parameters, graph_parameters_for_light))
    }

    /// A value that changes nothing at what the others are (a pattern whose weight is 0) stands still for the stored
    /// light, which would be worked out again for it.
    fn reset_idle_parameters(&self, track: &FrameTrack, graph_parameters_for_light: &mut [[f32; 4]]) {
        let loaded_scene = self.loaded_scene;
        let Some(compiled_graphs) = &loaded_scene.material_graphs else {
            return;
        };
        let unanimated_parameters = &loaded_scene.unanimated_parameters;
        for (material_index, _) in track.materials.iter().filter(|(material_index, material_change)| {
            *material_index < loaded_scene.scene.description.materials.len()
                && material_change.get("graph_set").is_some()
        }) {
            let attribute_ranges: Vec<_> = compiled_graphs.materials[*material_index]
                .attributes
                .iter()
                .map(|attribute_name| {
                    let attribute_index = loaded_scene
                        .attribute_names
                        .iter()
                        .position(|track_key| track_key == attribute_name);
                    attribute_index.and_then(|attribute_index| loaded_scene.attribute_ranges[attribute_index])
                })
                .collect();
            for (track_key, parameter_slots) in &compiled_graphs.materials[*material_index].parameters_of_track_key {
                let is_changed = parameter_slots.iter().any(|&parameter_slot| {
                    graph_parameters_for_light[parameter_slot as usize]
                        != unanimated_parameters[parameter_slot as usize]
                });
                if is_changed
                    && compiled_graphs.leaves_light_unchanged_now(
                        *material_index,
                        track_key,
                        graph_parameters_for_light,
                        &attribute_ranges,
                    )
                {
                    for &parameter_slot in parameter_slots.iter() {
                        graph_parameters_for_light[parameter_slot as usize] =
                            unanimated_parameters[parameter_slot as usize];
                    }
                }
            }
        }
    }

    /// Materials without a record of their own get one from what their graph gives with these parameters.
    fn set_surfaces_from_graphs(&self, graph_parameters: &[[f32; 4]], material_records: &mut [MaterialRecord]) {
        if let Some(compiled_graphs) = &self.loaded_scene.material_graphs {
            for material_index in (0..self.loaded_scene.scene.description.materials.len())
                .filter(|&material_index| self.loaded_scene.has_graph_alone(material_index))
            {
                set_surface(
                    &mut material_records[material_index],
                    compiled_graphs.approximate_surface_of(material_index, graph_parameters),
                );
            }
        }
    }

    /// The light passes read a graph alone; the record of its material only helps to choose what gets rays of its own.
    /// So the record stands still where the graph does.
    fn reset_idle_records(
        &self,
        track: &FrameTrack,
        graph_parameters_for_light: &[[f32; 4]],
        material_records: &[MaterialRecord],
        material_records_for_light: &mut [MaterialRecord],
    ) {
        let loaded_scene = self.loaded_scene;
        let Some(compiled_graphs) = &loaded_scene.material_graphs else {
            return;
        };
        for &(material_index, _) in track.materials.iter().filter(|(material_index, _)| {
            *material_index < loaded_scene.scene.description.materials.len()
                && loaded_scene.graph_and_attributes_of(*material_index).is_some()
        }) {
            let first_parameter = compiled_graphs.materials[material_index].first_parameter as usize;
            let parameter_range =
                first_parameter..first_parameter + compiled_graphs.materials[material_index].parameter_count as usize;
            let unanimated_record = &loaded_scene.unanimated_materials.records[material_index];
            if graph_parameters_for_light[parameter_range.clone()]
                == loaded_scene.unanimated_parameters[parameter_range]
                && material_records[material_index].flags == unanimated_record.flags
            {
                material_records_for_light[material_index] = *unanimated_record;
                if loaded_scene.has_graph_alone(material_index) {
                    set_surface(
                        &mut material_records_for_light[material_index],
                        compiled_graphs.approximate_surface_of(material_index, graph_parameters_for_light),
                    );
                }
            }
        }
    }

    fn sun_at(&self, track: &FrameTrack) -> Sun {
        let loaded_scene = self.loaded_scene;
        let mut sun = loaded_scene.sun;
        for (light_index, light_change) in &track.lights {
            if Some(*light_index) != loaded_scene.sun_index {
                continue;
            }
            let light_description = &loaded_scene.scene.description.lights[*light_index];
            let changed_number = |value_name: &str| {
                light_change
                    .get(value_name)
                    .and_then(|json_number| json_number.as_f64())
                    .map(|json_number| json_number as f32)
            };
            let sun_matrix: Matrix = light_change
                .get("matrix")
                .and_then(|sun_matrix| serde_json::from_value(sun_matrix.clone()).ok())
                .unwrap_or(light_description.matrix);
            let direction = Vec3::new(sun_matrix[2], sun_matrix[6], sun_matrix[10]).normalize();
            let sun_color: [f32; 3] = light_change
                .get("color")
                .and_then(|sun_color| serde_json::from_value(sun_color.clone()).ok())
                .unwrap_or(light_description.color);
            let sun_strength = changed_number("energy").unwrap_or(light_description.energy);
            let sun_angle = changed_number("angle").unwrap_or(light_description.angle);
            let is_visible = light_change
                .get("visible")
                .and_then(|visible| visible.as_bool())
                .unwrap_or(light_description.visible);
            sun = Sun {
                irradiance: if is_visible {
                    [
                        sun_color[0] * sun_strength,
                        sun_color[1] * sun_strength,
                        sun_color[2] * sun_strength,
                        1.0,
                    ]
                } else {
                    [0.0; 4]
                },
                direction: [direction.x, direction.y, direction.z, 0.0],
                radius_tangent: (sun_angle * 0.5).tan(),
            };
        }
        sun
    }

    /// The lamps of a frame for the picture, the same lamps for the stored light, and the strengths of the lamp slots.
    fn lamps_at(&self, track: &FrameTrack) -> (Vec<LampRecord>, Vec<LampRecord>, [[f32; 4]; LAMP_SLOT_LIMIT]) {
        let scene = &self.loaded_scene.scene;
        let lamps_and_changes = &self.loaded_scene.lamps_and_changes;
        let brightest_track = lamps_and_changes.lamp_group_brightest_track;
        let mut lamp_records: Vec<LampRecord> = Vec::new();
        let mut lamp_records_for_light: Vec<LampRecord> = Vec::new();
        let mut slot_strengths = [[0f32; 4]; LAMP_SLOT_LIMIT];
        let light_change_in = |track: &'a FrameTrack, light_index: usize| {
            track
                .lights
                .iter()
                .find(|light_change| light_change.0 == light_index)
                .map(|light_change| &light_change.1)
        };
        for &light_index in &lamps_and_changes.lamps_that_can_shine {
            let light_description = &scene.description.lights[light_index];
            let own_lamp_slot = lamps_and_changes
                .lights_with_own_slot
                .iter()
                .position(|other_light_index| *other_light_index == light_index)
                .map(|lamp_slot| if brightest_track.is_some() { 0 } else { lamp_slot });
            let light_change = track
                .lights
                .iter()
                .find(|light_change| light_change.0 == light_index)
                .map(|light_change| &light_change.1);
            let slot_or_none = own_lamp_slot.map_or(-1, |lamp_slot| lamp_slot as i32);
            let mut frame_lamp = new_lamp_record(
                light_description,
                light_change,
                slot_or_none,
                self.eevee_light_threshold,
            );
            if self.all_lamps_cast_shadows {
                frame_lamp.side_u_and_shadow[3] = 1.0;
            }
            for channel in 0..3 {
                frame_lamp.radiance_and_blend[channel] *= self.lamp_strength_factor;
            }
            // an area lamp without shadows that stands still is smooth: its direct light is stored, exact at each point
            if own_lamp_slot.is_none()
                && frame_lamp.side_u_and_shadow[3] < 0.5
                && frame_lamp.center_and_kind[3] < 1.5
                && light_description.bounces
            {
                frame_lamp.slot_area_and_cutoff[2] = 1.0;
            }
            lamp_records.push(frame_lamp);
            if !light_description.bounces {
                lamp_records_for_light.push(lamp_without_stored_light());
                continue;
            }
            if let (Some(_), Some(brightest_track)) = (own_lamp_slot, brightest_track) {
                let brightest_change = light_change_in(&scene.tracks[brightest_track], light_index);
                let mut brightest_lamp =
                    new_lamp_record(light_description, brightest_change, 0, self.eevee_light_threshold);
                (0..3).for_each(|channel| brightest_lamp.radiance_and_blend[channel] *= self.lamp_strength_factor);
                let strongest_channel = |frame_lamp: &LampRecord| {
                    frame_lamp.radiance_and_blend[0]
                        .max(frame_lamp.radiance_and_blend[1])
                        .max(frame_lamp.radiance_and_blend[2])
                };
                let (current_strength, full_strength) =
                    (strongest_channel(&frame_lamp), strongest_channel(&brightest_lamp));
                // (a black lamp says nothing about the common factor)
                if full_strength > 0.0 {
                    slot_strengths[..3].fill([
                        current_strength / full_strength,
                        current_strength / full_strength,
                        current_strength / full_strength,
                        0.0,
                    ]);
                }
                frame_lamp.radiance_and_blend = brightest_lamp.radiance_and_blend;
                frame_lamp.slot_area_and_cutoff[3] = brightest_lamp.slot_area_and_cutoff[3];
            } else if let Some(lamp_slot) = own_lamp_slot {
                slot_strengths[lamp_slot] = [
                    frame_lamp.radiance_and_blend[0],
                    frame_lamp.radiance_and_blend[1],
                    frame_lamp.radiance_and_blend[2],
                    0.0,
                ];
                (
                    frame_lamp.radiance_and_blend[0],
                    frame_lamp.radiance_and_blend[1],
                    frame_lamp.radiance_and_blend[2],
                ) = (1.0, 1.0, 1.0);
            }
            lamp_records_for_light.push(frame_lamp);
        }
        (lamp_records, lamp_records_for_light, slot_strengths)
    }
}

/// Sets what a graph gives: colour, kind of surface, metal, glow.
fn set_surface(material_record: &mut MaterialRecord, graph_surface: crate::graph::GraphSurface) {
    // (glass that absorbs keeps the colour that it takes away)
    if material_record.flags & MF_ABSORB == 0 {
        material_record.base_color[..3].copy_from_slice(&graph_surface.color);
    }
    (material_record.surface_weight, material_record.metallic) = (graph_surface.closure_weight, graph_surface.metallic);
    material_record.emission[..3].copy_from_slice(&graph_surface.emission);
}

fn find_changing_objects(loaded_scene: &LoadedScene) -> Vec<bool> {
    let mut is_changing_object = vec![false; loaded_scene.scene.description.objects.len()];
    for object_change in loaded_scene.scene.tracks.iter().flat_map(|track| &track.objects) {
        if object_change.object_index < is_changing_object.len() {
            is_changing_object[object_change.object_index] = true;
        }
    }
    for (object_index, materials) in loaded_scene.scene.materials_of_object.iter().enumerate() {
        if materials.iter().flatten().any(|material_index| {
            loaded_scene
                .lamps_and_changes
                .changing_materials
                .contains_key(material_index)
        }) {
            is_changing_object[object_index] = true;
        }
    }
    if std::env::var("REEVEE_NO_MERGE").is_ok() {
        is_changing_object.fill(true);
    }
    is_changing_object
}

fn find_eevee_light_threshold(options: &Options, loaded_scene: &LoadedScene) -> f32 {
    if !options.uses_eevee_light_threshold {
        return 0.0;
    }
    let threshold = loaded_scene
        .scene
        .description
        .eevee
        .as_ref()
        .and_then(|eevee| eevee.get("light_threshold"))
        .and_then(|threshold| threshold.as_f64())
        .unwrap_or(0.01) as f32;
    eprintln!("lights: EEVEE's light threshold {threshold} reproduced (influence radius sqrt(P x 0.01 / threshold) m)");
    threshold
}
