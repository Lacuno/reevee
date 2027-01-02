//! Measures how things move and change between frames: what their light is mixed by, and where they turn back.
use super::*;
use crate::scene::FrameTrack;

pub(super) struct MotionMeter<'a> {
    options: &'a Options,
    loaded_scene: &'a LoadedScene,
    timeline: &'a Timeline<'a>,
    shot: &'a ShotScene<'a>,
    /// per mesh: the corners of its box, in its own space
    pub(super) mesh_box_corners: Vec<[Vec3; 8]>,
}

/// What a frame's changing objects and materials look like.
pub(super) struct ChangingObjectsAndMaterials {
    /// object, and the corners of its box in the world
    pub(super) object_box_corners: Vec<(usize, [Vec3; 8])>,
    /// material, and its values
    pub(super) material_values: Vec<(usize, Vec<f32>)>,
}

/// What a mix of the light at two frames gets wrong in a frame between, as parts of the picture.
#[derive(Default)]
pub(super) struct MixError {
    /// how far things are off the straight way between the two
    pub(super) error_share: f32,
    /// how far things go from the one to the other
    pub(super) movement_share: f32,
}

/// Where in `material_values` the emission stands.
const EMISSION: std::ops::Range<usize> = 8..11;

/// The material glows before or after.
pub(super) fn has_emission(values_before: &[f32], values_after: &[f32]) -> bool {
    values_before[EMISSION]
        .iter()
        .chain(&values_after[EMISSION])
        .any(|&emitted_light| emitted_light > 0.0)
}

/// An object that goes round in its place, or stands: the corners of its box move, their middle hardly does.
pub(super) fn stays_in_place(corners_before: &[Vec3; 8], corners_after: &[Vec3; 8]) -> bool {
    let (movement_sum, squared_movement_sum) = corners_before.iter().zip(corners_after).fold(
        (Vec3::ZERO, 0f32),
        |(movement_sum, squared_movement_sum), (corner_before, corner_after)| {
            (
                movement_sum + (*corner_after - *corner_before),
                squared_movement_sum + (*corner_after - *corner_before).length_squared(),
            )
        },
    );
    (movement_sum / 8.0).length_squared() <= 0.1 * squared_movement_sum / 8.0
}

/// How much of a picture a thing covers, about (its box as the camera sees it; one outside the picture counts too, as
/// its shadow may be seen), and its size in metres.
fn picture_share(corners: &[Vec3; 8], camera: &crate::scene::CameraDescription) -> (f32, f32) {
    let mut edge_lengths = [1, 2, 4].map(|corner_index| corners[0].distance(corners[corner_index]));
    edge_lengths.sort_unstable_by(|a, b| b.total_cmp(a));
    let size_in_metres = corners[0].distance(corners[7]).max(1e-6);
    let eye = Vec3::new(camera.matrix[3], camera.matrix[7], camera.matrix[11]);
    let box_middle = corners.iter().copied().sum::<Vec3>() / 8.0;
    let magnification = camera.lens_mm / box_middle.distance(eye).max(size_in_metres * 0.5);
    let sensor_area = camera.sensor_width_mm * camera.sensor_height_mm.unwrap_or(camera.sensor_width_mm);
    let picture_share = edge_lengths[0] * magnification * edge_lengths[1] * magnification / sensor_area;
    (picture_share.min(1.0), size_in_metres)
}

impl<'a> MotionMeter<'a> {
    pub(super) fn new(
        options: &'a Options,
        loaded_scene: &'a LoadedScene,
        timeline: &'a Timeline<'a>,
        shot: &'a ShotScene<'a>,
    ) -> MotionMeter<'a> {
        let mesh_box_corners = loaded_scene
            .scene
            .meshes
            .iter()
            .map(|mesh| {
                let (lowest_corner, highest_corner) =
                    mesh.positions
                        .iter()
                        .fold((Vec3::MAX, Vec3::MIN), |(lowest_corner, highest_corner), position| {
                            (
                                lowest_corner.min(Vec3::from(*position)),
                                highest_corner.max(Vec3::from(*position)),
                            )
                        });
                std::array::from_fn(|corner_index| {
                    Vec3::new(
                        [lowest_corner.x, highest_corner.x][corner_index & 1],
                        [lowest_corner.y, highest_corner.y][(corner_index >> 1) & 1],
                        [lowest_corner.z, highest_corner.z][corner_index >> 2],
                    )
                })
            })
            .collect();
        MotionMeter {
            options,
            loaded_scene,
            timeline,
            shot,
            mesh_box_corners,
        }
    }

    pub(super) fn box_corners_in_world(&self, mesh_index: usize, matrix: &Matrix) -> [Vec3; 8] {
        self.mesh_box_corners[mesh_index].map(|corner| transform_point(matrix, corner))
    }

    /// The materials that change in the shot.
    fn changing_materials(&self) -> impl Iterator<Item = usize> {
        let material_count = self.loaded_scene.scene.description.materials.len();
        let changing_indices = self.loaded_scene.lamps_and_changes.changing_materials.keys().copied();
        changing_indices.filter(move |&material_index| material_index < material_count)
    }

    /// The values of a material that the mix of the stored light goes by.
    pub(super) fn material_values(&self, materials_and_lights: &MaterialsAndLights, material_index: usize) -> Vec<f32> {
        let material_record = &materials_and_lights.materials_for_light[material_index];
        let mut material_values = vec![
            material_record.alpha,
            material_record.shadow_alpha,
            material_record.surface_weight,
            material_record.roughness,
            material_record.metallic,
        ];
        material_values.extend(&material_record.base_color[..3]);
        material_values.extend(&material_record.emission[..3]);
        let compiled_graphs = self.loaded_scene.material_graphs.as_ref();
        if let Some(material_graph) =
            compiled_graphs.and_then(|compiled_graphs| compiled_graphs.materials.get(material_index))
        {
            let first_parameter = material_graph.first_parameter as usize;
            let graph_parameters = &materials_and_lights.graph_parameters_for_light
                [first_parameter..first_parameter + material_graph.parameter_count as usize];
            material_values.extend(graph_parameters.iter().flatten());
        }
        material_values
    }

    /// Some material glows, and looks otherwise in the one than in the other.
    pub(super) fn emission_differs(
        &self,
        values_before: &MaterialsAndLights,
        values_after: &MaterialsAndLights,
    ) -> bool {
        self.changing_materials().any(|material_index| {
            let (values_before, values_after) = (
                self.material_values(values_before, material_index),
                self.material_values(values_after, material_index),
            );
            values_before != values_after && has_emission(&values_before, &values_after)
        })
    }

    pub(super) fn objects_and_materials_at(&self, track: &FrameTrack) -> Result<ChangingObjectsAndMaterials, String> {
        let (object_states, materials_and_lights) = (
            self.timeline.object_states_at(track),
            self.timeline.materials_and_lights_at(track)?,
        );
        let is_attached_instance = &self.shot.shot_plan.shot_motion.is_attached_instance;
        let instances_and_objects = self.shot.shot_plan.shot_objects.object_of_instance.iter().enumerate();
        Ok(ChangingObjectsAndMaterials {
            object_box_corners: instances_and_objects
                .filter(|&(instance_index, &object_index)| {
                    self.timeline.is_changing_object[object_index]
                        && !is_attached_instance[instance_index]
                        && object_states[object_index].is_visible
                })
                .filter_map(|(_, &object_index)| {
                    let mesh_index = object_states[object_index]
                        .mesh_index
                        .filter(|&mesh_index| mesh_index < self.mesh_box_corners.len())?;
                    Some((
                        object_index,
                        self.box_corners_in_world(mesh_index, &object_states[object_index].matrix),
                    ))
                })
                .collect(),
            material_values: self
                .changing_materials()
                .map(|material_index| {
                    (
                        material_index,
                        self.material_values(&materials_and_lights, material_index),
                    )
                })
                .collect(),
        })
    }

    /// `share_of_after`: how far from `state_before` to `state_after` the light of `state_now` is mixed.
    pub(super) fn light_mix_error(
        &self,
        state_before: &ChangingObjectsAndMaterials,
        state_now: &ChangingObjectsAndMaterials,
        state_after: &ChangingObjectsAndMaterials,
        share_of_after: f32,
        camera: &crate::scene::CameraDescription,
    ) -> MixError {
        let mut mix_error = MixError::default();
        let corners_of_object = |poses: &ChangingObjectsAndMaterials, object_index: usize| {
            let object_and_corners = poses
                .object_box_corners
                .iter()
                .find(|object_and_corners| object_and_corners.0 == object_index);
            object_and_corners.map(|object_and_corners| object_and_corners.1)
        };
        for (object_index, corners) in &state_now.object_box_corners {
            let (Some(state_before), Some(state_after)) = (
                corners_of_object(state_before, *object_index),
                corners_of_object(state_after, *object_index),
            ) else {
                continue;
            };
            if state_before == state_after && state_before == *corners {
                continue;
            }
            let (picture_share, size_in_metres) = picture_share(corners, camera);
            let mean_over_corners =
                |distance_at_corner: &dyn Fn(usize) -> f32| (0..8).map(distance_at_corner).sum::<f32>() / 8.0;
            let mean_error = mean_over_corners(&|corner_index| {
                corners[corner_index].distance(
                    state_before[corner_index]
                        + (state_after[corner_index] - state_before[corner_index]) * share_of_after,
                )
            });
            let mean_movement =
                mean_over_corners(&|corner_index| state_before[corner_index].distance(state_after[corner_index]));
            mix_error.error_share += picture_share * (mean_error / size_in_metres).min(1.0);
            mix_error.movement_share += picture_share * (mean_movement / size_in_metres).min(1.0);
        }
        mix_error
    }

    /// How far a frame has come from one light keyframe to the other, all three as entries of `scene.tracks`: the mean
    /// progress of every changing object (by its surface's way) and material (by its values); by time where nothing can
    /// be measured (a mesh that grows). With --move-mix each counts as much as it covers of the picture: 260 crumbs
    /// outvoted six boards.
    pub(super) fn progress_between(
        &self,
        earlier_track: usize,
        track_now: usize,
        later_track: usize,
    ) -> Result<f32, String> {
        struct Progress {
            share: f64,
            weight: f64,
        }
        let three_tracks =
            [earlier_track, track_now, later_track].map(|track_index| &self.loaded_scene.scene.tracks[track_index]);
        let [states_earlier, states_now, states_later] =
            three_tracks.map(|track| self.timeline.object_states_at(track));
        let materials_and_lights_earlier = self.timeline.materials_and_lights_at(three_tracks[0])?;
        let materials_and_lights_now = self.timeline.materials_and_lights_at(three_tracks[1])?;
        let materials_and_lights_later = self.timeline.materials_and_lights_at(three_tracks[2])?;
        let mut measured_progress: Vec<Progress> = Vec::new();
        let mut add_measurement = |travel_before: f64, travel_after: f64, progress_weight: f64| {
            if travel_before + travel_after > 1e-7 {
                measured_progress.push(Progress {
                    share: travel_before / (travel_before + travel_after),
                    weight: progress_weight,
                })
            }
        };
        let weighs_by_picture_share = self.options.largest_mixed_picture_share > 0.0;
        let mut largest_weight = 0f64;
        let emission_changes = !self.options.has_debug_word("no-idle")
            && self.emission_differs(&materials_and_lights_earlier, &materials_and_lights_later);
        let shot_objects = &self.shot.shot_plan.shot_objects;
        let grid_owner_of = |mesh_index: usize| shot_objects.grid_owner_of_mesh[mesh_index];
        for (instance_index, &object_index) in shot_objects.object_of_instance.iter().enumerate() {
            if !self.timeline.is_changing_object[object_index]
                || self.shot.shot_plan.shot_motion.is_attached_instance[instance_index]
                || !states_now[object_index].is_visible
            {
                continue;
            }
            let [state_earlier, state_now, state_later] = [
                &states_earlier[object_index],
                &states_now[object_index],
                &states_later[object_index],
            ];
            let (Some(mesh_earlier), Some(mesh_now), Some(mesh_later)) =
                (state_earlier.mesh_index, state_now.mesh_index, state_later.mesh_index)
            else {
                continue;
            };
            let mesh_count = self.shot.mesh_records.len();
            if [mesh_earlier, mesh_now, mesh_later]
                .iter()
                .any(|&mesh_index| mesh_index >= mesh_count)
                || grid_owner_of(mesh_earlier) != grid_owner_of(mesh_now)
                || grid_owner_of(mesh_later) != grid_owner_of(mesh_now)
                || (mesh_earlier, state_earlier.matrix) == (mesh_later, state_later.matrix)
            {
                continue;
            }
            let box_earlier = self.box_corners_in_world(mesh_earlier, &state_earlier.matrix);
            let box_now = self.box_corners_in_world(mesh_now, &state_now.matrix);
            let box_later = self.box_corners_in_world(mesh_later, &state_later.matrix);
            // (how far a fan has turned says nothing of how far a glow beside it has come: the light jumped to and fro
            // between the two light keyframes)
            if emission_changes && stays_in_place(&box_earlier, &box_later) && stays_in_place(&box_earlier, &box_now) {
                continue;
            }
            let progress_weight = if weighs_by_picture_share {
                picture_share(&box_now, &three_tracks[1].camera).0 as f64 + 1e-9
            } else {
                1.0
            };
            largest_weight = largest_weight.max(progress_weight);
            add_measurement(
                self.surface_travel((mesh_earlier, &state_earlier.matrix), (mesh_now, &state_now.matrix)),
                self.surface_travel((mesh_now, &state_now.matrix), (mesh_later, &state_later.matrix)),
                progress_weight,
            );
        }
        for material_index in self.changing_materials() {
            let values_at_tracks = [
                &materials_and_lights_earlier,
                &materials_and_lights_now,
                &materials_and_lights_later,
            ]
            .map(|materials_and_lights| self.material_values(materials_and_lights, material_index));
            let value_travel = |values_from: &[f32], values_to: &[f32]| {
                let differences = values_from
                    .iter()
                    .zip(values_to)
                    .map(|(values_from, values_to)| (values_from - values_to).abs() as f64);
                differences.sum::<f64>()
            };
            let progress_weight = if weighs_by_picture_share && largest_weight > 0.0 {
                largest_weight
            } else {
                1.0
            };
            add_measurement(
                value_travel(&values_at_tracks[0], &values_at_tracks[1]),
                value_travel(&values_at_tracks[1], &values_at_tracks[2]),
                progress_weight,
            );
        }
        let progress_share = if measured_progress.is_empty() {
            let frame_numbers = three_tracks.map(|track| track.frame_number);
            (frame_numbers[1] - frame_numbers[0]) as f32 / (frame_numbers[2] - frame_numbers[0]).max(1) as f32
        } else {
            let weighted_sum: f64 = measured_progress
                .iter()
                .map(|measurement| measurement.share * measurement.weight)
                .sum();
            (weighted_sum
                / measured_progress
                    .iter()
                    .map(|measurement| measurement.weight)
                    .sum::<f64>()) as f32
        };
        Ok(progress_share.clamp(0.0, 1.0))
    }

    /// The sum of the ways of some 4,096 vertices.
    fn surface_travel(
        &self,
        (mesh_from, matrix_from): (usize, &Matrix),
        (mesh_to, matrix_to): (usize, &Matrix),
    ) -> f64 {
        let meshes = &self.loaded_scene.scene.meshes;
        let (position_from, position_to) = (&meshes[mesh_from].positions, &meshes[mesh_to].positions);
        position_from
            .iter()
            .zip(position_to)
            .step_by(position_from.len() / 4096 + 1)
            .map(|(position_from, position_to)| {
                let position_from = transform_point(matrix_from, Vec3::from(*position_from));
                position_from.distance(transform_point(matrix_to, Vec3::from(*position_to))) as f64
            })
            .sum()
    }
}
