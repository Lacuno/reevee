//! --tween: which frames can be taken from two finished ones. Compares a frame's tracks with those of its two
//! neighbours: lamps that flicker, materials that jump, objects that do not move evenly. Runs once for each frame
//! between two others, on the CPU. In: tracks.json. Out: a reason to draw the frame in full, or the objects to draw
//! anew.
use super::*;
use crate::scene::{FrameTrack, ObjectState, Scene};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// So many boxes `boxes_of_changes` gives at most; the last one holds the rest.
const MOST_CHANGE_BOXES: usize = 16;
/// Each box is this much larger than what it holds, in metres.
const CHANGE_BOX_MARGIN: f32 = 0.05;

/// Turned by more than 8 degrees (a fan): each of its faces has had other light in the frames before and after, both
/// may be dark where this one shines.
pub(super) fn has_turned(object_matrix: &Matrix, other_matrix: &Matrix) -> bool {
    let (axes, other_axes) = (
        rotation_and_scale_of(object_matrix),
        rotation_and_scale_of(other_matrix),
    );
    let cos_between = |axis: usize| {
        let axis_direction = axes.col(axis).normalize_or_zero();
        axis_direction.dot(other_axes.col(axis).normalize_or_zero())
    };
    axes != other_axes && (0..3).any(|axis| cos_between(axis) < 0.99)
}

/// A frame and the two that it would be taken from.
struct FrameBetweenTwo<'s> {
    track_before: &'s FrameTrack,
    track_now: &'s FrameTrack,
    track_after: &'s FrameTrack,
    /// how far from the one to the other, 0 to 1
    share_of_way: f64,
}

impl<'s> FrameBetweenTwo<'s> {
    fn of(scene: &'s Scene, frame_before: i32, frame_now: i32, frame_after: i32) -> Self {
        let track_of_frame = |frame_number: i32| {
            scene
                .tracks
                .iter()
                .find(|track_of_frame| track_of_frame.frame_number == frame_number)
                .unwrap()
        };
        FrameBetweenTwo {
            track_before: track_of_frame(frame_before),
            track_now: track_of_frame(frame_now),
            track_after: track_of_frame(frame_after),
            share_of_way: (frame_now - frame_before) as f64 / (frame_after - frame_before) as f64,
        }
    }
}

/// The lamps of a frame lie between those of the two it would take from, within 2 % of an even change: nothing
/// flashes, nothing is switched.
pub(super) fn lamps_change_evenly(scene: &Scene, frame_before: i32, frame_now: i32, frame_after: i32) -> bool {
    let FrameBetweenTwo {
        track_before,
        track_now,
        track_after,
        share_of_way,
    } = FrameBetweenTwo::of(scene, frame_before, frame_now, frame_after);
    track_before.lights.len() == track_now.lights.len()
        && track_after.lights.len() == track_now.lights.len()
        && (0..track_now.lights.len()).all(|light_index| {
            track_before.lights[light_index].0 == track_now.lights[light_index].0
                && track_after.lights[light_index].0 == track_now.lights[light_index].0
                && lies_on_even_change(
                    &track_before.lights[light_index].1,
                    &track_now.lights[light_index].1,
                    &track_after.lights[light_index].1,
                    share_of_way,
                )
        })
}

/// Every number in `value_now` is where an even change from `value_before` to `value_after` has it, within 2 %; all else is the same.
fn lies_on_even_change(value_before: &Value, value_now: &Value, value_after: &Value, share_of_way: f64) -> bool {
    match (value_before, value_now, value_after) {
        (Value::Number(value_before), Value::Number(value_now), Value::Number(value_after)) => {
            let [value_before, value_now, value_after] =
                [value_before, value_now, value_after].map(|number| number.as_f64().unwrap_or(0.0));
            let largest_size = value_before.abs().max(value_after.abs()).max(value_now.abs());
            (value_before + (value_after - value_before) * share_of_way - value_now).abs() <= 0.02 * largest_size + 1e-6
        }
        (Value::Array(value_before), Value::Array(value_now), Value::Array(value_after)) => {
            value_before.len() == value_now.len()
                && value_after.len() == value_now.len()
                && (0..value_now.len()).all(|value_index| {
                    lies_on_even_change(
                        &value_before[value_index],
                        &value_now[value_index],
                        &value_after[value_index],
                        share_of_way,
                    )
                })
        }
        (Value::Object(value_before), Value::Object(value_now), Value::Object(value_after)) => {
            value_before.len() == value_now.len()
                && value_after.len() == value_now.len()
                && value_now.iter().all(|(key, value_now)| {
                    let values_beside = value_before.get(key).zip(value_after.get(key));
                    values_beside.is_some_and(|(value_before, value_after)| {
                        lies_on_even_change(value_before, value_now, value_after, share_of_way)
                    })
                })
        }
        _ => value_before == value_now && value_after == value_now,
    }
}

/// What the track says of a material in its frame.
fn material_change_in<'t>(track: &'t FrameTrack, material_index: usize) -> Option<&'t Value> {
    let mut material_changes = track.materials.iter();
    material_changes
        .find(|(changed_material, _)| *changed_material == material_index)
        .map(|(_, material_change)| material_change)
}

/// The materials that do not change evenly between the two neighbours of a frame.
pub(super) fn find_uneven_materials(
    scene: &Scene,
    frame_before: i32,
    frame_now: i32,
    frame_after: i32,
) -> HashSet<usize> {
    let FrameBetweenTwo {
        track_before,
        track_now,
        track_after,
        share_of_way,
    } = FrameBetweenTwo::of(scene, frame_before, frame_now, frame_after);
    let changes_evenly = |material_index: usize| {
        let [track_before, track_now, track_after] = [track_before, track_now, track_after]
            .map(|track| material_change_in(track, material_index).unwrap_or(&Value::Null));
        // (what a value inside a node graph does to the look is not known: any change of it counts)
        let graph_values_in = |material_change: &Value| material_change.get("graph_set").cloned();
        graph_values_in(track_before) == graph_values_in(track_now)
            && graph_values_in(track_after) == graph_values_in(track_now)
            && lies_on_even_change(track_before, track_now, track_after, share_of_way)
    };
    [track_before, track_now, track_after]
        .iter()
        .flat_map(|track| track.materials.iter().map(|(material_index, _)| *material_index))
        .filter(|&material_index| !changes_evenly(material_index))
        .collect()
}

/// Lowest and highest corner.
type BoxCorners = ([f32; 3], [f32; 3]);
const EMPTY_BOX: BoxCorners = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);

fn extend_box(box_corners: &mut BoxCorners, lowest: [f32; 3], highest: [f32; 3]) {
    for axis in 0..3 {
        box_corners.0[axis] = box_corners.0[axis].min(lowest[axis]);
        box_corners.1[axis] = box_corners.1[axis].max(highest[axis]);
    }
}

/// The boxes (lowest, highest corner) of all that moves, comes, goes or changes its shape or look in these frames.
pub(super) fn boxes_of_changes(
    scene: &Scene,
    frame_numbers: &[i32],
    object_states_at: &dyn Fn(&FrameTrack) -> Vec<ObjectState>,
) -> Vec<[f32; 4]> {
    let tracks: Vec<_> = scene
        .tracks
        .iter()
        .filter(|track| frame_numbers.contains(&track.frame_number))
        .collect();
    let states_of_frames: Vec<_> = tracks.iter().map(|track| object_states_at(track)).collect();
    let mut change_boxes: Vec<BoxCorners> = Vec::new();
    let Some(first_states) = states_of_frames.first() else {
        return vec![];
    };
    let changing_materials = find_changing_materials(&tracks);
    for object_index in 0..first_states.len() {
        let mut object_materials = first_states[object_index].material_of_slot.iter().flatten();
        let has_changing_material = object_materials.any(|material_index| changing_materials.contains(material_index));
        let stays_the_same = |object_states: &Vec<ObjectState>| {
            object_states[object_index].matrix == first_states[object_index].matrix
                && object_states[object_index].mesh_index == first_states[object_index].mesh_index
                && object_states[object_index].is_visible == first_states[object_index].is_visible
                && object_states[object_index].material_of_slot == first_states[object_index].material_of_slot
        };
        if !has_changing_material && states_of_frames.iter().all(stays_the_same) {
            continue;
        }
        let box_corners = box_around_object_states(
            scene,
            states_of_frames
                .iter()
                .map(|object_states| &object_states[object_index]),
        );
        if box_corners.0[0] > box_corners.1[0] {
            continue;
        }
        if change_boxes.len() < MOST_CHANGE_BOXES {
            change_boxes.push(box_corners);
        } else {
            extend_box(&mut change_boxes[MOST_CHANGE_BOXES - 1], box_corners.0, box_corners.1);
        }
    }
    let as_shader_corner = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
    change_boxes
        .iter()
        .flat_map(|(lowest, highest)| [as_shader_corner(*lowest), as_shader_corner(*highest)])
        .collect()
}

fn find_changing_materials(tracks: &[&FrameTrack]) -> HashSet<usize> {
    let material_changes = tracks.iter().flat_map(|track| track.materials.iter());
    let has_changed = |material_index: &usize| {
        tracks
            .iter()
            .any(|track| material_change_in(track, *material_index) != material_change_in(tracks[0], *material_index))
    };
    material_changes
        .map(|(material_index, _)| *material_index)
        .filter(has_changed)
        .collect()
}

/// The box round one object in all of its states where it can be seen.
fn box_around_object_states<'s>(scene: &Scene, object_states: impl Iterator<Item = &'s ObjectState>) -> BoxCorners {
    let mut box_in_world = EMPTY_BOX;
    let mut corners_of_mesh: HashMap<usize, BoxCorners> = HashMap::new();
    for object_state in object_states.filter(|object_state| object_state.is_visible) {
        let Some(mesh_index) = object_state.mesh_index else {
            continue;
        };
        let (lowest, highest) = *corners_of_mesh.entry(mesh_index).or_insert_with(|| {
            let mut box_of_mesh = EMPTY_BOX;
            for &position in &scene.meshes[mesh_index].positions {
                extend_box(&mut box_of_mesh, position, position);
            }
            box_of_mesh
        });
        if lowest[0] > highest[0] {
            continue;
        }
        for corner_index in 0..8 {
            let corner: [f32; 3] = std::array::from_fn(|axis| {
                if corner_index & (1 << axis) == 0 {
                    lowest[axis]
                } else {
                    highest[axis]
                }
            });
            let corner_in_world: [f32; 3] = std::array::from_fn(|axis| {
                let matrix_row = matrix_row(&object_state.matrix, axis);
                matrix_row[0] * corner[0] + matrix_row[1] * corner[1] + matrix_row[2] * corner[2] + matrix_row[3]
            });
            extend_box(
                &mut box_in_world,
                corner_in_world.map(|position| position - CHANGE_BOX_MARGIN),
                corner_in_world.map(|position| position + CHANGE_BOX_MARGIN),
            );
        }
    }
    box_in_world
}
