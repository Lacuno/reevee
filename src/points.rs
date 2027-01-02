//! The points that the light of the surfaces is kept at: how they lie on the meshes, which of them an update takes, and
//! copies and hashes of their light.
mod layout;
mod mesh_facts;
mod pages;
mod par;
mod rooms;
mod shells;
mod sources;
use crate::geometry::*;
use crate::gpu::{Gpu, GpuBuffer};
use crate::render::number_from_environment;
use crate::scene::{Matrix, ObjectState, Scene};
use crate::types::*;
use glam::Vec3;
pub(crate) use layout::*;
pub(crate) use mesh_facts::*;
pub(crate) use par::*;
pub(crate) use sources::*;

/// A surface that moved matters within this many times its move (see render/light_difference.rs).
pub(crate) const REACH_PER_METRE_MOVED: f32 = 30.0;
/// An update computes one point in so many again whatever the test rays say, and its whole group where it changed.
pub(crate) const POINTS_IN_SAMPLE_GROUP: u32 = 128;
/// How much fewer rays the points get that no camera sees: a byte for each pass (rays >> it), the lowest for pass 0.
pub(crate) const RAY_HALVINGS_OF_UNSEEN_POINTS: u32 = 0x03030304;
/// An object with more points is computed anew when it grows, not mixed.
pub(crate) const MOST_POINTS_OF_GROWING_OBJECT: u32 = 200_000;
/// So many points the finer cells near a camera may cost (REEVEE_NEAR_CELL).
pub(crate) const MOST_POINTS_NEAR_CAMERAS: usize = 3_000_000;
/// A point that a seen one looks at is computed itself if it is so near, in metres.
pub(crate) const NEAR_SEEN_POINT_M: f32 = 0.5;
/// The light of a point has changed if it did by more than this share of itself and this share of the shot's mean
/// light.
pub(crate) const VISIBLE_SHARE_OF_LIGHT: f32 = 0.015;
pub(crate) const VISIBLE_SHARE_OF_MEAN_LIGHT: f32 = 0.005;
/// The instance mask bits of the indirect rays (MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR).
pub(crate) const RAY_MASK_OF_INDIRECT_RAYS: u32 = 16 | 32;

// Marks in the first number of a point, above the instance:
/// no camera sees it, but it lies near one that is seen (NEAR_A_SEEN_POINT): a few of these make much of its light
pub(crate) const POINT_IS_NEAR_SEEN: u32 = 0x8000_0000;
/// some camera of the shot sees it (all of an object that changes)
pub(crate) const POINT_IS_SEEN: u32 = 0x4000_0000;
/// it takes the light of one point of its block of 4 x 4 (`source_of_copy`)
pub(crate) const POINT_IS_COPY: u32 = 0x2000_0000;
/// it is small in every picture
pub(crate) const POINT_IS_SMALL: u32 = 0x1000_0000;
/// In the third number: the light of the side opposite the winding's front.
pub(crate) const POINT_IS_ON_BACK: u32 = 0x4000_0000;

pub(crate) fn mean_of(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

pub(crate) fn distance_to_box(position: Vec3, box_low: Vec3, box_high: Vec3) -> f32 {
    (box_low - position).max(position - box_high).max(Vec3::ZERO).length()
}

/// Where a point lies in its triangle's grid, which has `cells` cells along an edge (0: no grid, it lies at a vertex).
#[derive(Clone, Copy)]
struct PlaceInGrid {
    row: u32,
    column: u32,
    cells_per_edge: u32,
}

impl PlaceInGrid {
    fn of_point(point: &[u32; 4]) -> PlaceInGrid {
        PlaceInGrid {
            row: point[2] & 0xffff,
            column: point[2] >> 16 & 0x3fff,
            cells_per_edge: point[3] & 0xff,
        }
    }

    /// How many points of the grid come before this place.
    fn points_before(self) -> u32 {
        self.row * (self.cells_per_edge + 1) - self.row * self.row.wrapping_sub(1) / 2 + self.column
    }

    fn at_row_and_column(self, (row, column): (u32, u32)) -> PlaceInGrid {
        PlaceInGrid { row, column, ..self }
    }
}

/// The point whose light a copy takes.
pub(crate) fn source_of_copy(point_index: u32, point_record: &[u32; 4]) -> u32 {
    let place_in_grid = PlaceInGrid::of_point(point_record);
    let source_place = place_in_grid.at_row_and_column(computed_place_of_block(
        place_in_grid.cells_per_edge,
        place_in_grid.row,
        place_in_grid.column,
    ));
    point_index - place_in_grid.points_before() + source_place.points_before()
}

/// Row and column of the point that is computed for a block of 4 x 4.
pub(crate) fn computed_place_of_block(cells_per_edge: u32, row: u32, column: u32) -> (u32, u32) {
    let (row, column) = (row & !3, column & !3);
    if row + column + 2 <= cells_per_edge {
        (row + 1, column + 1)
    } else {
        (row, column)
    }
}

/// The whole block of a point: first the one that is computed, then those that copy it (the point alone if it is
/// neither). An update always takes whole blocks.
pub(crate) fn for_each_in_block(point_index: u32, point_records: &[[u32; 4]], mut visit_point: impl FnMut(usize)) {
    let point_record = &point_records[point_index as usize];
    if point_record[0] == u32::MAX || PlaceInGrid::of_point(point_record).cells_per_edge == 0 {
        return visit_point(point_index as usize);
    }
    let source_point = source_of_copy(point_index, point_record);
    if point_record[0] & POINT_IS_COPY == 0 && source_point != point_index {
        return visit_point(point_index as usize); // (inside a block, but computed itself)
    }
    visit_point(source_point as usize);
    let place_in_grid = PlaceInGrid::of_point(&point_records[source_point as usize]);
    let first_point_of_grid = source_point - place_in_grid.points_before();
    let (first_row, first_column) = (place_in_grid.row & !3, place_in_grid.column & !3);
    for row in first_row..=(first_row + 3).min(place_in_grid.cells_per_edge) {
        for column in first_column..=(first_column + 3) {
            if row + column <= place_in_grid.cells_per_edge
                && (row, column) != (place_in_grid.row, place_in_grid.column)
            {
                let other_point =
                    (first_point_of_grid + place_in_grid.at_row_and_column((row, column)).points_before()) as usize;
                if point_records[other_point][0] != u32::MAX && point_records[other_point][0] & POINT_IS_COPY != 0 {
                    visit_point(other_point);
                }
            }
        }
    }
}

// What an update notes of each point:
/// its light before the update is saved
pub(crate) const STATE_SAVED: u8 = 1;
/// in a list whose passes run
pub(crate) const STATE_LISTED: u8 = 2;
/// the sample of a group: it goes without its block
pub(crate) const STATE_SAMPLE: u8 = 16;

/// An update's list with the blocks of its points added, every point once. What was not saved yet goes to `unsaved_points`
/// too. (Points that came in without being marked as listed were once added again as their own block: all their rays
/// were traced twice, a third of an update's first bounce.)
pub(crate) fn add_whole_blocks(
    point_indices: Vec<u32>,
    point_records: &[[u32; 4]],
    needed_passes: &[u8],
    state_bits_of_point: &mut [u8],
    unsaved_points: &mut Vec<u32>,
) -> Vec<u32> {
    point_indices
        .iter()
        .for_each(|&point_index| state_bits_of_point[point_index as usize] |= STATE_LISTED);
    let mut points_with_blocks = point_indices.clone();
    let has_block = |point_index: &u32| state_bits_of_point[*point_index as usize] & STATE_SAMPLE == 0;
    for point_index in point_indices.iter().copied().filter(has_block).collect::<Vec<_>>() {
        for_each_in_block(point_index, point_records, |other_point| {
            if state_bits_of_point[other_point] & STATE_LISTED == 0 && needed_passes[other_point] != 0 {
                if state_bits_of_point[other_point] == 0 {
                    unsaved_points.push(other_point as u32);
                }
                state_bits_of_point[other_point] |= STATE_SAVED | STATE_LISTED;
                points_with_blocks.push(other_point as u32);
            }
        });
    }
    points_with_blocks
}

/// Each triangle's corners in the world as bits: a triangle that stands still has the same in two scene states.
pub(crate) fn world_triangles_as_bits(mesh: &crate::scene::Mesh, matrix: &Matrix) -> Vec<[[u32; 3]; 3]> {
    let world_position_bits = |position: &[f32; 3]| {
        transform_point(matrix, Vec3::from(*position))
            .to_array()
            .map(f32::to_bits)
    };
    let world_positions: Vec<[u32; 3]> = mesh.positions.iter().map(world_position_bits).collect();
    mesh.indices
        .chunks_exact(3)
        .map(|corners| [0, 1, 2].map(|corner_index| world_positions[corners[corner_index] as usize]))
        .collect()
}

/// Neighbouring points of which an update computes one whatever the test rays say.
#[derive(Clone)]
pub(crate) struct SampleGroup {
    pub(crate) first_point: u32,
    pub(crate) point_count: u32,
    /// the one that is computed
    pub(crate) sample_point: u32,
}

/// A group never spans two objects, so every object has at least one.
pub(crate) fn sample_groups(
    layout: &PointLayout,
    mesh_records: &[MeshRecord],
    mesh_of_instance: &[usize],
    points_in_group: u32,
) -> Vec<SampleGroup> {
    let mut new_groups = Vec::new();
    for (&first_point, &mesh_index) in layout.first_point_of_instance.iter().zip(mesh_of_instance) {
        let point_count = if mesh_records[mesh_index].triangle_count > 0 {
            layout.point_count_of_mesh[mesh_index]
        } else {
            0
        };
        for offset in (0..point_count).step_by(points_in_group as usize) {
            let first_point_of_group = first_point + offset;
            let points_in_this_group = (point_count - offset).min(points_in_group);
            new_groups.push(SampleGroup {
                first_point: first_point_of_group,
                point_count: points_in_this_group,
                sample_point: first_point_of_group + points_in_this_group / 2,
            });
        }
    }
    new_groups
}

/// The colour of a stored light (half floats).
pub(crate) fn color_from_halves(stored_light: &[u16; 4]) -> [f32; 3] {
    let float_from_half = |half: u16| -> f32 {
        let (is_negative, exponent, mantissa) = (half >> 15 == 1, half >> 10 & 31, (half & 1023) as f32);
        let magnitude = match exponent {
            0 => mantissa * 2f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exponent as i32 - 15),
        };
        if is_negative { -magnitude } else { magnitude }
    };
    [stored_light[0], stored_light[1], stored_light[2]].map(float_from_half)
}

/// A number of at least 0 as a half float (rounded; 65504 at most).
pub(crate) fn half_from_float(value: f32) -> u16 {
    const SMALLEST_NORMAL: f32 = 6.103515625e-5;
    if value < SMALLEST_NORMAL {
        return (value.max(0.0) * 16777216.0).round() as u16;
    }
    let rounded_bits = value.min(65504.0).to_bits() + 0x1000;
    (((rounded_bits >> 13) as i32 - (112 << 10)) as u32).min(0x7bff) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// One triangle of 9 points a side: whole blocks of 4 x 4 that copy one point, but for the seen points, which are
    /// computed themselves.
    fn grid(seen_points: &[u32]) -> Vec<[u32; 4]> {
        const CELLS: u32 = 8;
        let mut points = Vec::new();
        for row in 0..=CELLS {
            for column in 0..=(CELLS - row) {
                let marks = if seen_points.contains(&(points.len() as u32)) {
                    POINT_IS_SEEN
                } else if computed_place_of_block(CELLS, row, column) != (row, column) {
                    POINT_IS_COPY
                } else {
                    0
                };
                points.push([marks, 0, row | column << 16, CELLS]);
            }
        }
        points
    }

    #[test]
    fn a_list_names_every_point_once() {
        let points = grid(&[7, 20]);
        let needed_passes = vec![5u8; points.len()];
        // (5: reached, waiting for its neighbours; 7 and 3: in a list already)
        for start in [5u8, 7, 3] {
            for first_point in 0..points.len() as u32 {
                let list: Vec<u32> = (first_point..points.len() as u32).step_by(3).collect();
                let (mut states, mut unsaved_points) = (vec![0u8; points.len()], Vec::new());
                list.iter().for_each(|&point| states[point as usize] = start);
                let whole_blocks =
                    add_whole_blocks(list.clone(), &points, &needed_passes, &mut states, &mut unsaved_points);
                let distinct_points: HashSet<u32> = whole_blocks.iter().copied().collect();
                assert_eq!(
                    distinct_points.len(),
                    whole_blocks.len(),
                    "a point twice in {whole_blocks:?}"
                );
                assert!(list.iter().all(|point| distinct_points.contains(point)));
                // (the blocks are whole, and what is new is named as new)
                for &point in &list {
                    for_each_in_block(point, &points, |other_point| {
                        assert!(distinct_points.contains(&(other_point as u32)))
                    });
                }
                assert_eq!(
                    unsaved_points.iter().copied().collect::<HashSet<_>>(),
                    distinct_points
                        .iter()
                        .copied()
                        .filter(|point| !list.contains(point))
                        .collect()
                );
                assert!(
                    whole_blocks
                        .iter()
                        .all(|&point| states[point as usize] & STATE_LISTED != 0)
                );
            }
        }
    }
}
