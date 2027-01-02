//! Which parts of a marked triangle lie near another one: a wall that a brick touches is still clear beside the brick.
//! The parts are the cells of a grid over the triangle, a bit each.
use super::parallel::run_on_cores;
use super::{FaceMarks, Triangle, TriangleCorners, coincidence_distance, longest_edge};
use std::sync::Mutex;

/// A cell should be about so wide, in metres.
const CELL_WIDTH: f64 = 0.1;

/// A triangle has 4^fineness cells, 1 to 5; 0: none, all of it is marked.
pub(super) fn cell_fineness(triangle: &Triangle) -> u32 {
    let halvings = (longest_edge(triangle) as f64 / CELL_WIDTH).log2().ceil();
    (halvings.max(0.0) as u32).min(5)
}

/// The words that the bits of 4^fineness cells take.
fn cell_words_for(fineness: u32) -> usize {
    if fineness == 0 {
        0
    } else {
        (1usize << (2 * fineness)).div_ceil(32)
    }
}

impl FaceMarks {
    /// Marks these triangles (each with how fine its cells are), and lets `set_cells` (number in the list, fineness,
    /// bits) fill their cells, on all cores, straight into their place.
    pub(super) fn add_marked_triangles(
        &mut self,
        triangles_with_fineness: &[(u32, u32)],
        set_cells: impl Fn(usize, u32, &mut [u32]) + Sync,
    ) {
        const TRIANGLES_IN_PART: usize = 128;
        const IS_MARKED: u16 = 0x8000;
        let first_word = self.cell_bits.len();
        let mut word_count = first_word;
        for &(triangle_index, fineness) in triangles_with_fineness {
            self.rim_class_and_mark_of_triangle[triangle_index as usize] |= IS_MARKED;
            if fineness > 0 {
                self.cell_locations[triangle_index as usize] = (word_count as u32) << 3 | fineness;
                word_count += cell_words_for(fineness);
            }
        }
        self.cell_bits.resize(word_count, 0);
        let mut free_bits = &mut self.cell_bits[first_word..];
        let mut work_parts = Vec::new();
        for (part_index, triangles_of_part) in triangles_with_fineness.chunks(TRIANGLES_IN_PART).enumerate() {
            let part_word_count = triangles_of_part
                .iter()
                .map(|&(_, fineness)| cell_words_for(fineness))
                .sum();
            let (part_bits, bits_after) = free_bits.split_at_mut(part_word_count);
            free_bits = bits_after;
            work_parts.push((part_index * TRIANGLES_IN_PART, triangles_of_part, part_bits));
        }
        let part_count = work_parts.len();
        let work_parts = Mutex::new(work_parts.into_iter());
        let fill_parts = || {
            loop {
                let Some((first_part, triangles_of_part, mut part_bits)) = work_parts.lock().unwrap().next() else {
                    return;
                };
                for (triangle_in_part, &(_, fineness)) in triangles_of_part
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, fineness))| *fineness > 0)
                {
                    let (own_bits, bits_after) = part_bits.split_at_mut(cell_words_for(fineness));
                    part_bits = bits_after;
                    set_cells(first_part + triangle_in_part, fineness, own_bits);
                }
            }
        };
        run_on_cores(part_count, fill_parts);
    }
}

/// One way in which two triangles may be apart.
#[derive(Clone, Copy, Default)]
struct CandidateAxis {
    /// where the other triangle begins and ends along it, with a hair on both sides
    other_low: f64,
    other_high: f64,
    /// how far one goes along it with u, and with v
    change_per_u: f64,
    change_per_v: f64,
}

/// Sets the cells of `triangle` that come closer than a hair to `other_triangle`. (u, v: the barycentric coordinates of its
/// second and third corner; a cell is set if no axis has a gap)
pub(super) fn set_near_cells(
    triangle: &TriangleCorners,
    other_triangle: &TriangleCorners,
    fineness: u32,
    cell_bits: &mut [u32],
) {
    let cells_per_side = 1usize << fineness;
    let cell_width = 1.0 / cells_per_side as f64;
    // (a little wider: the shader's barycentrics are rounded)
    let cell_margin = 1e-3 / cells_per_side as f64 + 2e-6;
    let start_of = |cell_index: usize| cell_index as f64 * cell_width - cell_margin;
    let end_of = |cell_index: usize| (cell_index + 1) as f64 * cell_width + cell_margin;
    let (axes, axis_count) = find_candidate_axes(triangle, other_triangle);
    for row in 0..cells_per_side {
        let (row_start, row_end) = (start_of(row), end_of(row));
        // The cells `first..end` of this row are near. Each axis leaves a piece of every row, for its two sums only
        // grow or only fall along it, rounded or not.
        let (mut first_column, mut end_column) = (0, cells_per_side);
        while end_column > 0 && start_of(end_column - 1) + row_start > 1.0 {
            end_column -= 1;
        }
        for axis in &axes[..axis_count] {
            let (row_low, row_high) = if axis.change_per_v >= 0.0 {
                (axis.change_per_v * row_start, axis.change_per_v * row_end)
            } else {
                (axis.change_per_v * row_end, axis.change_per_v * row_start)
            };
            let grows_with_u = axis.change_per_u >= 0.0;
            let cell_low = |cell_index: usize| {
                axis.change_per_u
                    * if grows_with_u {
                        start_of(cell_index)
                    } else {
                        end_of(cell_index)
                    }
            };
            let cell_high = |cell_index: usize| {
                axis.change_per_u
                    * if grows_with_u {
                        end_of(cell_index)
                    } else {
                        start_of(cell_index)
                    }
            };
            let begins_before_other_ends = |cell_index: usize| !(cell_low(cell_index) + row_low > axis.other_high);
            let ends_after_other_begins = |cell_index: usize| !(cell_high(cell_index) + row_high < axis.other_low);
            // about where the row crosses the other triangle's ends; the exact place is then found with the test itself
            let cells_per_unit = 1.0 / (axis.change_per_u * cell_width);
            let guessed_cell_at_high = ((axis.other_high - row_low) * cells_per_unit) as usize;
            let guessed_cell_at_low = ((axis.other_low - row_high) * cells_per_unit) as usize;
            if grows_with_u {
                end_column = end_of_passing(first_column, end_column, guessed_cell_at_high, begins_before_other_ends);
                first_column = first_passing(first_column, end_column, guessed_cell_at_low, ends_after_other_begins);
            } else {
                first_column = first_passing(first_column, end_column, guessed_cell_at_high, begins_before_other_ends);
                end_column = end_of_passing(first_column, end_column, guessed_cell_at_low, ends_after_other_begins);
            }
            if first_column >= end_column {
                break;
            }
        }
        for column in first_column..end_column.max(first_column) {
            let cell_index = row << fineness | column;
            cell_bits[cell_index / 32] |= 1 << (cell_index % 32);
        }
    }
}

/// The axes, and how many there are: those of near-parallel edges are left out.
fn find_candidate_axes(triangle: &TriangleCorners, other_triangle: &TriangleCorners) -> ([CandidateAxis; 13], usize) {
    let largest_coordinates = triangle
        .iter()
        .chain(other_triangle)
        .map(|corner| corner.abs().max_element());
    let tolerance = coincidence_distance(largest_coordinates.fold(0.0, f64::max));
    let origin = triangle[0];
    let (edge_u, edge_v) = (triangle[1] - origin, triangle[2] - origin);
    let other_corners = other_triangle.map(|corner| corner - origin);
    let other_edges = [
        other_corners[1] - other_corners[0],
        other_corners[2] - other_corners[1],
        other_corners[0] - other_corners[2],
    ];
    let normal = edge_u.cross(edge_v);
    let other_normal = other_edges[0].cross(other_edges[1]);
    let directions = [
        normal,
        other_normal,
        normal.cross(edge_u),
        normal.cross(edge_v),
        other_normal.cross(other_edges[0]),
        other_normal.cross(other_edges[1]),
        other_normal.cross(other_edges[2]),
        edge_u.cross(other_edges[0]),
        edge_u.cross(other_edges[1]),
        edge_u.cross(other_edges[2]),
        edge_v.cross(other_edges[0]),
        edge_v.cross(other_edges[1]),
        edge_v.cross(other_edges[2]),
    ];
    let mut axes = [CandidateAxis::default(); 13];
    let mut axis_count = 0;
    for direction in directions {
        let length = direction.length();
        if length < 1e-18 {
            continue;
        }
        let unit_direction = direction / length;
        let [a, b, c] = other_corners.map(|corner| corner.dot(unit_direction));
        axes[axis_count] = CandidateAxis {
            other_low: a.min(b).min(c) - tolerance,
            other_high: a.max(b).max(c) + tolerance,
            change_per_u: edge_u.dot(unit_direction),
            change_per_v: edge_v.dot(unit_direction),
        };
        axis_count += 1;
    }
    (axes, axis_count)
}

/// The end of those of `first..end` that pass, where the first ones do; looked for from `guess` on.
fn end_of_passing(first_index: usize, end_index: usize, guessed_index: usize, passes: impl Fn(usize) -> bool) -> usize {
    let mut candidate_index = guessed_index.clamp(first_index, end_index);
    while candidate_index < end_index && passes(candidate_index) {
        candidate_index += 1;
    }
    while candidate_index > first_index && !passes(candidate_index - 1) {
        candidate_index -= 1;
    }
    candidate_index
}

/// The first of `first..end` that passes, where the last ones do; `end` if none.
fn first_passing(first_index: usize, end_index: usize, guessed_index: usize, passes: impl Fn(usize) -> bool) -> usize {
    let mut candidate_index = guessed_index.clamp(first_index, end_index);
    while candidate_index > first_index && passes(candidate_index - 1) {
        candidate_index -= 1;
    }
    while candidate_index < end_index && !passes(candidate_index) {
        candidate_index += 1;
    }
    candidate_index
}
