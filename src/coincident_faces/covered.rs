//! Faces that lie in one plane with another object's and are covered by them all over: the underside of a brick on the
//! slab. A ray that meets one meets the other at the same distance, so one is enough, and the covered one is left out.
use super::parallel::{compute_in_any_order, part_halvings_for, sort_on_cores};
use super::{
    FaceOwner, Triangle, TriangleCorners, TrianglePair, coincidence_distance, face_same_way, four_times_squared_area,
};
use glam::{DVec3, Vec3};

/// A face, and another object's that touches it and may replace it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TouchingNeighbour {
    face_index: u32,
    other_object: u32,
    other_triangle: u32,
}

/// A face and its neighbours' places in the list.
struct CoverCandidate {
    face_index: u32,
    area_measure: f32,
    neighbour_range: std::ops::Range<usize>,
}

/// Per triangle whether it is covered. From the smallest up; what covers a face stays.
pub(super) fn find_covered(triangles: &[Triangle], owners: &[FaceOwner], pairs: &[TrianglePair]) -> Vec<bool> {
    let mut neighbours: Vec<TouchingNeighbour> =
        compute_in_any_order(pairs.len(), 4096, |pair_index, _, found_neighbours| {
            let [one_index, other_index] = pairs[pair_index];
            let (owner, other_owner) = (owners[one_index as usize], owners[other_index as usize]);
            if owner.instance_index != other_owner.instance_index
                && owner.group_index != 0
                && owner.group_index == other_owner.group_index
            {
                found_neighbours.push(TouchingNeighbour {
                    face_index: one_index,
                    other_object: other_owner.instance_index,
                    other_triangle: other_index,
                });
                found_neighbours.push(TouchingNeighbour {
                    face_index: other_index,
                    other_object: owner.instance_index,
                    other_triangle: one_index,
                });
            }
        });
    let part_halvings = part_halvings_for(neighbours.len());
    sort_on_cores(&mut neighbours, part_halvings);
    let mut candidates: Vec<CoverCandidate> = Vec::new();
    for (neighbour_index, neighbour) in neighbours.iter().enumerate() {
        match candidates.last_mut() {
            Some(last_candidate) if last_candidate.face_index == neighbour.face_index => {
                last_candidate.neighbour_range.end = neighbour_index + 1
            }
            _ => candidates.push(CoverCandidate {
                face_index: neighbour.face_index,
                area_measure: four_times_squared_area(&triangles[neighbour.face_index as usize]),
                neighbour_range: neighbour_index..neighbour_index + 1,
            }),
        }
    }
    candidates.sort_unstable_by(|a, b| {
        a.area_measure
            .total_cmp(&b.area_measure)
            .then(b.face_index.cmp(&a.face_index))
    });
    let mut is_covered = vec![false; triangles.len()];
    let mut covers_another = vec![false; triangles.len()];
    for candidate in candidates {
        let face_index = candidate.face_index as usize;
        if covers_another[face_index] {
            continue;
        }
        let neighbours_of_face = &neighbours[candidate.neighbour_range];
        // the faces of one object on one side do not overlap each other: their shares add up
        let covering_faces = neighbours_of_face
            .chunk_by(|one_neighbour, other_neighbour| one_neighbour.other_object == other_neighbour.other_object)
            .find_map(|neighbours_of_object| {
                // (a later object's face that looks the same way does not take the place of this one: see `find_face_marks`)
                let is_later = neighbours_of_object[0].other_object > owners[face_index].instance_index;
                let may_cover = |other_index: usize| {
                    !is_covered[other_index]
                        && !(is_later && face_same_way(&triangles[face_index], &triangles[other_index]))
                };
                faces_that_cover(triangles, face_index, neighbours_of_object, may_cover)
            });
        if let Some(covering_faces) = covering_faces {
            is_covered[face_index] = true;
            for other_index in covering_faces {
                covers_another[other_index as usize] = true;
            }
        }
    }
    is_covered
}

/// Those of one object's faces that together cover all of `face`, if they do.
fn faces_that_cover(
    triangles: &[Triangle],
    face_index: usize,
    neighbours_of_object: &[TouchingNeighbour],
    may_cover: impl Fn(usize) -> bool,
) -> Option<Vec<u32>> {
    let to_double_precision = |triangle: &Triangle| triangle.map(|corner: Vec3| corner.as_dvec3());
    let corners = to_double_precision(&triangles[face_index]);
    let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
    let twice_area = normal.length();
    if twice_area < 1e-12 {
        return None;
    }
    let normal = normal / twice_area;
    let largest_coordinates = corners.iter().map(|corner| corner.abs().max_element());
    let tolerance = coincidence_distance(largest_coordinates.fold(0.0, f64::max));
    let outline_length =
        (corners[1] - corners[0]).length() + (corners[2] - corners[1]).length() + (corners[0] - corners[2]).length();
    // for the faces that look one way, and for those that look the other
    let mut covered_area_by_side = [0f64; 2];
    let mut covering_by_side: [Vec<u32>; 2] = [vec![], vec![]];
    for neighbour in neighbours_of_object {
        let other_corners = to_double_precision(&triangles[neighbour.other_triangle as usize]);
        let is_in_plane = |corner: &DVec3| (*corner - corners[0]).dot(normal).abs() <= tolerance;
        if !may_cover(neighbour.other_triangle as usize) || !other_corners.iter().all(is_in_plane) {
            continue;
        }
        let faces_same_direction = (other_corners[1] - other_corners[0])
            .cross(other_corners[2] - other_corners[0])
            .dot(normal)
            > 0.0;
        covered_area_by_side[faces_same_direction as usize] += twice_overlap_area(&corners, &other_corners, normal);
        covering_by_side[faces_same_direction as usize].push(neighbour.other_triangle);
    }
    // (a rim of a hair may be missing)
    let least_covered_area = twice_area - 2.0 * tolerance * outline_length;
    let side_index = (0..2).find(|&side_index| {
        covered_area_by_side[side_index] >= least_covered_area && covered_area_by_side[side_index] <= twice_area * 1.001
    })?;
    Some(std::mem::take(&mut covering_by_side[side_index]))
}

/// Twice the area that two triangles in one plane share (by Sutherland and Hodgman's clipping).
pub(super) fn twice_overlap_area(triangle: &TriangleCorners, other_triangle: &TriangleCorners, normal: DVec3) -> f64 {
    let winding_sign = (other_triangle[1] - other_triangle[0])
        .cross(other_triangle[2] - other_triangle[0])
        .dot(normal)
        .signum();
    let mut outline = triangle.to_vec();
    for corner_index in 0..3 {
        let (from, to) = (other_triangle[corner_index], other_triangle[(corner_index + 1) % 3]);
        let inward_direction = normal.cross(to - from) * winding_sign;
        let inward_distance = |place: DVec3| (place - from).dot(inward_direction);
        let mut clipped_outline = Vec::with_capacity(8);
        for outline_index in 0..outline.len() {
            let (start, end) = (outline[outline_index], outline[(outline_index + 1) % outline.len()]);
            let (start_distance, end_distance) = (inward_distance(start), inward_distance(end));
            if start_distance >= 0.0 {
                clipped_outline.push(start);
            }
            if (start_distance >= 0.0) != (end_distance >= 0.0) {
                clipped_outline.push(start + (end - start) * (start_distance / (start_distance - end_distance)));
            }
        }
        outline = clipped_outline;
        if outline.len() < 3 {
            return 0.0;
        }
    }
    (1..outline.len() - 1)
        .map(|corner_index| {
            (outline[corner_index] - outline[0])
                .cross(outline[corner_index + 1] - outline[0])
                .dot(normal)
        })
        .sum::<f64>()
        .abs()
}
