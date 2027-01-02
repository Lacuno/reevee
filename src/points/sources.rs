//! Points that no picture reads get no rays: they take over the light of a needed point near by, their source, so that
//! nothing dark bleeds into what is seen. The sources are looked for after every pass of the light, for the objects
//! that changed since the last time.
//!
//! A source lies on the same face (a triangle and a side) if any point there is needed, the closest in the grid; else
//! on the closest face that looks the same way. (Once it was simply the needed point before it in the object's list,
//! which may lie on a face round the corner: beside small glowing things thin bright lines crossed faces that were
//! dark.)
use super::pages::PagedList;
use super::*;
use std::sync::{Mutex, OnceLock};

const SEARCH_THREADS: usize = 12;
const NO_SOURCE: u32 = u32::MAX;

/// The meshes that are shown, and the points on them.
pub(crate) struct SourceSearch<'a> {
    pub(crate) point_layout: &'a PointLayout,
    pub(crate) point_records: &'a [[u32; 4]],
    pub(crate) positions: &'a [[f32; 3]],
    pub(crate) normals: &'a [[f32; 3]],
    pub(crate) indices: &'a [u32],
    pub(crate) mesh_records: &'a [MeshRecord],
    pub(crate) mesh_of_instance: &'a [usize],
    /// Up to which pass the light of each point is needed. A source is needed after `pass`.
    pub(crate) needed_passes: &'a [u8],
    pub(crate) pass_index: usize,
}

/// A face's middle and where it looks, in the object.
#[derive(Clone, Copy)]
struct FacePlacement {
    middle: Vec3,
    normal: Vec3,
}

impl FacePlacement {
    /// Which of the six ways (x, y, z and back) it looks most.
    fn main_direction(self) -> usize {
        let axis_shares = self.normal.abs();
        let axis = if axis_shares.x >= axis_shares.y && axis_shares.x >= axis_shares.z {
            0
        } else if axis_shares.y >= axis_shares.z {
            1
        } else {
            2
        };
        2 * axis + (self.normal[axis] < 0.0) as usize
    }
}

/// A face with a needed point, which others can take from.
#[derive(Clone, Copy)]
struct SourceFace {
    point_index: u32,
    placement: FacePlacement,
}

/// The same on the curve through the object's box.
#[derive(Clone, Copy)]
struct SourceFaceOnCurve {
    place_on_curve: u32,
    source_face: SourceFace,
}

/// The points from the first number up to the second, of a face without a needed one.
type FaceWithoutSource = (u32, u32);

struct FacesOfPiece {
    faces_without_source: PagedList<FaceWithoutSource>,
    source_faces: PagedList<SourceFace>,
}

impl FacesOfPiece {
    fn with_capacity(point_count: usize) -> FacesOfPiece {
        FacesOfPiece {
            faces_without_source: PagedList::new(point_count),
            source_faces: PagedList::new(point_count),
        }
    }
}

/// Part of one instance's points, and of the list of sources.
struct PointPiece<'s> {
    instance_index: usize,
    first_point: usize,
    source_of_point: &'s mut [u32],
}

/// The box round some faces, and a curve through it that keeps near things together (Morton's).
#[derive(Clone, Copy)]
struct SpaceFillingCurve {
    box_low: Vec3,
    box_size: Vec3,
}

impl SpaceFillingCurve {
    fn through_faces<'g>(source_faces: impl Iterator<Item = &'g SourceFace>) -> SpaceFillingCurve {
        let (box_low, box_high) = source_faces.fold((Vec3::MAX, Vec3::MIN), |(box_low, box_high), source_face| {
            (
                box_low.min(source_face.placement.middle),
                box_high.max(source_face.placement.middle),
            )
        });
        SpaceFillingCurve {
            box_low,
            box_size: (box_high - box_low).max(Vec3::splat(1e-6)),
        }
    }

    fn place_on_curve(self, position: Vec3) -> u32 {
        let cell_on_curve = ((position - self.box_low) / self.box_size).clamp(Vec3::ZERO, Vec3::ONE) * 1023.0;
        // the ten bits of each coordinate, with two places between them
        let spread_bits = |coordinate: f32| {
            (0..10).fold(0u32, |joined_bits, bit| {
                joined_bits | (coordinate as u32 >> bit & 1) << (3 * bit)
            })
        };
        spread_bits(cell_on_curve.x) | spread_bits(cell_on_curve.y) << 1 | spread_bits(cell_on_curve.z) << 2
    }
}

/// The givers of an object by the way they look, along the curve.
struct SourceFacesByDirection {
    curve: SpaceFillingCurve,
    faces_of_direction: [PagedList<SourceFaceOnCurve>; 6],
}

impl SourceFacesByDirection {
    fn sort_in(&mut self, source_faces: impl Iterator<Item = SourceFace>) {
        for source_face in source_faces {
            let place_on_curve = self.curve.place_on_curve(source_face.placement.middle);
            self.faces_of_direction[source_face.placement.main_direction()].push(SourceFaceOnCurve {
                place_on_curve,
                source_face,
            });
        }
        for faces_of_one_direction in &mut self.faces_of_direction {
            faces_of_one_direction.sort_unstable_by_key(|face_on_curve| {
                (face_on_curve.place_on_curve, face_on_curve.source_face.point_index)
            });
        }
    }

    /// A point of the closest giver that looks the same way, else one that does not look the opposite way, else any.
    fn closest_source_to(&self, placement: FacePlacement) -> u32 {
        let direction_index = placement.main_direction();
        let opposite_direction = direction_index ^ 1;
        let place_on_curve = self.curve.place_on_curve(placement.middle);
        self.closest_in_directions(&[direction_index], placement, place_on_curve)
            .or_else(|| {
                let other_directions: Vec<usize> = (0..6)
                    .filter(|&other_direction| other_direction != opposite_direction)
                    .collect();
                self.closest_in_directions(&other_directions, placement, place_on_curve)
            })
            .or_else(|| self.closest_in_directions(&[opposite_direction], placement, place_on_curve))
            .unwrap()
    }

    fn closest_in_directions(
        &self,
        direction_indices: &[usize],
        placement: FacePlacement,
        place_on_curve: u32,
    ) -> Option<u32> {
        const FACES_TO_EACH_SIDE: usize = 16;
        // (the squared distance, longer where it looks elsewhere)
        let weighted_distance = |source_face: &SourceFace| {
            source_face.placement.middle.distance_squared(placement.middle)
                * (1.0 + 8.0 * (1.0 - source_face.placement.normal.dot(placement.normal)).max(0.0))
        };
        direction_indices
            .iter()
            .flat_map(|&direction_index| {
                let faces_on_curve = &self.faces_of_direction[direction_index];
                let first_behind =
                    faces_on_curve.partition_point(|face_on_curve| face_on_curve.place_on_curve < place_on_curve);
                faces_on_curve[first_behind.saturating_sub(FACES_TO_EACH_SIDE)
                    ..(first_behind + FACES_TO_EACH_SIDE).min(faces_on_curve.len())]
                    .iter()
            })
            .map(|face_on_curve| {
                (
                    weighted_distance(&face_on_curve.source_face),
                    face_on_curve.source_face.point_index,
                )
            })
            .min_by(|one, other| one.0.total_cmp(&other.0).then(one.1.cmp(&other.1)))
            .map(|(_, point_index)| point_index)
    }
}

impl SourceSearch<'_> {
    /// Writes for every point of these instances (in rising order) its source into `source_of_point`, a list of all points:
    /// NO_SOURCE for those that are needed themselves, and where the object has none.
    pub(crate) fn find_sources(&self, instances: &[usize], source_of_point: &mut [u32]) {
        const POINTS_PER_PIECE: usize = 1 << 16;
        let mut whole_objects: Vec<PointPiece> = Vec::with_capacity(instances.len());
        let (mut sources_left, mut rest_begins_at) = (source_of_point, 0);
        for &instance_index in instances {
            let instance_points = self.point_layout.point_range_of_instance(instance_index);
            let (own_sources, sources_after) = sources_left
                .split_at_mut(instance_points.start - rest_begins_at)
                .1
                .split_at_mut(instance_points.len());
            whole_objects.push(PointPiece {
                instance_index,
                first_point: instance_points.start,
                source_of_point: own_sources,
            });
            (sources_left, rest_begins_at) = (sources_after, instance_points.end);
        }
        if number_from_environment("REEVEE_OLD_FILL", 0.0) > 0.0 {
            whole_objects
                .iter_mut()
                .for_each(|whole_object| self.use_point_before(whole_object));
            return;
        }
        let (large_objects, small_objects): (Vec<_>, Vec<_>) = whole_objects
            .into_iter()
            .partition(|whole_object| whole_object.source_of_point.len() > 8 * POINTS_PER_PIECE);
        self.find_for_small_objects(small_objects);
        self.find_for_large_objects(large_objects, POINTS_PER_PIECE);
    }

    fn is_needed(&self, point_index: usize) -> bool {
        self.needed_passes[point_index] as usize > self.pass_index
    }

    /// To compare: the older way, the needed point before it in the list.
    fn use_point_before(&self, whole_object: &mut PointPiece) {
        whole_object.source_of_point.fill(NO_SOURCE);
        let mut point_indices = whole_object.first_point..whole_object.first_point + whole_object.source_of_point.len();
        let Some(mut point_before) = point_indices.clone().find(|&point_index| self.is_needed(point_index)) else {
            return;
        };
        for source_point in whole_object.source_of_point.iter_mut() {
            let point_index = point_indices.next().unwrap();
            if self.is_needed(point_index) {
                point_before = point_index;
            } else {
                *source_point = point_before as u32;
            }
        }
    }

    /// Most objects: each on one core, whose lists serve them all, the largest first. (In pieces 209 middling ones took
    /// twice as long: the givers of one in pieces are sorted by a single core while the others wait)
    fn find_for_small_objects(&self, mut whole_objects: Vec<PointPiece>) {
        whole_objects.sort_by_key(|whole_object| std::cmp::Reverse(whole_object.source_of_point.len()));
        let largest_length = whole_objects
            .first()
            .map_or(0, |whole_object| whole_object.source_of_point.len());
        let remaining_objects = Mutex::new(whole_objects.into_iter());
        let search_objects = || {
            let mut faces_of_object = FacesOfPiece::with_capacity(largest_length);
            let mut faces_by_direction = SourceFacesByDirection {
                curve: SpaceFillingCurve {
                    box_low: Vec3::ZERO,
                    box_size: Vec3::ONE,
                },
                faces_of_direction: std::array::from_fn(|_| PagedList::new(largest_length)),
            };
            loop {
                let Some(mut whole_object) = remaining_objects.lock().unwrap().next() else {
                    break;
                };
                let mut point_indices =
                    whole_object.first_point..whole_object.first_point + whole_object.source_of_point.len();
                if !point_indices.any(|point_index| self.is_needed(point_index)) {
                    whole_object.source_of_point.fill(NO_SOURCE);
                    continue;
                }
                faces_of_object.faces_without_source.clear();
                faces_of_object.source_faces.clear();
                self.find_sources_on_own_faces(&mut whole_object, &mut faces_of_object);
                if faces_of_object.faces_without_source.is_empty() || faces_of_object.source_faces.is_empty() {
                    continue;
                }
                faces_by_direction.curve = SpaceFillingCurve::through_faces(faces_of_object.source_faces.iter());
                faces_by_direction
                    .faces_of_direction
                    .iter_mut()
                    .for_each(|faces_by_direction| faces_by_direction.clear());
                faces_by_direction.sort_in(faces_of_object.source_faces.iter().copied());
                self.use_sources_on_other_faces(
                    &mut whole_object,
                    &faces_of_object.faces_without_source,
                    &faces_by_direction,
                );
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..SEARCH_THREADS {
                scope.spawn(search_objects);
            }
        });
    }

    /// Large objects: in pieces, so that all cores have work; about a million points at a time, as the lists are larger
    /// than the points.
    fn find_for_large_objects(&self, whole_objects: Vec<PointPiece>, points_per_piece: usize) {
        const POINTS_AT_A_TIME: usize = 1 << 20;
        let mut whole_objects = whole_objects.into_iter().peekable();
        while whole_objects.peek().is_some() {
            let mut next_objects: Vec<PointPiece> = Vec::new();
            while next_objects
                .iter()
                .map(|whole_object| whole_object.source_of_point.len())
                .sum::<usize>()
                < POINTS_AT_A_TIME
            {
                let Some(whole_object) = whole_objects.next() else {
                    break;
                };
                next_objects.push(whole_object);
            }
            self.find_in_pieces(next_objects, points_per_piece);
        }
    }

    fn find_in_pieces(&self, whole_objects: Vec<PointPiece>, points_per_piece: usize) {
        let object_count = whole_objects.len();
        // (each with the number of its object in `whole_objects`)
        let mut pieces: Vec<(usize, PointPiece)> = Vec::new();
        for (object_index, whole_object) in whole_objects.into_iter().enumerate() {
            pieces.extend(
                self.cut_into_pieces(whole_object, points_per_piece)
                    .into_iter()
                    .map(|piece| (object_index, piece)),
            );
        }
        let thread_count = SEARCH_THREADS.min(pieces.len());
        let faces_of_pieces: Vec<Mutex<FacesOfPiece>> = pieces
            .iter()
            .map(|(_, piece)| Mutex::new(FacesOfPiece::with_capacity(piece.source_of_point.len())))
            .collect();
        let remaining_pieces = Mutex::new(pieces.iter_mut().zip(&faces_of_pieces));
        let search_own_faces = || {
            loop {
                let Some(((_, piece), faces_of_piece)) = remaining_pieces.lock().unwrap().next() else {
                    break;
                };
                self.find_sources_on_own_faces(piece, &mut faces_of_piece.lock().unwrap());
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..thread_count {
                scope.spawn(search_own_faces);
            }
        });
        drop(remaining_pieces);

        let faces_of_pieces: Vec<FacesOfPiece> = faces_of_pieces
            .into_iter()
            .map(|faces_of_piece| faces_of_piece.into_inner().unwrap())
            .collect();
        // per object: sorted by the first thread that needs them; none if it has no needed point
        let source_faces_of_objects: Vec<OnceLock<Option<SourceFacesByDirection>>> =
            (0..object_count).map(|_| OnceLock::new()).collect();
        let pieces_of_object: Vec<std::ops::Range<usize>> = (0..object_count)
            .map(|object_index| {
                pieces.partition_point(|(other_object, _)| *other_object < object_index)
                    ..pieces.partition_point(|(other_object, _)| *other_object <= object_index)
            })
            .collect();
        let sort_source_faces = |object_index: usize| {
            let all_source_faces = || {
                let faces_of_own_pieces = &faces_of_pieces[pieces_of_object[object_index].clone()];
                faces_of_own_pieces
                    .iter()
                    .flat_map(|faces_of_piece| faces_of_piece.source_faces.iter())
            };
            all_source_faces().next()?;
            let mut count_of_direction = [0; 6];
            all_source_faces().for_each(|source_face| count_of_direction[source_face.placement.main_direction()] += 1);
            let mut sorted_source_faces = SourceFacesByDirection {
                curve: SpaceFillingCurve::through_faces(all_source_faces()),
                faces_of_direction: count_of_direction.map(PagedList::new),
            };
            sorted_source_faces.sort_in(all_source_faces().copied());
            Some(sorted_source_faces)
        };
        let pieces_with_open_faces = pieces
            .iter_mut()
            .zip(&faces_of_pieces)
            .filter(|(_, faces_of_piece)| !faces_of_piece.faces_without_source.is_empty());
        let remaining_pieces = Mutex::new(pieces_with_open_faces);
        let use_other_faces = || {
            loop {
                let Some(((object_index, piece), faces_of_piece)) = remaining_pieces.lock().unwrap().next() else {
                    break;
                };
                if let Some(sorted_source_faces) =
                    source_faces_of_objects[*object_index].get_or_init(|| sort_source_faces(*object_index))
                {
                    self.use_sources_on_other_faces(piece, &faces_of_piece.faces_without_source, sorted_source_faces);
                }
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..thread_count {
                scope.spawn(use_other_faces);
            }
        });
    }

    /// Each piece begins where a face begins.
    fn cut_into_pieces<'s>(&self, whole_object: PointPiece<'s>, points_per_piece: usize) -> Vec<PointPiece<'s>> {
        let mut pieces = Vec::new();
        let (mut sources_left, mut first_point) = (whole_object.source_of_point, whole_object.first_point);
        while !sources_left.is_empty() {
            let mut piece_point_count = points_per_piece.min(sources_left.len());
            while piece_point_count < sources_left.len()
                && self.point_records[first_point + piece_point_count - 1][0] != u32::MAX
                && self.are_on_one_face(first_point + piece_point_count - 1, first_point + piece_point_count)
            {
                piece_point_count += 1;
            }
            let (sources, sources_after) = sources_left.split_at_mut(piece_point_count);
            pieces.push(PointPiece {
                instance_index: whole_object.instance_index,
                first_point,
                source_of_point: sources,
            });
            (sources_left, first_point) = (sources_after, first_point + piece_point_count);
        }
        pieces
    }

    /// The same triangle (or vertex) and side; `other_record` is a point of the same object.
    fn are_on_one_face(&self, point_index: usize, other_point: usize) -> bool {
        let (point_record, other_record) = (&self.point_records[point_index], &self.point_records[other_point]);
        other_record[0] != u32::MAX
            && other_record[1] == point_record[1]
            && (other_record[2] ^ point_record[2]) & POINT_IS_ON_BACK == 0
    }

    fn placement_of_face(&self, instance_index: usize, point_index: usize) -> FacePlacement {
        let mesh_record = &self.mesh_records[self.mesh_of_instance[instance_index]];
        let point_record = self.point_records[point_index];
        let side_sign = if point_record[2] & POINT_IS_ON_BACK != 0 {
            -1.0
        } else {
            1.0
        };
        let first_vertex = mesh_record.first_vertex as usize;
        if PlaceInGrid::of_point(&point_record).cells_per_edge == 0 {
            let vertex_index = first_vertex + point_record[1] as usize;
            return FacePlacement {
                middle: Vec3::from(self.positions[vertex_index]),
                normal: Vec3::from(self.normals[vertex_index]) * side_sign,
            };
        }
        let vertex_indices = &self.indices[mesh_record.first_index as usize + 3 * point_record[1] as usize..][..3];
        let [a, b, c] = [0, 1, 2]
            .map(|corner_index| Vec3::from(self.positions[first_vertex + vertex_indices[corner_index] as usize]));
        FacePlacement {
            middle: (a + b + c) / 3.0,
            normal: (b - a).cross(c - a).normalize_or_zero() * side_sign,
        }
    }

    /// Writes the sources that lie on the same face, and lists the faces that have none, and of the others the one of
    /// their needed points in the middle of the list.
    fn find_sources_on_own_faces(&self, piece: &mut PointPiece, faces_of_piece: &mut FacesOfPiece) {
        piece.source_of_point.fill(NO_SOURCE);
        let end_point = piece.first_point + piece.source_of_point.len();
        let mut needed_points: Vec<usize> = Vec::new();
        let mut face_start = piece.first_point;
        while face_start < end_point {
            if self.point_records[face_start][0] == u32::MAX {
                face_start += 1;
                continue;
            }
            let has_grid = PlaceInGrid::of_point(&self.point_records[face_start]).cells_per_edge != 0;
            let mut face_end = face_start + 1;
            while has_grid && face_end < end_point && self.are_on_one_face(face_start, face_end) {
                face_end += 1;
            }
            needed_points.clear();
            needed_points.extend((face_start..face_end).filter(|&point_index| self.is_needed(point_index)));
            if needed_points.is_empty() {
                faces_of_piece
                    .faces_without_source
                    .push((face_start as u32, face_end as u32));
            } else {
                faces_of_piece.source_faces.push(SourceFace {
                    point_index: needed_points[needed_points.len() / 2] as u32,
                    placement: self.placement_of_face(piece.instance_index, face_start),
                });
                if needed_points.len() < face_end - face_start {
                    for point_index in (face_start..face_end).filter(|&point_index| !self.is_needed(point_index)) {
                        let source_point = self
                            .closest_in_rings(point_index, face_start..face_end)
                            .unwrap_or_else(|| self.closest_in_list(point_index, &needed_points));
                        piece.source_of_point[point_index - piece.first_point] = source_point as u32;
                    }
                }
            }
            face_start = face_end;
        }
    }

    /// The closest needed point in the ring round it, else in the next one, and the next.
    fn closest_in_rings(&self, point_index: usize, face_points: std::ops::Range<usize>) -> Option<usize> {
        let place_in_grid = PlaceInGrid::of_point(&self.point_records[point_index]);
        let (row, column, cells_per_edge) = (
            place_in_grid.row as i32,
            place_in_grid.column as i32,
            place_in_grid.cells_per_edge as i32,
        );
        (1..4i32).find_map(|radius| {
            let square = (-radius..=radius)
                .flat_map(|row_step| (-radius..=radius).map(move |column_step| (row_step, column_step)));
            let ring = square.filter(|(row_step, column_step)| row_step.abs().max(column_step.abs()) == radius);
            let needed_in_ring = ring.filter_map(|(row_step, column_step)| {
                let (row, column) = (row + row_step, column + column_step);
                if row < 0 || column < 0 || row + column > cells_per_edge {
                    return None;
                }
                let other_point = face_points.start
                    + place_in_grid
                        .at_row_and_column((row as u32, column as u32))
                        .points_before() as usize;
                let can_be_source = other_point < face_points.end && self.is_needed(other_point);
                can_be_source.then_some((row_step * row_step + column_step * column_step, other_point))
            });
            needed_in_ring.min().map(|(_, other_point)| other_point)
        })
    }

    /// The needed point before it in the list or the one after it, whichever is closer in the grid.
    fn closest_in_list(&self, point_index: usize, needed_points: &[usize]) -> usize {
        let row_and_column = |point_index: usize| {
            let row_and_column = PlaceInGrid::of_point(&self.point_records[point_index]);
            (row_and_column.row as i32, row_and_column.column as i32)
        };
        let (row, column) = row_and_column(point_index);
        let squared_distance = |other_point: usize| {
            let (other_row, other_column) = row_and_column(other_point);
            (other_row - row).pow(2) + (other_column - column).pow(2)
        };
        let needed_index_after = needed_points.partition_point(|&other_point| other_point < point_index);
        [needed_index_after.wrapping_sub(1), needed_index_after]
            .iter()
            .filter_map(|&needed_index| needed_points.get(needed_index).copied())
            .min_by_key(|&other_point| squared_distance(other_point))
            .unwrap()
    }

    fn use_sources_on_other_faces(
        &self,
        piece: &mut PointPiece,
        faces_without: &[FaceWithoutSource],
        faces_by_direction: &SourceFacesByDirection,
    ) {
        for &(start_point, end_point) in faces_without {
            let source_point = faces_by_direction
                .closest_source_to(self.placement_of_face(piece.instance_index, start_point as usize));
            piece.source_of_point[start_point as usize - piece.first_point..end_point as usize - piece.first_point]
                .fill(source_point);
        }
    }
}
