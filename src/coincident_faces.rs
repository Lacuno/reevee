//! Which triangles can lie at the same distance as another one. The tree of the scene's geometry differs from process
//! to process, and with it which of two coincident triangles a ray reports; `find_closest` in the shaders settles that
//! with a second query. Here, once per shot, one triangle of every pair whose insides touch or cross is marked near the
//! other, so that a hit on any other triangle needs no query (the rule and why it is enough: above
//! `is_clear_of_coincident_faces` in the shaders). Marking too many costs time, never the picture.
mod cells;
mod covered;
mod parallel;
mod tree;
use cells::{cell_fineness, set_near_cells};
use covered::{find_covered, twice_overlap_area};
use glam::{DVec3, Vec3};
use parallel::{compute_in_any_order, compute_in_order, part_halvings_for, sort_on_cores, starts_of_runs};
use std::collections::BTreeMap;
use tree::TriangleTree;

/// In the world.
pub type Triangle = [Vec3; 3];
/// A triangle without its rim.
type TriangleCorners = [DVec3; 3];
/// Two triangles that touch each other.
type TrianglePair = [u32; 2];

const RIM_CLASS_SHIFT: u32 = 12;

/// An object that moves, with one mesh.
pub struct MovingObject {
    /// that mesh's triangles, in every place it has in the shot
    pub triangles_of_place: Vec<Vec<Triangle>>,
    /// only turned and shifted: its own faces keep their places to each other
    pub is_rigid: bool,
}

/// A mover's number, and that of its place.
type MoverPlace = (usize, usize);

#[derive(Clone, Copy)]
pub struct FaceOwner {
    pub instance_index: u32,
    /// inside which a covered face may be left out: solid faces that the same kinds of ray meet; 0: never
    pub group_index: u32,
}

#[derive(Clone, Copy)]
pub struct CoincidentFaceSearch<'a> {
    /// of what stands still, always in the same order
    pub triangles: &'a [Triangle],
    /// per triangle
    pub owners: &'a [FaceOwner],
    pub leaves_out_covered: bool,
    pub movers: &'a [MovingObject],
    /// which places of two movers are ever in the picture at the same time
    pub places_seen_together: &'a [[MoverPlace; 2]],
}

/// The lists go on behind the still triangles with the movers', one mover after the other.
pub struct FaceMarks {
    /// per triangle: the class of its rim (bits 12-14) and whether it is marked (bit 15)
    pub rim_class_and_mark_of_triangle: Vec<u16>,
    /// per triangle: where its cells begin in `cell_bits` << 3 | how fine they are; 0: all of it counts
    pub cell_locations: Vec<u32>,
    pub cell_bits: Vec<u32>,
    /// per triangle: another object's faces in the same plane cover all of it, so no ray needs it
    pub is_covered: Vec<bool>,
    pub pair_count: usize,
    /// of what stands still
    pub marked_count: usize,
}

/// A place where a mover touches something. Sorted by the triangle that is marked.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MoverTouch {
    /// the mover's triangle, as a place in the lists of `FaceMarks`
    marked_triangle: u32,
    /// where the mover is then
    place_index: u32,
    /// the other one: the number of its tree among the movers' places, or STANDS_STILL
    other_tree: u32,
    other_triangle: u32,
}
const STILL_GEOMETRY_TREE: u32 = u32::MAX;

pub fn find_face_marks(search: CoincidentFaceSearch) -> FaceMarks {
    let CoincidentFaceSearch {
        triangles,
        owners,
        movers,
        ..
    } = search;
    let started_at = std::time::Instant::now();
    let print_step_time = |step: &str| {
        if std::env::var("REEVEE_TIE_TIME").is_ok() {
            eprintln!("  tie: {step} after {:.0} ms", started_at.elapsed().as_secs_f64() * 1e3)
        }
    };
    let rim_classes = compute_in_order(triangles.len(), 0, |triangle_index| {
        rim_class_of(&triangles[triangle_index])
    });
    let mut still_tree = TriangleTree::new(triangles, rim_classes);
    print_step_time("tree");
    let pairs = still_tree.touching_pairs();
    if movers.is_empty() {
        still_tree.free_search_memory();
    }
    print_step_time("pairs");
    if std::env::var("REEVEE_TIE_LIST").is_ok() {
        print_largest_common_faces(triangles, owners, &pairs);
    }
    let is_covered = if search.leaves_out_covered {
        find_covered(triangles, owners, &pairs)
    } else {
        vec![false; triangles.len()]
    };
    print_step_time("covered");
    let mut face_marks = FaceMarks {
        rim_class_and_mark_of_triangle: still_tree
            .rim_classes()
            .iter()
            .map(|&class| class << RIM_CLASS_SHIFT)
            .collect(),
        cell_locations: vec![0; triangles.len()],
        cell_bits: vec![0],
        pair_count: pairs.len(),
        marked_count: 0,
        is_covered,
    };
    let marked_pairs = choose_marked_triangles(triangles, owners, pairs, &face_marks.is_covered);
    print_step_time("runs");
    face_marks.mark_still_triangles(triangles, marked_pairs, &still_tree);
    print_step_time("cells");
    if !movers.is_empty() {
        face_marks.mark_movers(search, &still_tree, print_step_time);
        print_step_time("movers' cells");
    }
    face_marks
}

/// Charges every pair to one of its triangles, which is then marked, and only where it is near the other. Out: (the one
/// that is marked, the other), sorted.
fn choose_marked_triangles(
    triangles: &[Triangle],
    owners: &[FaceOwner],
    pairs: Vec<TrianglePair>,
    is_covered: &[bool],
) -> Vec<TrianglePair> {
    let mut marked_pairs = compute_in_any_order(pairs.len(), 4096, |pair_index, _, marked_pairs| {
        let [one_index, other_index] = pairs[pair_index];
        let (triangle, other_triangle) = (&triangles[one_index as usize], &triangles[other_index as usize]);
        if is_covered[one_index as usize] || is_covered[other_index as usize] {
            return;
        }
        // Two faces in one plane that look the same way: the later object's gives way, as in the raster, whose first
        // one drawn stays. Otherwise a sunlit floor could be one thing for the camera and another for the light on the
        // walls.
        let are_of_two_objects =
            owners[one_index as usize].instance_index != owners[other_index as usize].instance_index;
        if are_of_two_objects && face_same_way(triangle, other_triangle) {
            marked_pairs.push([one_index.max(other_index), one_index.min(other_index)]);
            return;
        }
        let (area_measure, other_area_measure) = (
            four_times_squared_area(triangle),
            four_times_squared_area(other_triangle),
        );
        let is_smaller =
            area_measure < other_area_measure || (area_measure == other_area_measure && one_index > other_index);
        marked_pairs.push(if is_smaller {
            [one_index, other_index]
        } else {
            [other_index, one_index]
        });
    });
    drop(pairs);
    let halvings = part_halvings_for(marked_pairs.len());
    sort_on_cores(&mut marked_pairs, halvings);
    marked_pairs
}

impl FaceMarks {
    fn mark_still_triangles(
        &mut self,
        triangles: &[Triangle],
        marked_pairs: Vec<TrianglePair>,
        still_tree: &TriangleTree,
    ) {
        let run_starts = starts_of_runs(&marked_pairs, |pair| pair[0]);
        self.marked_count = run_starts.len() - 1;
        let marked_triangles = compute_in_order(self.marked_count, (0u32, 0u32), |run_index| {
            let triangle_index = marked_pairs[run_starts[run_index]][0];
            (triangle_index, cell_fineness(&triangles[triangle_index as usize]))
        });
        self.add_marked_triangles(&marked_triangles, |run_index, fineness, cell_bits| {
            let pairs_of_triangle = &marked_pairs[run_starts[run_index]..run_starts[run_index + 1]];
            let triangle = triangles[pairs_of_triangle[0][0] as usize].map(|corner| corner.as_dvec3());
            for &[_, other_index] in pairs_of_triangle {
                set_near_cells(
                    &triangle,
                    &still_tree.inner_triangle_of(other_index),
                    fineness,
                    cell_bits,
                );
            }
        });
    }

    /// The pairs of the moving objects with what stands still are charged to them, whatever the size, and so are their
    /// pairs with each other; over all their places in the shot, so that the marks never change.
    fn mark_movers(&mut self, search: CoincidentFaceSearch, still_tree: &TriangleTree, print_step_time: impl Fn(&str)) {
        let movers = search.movers;
        let first_triangle_of_mover = self.add_rims_of_movers(movers);
        let mover_places: Vec<MoverPlace> = movers
            .iter()
            .enumerate()
            .flat_map(|(mover_index, mover)| {
                (0..mover.triangles_of_place.len()).map(move |place_index| (mover_index, place_index))
            })
            .collect();
        let mut tree_of_place = compute_in_any_order(mover_places.len(), 1, |mover_place_index, _, tree_of_place| {
            let (mover_index, place_index) = mover_places[mover_place_index];
            let triangles = &movers[mover_index].triangles_of_place[place_index];
            let marks_of_mover =
                &self.rim_class_and_mark_of_triangle[first_triangle_of_mover[mover_index]..][..triangles.len()];
            let rim_classes = marks_of_mover.iter().map(|mark| mark >> RIM_CLASS_SHIFT).collect();
            tree_of_place.push((mover_place_index, TriangleTree::new(triangles, rim_classes)));
        });
        tree_of_place.sort_unstable_by_key(|(mover_place_index, _)| *mover_place_index);
        let tree_of_place: Vec<TriangleTree> = tree_of_place.into_iter().map(|(_, tree)| tree).collect();
        let mover_places = MoverPlaces {
            movers,
            mover_places,
            tree_of_place,
            first_triangle_of_mover,
        };
        let touches = mover_places.find_touches(still_tree, &self.is_covered, search.places_seen_together);
        print_step_time("movers' pairs");
        if std::env::var("REEVEE_TIE_LIST").is_ok() {
            mover_places.print_common_faces(still_tree, search);
        }
        let run_starts = starts_of_runs(&touches, |touch| touch.marked_triangle);
        let marked_triangles = compute_in_order(run_starts.len() - 1, (0u32, 0u32), |run_index| {
            let marked_index = touches[run_starts[run_index]].marked_triangle;
            let (mover_index, triangle_index) = mover_places.mover_and_triangle(marked_index);
            (
                marked_index,
                cell_fineness(&movers[mover_index].triangles_of_place[0][triangle_index]),
            )
        });
        self.add_marked_triangles(&marked_triangles, |run_index, fineness, cell_bits| {
            let touches_of_triangle = &touches[run_starts[run_index]..run_starts[run_index + 1]];
            let (mover_index, triangle_index) = mover_places.mover_and_triangle(touches_of_triangle[0].marked_triangle);
            for touch in touches_of_triangle {
                let other_corners = if touch.other_tree == STILL_GEOMETRY_TREE {
                    still_tree.inner_triangle_of(touch.other_triangle)
                } else {
                    mover_places.tree_of_place[touch.other_tree as usize].inner_triangle_of(touch.other_triangle)
                };
                let triangles = &movers[mover_index].triangles_of_place[touch.place_index as usize];
                let triangle = triangles[triangle_index].map(|corner| corner.as_dvec3());
                set_near_cells(&triangle, &other_corners, fineness, cell_bits);
            }
        });
    }

    /// Out: where each mover's triangles begin in the lists. A mover's triangle gets the widest rim it needs in any
    /// place.
    fn add_rims_of_movers(&mut self, movers: &[MovingObject]) -> Vec<usize> {
        let mut first_triangle_of_mover = Vec::new();
        for mover in movers {
            first_triangle_of_mover.push(self.rim_class_and_mark_of_triangle.len());
            let widest_rim_class = |triangle_index: usize| {
                let triangles_in_places = mover.triangles_of_place.iter();
                triangles_in_places
                    .map(|triangles| rim_class_of(&triangles[triangle_index]))
                    .min()
                    .unwrap()
            };
            let triangle_count = mover.triangles_of_place[0].len();
            self.rim_class_and_mark_of_triangle
                .extend((0..triangle_count).map(|triangle_index| widest_rim_class(triangle_index) << RIM_CLASS_SHIFT));
            self.cell_locations.resize(self.rim_class_and_mark_of_triangle.len(), 0);
        }
        first_triangle_of_mover
    }
}

/// Every place of every mover, with a tree each.
struct MoverPlaces<'a> {
    movers: &'a [MovingObject],
    mover_places: Vec<MoverPlace>,
    tree_of_place: Vec<TriangleTree<'a>>,
    /// where each mover's triangles begin in the lists of `FaceMarks`
    first_triangle_of_mover: Vec<usize>,
}

impl MoverPlaces<'_> {
    fn tree_index_of(&self, place: MoverPlace) -> usize {
        self.mover_places.binary_search(&place).unwrap()
    }

    fn mover_and_triangle(&self, marked_index: u32) -> (usize, usize) {
        let marked_index = marked_index as usize;
        let mover_index = self
            .first_triangle_of_mover
            .partition_point(|&first_triangle| first_triangle <= marked_index)
            - 1;
        (mover_index, marked_index - self.first_triangle_of_mover[mover_index])
    }

    fn find_touches(
        &self,
        still_tree: &TriangleTree,
        is_covered: &[bool],
        places_seen_together: &[[MoverPlace; 2]],
    ) -> Vec<MoverTouch> {
        let new_touch =
            |(mover_index, place_index): MoverPlace, triangle_index: u32, other_tree: u32, other_index: u32| {
                MoverTouch {
                    marked_triangle: self.first_triangle_of_mover[mover_index] as u32 + triangle_index,
                    place_index: place_index as u32,
                    other_tree,
                    other_triangle: other_index,
                }
            };
        let mut touches = compute_in_any_order(self.mover_places.len(), 1, |mover_place_index, _, touches| {
            let (mover_index, place_index) = self.mover_places[mover_place_index];
            let tree = &self.tree_of_place[mover_place_index];
            for [triangle_index, other_index] in still_tree.touching_pairs_with(tree) {
                if !is_covered[other_index as usize] {
                    touches.push(new_touch(
                        (mover_index, place_index),
                        triangle_index,
                        STILL_GEOMETRY_TREE,
                        other_index,
                    ));
                }
            }
            if place_index == 0 || !self.movers[mover_index].is_rigid {
                // (the higher of the two carries the mark)
                for [one_index, other_index] in tree.touching_pairs() {
                    touches.push(new_touch(
                        (mover_index, place_index),
                        one_index.max(other_index),
                        mover_place_index as u32,
                        one_index.min(other_index),
                    ));
                }
            }
        });
        touches.extend(compute_in_any_order(
            places_seen_together.len(),
            16,
            |pair_index, _, touches| {
                let [earlier, later] = places_seen_together[pair_index];
                let (earlier_tree, later_tree) = (self.tree_index_of(earlier), self.tree_index_of(later));
                for [triangle_index, other_index] in
                    self.tree_of_place[earlier_tree].touching_pairs_with(&self.tree_of_place[later_tree])
                {
                    touches.push(new_touch(later, triangle_index, earlier_tree as u32, other_index));
                }
            },
        ));
        let halvings = part_halvings_for(touches.len());
        sort_on_cores(&mut touches, halvings);
        touches
    }

    /// For tests (REEVEE_TIE_LIST).
    fn print_common_faces(&self, still_tree: &TriangleTree, search: CoincidentFaceSearch) {
        let mut common_area_by_objects: BTreeMap<(usize, u32), f64> = Default::default();
        for (mover_index, mover) in self.movers.iter().enumerate() {
            let place_index = mover.triangles_of_place.len() / 2;
            for [triangle_index, other_index] in
                still_tree.touching_pairs_with(&self.tree_of_place[self.tree_index_of((mover_index, place_index))])
            {
                let triangle = &mover.triangles_of_place[place_index][triangle_index as usize];
                let other_triangle = &search.triangles[other_index as usize];
                if face_same_way(triangle, other_triangle) {
                    let object_index = search.owners[other_index as usize].instance_index;
                    *common_area_by_objects.entry((mover_index, object_index)).or_default() +=
                        common_area_m2(triangle, other_triangle);
                }
            }
        }
        for ((mover, object_index), area_m2) in common_area_by_objects.iter().filter(|(_, area_m2)| **area_m2 > 1e-3) {
            eprintln!("  same place, same way: {area_m2:.3} m2, mover {mover} and object #{object_index}");
        }
    }
}

/// For tests (REEVEE_TIE_LIST).
fn print_largest_common_faces(triangles: &[Triangle], owners: &[FaceOwner], pairs: &[TrianglePair]) {
    let mut common_area_by_objects: BTreeMap<(u32, u32), f64> = Default::default();
    for &[one_index, other_index] in pairs {
        let (one_index, other_index) = (one_index.min(other_index) as usize, one_index.max(other_index) as usize);
        let objects = (owners[one_index].instance_index, owners[other_index].instance_index);
        if objects.0 != objects.1 && face_same_way(&triangles[one_index], &triangles[other_index]) {
            *common_area_by_objects.entry(objects).or_default() +=
                common_area_m2(&triangles[one_index], &triangles[other_index]);
        }
    }
    let mut common_area_by_objects: Vec<_> = common_area_by_objects.into_iter().collect();
    common_area_by_objects.sort_by(|a, b| b.1.total_cmp(&a.1));
    for ((one_index, other_index), area_m2) in common_area_by_objects.iter().take(12) {
        eprintln!("  same place, same way: {area_m2:.3} m2, objects #{one_index} and #{other_index}");
    }
}

/// In one plane.
fn common_area_m2(triangle: &Triangle, other_corners: &Triangle) -> f64 {
    let [triangle, other_corners] = [triangle, other_corners].map(|triangle| triangle.map(|corner| corner.as_dvec3()));
    let normal = (triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]).normalize();
    twice_overlap_area(&triangle, &other_corners, normal) / 2.0
}

fn face_same_way(first_triangle: &Triangle, second_triangle: &Triangle) -> bool {
    let normal_of = |[a, b, c]: &Triangle| (b - a).cross(c - a).as_dvec3().normalize_or_zero();
    normal_of(first_triangle).dot(normal_of(second_triangle)) > 0.9999
}

/// Four times the square of its area: to compare sizes.
fn four_times_squared_area([a, b, c]: &Triangle) -> f32 {
    (b - a).cross(c - a).length_squared()
}

fn longest_edge([a, b, c]: &Triangle) -> f32 {
    (b - a).length().max((c - b).length()).max((a - c).length())
}

/// How far apart two faces may be and still be taken for each other, for coordinates up to `largest_coordinate`: a dozen roundings
/// of a 32 bit coordinate, like the breadth `tiebreak` looks at.
fn coincidence_distance(largest_coordinate: f64) -> f64 {
    5e-6 + 1.5e-6 * largest_coordinate
}

/// The rim of a triangle, in barycentric units: hits there are always checked, so only the inside counts here. Its
/// width is a few hairs of the shortest height, so that neighbours along an edge do not touch with their insides, as a
/// class 0..=6. The shader reads the class from bits 12-14 of the material slot (`is_clear_of_coincident_faces`).
fn rim_class_of(triangle: &Triangle) -> u16 {
    let corners @ [a, b, c] = triangle.map(|corner| corner.as_dvec3());
    let longest_edge = (b - a).length().max((c - b).length()).max((a - c).length());
    let shortest_height = (b - a).cross(c - a).length() / longest_edge.max(1e-12);
    let largest_coordinates = corners.iter().map(|corner| corner.abs().max_element());
    let coincidence_distance = coincidence_distance(largest_coordinates.fold(0.0, f64::max));
    (0..=6u16)
        .rev()
        .find(|&rim_class| shortest_height * rim_width(rim_class) >= 4.0 * coincidence_distance)
        .unwrap_or(0)
}

/// 2^-(6 + 2 x class)
fn rim_width(rim_class: u16) -> f64 {
    1.0 / (64u64 << (2 * rim_class)) as f64
}

fn inner_triangle(triangle: &Triangle, rim_class: u16) -> TriangleCorners {
    let [a, b, c] = triangle.map(|corner| corner.as_dvec3());
    let rim_width = rim_width(rim_class);
    let move_inward =
        |corner: DVec3, one: DVec3, other: DVec3| corner * (1.0 - 2.0 * rim_width) + (one + other) * rim_width;
    [move_inward(a, b, c), move_inward(b, c, a), move_inward(c, a, b)]
}
