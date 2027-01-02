//! The insides of triangles in a tree of boxes, to find those that touch each other.
use super::parallel::{compute_in_any_order, compute_in_order, part_halvings_for, sort_on_cores};
use super::{Triangle, TriangleCorners, TrianglePair, coincidence_distance, inner_triangle};
use glam::Vec3;

const MOST_TRIANGLES_IN_LEAF: usize = 8;

#[derive(Clone, Copy)]
struct Box3 {
    low: Vec3,
    high: Vec3,
}

impl Box3 {
    const EMPTY: Box3 = Box3 {
        low: Vec3::INFINITY,
        high: Vec3::NEG_INFINITY,
    };
    const ZERO: Box3 = Box3 {
        low: Vec3::ZERO,
        high: Vec3::ZERO,
    };

    fn joined_with(self, other: &Box3) -> Box3 {
        Box3 {
            low: self.low.min(other.low),
            high: self.high.max(other.high),
        }
    }

    fn is_apart_from(&self, other: &Box3) -> bool {
        self.low.cmpgt(other.high).any() || self.high.cmplt(other.low).any()
    }
}

/// Over the places `first..end` of the tree's order. The left child follows its parent in the list of nodes.
#[derive(Clone)]
struct TreeNode {
    bounds: Box3,
    first_place: u32,
    end_place: u32,
    /// 0: a leaf
    right_child: u32,
}

/// (The insides are worked out where they are asked for, not kept: 72 bytes a triangle)
pub(super) struct TriangleTree<'a> {
    triangles: &'a [Triangle],
    rim_classes: Vec<u16>,
    /// of the triangles' insides, in the tree's order, with more than half the tolerance on every side
    boxes: Vec<Box3>,
    /// which triangle is at each place
    triangle_at_place: Vec<u32>,
    nodes: Vec<TreeNode>,
}

impl<'a> TriangleTree<'a> {
    pub(super) fn new(triangles: &'a [Triangle], rim_classes: Vec<u16>) -> TriangleTree<'a> {
        let triangle_count = triangles.len();
        let box_of = |triangle_index: usize| {
            let [a, b, c] = inner_triangle(&triangles[triangle_index], rim_classes[triangle_index]);
            let (low, high) = (a.min(b).min(c), a.max(b).max(c));
            let margin = 1.5 * coincidence_distance(low.abs().max(high.abs()).max_element());
            Box3 {
                low: (low - margin).as_vec3(),
                high: (high + margin).as_vec3(),
            }
        };
        let triangle_at_place = order_along_curve(compute_in_order(triangle_count, Box3::ZERO, box_of));
        // (the boxes are made again in the new order: cheaper than room for both)
        let boxes = compute_in_order(triangle_count, Box3::ZERO, |index_in_order| {
            box_of(triangle_at_place[index_in_order] as usize)
        });
        let empty_node = TreeNode {
            bounds: Box3::ZERO,
            first_place: 0,
            end_place: 0,
            right_child: 0,
        };
        let mut nodes = vec![
            empty_node;
            if triangle_count == 0 {
                0
            } else {
                node_counts_for(triangle_count).0
            }
        ];
        if triangle_count > 0 {
            build_nodes(
                &mut nodes,
                0,
                &boxes,
                0..triangle_count,
                part_halvings_for(triangle_count),
            );
        }
        TriangleTree {
            triangles,
            rim_classes,
            boxes,
            triangle_at_place,
            nodes,
        }
    }

    /// Frees what only the search needs; `inside` still works.
    pub(super) fn free_search_memory(&mut self) {
        (self.boxes, self.nodes, self.triangle_at_place) = Default::default();
    }

    pub(super) fn rim_classes(&self) -> &[u16] {
        &self.rim_classes
    }

    pub(super) fn inner_triangle_of(&self, triangle_index: u32) -> TriangleCorners {
        inner_triangle(
            &self.triangles[triangle_index as usize],
            self.rim_classes[triangle_index as usize],
        )
    }

    /// Every touching pair in this tree, once.
    pub(super) fn touching_pairs(&self) -> Vec<TrianglePair> {
        self.find_touching_pairs(self, true)
    }

    /// The touching pairs (one of the other tree's triangles, one of this one's).
    pub(super) fn touching_pairs_with(&self, other: &TriangleTree) -> Vec<TrianglePair> {
        match (self.nodes.first(), other.nodes.first()) {
            (Some(own_node), Some(other_node)) if !own_node.bounds.is_apart_from(&other_node.bounds) => {
                self.find_touching_pairs(other, false)
            }
            _ => Vec::new(),
        }
    }

    /// One way down this tree for all the triangles of a leaf of the other. `is_same_tree`: the other is this tree, and
    /// every pair comes once.
    fn find_touching_pairs(&self, other: &TriangleTree, is_same_tree: bool) -> Vec<TrianglePair> {
        compute_in_any_order(other.nodes.len(), 256, |node_index_in_other, stack, pairs| {
            let leaf = &other.nodes[node_index_in_other];
            if leaf.right_child != 0 {
                return;
            }
            stack.push(0);
            while let Some(node_index) = stack.pop() {
                let node = &self.nodes[node_index];
                if (is_same_tree && node.end_place <= leaf.first_place + 1) || node.bounds.is_apart_from(&leaf.bounds) {
                    continue;
                }
                if node.right_child != 0 {
                    stack.push(node.right_child as usize);
                    stack.push(node_index + 1);
                    continue;
                }
                for index_in_order in leaf.first_place as usize..leaf.end_place as usize {
                    self.add_pairs_in_leaf(node, other, index_in_order, is_same_tree, pairs);
                }
            }
        })
    }

    fn add_pairs_in_leaf(
        &self,
        leaf: &TreeNode,
        other: &TriangleTree,
        index_in_order: usize,
        is_same_tree: bool,
        pairs: &mut Vec<TrianglePair>,
    ) {
        let triangle_box = &other.boxes[index_in_order];
        if leaf.bounds.is_apart_from(triangle_box) {
            return;
        }
        let triangle_index = other.triangle_at_place[index_in_order];
        let mut inner_triangle = None;
        let first_in_leaf = leaf.first_place as usize;
        for own_place in if is_same_tree {
            first_in_leaf.max(index_in_order + 1)
        } else {
            first_in_leaf
        }..leaf.end_place as usize
        {
            if self.boxes[own_place].is_apart_from(triangle_box) {
                continue;
            }
            let own_triangle_index = self.triangle_at_place[own_place];
            let inner_triangle = inner_triangle.get_or_insert_with(|| other.inner_triangle_of(triangle_index));
            if do_touch(inner_triangle, &self.inner_triangle_of(own_triangle_index)) {
                pairs.push([triangle_index, own_triangle_index]);
            }
        }
    }
}

/// Sorted along a curve that keeps near things together (Morton's).
fn order_along_curve(boxes: Vec<Box3>) -> Vec<u32> {
    const LARGEST_21_BIT_NUMBER: f32 = 2097151.0; // (21 bits a coordinate)
    let box_around_all = boxes.iter().fold(Box3::EMPTY, Box3::joined_with);
    let size_of_all = (box_around_all.high - box_around_all.low).max(Vec3::splat(1e-6));
    // the bits of a coordinate, with two places between them
    let spread_bits = |coordinate: f32| -> u64 {
        let spreading_steps = [
            (32, 0x1f00000000ffffu64),
            (16, 0x1f0000ff0000ff),
            (8, 0x100f00f00f00f00f),
            (4, 0x10c30c30c30c30c3),
            (2, 0x1249249249249249),
        ];
        let bits = (coordinate.clamp(0.0, 1.0) * LARGEST_21_BIT_NUMBER) as u64;
        spreading_steps
            .iter()
            .fold(bits, |bits, (shift, mask)| (bits | bits << shift) & mask)
    };
    let mut places_on_curve: Vec<(u64, u32)> = compute_in_order(boxes.len(), (0, 0), |triangle_index| {
        let middle = (boxes[triangle_index].low + boxes[triangle_index].high) * 0.5;
        let position_in_all = (middle - box_around_all.low) / size_of_all;
        let place_on_curve =
            spread_bits(position_in_all.x) << 2 | spread_bits(position_in_all.y) << 1 | spread_bits(position_in_all.z);
        (place_on_curve, triangle_index as u32)
    });
    drop(boxes); // (before the sorting, which needs room of its own)
    let halvings = part_halvings_for(places_on_curve.len());
    sort_on_cores(&mut places_on_curve, halvings);
    places_on_curve
        .iter()
        .map(|&(_, triangle_index)| triangle_index)
        .collect()
}

/// How many nodes a tree over `count` triangles has, and one over `count` + 1.
fn node_counts_for(leaf_count: usize) -> (usize, usize) {
    if leaf_count < MOST_TRIANGLES_IN_LEAF {
        return (1, 1);
    }
    let (nodes_over_half, nodes_over_half_and_one) = node_counts_for(leaf_count / 2);
    let nodes_over_odd = 1 + nodes_over_half + nodes_over_half_and_one;
    if leaf_count % 2 == 1 {
        (nodes_over_odd, 1 + 2 * nodes_over_half_and_one)
    } else if leaf_count == MOST_TRIANGLES_IN_LEAF {
        (1, nodes_over_odd)
    } else {
        (1 + 2 * nodes_over_half, nodes_over_odd)
    }
}

/// The nodes over these places, into `nodes`, the first of which is number `own_index`.
fn build_nodes(
    nodes: &mut [TreeNode],
    own_index: usize,
    boxes: &[Box3],
    index_range: std::ops::Range<usize>,
    part_halvings: u32,
) {
    let (own_node, nodes_below) = nodes.split_first_mut().unwrap();
    let (first_in_node, end_in_node) = (index_range.start as u32, index_range.end as u32);
    if index_range.len() <= MOST_TRIANGLES_IN_LEAF {
        let bounds = boxes[index_range].iter().fold(Box3::EMPTY, Box3::joined_with);
        *own_node = TreeNode {
            bounds,
            first_place: first_in_node,
            end_place: end_in_node,
            right_child: 0,
        };
        return;
    }
    let middle_index = (index_range.start + index_range.end) / 2;
    let left_count = node_counts_for(middle_index - index_range.start).0;
    let (left_nodes, right_nodes) = nodes_below.split_at_mut(left_count);
    let (left_child, right_child) = (own_index + 1, own_index + 1 + left_count);
    let (left_places, right_places) = (index_range.start..middle_index, middle_index..index_range.end);
    if part_halvings > 0 {
        std::thread::scope(|scope| {
            scope.spawn(|| build_nodes(right_nodes, right_child, boxes, right_places, part_halvings - 1));
            build_nodes(left_nodes, left_child, boxes, left_places, part_halvings - 1);
        });
    } else {
        build_nodes(left_nodes, left_child, boxes, left_places, 0);
        build_nodes(right_nodes, right_child, boxes, right_places, 0);
    }
    *own_node = TreeNode {
        bounds: left_nodes[0].bounds.joined_with(&right_nodes[0].bounds),
        first_place: first_in_node,
        end_place: end_in_node,
        right_child: right_child as u32,
    };
}

/// Whether two triangles come closer than a hair. (By separating axes: a gap along any axis proves the distance)
fn do_touch(one: &TriangleCorners, other: &TriangleCorners) -> bool {
    let largest = one.iter().chain(other).map(|corner| corner.abs().max_element());
    let tolerance = coincidence_distance(largest.fold(0.0, f64::max));
    let origin = one[0];
    let one = one.map(|corner| corner - origin);
    let other = other.map(|corner| corner - origin);
    let are_apart_along = |axis: glam::DVec3| -> bool {
        let length = axis.length();
        if length < 1e-18 {
            return false;
        }
        let unit_axis = axis / length;
        let extent = |triangle: &TriangleCorners| {
            let [a, b, c] = triangle.map(|corner| corner.dot(unit_axis));
            (a.min(b).min(c), a.max(b).max(c))
        };
        let ((one_low, one_high), (other_low, other_high)) = (extent(&one), extent(&other));
        other_low - one_high > tolerance || one_low - other_high > tolerance
    };
    let edges = |[a, b, c]: TriangleCorners| [b - a, c - b, a - c];
    let (edges_of_one, edges_of_other) = (edges(one), edges(other));
    let normal = edges_of_one[0].cross(edges_of_one[1]);
    let other_normal = edges_of_other[0].cross(edges_of_other[1]);
    // (a triangle without an area is never hit)
    let has_no_area = normal.length_squared() < 1e-30 || other_normal.length_squared() < 1e-30;
    if has_no_area || are_apart_along(normal) || are_apart_along(other_normal) {
        return false;
    }
    let beside_edges = (0..3).any(|edge| {
        are_apart_along(normal.cross(edges_of_one[edge])) || are_apart_along(other_normal.cross(edges_of_other[edge]))
    });
    // (near-parallel edges: the axis is noise, but any axis with a gap is a proof)
    !beside_edges
        && !edges_of_one.iter().any(|edge| {
            edges_of_other
                .iter()
                .any(|other_edge| are_apart_along(edge.cross(*other_edge)))
        })
}
