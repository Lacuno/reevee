//! The shells of a mesh: triangles that hang together through shared corners. A closed one is a solid, and light points
//! inside it count as buried; one that is wound inside out keeps the light of its other side, the one that is seen.
use super::mesh_facts::{IS_INSIDE_OUT, IS_SOLID, corner_positions_of, middle_of_vertices, winding_normal};
use super::*;
use crate::scene::Mesh;
use std::collections::{HashMap, HashSet};

/// The mesh with the vertices of one place joined to one (to 0.1 mm).
pub(super) struct Welds {
    pub(super) weld_of_vertex: Vec<u32>,
    weld_count: usize,
    /// by how many triangles; an edge is its two welded vertices, the smaller first
    pub(super) triangle_count_of_edge: HashMap<(u32, u32), u32>,
}

impl Welds {
    pub(super) fn new(mesh: &Mesh) -> Welds {
        let rounded_position = |position: &[f32; 3]| position.map(|metres| (metres * 1e4).round() as i64);
        let mut weld_at_position: HashMap<[i64; 3], u32> = HashMap::new();
        let weld_of_vertex = mesh
            .positions
            .iter()
            .map(|position| {
                let next_weld = weld_at_position.len() as u32;
                *weld_at_position.entry(rounded_position(position)).or_insert(next_weld)
            })
            .collect();
        let mut welds = Welds {
            weld_of_vertex,
            weld_count: weld_at_position.len(),
            triangle_count_of_edge: HashMap::new(),
        };
        for corners in mesh.indices.chunks_exact(3) {
            for corner_index in 0..3 {
                if let Some(edge) = welds.welded_edge(corners, corner_index) {
                    *welds.triangle_count_of_edge.entry(edge).or_insert(0) += 1;
                }
            }
        }
        welds
    }

    /// The edge from this corner of a triangle to the next; none if both lie at one place.
    pub(super) fn welded_edge(&self, corners: &[u32], corner_index: usize) -> Option<(u32, u32)> {
        let weld_of_corner = |corner_index: usize| self.weld_of_vertex[corners[corner_index] as usize];
        let (from_weld, to_weld) = (weld_of_corner(corner_index), weld_of_corner((corner_index + 1) % 3));
        (from_weld != to_weld).then(|| (from_weld.min(to_weld), from_weld.max(to_weld)))
    }

    /// Per welded vertex the one that stands for its shell.
    fn join_shells(&self, mesh: &Mesh) -> Vec<u32> {
        fn find_root(parent_of_weld: &mut [u32], mut vertex_index: u32) -> u32 {
            while parent_of_weld[vertex_index as usize] != vertex_index {
                parent_of_weld[vertex_index as usize] = parent_of_weld[parent_of_weld[vertex_index as usize] as usize];
                vertex_index = parent_of_weld[vertex_index as usize];
            }
            vertex_index
        }
        let mut parent_of_weld: Vec<u32> = (0..self.weld_count as u32).collect();
        for corners in mesh.indices.chunks_exact(3) {
            let first_root = find_root(&mut parent_of_weld, self.weld_of_vertex[corners[0] as usize]);
            for &corner_index in &corners[1..] {
                let other_root = find_root(&mut parent_of_weld, self.weld_of_vertex[corner_index as usize]);
                parent_of_weld[other_root as usize] = first_root;
            }
        }
        (0..self.weld_count as u32)
            .map(|vertex_index| find_root(&mut parent_of_weld, vertex_index))
            .collect()
    }
}

/// Every list has an entry per welded vertex; that of the one that stands for a shell counts.
pub(super) struct Shells {
    shell_of_weld: Vec<u32>,
    /// six times, and negative where it is wound inside out
    signed_volume_of_shell: Vec<f64>,
    /// the same about the mesh's middle: a missing wall counts little there
    signed_volume_about_middle: Vec<f64>,
    /// some edge is not used twice
    has_odd_edge: Vec<bool>,
    /// no solid: some edge is used an odd number of times (boxes that share an edge are solids too)
    is_hollow: Vec<bool>,
    has_covered_edges: bool,
}

impl Shells {
    pub(super) fn new(mesh: &Mesh, welds: &Welds) -> Shells {
        let shell_of_weld = welds.join_shells(mesh);
        let covered_edges = find_covered_edges(mesh, welds);
        let mut has_odd_edge = vec![false; welds.weld_count];
        let mut is_hollow = vec![false; welds.weld_count];
        for (&edge, &use_count) in &welds.triangle_count_of_edge {
            let shell_index = shell_of_weld[edge.0 as usize] as usize;
            has_odd_edge[shell_index] |= use_count != 2;
            let is_covered = covered_edges.contains(&edge) || (use_count != 1 && !covered_edges.is_empty());
            is_hollow[shell_index] |= use_count % 2 != 0 && !is_covered;
        }
        // (a mirrored object's copy: its sides as they are in the world)
        let mirror_sign = if mesh.is_mirrored { -1f64 } else { 1.0 };
        let mesh_middle = middle_of_vertices(mesh);
        let mut signed_volume_of_shell = vec![0f64; welds.weld_count];
        let mut signed_volume_about_middle = vec![0f64; welds.weld_count];
        for corners in mesh.indices.chunks_exact(3) {
            let shell_index = shell_of_weld[welds.weld_of_vertex[corners[0] as usize] as usize] as usize;
            let [a, b, c] = corner_positions_of(mesh, corners);
            signed_volume_of_shell[shell_index] += mirror_sign * a.dot(b.cross(c)) as f64;
            signed_volume_about_middle[shell_index] +=
                mirror_sign * (a - mesh_middle).dot((b - mesh_middle).cross(c - mesh_middle)) as f64;
        }
        Shells {
            shell_of_weld,
            signed_volume_of_shell,
            signed_volume_about_middle,
            has_odd_edge,
            is_hollow,
            has_covered_edges: !covered_edges.is_empty(),
        }
    }

    pub(super) fn shell_of_triangle(&self, welds: &Welds, corners: &[u32]) -> usize {
        self.shell_of_weld[welds.weld_of_vertex[corners[0] as usize] as usize] as usize
    }

    pub(super) fn is_inside_out(&self, shell_index: usize) -> bool {
        self.signed_volume_of_shell[shell_index] < 0.0
    }

    /// Whether the shell of a welded vertex is closed and inside out.
    pub(super) fn is_closed_and_inside_out(&self, weld: u32) -> bool {
        let shell_index = self.shell_of_weld[weld as usize] as usize;
        !self.has_odd_edge[shell_index] && self.is_inside_out(shell_index)
    }

    pub(super) fn count_shells_inside_out(&self) -> usize {
        (0..self.shell_of_weld.len() as u32)
            .filter(|&weld| self.shell_of_weld[weld as usize] == weld && self.is_closed_and_inside_out(weld))
            .count()
    }

    /// Per triangle: `IS_SOLID`, `IS_INSIDE_OUT`.
    pub(super) fn solid_bits_of_triangles(&self, mesh: &Mesh, welds: &Welds) -> Vec<u32> {
        let signed_volume = if self.has_covered_edges {
            &self.signed_volume_about_middle
        } else {
            &self.signed_volume_of_shell
        };
        let solid_bits_of = |vertex_indices: &[u32]| {
            let shell_index = self.shell_of_triangle(welds, vertex_indices);
            match (self.is_hollow[shell_index], signed_volume[shell_index] < 0.0) {
                (true, _) => 0,
                (false, true) => IS_SOLID | IS_INSIDE_OUT,
                (false, false) => IS_SOLID,
            }
        };
        mesh.indices.chunks_exact(3).map(solid_bits_of).collect()
    }
}

/// The edges of one triangle alone that lie on a face which is not in that triangle's plane. A box built against
/// another one without the wall between them (a slab round a hole) is a solid too: the edges of its open side lie on
/// the other's face. Taken for hollow, such a slab kept light points inside itself.
fn find_covered_edges(mesh: &Mesh, welds: &Welds) -> HashSet<(u32, u32)> {
    const MOST_COMPARISONS: usize = 2_000_000;
    const NEAR_FACE: f32 = 2e-4;
    let mut covered_edges = HashSet::new();
    let open_edge_count = welds
        .triangle_count_of_edge
        .values()
        .filter(|&&use_count| use_count == 1)
        .count();
    if open_edge_count * (mesh.indices.len() / 3) > MOST_COMPARISONS {
        return covered_edges;
    }
    let corners_and_normals: Vec<([Vec3; 3], Vec3)> = mesh
        .indices
        .chunks_exact(3)
        .map(|corners| {
            let corners = corner_positions_of(mesh, corners);
            (corners, winding_normal(corners).normalize_or_zero())
        })
        .collect();
    for (corners, &(corner_positions, triangle_normal)) in mesh.indices.chunks_exact(3).zip(&corners_and_normals) {
        for corner_index in 0..3 {
            let Some(edge) = welds.welded_edge(corners, corner_index) else {
                continue;
            };
            if welds.triangle_count_of_edge[&edge] != 1 {
                continue;
            }
            let (edge_start, edge_end) = (corner_positions[corner_index], corner_positions[(corner_index + 1) % 3]);
            let lies_on_other_face = |position: Vec3| {
                corners_and_normals.iter().any(|&([a, b, c], face_normal)| {
                    face_normal.dot(triangle_normal).abs() < 0.99
                        && face_normal != Vec3::ZERO
                        && (position - a).dot(face_normal).abs() < NEAR_FACE
                        && [(a, b), (b, c), (c, a)].iter().all(|&(side_start, side_end)| {
                            (side_end - side_start).cross(position - side_start).dot(face_normal)
                                >= -NEAR_FACE * (side_end - side_start).length()
                        })
                })
            };
            // (not the ends: they lie on the neighbours' faces anyway)
            if [0.1, 0.35, 0.65, 0.9]
                .iter()
                .all(|&edge_share| lies_on_other_face(edge_start + (edge_end - edge_start) * edge_share))
            {
                covered_edges.insert(edge);
            }
        }
    }
    covered_edges
}
