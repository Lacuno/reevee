//! Where the light's points lie: how fine the grid on each triangle is, by its size and by how near the shot's cameras
//! come, and where each instance's points begin. Made once a shot, so that a picture's light can start from the base
//! scene state's. The same in every run.
use super::mesh_facts::{MeshFacts, ShotFacts, TriangleFacts};
use super::*;

pub(crate) struct PointLayout {
    /// per triangle of the scene: where its points begin within the instance's, and into how many cells its edges are
    /// divided (0: the mesh has its points at the vertices)
    pub(crate) triangle_grids: Vec<[u32; 2]>,
    /// per mesh
    pub(crate) has_points_at_vertices: Vec<bool>,
    /// per mesh: other points for the back than for the front
    pub(crate) is_two_sided: Vec<bool>,
    /// per mesh
    pub(crate) point_count_of_mesh: Vec<u32>,
    /// per instance, for the whole shot
    pub(crate) first_point_of_instance: Vec<u32>,
    /// per instance: as many as the mesh with the most points that it ever shows
    pub(crate) point_capacity_of_instance: Vec<u32>,
    pub(crate) point_count: usize,
}

/// How fine the grids are.
#[derive(Clone, Copy)]
pub(crate) struct GridFineness {
    /// the distance of the points near the subject, in metres
    pub(crate) point_spacing_m: f32,
    /// A mesh has its points at the vertices if its triangles are small on average, whatever surface they make up.
    /// (--debug vtx-mean)
    pub(crate) ignores_triangle_area: bool,
    /// as a share of the picture's width
    pub(crate) widest_cell_share: f32,
}

impl GridFineness {
    fn cells_along_edge(&self, triangle_facts: &TriangleFacts) -> f32 {
        // further away than this from the subject, in metres, the grid gets coarser
        const NEAR_SUBJECT_M: f32 = 4.0;
        // far ground: a cell can be large (its light is uniform)
        const LARGEST_SPACING_M: f32 = 64.0;
        let point_spacing_m = (self.point_spacing_m * (triangle_facts.distance_to_subject_m / NEAR_SUBJECT_M).max(1.0))
            .min(LARGEST_SPACING_M);
        triangle_facts.length_to_divide_m / point_spacing_m.min(triangle_facts.picture_width_m * self.widest_cell_share)
    }
}

impl PointLayout {
    /// `grid_of_mesh`: the mesh whose grid each one shares (a deformed copy its base frame mesh's, so that its points
    /// sit where the base frame's did). `meshes_of_instance`: all that each one ever shows.
    pub(crate) fn new(
        shot_facts: &ShotFacts,
        mesh_records: &[MeshRecord],
        grid_of_mesh: &[usize],
        meshes_of_instance: &[Vec<usize>],
        grid_fineness: GridFineness,
    ) -> PointLayout {
        let triangle_count = mesh_records
            .iter()
            .map(|mesh_record| mesh_record.triangle_count as usize)
            .sum();
        let mut point_layout = PointLayout {
            triangle_grids: vec![[0u32; 2]; triangle_count],
            has_points_at_vertices: vec![false; mesh_records.len()],
            is_two_sided: shot_facts
                .mesh_facts
                .iter()
                .map(|mesh_facts| mesh_facts.is_open)
                .collect(),
            point_count_of_mesh: vec![0u32; mesh_records.len()],
            first_point_of_instance: Vec::with_capacity(meshes_of_instance.len()),
            point_capacity_of_instance: Vec::with_capacity(meshes_of_instance.len()),
            point_count: 0,
        };
        for (mesh_index, mesh_record) in mesh_records.iter().enumerate() {
            if shot_facts.mesh_facts[mesh_index].is_used && grid_of_mesh[mesh_index] == mesh_index {
                point_layout.choose_points_of_mesh(
                    mesh_index,
                    mesh_record,
                    &shot_facts.mesh_facts[mesh_index],
                    grid_fineness,
                );
            }
        }
        for (mesh_index, mesh_record) in mesh_records.iter().enumerate() {
            let source_mesh = grid_of_mesh[mesh_index];
            if source_mesh != mesh_index {
                point_layout.has_points_at_vertices[mesh_index] = point_layout.has_points_at_vertices[source_mesh];
                point_layout.point_count_of_mesh[mesh_index] = point_layout.point_count_of_mesh[source_mesh];
                point_layout.is_two_sided[mesh_index] = point_layout.is_two_sided[source_mesh];
                let first_source_triangle = mesh_records[source_mesh].first_triangle as usize;
                let source_grids = first_source_triangle..first_source_triangle + mesh_record.triangle_count as usize;
                point_layout
                    .triangle_grids
                    .copy_within(source_grids, mesh_record.first_triangle as usize);
            }
        }
        for shown_meshes in meshes_of_instance {
            let largest_point_count = shown_meshes
                .iter()
                .map(|&mesh_index| point_layout.point_count_of_mesh[mesh_index])
                .max()
                .unwrap_or(0);
            point_layout
                .first_point_of_instance
                .push(point_layout.point_count as u32);
            point_layout.point_capacity_of_instance.push(largest_point_count);
            point_layout.point_count += largest_point_count as usize;
        }
        point_layout
    }

    fn choose_points_of_mesh(
        &mut self,
        mesh_index: usize,
        mesh_record: &MeshRecord,
        mesh_facts: &MeshFacts,
        grid_fineness: GridFineness,
    ) {
        // Points at the vertices where the triangles are small, and where most of the SURFACE is in small ones. (Many
        // small ones on the edges once made a house's coat such a mesh: its 30 x 377 mm strips had light at their ends
        // only, which showed as a comb of streaks.)
        let (mut sum_of_cells, mut area_weighted_cells, mut total_area) = (0f64, 0f64, 0f64);
        for triangle_facts in &mesh_facts.triangles {
            let cells_per_edge = grid_fineness.cells_along_edge(triangle_facts);
            sum_of_cells += cells_per_edge as f64;
            area_weighted_cells += (cells_per_edge * triangle_facts.doubled_area) as f64;
            total_area += triangle_facts.doubled_area as f64;
        }
        let has_small_triangles = sum_of_cells / (mesh_record.triangle_count.max(1) as f64) < 1.5;
        let has_mostly_small_surface =
            grid_fineness.ignores_triangle_area || area_weighted_cells < 1.5 * total_area.max(1e-12);
        let mut point_count = 0u32;
        if (has_small_triangles && has_mostly_small_surface) || mesh_facts.is_hidden_from_cameras {
            self.has_points_at_vertices[mesh_index] = true;
            point_count = mesh_record.vertex_count;
        } else {
            for (triangle_index, cells_per_edge) in cells_per_edge_of_triangles(mesh_facts, grid_fineness)
                .into_iter()
                .enumerate()
            {
                self.triangle_grids[mesh_record.first_triangle as usize + triangle_index] =
                    [point_count, cells_per_edge];
                point_count += point_count_of_grid(cells_per_edge);
            }
        }
        self.point_count_of_mesh[mesh_index] = if mesh_facts.is_open {
            point_count * 2
        } else {
            point_count
        };
    }

    /// The light points of an instance.
    pub(crate) fn point_range_of_instance(&self, instance_index: usize) -> std::ops::Range<usize> {
        let first_point = self.first_point_of_instance[instance_index] as usize;
        first_point..first_point + self.point_capacity_of_instance[instance_index] as usize
    }

    /// The points of an instance that shows a mesh, as the shaders read them: the instance and its marks (`POINT_...`),
    /// the triangle or vertex, the place in the triangle's grid and the marks below, and the grid's cells along an
    /// edge. `may_move`: the object changes in the shot, its points may have to be moved out of solids.
    pub(crate) fn point_records_of_instance(
        &self,
        shot_facts: &ShotFacts,
        mesh_records: &[MeshRecord],
        grid_of_mesh: &[usize],
        instance_index: usize,
        mesh_index: usize,
        may_move: bool,
    ) -> Vec<[u32; 4]> {
        const MAY_MOVE: u32 = 0x8000_0000;
        const NO_POINT: [u32; 4] = [u32::MAX, 0, 0, 0];
        let point_capacity = self.point_capacity_of_instance[instance_index] as usize;
        let mesh_record = &mesh_records[mesh_index];
        // (a deformed copy has its base frame mesh's marks, as it has its grid)
        let grid_mesh_facts = &shot_facts.mesh_facts[grid_of_mesh[mesh_index]];
        let is_two_sided = self.is_two_sided[mesh_index];
        let may_move = if may_move { MAY_MOVE } else { 0 };
        let is_marked =
            |point_marks: &[bool], mark_index: u32| point_marks.get(mark_index as usize).copied().unwrap_or(false);
        let mut point_records: Vec<[u32; 4]> = Vec::with_capacity(point_capacity);
        for is_back in [false, true] {
            if is_back && !is_two_sided {
                break;
            }
            let side_bit = |is_turned_round: bool| if is_back ^ is_turned_round { POINT_IS_ON_BACK } else { 0 };
            if self.has_points_at_vertices[mesh_index] {
                for vertex_index in 0..mesh_record.vertex_count {
                    // (by the triangles' winding: a vertex normal against it is turned round first)
                    let is_flipped = !is_two_sided && is_marked(&grid_mesh_facts.vertex_is_flipped, vertex_index);
                    let is_turned_round =
                        is_marked(&grid_mesh_facts.normal_is_against_winding, vertex_index) ^ is_flipped;
                    let flat_triangles = &shot_facts.mesh_facts[mesh_index].flat_triangle_of_vertex;
                    let flat_triangle = flat_triangles.get(vertex_index as usize).copied().unwrap_or(0);
                    point_records.push([
                        instance_index as u32,
                        vertex_index,
                        may_move | side_bit(is_turned_round) | flat_triangle,
                        0,
                    ]);
                }
            } else {
                for triangle_index in 0..mesh_record.triangle_count {
                    let cells_per_edge = self.triangle_grids[(mesh_record.first_triangle + triangle_index) as usize][1];
                    let is_flipped = !is_two_sided && is_marked(&grid_mesh_facts.triangle_is_flipped, triangle_index);
                    let point_marks = may_move | side_bit(is_flipped);
                    for row in 0..=cells_per_edge {
                        for column in 0..=(cells_per_edge - row) {
                            point_records.push([
                                instance_index as u32,
                                triangle_index,
                                row | column << 16 | point_marks,
                                cells_per_edge,
                            ]);
                        }
                    }
                }
            }
        }
        point_records.resize(point_capacity.max(point_records.len()), NO_POINT);
        point_records
    }

    /// Adds the points of a triangle, of its back too. `first`: the instance's first point.
    pub(crate) fn add_points_of_triangle(
        &self,
        mesh_records: &[MeshRecord],
        indices: &[u32],
        first_point: u32,
        mesh_index: usize,
        triangle_index: usize,
        point_indices: &mut Vec<u32>,
    ) {
        let mesh_record = &mesh_records[mesh_index];
        let points_of_side = self.point_count_of_mesh[mesh_index] / 2;
        let side_count = if self.is_two_sided[mesh_index] && points_of_side > 0 {
            2
        } else {
            1
        };
        for side_index in 0..side_count {
            let first_point_of_side = first_point + side_index * points_of_side;
            if self.has_points_at_vertices[mesh_index] {
                let vertex_indices = &indices[mesh_record.first_index as usize + triangle_index * 3..][..3];
                point_indices.extend(
                    vertex_indices
                        .iter()
                        .map(|vertex_index| first_point_of_side + vertex_index),
                );
            } else {
                let [first_in_mesh, cells_per_edge] =
                    self.triangle_grids[mesh_record.first_triangle as usize + triangle_index];
                let first_point_of_triangle = first_point_of_side + first_in_mesh;
                point_indices
                    .extend(first_point_of_triangle..first_point_of_triangle + point_count_of_grid(cells_per_edge));
            }
        }
    }
}

/// Into how many cells the edges of each triangle are divided.
fn cells_per_edge_of_triangles(mesh_facts: &MeshFacts, grid_fineness: GridFineness) -> Vec<u32> {
    const MOST_CELLS: u32 = 128;
    // Strips side by side get the same number of cells along them, so that their points stand in rows. (One had 13, the
    // next 14: under a window frame the points of one stood in the dark gap where the other's stood before it, a
    // pattern of light and dark patches)
    const CELL_COUNTS_OF_STRIPS: [u32; 14] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, MOST_CELLS];
    let own_cells: Vec<u32> = mesh_facts
        .triangles
        .iter()
        .map(|triangle_facts| {
            let cells_per_edge = (grid_fineness.cells_along_edge(triangle_facts).ceil() as u32).clamp(1, MOST_CELLS);
            if triangle_facts.is_strip {
                CELL_COUNTS_OF_STRIPS
                    .into_iter()
                    .find(|&fixed_cells| fixed_cells >= cells_per_edge)
                    .unwrap_or(MOST_CELLS)
            } else {
                cells_per_edge
            }
        })
        .collect();
    // and two side by side of different width (a wedge between wide ones) take the larger number, all along the sheet
    // they make, at most 8 x their own
    let mut cells_by_triangle = own_cells.clone();
    for _ in 0..64 {
        let cells_before = cells_by_triangle.clone();
        for &[one_triangle, other_triangle] in &mesh_facts.strip_neighbours {
            let (one_triangle, other_triangle) = (one_triangle as usize, other_triangle as usize);
            cells_by_triangle[one_triangle] =
                cells_by_triangle[one_triangle].max(cells_before[other_triangle].min(own_cells[one_triangle] * 8));
            cells_by_triangle[other_triangle] =
                cells_by_triangle[other_triangle].max(cells_before[one_triangle].min(own_cells[other_triangle] * 8));
        }
        if cells_by_triangle == cells_before {
            break;
        }
    }
    cells_by_triangle
}

/// A triangle whose edges are divided into so many cells has so many corners of cells.
fn point_count_of_grid(cells_per_edge: u32) -> u32 {
    (cells_per_edge + 1) * (cells_per_edge + 2) / 2
}
