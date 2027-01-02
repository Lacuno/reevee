//! What the layout of the light points has to know of each mesh: how large its triangles are in the world and in the
//! pictures, whether it is open, a solid or a room. Runs once a shot, one thread a mesh.
use super::rooms::{RoomSearch, Rooms};
use super::shells::{Shells, Welds};
use super::*;
use crate::geometry::CameraWindow;
use crate::scene::Mesh;

/// A triangle is part of a closed shell with something solid inside.
pub(super) const IS_SOLID: u32 = 0x8000_0000;
/// ... and that shell is wound inside out.
pub(super) const IS_INSIDE_OUT: u32 = 0x4000_0000;

#[derive(Clone, Copy)]
pub(crate) struct TriangleFacts {
    /// what the grid's cells divide, in the world: between the longest edge and the size
    pub(super) length_to_divide_m: f32,
    /// twice its area in the mesh's own units
    pub(super) doubled_area: f32,
    /// the picture's width in metres at the triangle, for the camera that shows it largest (MAX: none does)
    pub(super) picture_width_m: f32,
    pub(super) distance_to_subject_m: f32,
    /// long, narrow and in sight of a camera
    pub(super) is_strip: bool,
}

/// Of a mesh that no instance shows: empty.
#[derive(Default)]
pub(crate) struct MeshFacts {
    pub(super) is_used: bool,
    pub(super) is_hidden_from_cameras: bool,
    /// has boundary edges, or is a room: points for the front and for the back
    pub(super) is_open: bool,
    pub(super) triangles: Vec<TriangleFacts>,
    /// two triangles side by side on an edge that is long for both, one of them a strip
    pub(super) strip_neighbours: Vec<[u32; 2]>,
    /// per triangle: its closed shell is turned inside out, its light is kept for the other side
    pub(super) triangle_is_flipped: Vec<bool>,
    /// per triangle: `IS_SOLID`, `IS_INSIDE_OUT`
    pub(crate) solid_bits_of_triangle: Vec<u32>,
    /// per vertex: its largest triangle + 1 where all of its triangles lie in one plane, else 0
    pub(super) flat_triangle_of_vertex: Vec<u32>,
    /// per vertex: as `triangle_is_flipped`, for meshes with points at their vertices
    pub(super) vertex_is_flipped: Vec<bool>,
    /// per vertex: its normal points against its triangles' winding
    pub(super) normal_is_against_winding: Vec<bool>,
    flipped_shell_count: usize,
}

pub(crate) struct ShotFacts {
    pub(crate) mesh_facts: Vec<MeshFacts>,
    /// the lowest and the highest corner of the box round the subject, in the world
    pub(crate) subject_bounds: [Vec3; 2],
}

impl ShotFacts {
    pub(crate) fn flipped_shell_count(&self) -> usize {
        self.mesh_facts.iter().map(|mesh| mesh.flipped_shell_count).sum()
    }
}

/// What `gather_shot_facts` looks at.
#[derive(Clone, Copy)]
pub(crate) struct MeshStudy<'a> {
    pub(crate) scene: &'a Scene,
    pub(crate) normals: &'a [[f32; 3]],
    pub(crate) mesh_records: &'a [MeshRecord],
    /// where each object stands in the shot's base frame
    pub(crate) base_frame_object_states: &'a [ObjectState],
    pub(crate) object_of_instance: &'a [usize],
    /// per mesh: the objects that show it
    pub(crate) objects_showing_mesh: &'a [Vec<usize>],
    /// --subject-max, in metres
    pub(crate) largest_subject_m: f32,
    pub(crate) picture_size: (u32, u32),
    /// per material: light can pass it in some frame
    pub(crate) lets_light_through: &'a [bool],
    /// per material: it is not drawn from behind
    pub(crate) hides_back_faces: &'a [bool],
}

pub(crate) fn gather_shot_facts(mesh_study: MeshStudy) -> ShotFacts {
    const MOST_CAMERAS: usize = 16;
    let subject_bounds = subject_box(&mesh_study);
    let (width, height) = mesh_study.picture_size;
    let cameras = crate::geometry::camera_windows_of_shot(&mesh_study.scene.tracks, MOST_CAMERAS, width, height);
    let camera_rows: Vec<_> = cameras
        .iter()
        .map(|camera_window| camera_window.for_light_store(false))
        .collect();
    let tracks = &mesh_study.scene.tracks;
    if let Some(camera_warning) = crate::geometry::find_wrong_store_cameras(
        "the grid's fineness",
        &camera_rows,
        tracks,
        MOST_CAMERAS,
        width,
        height,
    ) {
        crate::geometry::print_store_camera_warning(&camera_warning);
    }
    let mesh_facts = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..mesh_study.mesh_records.len())
            .map(|mesh_index| {
                let is_used = !mesh_study.objects_showing_mesh[mesh_index].is_empty()
                    && mesh_study.mesh_records[mesh_index].triangle_count > 0;
                let cameras = &cameras;
                is_used.then(|| scope.spawn(move || mesh_study.gather_mesh_facts(mesh_index, cameras, subject_bounds)))
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.map_or_else(MeshFacts::default, |thread| thread.join().unwrap()))
            .collect()
    });
    ShotFacts {
        mesh_facts,
        subject_bounds,
    }
}

/// Round the objects marked as subject; if there are none, round all visible ones. A ground, street or tree ring
/// centred under the subject may be marked because of its middle: what is larger than `largest_subject_m` across does not
/// count.
fn subject_box(mesh_study: &MeshStudy) -> [Vec3; 2] {
    const EMPTY_BOX: [Vec3; 2] = [Vec3::MAX, Vec3::MIN];
    let join_boxes = |[box_low, box_high]: [Vec3; 2], [other_low, other_high]: [Vec3; 2]| {
        [box_low.min(other_low), box_high.max(other_high)]
    };
    for only_marked in [true, false] {
        let mut subject_bounds = None;
        for &object_index in mesh_study.object_of_instance {
            let object_state = &mesh_study.base_frame_object_states[object_index];
            if !object_state.is_visible
                || (only_marked && !mesh_study.scene.description.objects[object_index].is_subject)
            {
                continue;
            }
            let Some(mesh_index) = object_state.mesh_index else {
                continue;
            };
            let vertex_positions = mesh_study.scene.meshes[mesh_index].positions.iter();
            let box_of_object = vertex_positions
                .map(|corner| transform_point(&object_state.matrix, Vec3::from(*corner)))
                .fold(EMPTY_BOX, |joined_box, corner| join_boxes(joined_box, [corner, corner]));
            if (box_of_object[1] - box_of_object[0]).length() <= mesh_study.largest_subject_m {
                subject_bounds = Some(join_boxes(subject_bounds.unwrap_or(EMPTY_BOX), box_of_object));
            }
        }
        if let Some(subject_bounds) = subject_bounds {
            return subject_bounds;
        }
    }
    EMPTY_BOX
}

impl MeshStudy<'_> {
    fn gather_mesh_facts(&self, mesh_index: usize, cameras: &[CameraWindow], subject_bounds: [Vec3; 2]) -> MeshFacts {
        let mesh = &self.scene.meshes[mesh_index];
        let mesh_record = &self.mesh_records[mesh_index];
        let objects_showing_mesh = &self.objects_showing_mesh[mesh_index];
        let normals = &self.normals[mesh_record.first_vertex as usize..][..mesh_record.vertex_count as usize];
        let is_hidden_from_cameras = objects_showing_mesh
            .iter()
            .all(|&object_index| !self.scene.description.objects[object_index].visible_camera);
        // (never seen from below)
        let is_open_ground = !mesh.is_mirrored && normals.iter().all(|vertex_normal| vertex_normal[2] > 0.7);
        let triangle_facts = self.measure_triangles(
            mesh,
            objects_showing_mesh,
            cameras,
            subject_bounds,
            is_hidden_from_cameras,
            is_open_ground,
        );

        let welds = Welds::new(mesh);
        let shells = Shells::new(mesh, &welds);
        let mut solid_bits = shells.solid_bits_of_triangles(mesh, &welds);
        let mut is_open = !is_open_ground
            && !is_hidden_from_cameras
            && welds.triangle_count_of_edge.values().any(|&use_count| use_count == 1);
        if !is_hidden_from_cameras {
            let room_search = RoomSearch {
                mesh_study: self,
                mesh,
                objects_showing_mesh,
                welds: &welds,
                shells: &shells,
                triangle_facts: &triangle_facts,
            };
            let rooms: Rooms = room_search.find_rooms(&solid_bits);
            rooms.mark_triangles(&mut solid_bits);
            if rooms.room_count() > 0 {
                is_open = true;
                eprintln!(
                    "cache: '{}': {} closed shell(s) with a window or a camera inside: taken for a room, lit inside",
                    mesh.name,
                    rooms.room_count()
                );
            }
        }
        let winding_at_vertex = winding_at_vertices(mesh);
        let mirror_sign = if mesh.is_mirrored { -1.0 } else { 1.0 };
        let is_flipped = |vertex_index: usize| shells.is_closed_and_inside_out(welds.weld_of_vertex[vertex_index]);
        MeshFacts {
            is_used: true,
            is_hidden_from_cameras,
            is_open,
            strip_neighbours: find_strip_neighbours(mesh, &welds, &triangle_facts),
            triangles: triangle_facts,
            triangle_is_flipped: mesh
                .indices
                .chunks_exact(3)
                .map(|corners| is_flipped(corners[0] as usize))
                .collect(),
            solid_bits_of_triangle: solid_bits,
            flat_triangle_of_vertex: find_flat_triangles(mesh, &winding_at_vertex),
            vertex_is_flipped: (0..mesh.positions.len()).map(is_flipped).collect(),
            normal_is_against_winding: normals
                .iter()
                .zip(&winding_at_vertex)
                .map(|(vertex_normal, winding_normal)| {
                    mirror_sign * Vec3::from(*vertex_normal).dot(*winding_normal) < 0.0
                })
                .collect(),
            flipped_shell_count: shells.count_shells_inside_out(),
        }
    }

    fn measure_triangles(
        &self,
        mesh: &Mesh,
        objects_showing_mesh: &[usize],
        cameras: &[CameraWindow],
        [subject_low, subject_high]: [Vec3; 2],
        is_hidden_from_cameras: bool,
        is_open_ground: bool,
    ) -> Vec<TriangleFacts> {
        // (more would take too long: then the mesh's middle counts for all, and no camera looks closely)
        const MOST_DISTANCE_TESTS: usize = 4_000_000;
        const MOST_CAMERA_TESTS: usize = 1_000_000;
        let object_matrices: Vec<Matrix> = objects_showing_mesh
            .iter()
            .map(|&object_index| self.base_frame_object_states[object_index].matrix)
            .collect();
        let largest_scale = object_matrices
            .iter()
            .map(|object_matrix| {
                let axes = rotation_and_scale_of(object_matrix);
                axes.x_axis.length().max(axes.y_axis.length()).max(axes.z_axis.length())
            })
            .fold(0f32, f32::max);
        let triangles_to_measure = object_matrices.len() * (mesh.indices.len() / 3);
        let distance_to_subject = |position: Vec3| {
            let distances = object_matrices.iter().map(|object_matrix| {
                distance_to_box(transform_point(object_matrix, position), subject_low, subject_high)
            });
            distances.fold(f32::MAX, f32::min)
        };
        let distance_of_mesh = distance_to_subject(middle_of_vertices(mesh));
        let picture_width_at = |middle: Vec3, corners: [Vec3; 3]| {
            let [a, b, c] = corners.map(|corner| (corner - middle).length());
            let world_radius = a.max(b).max(c) * largest_scale;
            let picture_widths = object_matrices.iter().flat_map(|object_matrix| {
                let middle = transform_point(object_matrix, middle);
                cameras.iter().map(move |camera| {
                    if camera.sees_ball(middle, world_radius) {
                        camera.size_at_distance_1().0 * (middle - camera.eye()).length()
                    } else {
                        f32::MAX
                    }
                })
            });
            picture_widths.fold(f32::MAX, f32::min)
        };
        // what no camera sees only passes light on: a grid 4 times as coarse
        let coarseness = if is_hidden_from_cameras {
            4.0
        } else if is_open_ground {
            0.5
        } else {
            1.0
        };
        mesh.indices
            .chunks_exact(3)
            .map(|vertex_indices| {
                let corners @ [a, b, c] = corner_positions_of(mesh, vertex_indices);
                let longest_edge = (b - a).length().max((c - b).length()).max((a - c).length());
                // (long slivers, bars and strips, must not get the points of a square as long as they are)
                let square_side = ((b - a).cross(c - a).length()).sqrt();
                let middle = (a + b + c) / 3.0;
                let picture_width_at = if is_hidden_from_cameras || triangles_to_measure > MOST_CAMERA_TESTS {
                    f32::MAX
                } else {
                    picture_width_at(middle, corners)
                };
                TriangleFacts {
                    length_to_divide_m: (longest_edge * square_side).sqrt() * largest_scale * coarseness,
                    doubled_area: square_side * square_side,
                    picture_width_m: picture_width_at,
                    distance_to_subject_m: if triangles_to_measure <= MOST_DISTANCE_TESTS {
                        distance_to_subject(middle)
                    } else {
                        distance_of_mesh
                    },
                    is_strip: longest_edge > 2.5 * square_side && picture_width_at < f32::MAX,
                }
            })
            .collect()
    }
}

pub(super) fn corner_positions_of(mesh: &Mesh, corners: &[u32]) -> [Vec3; 3] {
    [0, 1, 2].map(|corner_index| Vec3::from(mesh.positions[corners[corner_index] as usize]))
}

pub(super) fn middle_of_vertices(mesh: &Mesh) -> Vec3 {
    let position_sum = mesh.positions.iter().fold(Vec3::ZERO, |position_sum, position| {
        position_sum + Vec3::from(*position)
    });
    position_sum / mesh.positions.len().max(1) as f32
}

/// Across each triangle, by its winding; as long as twice its area.
pub(super) fn winding_normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a)
}

fn winding_at_vertices(mesh: &Mesh) -> Vec<Vec3> {
    let mut winding_sums = vec![Vec3::ZERO; mesh.positions.len()];
    for corners in mesh.indices.chunks_exact(3) {
        let triangle_winding = winding_normal(corner_positions_of(mesh, corners));
        for &vertex_index in corners {
            winding_sums[vertex_index as usize] += triangle_winding;
        }
    }
    winding_sums
}

/// Per vertex its largest triangle + 1, or 0 where its triangles do not lie in one plane.
fn find_flat_triangles(mesh: &Mesh, winding_at_vertex: &[Vec3]) -> Vec<u32> {
    let mut largest_triangle = vec![0u32; mesh.positions.len()];
    let mut largest_area = vec![0f32; mesh.positions.len()];
    for (triangle_index, corners) in mesh.indices.chunks_exact(3).enumerate() {
        let triangle_winding = winding_normal(corner_positions_of(mesh, corners));
        let doubled_area = triangle_winding.length();
        for &vertex_index in corners {
            let vertex_index = vertex_index as usize;
            let is_bent = triangle_winding.dot(winding_at_vertex[vertex_index])
                < 0.9995 * doubled_area * winding_at_vertex[vertex_index].length();
            if doubled_area > 1e-12 && is_bent {
                largest_area[vertex_index] = f32::MAX;
                largest_triangle[vertex_index] = 0;
            } else if doubled_area > largest_area[vertex_index] {
                largest_area[vertex_index] = doubled_area;
                largest_triangle[vertex_index] = triangle_index as u32 + 1;
            }
        }
    }
    largest_triangle
}

/// Only within one flat sheet: not round the corner into the chambers of a window's frame.
fn find_strip_neighbours(mesh: &Mesh, welds: &Welds, triangle_facts: &[TriangleFacts]) -> Vec<[u32; 2]> {
    let mut strip_neighbours = Vec::new();
    if !triangle_facts.iter().any(|facts| facts.is_strip) {
        return strip_neighbours;
    }
    let normal_of = |triangle_index: usize| {
        winding_normal(corner_positions_of(mesh, &mesh.indices[triangle_index * 3..][..3])).normalize_or_zero()
    };
    let mut triangle_at_edge: std::collections::HashMap<(u32, u32), u32> = Default::default();
    for (triangle_index, corners) in mesh.indices.chunks_exact(3).enumerate() {
        let corner_positions = corner_positions_of(mesh, corners);
        let edge_lengths = [0, 1, 2]
            .map(|corner_index| (corner_positions[(corner_index + 1) % 3] - corner_positions[corner_index]).length());
        let longest_edge = edge_lengths[0].max(edge_lengths[1]).max(edge_lengths[2]);
        for corner_index in 0..3 {
            let Some(edge) = welds.welded_edge(corners, corner_index) else {
                continue;
            };
            if edge_lengths[corner_index] < 0.4 * longest_edge {
                continue;
            }
            let Some(other_triangle) = triangle_at_edge.insert(edge, triangle_index as u32) else {
                continue;
            };
            let has_strip = triangle_facts[other_triangle as usize].is_strip || triangle_facts[triangle_index].is_strip;
            if has_strip && normal_of(other_triangle as usize).dot(normal_of(triangle_index)) > 0.7 {
                strip_neighbours.push([other_triangle, triangle_index as u32]);
            }
        }
    }
    strip_neighbours
}
