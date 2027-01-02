//! Finds the closed shells that are rooms, not solids: a camera stands in them (a room, a sky dome, a studio box), or
//! one looks in through a pane. What is seen of a room is its inside: its mesh keeps the light of both sides, and no
//! point in it counts as buried. The shells no camera ever stands in stay solids, so no light point stands inside a
//! wall. A room's inner skin inside its outer one (their windings cancel) bounds the wall between them.
use super::mesh_facts::{IS_SOLID, MeshStudy, TriangleFacts, corner_positions_of};
use super::shells::{Shells, Welds};
use super::*;
use crate::scene::Mesh;
use std::collections::{HashMap, HashSet};

pub(super) struct RoomSearch<'a> {
    pub(super) mesh_study: &'a MeshStudy<'a>,
    pub(super) mesh: &'a Mesh,
    /// the objects that show the mesh
    pub(super) objects_showing_mesh: &'a [usize],
    pub(super) welds: &'a Welds,
    pub(super) shells: &'a Shells,
    pub(super) triangle_facts: &'a [TriangleFacts],
}

struct ClosedShell {
    box_low: Vec3,
    box_high: Vec3,
    triangle_indices: Vec<u32>,
}

pub(super) struct Rooms {
    closed_shells: HashMap<usize, ClosedShell>,
    /// the shells that are rooms, and whether each is a room's inner skin
    inner_skin_of_room_shell: HashMap<usize, bool>,
}

impl Rooms {
    pub(super) fn room_count(&self) -> usize {
        self.inner_skin_of_room_shell.len()
    }

    pub(super) fn mark_triangles(&self, solid_bits: &mut [u32]) {
        for (shell_index, &is_inner_skin) in &self.inner_skin_of_room_shell {
            for &triangle_index in &self.closed_shells[shell_index].triangle_indices {
                solid_bits[triangle_index as usize] = if is_inner_skin { IS_SOLID } else { 0 };
            }
        }
    }
}

/// An eye in the mesh's own space; `behind_pane_of`: the shell whose pane it is just behind, if it is no camera.
struct Eye {
    position: Vec3,
    behind_pane_of: Option<usize>,
}

impl RoomSearch<'_> {
    pub(super) fn find_rooms(&self, solid_bits: &[u32]) -> Rooms {
        let closed_shells = self.gather_closed_shells(solid_bits);
        let mut eyes = self.eyes_at_cameras();
        eyes.extend(self.eyes_behind_panes(&closed_shells));
        let mut inner_skin_of_room_shell = HashMap::new();
        for eye in eyes {
            let shells_around_eye: Vec<usize> = closed_shells
                .iter()
                .filter(|(_, closed_shell)| self.is_inside(eye.position, closed_shell))
                .map(|(&shell_index, _)| shell_index)
                .collect();
            if let Some(shell_index) = eye.behind_pane_of
                && (!shells_around_eye.contains(&shell_index)
                    || !self.sees_walls(eye.position, &closed_shells[&shell_index].triangle_indices))
            {
                continue;
            }
            let winding_signs = shells_around_eye
                .iter()
                .map(|&shell_index| if self.shells.is_inside_out(shell_index) { -1 } else { 1 });
            let windings_cancel = winding_signs.sum::<i32>() == 0;
            for shell_index in shells_around_eye {
                *inner_skin_of_room_shell.entry(shell_index).or_insert(true) &= windings_cancel;
            }
        }
        Rooms {
            closed_shells,
            inner_skin_of_room_shell,
        }
    }

    fn corners_of_triangle(&self, triangle_index: u32) -> [Vec3; 3] {
        corner_positions_of(self.mesh, &self.mesh.indices[triangle_index as usize * 3..][..3])
    }

    fn gather_closed_shells(&self, solid_bits: &[u32]) -> HashMap<usize, ClosedShell> {
        let mut closed_shells = HashMap::new();
        for (triangle_index, corners) in self.mesh.indices.chunks_exact(3).enumerate() {
            if solid_bits[triangle_index] == 0 {
                continue;
            }
            let closed_shell = closed_shells
                .entry(self.shells.shell_of_triangle(self.welds, corners))
                .or_insert(ClosedShell {
                    box_low: Vec3::MAX,
                    box_high: Vec3::MIN,
                    triangle_indices: vec![],
                });
            for corner in corner_positions_of(self.mesh, corners) {
                closed_shell.box_low = closed_shell.box_low.min(corner);
                closed_shell.box_high = closed_shell.box_high.max(corner);
            }
            closed_shell.triangle_indices.push(triangle_index as u32);
        }
        closed_shells
    }

    /// Every camera of the shot, as each visible object that shows the mesh sees it.
    fn eyes_at_cameras(&self) -> Vec<Eye> {
        let mut known_position_bits: HashSet<[u32; 3]> = HashSet::new();
        for track in &self.mesh_study.scene.tracks {
            let camera_matrix = &track.camera.matrix;
            for &object_index in self.objects_showing_mesh {
                let object_change = track
                    .objects
                    .iter()
                    .find(|object_change| object_change.object_index == object_index);
                let object_description = &self.mesh_study.scene.description.objects[object_index];
                let object_matrix = object_change
                    .and_then(|object_change| object_change.matrix)
                    .unwrap_or(object_description.matrix);
                let is_visible = object_change
                    .and_then(|object_change| object_change.visible)
                    .unwrap_or(object_description.visible);
                let axes = rotation_and_scale_of(&object_matrix);
                if is_visible && axes.determinant() != 0.0 {
                    let camera_from_object = Vec3::new(
                        camera_matrix[3] - object_matrix[3],
                        camera_matrix[7] - object_matrix[7],
                        camera_matrix[11] - object_matrix[11],
                    );
                    known_position_bits.insert((axes.inverse() * camera_from_object).to_array().map(f32::to_bits));
                }
            }
        }
        let eye_at_position = |position_bits: [u32; 3]| Eye {
            position: Vec3::from(position_bits.map(f32::from_bits)),
            behind_pane_of: None,
        };
        known_position_bits.into_iter().map(eye_at_position).collect()
    }

    /// Nobody needs to stand in a room: a closed shell with a pane in it is looked into through the pane, and lit
    /// through it. So whoever is just behind a pane counts as well, on both sides of the largest one. A shell that is
    /// all glass, or a wall that is all faded, has no pane: it stays a solid.
    fn eyes_behind_panes(&self, closed_shells: &HashMap<usize, ClosedShell>) -> Vec<Eye> {
        let mut eyes = vec![];
        for (&shell_index, closed_shell) in closed_shells {
            if self.objects_showing_mesh.iter().all(|&object_index| {
                let mut shell_triangles = closed_shell.triangle_indices.iter();
                shell_triangles.all(|&triangle_index| self.lets_light_through(object_index, triangle_index))
            }) {
                continue;
            }
            let area_of_triangle = |triangle_index: u32| self.triangle_facts[triangle_index as usize].doubled_area;
            let largest_pane = closed_shell
                .triangle_indices
                .iter()
                .copied()
                .filter(|&triangle_index| self.is_pane(shell_index, triangle_index))
                .max_by(|&a, &b| area_of_triangle(a).total_cmp(&area_of_triangle(b)).then(b.cmp(&a)));
            let Some(pane_triangle) = largest_pane else { continue };
            let [a, b, c] = self.corners_of_triangle(pane_triangle);
            let small_step_aside = (b - a).cross(c - a).normalize_or_zero()
                * (closed_shell.box_high - closed_shell.box_low).length()
                * 1e-3;
            eyes.extend([small_step_aside, -small_step_aside].map(|step_aside| Eye {
                position: (a + b + c) / 3.0 + step_aside,
                behind_pane_of: Some(shell_index),
            }));
        }
        eyes
    }

    fn material_of(&self, object_index: usize, triangle_index: u32) -> Option<usize> {
        const SLOT_BITS: usize = 0xfff;
        let object_materials = &self.mesh_study.base_frame_object_states[object_index].material_of_slot;
        let material_slot = self.mesh.material_slots[triangle_index as usize] as usize & SLOT_BITS;
        object_materials
            .get(material_slot.min(object_materials.len().max(1) - 1))
            .copied()
            .flatten()
    }

    fn lets_light_through(&self, object_index: usize, triangle_index: u32) -> bool {
        let material_of_triangle = self.material_of(object_index, triangle_index);
        material_of_triangle
            .is_some_and(|material_index| self.mesh_study.lets_light_through.get(material_index) == Some(&true))
    }

    /// Clear for some object, or, where the shell is turned inside out, not drawn from behind.
    fn is_pane(&self, shell_index: usize, triangle_index: u32) -> bool {
        let hides_back_face = |object_index: usize| {
            let material_of_triangle = self.material_of(object_index, triangle_index);
            material_of_triangle
                .is_some_and(|material_index| self.mesh_study.hides_back_faces.get(material_index) == Some(&true))
        };
        self.objects_showing_mesh.iter().any(|&object_index| {
            self.lets_light_through(object_index, triangle_index)
                || (self.shells.is_inside_out(shell_index) && hides_back_face(object_index))
        })
    }

    /// By the solid angle that all its triangles fill, seen from there: 4 pi or 0.
    fn is_inside(&self, eye_position: Vec3, closed_shell: &ClosedShell) -> bool {
        if !(eye_position.cmpgt(closed_shell.box_low).all() && eye_position.cmplt(closed_shell.box_high).all()) {
            return false;
        }
        let solid_angle = |&triangle_index: &u32| {
            // (van Oosterom and Strackee's formula)
            let [a, b, c] = self
                .corners_of_triangle(triangle_index)
                .map(|corner| (corner - eye_position).as_dvec3());
            let (to_a, to_b, to_c) = (a.length(), b.length(), c.length());
            let denominator = to_a * to_b * to_c + a.dot(b) * to_c + b.dot(c) * to_a + c.dot(a) * to_b;
            2.0 * a.dot(b.cross(c)).atan2(denominator)
        };
        let solid_angle_sum: f64 = closed_shell.triangle_indices.iter().map(solid_angle).sum();
        solid_angle_sum.abs() > 2.0 * std::f64::consts::PI
    }

    /// In a room at least a quarter of the looks from the pane, all round, end on something opaque. A double glazing
    /// with its spacer, or a sash with its glass, is none: whoever looks in there sees the other pane.
    fn sees_walls(&self, eye_position: Vec3, triangle_indices: &[u32]) -> bool {
        const LOOK_COUNT: usize = 64;
        let look_ends_on_wall = |direction_index: &usize| {
            let z = 1.0 - (*direction_index as f32 + 0.5) / (LOOK_COUNT / 2) as f32;
            let (radius, angle) = ((1.0 - z * z).sqrt(), *direction_index as f32 * 2.399_963); // (the golden angle)
            let direction = Vec3::new(radius * angle.cos(), radius * angle.sin(), z);
            let closest_hit = triangle_indices
                .iter()
                .filter_map(|&triangle_index| {
                    Some((
                        hit_distance(eye_position, direction, self.corners_of_triangle(triangle_index))?,
                        triangle_index,
                    ))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            closest_hit.is_some_and(|(_, triangle_index)| {
                self.objects_showing_mesh
                    .iter()
                    .any(|&object_index| !self.lets_light_through(object_index, triangle_index))
            })
        };
        (0..LOOK_COUNT).filter(look_ends_on_wall).count() >= LOOK_COUNT / 4
    }
}

/// Where a ray meets a triangle (Moeller and Trumbore's formula).
fn hit_distance(origin: Vec3, direction: Vec3, [a, b, c]: [Vec3; 3]) -> Option<f32> {
    let (to_b, to_c) = (b - a, c - a);
    let direction_cross_to_c = direction.cross(to_c);
    let determinant = to_b.dot(direction_cross_to_c);
    let a_to_origin = origin - a;
    let a_to_origin_cross_to_b = a_to_origin.cross(to_b);
    let (u, v) = (
        a_to_origin.dot(direction_cross_to_c) / determinant,
        direction.dot(a_to_origin_cross_to_b) / determinant,
    );
    let ray_distance = to_c.dot(a_to_origin_cross_to_b) / determinant;
    (determinant != 0.0 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && ray_distance > 0.0).then_some(ray_distance)
}
