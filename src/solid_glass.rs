//! Which glass bends light. Solid glass does. A flat pane does not (its two sides, a few millimetres apart, undo each
//! other), nor does a single flat face. The rule goes by the shape of each connected piece of glass, in the size that
//! it has in the scene: a piece is a pane when at least four fifths of its surface look one way or the exact opposite
//! way. So a box is a pane while it is at least eight times as wide and as long as it is thick. Everything else bends,
//! also a curved sheet without a second side.
use crate::geometry::rotation_and_scale_of;
use crate::scene::{Matrix, Mesh, Scene};
use glam::{Mat3, Vec3};
use std::collections::HashMap;

/// The cosine of 1.1 degrees: normals closer than that look the same way.
const SAME_DIRECTION_COSINE: f32 = 0.9998;
const FLAT_SHARE_OF_PANE: f32 = 0.8;

pub(crate) struct SolidGlass {
    /// by mesh and triangle; empty: the mesh has none
    pub(crate) solid_triangles_by_mesh: Vec<Vec<bool>>,
    /// by object
    pub(crate) object_has_solid_glass: Vec<bool>,
}

/// `material_is_glass`: by material, whether light goes through its body (Transmission). None: no glass in the scene bends
/// light.
pub(crate) fn find_solid_glass(scene: &Scene, material_is_glass: &[bool]) -> Option<SolidGlass> {
    if !material_is_glass.contains(&true) {
        return None;
    }
    let objects = &scene.description.objects;
    let mut solid_glass = SolidGlass {
        solid_triangles_by_mesh: vec![vec![]; scene.meshes.len()],
        object_has_solid_glass: vec![false; objects.len()],
    };
    for object_index in 0..objects.len() {
        for glass_shape in glass_shapes_of(scene, object_index, material_is_glass) {
            let triangle_is_solid = solid_triangles(
                &scene.meshes[glass_shape.mesh_index],
                glass_shape.axes,
                &glass_shape.slot_is_glass,
            );
            if !triangle_is_solid.contains(&true) {
                continue;
            }
            solid_glass.object_has_solid_glass[object_index] = true;
            let solid_triangles_of_mesh = &mut solid_glass.solid_triangles_by_mesh[glass_shape.mesh_index];
            if solid_triangles_of_mesh.is_empty() {
                *solid_triangles_of_mesh = triangle_is_solid
            } else {
                solid_triangles_of_mesh
                    .iter_mut()
                    .zip(triangle_is_solid)
                    .for_each(|(is_solid_anywhere, is_solid_here)| *is_solid_anywhere |= is_solid_here)
            }
        }
    }
    let object_names: Vec<&str> = objects
        .iter()
        .zip(&solid_glass.object_has_solid_glass)
        .filter(|(_, has_solid_glass)| **has_solid_glass)
        .map(|(object, _)| object.name.as_str())
        .collect();
    if object_names.is_empty() {
        return None;
    }
    eprintln!(
        "glass: {} object(s) of solid glass bend light: {}",
        object_names.len(),
        object_names[..object_names.len().min(6)].join(", ")
    );
    Some(solid_glass)
}

/// A mesh with glass as an object shows it at some time of the shot.
struct GlassShape {
    mesh_index: usize,
    slot_is_glass: Vec<bool>,
    axes: Mat3,
}

/// Every mesh that an object ever shows with glass in it, each choice of materials once (with the size that it has
/// then).
fn glass_shapes_of(scene: &Scene, object_index: usize, material_is_glass: &[bool]) -> Vec<GlassShape> {
    let usual_mesh = scene.mesh_of_object[object_index];
    let usual_materials = &scene.materials_of_object[object_index];
    let usual_matrix = &scene.description.objects[object_index].matrix;
    let mut glass_shapes: Vec<GlassShape> = vec![];
    let mut add_shape = |mesh: Option<usize>, materials: &[Option<usize>], matrix: &Matrix| {
        let slot_is_glass: Vec<bool> = materials
            .iter()
            .map(|material| material.is_some_and(|material_index| material_is_glass.get(material_index) == Some(&true)))
            .collect();
        let Some(mesh_index) =
            mesh.filter(|&mesh_index| mesh_index < scene.meshes.len() && slot_is_glass.contains(&true))
        else {
            return;
        };
        let is_known = |glass_shape: &GlassShape| {
            glass_shape.mesh_index == mesh_index && glass_shape.slot_is_glass == slot_is_glass
        };
        if !glass_shapes.iter().any(is_known) {
            glass_shapes.push(GlassShape {
                mesh_index,
                slot_is_glass,
                axes: rotation_and_scale_of(matrix),
            })
        }
    };
    add_shape(usual_mesh, usual_materials, usual_matrix);
    let changes = scene.tracks.iter().flat_map(|track| &track.objects);
    for change in changes.filter(|change| change.object_index == object_index) {
        add_shape(
            change.mesh_index.or(usual_mesh),
            change.materials.as_ref().unwrap_or(usual_materials),
            change.matrix.as_ref().unwrap_or(usual_matrix),
        );
    }
    glass_shapes
}

/// By triangle: it is glass and belongs to a solid piece.
fn solid_triangles(mesh: &Mesh, axes: Mat3, slot_is_glass: &[bool]) -> Vec<bool> {
    let triangle_count = mesh.indices.len() / 3;
    let is_glass = |triangle_index: &usize| {
        let material_slot = mesh.material_slots.get(*triangle_index).copied().unwrap_or(0) as usize;
        slot_is_glass
            .get(material_slot)
            .or(slot_is_glass.last())
            .copied()
            .unwrap_or(false)
    };
    let corners_of = |triangle_index: usize| {
        [0, 1, 2].map(|corner_index| {
            axes * Vec3::from(mesh.positions[mesh.indices[3 * triangle_index + corner_index] as usize])
        })
    };
    let mut is_solid = vec![false; triangle_count];
    let glass_triangles: Vec<usize> = (0..triangle_count).filter(is_glass).collect();
    for piece in connected_pieces(&glass_triangles, &corners_of) {
        if !is_pane(&piece, &corners_of) {
            piece.iter().for_each(|&triangle_index| is_solid[triangle_index] = true);
        }
    }
    is_solid
}

/// The triangles sorted into pieces that hang together. Corners at the same place, to 0.1 mm, are one.
fn connected_pieces(triangles: &[usize], corners_of: &impl Fn(usize) -> [Vec3; 3]) -> Vec<Vec<usize>> {
    /// Each place points to another one of its piece, the piece's own one to itself.
    fn piece_of(parents: &mut [usize], mut place_of_corner: usize) -> usize {
        while parents[place_of_corner] != place_of_corner {
            parents[place_of_corner] = parents[parents[place_of_corner]];
            place_of_corner = parents[place_of_corner];
        }
        place_of_corner
    }
    let mut index_of_place: HashMap<[i64; 3], usize> = HashMap::new();
    let mut parents: Vec<usize> = vec![];
    let mut first_place_of_triangle = Vec::with_capacity(triangles.len());
    for &triangle_index in triangles {
        let corner_places = corners_of(triangle_index).map(|corner| {
            let rounded_tenth_mm = corner.to_array().map(|metres| (metres as f64 * 1e4).round() as i64);
            let new_place = index_of_place.len();
            let place_of_corner = *index_of_place.entry(rounded_tenth_mm).or_insert(new_place);
            if place_of_corner == new_place {
                parents.push(place_of_corner);
            }
            place_of_corner
        });
        for other_corner in [corner_places[1], corner_places[2]] {
            let (piece, joining_piece) = (
                piece_of(&mut parents, corner_places[0]),
                piece_of(&mut parents, other_corner),
            );
            parents[joining_piece] = piece;
        }
        first_place_of_triangle.push(corner_places[0]);
    }
    let mut pieces: HashMap<usize, Vec<usize>> = HashMap::new();
    for (&triangle_index, place_of_corner) in triangles.iter().zip(first_place_of_triangle) {
        pieces
            .entry(piece_of(&mut parents, place_of_corner))
            .or_default()
            .push(triangle_index);
    }
    pieces.into_values().collect()
}

fn is_pane(piece: &[usize], corners_of: &impl Fn(usize) -> [Vec3; 3]) -> bool {
    const MOST_TRIED_FACES: usize = 8;
    // (twice the area, and the normal)
    let mut faces: Vec<(f32, Vec3)> = piece
        .iter()
        .map(|&triangle_index| {
            let [a, b, c] = corners_of(triangle_index);
            let normal = (b - a).cross(c - a);
            (normal.length(), normal.normalize_or_zero())
        })
        .collect();
    let total_area: f32 = faces.iter().map(|(area, _)| area).sum();
    faces.sort_by(|a, b| b.0.total_cmp(&a.0));
    faces.iter().take(MOST_TRIED_FACES).any(|(_, pane_normal)| {
        let area_facing_this_way: f32 = faces
            .iter()
            .filter(|(_, normal)| normal.dot(*pane_normal).abs() > SAME_DIRECTION_COSINE)
            .map(|(area, _)| area)
            .sum();
        area_facing_this_way >= FLAT_SHARE_OF_PANE * total_area
    })
}
