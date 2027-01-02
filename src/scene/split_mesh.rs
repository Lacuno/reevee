//! Makes big triangles smaller, so that light kept at the vertices has places enough.
use super::{Mesh, MeshAttribute};
use glam::Vec3;
use std::collections::HashMap;

/// Cuts every triangle into four at the middles of its edges. Two triangles that share an edge share its middle, so no
/// gap opens between them.
pub(crate) fn split_triangles(mesh: &mut Mesh) {
    let triangle_count = mesh.indices.len() / 3;
    let mut middle_of_edge: HashMap<(u32, u32), u32> = HashMap::new();
    let mut indices = Vec::with_capacity(mesh.indices.len() * 4);
    let mut material_slots = Vec::with_capacity(mesh.material_slots.len() * 4);
    for triangle_index in 0..triangle_count {
        let vertex_indices: [u32; 3] =
            std::array::from_fn(|corner_index| mesh.indices[triangle_index * 3 + corner_index]);
        let middle_vertices: [u32; 3] = std::array::from_fn(|corner_index| {
            let (start_vertex, end_vertex) = (vertex_indices[corner_index], vertex_indices[(corner_index + 1) % 3]);
            let edge = (start_vertex.min(end_vertex), start_vertex.max(end_vertex));
            *middle_of_edge
                .entry(edge)
                .or_insert_with(|| add_middle_vertex(mesh, start_vertex as usize, end_vertex as usize))
        });
        let [a, b, c] = vertex_indices;
        let [ab, bc, ca] = middle_vertices;
        indices.extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
        material_slots.extend([mesh.material_slots.get(triangle_index).copied().unwrap_or(0); 4]);
    }
    mesh.indices = indices;
    mesh.material_slots = material_slots;
}

/// Out: the number of the new vertex.
fn add_middle_vertex(mesh: &mut Mesh, start_vertex: usize, end_vertex: usize) -> u32 {
    let position = (Vec3::from(mesh.positions[start_vertex]) + Vec3::from(mesh.positions[end_vertex])) * 0.5;
    let start_normal = Vec3::from(mesh.normals[start_vertex]);
    let normal = (start_normal + Vec3::from(mesh.normals[end_vertex])).normalize_or(start_normal);
    let (start_uv, end_uv) = (mesh.uvs[start_vertex], mesh.uvs[end_vertex]);
    mesh.positions.push(position.into());
    mesh.normals.push(normal.into());
    mesh.uvs
        .push([(start_uv[0] + end_uv[0]) * 0.5, (start_uv[1] + end_uv[1]) * 0.5]);
    for MeshAttribute {
        component_count,
        vertex_values,
        ..
    } in &mut mesh.attributes
    {
        for component in 0..*component_count {
            vertex_values.push(
                (vertex_values[start_vertex * *component_count + component]
                    + vertex_values[end_vertex * *component_count + component])
                    * 0.5,
            );
        }
    }
    (mesh.positions.len() - 1) as u32
}
