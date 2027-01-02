//! geom.bin: the numbers of all meshes, one array after the other; scene.json says where each lies.
use super::*;
use glam::Vec3;

pub(super) fn read_meshes(
    folder: &Path,
    description: &SceneDescription,
    warnings: &mut Vec<String>,
) -> Result<Vec<Mesh>, String> {
    let geometry_path = folder.join("geom.bin");
    let geometry_bytes =
        std::fs::read(&geometry_path).map_err(|error| format!("{}: {error}", geometry_path.display()))?;
    description
        .meshes
        .iter()
        .enumerate()
        .map(|(mesh_index, mesh_description)| read_mesh(&geometry_bytes, mesh_index, mesh_description, warnings))
        .collect()
}

fn read_mesh(
    geometry_bytes: &[u8],
    mesh_index: usize,
    mesh_description: &MeshDescription,
    warnings: &mut Vec<String>,
) -> Result<Mesh, String> {
    let mesh_name = &mesh_description.name;
    let vertex_count = mesh_description.positions.count;
    let positions: Vec<[f32; 3]> = read_array(geometry_bytes, mesh_description.positions, "positions")?;
    let uvs = if mesh_description.uv0.count == vertex_count {
        read_array(geometry_bytes, mesh_description.uv0, "uv0")?
    } else {
        vec![[0.0; 2]; vertex_count]
    };
    // the count may be that of the numbers or that of the triangles; the triangles' materials tell
    let counts_triangles = mesh_description.tri_material.count > 0
        && mesh_description.indices.count == mesh_description.tri_material.count;
    let indices: Vec<u32> = read_numbers(
        geometry_bytes,
        mesh_description.indices,
        if counts_triangles { 3 } else { 1 },
        "indices",
    )?;
    let triangle_count = indices.len() / 3;
    let material_slots = if mesh_description.tri_material.count == triangle_count {
        read_array(geometry_bytes, mesh_description.tri_material, "tri_material")?
    } else {
        vec![0; triangle_count]
    };
    if let Some(vertex_index) = indices
        .iter()
        .find(|&&vertex_index| vertex_index as usize >= vertex_count)
    {
        return Err(format!(
            "mesh {mesh_index} '{mesh_name}': index {vertex_index} >= {vertex_count} vertices"
        ));
    }
    let normals = if mesh_description.normals.count == vertex_count {
        read_array(geometry_bytes, mesh_description.normals, "normals")?
    } else {
        warnings.push(format!("mesh '{mesh_name}': no normals, flat normals made"));
        normals_from_faces(&positions, &indices)
    };
    let mut attributes = Vec::new();
    for (attribute_name, array_place) in &mesh_description.attributes {
        if array_place.count != vertex_count || !(1..=4).contains(&array_place.components) {
            return Err(format!(
                "mesh {mesh_index} '{mesh_name}': attribute '{attribute_name}' has {} values of {} floats for {vertex_count} \
                 vertices",
                array_place.count, array_place.components
            ));
        }
        let (byte_offset, value_count) = (array_place.offset, array_place.count);
        attributes.push(MeshAttribute {
            name: attribute_name.clone(),
            component_count: array_place.components,
            vertex_values: read_numbers(
                geometry_bytes,
                ArrayPlace {
                    offset: byte_offset,
                    count: value_count,
                },
                array_place.components,
                attribute_name,
            )?,
        });
    }
    Ok(Mesh {
        name: mesh_name.clone(),
        positions,
        normals,
        uvs,
        indices,
        material_slots,
        attributes,
        uv_map_name: mesh_description.uv0_name.clone(),
        is_mirrored: false,
    })
}

fn read_array<T: bytemuck::Pod>(
    geometry_bytes: &[u8],
    array_place: ArrayPlace,
    array_name: &str,
) -> Result<Vec<T>, String> {
    read_numbers(geometry_bytes, array_place, 1, array_name)
}

/// `values_per_entry`: so many values for each of the `count`.
fn read_numbers<T: bytemuck::Pod>(
    geometry_bytes: &[u8],
    array_place: ArrayPlace,
    values_per_entry: usize,
    array_name: &str,
) -> Result<Vec<T>, String> {
    let value_count = array_place.count * values_per_entry;
    let end_byte = array_place.offset + value_count * std::mem::size_of::<T>();
    if end_byte > geometry_bytes.len() {
        return Err(format!(
            "geom.bin: {array_name} [{}, {}] runs past the end ({} bytes)",
            array_place.offset,
            array_place.count,
            geometry_bytes.len()
        ));
    }
    let mut values = vec![T::zeroed(); value_count];
    bytemuck::cast_slice_mut::<T, u8>(&mut values).copy_from_slice(&geometry_bytes[array_place.offset..end_byte]);
    Ok(values)
}

/// Each vertex gets the mean of its triangles' normals, by their size.
fn normals_from_faces(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut normal_sums = vec![Vec3::ZERO; positions.len()];
    for vertex_indices in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|corner_index| Vec3::from(positions[vertex_indices[corner_index] as usize]));
        let triangle_normal = (b - a).cross(c - a);
        for &corner_index in vertex_indices {
            normal_sums[corner_index as usize] += triangle_normal;
        }
    }
    normal_sums
        .into_iter()
        .map(|normal_sum| normal_sum.normalize_or(Vec3::Z).into())
        .collect()
}
