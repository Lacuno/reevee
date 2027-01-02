//! An object whose matrix mirrors shows a copy of its mesh with every triangle wound the other way round. In the world,
//! where the renderer reads a triangle's side from its winding, that is Blender's front again: for the light, the
//! culling and the light's points alike.
use super::*;

fn has_mirroring_matrix(matrix: &Matrix) -> bool {
    let columns = [0, 4, 8, 1, 5, 9, 2, 6, 10].map(|matrix_entry| matrix[matrix_entry] as f64);
    glam::DMat3::from_cols_array(&columns).determinant() < 0.0
}

struct MirroredCopies<'a> {
    meshes: &'a mut Vec<Mesh>,
    /// the turned copy of a mesh
    copy_of_mesh: HashMap<usize, usize>,
}

impl MirroredCopies<'_> {
    fn turned_copy_of(&mut self, mesh_index: usize) -> usize {
        *self.copy_of_mesh.entry(mesh_index).or_insert_with(|| {
            let mut turned_mesh = self.meshes[mesh_index].clone();
            turned_mesh
                .indices
                .chunks_exact_mut(3)
                .for_each(|vertex_indices| vertex_indices.swap(1, 2));
            turned_mesh.is_mirrored = true;
            turned_mesh.name += " (mirrored)";
            self.meshes.push(turned_mesh);
            self.meshes.len() - 1
        })
    }
}

pub(super) fn give_mirrored_objects_turned_meshes(
    description: &SceneDescription,
    meshes: &mut Vec<Mesh>,
    mesh_of_object: &mut [Option<usize>],
    tracks: &mut [FrameTrack],
) {
    let original_mesh_of_object = mesh_of_object.to_vec();
    let mut mirrored_copies = MirroredCopies {
        meshes,
        copy_of_mesh: HashMap::new(),
    };
    let is_mirrored: Vec<bool> = description
        .objects
        .iter()
        .map(|object| has_mirroring_matrix(&object.matrix))
        .collect();
    for (shown_mesh, _) in mesh_of_object
        .iter_mut()
        .zip(&is_mirrored)
        .filter(|(_, is_mirrored)| **is_mirrored)
    {
        *shown_mesh = shown_mesh.map(|mesh_index| mirrored_copies.turned_copy_of(mesh_index));
    }
    let object_changes = tracks.iter_mut().flat_map(|track| &mut track.objects);
    for object_change in object_changes.filter(|object_change| object_change.object_index < is_mirrored.len()) {
        let is_usually_mirrored = is_mirrored[object_change.object_index];
        let is_mirrored_now = object_change
            .matrix
            .as_ref()
            .map_or(is_usually_mirrored, has_mirroring_matrix);
        if object_change.mesh_index.is_some() || is_mirrored_now != is_usually_mirrored {
            let shown_mesh = object_change
                .mesh_index
                .filter(|&mesh_index| mesh_index < description.meshes.len())
                .or(original_mesh_of_object[object_change.object_index]);
            object_change.mesh_index = if is_mirrored_now {
                shown_mesh.map(|mesh_index| mirrored_copies.turned_copy_of(mesh_index))
            } else {
                shown_mesh
            };
        }
    }
}
