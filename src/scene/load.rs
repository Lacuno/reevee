//! Reads a scene's folder and checks what it says: names become numbers, odd things become warnings, wrong ones an
//! error.
use super::tracks_file::{IndexByName, read_tracks};
use super::*;

impl Scene {
    pub fn load(scene_folder: &Path) -> Result<Scene, String> {
        let scene_text = std::fs::read_to_string(scene_folder.join("scene.json"))
            .map_err(|error| format!("{}: {error}", scene_folder.join("scene.json").display()))?;
        let description: SceneDescription =
            serde_json::from_str(&scene_text).map_err(|error| format!("scene.json: {error}"))?;
        let mut warnings = Vec::new();
        if description.version != 0 {
            warnings.push(format!("scene.json version {} (reader is v0)", description.version));
        }
        let mut meshes = geometry_file::read_meshes(scene_folder, &description, &mut warnings)?;
        let index_by_name = IndexByName::new(&description);
        let is_known_mesh = |&mesh_index: &usize| mesh_index < meshes.len();
        let is_known_material = |&material_index: &usize| material_index < description.materials.len();
        let mut mesh_of_object: Vec<Option<usize>> = description
            .objects
            .iter()
            .map(|object| index_of_reference(&object.mesh, &index_by_name.meshes).filter(is_known_mesh))
            .collect();
        let materials_of_object = description
            .objects
            .iter()
            .map(|object| {
                let slots = object.materials.iter();
                slots
                    .map(|material| index_of_reference(material, &index_by_name.materials).filter(is_known_material))
                    .collect()
            })
            .collect();
        let textures = read_textures(scene_folder, &description.textures, &mut warnings);
        let texture_by_file = description
            .textures
            .iter()
            .enumerate()
            .map(|(texture_index, texture)| (texture.file.clone(), texture_index))
            .collect();
        let mut tracks = read_tracks(scene_folder, &index_by_name, &mut warnings)?;
        mirrored_meshes::give_mirrored_objects_turned_meshes(
            &description,
            &mut meshes,
            &mut mesh_of_object,
            &mut tracks,
        );
        let sky = description.world.sky.as_ref().and_then(|file_name| {
            read_exr(&scene_folder.join(file_name))
                .inspect_err(|error| warnings.push(format!("sky: {error} (no sky)")))
                .ok()
        });
        let color_table = description.color.lut.as_ref().and_then(|file_name| {
            read_color_table(&scene_folder.join(file_name), &description.color.shaper)
                .inspect_err(|error| warnings.push(format!("LUT: {error} (plain sRGB used)")))
                .ok()
        });
        let scene_json: Value = serde_json::from_str(&scene_text).map_err(|error| format!("scene.json: {error}"))?;
        check_numbers_are_sane(&scene_json, "scene.json")?;
        let material_json = scene_json["materials"].as_array().cloned().unwrap_or_default();
        Ok(Scene {
            description,
            meshes,
            mesh_of_object,
            materials_of_object,
            textures,
            texture_index_by_file: texture_by_file,
            tracks,
            sky,
            color_table,
            warnings,
            material_json,
        })
    }

    /// -1: none.
    pub fn texture_index_of(&self, texture: &Option<Reference>) -> i32 {
        index_of_reference(texture, &self.texture_index_by_file)
            .filter(|&texture_index| texture_index < self.textures.len())
            .map_or(-1, |texture_index| texture_index as i32)
    }
}

fn index_of_reference(reference: &Option<Reference>, index_by_name: &HashMap<String, usize>) -> Option<usize> {
    match reference.as_ref()? {
        Reference::Number(known_index) | Reference::Slot { tex: known_index } => Some(*known_index),
        Reference::Name(name) => index_by_name.get(name).copied(),
    }
}

/// Every number fits a 32-bit float and is one that a scene can hold (below 1e12); anything else is an error with its
/// place.
pub(super) fn check_numbers_are_sane(json: &Value, json_path: &str) -> Result<(), String> {
    let is_sane = |number: &serde_json::Number| number.as_f64().is_some_and(|x| x.abs() < 1e12);
    // (the place is written down only for what may be wrong: geometry has millions of numbers)
    let may_be_wrong = |json: &Value| match json {
        Value::Number(number) => !is_sane(number),
        Value::Array(_) | Value::Object(_) => true,
        _ => false,
    };
    match json {
        Value::Number(number) if !is_sane(number) => Err(format!("{json_path}: {number} is not a sane number")),
        Value::Array(entries) => entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| may_be_wrong(entry))
            .try_for_each(|(entry_index, entry)| check_numbers_are_sane(entry, &format!("{json_path}[{entry_index}]"))),
        Value::Object(fields) => fields
            .iter()
            .filter(|(_, entry)| may_be_wrong(entry))
            .try_for_each(|(field_name, entry)| check_numbers_are_sane(entry, &format!("{json_path}.{field_name}"))),
        _ => Ok(()),
    }
}
