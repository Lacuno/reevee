//! The graphs of a scene's materials, with what tracks.json changes in them.
use super::*;
use crate::scene::{FrameTrack, Scene};
use std::collections::BTreeSet;

/// None: the scene has no graphs, or `uses_descriptions` asks for the plain descriptions. A scene where only some
/// materials have a graph is an error: a plain description beside graphs would lose the haze and the patterns without a
/// word.
pub(crate) fn compile_graphs(scene: &Scene, uses_descriptions: bool) -> Result<Option<CompiledGraphs>, String> {
    let descriptions = &scene.description.materials;
    if uses_descriptions || descriptions.iter().all(|description| description.graph.is_none()) {
        return Ok(None);
    }
    let names_without_graph: Vec<&str> = descriptions
        .iter()
        .filter(|description| description.graph.is_none())
        .map(|description| description.name.as_str())
        .collect();
    if !names_without_graph.is_empty() {
        return Err(format!(
            "materials without a graph beside others with one: {}",
            names_without_graph.join(", ")
        ));
    }
    let mut track_keys_of_materials: Vec<BTreeSet<String>> = vec![BTreeSet::new(); descriptions.len()];
    for track in &scene.tracks {
        collect_track_keys(scene, track, &mut track_keys_of_materials)?;
    }
    let materials_to_compile: Vec<MaterialToCompile> = descriptions
        .iter()
        .zip(track_keys_of_materials)
        .map(|(description, track_keys)| MaterialToCompile {
            name: &description.name,
            graph: description.graph.as_ref().unwrap(),
            image_count: scene.textures.len(),
            track_keys: track_keys.into_iter().collect(),
        })
        .collect();
    compile_materials(&materials_to_compile)
        .map(Some)
        .map_err(|error| format!("material graphs:\n{error}"))
}

fn collect_track_keys(
    scene: &Scene,
    track: &FrameTrack,
    track_keys_of_materials: &mut [BTreeSet<String>],
) -> Result<(), String> {
    let descriptions = &scene.description.materials;
    for (material_index, material_change) in &track.materials {
        let Some(description) = descriptions.get(*material_index) else {
            return Err(format!(
                "tracks.json, frame {}: material {material_index} of {}",
                track.frame_number,
                descriptions.len()
            ));
        };
        if material_change.get("graph").is_some_and(|graph| !graph.is_null()) {
            return Err(format!(
                "tracks.json, frame {}: material '{}' changes its whole graph; only values (graph_set) can change \
                 per frame",
                track.frame_number, description.name
            ));
        }
        let changed_values = material_change
            .get("graph_set")
            .and_then(|changed_values| changed_values.as_object());
        track_keys_of_materials[*material_index].extend(
            changed_values
                .into_iter()
                .flatten()
                .map(|(track_key, _)| track_key.clone()),
        );
    }
    Ok(())
}

/// `reevee shaders SCENE...`: do the materials of these scenes compile, and how many different programs are they?
pub fn print_shader_report(scene_folders: &[String]) -> Result<(), String> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    let metal_device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    let mut program_sources: Vec<String> = vec![];
    let mut all_shapes: BTreeSet<String> = BTreeSet::new();
    for scene_folder in scene_folders {
        let scene = Scene::load(std::path::Path::new(scene_folder))?;
        let Some(compiled_graphs) = compile_graphs(&scene, false)? else {
            println!("{scene_folder}: no graphs");
            continue;
        };
        let program_index = match program_sources
            .iter()
            .position(|program_source| *program_source == compiled_graphs.metal_source)
        {
            Some(known_index) => known_index,
            None => {
                let program_source = format!(
                    "{}{NODES_METAL}\n{}",
                    compiled_graphs.define_lines, compiled_graphs.metal_source
                );
                let program_source = objc2_foundation::NSString::from_str(&program_source);
                metal_device
                    .newLibraryWithSource_options_error(&program_source, None)
                    .map_err(|error| {
                        let error = error.localizedDescription();
                        format!("{scene_folder}: the materials do not compile: {error}")
                    })?;
                program_sources.push(compiled_graphs.metal_source.clone());
                program_sources.len() - 1
            }
        };
        all_shapes.extend(compiled_graphs.step_lists.iter().map(StepList::shape));
        println!(
            "{scene_folder}: {} materials, {} functions, {} parameters, {} KB, program {program_index}; functions in all scenes \
             so far: {}",
            compiled_graphs.materials.len(),
            compiled_graphs.function_count,
            compiled_graphs.parameters.len(),
            compiled_graphs.metal_source.len() / 1024,
            all_shapes.len()
        );
    }
    println!(
        "{} scenes, {} different programs",
        scene_folders.len(),
        program_sources.len()
    );
    Ok(())
}
