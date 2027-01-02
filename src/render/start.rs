//! The start of a run, once: reads the scene, splits big triangles, turns the material graphs into shader code, starts
//! the shader compiler and puts everything on the GPU. In: the options. Out: `LoadedScene`. No picture and no light yet: the
//! shot's instances and light points follow in shot.rs.
use super::*;

/// Number of a material or lamp -> the names of its values that change in the shot.
pub(super) type ChangingValues = std::collections::BTreeMap<usize, std::collections::BTreeSet<String>>;

/// What the start leaves for the shot: the scene, the GPU with the scene on it, and what of the light changes in the
/// shot.
pub(super) struct LoadedScene {
    pub(super) run_started_at: Instant,
    pub(super) scene: Scene,
    pub(super) gpu: Gpu,
    /// size of the pictures in pixels
    pub(super) width: u32,
    pub(super) height: u32,
    /// camera samples per pixel
    pub(super) sample_count: usize,
    pub(super) load_ms: f64,
    pub(super) upload_ms: f64,

    // ---- geometry: all meshes one after the other
    pub(super) vertex_count: usize,
    pub(super) index_count: usize,
    pub(super) triangle_count: usize,
    pub(super) position_buffer: GpuBuffer,
    pub(super) normal_buffer: GpuBuffer,
    pub(super) uv_buffer: GpuBuffer,
    pub(super) index_buffer: GpuBuffer,
    /// per triangle: which of its object's material slots it shows
    pub(super) triangle_material_slots: Vec<u16>,
    pub(super) mesh_records: Vec<MeshRecord>,
    /// per mesh: first vertex, first index, number of triangles
    pub(super) mesh_geometries: Vec<Geometry>,
    /// every mesh attribute that a material reads; "uv:NAME" for a UV map
    pub(super) attribute_names: Vec<String>,
    pub(super) attribute_value_count: usize,
    /// smallest and largest value of each attribute in the whole scene; none for a UV map
    pub(super) attribute_ranges: Vec<Option<(f32, f32)>>,
    /// per mesh and attribute: where its values start and how many numbers each has
    pub(super) attribute_layout_table: Vec<[u32; 2]>,
    pub(super) attribute_value_buffer: GpuBuffer,
    pub(super) attribute_layout_table_buffer: GpuBuffer,

    // ---- materials and textures
    pub(super) material_graphs: Option<crate::graph::CompiledGraphs>,
    /// what the shader compiler may count on: for the pictures, and for the light passes
    pub(super) compiled_flags_of_libraries: [CompiledFlags; 2],
    /// glass that bends what is behind it
    pub(super) bending_glass: Option<crate::solid_glass::SolidGlass>,
    /// the grey material of a slot without one
    pub(super) default_material: u32,
    pub(super) unanimated_materials: MaterialSet,
    pub(super) material_buffer: GpuBuffer,
    pub(super) unanimated_parameters: Vec<[f32; 4]>,
    pub(super) parameter_buffer: GpuBuffer,
    pub(super) light_parameter_buffer: GpuBuffer,
    pub(super) textures: Vec<GpuTexture>,
    /// one white pixel, where a shader wants a texture and there is none; kept so that its id stays valid
    pub(super) _white_texture: GpuTexture,
    pub(super) texture_ids: Vec<u64>,
    pub(super) texture_table_buffer: GpuBuffer,
    pub(super) reflectance_table_buffer: GpuBuffer,
    pub(super) color_table_texture: GpuTexture,
    pub(super) color_table_size: f32,
    pub(super) color_shaper: [f32; 4],

    // ---- sky, sun and lamps as scene.json has them
    pub(super) sky_hash: Checksum,
    pub(super) sky_texture: GpuTexture,
    /// the sky at 256 x 128, for the light passes
    pub(super) sky_light_texture: GpuTexture,
    pub(super) sun_index: Option<usize>,
    pub(super) sun: Sun,
    pub(super) ambient_light: [f32; 4],
    pub(super) haze_color: [f32; 4],
    pub(super) haze_distance: f32,
    pub(super) shader_flags: u32,
    pub(super) lamps_and_changes: LampsAndChanges,
}

/// Material records as the shaders read them, and per material whether light can pass it.
#[derive(Clone)]
pub(super) struct MaterialSet {
    pub(super) records: Vec<MaterialRecord>,
    pub(super) lets_light_through: Vec<bool>,
}

/// Which lamps and materials change in the shot, and how their light is stored.
pub(super) struct LampsAndChanges {
    /// the lamps that can ever give light, without the sun
    pub(super) lamps_that_can_shine: Vec<usize>,
    pub(super) changing_materials: ChangingValues,
    /// lamps of which only strength, colour or visibility changes
    pub(super) lights_changing_strength_only: Vec<usize>,
    /// materials that only shine more or less
    pub(super) materials_changing_emission_only: Vec<usize>,
    /// lamps whose light at strength 1 has a slot (a buffer) of its own, so that each frame only adds it up
    pub(super) lights_with_own_slot: Vec<usize>,
    pub(super) lamp_slot_count: usize,
    /// with lamps that change by one common factor and share a slot: the entry of `scene.tracks` where they are
    /// brightest
    pub(super) lamp_group_brightest_track: Option<usize>,
}

impl LoadedScene {
    pub(super) fn positions(&self) -> &[[f32; 3]] {
        Gpu::read_buffer(&self.position_buffer, self.vertex_count)
    }
    pub(super) fn normals(&self) -> &[[f32; 3]] {
        Gpu::read_buffer(&self.normal_buffer, self.vertex_count)
    }
    pub(super) fn uvs(&self) -> &[[f32; 2]] {
        Gpu::read_buffer(&self.uv_buffer, self.vertex_count)
    }
    pub(super) fn indices(&self) -> &[u32] {
        Gpu::read_buffer(&self.index_buffer, self.index_count)
    }
    pub(super) fn attribute_values(&self) -> &[f32] {
        Gpu::read_buffer(&self.attribute_value_buffer, self.attribute_value_count)
    }
    /// The compiled graph of a material, and the names of all attributes.
    pub(super) fn graph_and_attributes_of(&self, material_index: usize) -> GraphOfMaterial<'_> {
        graph_and_attributes_of(&self.material_graphs, &self.attribute_names, material_index)
    }
    /// The material has no record in scene.json, so its graph tells what it looks like.
    pub(super) fn has_graph_alone(&self, material_index: usize) -> bool {
        has_graph_alone(&self.scene, &self.material_graphs, material_index)
    }
    /// Logs how much GPU memory is in use (with --timing).
    pub(super) fn log_memory(&self, step_name: &str) {
        crate::memory_book::print_memory(step_name, &self.gpu.device);
    }
    pub(super) fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

type GraphOfMaterial<'a> = Option<(&'a crate::graph::CompiledMaterial, &'a [String])>;
fn graph_and_attributes_of<'a>(
    compiled_graphs: &'a Option<crate::graph::CompiledGraphs>,
    attribute_names: &'a [String],
    material_index: usize,
) -> GraphOfMaterial<'a> {
    compiled_graphs
        .as_ref()
        .map(|compiled_graphs| (&compiled_graphs.materials[material_index], attribute_names))
}
fn has_graph_alone(
    scene: &Scene,
    compiled_graphs: &Option<crate::graph::CompiledGraphs>,
    material_index: usize,
) -> bool {
    compiled_graphs.is_some()
        && scene.material_json.get(material_index).is_some_and(|material_json| {
            material_json.get("emission").is_none() && material_json.get("base_color").is_none()
        })
}

pub(super) fn load_and_upload_scene(options: &Options) -> Result<LoadedScene, String> {
    let run_started_at = Instant::now();
    crate::profiler::start_phase("read the scene files");
    let mut scene = load_scene(options)?;
    crate::profiler::start_phase("split big triangles");
    split_big_triangles(&mut scene);
    let load_ms = run_started_at.elapsed().as_secs_f64() * 1e3;
    print_warnings(&scene);
    // the images are freed once they are textures (230 MB in a large scene)
    let (sky_image, color_table) = (scene.sky.take(), scene.color_table.take());
    let (has_sky, has_color_table) = (sky_image.is_some(), color_table.is_some());
    let (width, height) = options
        .resolution
        .unwrap_or((scene.description.res[0].max(1), scene.description.res[1].max(1)));
    let sample_count_in_scene = if scene.description.samples > 0 {
        scene.description.samples
    } else {
        16
    };
    let sample_count = options.sample_count.unwrap_or(sample_count_in_scene).clamp(1, 256) as usize;

    crate::profiler::start_phase("material graphs to shader code");
    let (material_graphs, attribute_names) = compile_material_graphs(&scene, options)?;
    crate::profiler::start_phase("shader compile: library");
    let (gpu, compiled_flags_of_libraries, bending_glass) =
        start_shader_compiler(&scene, options, material_graphs.as_ref(), has_sky, sample_count)?;

    let upload_started_at = Instant::now();
    crate::memory_book::start_watching(&gpu.device);
    crate::memory_book::print_memory("start", &gpu.device);
    crate::profiler::start_phase("geometry and textures to the GPU");
    let geometry_on_gpu = upload_geometry(&gpu, &mut scene);
    let unanimated_materials = material_records(&scene, &material_graphs, &attribute_names);
    let default_material = unanimated_materials.records.len() as u32 - 1;
    let textures = upload_textures(&gpu, &mut scene, options.light_folder.is_some());
    let white_texture = gpu.new_texture(1, 1, Pixels::Bytes(&[255; 4]), false);
    let mut texture_ids: Vec<u64> = textures.iter().map(Gpu::resource_id).collect();
    if texture_ids.is_empty() {
        texture_ids.push(Gpu::resource_id(&white_texture));
    }
    let sky_on_gpu = upload_sky(&gpu, sky_image, &white_texture);
    let (color_table_texture, color_table_size, color_shaper) = upload_color_table(&gpu, color_table);
    let material_buffer = gpu.new_buffer_with(&unanimated_materials.records);
    let texture_table_buffer = gpu.new_buffer_with(&texture_ids);
    let reflectance_table_buffer = gpu.new_buffer_with(&make_reflectance_table());
    let attributes_on_gpu = upload_attributes(&gpu, &mut scene, &attribute_names);
    let unanimated_parameters: Vec<[f32; 4]> = material_graphs
        .as_ref()
        .map(|compiled_graphs| compiled_graphs.parameters.clone())
        .unwrap_or(vec![[0.0; 4]]);
    let parameter_buffer = gpu.new_buffer_with(&unanimated_parameters);
    let light_parameter_buffer = gpu.new_buffer_with(&unanimated_parameters);
    let upload_ms = upload_started_at.elapsed().as_secs_f64() * 1e3;
    crate::memory_book::print_memory("buffers and textures", &gpu.device);

    crate::profiler::start_phase("lights and stage tables");
    let sun_index = find_sun_index(&scene);
    let sun = sun_index.map(|light_index| Sun::of(&scene.description.lights[light_index]));
    let lamps_and_changes = find_lamp_changes(&scene, &material_graphs, options, sun_index);
    print_lamp_counts(&scene, &lamps_and_changes.lamps_that_can_shine, sun_index);
    let world = &scene.description.world;
    let ambient_light = world.ambient.map(|ambient_color| {
        let ambient_strength = world.ambient_strength.unwrap_or(1.0);
        [
            ambient_color[0] * ambient_strength,
            ambient_color[1] * ambient_strength,
            ambient_color[2] * ambient_strength,
            0.0,
        ]
    });
    let (haze_color, haze_distance) = world.haze.as_ref().map_or(([0f32; 4], 1.0), |haze| {
        let [red, green, blue] = [0, 1, 2].map(|channel| haze.color[channel] * haze.strength);
        ([red, green, blue, haze.max], haze.dist.max(1e-3))
    });
    let shader_flags = shader_flags_of_run(&scene, options, sun.is_some(), has_sky, has_color_table);
    let sun = sun.unwrap_or(Sun {
        irradiance: [0f32; 4],
        direction: [0f32, 0.0, 1.0, 0.0],
        radius_tangent: 0f32,
    });
    Ok(LoadedScene {
        run_started_at,
        scene,
        gpu,
        width,
        height,
        sample_count,
        load_ms,
        upload_ms,
        vertex_count: geometry_on_gpu.vertex_count,
        index_count: geometry_on_gpu.index_count,
        triangle_count: geometry_on_gpu.triangle_count,
        position_buffer: geometry_on_gpu.position_buffer,
        normal_buffer: geometry_on_gpu.normal_buffer,
        uv_buffer: geometry_on_gpu.uv_buffer,
        index_buffer: geometry_on_gpu.index_buffer,
        triangle_material_slots: geometry_on_gpu.triangle_material_slots,
        mesh_records: geometry_on_gpu.mesh_records,
        mesh_geometries: geometry_on_gpu.mesh_geometries,
        attribute_names,
        attribute_value_count: attributes_on_gpu.value_count,
        attribute_ranges: attributes_on_gpu.value_ranges,
        attribute_layout_table: attributes_on_gpu.layout_table,
        attribute_value_buffer: attributes_on_gpu.value_buffer,
        attribute_layout_table_buffer: attributes_on_gpu.layout_table_buffer,
        material_graphs,
        compiled_flags_of_libraries,
        bending_glass,
        default_material,
        unanimated_materials,
        material_buffer,
        unanimated_parameters,
        parameter_buffer,
        light_parameter_buffer,
        textures,
        _white_texture: white_texture,
        texture_ids,
        texture_table_buffer,
        reflectance_table_buffer,
        color_table_texture,
        color_table_size,
        color_shaper,
        sky_hash: sky_on_gpu.hash,
        sky_texture: sky_on_gpu.texture,
        sky_light_texture: sky_on_gpu.light_texture,
        sun_index,
        sun,
        ambient_light: ambient_light.unwrap_or([0f32; 4]),
        haze_color,
        haze_distance,
        shader_flags,
        lamps_and_changes,
    })
}

/// Reads scene.json, tracks.json and their files; takes out what --hide names.
fn load_scene(options: &Options) -> Result<Scene, String> {
    let mut scene = Scene::load(&options.scene_folder)?;
    for object_name in &options.hidden_objects {
        let hidden_object_indices: Vec<usize> = scene
            .description
            .objects
            .iter()
            .enumerate()
            .filter(|(_, object)| object.name == *object_name)
            .map(|(object_index, _)| object_index)
            .collect();
        if hidden_object_indices.is_empty() {
            return Err(format!("--hide: no object {object_name}"));
        }
        for object_index in hidden_object_indices {
            scene.mesh_of_object[object_index] = None;
            scene.description.objects[object_index].visible = false;
            for track in &mut scene.tracks {
                track
                    .objects
                    .retain(|object_change| object_change.object_index != object_index);
            }
        }
    }
    Ok(scene)
}

/// Splits big triangles (a ground plane) evenly, so that the light points near the subject can lie about 4 cm apart
/// (at most 128 rows of points fit on a triangle). An even split of a whole mesh shares the midpoints: no cracks.
fn split_big_triangles(scene: &mut Scene) {
    let mut largest_scale_of_mesh = vec![0f32; scene.meshes.len()];
    let mut is_mesh_seen_by_camera = vec![false; scene.meshes.len()];
    for (object_index, object) in scene.description.objects.iter().enumerate() {
        if let Some(mesh_index) = scene.mesh_of_object[object_index] {
            is_mesh_seen_by_camera[mesh_index] |= object.visible_camera;
            let rotation_and_scale = rotation_and_scale_of(&object.matrix);
            largest_scale_of_mesh[mesh_index] = largest_scale_of_mesh[mesh_index].max(
                rotation_and_scale
                    .x_axis
                    .length()
                    .max(rotation_and_scale.y_axis.length())
                    .max(rotation_and_scale.z_axis.length()),
            );
        }
    }
    // for tests: shortest edge that is split (in metres), largest mesh, most triangles a mesh may get
    let unsplit_edge_limit = number_from_environment("REEVEE_SPLIT_EDGE", 4.0);
    let splittable_mesh_size_limit = number_from_environment("REEVEE_SPLIT_TRIS", 4096.0) as usize;
    let triangle_limit_after_split = number_from_environment("REEVEE_SPLIT_BUDGET", 200_000.0) as usize;
    for (mesh_index, mesh) in scene.meshes.iter_mut().enumerate() {
        let triangle_count = mesh.indices.len() / 3;
        let longest_edge = (0..triangle_count)
            .map(|triangle_index| {
                let (first_corner, second_corner, third_corner) = (
                    Vec3::from(mesh.positions[mesh.indices[triangle_index * 3] as usize]),
                    Vec3::from(mesh.positions[mesh.indices[triangle_index * 3 + 1] as usize]),
                    Vec3::from(mesh.positions[mesh.indices[triangle_index * 3 + 2] as usize]),
                );
                (second_corner - first_corner)
                    .length()
                    .max((third_corner - second_corner).length())
                    .max((first_corner - third_corner).length())
            })
            .fold(0f32, f32::max)
            * largest_scale_of_mesh[mesh_index];
        let mut split_count = 0;
        while is_mesh_seen_by_camera[mesh_index]
            && triangle_count <= splittable_mesh_size_limit
            && longest_edge / (1u32 << split_count) as f32 > unsplit_edge_limit
            && split_count < 7
            && triangle_count * 4usize.pow(split_count + 1) <= triangle_limit_after_split
        {
            split_count += 1;
        }
        if split_count > 0 {
            for _ in 0..split_count {
                split_triangles(mesh);
            }
            eprintln!(
                "mesh '{}': {} big triangles (max edge {:.1} m) split {}x -> {}",
                mesh.name,
                triangle_count,
                longest_edge,
                split_count,
                mesh.indices.len() / 3
            );
        }
    }
}

fn print_warnings(scene: &Scene) {
    for warning in scene.warnings.iter().take(20) {
        eprintln!("warn: {warning}");
    }
    if scene.warnings.len() > 20 {
        eprintln!("warn: ... {} more", scene.warnings.len() - 20);
    }
}

/// The material graphs as Metal source, and every attribute they read. What this build does not know is an error here,
/// before anything is rendered.
fn compile_material_graphs(
    scene: &Scene,
    options: &Options,
) -> Result<(Option<crate::graph::CompiledGraphs>, Vec<String>), String> {
    let compiled_graphs = compile_graphs(&scene, options.ignores_material_graphs)?;
    let mut attribute_names: Vec<String> = Vec::new();
    for material in compiled_graphs
        .iter()
        .flat_map(|graphs_of_scene| &graphs_of_scene.materials)
    {
        for attribute in &material.attributes {
            if !attribute_names.contains(attribute) {
                attribute_names.push(attribute.clone());
            }
        }
        for note in &material.notes {
            eprintln!("note: material '{}': {note}", material.name);
        }
    }
    if let Some(compiled_graphs) = &compiled_graphs {
        check_attributes_exist(scene, compiled_graphs)?;
        eprintln!(
            "graphs: {} materials -> {} functions, {} parameters, attributes {:?}",
            compiled_graphs.materials.len(),
            compiled_graphs.function_count,
            compiled_graphs.parameters.len(),
            attribute_names
        );
    }
    Ok((compiled_graphs, attribute_names))
}

/// Every attribute that a material reads must be on every mesh that shows the material, in any frame. Blender would
/// read 0 without a word; here it means that something was renamed or lost on the way.
fn check_attributes_exist(scene: &Scene, compiled_graphs: &crate::graph::CompiledGraphs) -> Result<(), String> {
    let check_mesh = |mesh_index: usize, material_slots: &[Option<usize>], object_name: &str| -> Result<(), String> {
        let Some(mesh) = scene.meshes.get(mesh_index) else {
            return Ok(());
        };
        for material in material_slots
            .iter()
            .flatten()
            .filter_map(|&material_index| compiled_graphs.materials.get(material_index))
        {
            for attribute_name in &material.attributes {
                let mesh_has_attribute = mesh
                    .attributes
                    .iter()
                    .any(|mesh_attribute| mesh_attribute.name == *attribute_name)
                    || attribute_name
                        .strip_prefix("uv:")
                        .is_some_and(|uv_name| mesh.uv_map_name.as_deref() == Some(uv_name));
                if !mesh_has_attribute {
                    return Err(format!(
                        "mesh '{}' (object '{object_name}') has no {} that material '{}' reads",
                        mesh.name,
                        attribute_name
                            .strip_prefix("uv:")
                            .map_or(format!("attribute '{attribute_name}'"), |uv_name| format!(
                                "UV map '{uv_name}'"
                            )),
                        material.name
                    ));
                }
            }
        }
        Ok(())
    };
    for (object_index, object) in scene.description.objects.iter().enumerate() {
        if let Some(mesh_index) = scene.mesh_of_object[object_index] {
            check_mesh(mesh_index, &scene.materials_of_object[object_index], &object.name)?;
        }
    }
    for object_change in scene.tracks.iter().flat_map(|track| &track.objects) {
        if let (Some(mesh_index), true) = (
            object_change
                .mesh_index
                .or(scene.mesh_of_object.get(object_change.object_index).copied().flatten()),
            object_change.object_index < scene.description.objects.len(),
        ) {
            check_mesh(
                mesh_index,
                object_change
                    .materials
                    .as_ref()
                    .unwrap_or(&scene.materials_of_object[object_change.object_index]),
                &scene.description.objects[object_change.object_index].name,
            )?;
        }
    }
    Ok(())
}

/// Starts compiling the shaders with everything that the scene leaves out switched off.
/// Out: the GPU, the switches for pictures and light passes, and the glass that bends what is behind it.
fn start_shader_compiler(
    scene: &Scene,
    options: &Options,
    compiled_graphs: Option<&crate::graph::CompiledGraphs>,
    has_sky: bool,
    sample_count: usize,
) -> Result<(Gpu, [CompiledFlags; 2], Option<crate::solid_glass::SolidGlass>), String> {
    let description = &scene.description;
    let has_lamp_to_mirror = description
        .lights
        .iter()
        .any(|light| light.glossy && light.visible && light.kind.eq_ignore_ascii_case("AREA"));
    let rough_mirror_reason = if has_lamp_to_mirror {
        Some("an area lamp's shine")
    } else {
        crate::rough_mirrors::first_rough_mirror(&scene, options.mirror_roughness_limit)
    };
    if options.prints_timing {
        eprintln!(
            "rough mirrors: {}",
            rough_mirror_reason.map_or("none, their work is left out".to_string(), |mirror_reason| format!(
                "possible ({mirror_reason})"
            ))
        );
    }
    let compiled_flags_of_libraries = flags_to_compile(description, options, has_sky, rough_mirror_reason.is_some());
    // A lamp that is seen in part gets 64 points instead of 16 in scenes of few lamps: there the 16 steps of one lamp's
    // soft shadow show, and the rays are few. REEVEE_SOFT=0 or 1 sets it for tests.
    let lamp_count = description
        .lights
        .iter()
        .filter(|light| !light.kind.eq_ignore_ascii_case("SUN"))
        .count();
    let smooth_lamp_count =
        std::env::var("REEVEE_SOFT").map_or((1..=SMOOTH_LAMP_LIMIT).contains(&lamp_count), |setting| setting == "1");
    let smooth_lamp_count = if smooth_lamp_count {
        lamp_count.clamp(1, SMOOTH_LAMP_LIMIT)
    } else {
        0
    };
    let bending_glass = if options.has_debug_word("no-bend") {
        None
    } else {
        crate::solid_glass::find_solid_glass(
            &scene,
            &(0..description.materials.len())
                .map(|material_index| {
                    compiled_graphs
                        .as_ref()
                        .and_then(|compiled_graphs| compiled_graphs.materials.get(material_index))
                        .map_or(
                            description.materials[material_index].transmission > 0.0,
                            |material_graph| material_graph.may_transmit,
                        )
                })
                .collect::<Vec<_>>(),
        )
    };
    let only_lamps_change = scene.tracks.iter().any(|track| !track.lights.is_empty())
        && scene
            .tracks
            .iter()
            .all(|track| track.materials.is_empty() && track.objects == scene.tracks[0].objects);
    let kernel_needs = gpu::KernelNeeds {
        uses_lean_way: options.uses_lean_way,
        shades_all_samples: !options.allows_quick_way(sample_count),
        makes_tween_frames: options.tween_group > 1,
        writes_linear_pictures: options.writes_exr,
        lamps_have_own_buffers: only_lamps_change,
    };
    let shader_source = gpu::ShaderSource {
        common_code: include_str!(concat!(env!("OUT_DIR"), "/reevee.metal")),
        material_code: compiled_graphs.as_ref().map(|compiled_graphs| {
            format!(
                "{}{}\n{}",
                compiled_graphs.define_lines,
                crate::graph::NODES_METAL,
                compiled_graphs.metal_source
            )
        }),
        define_lines: compiled_flags_of_libraries.map(|library_flags| library_flags.define_lines()),
        has_bending_glass: bending_glass.is_some(),
        smooth_lamp_count,
        mirrors_show_lamps: has_lamp_to_mirror,
        has_lamps_without_bounces: description.lights.iter().any(|light| !light.bounces),
    };
    let gpu = Gpu::new(shader_source, kernel_needs)?;
    Ok((gpu, compiled_flags_of_libraries, bending_glass))
}

/// All meshes in the GPU's buffers, one after the other.
struct GeometryOnGpu {
    vertex_count: usize,
    index_count: usize,
    triangle_count: usize,
    position_buffer: GpuBuffer,
    normal_buffer: GpuBuffer,
    uv_buffer: GpuBuffer,
    index_buffer: GpuBuffer,
    triangle_material_slots: Vec<u16>,
    mesh_records: Vec<MeshRecord>,
    mesh_geometries: Vec<Geometry>,
}

/// Writes the meshes straight into the GPU's buffers. The CPU reads them there as well (one memory), so no second copy
/// stays in Rust, and normals and uvs leave the meshes.
fn upload_geometry(gpu: &Gpu, scene: &mut Scene) -> GeometryOnGpu {
    let vertex_count: usize = scene.meshes.iter().map(|mesh| mesh.positions.len()).sum();
    let index_count: usize = scene.meshes.iter().map(|mesh| mesh.indices.len()).sum();
    let position_buffer = gpu.new_shared_buffer(vertex_count * 12);
    let normal_buffer = gpu.new_shared_buffer(vertex_count * 12);
    let uv_buffer = gpu.new_shared_buffer(vertex_count * 8);
    let index_buffer = gpu.new_shared_buffer(index_count * 4);
    let mut triangle_material_slots: Vec<u16> = Vec::with_capacity(index_count / 3 + 1);
    crate::memory_book::print_memory("scene loaded", &gpu.device);
    let mut mesh_records: Vec<MeshRecord> = Vec::new();
    let mut mesh_geometries = Vec::new();
    let (mut next_vertex, mut next_index) = (0, 0);
    for mesh in &mut scene.meshes {
        let mesh_record = MeshRecord {
            first_vertex: next_vertex as u32,
            first_index: next_index as u32,
            first_triangle: triangle_material_slots.len() as u32,
            triangle_count: (mesh.indices.len() / 3) as u32,
            vertex_count: mesh.positions.len() as u32,
            ..Default::default()
        };
        mesh_geometries.push(Geometry {
            first_vertex: next_vertex,
            first_index: next_index,
            triangle_count: mesh_record.triangle_count as usize,
        });
        // (the shaders count on one entry per vertex in each buffer)
        assert!(mesh.normals.len() == mesh.positions.len() && mesh.uvs.len() == mesh.positions.len());
        Gpu::write_buffer_at(&position_buffer, next_vertex, &mesh.positions);
        Gpu::write_buffer_at(&normal_buffer, next_vertex, &std::mem::take(&mut mesh.normals));
        Gpu::write_buffer_at(&uv_buffer, next_vertex, &std::mem::take(&mut mesh.uvs));
        Gpu::write_buffer_at(&index_buffer, next_index, &mesh.indices);
        triangle_material_slots.extend_from_slice(&mesh.material_slots);
        next_vertex += mesh.positions.len();
        next_index += mesh.indices.len();
        mesh_records.push(mesh_record);
    }
    if triangle_material_slots.len() % 2 == 1 {
        triangle_material_slots.push(0);
    }
    let triangle_count = mesh_records
        .iter()
        .map(|mesh_record| mesh_record.triangle_count as usize)
        .sum();
    GeometryOnGpu {
        vertex_count,
        index_count,
        triangle_count,
        position_buffer,
        normal_buffer,
        uv_buffer,
        index_buffer,
        triangle_material_slots,
        mesh_records,
        mesh_geometries,
    }
}

/// The records of all materials of scene.json, and at the end one grey for slots without a material.
fn material_records(
    scene: &Scene,
    compiled_graphs: &Option<crate::graph::CompiledGraphs>,
    attribute_names: &[String],
) -> MaterialSet {
    let mut material_records: Vec<MaterialRecord> = Vec::new();
    let mut lets_light_through: Vec<bool> = Vec::new();
    for (material_index, material) in scene.description.materials.iter().enumerate() {
        let (material_record, lets_light_pass) = new_material_record(
            scene,
            material,
            graph_and_attributes_of(compiled_graphs, attribute_names, material_index),
        );
        material_records.push(material_record);
        lets_light_through.push(lets_light_pass);
    }
    material_records.push(MaterialRecord {
        base_color: [0.8, 0.8, 0.8, 1.0],
        roughness: 0.5,
        ior: 1.5,
        specular: 0.5,
        shadow_alpha: 1.0,
        surface_weight: 1.0,
        reflectance_slot: -1,
        emission_slot: -1,
        alpha: 1.0,
        base_color_texture: -1,
        metallic_texture: -1,
        roughness_texture: -1,
        normal_texture: -1,
        alpha_texture: -1,
        emission_texture: -1,
        ..Default::default()
    });
    lets_light_through.push(false);
    MaterialSet {
        records: material_records,
        lets_light_through,
    }
}

/// Puts the textures on the GPU and frees their copies here. `hashes_pixels`: also hashes each picture, for the light on
/// disk.
fn upload_textures(gpu: &Gpu, scene: &mut Scene, hashes_pixels: bool) -> Vec<GpuTexture> {
    let mut textures: Vec<GpuTexture> = Vec::new();
    for texture_index in 0..scene.textures.len() {
        if let Some(original_index) = scene.textures[texture_index].same_as_texture {
            // the same file under another name: one picture
            textures.push(textures[original_index].clone());
            let (width, height, content_hash) = {
                let texture = &scene.textures[original_index];
                (texture.width, texture.height, texture.content_hash)
            };
            let texture = &mut scene.textures[texture_index];
            (texture.width, texture.height, texture.content_hash) = (width, height, content_hash);
            continue;
        }
        let texture = &mut scene.textures[texture_index];
        let (byte_values, float_values, half_float_values) =
            (texture.bytes.take(), texture.floats.take(), texture.half_floats.take());
        let pixels = if let Some(half_float_values) = &half_float_values {
            Pixels::HalfFloats(half_float_values)
        } else if let Some(float_values) = &float_values {
            Pixels::Floats(float_values)
        } else {
            let byte_values = byte_values.as_deref().expect("a loaded image has pixels");
            if texture.is_srgb {
                Pixels::SrgbBytes(byte_values)
            } else {
                Pixels::Bytes(byte_values)
            }
        };
        textures.push(gpu.new_texture(texture.width, texture.height, pixels, true));
        if hashes_pixels {
            let mut pixel_checksum = Checksum::new();
            pixel_checksum.add_part(
                "texture",
                byte_values
                    .as_deref()
                    .or(float_values.as_deref().map(bytemuck::cast_slice))
                    .or(half_float_values.as_deref().map(bytemuck::cast_slice))
                    .unwrap_or(&[]),
            );
            texture.content_hash = pixel_checksum.finish();
        }
    }
    textures
}

struct SkyOnGpu {
    texture: GpuTexture,
    light_texture: GpuTexture,
    hash: Checksum,
}

/// The sky at full size, and once more at 256 x 128 for the light passes: that keeps its energy and takes noise out of
/// their rays. The hash is that of the small one.
fn upload_sky(gpu: &Gpu, sky_image: Option<crate::scene::SkyImage>, white_texture: &GpuTexture) -> SkyOnGpu {
    let mut sky_checksum = Checksum::new();
    let Some(full_image) = sky_image else {
        return SkyOnGpu {
            texture: white_texture.clone(),
            light_texture: white_texture.clone(),
            hash: sky_checksum,
        };
    };
    let (width, height) = (full_image.width as usize, full_image.height as usize);
    let (small_width, small_height) = (256usize.min(width), 128usize.min(height));
    let small_pixels = if width % small_width != 0 || height % small_height != 0 {
        // each pixel counts with the part of it that lies in the new pixel's box
        shrink_by_area(&full_image.rgba_values, (width, height), (small_width, small_height))
    } else {
        shrink_by_whole_boxes(&full_image.rgba_values, (width, height), (small_width, small_height))
    };
    sky_checksum.add_part(
        &format!("sky {small_width} {small_height}"),
        bytemuck::cast_slice(&small_pixels),
    );
    SkyOnGpu {
        texture: gpu.new_texture(
            full_image.width,
            full_image.height,
            Pixels::Floats(&full_image.rgba_values),
            false,
        ),
        light_texture: gpu.new_texture(
            small_width as u32,
            small_height as u32,
            Pixels::Floats(&small_pixels),
            false,
        ),
        hash: sky_checksum,
    }
}

/// A picture (4 values a pixel) made smaller: the mean over each new pixel's box, where a pixel on the edge counts with
/// the part of it that lies inside.
fn shrink_by_area(
    image: &[f32],
    (width, height): (usize, usize),
    (small_width, small_height): (usize, usize),
) -> Vec<f32> {
    // which old pixels a new one covers in one direction, and how much of each
    let covered_pixels_and_shares = |old_size: usize, new_size: usize| -> Vec<Vec<(usize, f64)>> {
        let scale = old_size as f64 / new_size as f64;
        (0..new_size)
            .map(|new_pixel| {
                let (box_start, box_end) = (new_pixel as f64 * scale, (new_pixel + 1) as f64 * scale);
                (box_start as usize..(box_end.ceil() as usize).min(old_size))
                    .map(|pixel_index| {
                        (
                            pixel_index,
                            ((pixel_index + 1) as f64).min(box_end) - (pixel_index as f64).max(box_start),
                        )
                    })
                    .filter(|(_, covered_share)| *covered_share > 1e-9)
                    .collect()
            })
            .collect()
    };
    let (columns, rows) = (
        covered_pixels_and_shares(width, small_width),
        covered_pixels_and_shares(height, small_height),
    );
    let mut small_image = Vec::with_capacity(small_width * small_height * 4);
    for row in &rows {
        for column in &columns {
            let (mut weighted_sum, mut covered_area) = ([0f64; 4], 0f64);
            for &(y, row_share) in row {
                for &(x, column_share) in column {
                    covered_area += column_share * row_share;
                    (0..4).for_each(|channel| {
                        weighted_sum[channel] += image[(y * width + x) * 4 + channel] as f64 * column_share * row_share
                    });
                }
            }
            small_image.extend(weighted_sum.map(|channel_sum| (channel_sum / covered_area) as f32));
        }
    }
    small_image
}

/// As `shrink_by_area`, for a size that divides the picture's without a rest: the plain mean of each box.
fn shrink_by_whole_boxes(
    image: &[f32],
    (width, height): (usize, usize),
    (small_width, small_height): (usize, usize),
) -> Vec<f32> {
    let (box_width, box_height) = (width / small_width, height / small_height);
    let mut small_image = vec![0f32; small_width * small_height * 4];
    for y in 0..small_height {
        for x in 0..small_width {
            let mut channel_sums = [0f32; 4];
            for row_in_box in 0..box_height {
                for column_in_box in 0..box_width {
                    let pixel_index = ((y * box_height + row_in_box) * width + x * box_width + column_in_box) * 4;
                    for channel in 0..4 {
                        channel_sums[channel] += image[pixel_index + channel];
                    }
                }
            }
            for channel in 0..4 {
                small_image[(y * small_width + x) * 4 + channel] =
                    channel_sums[channel] / (box_width * box_height) as f32;
            }
        }
    }
    small_image
}

/// The table that turns linear colour into the picture's look: texture, its size, and the curve before it.
/// Without one: 2 x 2 x 2 entries that change nothing.
fn upload_color_table(gpu: &Gpu, color_table: Option<crate::scene::ColorTable>) -> (GpuTexture, f32, [f32; 4]) {
    let (texture, table_side, shaper) = match color_table {
        Some(loaded_table) => (
            gpu.new_cube_texture(loaded_table.side_length, &loaded_table.rgba_values),
            loaded_table.side_length as f32,
            loaded_table.shaper_values,
        ),
        None => (
            gpu.new_cube_texture(
                2,
                &[
                    0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
                    1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                ],
            ),
            2.0,
            [2.0, 0.0, 1.0, 1.0],
        ),
    };
    (texture, table_side, shaper)
}

struct AttributesOnGpu {
    value_count: usize,
    value_buffer: GpuBuffer,
    layout_table: Vec<[u32; 2]>,
    layout_table_buffer: GpuBuffer,
    value_ranges: Vec<Option<(f32, f32)>>,
}

/// The mesh attributes: all values in one buffer, and a table (mesh x attribute) of where they lie. A mesh that is
/// switched per frame brings its own row, so its values change with it. They leave the meshes here.
fn upload_attributes(gpu: &Gpu, scene: &mut Scene, attribute_names: &[String]) -> AttributesOnGpu {
    let (attribute_values, layout_table) = {
        let (mut attribute_values, mut layout_table): (Vec<f32>, Vec<[u32; 2]>) = (vec![], vec![]);
        for mesh in &scene.meshes {
            for attribute_name in attribute_names {
                layout_table.push(
                    match (
                        mesh.attributes
                            .iter()
                            .find(|attribute| attribute.name == *attribute_name),
                        attribute_name.strip_prefix("uv:"),
                    ) {
                        (Some(attribute), _) => {
                            attribute_values.extend_from_slice(&attribute.vertex_values);
                            [
                                (attribute_values.len() - attribute.vertex_values.len()) as u32,
                                attribute.component_count as u32,
                            ]
                        }
                        (None, Some(uv_name)) if mesh.uv_map_name.as_deref() == Some(uv_name) => [0, 9],
                        _ => [0, 0],
                    },
                );
            }
        }
        (attribute_values, layout_table)
    };
    let (value_buffer, layout_table_buffer) = (
        gpu.new_buffer_with(&attribute_values),
        gpu.new_buffer_with(&layout_table),
    );
    // (the range includes the 0 of meshes that do not have the attribute; a UV map is not looked at)
    let value_ranges: Vec<Option<(f32, f32)>> = (0..attribute_names.len())
        .map(|attribute_index| {
            layout_table
                .chunks_exact(attribute_names.len())
                .zip(&scene.meshes)
                .try_fold((0f32, 0f32), |range_so_far, (mesh_row, mesh)| {
                    match mesh_row[attribute_index] {
                        [_, 0] => Some(range_so_far),
                        [_, 9] => None,
                        [first_value, component_count] => attribute_values[first_value as usize
                            ..first_value as usize + mesh.positions.len() * component_count as usize]
                            .iter()
                            .try_fold(range_so_far, |range_so_far, &attribute_value| {
                                attribute_value
                                    .is_finite()
                                    .then(|| (range_so_far.0.min(attribute_value), range_so_far.1.max(attribute_value)))
                            }),
                    }
                })
        })
        .collect();
    scene.meshes.iter_mut().for_each(|mesh| mesh.attributes = vec![]);
    AttributesOnGpu {
        value_count: attribute_values.len(),
        value_buffer,
        layout_table,
        layout_table_buffer,
        value_ranges,
    }
}

/// The sun that scene.json names, else its first one.
fn find_sun_index(scene: &Scene) -> Option<usize> {
    let lights = &scene.description.lights;
    let is_sun = |light: &crate::scene::LampDescription| light.kind.eq_ignore_ascii_case("SUN");
    scene
        .description
        .world
        .sun
        .filter(|&light_index| light_index < lights.len() && is_sun(&lights[light_index]))
        .or(lights.iter().position(is_sun))
}

#[derive(Clone, Copy)]
pub(super) struct Sun {
    pub(super) irradiance: [f32; 4],
    /// from the scene towards the sun
    pub(super) direction: [f32; 4],
    /// tangent of half the angle that the sun's disk fills
    pub(super) radius_tangent: f32,
}
impl Sun {
    /// The sun in scene.json. One that is not there in the first frame gives nothing until a frame says that it shines.
    fn of(light: &crate::scene::LampDescription) -> Sun {
        let direction = Vec3::new(light.matrix[2], light.matrix[6], light.matrix[10]).normalize();
        Sun {
            irradiance: if light.visible {
                [
                    light.color[0] * light.energy,
                    light.color[1] * light.energy,
                    light.color[2] * light.energy,
                    1.0,
                ]
            } else {
                [0.0; 4]
            },
            direction: [direction.x, direction.y, direction.z, 0.0],
            radius_tangent: (light.angle * 0.5).tan(),
        }
    }
}

/// Which lamps and materials change, and which of the lamps get their light stored apart.
///
/// Units, measured in Blender 5.2.2 (Cycles and EEVEE agree within 0.4 %): radiance of an area lamp L = P / (pi A), A
/// the area of its shape (a disk: pi/4 x size^2); intensity of a point or spot lamp I = P / (4 pi) (a spot is as bright
/// as a point lamp of the same power, inside its cone); irradiance of the sun = its strength.
fn find_lamp_changes(
    scene: &Scene,
    compiled_graphs: &Option<crate::graph::CompiledGraphs>,
    options: &Options,
    sun_index: Option<usize>,
) -> LampsAndChanges {
    let lights = &scene.description.lights;
    let (changing_materials, changing_lights, changing_lights_without_bounces) = find_changing_values(scene, sun_index);
    // Light is in proportion to a lamp's strength and colour, so a frame between two strengths is an exact mix of the
    // two
    let lights_changing_strength_only: Vec<usize> = changing_lights
        .iter()
        .filter(|(light_index, changed_value_names)| {
            Some(**light_index) != sun_index
                && **light_index < lights.len()
                && changed_value_names
                    .iter()
                    .all(|value_name| ["energy", "color", "visible"].contains(&value_name.as_str()))
        })
        .map(|(light_index, _)| *light_index)
        .collect();
    let materials_changing_emission_only: Vec<usize> = changing_materials
        .iter()
        .filter(|(material_index, changed_value_names)| {
            **material_index < scene.description.materials.len()
                && has_graph_alone(scene, compiled_graphs, **material_index)
                && changed_value_names.iter().all(|value_name| value_name == "graph_set")
                && compiled_graphs
                    .as_ref()
                    .is_some_and(|compiled_graphs| compiled_graphs.changes_emission_only(**material_index))
        })
        .map(|(material_index, _)| *material_index)
        .collect();
    for (light_index, changed_value_names) in &changing_lights {
        if Some(*light_index) != sun_index
            && *light_index < lights.len()
            && !lights_changing_strength_only.contains(light_index)
        {
            eprintln!(
                "note: light '{}' changes per frame ({}): each change is a new stage (full cache build)",
                lights[*light_index].name,
                changed_value_names.iter().cloned().collect::<Vec<_>>().join(",")
            );
        }
    }
    // Where nothing else in the whole shot changes the light, each such lamp has a slot with its light at strength 1,
    // all bounces included, and each frame adds them up: the rays are the same for all of them, so many lamps cost
    // little more than one. Otherwise their light belongs to the scene states.
    let only_lamps_change = changing_materials.is_empty()
        && changing_lights
            .keys()
            .all(|light_index| lights_changing_strength_only.contains(light_index) || *light_index >= lights.len())
        && scene
            .tracks
            .iter()
            .all(|track| track.objects == scene.tracks[0].objects);
    let only_strength_changes = !only_lamps_change
        && !lights_changing_strength_only.is_empty()
        && changing_materials.is_empty()
        && changing_lights.iter().all(|(light_index, changed_value_names)| {
            *light_index >= lights.len()
                || lights_changing_strength_only.contains(light_index)
                    && changed_value_names.iter().all(|value_name| value_name == "energy")
                    && lights[*light_index].visible
        });
    let lamp_group_brightest_track =
        (options.scales_lamp_groups && only_strength_changes && (1..=3).contains(&options.bounce_count))
            .then(|| find_brightest_track(scene, &lights_changing_strength_only))
            .flatten();
    if lamp_group_brightest_track.is_some() {
        eprintln!(
            "light: {} lamps change by one common factor: their light is computed once and scaled (--lamp-groups 0: \
             computed anew)",
            lights_changing_strength_only.len()
        );
    }
    let fits_in_slots = only_lamps_change
        && lights_changing_strength_only.len() <= LAMP_SLOT_LIMIT
        && !options.has_debug_word("no-slots");
    let lights_with_own_slot = if lamp_group_brightest_track.is_some() || fits_in_slots {
        lights_changing_strength_only.clone()
    } else {
        vec![]
    };
    let lamp_slot_count = if lamp_group_brightest_track.is_some() {
        1
    } else {
        lights_with_own_slot.len()
    };
    // (a lamp at strength 0 that never changes is left out)
    let lamps_that_can_shine: Vec<usize> = (0..lights.len())
        .filter(|&light_index| Some(light_index) != sun_index && !lights[light_index].kind.eq_ignore_ascii_case("SUN"))
        .filter(|&light_index| {
            (lights[light_index].energy > 0.0 && lights[light_index].visible)
                || changing_lights.contains_key(&light_index)
                || changing_lights_without_bounces.contains(&light_index)
        })
        .collect();
    LampsAndChanges {
        lamps_that_can_shine,
        changing_materials,
        lights_changing_strength_only,
        materials_changing_emission_only,
        lights_with_own_slot,
        lamp_slot_count,
        lamp_group_brightest_track,
    }
}

/// What tracks.json changes of the materials and of the lights. The third part: changing lamps that only light
/// directly, without a bounce; they change nothing in the stored light.
fn find_changing_values(
    scene: &Scene,
    sun_index: Option<usize>,
) -> (ChangingValues, ChangingValues, std::collections::BTreeSet<usize>) {
    let mut changed_values_of_materials = ChangingValues::default();
    let mut changed_values_of_lights = ChangingValues::default();
    let mut changing_lights_without_bounces = std::collections::BTreeSet::default();
    for track in &scene.tracks {
        for (material_index, change) in &track.materials {
            if let Some(new_values) = change.as_object() {
                changed_values_of_materials
                    .entry(*material_index)
                    .or_default()
                    .extend(new_values.keys().cloned());
            }
        }
        for (light_index, change) in &track.lights {
            let light_bounces = scene
                .description
                .lights
                .get(*light_index)
                .is_none_or(|light| light.bounces);
            if !light_bounces && Some(*light_index) != sun_index {
                changing_lights_without_bounces.insert(*light_index);
            } else if let Some(new_values) = change.as_object() {
                changed_values_of_lights
                    .entry(*light_index)
                    .or_default()
                    .extend(new_values.keys().cloned());
            }
        }
    }
    (
        changed_values_of_materials,
        changed_values_of_lights,
        changing_lights_without_bounces,
    )
}

/// --lamp-groups: objects move and lamps change, all lamps by one common factor. Their light then shares one slot at
/// the strength of the brightest frame, and each frame adds it times its factor: only what the moving objects change is
/// computed anew. Out: the entry of `scene.tracks` with that frame; none where the lamps have factors of their own.
fn find_brightest_track(scene: &Scene, lamp_group: &[usize]) -> Option<usize> {
    let lamp_strength_at = |track_index: usize, light_index: usize| {
        scene.tracks[track_index]
            .lights
            .iter()
            .find(|change| change.0 == light_index)
            .and_then(|change| change.1.get("energy"))
            .and_then(|energy| energy.as_f64())
            .unwrap_or(scene.description.lights[light_index].energy as f64)
    };
    let total_strength_at = |track_index: usize| {
        lamp_group
            .iter()
            .map(|&light_index| lamp_strength_at(track_index, light_index))
            .sum::<f64>()
    };
    let brightest_track_index =
        (0..scene.tracks.len()).max_by(|&a, &b| total_strength_at(a).total_cmp(&total_strength_at(b)))?;
    let strength_factor_at = |track_index: usize, light_index: usize| {
        lamp_strength_at(track_index, light_index) / lamp_strength_at(brightest_track_index, light_index)
    };
    // Lamps that jump or flicker stay with the scene states, which then compute nearly every picture. A group would mix
    // what moves over eight pictures beside them: gaps in the shadow under a moving box.
    let changes_smoothly = std::env::var("REEVEE_LAMP_ANY").is_ok()
        || scene.tracks.windows(3).enumerate().all(|(first_track, three_tracks)| {
            three_tracks[1].frame_number != three_tracks[0].frame_number + 1
                || three_tracks[2].frame_number != three_tracks[1].frame_number + 1
                || (strength_factor_at(first_track, lamp_group[0]) + strength_factor_at(first_track + 2, lamp_group[0])
                    - 2.0 * strength_factor_at(first_track + 1, lamp_group[0]))
                .abs()
                    < 0.1
        });
    let lamps_share_one_factor = || {
        lamp_group
            .iter()
            .all(|&light_index| lamp_strength_at(brightest_track_index, light_index) > 0.0)
            && (0..scene.tracks.len()).all(|track_index| {
                lamp_group.iter().all(|&light_index| {
                    (strength_factor_at(track_index, light_index) - strength_factor_at(track_index, lamp_group[0]))
                        .abs()
                        < 1e-4
                })
            })
    };
    (changes_smoothly && lamps_share_one_factor()).then_some(brightest_track_index)
}

fn print_lamp_counts(scene: &Scene, lamps_that_can_shine: &[usize], sun_index: Option<usize>) {
    for (light_index, light) in scene.description.lights.iter().enumerate() {
        if Some(light_index) != sun_index && light.kind.eq_ignore_ascii_case("SUN") {
            eprintln!("warn: a second sun '{}' is not rendered", light.name);
        }
    }
    let lamps_without_bounces = lamps_that_can_shine
        .iter()
        .filter(|&&light_index| !scene.description.lights[light_index].bounces)
        .count();
    eprintln!(
        "lights: {} rendered ({} with shadows{})",
        lamps_that_can_shine.len(),
        lamps_that_can_shine
            .iter()
            .filter(|&&light_index| scene.description.lights[light_index].shadow)
            .count(),
        if lamps_without_bounces > 0 {
            format!(", {lamps_without_bounces} light directly only")
        } else {
            String::new()
        }
    );
}

/// The switches of the picture shaders that hold for the whole run.
fn shader_flags_of_run(scene: &Scene, options: &Options, has_sun: bool, has_sky: bool, has_color_table: bool) -> u32 {
    let world = &scene.description.world;
    let sky_is_mirrored = world.sky_rays.as_deref().is_some_and(|rays| rays.contains("glossy"));
    let mut shader_flags = 0u32;
    for (is_set, flag) in [
        (has_sun, F_SUN),
        (world.ambient.is_some(), F_AMBIENT),
        (world.haze.is_some(), F_HAZE),
        (has_sky, F_SKY),
        (has_sky && (world.ambient.is_none() || sky_is_mirrored), F_GLOSSY_SKY),
        (has_color_table, F_COLOR_TABLE),
        (options.writes_exr, F_EXR),
        (options.shows_stored_light, F_SHOW_STORED_LIGHT),
        (!options.shades_all_samples, F_SHADE_ONCE),
        (
            number_from_environment("REEVEE_CELL_MEAN", 1.0) > 0.0,
            F_LIGHT_IS_CELL_MEAN,
        ),
        // sun shadows in one walk over opaque and transparent casters: 13 ms less on the first test than an any-hit ray
        // and a second walk, with the same picture (--debug shadow-twostep: the two walks)
        (true, F_ONE_SHADOW_WALK),
    ] {
        if is_set {
            shader_flags |= flag;
        }
    }
    for debug_word in options.debug_words.split(',') {
        shader_flags |= match debug_word {
            "primary" => F_ONLY_FIRST_HITS,
            "noshadow" => F_NO_SUN_SHADOWS,
            "norefl" => F_NO_REFLECTIONS,
            "traversal" => F_ONLY_TRAVERSAL,
            "cache-sunray" => F_TRACE_SUN_AT_BOUNCES,
            "no-tiebreak" => F_NO_TIEBREAK,
            "tie-all" => F_ALWAYS_CHECK_COINCIDENCE,
            "sun16" => F_SIXTEEN_SUNS,
            "sunref" => F_ALL_SUNS,
            "lamps-all" => F_ASK_ALL_LAMPS,
            "nosun" => {
                shader_flags &= !F_SUN;
                0
            }
            "shadow-twostep" => {
                shader_flags &= !F_ONE_SHADOW_WALK;
                0
            }
            "id" => F_SHOW_IDS | F_EXR,
            _ => 0,
        };
    }
    shader_flags
}
