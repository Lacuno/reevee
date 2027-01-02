//! All graphs of a scene together: puts materials of one shape together, writes one Metal function for each shape, and
//! the table of parameters.
use super::reader::GraphReader;
use super::*;

/// What goes in: one material's graph.
pub struct MaterialToCompile<'a> {
    pub name: &'a str,
    pub graph: &'a Value,
    /// of the scene: an image node names one by its number
    pub image_count: usize,
    /// the keys of every `graph_set` that the material gets in tracks.json ("n7/props/value", "n3/in/Fac")
    pub track_keys: Vec<String>,
}

/// The closure that light falls on; the numbers are the shaders' LOBE_*.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lobe {
    /// or none at all
    Principled = 0,
    Diffuse = 1,
    Glossy = 2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Glass {
    /// a Principled node
    None,
    /// a Glass node: its colour is on the mirror image too
    Glass,
    /// a Refraction node: no mirror image
    Refraction,
}

#[derive(Debug, Clone)]
pub struct CompiledMaterial {
    pub name: String,
    /// the case of `zn_material` that works it out
    pub function_index: u32,
    /// in the table of parameters
    pub first_parameter: u32,
    pub parameter_count: u32,
    /// what `ZnPoint.attributes` must hold, in this order: an attribute of the mesh, "uv:NAME" or "tan:NAME"
    pub attributes: Vec<String>,
    /// a track's key and its places in the table of parameters
    pub parameters_of_track_key: BTreeMap<String, Vec<u32>>,
    /// the keys that change nothing: their node or input is not used
    pub keys_without_effect: Vec<String>,
    /// light passes through (`behind` can be above 0)
    pub is_transparent: bool,
    /// its surface may let the view through, like glass (a transmission above 0)
    pub may_transmit: bool,
    pub glass: Glass,
    /// what a metre of the glass takes away, 1/m
    pub absorption: [f32; 3],
    /// nothing but `behind` = 1: rays need not stop here
    pub is_invisible: bool,
    pub lobe: Lobe,
    pub notes: Vec<String>,
}

pub struct CompiledGraphs {
    /// Metal code that follows NODES_METAL
    pub metal_source: String,
    /// #define lines in front of NODES_METAL (none for a scene without images)
    pub define_lines: &'static str,
    pub materials: Vec<CompiledMaterial>,
    pub parameters: Vec<[f32; 4]>,
    /// for each parameter: the light passes never see it (`StepList::constants_only_of_bumps`)
    pub parameter_is_only_for_bumps: Vec<bool>,
    pub(super) step_lists: Vec<StepList>,
    pub function_count: usize,
}

impl CompiledMaterial {
    /// A constant as `parameters` has it now, if a track changes it.
    pub(super) fn current_value(&self, value: [f32; 4], track_key: Option<&str>, parameters: &[[f32; 4]]) -> [f32; 4] {
        track_key
            .and_then(|track_key| self.parameters_of_track_key.get(track_key))
            .map_or(value, |parameter_indices| parameters[parameter_indices[0] as usize])
    }

    fn new(name: &str, reader: GraphReader, surface_kind: closures::SurfaceKind) -> (CompiledMaterial, StepList) {
        let step_list = reader.step_list;
        let mut notes = reader.notes;
        notes.sort();
        notes.dedup();
        let material = CompiledMaterial {
            name: name.into(),
            function_index: 0,
            first_parameter: 0,
            parameter_count: 0,
            attributes: reader.attribute_names,
            parameters_of_track_key: BTreeMap::new(),
            keys_without_effect: vec![],
            is_transparent: surface_kind.is_transparent,
            may_transmit: step_list
                .result(SurfaceField::Transmission)
                .fixed_value()
                .is_none_or(|value| value[0] > 0.0),
            glass: reader.glass,
            absorption: reader.absorption,
            is_invisible: step_list.is_invisible(),
            lobe: surface_kind.lobe,
            notes,
        };
        (material, step_list)
    }
}

impl CompiledGraphs {
    /// One entry of a frame's `graph_set`: the parameters that it changes, and their new value.
    pub fn parameters_changed_by(
        &self,
        material_index: usize,
        changed_track_key: &str,
        new_value: &Value,
    ) -> Result<Vec<(usize, [f32; 4])>, String> {
        let material_count = self.materials.len();
        let material = self
            .materials
            .get(material_index)
            .ok_or(format!("graph_set names material {material_index} of {material_count}"))?;
        if material
            .keys_without_effect
            .iter()
            .any(|key_without_effect| key_without_effect == changed_track_key)
        {
            return Ok(vec![]);
        }
        let parameter_indices = material.parameters_of_track_key.get(changed_track_key).ok_or(format!(
            "{}: {changed_track_key} was not declared as animated",
            material.name
        ))?;
        let (new_value, _) = constant_from_json(new_value).ok_or(format!(
            "{}: {changed_track_key}: not a number or colour",
            material.name
        ))?;
        Ok(parameter_indices
            .iter()
            .map(|parameter_index| (*parameter_index as usize, new_value))
            .collect())
    }
}

/// The error lists every material that failed, not only the first.
pub fn compile_materials(materials_to_compile: &[MaterialToCompile]) -> Result<CompiledGraphs, String> {
    let knows_slopes = materials_to_compile
        .iter()
        .any(|material_to_compile| needs_attribute_slopes(material_to_compile.graph));
    let (mut compiled_materials, mut step_lists, mut compile_errors) = (vec![], vec![], vec![]);
    for material_to_compile in materials_to_compile {
        let compile_result = GraphReader::new(material_to_compile, knows_slopes).and_then(|mut reader| {
            let surface = reader.read_surface(material_to_compile.graph)?;
            Ok(CompiledMaterial::new(material_to_compile.name, reader, surface))
        });
        match compile_result {
            Ok((material_to_compile, step_list)) => {
                compiled_materials.push(material_to_compile);
                step_lists.push(step_list);
            }
            Err(error) => compile_errors.push(format!("material {}: {error}", material_to_compile.name)),
        }
    }
    if !compile_errors.is_empty() {
        return Err(compile_errors.join("\n"));
    }
    let groups_of_materials = group_by_shape(&step_lists);
    let mut compiled = CompiledGraphs {
        metal_source: String::new(),
        define_lines: if knows_slopes { "#define ZN_IMAGES 1\n" } else { "" },
        materials: compiled_materials,
        parameters: vec![],
        parameter_is_only_for_bumps: vec![],
        step_lists,
        function_count: groups_of_materials.len(),
    };
    for (function_index, material_indices) in groups_of_materials.iter().enumerate() {
        compiled.add_function_of_group(function_index, material_indices);
    }
    for (compiled_material, description) in compiled.materials.iter_mut().zip(materials_to_compile) {
        let has_no_effect = |track_key: &&String| !compiled_material.parameters_of_track_key.contains_key(*track_key);
        compiled_material.keys_without_effect = description.track_keys.iter().filter(has_no_effect).cloned().collect();
    }
    compiled.add_functions_that_choose(&groups_of_materials);
    if compiled.parameters.is_empty() {
        compiled.parameters.push([0.0; 4]); // (Metal binds no empty buffers)
        compiled.parameter_is_only_for_bumps.push(false);
    }
    Ok(compiled)
}

fn group_by_shape(step_lists: &[StepList]) -> Vec<Vec<usize>> {
    let mut groups_by_shape: Vec<(String, Vec<usize>)> = vec![];
    for (material_index, step_list) in step_lists.iter().enumerate() {
        let shape = step_list.shape();
        match groups_by_shape
            .iter_mut()
            .find(|(other_shape, _)| *other_shape == shape)
        {
            Some((_, material_indices)) => material_indices.push(material_index),
            None => groups_by_shape.push((shape, vec![material_index])),
        }
    }
    groups_by_shape
        .into_iter()
        .map(|(_, material_indices)| material_indices)
        .collect()
}

impl CompiledGraphs {
    /// The function of a group, with the parameters of its members: the constants that differ among them, or that a
    /// track changes.
    fn add_function_of_group(&mut self, function_index: usize, material_indices: &[usize]) {
        let constants_of_members: Vec<Vec<&Operand>> = material_indices
            .iter()
            .map(|&material_index| self.step_lists[material_index].constants())
            .collect();
        let mut parameter_count = 0;
        // for each constant of the shape: its place among the parameters of a member
        let parameter_index_of_constant: Vec<Option<usize>> = (0..constants_of_members[0].len())
            .map(|constant_index| {
                let first_constant = constants_of_members[0][constant_index];
                let is_same_in_all = constants_of_members
                    .iter()
                    .all(|member_constants| is_same_fixed_value(member_constants[constant_index], first_constant));
                (!is_same_in_all).then(|| {
                    parameter_count += 1;
                    parameter_count - 1
                })
            })
            .collect();
        for (&material_index, constants_of_member) in material_indices.iter().zip(&constants_of_members) {
            let only_for_bumps_by_constant = self.step_lists[material_index].constants_only_of_bumps();
            let material = &mut self.materials[material_index];
            material.function_index = function_index as u32;
            material.first_parameter = self.parameters.len() as u32;
            material.parameter_count = parameter_count as u32;
            for ((constant, parameter_index), is_constant_only_for_bumps) in constants_of_member
                .iter()
                .zip(&parameter_index_of_constant)
                .zip(only_for_bumps_by_constant)
            {
                let (Operand::Constant { value, track_key, .. }, Some(_)) = (constant, parameter_index) else {
                    continue;
                };
                if let Some(track_key) = track_key {
                    let parameter_indices = material.parameters_of_track_key.entry(track_key.clone()).or_default();
                    parameter_indices.push(self.parameters.len() as u32);
                }
                self.parameters.push(*value);
                self.parameter_is_only_for_bumps.push(is_constant_only_for_bumps);
            }
        }
        let mut next_parameter_index = parameter_index_of_constant.iter();
        let mut constant_text = |constant: &Operand| {
            let Operand::Constant { value, kind, .. } = constant else {
                unreachable!()
            };
            match next_parameter_index.next().unwrap() {
                Some(constant_index) => format!("parameters[{constant_index}]{}", [".x", ".xyz", ""][*kind as usize]),
                None => metal_literal(*value, *kind),
            }
        };
        let function_code = self.step_lists[material_indices[0]]
            .to_metal_function(&format!("zn_material{function_index}"), &mut constant_text);
        let material_names = material_indices
            .iter()
            .take(4)
            .map(|&material_index| &self.materials[material_index].name[..]);
        let material_names = material_names.collect::<Vec<_>>().join(", ");
        let _ = write!(
            self.metal_source,
            "\n// {} material(s): {material_names}\n{function_code}",
            material_indices.len()
        );
    }

    /// `zn_material` and `zn_behind`, which call the function of a material's number.
    fn add_functions_that_choose(&mut self, groups_of_materials: &[Vec<usize>]) {
        let metal_source = &mut self.metal_source;
        metal_source.push_str(
            "\n// parameters: the parameter buffer moved to the material's first parameter\n\
             static ZnSurface zn_material(\
             uint function, thread const ZnPoint& point, constant float4* parameters) {\n  switch (function) {\n",
        );
        for function_index in 0..groups_of_materials.len() {
            let _ = writeln!(
                metal_source,
                "    case {function_index}: return zn_material{function_index}(point, parameters);"
            );
        }
        metal_source.push_str("  }\n  return zn_unset_surface();\n}\n");
        // the part that a shadow ray or an alpha test needs: the same code, of which only `behind` is read (the
        // compiler drops the rest)
        metal_source.push_str(
            "static float3 zn_behind(\
             uint function, thread const ZnPoint& point, constant float4* parameters) {\n  switch (function) {\n",
        );
        for (function_index, material_indices) in groups_of_materials.iter().enumerate() {
            if material_indices
                .iter()
                .any(|&material_index| self.materials[material_index].is_transparent)
            {
                let _ = writeln!(
                    metal_source,
                    "    case {function_index}: return zn_material{function_index}(point, parameters).behind;"
                );
            }
        }
        metal_source.push_str("  }\n  return float3(0.0f);\n}\n");
    }
}

fn is_same_fixed_value(constant: &Operand, other_constant: &Operand) -> bool {
    let (Some(value), Operand::Constant { value: other_value, .. }) = (constant.fixed_value(), other_constant) else {
        return false;
    };
    let component_count = constant.kind().component_count();
    let pairs = value[..component_count].iter().zip(&other_value[..component_count]);
    pairs
        .into_iter()
        .all(|(component, other_component)| component.to_bits() == other_component.to_bits())
}

fn metal_literal(value: [f32; 4], kind: ValueKind) -> String {
    let components: Vec<String> = value[..kind.component_count()]
        .iter()
        .map(|component| format!("{component:e}f"))
        .collect();
    match kind {
        ValueKind::Number => components[0].clone(),
        _ => format!("{}({})", kind.metal_type(), components.join(", ")),
    }
}

/// The graph reads images, or has a bump whose height reads an attribute: then the shaded point carries how attributes
/// and images change over the surface.
fn needs_attribute_slopes(graph: &Value) -> bool {
    let entries_named = |name: &str| {
        graph[name]
            .as_array()
            .map_or(&[][..], |entries_named| &entries_named[..])
    };
    let (nodes, links) = (entries_named("nodes"), entries_named("links"));
    let node_type_of = |node_id: &Value| {
        let node = nodes.iter().find(|node| node["id"] == *node_id);
        node.and_then(|node| node["type"].as_str()).unwrap_or("")
    };
    let reads_image = |node: &Value| {
        matches!(
            node["type"].as_str(),
            Some("ShaderNodeTexImage" | "ShaderNodeNormalMap")
        )
    };
    if nodes.iter().any(reads_image) {
        return true;
    }
    // everything that heights are made of
    let leads_to_bump_height = |link: &&Value| link[3] == "Height" && node_type_of(&link[2]) == "ShaderNodeBump";
    let mut node_ids_to_visit: Vec<&Value> = links.iter().filter(leads_to_bump_height).map(|link| &link[0]).collect();
    let mut visited_node_ids: Vec<&Value> = vec![];
    while let Some(node_id) = node_ids_to_visit.pop() {
        if visited_node_ids.contains(&node_id) {
            continue;
        }
        if matches!(node_type_of(node_id), "ShaderNodeAttribute" | "ShaderNodeUVMap") {
            return true;
        }
        visited_node_ids.push(node_id);
        node_ids_to_visit.extend(links.iter().filter(|link| link[2] == *node_id).map(|link| &link[0]));
    }
    false
}
