//! Reads one material's graph, from its output back to its inputs. Here: finding nodes and links, checking that
//! everything a node has is known, and adding steps. The nodes themselves: `value_nodes.rs` and `closures.rs`.
use super::*;

pub(super) type GraphResult<T> = Result<T, String>;

/// Where a link comes from.
#[derive(Clone, Copy)]
pub(super) struct Link<'a> {
    pub(super) from_node: &'a str,
    from_socket: &'a str,
    /// the kinds of its two sockets, as Blender names them
    start_socket_type: &'a str,
    end_socket_type: &'a str,
}

pub(super) struct GraphReader<'a> {
    pub(super) image_count: usize,
    /// the shader knows how attributes and images change over the surface (ZN_IMAGES)
    pub(super) knows_slopes: bool,
    node_by_id: HashMap<&'a str, &'a Value>,
    /// by node and input
    link_to_input: HashMap<(&'a str, &'a str), Link<'a>>,
    track_keys: &'a [String],
    pub(super) attribute_names: Vec<String>,
    /// what is done otherwise than in Blender
    pub(super) notes: Vec<String>,
    pub(super) glass: Glass,
    /// what a metre of the glass takes away, 1/m
    pub(super) absorption: [f32; 3],
    pub(super) step_list: StepList,
    /// results of nodes, by node and output
    known_outputs: HashMap<(String, String), Operand>,
    /// reading a bump's height
    pub(super) is_reading_height: bool,
    /// reading a normal map's image
    pub(super) is_reading_normal_map: bool,
    /// the nodes being read: to meet one again is a cycle
    nodes_being_read: Vec<String>,
}

impl<'a> GraphReader<'a> {
    pub(super) fn new(material: &'a MaterialToCompile, knows_slopes: bool) -> GraphResult<GraphReader<'a>> {
        let graph = material.graph;
        if graph["v"].as_u64() != Some(1) {
            return Err(format!("graph format version {} (this build reads g1)", graph["v"]));
        }
        let mut node_by_id = HashMap::new();
        for node in graph["nodes"].as_array().ok_or("no nodes")? {
            node_by_id.insert(node["id"].as_str().ok_or("a node without id")?, node);
        }
        let mut link_to_input = HashMap::new();
        for link in graph["links"].as_array().ok_or("no links")? {
            let word_of_link = |link_part: usize| link[link_part].as_str().ok_or_else(|| format!("a bad link {link}"));
            let (from_node, to_node) = (word_of_link(0)?, word_of_link(2)?);
            if !node_by_id.contains_key(from_node) || !node_by_id.contains_key(to_node) {
                return Err(format!("the link {link} names a node that is not there"));
            }
            link_to_input.insert(
                (to_node, word_of_link(3)?),
                Link {
                    from_node,
                    from_socket: word_of_link(1)?,
                    start_socket_type: word_of_link(4)?,
                    end_socket_type: word_of_link(5)?,
                },
            );
        }
        let reader = GraphReader {
            image_count: material.image_count,
            knows_slopes,
            node_by_id,
            link_to_input,
            track_keys: &material.track_keys,
            attribute_names: vec![],
            notes: vec![],
            glass: Glass::None,
            absorption: [0.0; 3],
            step_list: StepList::default(),
            known_outputs: HashMap::new(),
            is_reading_height: false,
            is_reading_normal_map: false,
            nodes_being_read: vec![],
        };
        reader.check_track_keys()?;
        Ok(reader)
    }

    /// A track may only change values that the graph has. A setting that is part of the code (an operation, a blend
    /// type) cannot change without a new compile.
    fn check_track_keys(&self) -> GraphResult<()> {
        for track_key in self.track_keys {
            let words: Vec<&str> = track_key.splitn(3, '/').collect();
            let exists = match words[..] {
                [node, "in", input] => self.node_by_id.get(node).is_some_and(|json| {
                    !json["in"][input].is_null() || self.link_to_input.contains_key(&(node, input))
                }),
                [node, "props", setting] => self
                    .node_by_id
                    .get(node)
                    .is_some_and(|json| !json["props"][setting].is_null()),
                _ => false,
            };
            if !exists {
                return Err(format!(
                    "the track changes '{track_key}', which the graph does not have"
                ));
            }
            if words[1] == "props" && words[2] != "value" {
                return Err(format!(
                    "the track changes the setting '{track_key}'; only values can change per frame"
                ));
            }
        }
        Ok(())
    }

    /// Reads a node that must not be met again on the way: then the graph has a cycle.
    pub(super) fn read_without_cycle<T>(
        &mut self,
        node_id: &str,
        read: impl FnOnce(&mut Self) -> GraphResult<T>,
    ) -> GraphResult<T> {
        if self.nodes_being_read.iter().any(|open_node| open_node == node_id) {
            return Err(format!(
                "the graph has a cycle: {} -> {node_id}",
                self.nodes_being_read.join(" -> ")
            ));
        }
        self.check_inputs_are_known(node_id)?;
        self.nodes_being_read.push(node_id.to_string());
        let result = read(self);
        self.nodes_being_read.pop();
        result
    }

    /// Every value and link of a node goes to an input that is known.
    fn check_inputs_are_known(&self, node_id: &str) -> GraphResult<()> {
        // (an unknown type has its own error)
        let Some(known_inputs) = node_tables::known_inputs_of(self.node_type(node_id)) else {
            return Ok(());
        };
        let input_values = self.node_by_id[node_id]["in"].as_object().into_iter().flatten();
        let input_values = input_values.map(|(input, _)| &input[..]);
        let links_of_node = self.link_to_input.keys().filter(|(to_node, _)| *to_node == node_id);
        for input in input_values.chain(links_of_node.map(|(_, input)| *input)) {
            if !known_inputs.iter().any(|names| names.contains(&input)) {
                return self.node_error(node_id, format!("input '{input}' is unknown"));
            }
        }
        Ok(())
    }

    pub(super) fn has_node(&self, node_id: &str) -> bool {
        self.node_by_id.contains_key(node_id)
    }

    pub(super) fn node_type(&self, node_id: &str) -> &'a str {
        self.node_by_id[node_id]["type"].as_str().unwrap_or("?")
    }

    pub(super) fn node_error<T>(&self, node_id: &str, error_text: impl std::fmt::Display) -> GraphResult<T> {
        Err(format!("node {node_id} ({}): {error_text}", self.node_type(node_id)))
    }

    pub(super) fn unknown_output<T>(&self, node_id: &str, output: &str) -> GraphResult<T> {
        self.node_error(node_id, format!("output '{output}' is not implemented"))
    }

    pub(super) fn setting(&self, node_id: &str, setting_name: &str) -> &'a Value {
        &self.node_by_id[node_id]["props"][setting_name]
    }

    pub(super) fn word_setting(&self, node_id: &str, setting: &str) -> GraphResult<&'a str> {
        match self.setting(node_id, setting).as_str() {
            Some(word) => Ok(word),
            None => self.node_error(node_id, format!("no setting '{setting}'")),
        }
    }

    pub(super) fn switch_setting(&self, node_id: &str, setting: &str) -> GraphResult<bool> {
        match self.setting(node_id, setting).as_bool() {
            Some(is_on) => Ok(is_on),
            None => self.node_error(node_id, format!("no setting '{setting}'")),
        }
    }

    /// All settings of the node are among these, and have one of the values that are known for them.
    pub(super) fn expect_settings(
        &self,
        node_id: &str,
        expected_settings: &[(&str, ExpectedSetting)],
    ) -> GraphResult<()> {
        for (name, value) in self.node_by_id[node_id]["props"].as_object().into_iter().flatten() {
            let is_known = expected_settings
                .iter()
                .find(|(expected_name, _)| expected_name == name)
                .is_some_and(|(_, expected_setting)| match expected_setting {
                    ExpectedSetting::Any => true,
                    ExpectedSetting::Word(words) => value.as_str().is_some_and(|word| words.contains(&word)),
                    ExpectedSetting::Switch(is_on) => value.as_bool() == Some(*is_on),
                    ExpectedSetting::Nothing => value.is_null(),
                });
            if !is_known {
                return self.node_error(node_id, format!("setting {name} = {value} is not implemented"));
            }
        }
        Ok(())
    }

    pub(super) fn link_to(&self, node_id: &str, input: &str) -> Option<Link<'a>> {
        self.link_to_input.get(&(node_id, input)).copied()
    }

    pub(super) fn is_linked(&self, node_id: &str, input: &str) -> bool {
        self.link_to_input.contains_key(&(node_id, input))
    }

    pub(super) fn input_json(&self, node_id: &str, input: &str) -> &'a Value {
        &self.node_by_id[node_id]["in"][input]
    }

    pub(super) fn track_key_if_changed(&self, track_key: String) -> Option<String> {
        self.track_keys.contains(&track_key).then_some(track_key)
    }

    /// A node's input: what its link brings, or its constant.
    pub(super) fn read_input(&mut self, node_id: &str, input: &str, value_kind: ValueKind) -> GraphResult<Operand> {
        if let Some(link) = self.link_to(node_id, input) {
            let value = self.read_output(link.from_node, link.from_socket)?;
            // (by way of the sockets' own kinds, as in Blender)
            let value = self.convert_operand(value, ValueKind::of_socket_type(link.start_socket_type)?);
            let value = self.convert_operand(value, ValueKind::of_socket_type(link.end_socket_type)?);
            return Ok(self.convert_operand(value, value_kind));
        }
        let json = self.input_json(node_id, input);
        if let Some(implicit_source) = json["implicit"].as_str() {
            return match implicit_source {
                "normal" => Ok(self.add_step_reading_point("zn_normal", vec![], ValueKind::Vector)),
                "incoming" => Ok(self.add_step_reading_point("zn_incoming", vec![], ValueKind::Vector)),
                _ => self.node_error(
                    node_id,
                    format!("implicit input {input} = {implicit_source} is not implemented"),
                ),
            };
        }
        let Some((value, written_kind)) = constant_from_json(json) else {
            return self.node_error(node_id, format!("input '{input}' has neither a link nor a value"));
        };
        let track_key = self.track_key_if_changed(format!("{node_id}/in/{input}"));
        Ok(self.convert_operand(
            Operand::Constant {
                value,
                kind: written_kind,
                track_key,
            },
            value_kind,
        ))
    }

    pub(super) fn read_inputs(
        &mut self,
        node_id: &str,
        input_names: &[&str],
        value_kind: ValueKind,
    ) -> GraphResult<Vec<Operand>> {
        input_names
            .iter()
            .map(|input_name| self.read_input(node_id, input_name, value_kind))
            .collect()
    }

    pub(super) fn number_input(&mut self, node_id: &str, input: &str) -> GraphResult<Operand> {
        self.read_input(node_id, input, ValueKind::Number)
    }

    pub(super) fn vector_input(&mut self, node_id: &str, input: &str) -> GraphResult<Operand> {
        self.read_input(node_id, input, ValueKind::Vector)
    }

    pub(super) fn color_input(&mut self, node_id: &str, input: &str) -> GraphResult<Operand> {
        self.read_input(node_id, input, ValueKind::Color)
    }

    /// An input that is not implemented must not be linked, animated or other than `expected`, where it changes
    /// nothing.
    pub(super) fn expect_unused(&self, node_id: &str, input: &str, expected: f32) -> GraphResult<()> {
        let json = self.input_json(node_id, input);
        let is_linked = self.is_linked(node_id, input);
        if json.is_null() && !is_linked {
            return Ok(()); // the socket does not exist in this Blender version
        }
        let is_expected = constant_from_json(json)
            .is_some_and(|(value, kind)| Operand::fixed_constant(value, kind).is_always(expected));
        if is_linked || !is_expected {
            return self.node_error(
                node_id,
                format!("input '{input}' is used (link or value other than {expected}); not implemented"),
            );
        }
        if self.track_key_if_changed(format!("{node_id}/in/{input}")).is_some() {
            return self.node_error(
                node_id,
                format!("input '{input}' is animated, which is not implemented"),
            );
        }
        Ok(())
    }

    fn read_output(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        let node_and_output = (node_id.to_string(), output.to_string());
        if let Some(known_operand) = self.known_outputs.get(&node_and_output) {
            return Ok(known_operand.clone());
        }
        let value = self.read_without_cycle(node_id, |reader| reader.read_value_node(node_id, output))?;
        self.known_outputs.insert(node_and_output, value.clone());
        Ok(value)
    }

    /// Reads with no memory of what is known, and forgets what it learned: an image that is a colour as well is then
    /// read for both, each in its own way.
    pub(super) fn with_fresh_memory<T>(&mut self, read_graph: impl FnOnce(&mut Self) -> T) -> T {
        let operands_known_outside = std::mem::take(&mut self.known_outputs);
        let result = read_graph(self);
        self.known_outputs = operands_known_outside;
        result
    }

    /// An input as a list of its own, to be worked out at places beside the point. Out: its number in
    /// `StepList::inner_lists`.
    pub(super) fn read_inner_list(&mut self, node_id: &str, input: &str, value_kind: ValueKind) -> GraphResult<usize> {
        let outer_list = std::mem::take(&mut self.step_list);
        let result = self.with_fresh_memory(|reader| reader.read_input(node_id, input, value_kind));
        let mut inner_list = std::mem::replace(&mut self.step_list, outer_list);
        inner_list.results = vec![result?];
        // (a bump's height always gets its own)
        if value_kind == ValueKind::Vector
            && let Some(same_list_index) = self
                .step_list
                .inner_lists
                .iter()
                .position(|other_list| *other_list == inner_list)
        {
            return Ok(same_list_index);
        }
        self.step_list.inner_lists.push(inner_list);
        Ok(self.step_list.inner_lists.len() - 1)
    }

    pub(super) fn add_step_unless_known(
        &mut self,
        function: &str,
        operands: Vec<Operand>,
        result: ValueKind,
    ) -> Operand {
        self.add_step_or_known_result(function, operands, result, false)
    }

    pub(super) fn add_step_reading_point(
        &mut self,
        function: &str,
        operands: Vec<Operand>,
        result: ValueKind,
    ) -> Operand {
        self.add_step_or_known_result(function, operands, result, true)
    }

    fn add_step_or_known_result(
        &mut self,
        function: &str,
        operands: Vec<Operand>,
        result: ValueKind,
        reads_point: bool,
    ) -> Operand {
        fold::known_result(function, &operands, result).unwrap_or_else(|| {
            self.add_or_find_step(Step {
                function: function.into(),
                operands,
                result,
                reads_point,
                inner_list_index: None,
            })
        })
    }

    /// Adds a step, or finds the same one.
    pub(super) fn add_or_find_step(&mut self, step: Step) -> Operand {
        let result = step.result;
        let steps = &mut self.step_list.steps;
        let step_index = steps
            .iter()
            .position(|other_step| *other_step == step)
            .unwrap_or_else(|| {
                steps.push(step);
                steps.len() - 1
            });
        Operand::Step(step_index, result)
    }

    pub(super) fn convert_operand(&mut self, value: Operand, wanted_kind: ValueKind) -> Operand {
        use ValueKind::*;
        let function = match (value.kind(), wanted_kind) {
            (own_kind, wanted_kind) if own_kind == wanted_kind => return value,
            (Number, Vector) => "zn_number_to_vector",
            (Number, _) => "zn_number_to_color",
            (Vector, Number) => "zn_vector_to_number",
            (Vector, _) => "zn_vector_to_color",
            (Color, Number) => "zn_color_to_number",
            (Color, _) => "zn_color_to_vector",
        };
        self.add_step_unless_known(function, vec![value], wanted_kind)
    }

    /// An attribute of the mesh, by name; "uv:NAME" is a UV map, "tan:NAME" the tangent to it.
    pub(super) fn attribute_operand(&mut self, attribute_name: &str) -> GraphResult<Operand> {
        if self.is_reading_height && !self.knows_slopes {
            self.notes.push(format!(
                "the bump's height reads '{attribute_name}', held constant around the point: its slope is lost"
            ));
        }
        let attribute_index = self
            .attribute_names
            .iter()
            .position(|attribute| attribute == attribute_name)
            .unwrap_or_else(|| {
                self.attribute_names.push(attribute_name.into());
                self.attribute_names.len() - 1
            });
        if attribute_index >= MOST_ATTRIBUTES {
            return Err(format!(
                "more than {MOST_ATTRIBUTES} attributes in one material ({:?})",
                self.attribute_names
            ));
        }
        Ok(self.add_step_reading_point(&format!("zn_attribute{attribute_index}"), vec![], ValueKind::Color))
    }

    /// How large one pixel is in this coordinate: a function of nodes.metal and a factor. None: cannot be told, so what
    /// is read there is not filtered.
    pub(super) fn footprint_function(&self, node_id: &str, input: &str) -> Option<(&'static str, f32)> {
        let link = self.link_to(node_id, input)?;
        let source_node_id = link.from_node;
        let footprint_scaled_by = |factor: &str| {
            let (function, scale) = self.footprint_function(source_node_id, "Vector")?;
            let (value, _) = constant_from_json(self.input_json(source_node_id, factor))?;
            let largest_component = value[..3].iter().fold(0f32, |largest_component, component| {
                largest_component.max(component.abs())
            });
            Some((function, scale * largest_component))
        };
        match (self.node_type(source_node_id), link.from_socket) {
            ("ShaderNodeTexCoord", "Object") => Some(("zn_footprint_object", 1.0)),
            ("ShaderNodeNewGeometry", "Position") => Some(("zn_footprint_world", 1.0)),
            ("ShaderNodeMapping", _) if !self.is_linked(source_node_id, "Scale") => footprint_scaled_by("Scale"),
            ("ShaderNodeVectorMath", _)
                if self.setting(source_node_id, "operation") == "MULTIPLY"
                    && !self.is_linked(source_node_id, "Vector_001") =>
            {
                footprint_scaled_by("Vector_001")
            }
            _ => None,
        }
    }

    /// An input is a straight (affine) function of the place on a triangle: one step along the footprint then tells its
    /// change exactly.
    pub(super) fn is_linear(&self, node_id: &str, input: &str) -> bool {
        let Some(link) = self.link_to(node_id, input) else {
            return self.input_json(node_id, input)["implicit"].is_null();
        };
        let source_node_id = link.from_node;
        let is_source_unlinked = |source_input: &str| !self.is_linked(source_node_id, source_input);
        let is_source_linear = |source_input: &str| self.is_linear(source_node_id, source_input);
        let is_product = |one_input: &str, other_input: &str| {
            is_source_unlinked(other_input) && is_source_linear(one_input)
                || is_source_unlinked(one_input) && is_source_linear(other_input)
        };
        let operation = self.setting(source_node_id, "operation").as_str();
        match (self.node_type(source_node_id), link.from_socket) {
            ("ShaderNodeValue" | "ShaderNodeRGB" | "ShaderNodeUVMap", _)
            | ("ShaderNodeTexCoord", "Object")
            | ("ShaderNodeNewGeometry", "Position") => true,
            ("ShaderNodeAttribute", output) => output != "Fac",
            ("ShaderNodeMapping", _) => {
                ["Location", "Rotation", "Scale"].into_iter().all(is_source_unlinked) && is_source_linear("Vector")
            }
            ("ShaderNodeSeparateXYZ", _) => is_source_linear("Vector"),
            ("ShaderNodeCombineXYZ", _) => ["X", "Y", "Z"].into_iter().all(is_source_linear),
            ("ShaderNodeVectorMath", _) => match operation {
                Some("ADD" | "SUBTRACT") => is_source_linear("Vector") && is_source_linear("Vector_001"),
                Some("MULTIPLY") => is_product("Vector", "Vector_001"),
                Some("DIVIDE") => is_source_unlinked("Vector_001") && is_source_linear("Vector"),
                Some("SCALE") => is_source_unlinked("Scale") && is_source_linear("Vector"),
                _ => false,
            },
            ("ShaderNodeMath", _) if self.setting(source_node_id, "use_clamp") == false => match operation {
                Some("ADD" | "SUBTRACT") => is_source_linear("Value") && is_source_linear("Value_001"),
                Some("MULTIPLY") => is_product("Value", "Value_001"),
                Some("DIVIDE") => is_source_unlinked("Value_001") && is_source_linear("Value"),
                Some("MULTIPLY_ADD") => is_product("Value", "Value_001") && is_source_linear("Value_002"),
                _ => false,
            },
            _ => false,
        }
    }
}

/// What a node's setting may be.
pub(super) enum ExpectedSetting {
    Any,
    Word(&'static [&'static str]),
    Switch(bool),
    Nothing,
}
