//! Blender's nodes that give a number, a vector or a colour. Each becomes one step or a few.
use super::node_tables::{COLOR_BLENDS, NUMBER_OPERATIONS, VECTOR_OPERATIONS};
use super::reader::{ExpectedSetting, GraphReader, GraphResult};
use super::*;
use ExpectedSetting::{Any, Nothing, Switch, Word};
use ValueKind::{Color, Number, Vector};

impl GraphReader<'_> {
    pub(super) fn read_value_node(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        match self.node_type(node_id) {
            "ShaderNodeValue" => self.read_constant(node_id, Number, "no value"),
            "ShaderNodeRGB" => self.read_constant(node_id, Color, "no colour"),
            "ShaderNodeMath" => self.read_number_operation(node_id),
            "ShaderNodeVectorMath" => self.read_vector_operation(node_id, output),
            "ShaderNodeMix" => self.read_mix(node_id),
            "ShaderNodeMapRange" => self.read_map_range(node_id),
            "ShaderNodeClamp" => self.read_clamp(node_id),
            "ShaderNodeSeparateXYZ" => self.read_separate(node_id, output),
            "ShaderNodeCombineXYZ" => {
                self.expect_settings(node_id, &[])?;
                let axes = self.read_inputs(node_id, &["X", "Y", "Z"], Number)?;
                Ok(self.add_step_unless_known("zn_xyz", axes, Vector))
            }
            "ShaderNodeHueSaturation" => {
                self.expect_settings(node_id, &[])?;
                let mut operands = self.read_inputs(node_id, &["Hue", "Saturation", "Value", "Fac"], Number)?;
                operands.push(self.color_input(node_id, "Color")?);
                Ok(self.add_step_unless_known("zn_hue_saturation_value", operands, Color))
            }
            "ShaderNodeMapping" => {
                self.expect_settings(node_id, &[("vector_type", Word(&["POINT"]))])?;
                let operands = self.read_inputs(node_id, &["Vector", "Location", "Rotation", "Scale"], Vector)?;
                Ok(self.add_step_unless_known("zn_mapping_point", operands, Vector))
            }
            "ShaderNodeTexNoise" => self.read_noise(node_id, output),
            "ShaderNodeTexVoronoi" => self.read_voronoi(node_id, output),
            "ShaderNodeTexWhiteNoise" => self.read_white_noise(node_id, output),
            "ShaderNodeTexCoord"
            | "ShaderNodeNewGeometry"
            | "ShaderNodeCameraData"
            | "ShaderNodeAttribute"
            | "ShaderNodeUVMap" => self.read_point_property(node_id, output),
            "ShaderNodeLayerWeight" => {
                self.expect_settings(node_id, &[])?;
                let operands = vec![
                    self.number_input(node_id, "Blend")?,
                    self.vector_input(node_id, "Normal")?,
                ];
                match output {
                    "Fresnel" => Ok(self.add_step_reading_point("zn_layer_fresnel", operands, Number)),
                    "Facing" => Ok(self.add_step_reading_point("zn_layer_facing", operands, Number)),
                    _ => self.unknown_output(node_id, output),
                }
            }
            "ShaderNodeBump" => self.read_bump(node_id),
            "ShaderNodeTexImage" => self.read_image(node_id, output),
            "ShaderNodeNormalMap" => self.read_normal_map(node_id),
            node_type => self.node_error(
                node_id,
                format!("node type {node_type} is not implemented (as a value)"),
            ),
        }
    }

    fn read_constant(&mut self, node_id: &str, value_kind: ValueKind, error_text: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[("value", Any)])?;
        match constant_from_json(self.setting(node_id, "value")) {
            Some((value, written_kind)) if written_kind == value_kind => Ok(Operand::Constant {
                value,
                kind: value_kind,
                track_key: self.track_key_if_changed(format!("{node_id}/props/value")),
            }),
            _ => self.node_error(node_id, error_text),
        }
    }

    fn read_number_operation(&mut self, node_id: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[("operation", Any), ("use_clamp", Any)])?;
        let operation = self.word_setting(node_id, "operation")?;
        let Some(&(_, function, operand_count)) = NUMBER_OPERATIONS.iter().find(|table_row| table_row.0 == operation)
        else {
            return self.node_error(node_id, format!("operation {operation} is not implemented"));
        };
        let operands = self.read_inputs(node_id, &["Value", "Value_001", "Value_002"][..operand_count], Number)?;
        let result = self.add_step_unless_known(function, operands, Number);
        Ok(if self.switch_setting(node_id, "use_clamp")? {
            self.add_step_unless_known("zn_clamp01", vec![result], Number)
        } else {
            result
        })
    }

    fn read_vector_operation(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[("operation", Any)])?;
        let operation = self.word_setting(node_id, "operation")?;
        if operation == "SCALE" {
            let operands = vec![
                self.vector_input(node_id, "Vector")?,
                self.number_input(node_id, "Scale")?,
            ];
            return Ok(self.add_step_unless_known("zn_vector_scale", operands, Vector));
        }
        let Some(&(_, function, operand_count, result_kind)) =
            VECTOR_OPERATIONS.iter().find(|table_row| table_row.0 == operation)
        else {
            return self.node_error(node_id, format!("operation {operation} is not implemented"));
        };
        let operands = self.read_inputs(node_id, &["Vector", "Vector_001"][..operand_count], Vector)?;
        if (result_kind == Number) != (output == "Value") {
            return self.unknown_output(node_id, output);
        }
        Ok(self.add_step_unless_known(function, operands, result_kind))
    }

    fn read_mix(&mut self, node_id: &str) -> GraphResult<Operand> {
        self.expect_settings(
            node_id,
            &[
                ("data_type", Any),
                ("factor_mode", Word(&["UNIFORM"])),
                ("blend_type", Any),
                ("clamp_factor", Any),
                ("clamp_result", Any),
            ],
        )?;
        let mut factor = self.number_input(node_id, "Factor_Float")?;
        if self.switch_setting(node_id, "clamp_factor")? {
            factor = self.add_step_unless_known("zn_clamp01", vec![factor], Number);
        }
        match self.word_setting(node_id, "data_type")? {
            "FLOAT" => {
                let operands = vec![
                    factor,
                    self.number_input(node_id, "A_Float")?,
                    self.number_input(node_id, "B_Float")?,
                ];
                Ok(self.add_step_unless_known("zn_mix_float", operands, Number))
            }
            "VECTOR" => {
                let operands = vec![
                    factor,
                    self.vector_input(node_id, "A_Vector")?,
                    self.vector_input(node_id, "B_Vector")?,
                ];
                Ok(self.add_step_unless_known("zn_mix_vector", operands, Vector))
            }
            "RGBA" => {
                let blend = self.word_setting(node_id, "blend_type")?;
                let Some(&(_, function)) = COLOR_BLENDS.iter().find(|table_row| table_row.0 == blend) else {
                    return self.node_error(node_id, format!("blend type {blend} is not implemented"));
                };
                let operands = vec![
                    factor,
                    self.color_input(node_id, "A_Color")?,
                    self.color_input(node_id, "B_Color")?,
                ];
                let result = self.add_step_unless_known(function, operands, Color);
                Ok(if self.switch_setting(node_id, "clamp_result")? {
                    self.add_step_unless_known("zn_clamp01_color", vec![result], Color)
                } else {
                    result
                })
            }
            data_type => self.node_error(node_id, format!("data type {data_type} is not implemented")),
        }
    }

    fn read_map_range(&mut self, node_id: &str) -> GraphResult<Operand> {
        self.expect_settings(
            node_id,
            &[
                ("data_type", Word(&["FLOAT"])),
                ("interpolation_type", Word(&["LINEAR"])),
                ("clamp", Any),
            ],
        )?;
        let operands = self.read_inputs(node_id, &["Value", "From Min", "From Max", "To Min", "To Max"], Number)?;
        let function = if self.switch_setting(node_id, "clamp")? {
            "zn_map_range_clamp"
        } else {
            "zn_map_range"
        };
        Ok(self.add_step_unless_known(function, operands, Number))
    }

    fn read_clamp(&mut self, node_id: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[("clamp_type", Any)])?;
        let operands = self.read_inputs(node_id, &["Value", "Min", "Max"], Number)?;
        match self.word_setting(node_id, "clamp_type")? {
            "MINMAX" => Ok(self.add_step_unless_known("zn_clamp", operands, Number)),
            "RANGE" => Ok(self.add_step_unless_known("zn_clamp_range", operands, Number)),
            clamp_type => self.node_error(node_id, format!("clamp type {clamp_type} is not implemented")),
        }
    }

    fn read_separate(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[])?;
        let vector = self.vector_input(node_id, "Vector")?;
        let function = match output {
            "X" => "zn_x",
            "Y" => "zn_y",
            "Z" => "zn_z",
            _ => return self.unknown_output(node_id, output),
        };
        Ok(self.add_step_unless_known(function, vec![vector], Number))
    }

    fn read_noise(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        self.expect_settings(
            node_id,
            &[
                ("noise_dimensions", Word(&["3D"])),
                ("noise_type", Word(&["FBM"])),
                ("normalize", Switch(true)),
            ],
        )?;
        self.expect_unused(node_id, "Distortion", 0.0)?;
        if output != "Fac" {
            return self.unknown_output(node_id, output);
        }
        let mut operands = vec![self.vector_input(node_id, "Vector")?];
        operands.extend(self.read_inputs(node_id, &["Scale", "Detail", "Roughness", "Lacunarity"], Number)?);
        operands.push(match self.footprint_function(node_id, "Vector") {
            Some((function, footprint_scale)) => {
                let footprint_size = self.add_step_reading_point(function, vec![], Number);
                self.add_step_unless_known(
                    "zn_mul",
                    vec![footprint_size, Operand::fixed_number(footprint_scale)],
                    Number,
                )
            }
            None => {
                self.notes.push(format!(
                    "{node_id}: the pixel's size in the noise's coordinate is not known, so it is not filtered"
                ));
                Operand::fixed_number(0.0)
            }
        });
        Ok(self.add_step_unless_known("zn_noise", operands, Number))
    }

    fn read_voronoi(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        self.expect_settings(
            node_id,
            &[
                ("voronoi_dimensions", Word(&["3D"])),
                ("feature", Word(&["F1"])),
                ("distance", Word(&["EUCLIDEAN"])),
                ("normalize", Switch(false)),
            ],
        )?;
        self.expect_unused(node_id, "Detail", 0.0)?;
        let mut operands = vec![self.vector_input(node_id, "Vector")?];
        operands.extend(self.read_inputs(node_id, &["Scale", "Randomness"], Number)?);
        let distance_and_color = self.add_step_unless_known("zn_voronoi_f1", operands, Color);
        match output {
            "Distance" => Ok(self.add_step_unless_known("zn_voronoi_distance", vec![distance_and_color], Number)),
            "Color" => Ok(self.add_step_unless_known("zn_voronoi_color", vec![distance_and_color], Color)),
            _ => self.unknown_output(node_id, output),
        }
    }

    fn read_white_noise(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[("noise_dimensions", Word(&["3D"]))])?;
        let coordinate = self.vector_input(node_id, "Vector")?;
        match output {
            "Value" => Ok(self.add_step_unless_known("zn_white_noise_value", vec![coordinate], Number)),
            "Color" => {
                let color = self.add_step_unless_known("zn_white_noise_color", vec![coordinate], Vector);
                Ok(self.add_step_unless_known("zn_vector_to_color", vec![color], Color))
            }
            _ => self.unknown_output(node_id, output),
        }
    }

    /// What a point knows of itself: where it is, how it lies, and its mesh's attributes there.
    fn read_point_property(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        let (function, kind) = match self.node_type(node_id) {
            "ShaderNodeTexCoord" => {
                self.expect_settings(node_id, &[("object", Nothing), ("from_instancer", Switch(false))])?;
                match output {
                    "Object" => ("zn_object", Vector),
                    _ => return self.unknown_output(node_id, output),
                }
            }
            "ShaderNodeNewGeometry" => {
                self.expect_settings(node_id, &[])?;
                match output {
                    "Position" => ("zn_position", Vector),
                    "Normal" => ("zn_normal", Vector),
                    "True Normal" => ("zn_true_normal", Vector),
                    "Incoming" => ("zn_incoming", Vector),
                    "Backfacing" => ("zn_backfacing", Number),
                    _ => return self.unknown_output(node_id, output),
                }
            }
            "ShaderNodeCameraData" => {
                self.expect_settings(node_id, &[])?;
                match output {
                    "View Distance" => ("zn_view_distance", Number),
                    _ => return self.unknown_output(node_id, output),
                }
            }
            "ShaderNodeUVMap" => {
                self.expect_settings(node_id, &[("uv_map", Any), ("from_instancer", Switch(false))])?;
                let coordinate = self.attribute_operand(&format!("uv:{}", self.word_setting(node_id, "uv_map")?))?;
                return Ok(self.add_step_unless_known("zn_color_to_vector", vec![coordinate], Vector));
            }
            _ => return self.read_mesh_attribute(node_id, output),
        };
        Ok(self.add_step_reading_point(function, vec![], kind))
    }

    fn read_mesh_attribute(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        self.expect_settings(
            node_id,
            &[("attribute_type", Word(&["GEOMETRY"])), ("attribute_name", Any)],
        )?;
        let attribute = self.attribute_operand(self.word_setting(node_id, "attribute_name")?)?;
        match output {
            "Fac" => Ok(self.add_step_unless_known("zn_mean_of_attribute", vec![attribute], Number)),
            "Vector" => Ok(self.add_step_unless_known("zn_color_to_vector", vec![attribute], Vector)),
            "Color" => Ok(attribute),
            _ => self.unknown_output(node_id, output),
        }
    }

    fn read_bump(&mut self, node_id: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[("invert", Any)])?;
        if self.is_reading_height {
            return self.node_error(node_id, "a bump inside another bump's height is not implemented");
        }
        self.expect_default_filter_width(node_id)?;
        let strength = self.number_input(node_id, "Strength")?;
        let mut distance = self.number_input(node_id, "Distance")?;
        if self.switch_setting(node_id, "invert")? {
            distance = self.add_step_unless_known("zn_mul", vec![distance, Operand::fixed_number(-1.0)], Number);
        }
        let normal = self.vector_input(node_id, "Normal")?;
        // the height is a list of its own: it is worked out at four places around the point
        self.is_reading_height = true;
        let height = self.read_inner_list(node_id, "Height", Number);
        self.is_reading_height = false;
        Ok(self.add_or_find_step(Step {
            function: "zn_bump".into(),
            operands: vec![strength, distance, normal],
            result: Vector,
            reads_point: true,
            inner_list_index: Some(height?),
        }))
    }

    /// Blender's filter width is the step of its own derivative. Here the step is the pixel's footprint, so only the
    /// default passes.
    fn expect_default_filter_width(&self, node_id: &str) -> GraphResult<()> {
        const DEFAULT_FILTER_WIDTH: f32 = 0.1;
        let json = self.input_json(node_id, "Filter Width");
        let is_linked = self.is_linked(node_id, "Filter Width");
        let is_default =
            matches!(constant_from_json(json), Some((value, Number)) if (value[0] - DEFAULT_FILTER_WIDTH).abs() < 1e-6);
        if is_linked || !json.is_null() && !is_default {
            return self.node_error(node_id, "Filter Width other than the default 0.1 is not implemented");
        }
        Ok(())
    }

    fn read_image(&mut self, node_id: &str, output: &str) -> GraphResult<Operand> {
        // in the order of their numbers in nodes.metal
        const EXTENSIONS: [&str; 4] = ["REPEAT", "EXTEND", "CLIP", "MIRROR"];
        const INTERPOLATIONS: [&str; 2] = ["Linear", "Closest"];
        self.expect_settings(
            node_id,
            &[
                ("image", Any),
                ("projection", Any),
                ("projection_blend", Any),
                ("extension", Any),
                ("interpolation", Any),
            ],
        )?;
        let image_setting = self.setting(node_id, "image");
        let number = image_setting.as_u64().or(image_setting["ref"].as_u64());
        let Some(image_index) = number.filter(|image_index| (*image_index as usize) < self.image_count) else {
            return self.node_error(
                node_id,
                format!("image {image_setting} of the scene's {}", self.image_count),
            );
        };
        let extension = self.word_setting(node_id, "extension")?;
        let Some(extension) = EXTENSIONS
            .iter()
            .position(|known_extension| *known_extension == extension)
        else {
            return self.node_error(node_id, format!("extension {extension} is not implemented"));
        };
        let interpolation = self.setting(node_id, "interpolation").as_str().unwrap_or("Linear");
        if !INTERPOLATIONS.contains(&interpolation) {
            return self.node_error(node_id, format!("interpolation {interpolation} is not implemented"));
        }
        let takes_nearest = interpolation == "Closest";
        let coordinate = self.vector_input(node_id, "Vector")?;
        let slope_operands = self.image_slopes(node_id, &coordinate)?;
        let image_index_operand = Operand::fixed_number(image_index as f32);
        let color = match self.word_setting(node_id, "projection")? {
            "FLAT" => {
                let function = format!("zn_image<{extension}, {takes_nearest}>");
                let operands = [vec![image_index_operand, coordinate], slope_operands].concat();
                self.add_step_reading_point(&function, operands, Color)
            }
            "BOX" => {
                let blend = self.setting(node_id, "projection_blend").as_f64().unwrap_or(0.0);
                let blend = Operand::fixed_number(blend.clamp(0.0, 1.0) as f32);
                let function = format!("zn_image_box<{extension}, {takes_nearest}>");
                let operands = [vec![image_index_operand, blend, coordinate], slope_operands].concat();
                self.add_step_reading_point(&function, operands, Color)
            }
            projection => return self.node_error(node_id, format!("projection {projection} is not implemented")),
        };
        match output {
            "Color" => Ok(color),
            "Alpha" => Ok(self.add_step_unless_known("zn_alpha", vec![color], Number)),
            _ => self.unknown_output(node_id, output),
        }
    }

    /// How the image's coordinate changes along the two axes of the pixel's footprint, which says how wide a part of
    /// the image is averaged.
    fn image_slopes(&mut self, node_id: &str, coordinate: &Operand) -> GraphResult<Vec<Operand>> {
        // In a bump's height the four places lie half a pixel to either side already: each averages over half as much.
        // In a normal map each averages over as much as one of 16 samples: the light on a groove is no straight
        // function of its normal, so the pixel's samples have to be lit one by one and averaged after. (Averaged
        // before, grooves a pixel wide went flat, and a roof seen from the street too light.)
        let averaged_width = if self.is_reading_height {
            0.5
        } else if self.is_reading_normal_map {
            0.25
        } else {
            1.0
        };
        let function_ending = if self.is_linear(node_id, "Vector") { "" } else { "_bent" };
        let coordinate_list = self.read_inner_list(node_id, "Vector", Vector)?;
        let slope_along = |axis: &str| Step {
            function: format!("{axis}{function_ending}"),
            operands: vec![coordinate.clone(), Operand::fixed_number(averaged_width)],
            result: Vector,
            reads_point: true,
            inner_list_index: Some(coordinate_list),
        };
        Ok(vec![
            self.add_or_find_step(slope_along("zn_axis1")),
            self.add_or_find_step(slope_along("zn_axis2")),
        ])
    }

    fn read_normal_map(&mut self, node_id: &str) -> GraphResult<Operand> {
        self.expect_settings(node_id, &[("space", Word(&["TANGENT"])), ("uv_map", Any)])?;
        let strength = self.number_input(node_id, "Strength")?;
        let was_in_normal_map = std::mem::replace(&mut self.is_reading_normal_map, true);
        let color = self.with_fresh_memory(|reader| reader.color_input(node_id, "Color"));
        self.is_reading_normal_map = was_in_normal_map;
        let color = color?;
        let tangent = self.attribute_operand(&format!("tan:{}", self.word_setting(node_id, "uv_map")?))?;
        Ok(self.add_step_reading_point("zn_normal_map", vec![strength, color, tangent], Vector))
    }
}
