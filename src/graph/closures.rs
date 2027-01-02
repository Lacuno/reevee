//! Blender's shader nodes. They are walked from the output with the weight of each branch; what they say together
//! becomes one surface: what shines, what lets the view through, and one closure that light falls on.
use super::node_tables::PRINCIPLED_MUST_BE_ZERO;
use super::reader::{ExpectedSetting, GraphReader, GraphResult};
use super::*;
use ExpectedSetting::{Any, Word};
use ValueKind::{Number, Vector};

const GGX_DISTRIBUTIONS: ExpectedSetting = Word(&["GGX", "MULTI_GGX"]);

struct WeightedColor {
    weight: Operand,
    color: Operand,
}

struct Principled {
    weight: Operand,
    base_color: Operand,
    metallic: Operand,
    roughness: Operand,
    ior: Operand,
    specular: Operand,
    transmission: Operand,
    normal: Operand,
}

#[derive(Default)]
struct Closures {
    emission: Vec<WeightedColor>,
    diffuse: Vec<WeightedColor>,
    /// lets the view through, tinted
    transparent: Vec<WeightedColor>,
    principled: Option<Principled>,
    /// and its roughness
    glossy: Option<(WeightedColor, Operand)>,
}

/// What the results of a graph's list are.
pub(super) struct SurfaceKind {
    pub(super) is_transparent: bool,
    pub(super) lobe: Lobe,
}

impl GraphReader<'_> {
    /// Reads the whole graph into `list`.
    pub(super) fn read_surface(&mut self, graph: &Value) -> GraphResult<SurfaceKind> {
        let outputs = graph["out"].as_object().ok_or("no outputs")?;
        let mut used_outputs = outputs.iter().filter(|(_, link_source)| !link_source.is_null());
        if let Some((other_output, _)) = used_outputs.find(|(output, _)| *output != "surface") {
            return Err(format!("the output '{other_output}' is not implemented"));
        }
        let mut closures = Closures::default();
        match outputs["surface"][0].as_str() {
            Some(node_id) if self.has_node(node_id) => {
                self.add_closures(node_id, Operand::fixed_number(1.0), &mut closures)?
            }
            _ => return Err("no surface output".into()),
        }
        let is_transparent = !closures.transparent.is_empty();
        let lobe = match (
            closures.principled.is_some(),
            !closures.diffuse.is_empty(),
            closures.glossy.is_some(),
        ) {
            (_, false, false) => Lobe::Principled,
            (false, true, false) => Lobe::Diffuse,
            (false, false, true) => Lobe::Glossy,
            _ => {
                return Err(
                    "more than one of Principled, Diffuse and Glossy in one material is not implemented".into(),
                );
            }
        };
        self.store_surface_results(closures);
        self.step_list.drop_unused_steps();
        let is_finite = |constant: &&Operand| matches!(constant, Operand::Constant { value, .. } if value.iter().all(|x| x.is_finite()));
        if !self.step_list.constants().iter().all(is_finite) {
            return Err("a constant is not finite".into());
        }
        Ok(SurfaceKind { is_transparent, lobe })
    }

    fn store_surface_results(&mut self, closures: Closures) {
        let plain_normal = self.add_step_reading_point("zn_normal", vec![], Vector);
        let principled = closures.principled.unwrap_or_else(|| Principled {
            weight: Operand::fixed_number(0.0),
            base_color: Operand::fixed_zero(Vector),
            metallic: Operand::fixed_number(0.0),
            roughness: Operand::fixed_number(1.0),
            ior: Operand::fixed_number(1.5),
            specular: Operand::fixed_number(0.0),
            transmission: Operand::fixed_number(0.0),
            normal: plain_normal.clone(),
        });
        let (glossy, glossy_roughness) = closures.glossy.unwrap_or_else(|| {
            let no_glossy = WeightedColor {
                weight: Operand::fixed_number(0.0),
                color: Operand::fixed_zero(Vector),
            };
            (no_glossy, Operand::fixed_number(1.0))
        });
        let glossy = self.add_up_weighted(vec![glossy]);
        let diffuse = self.add_up_weighted(closures.diffuse);
        let emission = self.add_up_weighted(closures.emission);
        let transparent = self.add_up_weighted(closures.transparent);
        // in the order of `SurfaceField`
        self.step_list.results = vec![
            principled.base_color,
            principled.weight,
            principled.metallic,
            principled.roughness,
            principled.ior,
            principled.specular,
            principled.transmission,
            principled.normal,
            diffuse,
            glossy,
            glossy_roughness,
            emission,
            transparent,
            plain_normal,
        ];
    }

    fn add_up_weighted(&mut self, weighted_colors: Vec<WeightedColor>) -> Operand {
        let no_color = Operand::fixed_zero(Vector);
        let mut color_sum = no_color.clone();
        for weighted_color in weighted_colors {
            let summand = self.add_step_unless_known(
                "zn_vector_scale",
                vec![weighted_color.color, weighted_color.weight],
                Vector,
            );
            color_sum = if color_sum == no_color {
                summand
            } else {
                self.add_step_unless_known("zn_vector_add", vec![color_sum, summand], Vector)
            };
        }
        color_sum
    }

    fn add_closures(&mut self, node_id: &str, weight: Operand, closures: &mut Closures) -> GraphResult<()> {
        self.read_without_cycle(node_id, |reader| {
            if weight.fixed_value().is_some_and(|value| value[0] == 0.0) {
                return Ok(());
            }
            reader.add_closures_of_open_node(node_id, weight, closures)
        })
    }

    fn add_closures_of_open_node(
        &mut self,
        node_id: &str,
        weight: Operand,
        closures: &mut Closures,
    ) -> GraphResult<()> {
        match self.node_type(node_id) {
            "ShaderNodeMixShader" => {
                self.expect_settings(node_id, &[])?;
                let factor = self.number_input(node_id, "Fac")?;
                let share_of_second = self.add_step_unless_known("zn_clamp01", vec![factor], Number);
                let share_of_first = self.add_step_unless_known(
                    "zn_sub",
                    vec![Operand::fixed_number(1.0), share_of_second.clone()],
                    Number,
                );
                for (input, shader_share) in [("Shader", share_of_first), ("Shader_001", share_of_second)] {
                    if let Some(link) = self.link_to(node_id, input) {
                        let weight = self.add_step_unless_known("zn_mul", vec![weight.clone(), shader_share], Number);
                        self.add_closures(link.from_node, weight, closures)?;
                    }
                }
            }
            "ShaderNodeAddShader" => {
                self.expect_settings(node_id, &[])?;
                for input in ["Shader", "Shader_001"] {
                    if let Some(link) = self.link_to(node_id, input) {
                        self.add_closures(link.from_node, weight.clone(), closures)?;
                    }
                }
            }
            "ShaderNodeEmission" => {
                self.expect_settings(node_id, &[])?;
                let (color, strength) = (
                    self.vector_input(node_id, "Color")?,
                    self.number_input(node_id, "Strength")?,
                );
                let weight = self.add_step_unless_known("zn_mul", vec![weight, strength], Number);
                closures.emission.push(WeightedColor { weight, color });
            }
            "ShaderNodeBsdfTransparent" => {
                self.expect_settings(node_id, &[])?;
                let color = self.vector_input(node_id, "Color")?;
                closures.transparent.push(WeightedColor { weight, color });
            }
            "ShaderNodeBsdfDiffuse" => {
                self.expect_settings(node_id, &[])?;
                self.expect_unused(node_id, "Roughness", 0.0)?;
                self.expect_no_own_normal(node_id)?;
                let color = self.vector_input(node_id, "Color")?;
                closures.diffuse.push(WeightedColor { weight, color });
            }
            "ShaderNodeBsdfAnisotropic" => {
                self.expect_settings(node_id, &[("distribution", GGX_DISTRIBUTIONS)])?;
                self.expect_unused(node_id, "Anisotropy", 0.0)?;
                self.expect_no_own_normal(node_id)?;
                if closures.glossy.is_some() {
                    return self.node_error(node_id, "a second glossy closure in one material is not implemented");
                }
                let (color, roughness) = (
                    self.vector_input(node_id, "Color")?,
                    self.number_input(node_id, "Roughness")?,
                );
                closures.glossy = Some((WeightedColor { weight, color }, roughness));
            }
            "ShaderNodeBsdfPrincipled" => self.add_principled(node_id, weight, closures)?,
            node_type => {
                return self.node_error(
                    node_id,
                    format!("node type {node_type} is not implemented (as a shader)"),
                );
            }
        }
        Ok(())
    }

    fn expect_no_own_normal(&self, node_id: &str) -> GraphResult<()> {
        if self.is_linked(node_id, "Normal") {
            return self.node_error(node_id, "a normal of its own is not implemented");
        }
        Ok(())
    }

    fn add_principled(&mut self, node_id: &str, weight: Operand, closures: &mut Closures) -> GraphResult<()> {
        self.expect_settings(
            node_id,
            &[
                ("distribution", GGX_DISTRIBUTIONS),
                ("subsurface_method", Any),
                ("glass", Word(&["GLASS", "REFRACTION"])),
                ("absorption", Any),
            ],
        )?;
        self.glass = match self.setting(node_id, "glass").as_str() {
            Some("GLASS") => Glass::Glass,
            Some("REFRACTION") => Glass::Refraction,
            _ => Glass::None,
        };
        let absorption = self.setting(node_id, "absorption");
        self.absorption = std::array::from_fn(|channel| absorption[channel].as_f64().unwrap_or(0.0).max(0.0) as f32);
        for input in PRINCIPLED_MUST_BE_ZERO {
            self.expect_unused(node_id, input, 0.0)?;
        }
        self.expect_unused(node_id, "Specular Tint", 1.0)?;
        if closures.principled.is_some() {
            return self.node_error(
                node_id,
                "a second Principled closure in one material is not implemented",
            );
        }
        let may_be_above_zero = |operand: &Operand| operand.fixed_value().is_none_or(|value| value[0] != 0.0);
        let alpha = self.number_input(node_id, "Alpha")?;
        let alpha = self.add_step_unless_known("zn_clamp01", vec![alpha], Number);
        let hole_weight = self.add_step_unless_known("zn_sub", vec![Operand::fixed_number(1.0), alpha.clone()], Number);
        let hole_weight = self.add_step_unless_known("zn_mul", vec![weight.clone(), hole_weight], Number);
        if may_be_above_zero(&hole_weight) {
            let color = Operand::fixed_constant([1.0; 4], Vector);
            closures.transparent.push(WeightedColor {
                weight: hole_weight,
                color,
            });
        }
        let weight = self.add_step_unless_known("zn_mul", vec![weight, alpha], Number);
        let emission_strength = self.number_input(node_id, "Emission Strength")?;
        if may_be_above_zero(&emission_strength) {
            let color = self.vector_input(node_id, "Emission Color")?;
            let weight = self.add_step_unless_known("zn_mul", vec![weight.clone(), emission_strength], Number);
            closures.emission.push(WeightedColor { weight, color });
        }
        closures.principled = Some(Principled {
            weight,
            base_color: self.vector_input(node_id, "Base Color")?,
            metallic: self.number_input(node_id, "Metallic")?,
            roughness: self.number_input(node_id, "Roughness")?,
            ior: self.number_input(node_id, "IOR")?,
            specular: self.number_input(node_id, "Specular IOR Level")?,
            transmission: self.number_input(node_id, "Transmission Weight")?,
            normal: self.vector_input(node_id, "Normal")?,
        });
        Ok(())
    }
}
