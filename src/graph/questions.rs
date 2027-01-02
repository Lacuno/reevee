//! What the rest of the program asks about a material's graph: roughly its colours, and what a change of its values
//! does to the stored light.
use super::*;

/// Roughly what a material throws back and sends out.
pub struct GraphSurface {
    pub color: [f32; 3],
    /// of the closure, in a mix with a transparent one
    pub closure_weight: f32,
    pub metallic: f32,
    pub emission: [f32; 3],
}

impl CompiledGraphs {
    /// For the choice of what gets rays of its own, never for the picture. Whatever stands on an image, a noise or an
    /// angle counts as a half.
    pub fn approximate_surface_of(&self, material_index: usize, parameters: &[[f32; 4]]) -> GraphSurface {
        const A_HALF: [f32; 4] = [0.5, 0.5, 0.5, 1.0];
        let step_list = &self.step_lists[material_index];
        let material = &self.materials[material_index];
        let value_of_operand = |operand: &Operand, results: &[[f32; 4]]| match operand {
            Operand::Step(step_index, _) => results[*step_index],
            Operand::Constant { value, track_key, .. } => {
                material.current_value(*value, track_key.as_deref(), parameters)
            }
        };
        let mut results: Vec<[f32; 4]> = Vec::with_capacity(step_list.steps.len());
        for step in &step_list.steps {
            let operands: Vec<Operand> = step
                .operands
                .iter()
                .map(|operand| Operand::fixed_constant(value_of_operand(operand, &results), operand.kind()))
                .collect();
            let is_same_everywhere = !step.reads_point && step.inner_list_index.is_none();
            let known_value = is_same_everywhere
                .then(|| fold::known_result(&step.function, &operands, step.result))
                .flatten()
                .and_then(|result| result.fixed_value());
            results.push(known_value.unwrap_or(A_HALF));
        }
        let number_of_field = |field: SurfaceField| value_of_operand(step_list.result(field), &results)[0];
        let color_from_field = |field: SurfaceField| {
            let value = value_of_operand(step_list.result(field), &results);
            [value[0].max(0.0), value[1].max(0.0), value[2].max(0.0)]
        };
        let (color, weight, metallic) = match material.lobe {
            Lobe::Principled => (
                color_from_field(SurfaceField::Base),
                number_of_field(SurfaceField::PrincipledWeight),
                number_of_field(SurfaceField::Metallic),
            ),
            Lobe::Diffuse => (color_from_field(SurfaceField::Diffuse), 1.0, 0.0),
            Lobe::Glossy => (color_from_field(SurfaceField::Glossy), 1.0, 1.0),
        };
        let emission = value_of_operand(step_list.result(SurfaceField::Emission), &results);
        GraphSurface {
            color,
            closure_weight: weight,
            metallic,
            emission: [emission[0].max(0.0), emission[1].max(0.0), emission[2].max(0.0)],
        }
    }

    /// Light gets through in some frame: by a hole, by a part that is faded, or as through glass.
    pub fn lets_light_through(&self, material_index: usize) -> bool {
        let transmission = self.step_lists[material_index].result(SurfaceField::Transmission);
        self.materials[material_index].is_transparent || transmission.fixed_value().is_none_or(|value| value[0] > 0.0)
    }

    /// The material's track changes nothing but how strongly, and in what colour, it shines, in proportion to the
    /// values.
    pub fn changes_emission_only(&self, material_index: usize) -> bool {
        const FUNCTIONS_KEEPING_PROPORTION: [&str; 10] = [
            "zn_mul",
            "zn_vector_mul",
            "zn_vector_scale",
            "zn_add",
            "zn_vector_add",
            "zn_sub",
            "zn_number_to_vector",
            "zn_number_to_color",
            "zn_color_to_vector",
            "zn_vector_to_color",
        ];
        let step_list = &self.step_lists[material_index];
        let mut inner_constants = step_list.inner_lists.iter().flat_map(|inner| inner.constants());
        if inner_constants.any(Operand::is_changed_by_track) {
            return false;
        }
        let mut step_changes: Vec<bool> = Vec::with_capacity(step_list.steps.len());
        let is_changing = |operand: &Operand, step_changes: &[bool]| match operand {
            Operand::Step(step_index, _) => step_changes[*step_index],
            constant => constant.is_changed_by_track(),
        };
        for step in &step_list.steps {
            let is_changed = step.operands.iter().any(|operand| is_changing(operand, &step_changes));
            if is_changed && !FUNCTIONS_KEEPING_PROPORTION.contains(&&step.function[..]) {
                return false;
            }
            step_changes.push(is_changed);
        }
        let emission = SurfaceField::Emission as usize;
        step_list
            .results
            .iter()
            .enumerate()
            .all(|(field, result)| is_changing(result, &step_changes) == (field == emission))
    }

    /// The track's value `changed_track_key` changes nothing in the stored light at the values that `parameters` holds:
    /// whatever it is, some factor on its way is 0 (a pattern that runs along a pipe, weighted by a warmth that is 0)
    /// or a limit cuts it off. Worked out with the range that each step's result can have. `attribute_ranges`: those of
    /// the material's attributes over the whole scene, where known. What is not known here counts as "may change".
    pub fn leaves_light_unchanged_now(
        &self,
        material_index: usize,
        changed_track_key: &str,
        parameters: &[[f32; 4]],
        attribute_ranges: &[Option<(f32, f32)>],
    ) -> bool {
        let step_list = &self.step_lists[material_index];
        let material = &self.materials[material_index];
        let influence_on = |operand: &Operand, results: &[Influence]| match operand {
            Operand::Step(step_index, _) => results[*step_index],
            Operand::Constant { value, kind, track_key } => {
                if track_key.as_deref() == Some(changed_track_key) {
                    return Influence {
                        may_change: true,
                        value_range: None,
                    };
                }
                let value = material.current_value(*value, track_key.as_deref(), parameters);
                Influence {
                    may_change: false,
                    value_range: ValueRange::range_of_values(&value[..kind.used_component_count()]),
                }
            }
        };
        let mut results: Vec<Influence> = Vec::with_capacity(step_list.steps.len());
        for step in &step_list.steps {
            let operands: Vec<Influence> = step
                .operands
                .iter()
                .map(|operand| influence_on(operand, &results))
                .collect();
            let is_changed = |operand: &&Operand| match operand {
                Operand::Constant { track_key, .. } => track_key.as_deref() == Some(changed_track_key),
                Operand::Step(..) => false,
            };
            let inner_reads_changed_value = step
                .inner_list_index
                .is_some_and(|inner| step_list.inner_lists[inner].constants().iter().any(is_changed));
            results.push(influence_on_step_result(
                step,
                &operands,
                inner_reads_changed_value,
                attribute_ranges,
            ));
        }
        step_list
            .results
            .iter()
            .all(|result| !influence_on(result, &results).may_change)
    }
}

/// What a changing value does to a result.
#[derive(Clone, Copy)]
struct Influence {
    may_change: bool,
    /// of all components together; none: not known
    value_range: Option<ValueRange>,
}

#[derive(Clone, Copy, PartialEq)]
struct ValueRange {
    lowest: f64,
    highest: f64,
}

impl ValueRange {
    fn range_of_values(values: &[f32]) -> Option<ValueRange> {
        let values_as_f64 = || values.iter().map(|&value| value as f64);
        values_as_f64().all(f64::is_finite).then(|| ValueRange {
            lowest: values_as_f64().fold(f64::MAX, f64::min),
            highest: values_as_f64().fold(f64::MIN, f64::max),
        })
    }

    fn product_with(self, other: ValueRange) -> ValueRange {
        let products = [
            self.lowest * other.lowest,
            self.lowest * other.highest,
            self.highest * other.lowest,
            self.highest * other.highest,
        ];
        ValueRange {
            lowest: products.iter().copied().fold(f64::MAX, f64::min),
            highest: products.iter().copied().fold(f64::MIN, f64::max),
        }
    }

    fn sum_with(self, other: ValueRange) -> ValueRange {
        ValueRange {
            lowest: self.lowest + other.lowest,
            highest: self.highest + other.highest,
        }
    }

    fn difference_with(self, other: ValueRange) -> ValueRange {
        ValueRange {
            lowest: self.lowest - other.highest,
            highest: self.highest - other.lowest,
        }
    }
}

impl Influence {
    fn always_this_number(x: f64) -> Influence {
        Influence {
            may_change: false,
            value_range: Some(ValueRange { lowest: x, highest: x }),
        }
    }

    fn is_always(&self, x: f64) -> bool {
        !self.may_change && self.value_range == Some(ValueRange { lowest: x, highest: x })
    }
}

fn influence_on_step_result(
    step: &Step,
    operands: &[Influence],
    inner_reads_changed_value: bool,
    attribute_ranges: &[Option<(f32, f32)>],
) -> Influence {
    let may_change = inner_reads_changed_value || operands.iter().any(|operand| operand.may_change);
    let influence_with_range = |value_range: Option<ValueRange>| Influence {
        may_change,
        value_range,
    };
    let range_of_two = |compute: fn(ValueRange, ValueRange) -> ValueRange| {
        Some(compute(operands[0].value_range?, operands[1].value_range?))
    };
    let a_factor_is_zero = || operands[0].is_always(0.0) || operands[1].is_always(0.0);
    match &step.function[..] {
        // (the light passes know no bumps: `constants_only_of_bumps`)
        "zn_bump" => operands[2],
        "zn_normal_map" => Influence {
            may_change: false,
            value_range: None,
        },
        "zn_mul" | "zn_vector_mul" | "zn_vector_scale" if a_factor_is_zero() => Influence::always_this_number(0.0),
        "zn_mul" | "zn_vector_mul" | "zn_vector_scale" => influence_with_range(range_of_two(ValueRange::product_with)),
        "zn_multiply_add" if a_factor_is_zero() => operands[2],
        "zn_multiply_add" => influence_with_range(
            range_of_two(ValueRange::product_with)
                .zip(operands[2].value_range)
                .map(|(product, summand)| product.sum_with(summand)),
        ),
        "zn_add" | "zn_vector_add" => influence_with_range(range_of_two(ValueRange::sum_with)),
        "zn_sub" | "zn_vector_sub" => influence_with_range(range_of_two(ValueRange::difference_with)),
        "zn_sin" | "zn_cos" => influence_with_range(Some(ValueRange {
            lowest: -1.0,
            highest: 1.0,
        })),
        "zn_clamp01" => match operands[0].value_range {
            Some(value_range) if value_range.highest <= 0.0 => Influence::always_this_number(0.0),
            Some(value_range) if value_range.lowest >= 1.0 => Influence::always_this_number(1.0),
            Some(value_range) => influence_with_range(Some(ValueRange {
                lowest: value_range.lowest.max(0.0),
                highest: value_range.highest.min(1.0),
            })),
            None => influence_with_range(Some(ValueRange {
                lowest: 0.0,
                highest: 1.0,
            })),
        },
        "zn_max" => match (operands[0].value_range, operands[1].value_range) {
            (Some(first), Some(second)) if first.lowest >= second.highest => operands[0],
            (Some(first), Some(second)) if second.lowest >= first.highest => operands[1],
            _ => influence_with_range(range_of_two(|first, second| ValueRange {
                lowest: first.lowest.max(second.lowest),
                highest: first.highest.max(second.highest),
            })),
        },
        "zn_min" => match (operands[0].value_range, operands[1].value_range) {
            (Some(first), Some(second)) if first.highest <= second.lowest => operands[0],
            (Some(first), Some(second)) if second.highest <= first.lowest => operands[1],
            _ => influence_with_range(range_of_two(|first, second| ValueRange {
                lowest: first.lowest.min(second.lowest),
                highest: first.highest.min(second.highest),
            })),
        },
        // (the plain blends too: `known_result`)
        blend if blend.starts_with("zn_mix") && operands[0].is_always(0.0) => operands[1],
        "zn_mix" | "zn_mix_vector" | "zn_mix_float" if operands[0].is_always(1.0) => operands[2],
        "zn_number_to_vector" | "zn_number_to_color" | "zn_color_to_vector" | "zn_vector_to_color" => operands[0],
        // (a mean: a hair of room for the rounding, but none about 0)
        "zn_mean_of_attribute" => operands[0],
        function if function.starts_with("zn_attribute") => {
            let number = function["zn_attribute".len()..].parse::<usize>().ok();
            let value_range = number.and_then(|attribute_index| *attribute_ranges.get(attribute_index)?);
            Influence {
                may_change: false,
                value_range: value_range.map(|(low, high)| ValueRange {
                    lowest: low as f64,
                    highest: high as f64,
                }),
            }
        }
        _ => influence_with_range(None),
    }
}
