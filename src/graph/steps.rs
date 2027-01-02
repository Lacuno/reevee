//! A graph as a list of steps, one after the other, and as Metal.
use super::*;

#[derive(Clone, PartialEq, Debug)]
pub struct Step {
    /// a function of nodes.metal
    pub function: String,
    pub operands: Vec<Operand>,
    pub result: ValueKind,
    /// its first argument is the point that is shaded
    pub reads_point: bool,
    /// in `StepList::inner_lists`: for a bump the steps of its height, for the slopes of an image those of its coordinate
    pub inner_list_index: Option<usize>,
}

#[derive(Clone, PartialEq, Debug, Default)]
pub struct StepList {
    pub steps: Vec<Step>,
    /// by `SurfaceField`; a list of `inner` has one result
    pub results: Vec<Operand>,
    /// lists that are worked out at places beside the point
    pub inner_lists: Vec<StepList>,
}

/// What a material gives: the fields of `ZnSurface` in nodes.metal.
#[derive(Clone, Copy)]
#[allow(dead_code)] // (some are only written, by their place)
pub enum SurfaceField {
    Base,
    PrincipledWeight,
    Metallic,
    Roughness,
    Ior,
    Specular,
    Transmission,
    Normal,
    Diffuse,
    Glossy,
    GlossyRoughness,
    Emission,
    Behind,
    PlainNormal,
}

const SURFACE_FIELDS_IN_SHADER: [&str; 14] = [
    "base_color",
    "principled_weight",
    "metallic",
    "roughness",
    "ior",
    "specular",
    "transmission",
    "normal",
    "diffuse",
    "glossy",
    "glossy_roughness",
    "emission",
    "behind",
    "plain_normal",
];

impl StepList {
    pub(super) fn result(&self, field: SurfaceField) -> &Operand {
        &self.results[field as usize]
    }

    /// For every step: does a result need it? `reads(step, number)`: does the step's operand of that number count?
    fn steps_needed_by_results(&self, step_reads_operand: impl Fn(&Step, usize) -> bool) -> Vec<bool> {
        let mut is_needed = vec![false; self.steps.len()];
        let mark_step = |operand: &Operand, is_needed: &mut Vec<bool>| {
            if let Operand::Step(step_index, _) = operand {
                is_needed[*step_index] = true
            }
        };
        self.results
            .iter()
            .for_each(|operand| mark_step(operand, &mut is_needed));
        for (step_index, step) in self.steps.iter().enumerate().rev() {
            if is_needed[step_index] {
                for (operand_index, operand) in step.operands.iter().enumerate() {
                    if step_reads_operand(step, operand_index) {
                        mark_step(operand, &mut is_needed);
                    }
                }
            }
        }
        is_needed
    }

    /// Drops steps that nothing reads (working out what is known beforehand leaves some behind).
    pub(super) fn drop_unused_steps(&mut self) {
        self.inner_lists.iter_mut().for_each(StepList::drop_unused_steps);
        let is_step_needed = self.steps_needed_by_results(|_, _| true);
        let mut new_step_indices = Vec::with_capacity(is_step_needed.len());
        let mut kept_count = 0;
        for &is_needed in &is_step_needed {
            new_step_indices.push(kept_count);
            kept_count += is_needed as usize;
        }
        let mut needed_flags = is_step_needed.iter();
        self.steps.retain(|_| *needed_flags.next().unwrap());
        let operands_of_steps = self.steps.iter_mut().flat_map(|step| step.operands.iter_mut());
        for operand in operands_of_steps.chain(self.results.iter_mut()) {
            if let Operand::Step(step_index, _) = operand {
                *step_index = new_step_indices[*step_index];
            }
        }
        self.drop_unused_inner_lists();
    }

    fn drop_unused_inner_lists(&mut self) {
        let mut used_list_indices: Vec<usize> = vec![];
        for list_index in self.steps.iter().filter_map(|step| step.inner_list_index) {
            if !used_list_indices.contains(&list_index) {
                used_list_indices.push(list_index);
            }
        }
        self.inner_lists = used_list_indices
            .iter()
            .map(|&list_index| self.inner_lists[list_index].clone())
            .collect();
        for list_index in self.steps.iter_mut().filter_map(|step| step.inner_list_index.as_mut()) {
            *list_index = used_list_indices
                .iter()
                .position(|used_index| used_index == list_index)
                .unwrap();
        }
    }

    /// The view goes through as if nothing was there.
    pub(super) fn is_invisible(&self) -> bool {
        use SurfaceField::*;
        [PrincipledWeight, Diffuse, Glossy, Emission]
            .into_iter()
            .all(|field| self.result(field).is_always(0.0))
            && self.result(Behind).is_always(1.0)
    }

    /// For each of `constants`: does it go into a bump or a normal map and nowhere else? The light passes take every
    /// surface as smooth (there `zn_bump` gives its third argument back and `zn_normal_map` the plain normal), so the
    /// stored light is the same to the bit whatever these are.
    pub(super) fn constants_only_of_bumps(&self) -> Vec<bool> {
        const NORMAL_OF_BUMP: usize = 2;
        let step_reads_operand = |step: &Step, operand_index: usize| match &step.function[..] {
            "zn_bump" => operand_index == NORMAL_OF_BUMP,
            "zn_normal_map" => false,
            _ => true,
        };
        let is_needed = self.steps_needed_by_results(step_reads_operand);
        let needed_steps = || {
            self.steps
                .iter()
                .zip(&is_needed)
                .filter(|(_, is_needed)| **is_needed)
                .map(|(step, _)| step)
        };
        // in the order of `constants`
        let mut only_of_bumps = vec![];
        for (list_index, inner_list) in self.inner_lists.iter().enumerate() {
            let affects_light =
                needed_steps().any(|step| step.inner_list_index == Some(list_index) && step.function != "zn_bump");
            only_of_bumps.extend(inner_list.constants().iter().map(|_| !affects_light));
        }
        for (step, is_needed) in self.steps.iter().zip(&is_needed) {
            for (operand_index, operand) in step.operands.iter().enumerate() {
                if operand.is_constant() {
                    only_of_bumps.push(!is_needed || !step_reads_operand(step, operand_index));
                }
            }
        }
        let constants_of_results = self.results.iter().filter(|operand| operand.is_constant());
        only_of_bumps.extend(constants_of_results.map(|_| false));
        only_of_bumps
    }

    /// Every constant, always in the same order, those of the inner lists first.
    pub(super) fn constants(&self) -> Vec<&Operand> {
        let mut constants: Vec<&Operand> = self
            .inner_lists
            .iter()
            .flat_map(|inner_list| inner_list.constants())
            .collect();
        let of_steps = self.steps.iter().flat_map(|step| step.operands.iter());
        constants.extend(
            of_steps
                .chain(self.results.iter())
                .filter(|operand| operand.is_constant()),
        );
        constants
    }

    /// The list without its constants' values: materials of one shape share a function.
    pub fn shape(&self) -> String {
        let mut shape_text = String::new();
        for inner_list in &self.inner_lists {
            let _ = write!(shape_text, "{{{}}}", inner_list.shape());
        }
        let describe_operands = |operands: &[Operand]| {
            let operand_words = operands.iter().map(|operand| match operand {
                Operand::Step(step_index, _) => format!("r{step_index}"),
                Operand::Constant { kind, .. } => format!("{kind:?}"),
            });
            operand_words.collect::<Vec<_>>().join(",")
        };
        for step in &self.steps {
            let _ = write!(
                shape_text,
                "{}({}){:?};",
                step.function,
                describe_operands(&step.operands),
                step.inner_list_index
            );
        }
        let _ = write!(shape_text, "={}", describe_operands(&self.results));
        shape_text
    }

    /// The function `function_name` that gives a surface, and those of the inner lists before it. `constant_text` gives the text
    /// of the next constant, in the order of `constants`.
    pub(super) fn to_metal_function(
        &self,
        function_name: &str,
        constant_text: &mut dyn FnMut(&Operand) -> String,
    ) -> String {
        let (functions_before, mut function_body, results) = self.function_body(function_name, constant_text);
        function_body.push_str("  ZnSurface surface;\n");
        for (field, result) in SURFACE_FIELDS_IN_SHADER.iter().zip(results) {
            let _ = writeln!(function_body, "  surface.{field} = {result};");
        }
        function_body.push_str("  return surface;\n");
        format!(
            "{functions_before}{}",
            metal_function("ZnSurface", function_name, &function_body)
        )
    }

    /// Out: the functions of the inner lists, the lines of this one, and the text of its results.
    fn function_body(
        &self,
        function_name: &str,
        constant_text: &mut dyn FnMut(&Operand) -> String,
    ) -> (String, String, Vec<String>) {
        let inner_function_name = |list_index: usize| format!("{function_name}_inner{list_index}");
        let mut functions_before = String::new();
        for (list_index, inner_list) in self.inner_lists.iter().enumerate() {
            let inner_name = inner_function_name(list_index);
            let (inner_functions, mut function_body, results) = inner_list.function_body(&inner_name, constant_text);
            let _ = writeln!(function_body, "  return {};", results[0]);
            functions_before += &inner_functions;
            functions_before += &metal_function(inner_list.results[0].kind().metal_type(), &inner_name, &function_body);
        }
        let mut operand_text = |operand: &Operand| match operand {
            Operand::Step(step_index, _) => format!("step{step_index}"),
            constant => constant_text(constant),
        };
        let mut function_body = String::new();
        for (step_index, step) in self.steps.iter().enumerate() {
            let operands: Vec<String> = step.operands.iter().map(&mut operand_text).collect();
            let inner = step.inner_list_index.map(inner_function_name);
            function_body += &match inner {
                Some(coordinate) if step.function.starts_with("zn_axis") => {
                    image_slope_line(step_index, step, &coordinate, &operands)
                }
                Some(height) => bump_lines(step_index, &height, &operands),
                None => {
                    let point_argument = step.reads_point.then(|| "point".to_string());
                    let arguments: Vec<String> = point_argument.into_iter().chain(operands).collect();
                    format!(
                        "  {} step{step_index} = {}({});\n",
                        step.result.metal_type(),
                        step.function,
                        arguments.join(", ")
                    )
                }
            };
        }
        let results = self.results.iter().map(&mut operand_text).collect();
        (functions_before, function_body, results)
    }
}

fn metal_function(result: &str, name: &str, body: &str) -> String {
    format!("static {result} {name}(thread const ZnPoint& point, constant float4* parameters) {{\n{body}}}\n")
}

/// How an image's coordinate changes along one axis of the pixel's footprint: by one step where it is a straight
/// function of the place; where it is bent (its name ends in "_bent") by the smaller one of two short steps to either
/// side.
fn image_slope_line(step_index: usize, step: &Step, coordinate: &str, operands: &[String]) -> String {
    let axis = if step.function.starts_with("zn_axis1") {
        "point.footprint_long"
    } else {
        "point.footprint_short"
    };
    let (coordinate_here, width) = (&operands[0], &operands[1]);
    if step.function.ends_with("_bent") {
        format!(
            "  float3 step{step_index} = zn_smaller_step(\
             {coordinate}(zn_moved_point(point, {axis} * 0.125f), parameters) - {coordinate_here}, \
             {coordinate_here} - {coordinate}(zn_moved_point(point, {axis} * -0.125f), parameters)) \
             * (8.0f * ZN_IMAGE_WIDTH * {width});\n"
        )
    } else {
        format!(
            "  float3 step{step_index} = ({coordinate}(zn_moved_point(point, {axis}), parameters) - {coordinate_here}) \
             * (ZN_IMAGE_WIDTH * {width});\n"
        )
    }
}

/// A bump asks for its height at four places around the point.
fn bump_lines(step_index: usize, height_function: &str, operands: &[String]) -> String {
    let (strength, distance, normal) = (&operands[0], &operands[1], &operands[2]);
    let height_at = |step: &str| format!("{height_function}(zn_moved_point(point, {step}), parameters)");
    format!(
        "  float3 step{step_index} = {normal};\n  if (point.uses_bumps && {strength} > 0.0f) {{\n    \
         ZnBumpStep step = zn_bump_step(point);\n    \
         float4 heights = float4({}, {}, {}, {});\n    \
         step{step_index} = zn_bump(step, heights, {strength}, {distance}, {normal});\n  }}\n",
        height_at("step.half_step_1"),
        height_at("-step.half_step_1"),
        height_at("step.half_step_2"),
        height_at("-step.half_step_2"),
    )
}
