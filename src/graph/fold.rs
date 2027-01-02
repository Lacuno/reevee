//! Works out beforehand what does not depend on the point or the frame.
use super::*;

/// The result of a step, where it is known: from constants, and from factors of 0 and 1 (most of the factors that make
/// things glow are 0 all film long).
pub(super) fn known_result(function: &str, operands: &[Operand], result: ValueKind) -> Option<Operand> {
    let operand_is_always = |operand_index: usize, first_number: f32| {
        operands
            .get(operand_index)
            .is_some_and(|operand| operand.is_always(first_number))
    };
    let operand_as_result = |operand_index: usize| Some(operands[operand_index].clone());
    match function {
        "zn_mul" | "zn_vector_mul" | "zn_vector_scale" if operand_is_always(0, 0.0) || operand_is_always(1, 0.0) => {
            return Some(Operand::fixed_zero(result));
        }
        "zn_mul" | "zn_vector_mul" if operand_is_always(0, 1.0) => return operand_as_result(1),
        "zn_mul" | "zn_vector_mul" | "zn_vector_scale" if operand_is_always(1, 1.0) => return operand_as_result(0),
        "zn_add" | "zn_vector_add" if operand_is_always(0, 0.0) => return operand_as_result(1),
        "zn_add" | "zn_vector_add" | "zn_sub" | "zn_vector_sub" if operand_is_always(1, 0.0) => {
            return operand_as_result(0);
        }
        "zn_mix" | "zn_mix_vector" | "zn_mix_float" if operand_is_always(0, 0.0) => return operand_as_result(1),
        "zn_mix" | "zn_mix_vector" | "zn_mix_float" if operand_is_always(0, 1.0) => return operand_as_result(2),
        blend if blend.starts_with("zn_mix_") && operand_is_always(0, 0.0) => return operand_as_result(1),
        _ => {}
    }
    if operands.is_empty() {
        return None;
    }
    let values: Vec<[f32; 4]> = operands.iter().map(Operand::fixed_value).collect::<Option<_>>()?;
    let first_value = values[0];
    let second_value = values.get(1).copied().unwrap_or_default();
    let (first_number, second_number) = (first_value[0], second_value[0]);
    let for_each_component = |compute_component: &dyn Fn(usize) -> f32| {
        Some([compute_component(0), compute_component(1), compute_component(2), 1.0])
    };
    let vector_result = match function {
        "zn_number_to_vector" | "zn_number_to_color" => Some([first_number, first_number, first_number, 1.0]),
        "zn_color_to_vector" | "zn_vector_to_color" => for_each_component(&|axis| first_value[axis]),
        "zn_vector_scale" => for_each_component(&|axis| first_value[axis] * second_number),
        "zn_vector_mul" => for_each_component(&|axis| first_value[axis] * second_value[axis]),
        "zn_vector_add" => for_each_component(&|axis| first_value[axis] + second_value[axis]),
        _ => None,
    };
    if let Some(value) = vector_result {
        return Some(Operand::fixed_constant(value, result));
    }
    let number_result = match function {
        "zn_add" => first_number + second_number,
        "zn_sub" => first_number - second_number,
        "zn_mul" => first_number * second_number,
        "zn_div" if second_number != 0.0 => first_number / second_number,
        "zn_multiply_add" => first_number * second_number + values[2][0],
        "zn_min" => first_number.min(second_number),
        "zn_max" => first_number.max(second_number),
        "zn_floor" => first_number.floor(),
        "zn_exp" => first_number.exp(),
        "zn_clamp01" => first_number.clamp(0.0, 1.0),
        "zn_less" => (first_number < second_number) as u8 as f32,
        "zn_greater" => (first_number > second_number) as u8 as f32,
        _ => return None,
    };
    Some(Operand::fixed_constant(
        [number_result, number_result, number_result, 1.0],
        result,
    ))
}
