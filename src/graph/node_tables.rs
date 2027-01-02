//! Which nodes, inputs and operations of Blender are known, and the functions of nodes.metal for them.
use super::ValueKind::{self, *};

/// Every input a node type may have. A link or value on another socket is an error: nothing is dropped silently.
pub(super) fn known_inputs_of(node_type: &str) -> Option<Vec<&'static [&'static str]>> {
    if node_type == "ShaderNodeBsdfPrincipled" {
        return Some(vec![
            PRINCIPLED_USED,
            PRINCIPLED_MUST_BE_ZERO,
            PRINCIPLED_WITHOUT_EFFECT,
        ]);
    }
    let inputs: &[&str] = match node_type {
        "ShaderNodeMath" => &["Value", "Value_001", "Value_002"],
        "ShaderNodeVectorMath" => &["Vector", "Vector_001", "Vector_002", "Scale"],
        "ShaderNodeMix" => &[
            "Factor_Float",
            "Factor_Vector",
            "A_Float",
            "B_Float",
            "A_Vector",
            "B_Vector",
            "A_Color",
            "B_Color",
            "A_Rotation",
            "B_Rotation",
        ],
        "ShaderNodeMapRange" => &[
            "Value",
            "From Min",
            "From Max",
            "To Min",
            "To Max",
            "Steps",
            "Vector",
            "From_Min_FLOAT3",
            "From_Max_FLOAT3",
            "To_Min_FLOAT3",
            "To_Max_FLOAT3",
            "Steps_FLOAT3",
        ],
        "ShaderNodeClamp" => &["Value", "Min", "Max"],
        "ShaderNodeSeparateXYZ" => &["Vector"],
        "ShaderNodeCombineXYZ" => &["X", "Y", "Z"],
        "ShaderNodeHueSaturation" => &["Hue", "Saturation", "Value", "Fac", "Color"],
        "ShaderNodeMapping" => &["Vector", "Location", "Rotation", "Scale"],
        "ShaderNodeTexNoise" => &["Vector", "Scale", "Detail", "Roughness", "Lacunarity", "Distortion"],
        "ShaderNodeTexVoronoi" => &["Vector", "Scale", "Detail", "Roughness", "Lacunarity", "Randomness"],
        "ShaderNodeTexWhiteNoise" => &["Vector"],
        "ShaderNodeLayerWeight" => &["Blend", "Normal"],
        "ShaderNodeTexImage" => &["Vector"],
        "ShaderNodeNormalMap" => &["Strength", "Color"],
        "ShaderNodeBump" => &["Strength", "Distance", "Filter Width", "Height", "Normal"],
        "ShaderNodeMixShader" => &["Fac", "Shader", "Shader_001"],
        "ShaderNodeAddShader" => &["Shader", "Shader_001"],
        "ShaderNodeEmission" => &["Color", "Strength"],
        "ShaderNodeBsdfTransparent" => &["Color"],
        "ShaderNodeBsdfDiffuse" => &["Color", "Roughness", "Normal"],
        "ShaderNodeBsdfAnisotropic" => &["Color", "Roughness", "Anisotropy", "Rotation", "Normal", "Tangent"],
        "ShaderNodeValue"
        | "ShaderNodeRGB"
        | "ShaderNodeTexCoord"
        | "ShaderNodeNewGeometry"
        | "ShaderNodeCameraData"
        | "ShaderNodeAttribute"
        | "ShaderNodeUVMap" => &[],
        _ => return None,
    };
    Some(vec![inputs])
}

/// They do nothing while the weight they belong to is 0.
pub(super) const PRINCIPLED_WITHOUT_EFFECT: &[&str] = &[
    "Tangent",
    "Anisotropic Rotation",
    "Subsurface Radius",
    "Subsurface Scale",
    "Subsurface Anisotropy",
    "Subsurface IOR",
    "Coat Roughness",
    "Coat IOR",
    "Coat Tint",
    "Coat Normal",
    "Sheen Roughness",
    "Sheen Tint",
    "Thin Film IOR",
];

/// Not implemented: they have to be 0.
pub(super) const PRINCIPLED_MUST_BE_ZERO: &[&str] = &[
    "Anisotropic",
    "Diffuse Roughness",
    "Subsurface Weight",
    "Coat Weight",
    "Sheen Weight",
    "Thin Film Thickness",
    "Thin Wall",
];

pub(super) const PRINCIPLED_USED: &[&str] = &[
    "Base Color",
    "Metallic",
    "Roughness",
    "IOR",
    "Alpha",
    "Normal",
    "Specular IOR Level",
    "Transmission Weight",
    "Emission Color",
    "Emission Strength",
    "Specular Tint",
];

/// Blender's operation, the function for it, and how many inputs it reads.
pub(super) const NUMBER_OPERATIONS: &[(&str, &str, usize)] = &[
    ("ADD", "zn_add", 2),
    ("SUBTRACT", "zn_sub", 2),
    ("MULTIPLY", "zn_mul", 2),
    ("DIVIDE", "zn_div", 2),
    ("MULTIPLY_ADD", "zn_multiply_add", 3),
    ("POWER", "zn_pow", 2),
    ("LOGARITHM", "zn_log", 2),
    ("SQRT", "zn_sqrt", 1),
    ("INVERSE_SQRT", "zn_inverse_sqrt", 1),
    ("ABSOLUTE", "zn_abs", 1),
    ("EXPONENT", "zn_exp", 1),
    ("MINIMUM", "zn_min", 2),
    ("MAXIMUM", "zn_max", 2),
    ("LESS_THAN", "zn_less", 2),
    ("GREATER_THAN", "zn_greater", 2),
    ("SIGN", "zn_sign", 1),
    ("COMPARE", "zn_compare", 3),
    ("ROUND", "zn_round", 1),
    ("FLOOR", "zn_floor", 1),
    ("CEIL", "zn_ceil", 1),
    ("TRUNC", "zn_trunc", 1),
    ("FRACT", "zn_fract", 1),
    ("MODULO", "zn_modulo", 2),
    ("FLOORED_MODULO", "zn_floored_modulo", 2),
    ("WRAP", "zn_wrap", 3),
    ("SNAP", "zn_snap", 2),
    ("PINGPONG", "zn_pingpong", 2),
    ("SINE", "zn_sin", 1),
    ("COSINE", "zn_cos", 1),
    ("TANGENT", "zn_tan", 1),
    ("ARCSINE", "zn_asin", 1),
    ("ARCCOSINE", "zn_acos", 1),
    ("ARCTANGENT", "zn_atan", 1),
    ("ARCTAN2", "zn_atan2", 2),
    ("RADIANS", "zn_radians", 1),
    ("DEGREES", "zn_degrees", 1),
];

/// Blender's operation, the function for it, how many vectors it reads, and what it gives.
pub(super) const VECTOR_OPERATIONS: &[(&str, &str, usize, ValueKind)] = &[
    ("MULTIPLY", "zn_vector_mul", 2, Vector),
    ("ADD", "zn_vector_add", 2, Vector),
    ("SUBTRACT", "zn_vector_sub", 2, Vector),
    ("DIVIDE", "zn_vector_div", 2, Vector),
    ("CROSS_PRODUCT", "zn_vector_cross", 2, Vector),
    ("DOT_PRODUCT", "zn_vector_dot", 2, Number),
    ("DISTANCE", "zn_vector_distance", 2, Number),
    ("LENGTH", "zn_vector_length", 1, Number),
    ("NORMALIZE", "zn_vector_normalize", 1, Vector),
];

/// Blender's way to blend two colours, and the function for it.
pub(super) const COLOR_BLENDS: &[(&str, &str)] = &[
    ("MIX", "zn_mix"),
    ("MULTIPLY", "zn_mix_multiply"),
    ("ADD", "zn_mix_add"),
    ("SUBTRACT", "zn_mix_subtract"),
    ("SCREEN", "zn_mix_screen"),
    ("DARKEN", "zn_mix_darken"),
    ("LIGHTEN", "zn_mix_lighten"),
    ("DIFFERENCE", "zn_mix_difference"),
    ("OVERLAY", "zn_mix_overlay"),
    ("DIVIDE", "zn_mix_divide"),
];
