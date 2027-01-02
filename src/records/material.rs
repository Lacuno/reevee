//! Materials: from their description alone, or with the material graph of Blender's nodes, which then gives the
//! colours, the closures, the transparency and the haze, while the description gives the render settings.
use crate::graph::Glass;
use crate::scene::{MaterialDescription, Scene};
use crate::types::*;

const NO_TEXTURE: i32 = -1;
const NO_SLOT: i32 = -1;
const NO_ATTRIBUTE: i32 = -1;
/// A surface this solid is opaque.
const OPAQUE_ALPHA: f32 = 0.999;

/// `graph_and_attributes`: the compiled graph and the columns of the attribute table. Out: also, can rays pass through it?
pub(crate) fn new_material_record(
    scene: &Scene,
    description: &MaterialDescription,
    graph_and_attributes: Option<(&crate::graph::CompiledMaterial, &[String])>,
) -> (MaterialRecord, bool) {
    let (plain_record, is_transparent) = record_without_graph(scene, description);
    match graph_and_attributes {
        Some((graph_and_attributes, attribute_names)) => (
            apply_graph(plain_record, description, graph_and_attributes, attribute_names),
            graph_and_attributes.is_transparent,
        ),
        None => (plain_record, is_transparent),
    }
}

fn record_without_graph(scene: &Scene, description: &MaterialDescription) -> (MaterialRecord, bool) {
    let alpha_texture = scene.texture_index_of(&description.alpha_tex);
    let base_color_texture = scene.texture_index_of(&description.base_color_tex);
    // scenes of the first format name the mode, later ones Blender's render method
    let alpha_mode = match (&description.alpha_mode, description.render_method.as_deref()) {
        (Some(alpha_mode), _) => alpha_mode.to_ascii_uppercase(),
        (None, Some("BLENDED")) => "BLEND".to_string(),
        (None, _) => "HASHED".to_string(),
    };
    let has_alpha = (description.alpha < OPAQUE_ALPHA || alpha_texture >= 0) && alpha_mode != "OPAQUE";
    let shadow_alpha = description.shadow_alpha.unwrap_or(description.alpha);
    let lets_light_through = description.transparent_shadow && shadow_alpha < OPAQUE_ALPHA;
    let flags = [
        (description.backface_cull, MF_CULLS_BACK),
        (has_alpha, MF_ALPHA),
        (lets_light_through, MF_SHADOW_ALPHA),
        (description.haze, MF_HAZE),
        (
            alpha_texture >= 0 && alpha_texture == base_color_texture,
            MF_ALPHA_FROM_BASE_COLOR,
        ),
    ];
    let base_color_channel =
        |channel: usize, default_value: f32| description.base_color.get(channel).copied().unwrap_or(default_value);
    let emission = description
        .emission
        .map(|channel| channel * description.emission_strength);
    let material_record = MaterialRecord {
        base_color: [
            base_color_channel(0, 0.8),
            base_color_channel(1, 0.8),
            base_color_channel(2, 0.8),
            base_color_channel(3, 1.0),
        ],
        specular: description.specular,
        shadow_alpha,
        surface_weight: description.bsdf_weight.unwrap_or(1.0),
        reflectance_slot: NO_SLOT,
        emission_slot: NO_SLOT,
        emission: [emission[0], emission[1], emission[2], 0.0],
        metallic: description.metallic,
        roughness: description.roughness.clamp(0.0, 1.0),
        ior: if description.ior > 1.0 { description.ior } else { 1.5 },
        transmission: description.transmission.clamp(0.0, 1.0),
        alpha: description.alpha,
        normal_strength: description.normal_strength,
        base_color_texture,
        metallic_texture: scene.texture_index_of(&description.metallic_tex),
        roughness_texture: scene.texture_index_of(&description.roughness_tex),
        normal_texture: scene.texture_index_of(&description.normal_tex),
        alpha_texture,
        emission_texture: scene.texture_index_of(&description.emission_tex),
        alpha_mode: match alpha_mode.as_str() {
            "CLIP" => 1,
            "BLEND" => 2,
            "HASHED" => 3,
            _ => 0,
        },
        flags: flags
            .into_iter()
            .filter(|(is_set, _)| *is_set)
            .fold(0, |joined_flags, (_, flag)| joined_flags | flag),
        ..Default::default()
    };
    let is_transparent = has_alpha || description.transmission > 0.0 || lets_light_through;
    (material_record, is_transparent)
}

fn apply_graph(
    plain_record: MaterialRecord,
    description: &MaterialDescription,
    compiled_material: &crate::graph::CompiledMaterial,
    attribute_names: &[String],
) -> MaterialRecord {
    let mut flags = plain_record.flags & MF_CULLS_BACK | MF_GRAPH;
    if compiled_material.may_transmit {
        flags |= MF_LETS_VIEW_THROUGH;
    }
    if compiled_material.is_transparent {
        flags |= MF_ALPHA;
        if description.transparent_shadow {
            flags |= MF_SHADOW_ALPHA;
        }
    }
    flags |= match compiled_material.glass {
        Glass::None => 0,
        Glass::Glass => MF_TINTED,
        Glass::Refraction => MF_NO_MIRROR,
    };
    let absorbs_light = compiled_material
        .absorption
        .iter()
        .any(|&absorption_per_metre| absorption_per_metre > 0.0);
    if absorbs_light {
        flags |= MF_ABSORB;
    }
    // (alpha 0: nothing to see in any frame, and the object gets no ray mask)
    let alpha = if compiled_material.is_invisible { 0.0 } else { 1.0 };
    let attribute_column = |attribute_index: usize| {
        let attribute_name = compiled_material.attributes.get(attribute_index)?;
        attribute_names
            .iter()
            .position(|other_name| other_name == attribute_name)
    };
    MaterialRecord {
        flags,
        alpha,
        shadow_alpha: alpha,
        alpha_mode: 2,
        // (the graph's own colour is not read from here)
        base_color: if absorbs_light {
            [
                compiled_material.absorption[0],
                compiled_material.absorption[1],
                compiled_material.absorption[2],
                1.0,
            ]
        } else {
            plain_record.base_color
        },
        emission: if compiled_material.is_invisible {
            [0.0; 4]
        } else {
            plain_record.emission
        },
        base_color_texture: NO_TEXTURE,
        metallic_texture: NO_TEXTURE,
        roughness_texture: NO_TEXTURE,
        normal_texture: NO_TEXTURE,
        alpha_texture: NO_TEXTURE,
        emission_texture: NO_TEXTURE,
        graph_function: compiled_material.function_index,
        first_parameter: compiled_material.first_parameter,
        graph_lobe: compiled_material.lobe as u32,
        graph_attributes: std::array::from_fn(|attribute_index| {
            attribute_column(attribute_index).map_or(NO_ATTRIBUTE, |attribute_column| attribute_column as i32)
        }),
        ..plain_record
    }
}
