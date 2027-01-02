//! Can any surface of the scene be a rough mirror, whose image needs more than the four rays of the first look? Where
//! none can, the shaders are compiled without that work: 2 to 3 % of a picture's time. Looked at is the materials'
//! roughness, as numbers, pictures or node graphs. Whatever is not understood here counts as "can be".
use crate::scene::{Scene, Texture};
use serde_json::Value;

/// From this roughness on a mirror image is blurred enough to need more rays. (The shaders ask for its square, 0.004;
/// this is a little less, to be safe.)
const LEAST_BLURRING_ROUGHNESS: f64 = 0.06;
/// What an object without a material has.
const ROUGHNESS_WITHOUT_MATERIAL: f32 = 0.5;
const MOST_FOLLOWED_NODES: usize = 12;

/// The smallest and the largest value that something can have.
#[derive(Clone, Copy)]
struct ValueRange {
    lowest: f64,
    highest: f64,
}

impl ValueRange {
    const ANYTHING: ValueRange = ValueRange {
        lowest: f64::NEG_INFINITY,
        highest: f64::INFINITY,
    };
    const ZERO_TO_ONE: ValueRange = ValueRange {
        lowest: 0.0,
        highest: 1.0,
    };

    fn of_one_value(number: f64) -> ValueRange {
        ValueRange {
            lowest: number,
            highest: number,
        }
    }

    fn of_number(json: &Value) -> ValueRange {
        json.as_f64().map_or(ValueRange::ANYTHING, ValueRange::of_one_value)
    }

    fn clamped_to_0_1(self) -> ValueRange {
        ValueRange {
            lowest: self.lowest.clamp(0.0, 1.0),
            highest: self.highest.clamp(0.0, 1.0),
        }
    }

    fn is_finite(self) -> bool {
        self.lowest.is_finite() && self.highest.is_finite()
    }

    fn times(self, other: ValueRange) -> ValueRange {
        let products = [
            self.lowest * other.lowest,
            self.lowest * other.highest,
            self.highest * other.lowest,
            self.highest * other.highest,
        ];
        ValueRange {
            lowest: products.into_iter().fold(products[0], f64::min),
            highest: products.into_iter().fold(products[0], f64::max),
        }
    }
}

/// `roughness_limit`: up to this roughness a surface gets mirror rays (--spec-trace). Out: the first material that may
/// be one.
pub(crate) fn first_rough_mirror(scene: &Scene, roughness_limit: f32) -> Option<&str> {
    if roughness_limit > ROUGHNESS_WITHOUT_MATERIAL {
        return Some("no material");
    }
    let needs_more_rays = |roughness: ValueRange| {
        !(roughness.highest < LEAST_BLURRING_ROUGHNESS || roughness.lowest as f32 >= roughness_limit)
    };
    let graph_changes_in_shot = |material_index: usize| {
        let mut changes = scene.tracks.iter().flat_map(|track| &track.materials);
        changes
            .any(|(changed_material, change)| *changed_material == material_index && change.get("graph_set").is_some())
    };
    let may_be_rough_mirror = |material_index: usize| {
        let material = &scene.description.materials[material_index];
        let Some(graph) = &material.graph else {
            let highest = material.roughness as f64;
            let lowest = if material.roughness_tex.is_some() { 0.0 } else { highest };
            return needs_more_rays(ValueRange { lowest, highest });
        };
        let Some(nodes) = graph["nodes"].as_array() else {
            return true;
        };
        let graph_changes = graph_changes_in_shot(material_index);
        let graph = GraphRanges { scene, graph };
        nodes
            .iter()
            .filter(|node| can_mirror(node))
            .any(|node| graph_changes || needs_more_rays(graph.range_of_input(node, "Roughness", 0).clamped_to_0_1()))
    };
    let materials = &scene.description.materials;
    let first_rough_mirror = (0..materials.len()).find(|&material_index| may_be_rough_mirror(material_index))?;
    Some(&materials[first_rough_mirror].name)
}

/// Every shader node but the matt and the clear ones.
fn can_mirror(node: &Value) -> bool {
    const MATT_OR_CLEAR: [&str; 3] = [
        "ShaderNodeBsdfDiffuse",
        "ShaderNodeBsdfTransparent",
        "ShaderNodeBsdfTranslucent",
    ];
    let node_type = node["type"].as_str().unwrap_or("");
    node_type.contains("Bsdf") && !MATT_OR_CLEAR.contains(&node_type)
}

/// What values can arrive in a material's graph.
struct GraphRanges<'a> {
    scene: &'a Scene,
    graph: &'a Value,
}

impl<'a> GraphRanges<'a> {
    fn find_node(&self, id: &Value) -> Option<&'a Value> {
        self.graph["nodes"].as_array()?.iter().find(|node| node["id"] == *id)
    }

    fn find_link(&self, is_wanted: impl Fn(&Value) -> bool) -> Option<&'a Value> {
        self.graph["links"].as_array()?.iter().find(|link| is_wanted(link))
    }

    // (a link: from node, from socket, to node, to socket)
    fn range_of_input(&self, node: &Value, socket: &str, depth: usize) -> ValueRange {
        match self.find_link(|link| link[2] == node["id"] && link[3] == socket) {
            None => ValueRange::of_number(&node["in"][socket]),
            Some(_) if depth > MOST_FOLLOWED_NODES => ValueRange::ANYTHING,
            Some(link) => self.find_node(&link[0]).map_or(ValueRange::ANYTHING, |source_node| {
                self.range_of_output(source_node, link[1].as_str().unwrap_or(""), depth + 1)
            }),
        }
    }

    fn range_of_output(&self, node: &Value, socket: &str, depth: usize) -> ValueRange {
        let node_settings = &node["props"];
        match (node["type"].as_str().unwrap_or(""), socket) {
            ("ShaderNodeValue", _) => ValueRange::of_number(&node_settings["value"]),
            ("ShaderNodeTexNoise", "Fac")
                if node_settings["noise_type"] == "FBM" && node_settings["normalize"] == true =>
            {
                ValueRange::ZERO_TO_ONE
            }
            ("ShaderNodeMath", _) => self.range_of_math(node, depth),
            ("ShaderNodeSeparateXYZ" | "ShaderNodeSeparateColor", "X" | "Red") => self.range_of_channel(node, 0),
            ("ShaderNodeSeparateXYZ" | "ShaderNodeSeparateColor", "Y" | "Green") => self.range_of_channel(node, 1),
            ("ShaderNodeSeparateXYZ" | "ShaderNodeSeparateColor", "Z" | "Blue") => self.range_of_channel(node, 2),
            _ => ValueRange::ANYTHING,
        }
    }

    fn range_of_math(&self, node: &Value, depth: usize) -> ValueRange {
        let node_settings = &node["props"];
        let is_clamped = node_settings["use_clamp"] == true;
        let first_range = self.range_of_input(node, "Value", depth);
        let second_range = self.range_of_input(node, "Value_001", depth);
        if !(first_range.is_finite() && second_range.is_finite()) {
            return if is_clamped {
                ValueRange::ZERO_TO_ONE
            } else {
                ValueRange::ANYTHING
            };
        }
        let result_range = match node_settings["operation"].as_str() {
            Some("ADD") => ValueRange {
                lowest: first_range.lowest + second_range.lowest,
                highest: first_range.highest + second_range.highest,
            },
            Some("SUBTRACT") => ValueRange {
                lowest: first_range.lowest - second_range.highest,
                highest: first_range.highest - second_range.lowest,
            },
            Some("MULTIPLY") => first_range.times(second_range),
            _ => ValueRange::ANYTHING,
        };
        if is_clamped {
            result_range.clamped_to_0_1()
        } else {
            result_range
        }
    }

    /// A channel of what goes into a separating node, where that is a picture.
    fn range_of_channel(&self, separating_node: &Value, channel: usize) -> ValueRange {
        let separates_rgb =
            separating_node["type"] == "ShaderNodeSeparateXYZ" || separating_node["props"]["mode"] == "RGB";
        let picture_node = self
            .find_link(|link| link[2] == separating_node["id"])
            .filter(|link| link[1] == "Color")
            .and_then(|link| self.find_node(&link[0]))
            .filter(|source_node| separates_rgb && source_node["type"] == "ShaderNodeTexImage");
        picture_node
            .and_then(|picture_node| range_in_picture(self.scene, picture_node, channel))
            .unwrap_or(ValueRange::ANYTHING)
    }
}

/// What a channel of a picture holds, but for its darkest thousandth: a few dark pixels in 4 million would cost the
/// whole scene. (Where they are seen, their mirror image has the four rays of the first look.)
fn range_in_picture(scene: &Scene, node: &Value, channel: usize) -> Option<ValueRange> {
    let node_settings = &node["props"];
    let mut texture: &Texture = scene.textures.get(node_settings["image"].as_u64()? as usize)?;
    if let Some(twin_index) = texture.same_as_texture {
        texture = scene.textures.get(twin_index)?;
    }
    if texture.is_srgb || !["REPEAT", "EXTEND", "MIRROR"].contains(&node_settings["extension"].as_str()?) {
        return None;
    }
    let bytes = texture.bytes.as_ref()?;
    let mut pixel_count_by_level = [0usize; 256];
    for pixel in bytes.chunks_exact(4) {
        pixel_count_by_level[pixel[channel] as usize] += 1;
    }
    let mut pixels_to_ignore = bytes.len() / 4 / 1000;
    let lowest_level = pixel_count_by_level.iter().position(|&pixel_count| {
        let is_more_than_ignored = pixel_count > pixels_to_ignore;
        pixels_to_ignore = pixels_to_ignore.saturating_sub(pixel_count);
        is_more_than_ignored
    })?;
    let highest_level = pixel_count_by_level.iter().rposition(|&pixel_count| pixel_count > 0)?;
    Some(ValueRange {
        lowest: (lowest_level as f64 - 1.0).max(0.0) / 255.0,
        highest: highest_level as f64 / 255.0,
    })
}
