//! Can any surface of the scene be a rough mirror, whose image needs more than the four rays of the first look (shaders, `Q_MORE`)? Where none can, the shaders are compiled without
//! that work (`ZN_NO_MORE`): 2 to 3 % of a picture's time. In: the materials' roughness, as numbers, pictures or node graphs. Whatever is not understood here counts as "can be".
use crate::scene::Scene;
use serde_json::Value;

/// From this roughness on a mirror image is blurred enough (shaders, `MORE_AR`: its square is 0.004; a little less, to be safe).
const FROM: f64 = 0.06;
const ANY: (f64, f64) = (0.0, 1.0);
const WILD: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

/// `trace`: up to this roughness a surface gets mirror rays (--spec-trace). Out: the first material that may be one.
pub(crate) fn rough(sc: &Scene, trace: f32) -> Option<&str> {
    let within = |(lo, hi): (f64, f64)| !(hi < FROM || lo as f32 >= trace);
    // (a graph's value that changes in the film)
    let moves = |mi: usize| sc.tracks.iter().any(|t| t.materials.iter().any(|(m, ov)| *m == mi && ov.get("graph_set").is_some()));
    // (0.5: what an object without a material has)
    if trace > 0.5 {
        return Some("no material");
    }
    sc.json.materials.iter().enumerate().find(|(mi, m)| match &m.graph {
        None => within(if m.roughness_tex.is_some() { (0.0, m.roughness as f64) } else { (m.roughness as f64, m.roughness as f64) }),
        Some(g) => {
            let Some(nodes) = g["nodes"].as_array() else { return true };
            let changing = moves(*mi);
            nodes.iter().filter(|n| shines(n)).any(|n| changing || within(clamp01(input(sc, g, n, "Roughness", 0))))
        }
    }).map(|(_, m)| m.name.as_str())
}

/// A node that can mirror: every shader node but the matt and the clear ones.
fn shines(n: &Value) -> bool {
    let t = n["type"].as_str().unwrap_or("");
    t.contains("Bsdf") && !["ShaderNodeBsdfDiffuse", "ShaderNodeBsdfTransparent", "ShaderNodeBsdfTranslucent"].contains(&t)
}

fn clamp01(r: (f64, f64)) -> (f64, f64) {
    (r.0.clamp(0.0, 1.0), r.1.clamp(0.0, 1.0))
}

/// The smallest and the largest value that can arrive at a node's input.
fn input(sc: &Scene, g: &Value, n: &Value, name: &str, depth: usize) -> (f64, f64) {
    let link = g["links"].as_array().and_then(|l| l.iter().find(|l| l[2] == n["id"] && l[3] == name));
    match link {
        None => n["in"][name].as_f64().map_or(WILD, |v| (v, v)),
        Some(_) if depth > 12 => WILD,
        Some(l) => match g["nodes"].as_array().and_then(|v| v.iter().find(|x| x["id"] == l[0])) {
            Some(from) => output(sc, g, from, l[1].as_str().unwrap_or(""), depth + 1),
            None => WILD,
        },
    }
}

fn output(sc: &Scene, g: &Value, n: &Value, sock: &str, depth: usize) -> (f64, f64) {
    let p = &n["props"];
    match (n["type"].as_str().unwrap_or(""), sock) {
        ("ShaderNodeValue", _) => p["value"].as_f64().map_or(WILD, |v| (v, v)),
        ("ShaderNodeTexNoise", "Fac") if p["noise_type"] == "FBM" && p["normalize"] == true => ANY,
        ("ShaderNodeMath", _) => {
            let (a, b) = (input(sc, g, n, "Value", depth), input(sc, g, n, "Value_001", depth));
            if ![a.0, a.1, b.0, b.1].iter().all(|x| x.is_finite()) {
                return if p["use_clamp"] == true { ANY } else { WILD };
            }
            let r = match p["operation"].as_str() {
                Some("ADD") => (a.0 + b.0, a.1 + b.1),
                Some("SUBTRACT") => (a.0 - b.1, a.1 - b.0),
                Some("MULTIPLY") => [a.0 * b.1, a.1 * b.0, a.1 * b.1].iter().fold((a.0 * b.0, a.0 * b.0), |r, &x| (r.0.min(x), r.1.max(x))),
                _ => WILD,
            };
            if p["use_clamp"] == true { clamp01(r) } else { r }
        }
        ("ShaderNodeSeparateXYZ" | "ShaderNodeSeparateColor", "X" | "Y" | "Z" | "Red" | "Green" | "Blue") => {
            let channel = match sock { "X" | "Red" => 0, "Y" | "Green" => 1, _ => 2 };
            let rgb = n["type"] == "ShaderNodeSeparateXYZ" || p["mode"] == "RGB";
            let link = g["links"].as_array().and_then(|l| l.iter().find(|l| l[2] == n["id"]));
            let from = link.filter(|l| l[1] == "Color").and_then(|l| g["nodes"].as_array()?.iter().find(|x| x["id"] == l[0]));
            from.filter(|x| rgb && x["type"] == "ShaderNodeTexImage").and_then(|x| picture(sc, x, channel)).unwrap_or(WILD)
        }
        _ => WILD,
    }
}

/// What a channel of a picture holds, but for its darkest thousandth: a few dark pixels in 4 million would cost the whole scene. (Where they are seen, their mirror image has the four rays of the first look.)
fn picture(sc: &Scene, n: &Value, channel: usize) -> Option<(f64, f64)> {
    let mut t = sc.textures.get(n["props"]["image"].as_u64()? as usize)?;
    if let Some(k) = t.same {
        t = sc.textures.get(k)?;
    }
    if t.srgb || !["REPEAT", "EXTEND", "MIRROR"].contains(&n["props"]["extension"].as_str()?) {
        return None;
    }
    let mut count = [0usize; 256];
    let px = t.rgba8.as_ref()?;
    px.chunks_exact(4).for_each(|p| count[p[channel] as usize] += 1);
    let mut left = px.len() / 4 / 1000;
    let lo = count.iter().position(|&c| { let stop = c > left; left = left.saturating_sub(c); stop })?;
    let hi = count.iter().rposition(|&c| c > 0)?;
    Some(((lo as f64 - 1.0).max(0.0) / 255.0, hi as f64 / 255.0))
}
