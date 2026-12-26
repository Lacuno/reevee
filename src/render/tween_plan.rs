//! --tween: which frames can be taken from two finished ones. Compares a frame's tracks with those of its two neighbours: lamps that flicker, materials that jump, objects that do not move evenly.
//! Runs once for each frame between two others, on the CPU. In: tracks.json. Out: a reason to draw the frame in full, or the objects to draw anew.
use super::*;

/// (--tween) Turned by more than 8 degrees (a fan): each of its faces has had other light in the frames before and after, both may be dark where this one shines
pub(super) fn turned(a: &M4, b: &M4) -> bool {
    let (a, b) = (mat3_of(a), mat3_of(b));
    a != b && (0..3).any(|c| a.col(c).normalize_or_zero().dot(b.col(c).normalize_or_zero()) < 0.99)
}

/// (--tween) The lamps of frame f lie between those of the two it would take from, within 2 % of an even change: nothing flashes, nothing is switched
pub(super) fn steady(sc: &crate::scene::Scene, fa: i32, f: i32, fb: i32) -> bool {
    let track = |f: i32| sc.tracks.iter().find(|t| t.frame == f).unwrap();
    let (a, v, b, t) = (track(fa), track(f), track(fb), (f - fa) as f64 / (fb - fa) as f64);
    a.lights.len() == v.lights.len() && b.lights.len() == v.lights.len() && (0..v.lights.len()).all(|i| a.lights[i].0 == v.lights[i].0 && b.lights[i].0 == v.lights[i].0 && near(&a.lights[i].1, &v.lights[i].1, &b.lights[i].1, t))
}

pub(super) fn near(a: &serde_json::Value, v: &serde_json::Value, b: &serde_json::Value, t: f64) -> bool {
    use serde_json::Value;
    match (a, v, b) {
        (Value::Number(a), Value::Number(v), Value::Number(b)) => {
            let (a, v, b) = (a.as_f64().unwrap_or(0.0), v.as_f64().unwrap_or(0.0), b.as_f64().unwrap_or(0.0));
            (a + (b - a) * t - v).abs() <= 0.02 * a.abs().max(b.abs()).max(v.abs()) + 1e-6
        }
        (Value::Array(a), Value::Array(v), Value::Array(b)) => a.len() == v.len() && b.len() == v.len() && (0..v.len()).all(|i| near(&a[i], &v[i], &b[i], t)),
        (Value::Object(a), Value::Object(v), Value::Object(b)) => a.len() == v.len() && b.len() == v.len() && v.iter().all(|(k, v)| a.get(k).zip(b.get(k)).is_some_and(|(a, b)| near(a, v, b, t))),
        _ => a == v && b == v,
    }
}

/// the materials that do not change evenly between fa and fb
pub(super) fn uneven(sc: &crate::scene::Scene, fa: i32, f: i32, fb: i32) -> std::collections::HashSet<usize> {
    let track = |f: i32| sc.tracks.iter().find(|t| t.frame == f).unwrap();
    let (a, v, b, t) = (track(fa), track(f), track(fb), (f - fa) as f64 / (fb - fa) as f64);
    let of = |x: &crate::scene::FrameTrack, m: usize| x.materials.iter().find(|y| y.0 == m).map(|y| y.1.clone()).unwrap_or(serde_json::Value::Null);
    [a, v, b].iter().flat_map(|x| x.materials.iter().map(|y| y.0)).filter(|&m| {
        let (a, v, b) = (of(a, m), of(v, m), of(b, m));
        // (what a value inside a node graph does to the look is not known: any change of it counts)
        let g = |x: &serde_json::Value| x.get("graph_set").cloned();
        g(&a) != g(&v) || g(&b) != g(&v) || !near(&a, &v, &b, t)
    }).collect()
}

/// the boxes (lowest, highest corner) of all that moves, comes, goes or changes its shape in these frames; more than 16: the last one holds the rest
pub(super) fn restless(sc: &crate::scene::Scene, frames: &[i32], state_of: &dyn Fn(&crate::scene::FrameTrack) -> Vec<crate::scene::ObjState>) -> Vec<[f32; 4]> {
    let all: Vec<_> = sc.tracks.iter().filter(|t| frames.contains(&t.frame)).map(state_of).collect();
    let mut out: Vec<[f32; 4]> = Vec::new();
    let Some(first) = all.first() else { return out };
    let looks = |t: &crate::scene::FrameTrack, m: usize| t.materials.iter().find(|x| x.0 == m).map(|x| x.1.clone());
    let within: Vec<_> = sc.tracks.iter().filter(|t| frames.contains(&t.frame)).collect();
    let mut changing: Vec<usize> = within.iter().flat_map(|t| t.materials.iter().map(|x| x.0)).collect();
    changing.sort();
    changing.dedup();
    changing.retain(|&m| within.iter().any(|t| looks(t, m) != looks(within[0], m)));
    for oi in 0..first.len() {
        if !first[oi].mats.iter().flatten().any(|m| changing.contains(m)) && all.iter().all(|s| s[oi].matrix == first[oi].matrix && s[oi].mesh == first[oi].mesh && s[oi].visible == first[oi].visible && s[oi].mats == first[oi].mats) {
            continue;
        }
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        let mut known: std::collections::HashMap<usize, ([f32; 3], [f32; 3])> = Default::default();
        for s in all.iter().map(|s| &s[oi]).filter(|s| s.visible) {
            let Some(mi) = s.mesh else { continue };
            let (a, b) = *known.entry(mi).or_insert_with(|| sc.meshes[mi].pos.iter().fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(a, b), p| (std::array::from_fn(|i| a[i].min(p[i])), std::array::from_fn(|i| b[i].max(p[i])))));
            if a[0] > b[0] { continue }
            for c in 0..8 {
                let p = [if c & 1 == 0 { a[0] } else { b[0] }, if c & 2 == 0 { a[1] } else { b[1] }, if c & 4 == 0 { a[2] } else { b[2] }];
                for i in 0..3 {
                    let m = row(&s.matrix, i);
                    let v = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
                    lo[i] = lo[i].min(v - 0.05);
                    hi[i] = hi[i].max(v + 0.05);
                }
            }
        }
        if lo[0] > hi[0] { continue }
        if out.len() < 32 {
            out.extend([[lo[0], lo[1], lo[2], 0.0], [hi[0], hi[1], hi[2], 0.0]]);
        } else {
            for i in 0..3 { out[30][i] = out[30][i].min(lo[i]); out[31][i] = out[31][i].max(hi[i]); }
        }
    }
    out
}
