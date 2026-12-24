//! Which glass bends light. Solid glass does; a flat pane does not (its two sides undo each other, a few millimetres apart), nor does a single flat face.
//! The rule goes by the shape of each connected piece of glass, in the size it has in the scene: a piece is a pane when four fifths of its surface and more look one way or the exact
//! opposite way (within 1.1 degrees). A box is one while it is at least eight times as wide and as long as it is thick. Everything else bends, also a curved sheet without a second side.
use crate::geometry::mat3_of;
use crate::scene::{Mesh, Scene};
use glam::Vec3;
use std::collections::HashMap;

const ONE_WAY: f32 = 0.9998;
const SHARE: f32 = 0.8;

pub(crate) struct Bend {
    /// per mesh and triangle: solid glass (empty: none in the mesh)
    pub(crate) tris: Vec<Vec<bool>>,
    /// per object: it shows a mesh with solid glass, but is itself so flat that its glass is a pane
    pub(crate) flat: Vec<bool>,
    /// per object: has solid glass
    pub(crate) solid: Vec<bool>,
}

/// The glass triangles of a mesh that belong to solid pieces, as the object with this matrix shows it.
fn pieces(m: &Mesh, m3: glam::Mat3, glass: &[bool]) -> Vec<bool> {
    let is = |t: usize| glass.get(m.tmat.get(t).copied().unwrap_or(0) as usize).or(glass.last()).copied().unwrap_or(false);
    let nt = m.idx.len() / 3;
    let mut out = vec![false; nt];
    let mine: Vec<usize> = (0..nt).filter(|&t| is(t)).collect();
    if mine.is_empty() {
        return out;
    }
    let at = |t: usize, k: usize| m3 * Vec3::from(m.pos[m.idx[3 * t + k] as usize]);
    // (corners at the same place, to 0.1 mm, are one)
    let mut weld: HashMap<[i64; 3], usize> = HashMap::new();
    let mut par: Vec<usize> = vec![];
    fn root(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut first = vec![0usize; nt];
    for &t in &mine {
        let c = [0, 1, 2].map(|k| {
            let n = weld.len();
            *weld.entry(at(t, k).to_array().map(|x| (x as f64 * 1e4).round() as i64)).or_insert_with(|| { par.push(n); n })
        });
        first[t] = c[0];
        for v in [c[1], c[2]] {
            let (a, b) = (root(&mut par, c[0]), root(&mut par, v));
            par[b] = a;
        }
    }
    let mut parts: HashMap<usize, Vec<usize>> = HashMap::new();
    for &t in &mine {
        parts.entry(root(&mut par, first[t])).or_default().push(t);
    }
    for part in parts.values() {
        let mut f: Vec<(f32, Vec3)> = part.iter().map(|&t| { let n = (at(t, 1) - at(t, 0)).cross(at(t, 2) - at(t, 0)); (n.length(), n.normalize_or_zero()) }).collect();
        let area: f32 = f.iter().map(|x| x.0).sum();
        f.sort_by(|a, b| b.0.total_cmp(&a.0));
        let pane = f.iter().take(8).any(|x| f.iter().filter(|y| y.1.dot(x.1).abs() > ONE_WAY).map(|y| y.0).sum::<f32>() >= SHARE * area);
        if !pane {
            part.iter().for_each(|&t| out[t] = true);
        }
    }
    out
}

/// `glass`: per material, whether light goes through its body (Transmission).
pub(crate) fn find(sc: &Scene, glass: &[bool]) -> Option<Bend> {
    let n = sc.json.objects.len();
    let mut b = Bend { tris: vec![vec![]; sc.meshes.len()], flat: vec![false; n], solid: vec![false; n] };
    if !glass.iter().any(|&g| g) {
        return None;
    }
    let of = |mats: &[Option<usize>]| -> Vec<bool> { mats.iter().map(|m| m.is_some_and(|m| glass.get(m).copied().unwrap_or(false))).collect() };
    for (oi, ob) in sc.json.objects.iter().enumerate() {
        // every mesh it ever shows, with the materials and the size it has then (one of each)
        let mut shows: Vec<(usize, Vec<bool>, glam::Mat3)> = vec![];
        let mut add = |m: Option<usize>, g: Vec<bool>, x: glam::Mat3| {
            if let Some(m) = m.filter(|&m| m < sc.meshes.len() && g.contains(&true)) {
                if !shows.iter().any(|s| s.0 == m && s.1 == g) { shows.push((m, g, x)) }
            }
        };
        add(sc.mesh_of[oi], of(&sc.mats_of[oi]), mat3_of(&ob.matrix));
        for ov in sc.tracks.iter().flat_map(|t| &t.objects).filter(|ov| ov.object == oi) {
            add(ov.mesh.or(sc.mesh_of[oi]), of(ov.materials.as_ref().unwrap_or(&sc.mats_of[oi])), mat3_of(ov.matrix.as_ref().unwrap_or(&ob.matrix)));
        }
        for (m, g, x) in shows {
            let t = pieces(&sc.meshes[m], x, &g);
            if t.contains(&true) {
                b.solid[oi] = true;
                if b.tris[m].is_empty() { b.tris[m] = t } else { b.tris[m].iter_mut().zip(t).for_each(|(a, b)| *a |= b) }
            }
        }
    }
    if !b.solid.contains(&true) {
        return None;
    }
    for oi in 0..n {
        b.flat[oi] = !b.solid[oi];
    }
    let names: Vec<&str> = (0..n).filter(|&o| b.solid[o]).map(|o| &sc.json.objects[o].name[..]).collect();
    eprintln!("glass: {} object(s) of solid glass bend light: {}", names.len(), names.iter().take(6).copied().collect::<Vec<_>>().join(", "));
    Some(b)
}
