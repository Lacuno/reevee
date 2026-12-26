//! The points the light cache is computed at: how they lie on the meshes, which of them a local update takes, and copies and hashes of their values.
mod layout;
mod fill;
mod par;
pub(crate) use layout::*;
pub(crate) use fill::*;
pub(crate) use par::*;
use crate::geometry::*;
use crate::gpu::{Buf, Gpu};
use crate::scene::{ObjState, Scene, M4};
use glam::Vec3;
use crate::types::*;

/// A moved surface is looked for within this many times its move (see `changed_reach`).
pub(crate) const REACH: f32 = 30.0;
/// A local update recomputes one point in so many whatever the ray test says, and its group where it changed.
pub(crate) const REP_GROUP: u32 = 128;
/// How much fewer rays the points get that no camera sees: a byte per pass (rays >> it), pass 0 the lowest.
pub(crate) const COARSE: u32 = 0x03030304;
/// How many points an object may have whose growing is mixed (see `swap` in render.rs).
pub(crate) const GROWN_MAX: u32 = 200_000;
/// How many points REEVEE_NEAR_CELL may cost.
pub(crate) const NEAR_POINTS: usize = 3_000_000; // (2 M until the strips got their steps)
/// ... and how near a point they look at has to be to one that is seen to be computed itself, in metres.
pub(crate) const NEAR_M: f32 = 0.5;
/// "Changed" there: by more than this share of its light plus this share of the shot's mean light.
pub(crate) const TOUCH_REL: f32 = 0.015;
pub(crate) const TOUCH_FLOOR: f32 = 0.005;
/// The instance mask bits of the indirect rays (M_IND_OPAQUE | M_IND_TRANSP).
pub(crate) const MASK_IND: u32 = 16 | 32;

pub(crate) fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

pub(crate) fn bbox_dist(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    let d = (lo - p).max(p - hi).max(Vec3::ZERO);
    d.length()
}

/// pts.x bit 30, a point some camera of the shot sees (all of an object that changes)
pub(crate) const PT_SEEN: u32 = 0x4000_0000;
/// bit 29: takes the value of the first point of its 4 x 4 block (copy_of)
pub(crate) const PT_COPY: u32 = 0x2000_0000;
pub(crate) const PT_SMALL: u32 = 0x1000_0000;
/// Bit 31, a point no camera sees within NEAR_M of one that is seen (cache_reach): a few of them make much of its light
pub(crate) const PT_NEAR: u32 = 0x8000_0000;
pub(crate) fn copy_of(i: u32, p: &[u32; 4]) -> u32 {
    let (r, a, b) = (p[3] & 0xff, p[2] & 0xffff, (p[2] >> 16) & 0x3fff);
    let off = |i: u32, j: u32| i * (r + 1) - (i * i.wrapping_sub(1)) / 2 + j;
    let (x, y) = block_mid(r, a, b);
    i - off(a, b) + off(x, y)
}
/// the point of a block that is computed
pub(crate) fn block_mid(r: u32, i: u32, j: u32) -> (u32, u32) {
    let (a, b) = (i & !3, j & !3);
    if a + b + 2 <= r { (a + 1, b + 1) } else { (a, b) }
}

/// The whole block of point i: the point that is computed, first, and those that copy it (just i for a point without copies). A local
/// update always takes whole blocks.
pub(crate) fn block_of(i: u32, pts: &[[u32; 4]], mut f: impl FnMut(usize)) {
    let p = &pts[i as usize];
    if p[0] == u32::MAX || p[3] & 0xff == 0 {
        return f(i as usize);
    }
    if p[0] & PT_COPY == 0 && copy_of(i, p) != i {
        return f(i as usize); // (inside a block, but computed itself)
    }
    let first = copy_of(i, p);
    let q = &pts[first as usize];
    let (r, a, b) = (q[3] & 0xff, q[2] & 0xffff, (q[2] >> 16) & 0x3fff);
    f(first as usize);
    let off = |i: u32, j: u32| i * (r + 1) - (i * i.wrapping_sub(1)) / 2 + j;
    let (a0, b0) = (a & !3, b & !3);
    for x in a0..=(a0 + 3).min(r) {
        for y in b0..=(b0 + 3) {
            if x + y <= r && (x, y) != (a, b) {
                let k = first - off(a, b) + off(x, y);
                if pts[k as usize][0] != u32::MAX && pts[k as usize][0] & PT_COPY != 0 {
                    f(k as usize);
                }
            }
        }
    }
}

/// The cache points of triangle t of mesh mi in a slot at `base` (its grid, or its three vertices; with the back copy).
pub(crate) fn tri_points(l: &CacheLayout, gm: &[GMesh], idx: &[u32], base: u32, mi: usize, t: usize, out: &mut Vec<u32>) {
    let g = &gm[mi];
    let half = if l.two_sided[mi] { l.block[mi] / 2 } else { 0 };
    for side in 0..(if half > 0 { 2 } else { 1 }) {
        let b = base + side * half;
        if l.vertex_mode[mi] {
            let ib = g.idx_off as usize + t * 3;
            for c in 0..3 {
                out.push(b + idx[ib + c]);
            }
        } else {
            let [off, r] = l.ctri[g.tri_off as usize + t];
            let n = (r + 1) * (r + 2) / 2;
            out.extend(b + off..b + off + n);
        }
    }
}

/// Each triangle's world corners as bits: the same triangle in two stages has the same key.
pub(crate) fn tri_keys(ms: &crate::scene::Mesh, m: &M4) -> Vec<[[u32; 3]; 3]> {
    let wp: Vec<[u32; 3]> = ms.pos.iter().map(|p| xf_point(m, Vec3::from(*p)).to_array().map(f32::to_bits)).collect();
    ms.idx.chunks_exact(3).map(|t| [wp[t[0] as usize], wp[t[1] as usize], wp[t[2] as usize]]).collect()
}

/// The groups of neighbouring cache points a local update samples: (first point, points, the one that is recomputed). A
/// group never spans two objects, so every object has at least one.
pub(crate) fn rep_groups(l: &CacheLayout, gm: &[GMesh], slot_mesh: &[usize], size: u32) -> Vec<(u32, u32, u32)> {
    let mut v = Vec::new();
    for (k, &mi) in slot_mesh.iter().enumerate() {
        let n = if gm[mi].tri_count > 0 { l.block[mi] } else { 0 };
        let mut a = 0;
        while a < n {
            let c = (n - a).min(size);
            v.push((l.inst_base[k] + a, c, l.inst_base[k] + a + c / 2));
            a += c;
        }
    }
    v
}

/// A cache value's colour (half floats, never negative, not a number or infinite in no case but a broken one).
pub(crate) fn half_rgb(v: &[u16; 4]) -> [f32; 3] {
    let f = |h: u16| -> f32 {
        let (s, e, m) = (h >> 15, (h >> 10) & 31, (h & 1023) as f32);
        let x = if e == 0 { m * 2f32.powi(-24) } else if e == 31 { f32::INFINITY } else { (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15) };
        if s == 1 { -x } else { x }
    };
    [f(v[0]), f(v[1]), f(v[2])]
}

/// A number of at least 0 as a half float (rounded; 65504 at most).
pub(crate) fn half_of(x: f32) -> u16 {
    if x < 6.103515625e-5 { return (x.max(0.0) * 16777216.0).round() as u16; }
    let b = x.min(65504.0).to_bits() + 0x1000;
    (((b >> 13) as i32 - (112 << 10)) as u32).min(0x7bff) as u16
}

