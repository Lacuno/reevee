//! The points the light cache is computed at: how they lie on the meshes, which of them a local update takes, and copies and hashes of their values.
use crate::geometry::*;
use crate::gpu::{Buf, Gpu};
use crate::scene::{ObjState, Scene, M4};
use glam::Vec3;
use crate::types::*;

pub(crate) struct CacheLayout {
    pub(crate) ctri: Vec<[u32; 2]>,     // per global triangle: offset within the instance block, r (0 = vertex mode)
    pub(crate) vertex_mode: Vec<bool>,  // per mesh
    pub(crate) two_sided: Vec<bool>,    // per mesh: open (has boundary edges) -> front and back copies
    pub(crate) block: Vec<u32>,         // per mesh: points per instance
    pub(crate) inst_base: Vec<u32>,     // per instance (fixed for the shot)
    pub(crate) caps: Vec<u32>,          // per instance: its slot's size
    pub(crate) total: usize,
}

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

/// What the cache layout needs per mesh, computed once per stage: per triangle its longest world edge and its
/// distance to the subject's box (over the nearest instance), and whether the mesh is open (back-side copy).
pub(crate) struct LayoutPre {
    pub(crate) tri_edge: Vec<Vec<f32>>,
    pub(crate) tri_near: Vec<Vec<f32>>,       // The picture's width in metres at the triangle, for the camera that shows it largest (MAX: none does)
    pub(crate) tri_pair: Vec<Vec<[u32; 2]>>,   // Two triangles side by side on an edge that is long for both, one of them a strip
    pub(crate) tri_strip: Vec<Vec<bool>>,     // A long narrow triangle in sight of a camera
    pub(crate) tri_area: Vec<Vec<f32>>,       // twice its area in the mesh's own units (which triangles make up the surface)
    pub(crate) tri_dist: Vec<Vec<f32>>,
    pub(crate) open: Vec<bool>,
    pub(crate) used: Vec<bool>,
    pub(crate) hidden: Vec<bool>,
    pub(crate) tri_flip: Vec<Vec<bool>>,      // per triangle: its closed shell is turned inside out (cache its other side)
    pub(crate) solid: Vec<Vec<u32>>,          // per triangle: bit 31 = part of a closed shell, bit 30 = that shell is wound inside out
    pub(crate) vtx_tri: Vec<Vec<u32>>,        // per vertex: its largest triangle + 1 where all of its triangles lie in one plane, else 0
    pub(crate) vtx_flip: Vec<Vec<bool>>,      // per vertex: the same, for vertex-mode meshes
    pub(crate) vtx_disagree: Vec<Vec<bool>>,  // per vertex: its normal points against its triangles' winding
    pub(crate) flipped_shells: usize,
    pub(crate) lo: Vec3,
    pub(crate) hi: Vec3,
}

/// `uses[mi]`: the objects whose matrices (in `state`, the shot's key stage) place mesh mi; `inst_obj`: every object
/// with an instance (the subject's box is taken over the visible ones). `clear`, `culled`: the materials light can pass (in any frame), and those not drawn from behind.
pub(crate) fn layout_pre(sc: &Scene, state: &[ObjState], inst_obj: &[usize], uses: &[Vec<usize>], gm: &[GMesh], subject_max: f32, res: (u32, u32), clear: &[bool], culled: &[bool]) -> LayoutPre {
    // the subject's box (is_subject objects; else every visible object)
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    let mut any = false;
    for pass in 0..2 {
        for &oi in inst_obj {
            let s = &state[oi];
            if !s.visible || (pass == 0 && !sc.json.objects[oi].is_subject) {
                continue;
            }
            let Some(mi) = s.mesh else { continue };
            let m = &sc.meshes[mi];
            let (mut olo, mut ohi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for p in m.pos.iter() {
                let wp = xf_point(&s.matrix, Vec3::from(*p));
                olo = olo.min(wp);
                ohi = ohi.max(wp);
            }
            // a ground, street or tree ring centred under the subject may be flagged is_subject by its centre:
            // anything larger than --subject-max (60 m) across is not the subject
            if (ohi - olo).length() > subject_max {
                continue;
            }
            lo = lo.min(olo);
            hi = hi.max(ohi);
            any = true;
        }
        if any {
            break;
        }
    }
    let n = gm.len();
    let mut pre = LayoutPre { tri_edge: vec![vec![]; n], tri_near: vec![vec![]; n], tri_strip: vec![vec![]; n], tri_pair: vec![vec![]; n], tri_area: vec![vec![]; n], tri_dist: vec![vec![]; n], open: vec![false; n], used: vec![false; n], hidden: vec![false; n], tri_flip: vec![vec![]; n], solid: vec![vec![]; n], vtx_tri: vec![vec![]; n], vtx_flip: vec![vec![]; n], vtx_disagree: vec![vec![]; n], flipped_shells: 0, lo, hi };
    // Up to 16 cameras of all of tracks.json: position, axes, half widths at 1 m
    let cams: Vec<(Vec3, Vec3, Vec3, Vec3, f32, f32)> = {
        let (n, m) = (sc.tracks.len(), sc.tracks.len().min(16));
        let (w, h) = res;
        let hw = h as f32 / w as f32;
        (0..m).map(|i| {
            let c = &sc.tracks[if m > 1 { i * (n - 1) / (m - 1) } else { 0 }].camera;
            let (p, q) = cam_basis(c);
            let tx = 0.5 * extents(c, w as u32, h as u32).0;
            (p, q * Vec3::X, q * Vec3::Y, q * -Vec3::Z, tx, tx * hw)
        }).collect()
    };
    let cams = &cams;
    type Res = (usize, Vec<f32>, Vec<f32>, Vec<bool>, Vec<f32>, Vec<f32>, bool, bool, Vec<bool>, Vec<bool>, Vec<bool>, usize, Vec<u32>, Vec<u32>, Vec<[u32; 2]>);
    let res: Vec<Res> = std::thread::scope(|scope| {
        let hs: Vec<_> = (0..n)
            .filter(|&mi| !uses[mi].is_empty() && gm[mi].tri_count > 0)
            .map(|mi| {
                let ins = &uses[mi];
                let mesh = &sc.meshes[mi];
                let mats: Vec<M4> = ins.iter().map(|&oi| state[oi].matrix).collect();
                // camera-invisible meshes (light blockers) only feed the bounce: a 4x coarser grid
                let hidden_cam = ins.iter().all(|&oi| !sc.json.objects[oi].visible_camera);
                scope.spawn(move || {
                    let scale = mats.iter().map(|m| { let m3 = mat3_of(m); m3.x_axis.length().max(m3.y_axis.length()).max(m3.z_axis.length()) }).fold(0f32, f32::max);
                    let ntri = mesh.idx.len() / 3;
                    let per_tri = mats.len() * ntri <= 4_000_000;
                    let mesh_c = mesh.pos.iter().fold(Vec3::ZERO, |a, p| a + Vec3::from(*p)) / mesh.pos.len().max(1) as f32;
                    let dmesh = mats.iter().map(|m| bbox_dist(xf_point(m, mesh_c), lo, hi)).fold(f32::MAX, f32::min);
                    let ground = !mesh.mirrored && mesh.nrm.iter().all(|n| n[2] > 0.7);
                    let mut te = Vec::with_capacity(ntri);
                    let mut ta = Vec::with_capacity(ntri);
                    let mut ts = Vec::with_capacity(ntri);
                    let mut tn = Vec::with_capacity(ntri);
                    let mut td = Vec::with_capacity(ntri);
                    for t in 0..ntri {
                        let (a, b, c) = (Vec3::from(mesh.pos[mesh.idx[t * 3] as usize]), Vec3::from(mesh.pos[mesh.idx[t * 3 + 1] as usize]), Vec3::from(mesh.pos[mesh.idx[t * 3 + 2] as usize]));
                        // the grid's size: the geometric mean of the longest edge and the triangle's own size
                        // (sqrt of twice its area), so long slivers (bars, strips) do not get r^2 points
                        let emax = (b - a).length().max((c - b).length()).max((a - c).length());
                        let size = ((b - a).cross(c - a).length()).sqrt();
                        ta.push(size * size);
                        tn.push(if hidden_cam || mats.len() * ntri > 1_000_000 { f32::MAX } else {
                            let cc = (a + b + c) / 3.0;
                            let rad = (a - cc).length().max((b - cc).length()).max((c - cc).length()) * scale;
                            mats.iter().flat_map(|m| {
                                let w = xf_point(m, cc);
                                cams.iter().map(move |&(p, x, y, z, tx, ty)| {
                                    let v = w - p;
                                    let d = v.dot(z);
                                    let seen = d > -rad && v.dot(x).abs() < tx * d.max(0.0) + rad * (1.0 + tx) && v.dot(y).abs() < ty * d.max(0.0) + rad * (1.0 + ty);
                                    if seen { 2.0 * tx * v.length() } else { f32::MAX }
                                })
                            }).fold(f32::MAX, f32::min)
                        });
                        ts.push(emax > 2.5 * size && tn[t] < f32::MAX);
                        te.push((emax * size).sqrt() * scale * if hidden_cam { 4.0 } else if ground { 0.5 } else { 1.0 });
                        td.push(if per_tri {
                            let cc = (a + b + c) / 3.0;
                            mats.iter().map(|m| bbox_dist(xf_point(m, cc), lo, hi)).fold(f32::MAX, f32::min)
                        } else {
                            dmesh
                        });
                    }
                    // open: an edge with one triangle (positions welded at 0.1 mm)
                    let q = |p: [f32; 3]| ((p[0] * 1e4).round() as i64, (p[1] * 1e4).round() as i64, (p[2] * 1e4).round() as i64);
                    let mut weld: std::collections::HashMap<(i64, i64, i64), u32> = std::collections::HashMap::new();
                    let ids: Vec<u32> = mesh.pos.iter().map(|p| { let n = weld.len() as u32; *weld.entry(q(*p)).or_insert(n) }).collect();
                    let mut edges: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
                    for t in mesh.idx.chunks_exact(3) {
                        for k in 0..3 {
                            let (a, b) = (ids[t[k] as usize], ids[t[(k + 1) % 3] as usize]);
                            if a != b {
                                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                            }
                        }
                    }
                    let mut pairs: Vec<[u32; 2]> = Vec::new();
                    if ts.iter().any(|&x| x) {
                        let at = |v: u32| Vec3::from(mesh.pos[v as usize]);
                        let face = |i: usize| { let t = &mesh.idx[i * 3..i * 3 + 3]; (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).normalize_or_zero() }; // (only in one flat sheet: not round the corner into a frame's chambers)
                        let mut first: std::collections::HashMap<(u32, u32), u32> = Default::default();
                        for (ti, t) in mesh.idx.chunks_exact(3).enumerate() {
                            let len = [0, 1, 2].map(|k| (at(t[(k + 1) % 3]) - at(t[k])).length());
                            for k in 0..3 {
                                let (a, b) = (ids[t[k] as usize], ids[t[(k + 1) % 3] as usize]);
                                if a != b && len[k] >= 0.4 * len[0].max(len[1]).max(len[2]) {
                                    if let Some(o) = first.insert((a.min(b), a.max(b)), ti as u32) {
                                        if (ts[o as usize] || ts[ti]) && face(o as usize).dot(face(ti)) > 0.7 { pairs.push([o, ti as u32]); }
                                    }
                                }
                            }
                        }
                    }
                    // a ground (every normal up) is open but never seen from below: no back-side copy
                    let open = !ground && !hidden_cam && edges.values().any(|&c| c == 1);
                    // shells (triangles joined through welded vertices): a closed shell (every edge used twice)
                    // whose winding encloses a negative volume is inside out; the cache then stores its other side,
                    // the one a camera outside sees (the verge boards' back faces read their inside)
                    let nw = weld.len();
                    let mut par: Vec<u32> = (0..nw as u32).collect();
                    fn root(p: &mut [u32], mut x: u32) -> u32 {
                        while p[x as usize] != x {
                            p[x as usize] = p[p[x as usize] as usize];
                            x = p[x as usize];
                        }
                        x
                    }
                    for t in mesh.idx.chunks_exact(3) {
                        let (a, b, c) = (root(&mut par, ids[t[0] as usize]), root(&mut par, ids[t[1] as usize]), root(&mut par, ids[t[2] as usize]));
                        par[b as usize] = a;
                        let c2 = root(&mut par, c);
                        par[c2 as usize] = a;
                    }
                    // A box built against another one without the wall between them (a slab round a hole) is a solid too: the
                    // edges of its open side lie on the other's face. Taken for hollow, the slab kept light points inside itself.
                    // `covered` = the edges of one triangle that lie on a face which is not in that triangle's plane.
                    let mut covered: std::collections::HashSet<(u32, u32)> = Default::default();
                    if edges.values().filter(|&&c| c == 1).count() * ntri <= 2_000_000 {
                        let at = |t: &[u32], k: usize| Vec3::from(mesh.pos[t[k] as usize]);
                        let faces: Vec<(Vec3, Vec3, Vec3, Vec3)> = mesh.idx.chunks_exact(3).map(|t| (at(t, 0), at(t, 1), at(t, 2), (at(t, 1) - at(t, 0)).cross(at(t, 2) - at(t, 0)).normalize_or_zero())).collect();
                        for (ti, t) in mesh.idx.chunks_exact(3).enumerate() {
                            for k in 0..3 {
                                let e = (ids[t[k] as usize], ids[t[(k + 1) % 3] as usize]);
                                let e = (e.0.min(e.1), e.0.max(e.1));
                                if e.0 != e.1 && edges[&e] == 1 {
                                    let (p, q) = (at(t, k), at(t, (k + 1) % 3));
                                    let on = |x: Vec3| faces.iter().any(|&(a, b, c, n)| {
                                        n.dot(faces[ti].3).abs() < 0.99 && n != Vec3::ZERO && (x - a).dot(n).abs() < 2e-4
                                            && [(a, b), (b, c), (c, a)].iter().all(|&(u, v)| (v - u).cross(x - u).dot(n) >= -2e-4 * (v - u).length())
                                    });
                                    // (not the ends: they lie on the neighbours' faces anyway)
                                    if [0.1, 0.35, 0.65, 0.9].iter().all(|&f| on(p + (q - p) * f)) {
                                        covered.insert(e);
                                    }
                                }
                            }
                        }
                    }
                    let mut shell_open = vec![false; nw];
                    for (&(a, _), &c) in edges.iter() {
                        if c != 2 {
                            let r = root(&mut par, a);
                            shell_open[r as usize] = true;
                        }
                    }
                    // solid: every edge used an even number of times (boxes that share an edge count too)
                    let mut hollow = vec![false; nw];
                    for (&(a, b), &c) in edges.iter() {
                        if c % 2 != 0 && !covered.contains(&(a, b)) && (c == 1 || covered.is_empty()) {
                            hollow[root(&mut par, a) as usize] = true;
                        }
                    }
                    // (a mirrored object's copy: its sides as they are in the world)
                    let side = if mesh.mirrored { -1f64 } else { 1.0 };
                    let mut vol = vec![0f64; nw];
                    let mut vol_c = vec![0f64; nw]; // about the mesh's middle, for the shells with a covered side (the missing wall counts little there)
                    let mut vacc = vec![Vec3::ZERO; mesh.pos.len()];
                    for t in mesh.idx.chunks_exact(3) {
                        let (p0, p1, p2) = (Vec3::from(mesh.pos[t[0] as usize]), Vec3::from(mesh.pos[t[1] as usize]), Vec3::from(mesh.pos[t[2] as usize]));
                        let r = root(&mut par, ids[t[0] as usize]);
                        vol[r as usize] += side * p0.dot(p1.cross(p2)) as f64;
                        vol_c[r as usize] += side * (p0 - mesh_c).dot((p1 - mesh_c).cross(p2 - mesh_c)) as f64;
                        let fnrm = (p1 - p0).cross(p2 - p0);
                        for &v in t {
                            vacc[v as usize] += fnrm;
                        }
                    }
                    let shell_flip: Vec<bool> = (0..nw).map(|r| !shell_open[r] && vol[r] < 0.0).collect();
                    let tri_flip: Vec<bool> = mesh.idx.chunks_exact(3).map(|t| shell_flip[root(&mut par, ids[t[0] as usize]) as usize]).collect();
                    let mut vtx_tri = vec![0u32; mesh.pos.len()];
                    let mut vtx_area = vec![0f32; mesh.pos.len()];
                    for (t, c) in mesh.idx.chunks_exact(3).enumerate() {
                        let p = |k: usize| Vec3::from(mesh.pos[c[k] as usize]);
                        let f = (p(1) - p(0)).cross(p(2) - p(0));
                        let a = f.length();
                        for &v in c {
                            let v = v as usize;
                            if a > 1e-12 && f.dot(vacc[v]) < 0.9995 * a * vacc[v].length() {
                                vtx_area[v] = f32::MAX; // not flat here
                                vtx_tri[v] = 0;
                            } else if a > vtx_area[v] {
                                vtx_area[v] = a;
                                vtx_tri[v] = t as u32 + 1;
                            }
                        }
                    }
                    let solid: Vec<u32> = mesh.idx.chunks_exact(3).map(|t| {
                        let r = root(&mut par, ids[t[0] as usize]) as usize;
                        if hollow[r] { 0 } else { 0x8000_0000 | if (if covered.is_empty() { vol[r] } else { vol_c[r] }) < 0.0 { 0x4000_0000 } else { 0 } }
                    }).collect();
                    // A closed shell round a camera is a room (or a sky dome, a studio box), not a solid: what is seen of it is its inside.
                    // Its mesh keeps the light of both sides, and no point in the room counts as buried in it. The shells no camera ever stands in stay
                    // solids, so no light point stands inside a wall. A room's inner skin inside its outer one (their windings cancel) bounds the wall between them.
                    let (mut solid, mut open) = (solid, open);
                    let mut rooms = 0usize;
                    if !hidden_cam {
                        let mut shells: std::collections::HashMap<usize, (Vec3, Vec3, Vec<u32>)> = Default::default();
                        for (t, c) in mesh.idx.chunks_exact(3).enumerate().filter(|(t, _)| solid[*t] != 0) {
                            let s = shells.entry(root(&mut par, ids[c[0] as usize]) as usize).or_insert((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), vec![]));
                            c.iter().for_each(|&v| { let p = Vec3::from(mesh.pos[v as usize]); s.0 = s.0.min(p); s.1 = s.1.max(p); });
                            s.2.push(t as u32);
                        }
                        let round = |eye: Vec3, ts: &[u32]| -> bool { // (the solid angle all its triangles fill, seen from there: 4 pi or 0)
                            let sum: f64 = ts.iter().map(|&t| {
                                let [a, b, c] = [0, 1, 2].map(|k| (Vec3::from(mesh.pos[mesh.idx[t as usize * 3 + k] as usize]) - eye).as_dvec3());
                                let (la, lb, lc) = (a.length(), b.length(), c.length());
                                2.0 * a.dot(b.cross(c)).atan2(la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb)
                            }).sum();
                            sum.abs() > 2.0 * std::f64::consts::PI
                        };
                        let mut eyes: std::collections::HashSet<[u32; 3]> = Default::default();
                        for tr in &sc.tracks {
                            let c = &tr.camera.matrix;
                            for &oi in ins {
                                let ov = tr.objects.iter().find(|x| x.object == oi);
                                let (m, vis) = (ov.and_then(|x| x.matrix).unwrap_or(sc.json.objects[oi].matrix), ov.and_then(|x| x.visible).unwrap_or(sc.json.objects[oi].visible));
                                let m3 = mat3_of(&m);
                                if vis && m3.determinant() != 0.0 {
                                    eyes.insert((m3.inverse() * Vec3::new(c[3] - m[3], c[7] - m[7], c[11] - m[11])).to_array().map(f32::to_bits));
                                }
                            }
                        }
                        // Nobody needs to stand in it: a closed shell with a pane in it is looked into through the pane, and lit through it. So whoever is just behind a pane
                        // counts as well (behind a face that is not drawn from behind too, where the shell is turned inside out). A shell that is all glass, or a wall
                        // that is all faded, has no pane: it stays a solid. And so does a double glazing with its spacer, or a sash with its glass: whoever looks in there sees
                        // the other pane. In a room at least a quarter of the looks from the pane (of 64 all round) end on something opaque
                        let mat_of = |oi: usize, t: u32| { let v = &state[oi].mats; v.get((mesh.tmat[t as usize] as usize & 0xfff).min(v.len().max(1) - 1)).copied().flatten() };
                        let is = |l: &[bool], m: Option<usize>| m.is_some_and(|m| l.get(m) == Some(&true));
                        let walls = |eye: Vec3, ts: &[u32]| -> bool {
                            (0..64).filter(|&i| {
                                let z = 1.0 - (i as f32 + 0.5) / 32.0;
                                let (r, a) = ((1.0 - z * z).sqrt(), i as f32 * 2.399_963);
                                let d = Vec3::new(r * a.cos(), r * a.sin(), z);
                                let hit = ts.iter().filter_map(|&t| {
                                    let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(mesh.pos[mesh.idx[t as usize * 3 + k] as usize]));
                                    let (u, v) = (b - a, c - a);
                                    let p = d.cross(v);
                                    let det = u.dot(p);
                                    let q = (eye - a).cross(u);
                                    let (x, y, l) = ((eye - a).dot(p) / det, d.dot(q) / det, v.dot(q) / det);
                                    (det != 0.0 && x >= 0.0 && y >= 0.0 && x + y <= 1.0 && l > 0.0).then_some((l, t))
                                }).min_by(|a, b| a.0.total_cmp(&b.0));
                                hit.is_some_and(|(_, t)| ins.iter().any(|&oi| !is(clear, mat_of(oi, t))))
                            }).count() >= 16
                        };
                        let mut panes: Vec<(usize, Vec3)> = vec![];
                        for (&r, s) in &shells {
                            let pane = |t: &u32| ins.iter().any(|&oi| { let m = mat_of(oi, *t); is(clear, m) || (vol[r] < 0.0 && is(culled, m)) });
                            if ins.iter().any(|&oi| s.2.iter().any(|&t| !is(clear, mat_of(oi, t)))) {
                                let big = s.2.iter().filter(|t| pane(t)).max_by(|&&a, &&b| ta[a as usize].total_cmp(&ta[b as usize]).then(b.cmp(&a)));
                                if let Some(&t) = big {
                                    let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(mesh.pos[mesh.idx[t as usize * 3 + k] as usize]));
                                    let n = (b - a).cross(c - a).normalize_or_zero() * (s.1 - s.0).length() * 1e-3;
                                    panes.extend([n, -n].map(|n| (a + b + c) / 3.0 + n).into_iter().map(|p| (r, p)));
                                }
                            }
                        }
                        let mut mark: std::collections::HashMap<usize, bool> = Default::default(); // the shell -> is it a room's inner skin
                        for (own, eye) in eyes.into_iter().map(|e| (None, Vec3::from(e.map(f32::from_bits)))).chain(panes.into_iter().map(|(r, p)| (Some(r), p))) {
                            let at: Vec<usize> = shells.iter().filter(|(_, s)| eye.cmpgt(s.0).all() && eye.cmplt(s.1).all() && round(eye, &s.2)).map(|(&r, _)| r).collect();
                            if own.is_some_and(|r| !at.contains(&r) || !walls(eye, &shells[&r].2)) { continue; }
                            let wall = at.iter().map(|&r| if vol[r] < 0.0 { -1 } else { 1 }).sum::<i32>() == 0;
                            at.iter().for_each(|&r| *mark.entry(r).or_insert(true) &= wall);
                        }
                        for (r, wall) in &mark {
                            shells[r].2.iter().for_each(|&t| solid[t as usize] = if *wall { 0x8000_0000 } else { 0 });
                        }
                        rooms = mark.len();
                        open |= rooms > 0;
                    }
                    if rooms > 0 { eprintln!("cache: '{}': {rooms} closed shell(s) with a window or a camera inside: taken for a room, lit inside", mesh.name); }
                    let vtx_flip: Vec<bool> = (0..mesh.pos.len()).map(|v| shell_flip[root(&mut par, ids[v]) as usize]).collect();
                    let vtx_dis: Vec<bool> = (0..mesh.pos.len()).map(|v| side as f32 * Vec3::from(mesh.nrm[v]).dot(vacc[v]) < 0.0).collect();
                    let nflip = (0..nw).filter(|&r| par[r] == r as u32 && shell_flip[r]).count();
                    (mi, te, tn, ts, ta, td, open, hidden_cam, tri_flip, vtx_flip, vtx_dis, nflip, solid, vtx_tri, pairs)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (mi, te, tn, ts, ta, td, open, hid, tf, vf, vd, nf, so, vt, pr) in res {
        pre.tri_pair[mi] = pr;
        pre.vtx_tri[mi] = vt;
        pre.solid[mi] = so;
        pre.tri_flip[mi] = tf;
        pre.vtx_flip[mi] = vf;
        pre.vtx_disagree[mi] = vd;
        pre.flipped_shells += nf;
        pre.hidden[mi] = hid;
        pre.tri_edge[mi] = te;
        pre.tri_area[mi] = ta;
        pre.tri_near[mi] = tn;
        pre.tri_strip[mi] = ts;
        pre.tri_dist[mi] = td;
        pre.open[mi] = open;
        pre.used[mi] = true;
    }
    pre
}

/// The shot's cache layout: fixed for the whole shot, so a frame's cache can start from the key stage's.
/// Every mesh in use gets its grid (ctri, vertex mode, block); a mesh with the key mesh's topology copies the key
/// mesh's grid (`src`), so its points sit where the key's did. Each instanced object owns a slot of `cap` points
/// (static: its mesh's block; dynamic: the largest block of the meshes it ever shows).
pub(crate) fn make_layout(pre: &LayoutPre, gm: &[GMesh], src: &[usize], obj_meshes: &[Vec<usize>], texel0: f32, vtx_mean: bool, near: f32) -> CacheLayout {
    let d0 = 4.0f32;
    let cap = 64.0f32;                       // far ground: one texel can be large (its light is uniform)
    let texel_at = |d: f32| (texel0 * (d / d0).max(1.0)).min(cap);
    let mut ctri = vec![[0u32; 2]; gm.iter().map(|g| g.tri_count as usize).sum()];
    let mut vertex_mode = vec![false; gm.len()];
    let mut block = vec![0u32; gm.len()];
    for (mi, g) in gm.iter().enumerate() {
        if !pre.used[mi] || src[mi] != mi {
            continue;
        }
        let mut rs = Vec::with_capacity(g.tri_count as usize);
        let (mut ratio_sum, mut by_area, mut area) = (0f64, 0f64, 0f64);
        for t in 0..g.tri_count as usize {
            let ratio = pre.tri_edge[mi][t] / texel_at(pre.tri_dist[mi][t]).min(pre.tri_near[mi][t] * near);
            ratio_sum += ratio as f64;
            by_area += (ratio * pre.tri_area[mi][t]) as f64;
            area += pre.tri_area[mi][t] as f64;
            let r = (ratio.ceil() as u32).clamp(1, 128);
            // Strips side by side get the same number of cells along them, so that their points stand in rows. (One had 13, the next 14: under a bar's
            // frame the points of one stood in the dark gap where the other's stood before it, a pattern of light and dark patches)
            rs.push(if pre.tri_strip[mi][t] { [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128].into_iter().find(|&q| q >= r).unwrap_or(128) } else { r });
        }
        // and two side by side of different width (a wedge between wide ones) take the larger number, all along the sheet they make, at most 8 x their own
        let own = rs.clone();
        for _ in 0..64 {
            let was = rs.clone();
            for &[a, b] in &pre.tri_pair[mi] {
                let (a, b) = (a as usize, b as usize);
                rs[a] = rs[a].max(was[b].min(own[a] * 8));
                rs[b] = rs[b].max(was[a].min(own[b] * 8));
            }
            if rs == was { break; }
        }
        let mean_ratio = ratio_sum / g.tri_count.max(1) as f64;
        // And most of its SURFACE is in small triangles. Many small ones on the edges made a coat of plaster a vertex mesh: its 30 x 377 mm
        // strips had light at their ends only, which showed as a comb of streaks (and the ceiling panels' 3 m faces the same)
        if (mean_ratio < 1.5 && (vtx_mean || by_area < 1.5 * area.max(1e-12))) || pre.hidden[mi] {
            vertex_mode[mi] = true;
            block[mi] = g.vtx_count;
        } else {
            let mut off = 0u32;
            for (t, &r) in rs.iter().enumerate() {
                ctri[g.tri_off as usize + t] = [off, r];
                off += (r + 1) * (r + 2) / 2;
            }
            block[mi] = off;
        }
        if pre.open[mi] {
            block[mi] *= 2;
        }
    }
    let mut two_sided = pre.open.clone();
    for (mi, g) in gm.iter().enumerate() {
        let sm = src[mi];
        if sm != mi {
            vertex_mode[mi] = vertex_mode[sm];
            block[mi] = block[sm];
            two_sided[mi] = two_sided[sm];
            let (a, b) = (gm[sm].tri_off as usize, g.tri_off as usize);
            for t in 0..g.tri_count as usize {
                ctri[b + t] = ctri[a + t];
            }
        }
    }
    let mut inst_base = Vec::with_capacity(obj_meshes.len());
    let mut caps = Vec::with_capacity(obj_meshes.len());
    let mut total = 0u64;
    for ms in obj_meshes {
        let c = ms.iter().map(|&mi| block[mi]).max().unwrap_or(0);
        inst_base.push(total as u32);
        caps.push(c);
        total += c as u64;
    }
    CacheLayout { ctri, vertex_mode, two_sided, block, inst_base, caps, total: total as usize }
}

/// The points of instance k showing mesh mi, padded to the slot's capacity (unused points have x = u32::MAX).
/// Bit 30 of .z = compute the side opposite the winding's front: the back copy of an open mesh, or the outside of a
/// closed shell turned inside out. Vertex-mode points follow the triangles' winding (a vertex normal against it is
/// turned round first).
pub(crate) fn obj_points(l: &CacheLayout, pre: &LayoutPre, src: &[usize], gm: &[GMesh], k: usize, mi: usize, moves: bool, seen: bool) -> Vec<[u32; 4]> {
    let cap = l.caps[k] as usize;
    let mut points: Vec<[u32; 4]> = Vec::with_capacity(cap);
    let gmm = &gm[mi];
    let sm = src[mi];
    let two = l.two_sided[mi];
    // bit 31: the object changes in the shot (cache_place reads it, then uses the bit for the cells that get more rays)
    let inst = k as u32 | if seen { PT_SEEN } else { 0 };
    let moves = (moves as u32) << 31;
    for side in 0..(if two { 2u32 } else { 1 }) {
        if l.vertex_mode[mi] {
            for v in 0..gmm.vtx_count {
                let vi = v as usize;
                let dis = pre.vtx_disagree[sm].get(vi).copied().unwrap_or(false);
                let fl = !two && pre.vtx_flip[sm].get(vi).copied().unwrap_or(false);
                let back = ((side == 1) ^ dis ^ fl) as u32;
                points.push([inst, v, moves | back << 30 | pre.vtx_tri[mi].get(vi).copied().unwrap_or(0), 0]);
            }
        } else {
            for t in 0..gmm.tri_count {
                let r = l.ctri[(gmm.tri_off + t) as usize][1];
                let fl = !two && pre.tri_flip[sm].get(t as usize).copied().unwrap_or(false);
                let back = (((side == 1) ^ fl) as u32) << 30;
                for i in 0..=r {
                    for jj in 0..=(r - i) {
                        points.push([inst, t, i | (jj << 16) | back | moves, r]);
                    }
                }
            }
        }
    }
    points.resize(cap.max(points.len()), [u32::MAX, 0, 0, 0]);
    points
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

/// The points two anchors disagree on: buried in one of them, or a channel apart by more than a twelfth (and by `floor`).
pub(crate) fn far_apart(a: &Buf, b: &Buf, n: usize, floor: f32, rel: f32) -> Vec<u32> {
    let (a, b): (&[[u16; 4]], &[[u16; 4]]) = (Gpu::read(a, n), Gpu::read(b, n));
    let c = n.div_ceil(12).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = a.chunks(c).zip(b.chunks(c)).enumerate().map(|(q, (a, b))| s.spawn(move || {
            a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y && (x[3] != y[3] || { let (x, y) = (half_rgb(x), half_rgb(y)); (0..3).any(|c| (x[c] - y[c]).abs() > rel * x[c].min(y[c]) + floor) })).map(|(i, _)| (q * c + i) as u32).collect::<Vec<u32>>()
        })).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}
/// The numbers below n for which f holds, in order, on all cores.
pub(crate) fn par_pick(n: usize, f: &(dyn Fn(usize) -> bool + Sync)) -> Vec<u32> {
    let c = n.div_ceil(12).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..n).step_by(c).map(|a| s.spawn(move || (a..(a + c).min(n)).filter(|&i| f(i)).map(|i| i as u32).collect::<Vec<u32>>())).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>().concat()
    })
}
/// ... and f on every element with its number.
pub(crate) fn par_each<T: Send>(v: &mut [T], f: &(dyn Fn(usize, &mut T) + Sync)) {
    let c = v.len().div_ceil(12).max(1);
    std::thread::scope(|s| v.chunks_mut(c).enumerate().for_each(|(q, v)| { s.spawn(move || v.iter_mut().enumerate().for_each(|(i, x)| f(q * c + i, x))); }));
}
/// What `fill_from` needs to know of the meshes: positions, normals, corners, and each instance's mesh.
pub(crate) struct Faces<'a> { pub(crate) pos: &'a [[f32; 3]], pub(crate) nrm: &'a [[f32; 3]], pub(crate) idx: &'a [u32], pub(crate) gm: &'a [GMesh], pub(crate) mesh: &'a [usize] }
/// For every point whose light is not needed up to this pass another one of its object whose light is, MAX for those that are needed and where the object has none.
/// One of the same face (a triangle and a side) if there is any, the closest in the grid; else of the closest face that looks the same way. Before, it was the last such
/// point before it in the object's list, which may lie on a face round the corner: beside small glowing things thin bright lines crossed faces that were dark.
pub(crate) fn fill_from(l: &CacheLayout, need: &[u8], pass: usize, pts: &[[u32; 4]], fc: &Faces, old: bool) -> Vec<u32> {
    let mut from = vec![u32::MAX; l.total];
    if old { // (REEVEE_OLD_FILL=1: the older way, to compare)
        for (&a, &n) in l.inst_base.iter().zip(&l.caps) {
            let r = a as usize..(a + n) as usize;
            let Some(mut last) = r.clone().find(|&i| need[i] as usize > pass) else { continue };
            for i in r { if need[i] as usize > pass { last = i } else { from[i] = last as u32 } }
        }
        return from;
    }
    let is = |i: usize| need[i] as usize > pass;
    let mut parts: Vec<(usize, usize, &mut [u32])> = Vec::new();
    let mut rest = &mut from[..];
    let mut at = 0;
    for (k, (&a, &n)) in l.inst_base.iter().zip(&l.caps).enumerate() {
        let (a, n) = (a as usize, n as usize);
        let (_, r) = std::mem::take(&mut rest).split_at_mut(a - at);
        let (own, r) = r.split_at_mut(n);
        parts.push((k, a, own));
        rest = r;
        at = a + n;
    }
    let next = std::sync::Mutex::new(parts.into_iter());
    std::thread::scope(|sc| for _ in 0..12 { sc.spawn(|| loop {
        let Some((k, a, own)) = next.lock().unwrap().next() else { break };
        if own.is_empty() || !(a..a + own.len()).any(is) { continue; }
        let m = &fc.gm[fc.mesh[k]];
        // where a point's face is and where it looks, in the object
        let place = |i: usize| -> (Vec3, Vec3) {
            let p = pts[i];
            let s = if p[2] & 0x4000_0000 != 0 { -1.0 } else { 1.0 };
            if p[3] & 0xff == 0 {
                let v = m.vtx_off as usize + p[1] as usize;
                return (Vec3::from(fc.pos[v]), Vec3::from(fc.nrm[v]) * s);
            }
            let [x, y, z] = [0, 1, 2].map(|c| Vec3::from(fc.pos[m.vtx_off as usize + fc.idx[m.idx_off as usize + 3 * p[1] as usize + c] as usize]));
            ((x + y + z) / 3.0, (y - x).cross(z - x).normalize_or_zero() * s)
        };
        let way = |n: Vec3| { let q = n.abs(); let c = if q.x >= q.y && q.x >= q.z { 0 } else if q.y >= q.z { 1 } else { 2 }; 2 * c + (n[c] < 0.0) as usize };
        let mut lone: Vec<(usize, usize)> = Vec::new(); // faces without such a point
        let mut good: Vec<(u32, Vec3, Vec3)> = Vec::new(); // of the others the middle one of theirs
        let end = a + own.len();
        let mut i = a;
        while i < end {
            let p = pts[i];
            if p[0] == u32::MAX { i += 1; continue; }
            let grid = p[3] & 0xff != 0;
            let mut e = i + 1;
            while grid && e < end && pts[e][0] != u32::MAX && pts[e][1] == p[1] && (pts[e][2] ^ p[2]) & 0x4000_0000 == 0 { e += 1; }
            let have: Vec<usize> = (i..e).filter(|&q| is(q)).collect();
            if have.is_empty() {
                lone.push((i, e));
            } else {
                let (x, n) = place(i);
                good.push((have[have.len() / 2] as u32, x, n));
                if have.len() < e - i {
                    let ij = |q: usize| ((pts[q][2] & 0xffff) as i32, (pts[q][2] >> 16 & 0x3fff) as i32);
                    let r = (p[3] & 0xff) as i32;
                    for q in i..e {
                        if is(q) { continue; }
                        let (x, y) = ij(q);
                        // the ring round it, then the next one, ...; far away the one before or after it in the list
                        let near = (1..4i32).find_map(|d| (-d..=d).flat_map(|u| (-d..=d).map(move |v| (u, v))).filter(|(u, v)| u.abs().max(v.abs()) == d).filter_map(|(u, v)| {
                            let (x, y) = (x + u, y + v);
                            if x < 0 || y < 0 || x + y > r { return None; }
                            let t = i + (x * (r + 1) - x * (x - 1) / 2 + y) as usize;
                            (t < e && is(t)).then_some((u * u + v * v, t))
                        }).min()).map(|x| x.1);
                        own[q - a] = near.unwrap_or_else(|| {
                            let c = have.partition_point(|&t| t < q);
                            let far = |t: usize| { let (u, v) = ij(t); (u - x).pow(2) + (v - y).pow(2) };
                            [c.wrapping_sub(1), c].iter().filter_map(|&c| have.get(c).copied()).min_by_key(|&t| far(t)).unwrap()
                        }) as u32;
                    }
                }
            }
            i = e;
        }
        if lone.is_empty() || good.is_empty() { continue; }
        // the faces by where they look, along a curve that keeps near things together
        let (lo, hi) = good.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), g| (l.min(g.1), h.max(g.1)));
        let size = (hi - lo).max(Vec3::splat(1e-6));
        let key = |p: Vec3| -> u32 {
            let q = ((p - lo) / size).clamp(Vec3::ZERO, Vec3::ONE) * 1023.0;
            let spread = |v: f32| (0..10).fold(0u32, |a, b| a | ((v as u32 >> b) & 1) << (3 * b));
            spread(q.x) | spread(q.y) << 1 | spread(q.z) << 2
        };
        let mut by: [Vec<(u32, u32, Vec3, Vec3)>; 6] = Default::default();
        good.iter().for_each(|g| by[way(g.2)].push((key(g.1), g.0, g.1, g.2)));
        by.iter_mut().for_each(|v| v.sort_unstable_by_key(|x| (x.0, x.1)));
        for (s, e) in lone {
            let (x, n) = place(s);
            let (c, w) = (key(x), way(n));
            let closest = |ways: &[usize]| ways.iter().flat_map(|&w| { let v = &by[w]; let c = v.partition_point(|g| g.0 < c); v[c.saturating_sub(16)..(c + 16).min(v.len())].iter() })
                .map(|g| (g.2.distance_squared(x) * (1.0 + 8.0 * (1.0 - g.3.dot(n)).max(0.0)), g.1)).min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))).map(|g| g.1);
            let t = closest(&[w]).or_else(|| closest(&[0, 1, 2, 3, 4, 5].into_iter().filter(|&q| q != w ^ 1).collect::<Vec<_>>())).or_else(|| closest(&[w ^ 1])).unwrap();
            own[s - a..e - a].iter_mut().for_each(|x| *x = t);
        }
    }); });
    from
}
/// Copies n 8-byte values between shared buffers, in parallel.
pub(crate) fn par_copy(dst: &Buf, src: &Buf, n: usize) {
    let s: &[u64] = Gpu::read(src, n);
    let c = n.div_ceil(8).max(1);
    std::thread::scope(|sc| {
        for (i, x) in s.chunks(c).enumerate() {
            let d = dst.clone();
            let d = SendBuf(d);
            sc.spawn(move || { let d = d; Gpu::write_at(&d.0, i * c, x) });
        }
    });
}
pub(crate) struct SendBuf(pub(crate) Buf);
// (a shared Metal buffer; every thread writes its own part)
unsafe impl Send for SendBuf {}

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

/// A hash of the first n 8-byte values of a buffer (in parallel; the same in every process).
pub(crate) fn hash_buf(b: &Buf, n: usize) -> u64 {
    if n == 0 {
        return 0;
    }
    let d: &[u64] = Gpu::read(b, n);
    let parts: Vec<u64> = std::thread::scope(|s| {
        let hs: Vec<_> = d.chunks(n.div_ceil(16)).map(|c| s.spawn(|| c.iter().fold(0xcbf29ce484222325u64, |a, &x| (a ^ x).wrapping_mul(0x100000001b3).rotate_left(23)))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    parts.iter().fold(n as u64, |a, &x| (a ^ x).wrapping_mul(0x100000001b3).rotate_left(23))
}
