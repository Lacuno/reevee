//! Which triangles can lie at the same distance as another one. The BVH differs from process to process, and with it which of two
//! coincident triangles a ray reports; `closest` in the shaders settles that with a second query. Here, once per shot, one triangle of every
//! pair whose insides touch or cross is marked near the other, so that a hit on any other triangle needs no query (the rule and why it is
//! enough: at `tiebreak` in the shaders). Marking too many costs time, never the picture.
use glam::{DVec3, Vec3};
use std::sync::{Mutex, atomic::{AtomicUsize, Ordering::Relaxed}};

/// The rim of a triangle, in barycentric units: hits there are always checked, so only the inside counts here. Its width is chosen per
/// triangle (`rim`), as a class 0..=6 = 2^-(6 + 2 x class): a few hairs of the shortest height, so that neighbours along
/// an edge do not touch with their insides. The shader reads the class from bits 12-14 of the material slot (`tie_clear`).
fn rim(t: &[Vec3; 3]) -> u16 {
    let v = t.map(|v| v.as_dvec3());
    let longest = (v[1] - v[0]).length().max((v[2] - v[1]).length()).max((v[0] - v[2]).length());
    let height = (v[1] - v[0]).cross(v[2] - v[0]).length() / longest.max(1e-12);
    let c = v.iter().map(|x| x.abs().max_element()).fold(0.0, f64::max);
    (0..=6u16).rev().find(|&k| height * width(k) >= 4.0 * hair(c)).unwrap_or(0)
}
fn width(class: u16) -> f64 {
    1.0 / (64u64 << (2 * class)) as f64
}
const LEAF: usize = 4;

/// How far apart two faces may be and still be taken for each other: a dozen roundings of a 32 bit coordinate, like the breadth `tiebreak`
/// looks at.
fn hair(c: f64) -> f64 {
    5e-6 + 1.5e-6 * c
}

/// The insides of triangles (without their rims) in a tree of boxes.
struct Tree {
    inside: Vec<[DVec3; 3]>,
    boxes: Vec<(Vec3, Vec3)>,
    order: Vec<(u64, u32)>,
    nodes: Vec<Node>,
}
// (box, first, last + 1, right child); the left child follows its parent
struct Node {
    lo: Vec3,
    hi: Vec3,
    a: u32,
    b: u32,
    right: u32,
}
impl Tree {
    fn new(tris: &[[Vec3; 3]], rims: &[u16]) -> Tree {
        let inside: Vec<[DVec3; 3]> = tris.iter().zip(rims).map(|(t, &r)| {
            let [a, b, c] = t.map(|v| v.as_dvec3());
            let w = width(r);
            let s = |a: DVec3, b: DVec3, c: DVec3| a * (1.0 - 2.0 * w) + (b + c) * w;
            [s(a, b, c), s(b, c, a), s(c, a, b)]
        }).collect();
        // the boxes, with more than half the tolerance on every side
        let boxes: Vec<(Vec3, Vec3)> = inside.iter().map(|t| {
            let (lo, hi) = (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]));
            let e = hair(lo.abs().max(hi.abs()).max_element());
            ((lo - 1.5 * e).as_vec3(), (hi + 1.5 * e).as_vec3())
        }).collect();
        // in the order of their places on a Z curve
        let (lo, hi) = boxes.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), x| (a.min(x.0), b.max(x.1)));
        let size = (hi - lo).max(Vec3::splat(1e-6));
        let spread = |x: f32| -> u64 {
            let mut v = (x.clamp(0.0, 1.0) * 2097151.0) as u64;
            for (s, m) in [(32, 0x1f00000000ffffu64), (16, 0x1f0000ff0000ff), (8, 0x100f00f00f00f00f), (4, 0x10c30c30c30c30c3), (2, 0x1249249249249249)] {
                v = (v | v << s) & m;
            }
            v
        };
        let mut order: Vec<(u64, u32)> = boxes.iter().enumerate().map(|(i, x)| {
            let c = ((x.0 + x.1) * 0.5 - lo) / size;
            (spread(c.x) << 2 | spread(c.y) << 1 | spread(c.z), i as u32)
        }).collect();
        order.sort_unstable();
        let mut nodes = Vec::with_capacity(tris.len());
        if !tris.is_empty() {
            Self::build(&mut nodes, &order, &boxes, 0, tris.len());
        }
        Tree { inside, boxes, order, nodes }
    }
    fn build(nodes: &mut Vec<Node>, order: &[(u64, u32)], boxes: &[(Vec3, Vec3)], a: usize, b: usize) -> usize {
        let me = nodes.len();
        nodes.push(Node { lo: Vec3::INFINITY, hi: Vec3::NEG_INFINITY, a: a as u32, b: b as u32, right: 0 });
        if b - a <= LEAF {
            for x in &order[a..b] {
                let q = &boxes[x.1 as usize];
                nodes[me].lo = nodes[me].lo.min(q.0);
                nodes[me].hi = nodes[me].hi.max(q.1);
            }
            return me;
        }
        let m = (a + b) / 2;
        let l = Self::build(nodes, order, boxes, a, m);
        let r = Self::build(nodes, order, boxes, m, b);
        nodes[me].lo = nodes[l].lo.min(nodes[r].lo);
        nodes[me].hi = nodes[l].hi.max(nodes[r].hi);
        nodes[me].right = r as u32;
        me
    }
    /// The triangles from place `from` of the order on that come closer than a hair to `t` (box `bx`).
    fn near(&self, t: &[DVec3; 3], bx: (Vec3, Vec3), from: usize, stack: &mut Vec<usize>, mut found: impl FnMut(u32)) {
        let (blo, bhi) = bx;
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        while let Some(k) = stack.pop() {
            let nd = &self.nodes[k];
            if nd.b as usize <= from || nd.lo.cmpgt(bhi).any() || nd.hi.cmplt(blo).any() {
                continue;
            }
            if nd.right != 0 {
                stack.push(nd.right as usize);
                stack.push(k + 1);
                continue;
            }
            for q in (nd.a as usize).max(from)..nd.b as usize {
                let j = self.order[q].1 as usize;
                if !(self.boxes[j].0.cmpgt(bhi).any() || self.boxes[j].1.cmplt(blo).any()) && touch(t, &self.inside[j]) {
                    found(j as u32);
                }
            }
        }
    }
    /// Every touching pair inside this tree, once.
    fn pairs(&self) -> Vec<[u32; 2]> {
        parallel(self.order.len(), 1024, |p, stack, out| {
            let i = self.order[p].1;
            self.near(&self.inside[i as usize], self.boxes[i as usize], p + 1, stack, |j| out.push([i, j]));
        })
    }
    /// The pairs of `o`'s triangles with this tree's.
    fn pairs_with(&self, o: &Tree) -> Vec<[u32; 2]> {
        if self.nodes.is_empty() || o.nodes.is_empty() || self.nodes[0].lo.cmpgt(o.nodes[0].hi).any() || self.nodes[0].hi.cmplt(o.nodes[0].lo).any() {
            return Vec::new();
        }
        parallel(o.inside.len(), 1024, |i, stack, out| self.near(&o.inside[i], o.boxes[i], 0, stack, |j| out.push([i as u32, j])))
    }
}
/// `f` for 0..n on all cores; the results in no fixed order.
fn parallel<T: Send>(n: usize, step: usize, f: impl Fn(usize, &mut Vec<usize>, &mut Vec<T>) + Sync) -> Vec<T> {
    let (next, all) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let run = || {
        let (mut stack, mut mine) = (Vec::with_capacity(64), Vec::new());
        loop {
            let a = next.fetch_add(step, Relaxed);
            if a >= n {
                all.lock().unwrap().append(&mut mine);
                return;
            }
            (a..(a + step).min(n)).for_each(|i| f(i, &mut stack, &mut mine));
        }
    };
    if n <= step {
        run();
    } else {
        std::thread::scope(|s| (0..std::thread::available_parallelism().map_or(8, |x| x.get()).min(n.div_ceil(step))).for_each(|_| drop(s.spawn(run))));
    }
    all.into_inner().unwrap()
}

pub struct Marks {
    /// per triangle: its rim's class (bits 12-14) and whether it is marked (bit 15)
    pub slot: Vec<u16>,
    /// per triangle: where its cells begin in `bits` << 3 | k; 0: all of it
    pub cells: Vec<u32>,
    pub bits: Vec<u32>,
    /// per triangle: another object's faces in the same plane cover all of it, so no ray needs it
    pub gone: Vec<bool>,
    pub pairs: usize,
    pub marked: usize,
}

/// `tris`: world-space triangles, always in the same order. `of`: per triangle its object, and the group (from 1) inside which a covered face
/// may be left out (`cut`): solid faces that the same kinds of ray meet; 0: never.
/// Behind the triangles' own, `slot` and `cells` go on with the movers', one mover after the other. `together`: the (mover, place) pairs that
/// are ever in the picture at the same time.
pub fn marks(tris: &[[Vec3; 3]], of: &[(u32, u32)], cut: bool, movers: &[Mover], together: &[[(usize, usize); 2]]) -> Marks {
    let n = tris.len();
    let clock = std::time::Instant::now();
    let lap = |what: &str| if std::env::var("REEVEE_TIE_TIME").is_ok() { eprintln!("  tie: {what} after {:.0} ms", clock.elapsed().as_secs_f64() * 1e3) };
    let rims: Vec<u16> = tris.iter().map(rim).collect();
    let still = Tree::new(tris, &rims);
    lap("tree");
    let pairs = still.pairs();
    // Every pair is charged to its smaller triangle, and there only to the places near the other one (cells of a grid over
    // the triangle): a wall that a brick touches is still clear beside the brick.
    lap("pairs");
    let area = |i: u32| {
        let t = &tris[i as usize];
        (t[1] - t[0]).cross(t[2] - t[0]).length_squared()
    };
    if std::env::var("REEVEE_TIE_LIST").is_ok() {
        let mut l: std::collections::BTreeMap<(u32, u32), f64> = Default::default();
        for &[i, j] in &pairs {
            let (i, j) = (i.min(j) as usize, i.max(j) as usize);
            if of[i].0 != of[j].0 && same_way(&tris[i], &tris[j]) {
                let (t, b) = (tris[i].map(|v| v.as_dvec3()), tris[j].map(|v| v.as_dvec3()));
                *l.entry((of[i].0, of[j].0)).or_default() += clip(&t, &b, (t[1] - t[0]).cross(t[2] - t[0]).normalize()) / 2.0;
            }
        }
        let mut l: Vec<_> = l.into_iter().collect();
        l.sort_by(|a, b| b.1.total_cmp(&a.1));
        l.iter().take(12).for_each(|((a, b), m)| eprintln!("  same place, same way: {m:.3} m2, objects #{a} and #{b}"));
    }
    let gone = if cut { covered(tris, of, &pairs, &area) } else { vec![false; n] };
    lap("covered");
    let charged: Vec<[u32; 2]> = pairs.iter().filter(|p| !gone[p[0] as usize] && !gone[p[1] as usize]).map(|&[i, j]| {
        // (two faces in one plane that look the same way: the later object's gives way, as in the raster, whose first one drawn stays;
        // otherwise a sunlit floor could be one thing for the camera and another for the light on the walls)
        if of[i as usize].0 != of[j as usize].0 && same_way(&tris[i as usize], &tris[j as usize]) {
            return [i.max(j), i.min(j)];
        }
        let (a, b) = (area(i), area(j));
        if a < b || (a == b && i > j) { [i, j] } else { [j, i] }
    }).collect();
    lap("runs");
    let mut out = Marks { slot: rims.iter().map(|&r| r << 12).collect(), cells: vec![0; n], bits: vec![0], gone, pairs: pairs.len(), marked: 0 };
    out.marked = out.charge(tris, charged, &|j| still.inside[j as usize]);
    lap("cells");
    // The moving objects. Their pairs with what stands still are charged to them, whatever the size, and so are their pairs with each
    // other; over all their places in the shot, so the marks never change.
    if !movers.is_empty() {
        let mut base = Vec::new();
        for m in movers {
            base.push(out.slot.len());
            // (one mesh of one object in all its places: the widest rim it needs in any of them)
            let nt = m.poses[0].len();
            let rims: Vec<u16> = (0..nt).map(|t| m.poses.iter().map(|p| rim(&p[t])).min().unwrap()).collect();
            out.slot.extend(rims.iter().map(|r| r << 12));
            out.cells.resize(out.slot.len(), 0);
        }
        let slot = out.slot.clone();
        // every place of every mover, on all cores
        let list: Vec<(usize, usize)> = movers.iter().enumerate().flat_map(|(mi, m)| (0..m.poses.len()).map(move |pi| (mi, pi))).collect();
        let mut made = parallel(list.len(), 1, |x, _, out| {
            let (mi, pi) = list[x];
            let p = &movers[mi].poses[pi];
            let rims: Vec<u16> = (0..p.len()).map(|t| slot[base[mi] + t] >> 12).collect();
            out.push(((mi, pi), Tree::new(p, &rims)));
        });
        made.sort_unstable_by_key(|x| x.0);
        let mut trees: Vec<Vec<Tree>> = movers.iter().map(|_| Vec::new()).collect();
        made.into_iter().for_each(|((mi, _), t)| trees[mi].push(t));
        // (the moving triangle's slot, its place, the other one's inside)
        let gone = &out.gone;
        let mut hits: Vec<(u32, u32, [DVec3; 3])> = parallel(list.len(), 1, |x, _, hits| {
            let (mi, pi) = list[x];
            let tr = &trees[mi][pi];
            hits.extend(still.pairs_with(tr).into_iter().filter(|x| !gone[x[1] as usize]).map(|[i, j]| ((base[mi] + i as usize) as u32, pi as u32, still.inside[j as usize])));
            if pi == 0 || !movers[mi].rigid {
                // (the higher of the two carries the mark)
                hits.extend(tr.pairs().into_iter().map(|[i, j]| ((base[mi] + i.max(j) as usize) as u32, pi as u32, tr.inside[i.min(j) as usize])));
            }
        });
        hits.extend(parallel(together.len(), 16, |x, _, hits| {
            let [(a, pa), (b, pb)] = together[x];
            let (ta, tb) = (&trees[a][pa], &trees[b][pb]);
            hits.extend(ta.pairs_with(tb).into_iter().map(|[i, j]| ((base[b] + i as usize) as u32, pb as u32, ta.inside[j as usize])));
        }));
        hits.sort_unstable_by_key(|x| (x.0, x.1));
        lap("movers' pairs");
        if std::env::var("REEVEE_TIE_LIST").is_ok() {
            let mut l: std::collections::BTreeMap<(usize, u32), f64> = Default::default();
            for (mi, m) in movers.iter().enumerate() {
                for [i, j] in still.pairs_with(&trees[mi][m.poses.len() / 2]) {
                    let (x, y) = (&m.poses[m.poses.len() / 2][i as usize], &tris[j as usize]);
                    if same_way(x, y) {
                        let (t, b) = (x.map(|v| v.as_dvec3()), y.map(|v| v.as_dvec3()));
                        *l.entry((mi, of[j as usize].0)).or_default() += clip(&t, &b, (t[1] - t[0]).cross(t[2] - t[0]).normalize()) / 2.0;
                    }
                }
            }
            l.iter().filter(|x| *x.1 > 1e-3).for_each(|((a, b), m)| eprintln!("  same place, same way: {m:.3} m2, mover {a} and object #{b}"));
        }
        let mover_of = |i: u32| base.partition_point(|&b| b <= i as usize) - 1;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for p in 0..hits.len() {
            if p == 0 || hits[p].0 != hits[p - 1].0 { runs.push((p, p + 1)) } else { runs.last_mut().unwrap().1 = p + 1 }
        }
        let mut done = parallel(runs.len(), 64, |r, _, res| {
            let i = hits[runs[r].0].0;
            let m = mover_of(i);
            let t = i as usize - base[m];
            let k = fineness(&movers[m].poses[0][t]);
            let mut bits = vec![0u32; ((1usize << (2 * k)) + 31) / 32];
            if k > 0 {
                for h in &hits[runs[r].0..runs[r].1] {
                    cells(&movers[m].poses[h.1 as usize][t].map(|v| v.as_dvec3()), &h.2, k, &mut bits);
                }
            }
            res.push((i, k, bits));
        });
        done.sort_unstable_by_key(|x| x.0);
        done.into_iter().for_each(|(i, k, bits)| out.mark(i, k, bits));
        lap("movers' cells");
    }
    out
}

/// An object that moves, with one mesh: that mesh's triangles in the world, in every place it has in the shot.
pub struct Mover {
    pub poses: Vec<Vec<[Vec3; 3]>>,
    /// only turned and shifted (its own faces keep their places to each other)
    pub rigid: bool,
}

/// How fine a triangle's cells are: 4^k of them, k 1..=5, or none (all of it is marked).
fn fineness(t: &[Vec3; 3]) -> u32 {
    let longest = (t[1] - t[0]).length().max((t[2] - t[1]).length()).max((t[0] - t[2]).length()) as f64;
    ((longest / CELL).log2().ceil().max(0.0) as u32).min(5)
}

impl Marks {
    fn mark(&mut self, i: u32, k: u32, bits: Vec<u32>) {
        self.slot[i as usize] |= 0x8000;
        if k > 0 {
            self.cells[i as usize] = (self.bits.len() as u32) << 3 | k;
            self.bits.extend(bits);
        }
    }
    /// Pairs (triangle that is marked, the other one); returns how many are marked.
    fn charge(&mut self, tris: &[[Vec3; 3]], mut charged: Vec<[u32; 2]>, other: &(dyn Fn(u32) -> [DVec3; 3] + Sync)) -> usize {
        charged.sort_unstable();
        let mut runs: Vec<(u32, usize, usize)> = Vec::new(); // triangle, its pairs from, to
        for (p, x) in charged.iter().enumerate() {
            match runs.last_mut() {
                Some(r) if r.0 == x[0] => r.2 = p + 1,
                _ => runs.push((x[0], p, p + 1)),
            }
        }
        let mut done = parallel(runs.len(), 256, |r, _, out| {
            let (i, from, to) = runs[r];
            let k = fineness(&tris[i as usize]);
            let mut bits = vec![0u32; ((1usize << (2 * k)) + 31) / 32];
            if k > 0 {
                let t = tris[i as usize].map(|v| v.as_dvec3());
                charged[from..to].iter().for_each(|c| cells(&t, &other(c[1]), k, &mut bits));
            }
            out.push((i, k, bits));
        });
        done.sort_unstable_by_key(|x| x.0);
        let n = done.len();
        done.into_iter().for_each(|(i, k, bits)| self.mark(i, k, bits));
        n
    }
}

fn same_way(a: &[Vec3; 3], b: &[Vec3; 3]) -> bool {
    let n = |t: &[Vec3; 3]| (t[1] - t[0]).cross(t[2] - t[0]).as_dvec3().normalize_or_zero();
    n(a).dot(n(b)) > 0.9999
}

/// Faces that lie in one plane with another object's and are covered by them all over: the underside of a brick on the slab. A ray that
/// meets one meets the other at the same distance, so one is enough. From the smallest up; what covers a face stays.
fn covered(tris: &[[Vec3; 3]], of: &[(u32, u32)], pairs: &[[u32; 2]], area: &dyn Fn(u32) -> f32) -> Vec<bool> {
    let mut near: Vec<[u32; 2]> = pairs.iter().flat_map(|&[i, j]| [[i, j], [j, i]]).filter(|&[i, j]| {
        let (a, b) = (of[i as usize], of[j as usize]);
        a.0 != b.0 && a.1 != 0 && a.1 == b.1
    }).collect();
    near.sort_unstable_by_key(|&[i, j]| (i, of[j as usize].0, j));
    let mut runs: Vec<(f32, u32, usize, usize)> = Vec::new();
    for (p, x) in near.iter().enumerate() {
        match runs.last_mut() {
            Some(r) if r.1 == x[0] => r.3 = p + 1,
            _ => runs.push((area(x[0]), x[0], p, p + 1)),
        }
    }
    runs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let (mut gone, mut keep) = (vec![false; tris.len()], vec![false; tris.len()]);
    for (_, i, from, to) in runs {
        if keep[i as usize] {
            continue;
        }
        let t = tris[i as usize].map(|v| v.as_dvec3());
        let n = (t[1] - t[0]).cross(t[2] - t[0]);
        let full = n.length();
        if full < 1e-12 {
            continue;
        }
        let n = n / full;
        let e = hair(t.iter().map(|v| v.abs().max_element()).fold(0.0, f64::max));
        let round = (t[1] - t[0]).length() + (t[2] - t[1]).length() + (t[0] - t[2]).length();
        // the faces of one object on one side do not overlap each other: their shares of `t` add up
        let mut p = from;
        while p < to {
            let obj = of[near[p][1] as usize].0;
            let mut q = p;
            let mut sum = [0f64; 2];
            let mut by: [Vec<u32>; 2] = [vec![], vec![]];
            while q < to && of[near[q][1] as usize].0 == obj {
                let j = near[q][1];
                q += 1;
                let b = tris[j as usize].map(|v| v.as_dvec3());
                // (a later object's face that looks the same way does not take the place of this one: see `same_way`)
                if gone[j as usize] || (obj > of[i as usize].0 && same_way(&tris[i as usize], &tris[j as usize])) || b.iter().any(|v| (*v - t[0]).dot(n).abs() > e) {
                    continue;
                }
                let side = ((b[1] - b[0]).cross(b[2] - b[0]).dot(n) > 0.0) as usize;
                sum[side] += clip(&t, &b, n);
                by[side].push(j);
            }
            p = q;
            // (twice the area, as `full`; a rim of a hair may be missing)
            if let Some(s) = (0..2).find(|&s| sum[s] >= full - 2.0 * e * round && sum[s] <= full * 1.001) {
                gone[i as usize] = true;
                for &j in &by[s] {
                    keep[j as usize] = true;
                }
                break;
            }
        }
    }
    gone
}

/// Twice the area of `t` that `b`, in the same plane (normal n), covers.
fn clip(t: &[DVec3; 3], b: &[DVec3; 3], n: DVec3) -> f64 {
    let turn = (b[1] - b[0]).cross(b[2] - b[0]).dot(n).signum();
    let mut poly = t.to_vec();
    for k in 0..3 {
        let (p, q) = (b[k], b[(k + 1) % 3]);
        let inward = n.cross(q - p) * turn;
        let d = |v: DVec3| (v - p).dot(inward);
        let mut out = Vec::with_capacity(8);
        for m in 0..poly.len() {
            let (u, v) = (poly[m], poly[(m + 1) % poly.len()]);
            let (du, dv) = (d(u), d(v));
            if du >= 0.0 {
                out.push(u);
            }
            if (du >= 0.0) != (dv >= 0.0) {
                out.push(u + (v - u) * (du / (du - dv)));
            }
        }
        poly = out;
        if poly.len() < 3 {
            return 0.0;
        }
    }
    (1..poly.len() - 1).map(|m| (poly[m] - poly[0]).cross(poly[m + 1] - poly[0]).dot(n)).sum::<f64>().abs()
}

/// The wished size of a cell, in metres.
const CELL: f64 = 0.1;

/// Sets the cells (u, v: the barycentric coordinates of corners 1 and 2) of `t` that come closer than a hair to `b`.
fn cells(t: &[DVec3; 3], b: &[DVec3; 3], k: u32, bits: &mut [u32]) {
    let e = hair(t.iter().chain(b).map(|v| v.abs().max_element()).fold(0.0, f64::max));
    let (o, eu, ev) = (t[0], t[1] - t[0], t[2] - t[0]);
    let b = b.map(|v| v - o);
    let eb = [b[1] - b[0], b[2] - b[1], b[0] - b[2]];
    let (na, nb) = (eu.cross(ev), eb[0].cross(eb[1]));
    let all = [na, nb, na.cross(eu), na.cross(ev), nb.cross(eb[0]), nb.cross(eb[1]), nb.cross(eb[2]), eu.cross(eb[0]), eu.cross(eb[1]), eu.cross(eb[2]), ev.cross(eb[0]), ev.cross(eb[1]), ev.cross(eb[2])];
    // per axis: the other triangle's interval with the hair, and how far one step of u and v goes
    let mut ax = [(0f64, 0f64, 0f64, 0f64); 13];
    let mut n = 0;
    for a in all {
        let l = a.length();
        if l < 1e-18 {
            continue;
        }
        let a = a / l;
        let p = b.map(|v| v.dot(a));
        ax[n] = (p[0].min(p[1]).min(p[2]) - e, p[0].max(p[1]).max(p[2]) + e, eu.dot(a), ev.dot(a));
        n += 1;
    }
    let ax = &ax[..n];
    let mut stack = vec![(0u32, 0u32, 0u32)];
    while let Some((x, y, l)) = stack.pop() {
        let w = 1.0 / (1u32 << l) as f64;
        // (a little wider: the shader's barycentrics are rounded)
        let m = 1e-3 / (1u32 << k) as f64 + 2e-6;
        let (u0, u1, v0, v1) = (x as f64 * w - m, (x + 1) as f64 * w + m, y as f64 * w - m, (y + 1) as f64 * w + m);
        if u0 + v0 > 1.0 || ax.iter().any(|&(lo, hi, pu, pv)| (pu * u0).min(pu * u1) + (pv * v0).min(pv * v1) > hi || (pu * u0).max(pu * u1) + (pv * v0).max(pv * v1) < lo) {
            continue;
        }
        if l == k {
            let c = (y << k | x) as usize;
            bits[c / 32] |= 1 << (c % 32);
            continue;
        }
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            stack.push((x * 2 + dx, y * 2 + dy, l + 1));
        }
    }
}

/// Do two triangles come closer than a hair? (Separating axes; a gap along any axis proves the distance.)
fn touch(a: &[DVec3; 3], b: &[DVec3; 3]) -> bool {
    let e = hair(a.iter().chain(b).map(|v| v.abs().max_element()).fold(0.0, f64::max));
    let o = a[0];
    let a = a.map(|v| v - o);
    let b = b.map(|v| v - o);
    let apart = |ax: DVec3| -> bool {
        let l = ax.length();
        if l < 1e-18 {
            return false;
        }
        let ax = ax / l;
        let (x, y) = (a.map(|v| v.dot(ax)), b.map(|v| v.dot(ax)));
        let (a0, a1) = (x[0].min(x[1]).min(x[2]), x[0].max(x[1]).max(x[2]));
        let (b0, b1) = (y[0].min(y[1]).min(y[2]), y[0].max(y[1]).max(y[2]));
        b0 - a1 > e || a0 - b1 > e
    };
    let ea = [a[1] - a[0], a[2] - a[1], a[0] - a[2]];
    let eb = [b[1] - b[0], b[2] - b[1], b[0] - b[2]];
    let (na, nb) = (ea[0].cross(ea[1]), eb[0].cross(eb[1]));
    // (a triangle without an area is never hit)
    if na.length_squared() < 1e-30 || nb.length_squared() < 1e-30 || apart(na) || apart(nb) {
        return false;
    }
    for k in 0..3 {
        if apart(na.cross(ea[k])) || apart(nb.cross(eb[k])) {
            return false;
        }
    }
    for x in ea {
        for y in eb {
            // (near-parallel edges: the axis is noise, but any axis with a gap is a proof)
            if apart(x.cross(y)) {
                return false;
            }
        }
    }
    true
}
