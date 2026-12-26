//! `fill_from`: points that no picture reads get no rays; they take over the light of a needed point near by, so nothing dark bleeds into what is seen.
//! Runs after every pass of the light, for the objects that changed since the last time. In: which points are needed. Out: for each point the one it copies.
use super::*;

/// What `fill_from` needs to know of the meshes: positions, normals, corners, and each instance's mesh.
pub(crate) struct Faces<'a> { pub(crate) pos: &'a [[f32; 3]], pub(crate) nrm: &'a [[f32; 3]], pub(crate) idx: &'a [u32], pub(crate) gm: &'a [GMesh], pub(crate) mesh: &'a [usize] }

type Good = (u32, Vec3, Vec3);
type Known = (u32, u32, Vec3, Vec3); // place on the curve, point, middle of its face, where that looks
type Lists = (Pages<(u32, u32)>, Pages<Good>);

/// A list with room for `cap` entries, in pages of its own from the system: a page takes memory once it is written, and dropping the list gives all of them back at once.
/// (Vec's freed pages stayed with the allocator: 450 MB in a scene with many points, just before the pictures need the most.) Lists under 256 KB come from the allocator.
struct Pages<T: Copy> { at: *mut T, n: usize, cap: usize }
unsafe impl<T: Copy + Send> Send for Pages<T> {}
unsafe impl<T: Copy + Sync> Sync for Pages<T> {}
unsafe extern "C" {
    fn mmap(at: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(at: *mut u8, len: usize) -> i32;
}
impl<T: Copy> Pages<T> {
    fn new(cap: usize) -> Self {
        if cap == 0 { return Pages { at: std::ptr::NonNull::dangling().as_ptr(), n: 0, cap }; }
        if let Some(l) = Self::small(cap) {
            let at = unsafe { std::alloc::alloc(l) }; // SAFETY: not of size 0
            if at.is_null() { std::alloc::handle_alloc_error(l) }
            return Pages { at: at.cast(), n: 0, cap };
        }
        // SAFETY: a new private mapping without a file (read and write: 3; MAP_PRIVATE | MAP_ANON: 0x1002), aligned to a page
        let at = unsafe { mmap(std::ptr::null_mut(), cap * size_of::<T>(), 3, 0x1002, -1, 0) };
        assert!(at as isize != -1, "no memory for {cap} entries");
        Pages { at: at.cast(), n: 0, cap }
    }
    fn clear(&mut self) { self.n = 0; }
    fn small(cap: usize) -> Option<std::alloc::Layout> { std::alloc::Layout::array::<T>(cap).ok().filter(|l| l.size() < 1 << 18) }
    fn push(&mut self, x: T) {
        assert!(self.n < self.cap);
        // SAFETY: inside the mapping, as just tested
        unsafe { self.at.add(self.n).write(x) };
        self.n += 1;
    }
}
impl<T: Copy> std::ops::Deref for Pages<T> {
    type Target = [T];
    fn deref(&self) -> &[T] { unsafe { std::slice::from_raw_parts(self.at, self.n) } } // SAFETY: the first n are written
}
impl<T: Copy> std::ops::DerefMut for Pages<T> {
    fn deref_mut(&mut self) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(self.at, self.n) } } // SAFETY: as above
}
impl<T: Copy> Drop for Pages<T> {
    fn drop(&mut self) {
        if self.cap == 0 { return; }
        // SAFETY: exactly what `new` took, the same way
        match Self::small(self.cap) {
            Some(l) => unsafe { std::alloc::dealloc(self.at.cast(), l) },
            None => unsafe { munmap(self.at.cast(), self.cap * size_of::<T>()); },
        }
    }
}

/// For every point whose light is not needed up to this pass another one of its object whose light is, MAX for those that are needed and where the object has none.
/// One of the same face (a triangle and a side) if there is any, the closest in the grid; else of the closest face that looks the same way. Before, it was the last such
/// point before it in the object's list, which may lie on a face round the corner: beside small glowing things thin bright lines crossed faces that were dark.
/// For the objects `which` alone (nothing outside an object matters to it), written to `out`, a list of all points; large objects are cut into pieces, so that all cores have work.
/// (`which` in rising order)
pub(crate) fn fill_from(l: &CacheLayout, need: &[u8], pass: usize, pts: &[[u32; 4]], fc: &Faces, old: bool, which: &[usize], out: &mut [u32]) {
    let mut from: Vec<(usize, &mut [u32])> = Vec::with_capacity(which.len()); // object, its part of the list
    let (mut rest, mut at) = (out, 0);
    for &k in which {
        let a = l.inst_base[k] as usize;
        let (own, r) = rest.split_at_mut(a - at).1.split_at_mut(l.caps[k] as usize);
        at = a + own.len();
        from.push((k, own));
        rest = r;
    }
    if old { // (REEVEE_OLD_FILL=1: the older way, to compare)
        for (k, own) in from.iter_mut() {
            let a = l.inst_base[*k] as usize;
            let r = a..a + own.len();
            own.fill(u32::MAX);
            let Some(mut last) = r.clone().find(|&i| need[i] as usize > pass) else { continue };
            for i in r { if need[i] as usize > pass { last = i } else { own[i - a] = last as u32 } }
        }
        return;
    }
    let is = |i: usize| need[i] as usize > pass;
    // where a point's face is and where it looks, in the object
    let place = |k: usize, i: usize| -> (Vec3, Vec3) {
        let m = &fc.gm[fc.mesh[k]];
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
    // object k's points from a on: what takes from its own face is written to `own`; faces without a needed point go to `lone`, of the others the middle one of theirs to `good`
    let scan = |k: usize, a: usize, own: &mut [u32], lone: &mut dyn FnMut((u32, u32)), good: &mut dyn FnMut(Good)| {
        own.fill(u32::MAX);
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
                lone((i as u32, e as u32));
            } else {
                let (x, n) = place(k, i);
                good((have[have.len() / 2] as u32, x, n));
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
    };
    // the faces with nothing of their own: the object's others by where they look, along a curve that keeps near things together
    let key = |lo: Vec3, size: Vec3, p: Vec3| -> u32 {
        let q = ((p - lo) / size).clamp(Vec3::ZERO, Vec3::ONE) * 1023.0;
        let spread = |v: f32| (0..10).fold(0u32, |a, b| a | ((v as u32 >> b) & 1) << (3 * b));
        spread(q.x) | spread(q.y) << 1 | spread(q.z) << 2
    };
    let take = |k: usize, a: usize, own: &mut [u32], lone: &[(u32, u32)], lo: Vec3, size: Vec3, by: [&[Known]; 6]| for &(s, e) in lone {
        let (s, e) = (s as usize, e as usize);
        let (x, n) = place(k, s);
        let (c, w) = (key(lo, size, x), way(n));
        let closest = |ways: &[usize]| ways.iter().flat_map(|&w| { let v = by[w]; let c = v.partition_point(|g| g.0 < c); v[c.saturating_sub(16)..(c + 16).min(v.len())].iter() })
            .map(|g| (g.2.distance_squared(x) * (1.0 + 8.0 * (1.0 - g.3.dot(n)).max(0.0)), g.1)).min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))).map(|g| g.1);
        let t = closest(&[w]).or_else(|| closest(&[0, 1, 2, 3, 4, 5].into_iter().filter(|&q| q != w ^ 1).collect::<Vec<_>>())).or_else(|| closest(&[w ^ 1])).unwrap();
        own[s - a..e - a].iter_mut().for_each(|x| *x = t);
    };
    const PIECE: usize = 1 << 16;
    let (large, mut small): (Vec<_>, Vec<_>) = from.into_iter().partition(|x| x.1.len() > 8 * PIECE);
    // most objects: each on one core, whose lists serve them all, the largest first. (In pieces the terrace's 209 middling ones took twice as long: each piecewise one is sorted by a single core
    // while the others wait)
    small.sort_by_key(|x| std::cmp::Reverse(x.1.len()));
    let most = small.first().map_or(0, |x| x.1.len());
    let next = std::sync::Mutex::new(small.into_iter());
    std::thread::scope(|sc| for _ in 0..12 { sc.spawn(|| {
        let (mut lone, mut good): Lists = (Pages::new(most), Pages::new(most));
        let mut by: [Pages<Known>; 6] = std::array::from_fn(|_| Pages::new(most));
        loop {
            let Some((k, own)) = next.lock().unwrap().next() else { break };
            let a = l.inst_base[k] as usize;
            if !(a..a + own.len()).any(is) { own.fill(u32::MAX); continue; }
            lone.clear();
            good.clear();
            scan(k, a, own, &mut |x| lone.push(x), &mut |x| good.push(x));
            if lone.is_empty() || good.is_empty() { continue; }
            let (lo, size) = span(good.iter());
            by.iter_mut().for_each(|v| v.clear());
            good.iter().for_each(|g| by[way(g.2)].push((key(lo, size, g.1), g.0, g.1, g.2)));
            by.iter_mut().for_each(|v| v.sort_unstable_by_key(|x| (x.0, x.1)));
            take(k, a, own, &lone, lo, size, by.each_ref().map(|v| &v[..]));
        }
    }); });
    // large ones: in pieces, so that all cores have work; about a million points at a time, as the lists are larger than the points
    let mut large = large.into_iter().peekable();
    while large.peek().is_some() {
        let mut some: Vec<(usize, &mut [u32])> = Vec::new();
        while some.iter().map(|x| x.1.len()).sum::<usize>() < 1 << 20 { let Some(x) = large.next() else { break }; some.push(x); }
        let objs: Vec<usize> = some.iter().map(|x| x.0).collect();
        // each piece begins where a face begins
        let mut parts: Vec<(usize, usize, &mut [u32])> = Vec::new(); // (which of `some`, first point, its part of the list)
        for (w, (k, own)) in some.into_iter().enumerate() {
            let (mut rest, mut at) = (own, l.inst_base[k] as usize);
            while !rest.is_empty() {
                let mut n = PIECE.min(rest.len());
                while n < rest.len() && { let (p, q) = (pts[at + n - 1], pts[at + n]); p[0] != u32::MAX && q[0] != u32::MAX && p[1] == q[1] && (p[2] ^ q[2]) & 0x4000_0000 == 0 } { n += 1; }
                let (own, r) = rest.split_at_mut(n);
                parts.push((w, at, own));
                (rest, at) = (r, at + n);
            }
        }
        let found: Vec<std::sync::Mutex<Lists>> = parts.iter().map(|p| std::sync::Mutex::new((Pages::new(p.2.len()), Pages::new(p.2.len())))).collect();
        let next = std::sync::Mutex::new(parts.iter_mut().zip(&found));
        std::thread::scope(|sc| for _ in 0..12.min(found.len()) { sc.spawn(|| loop {
            let Some(((w, a, own), found)) = next.lock().unwrap().next() else { break };
            let (lone, good) = &mut *found.lock().unwrap();
            scan(objs[*w], *a, own, &mut |x| lone.push(x), &mut |x| good.push(x));
        }); });
        drop(next);
        let found: Vec<Lists> = found.into_iter().map(|x| x.into_inner().unwrap()).collect();
        struct Near { lo: Vec3, size: Vec3, by: [Pages<Known>; 6] }
        let near: Vec<std::sync::OnceLock<Option<Near>>> = objs.iter().map(|_| Default::default()).collect();
        let mine: Vec<std::ops::Range<usize>> = (0..objs.len()).map(|w| parts.partition_point(|p| p.0 < w)..parts.partition_point(|p| p.0 <= w)).collect();
        let next = std::sync::Mutex::new(parts.iter_mut().zip(&found).filter(|x| !x.1.0.is_empty()));
        std::thread::scope(|sc| for _ in 0..12.min(found.len()) { sc.spawn(|| loop {
            let Some(((w, a, own), (lone, _))) = next.lock().unwrap().next() else { break };
            let Some(near) = near[*w].get_or_init(|| {
                let good = || found[mine[*w].clone()].iter().flat_map(|f| f.1.iter());
                good().next()?;
                let (lo, size) = span(good());
                let mut many = [0; 6];
                good().for_each(|g| many[way(g.2)] += 1);
                let mut by = many.map(Pages::new);
                good().for_each(|g| by[way(g.2)].push((key(lo, size, g.1), g.0, g.1, g.2)));
                by.iter_mut().for_each(|v| v.sort_unstable_by_key(|x| (x.0, x.1)));
                Some(Near { lo, size, by })
            }) else { continue };
            take(objs[*w], *a, own, lone, near.lo, near.size, near.by.each_ref().map(|v| &v[..]));
        }); });
    }
}

/// The box round these places: its low corner and its size.
fn span<'a>(good: impl Iterator<Item = &'a Good>) -> (Vec3, Vec3) {
    let (lo, hi) = good.fold((Vec3::MAX, Vec3::MIN), |(l, h), g| (l.min(g.1), h.max(g.1)));
    (lo, (hi - lo).max(Vec3::splat(1e-6)))
}
