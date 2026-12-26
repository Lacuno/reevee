//! Loops over millions of points on all cores: pick those that pass a test, copy a buffer, compare two, and the checksum of a finished light that the log prints.
//! They run whenever the light is planned or changed. In: buffers that the chip and the CPU share. Out: the same result however many threads take part.
use super::*;

/// The points two anchors disagree on: buried in one of them, or a channel apart by more than a twelfth (and by `floor`).
/// With a group of lamps their light, kept apart, counts too, at its greatest strength (`lamps`): else what only a lamp lights would be mixed across a shadow's edge.
pub(crate) fn far_apart(a: &Buf, b: &Buf, lamps: Option<(&Buf, &Buf)>, n: usize, floor: f32, rel: f32) -> Vec<u32> {
    if let Some((la, lb)) = lamps {
        let [a, b, la, lb]: [&[[u16; 4]]; 4] = [a, b, la, lb].map(|x| Gpu::read(x, n));
        let sum = |x: &[u16; 4], l: &[u16; 4]| { let (x, l) = (half_rgb(x), half_rgb(l)); [x[0] + l[0], x[1] + l[1], x[2] + l[2]] };
        return par_pick(n, &|i| (a[i] != b[i] || la[i] != lb[i]) && (a[i][3] != b[i][3] || { let (x, y) = (sum(&a[i], &la[i]), sum(&b[i], &lb[i])); (0..3).any(|c| (x[c] - y[c]).abs() > rel * x[c].min(y[c]) + floor) }));
    }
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
