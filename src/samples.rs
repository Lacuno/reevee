//! The samples of a pixel: the pixel filter, the shutter, the sun's disc, and which four of the 16 stand for all.
use crate::types::*;

pub(crate) fn perm(n: usize, seed: u64) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    let mut s = seed;
    for i in (1..n).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((s >> 33) as usize) % (i + 1);
        v.swap(i, j);
    }
    v
}
pub(crate) fn radical_inverse(mut b: u32) -> f32 {
    b = b.reverse_bits();
    b as f32 * 2.328_306_4e-10
}

/// Inverse CDF of a 1D Blackman-Harris window of the given width (Blender's pixel filter, filter_size 1.5 px).
pub(crate) fn bh_invcdf(width: f32) -> impl Fn(f32) -> f32 {
    let n = 1024;
    let mut cdf = vec![0f64; n + 1];
    for i in 0..n {
        let x = (i as f64 + 0.5) / n as f64;
        let t = 2.0 * std::f64::consts::PI * x;
        let w = 0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos();
        cdf[i + 1] = cdf[i] + w.max(0.0);
    }
    let tot = cdf[n];
    for c in cdf.iter_mut() {
        *c /= tot;
    }
    move |u: f32| {
        let u = u as f64;
        let i = cdf.partition_point(|&c| c < u).clamp(1, n);
        let (a, b) = (cdf[i - 1], cdf[i]);
        let f = if b > a { (u - a) / (b - a) } else { 0.5 };
        let x = ((i - 1) as f64 + f) / n as f64;
        ((x - 0.5) * width as f64) as f32
    }
}

pub(crate) fn concentric(u: f32, v: f32) -> (f32, f32) {
    let (a, b) = (2.0 * u - 1.0, 2.0 * v - 1.0);
    if a == 0.0 && b == 0.0 {
        return (0.0, 0.0);
    }
    let (r, phi) = if a.abs() > b.abs() { (a, std::f32::consts::FRAC_PI_4 * (b / a)) } else { (b, std::f32::consts::FRAC_PI_2 - std::f32::consts::FRAC_PI_4 * (a / b)) };
    (r * phi.cos(), r * phi.sin())
}

/// The four samples of the quick pass: those of the 16 whose places in the pixel (and in the shutter's time) have the mean and the
/// spread of all 16. One choice for every pixel and, the pattern being fixed, for every frame.
pub(crate) fn quick_samples(sps: &[SampleP], rim: [[f32; 4]; 16]) -> QuickP {
    let n = sps.len();
    let stat = |ix: &[usize]| -> [f32; 5] {
        let m = |f: &dyn Fn(&SampleP) -> f32| ix.iter().map(|&i| f(&sps[i])).sum::<f32>() / ix.len() as f32;
        [m(&|p| p.jit[0]), m(&|p| p.jit[1]), m(&|p| p.jit[0] * p.jit[0]), m(&|p| p.jit[1] * p.jit[1]), m(&|p| p.jit[0] * p.jit[1])]
    };
    let all = stat(&(0..n).collect::<Vec<_>>());
    let mut best = (f32::MAX, [0usize; 4]);
    for a in 0..n {
        for b in a + 1..n {
            for c in b + 1..n {
                for d in c + 1..n {
                    let s = stat(&[a, b, c, d]);
                    let e: f32 = s.iter().zip(&all).enumerate().map(|(i, (x, y))| (x - y).powi(2) * if i < 2 { 4.0 } else { 1.0 }).sum();
                    if e < best.0 {
                        best = (e, [a, b, c, d]);
                    }
                }
            }
        }
    }
    let u = std::array::from_fn(|k| [(k as f32 + 0.5) / 4.0, radical_inverse(k as u32) + 0.125, 0.0, 0.0]);
    QuickP { si: best.1.map(|x| x as u32), u, rim }
}
