//! Matrices, places and the camera's axes.
use crate::scene::{CameraDesc, M4};
use glam::{Mat3, Quat, Vec3};

pub(crate) fn row(m: &M4, r: usize) -> [f32; 4] {
    [m[r * 4], m[r * 4 + 1], m[r * 4 + 2], m[r * 4 + 3]]
}

pub(crate) fn mat3_of(m: &M4) -> Mat3 {
    // glam is column-major: columns are (m[0][c], m[1][c], m[2][c])
    Mat3::from_cols(Vec3::new(m[0], m[4], m[8]), Vec3::new(m[1], m[5], m[9]), Vec3::new(m[2], m[6], m[10]))
}

pub(crate) fn xf_point(m: &M4, p: Vec3) -> Vec3 {
    mat3_of(m) * p + Vec3::new(m[3], m[7], m[11])
}

/// What a camera looks at: its place, its axes and the window it looks through. this is the ONLY place that makes a window of a camera's lens, sensor and shift; whoever asks what
/// a camera sees, or where a place lies in its picture, asks here (the shaders' side of it is `PlaceCam` in shaders/40_points.metal). Before, each user worked the window out by itself,
/// and three of them forgot the shift: what lay only in the shifted picture got no light.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Window {
    eye: Vec3,
    turn: Quat,
    /// right, up, and the way it looks (unit vectors; a mirrored camera's `right` is turned round, see `mirrored`)
    x: Vec3,
    y: Vec3,
    z: Vec3,
    /// the picture's whole width and height at distance 1
    ext: (f32, f32),
    /// how far the picture's middle lies from the axis at distance 1, along x and y (a shifted lens)
    shift: (f32, f32),
    /// the picture's width and height in pixels
    px: (f32, f32),
}
impl Window {
    // (to be read only. The fields are private, so nobody can take a window and leave its shift out: that does not compile)
    pub(crate) fn eye(&self) -> Vec3 { self.eye }
    pub(crate) fn turn(&self) -> Quat { self.turn }
    pub(crate) fn ext(&self) -> (f32, f32) { self.ext }
    pub(crate) fn shift(&self) -> (f32, f32) { self.shift }

    /// As Blender fits the lens: AUTO takes the sensor's WIDTH along the picture's longer side (an upright picture took its height, 24 mm, and came out 1.5 x too close); the
    /// sensor's height counts only for VERTICAL. The shift counts in the side the lens is fitted to, along both axes.
    pub(crate) fn of(c: &CameraDesc, w: u32, h: u32) -> Window {
        let (up, mm) = match c.sensor_fit.to_ascii_uppercase().as_str() {
            "VERTICAL" => (true, c.sensor_height_mm.unwrap_or(c.sensor_width_mm)),
            "HORIZONTAL" => (false, c.sensor_width_mm),
            _ => (h > w, c.sensor_width_mm),
        };
        let e = mm / c.lens_mm;
        let ext = if up { (e * w as f32 / h as f32, e) } else { (e, e * h as f32 / w as f32) };
        let (eye, turn) = cam_basis(c);
        Window { eye, turn, x: turn * Vec3::X, y: turn * Vec3::Y, z: turn * -Vec3::Z, ext, shift: (if mirrored(c) { -c.shift_x } else { c.shift_x } * e, c.shift_y * e), px: (w as f32, h as f32) }
    }

    /// Half the picture's width and height at distance 1. (The height by way of the width, in this order: the same to the last bit as before, so that a picture without a shift is too. The
    /// upright ones had a few hundred other pixels when it was half of `ext.1`)
    fn half(&self) -> (f32, f32) {
        let tx = 0.5 * self.ext.0;
        (tx, tx * (self.px.1 / self.px.0))
    }

    /// Does a ball round p reach into the picture? (never no where it does)
    pub(crate) fn sees(&self, p: Vec3, r: f32) -> bool {
        let v = p - self.eye;
        let (d, (tx, ty), (sx, sy)) = (v.dot(self.z), self.half(), self.shift);
        d > -r && (v.dot(self.x) - sx * d).abs() < tx * d.max(0.0) + r * (1.0 + sx.abs() + tx) && (v.dot(self.y) - sy * d).abs() < ty * d.max(0.0) + r * (1.0 + sy.abs() + ty)
    }

    /// The same for the shaders (`PlaceCam`). `tall`: at least as high as wide (which cells count as close to a camera was always asked so).
    pub(crate) fn place_cam(&self, tall: bool) -> [[f32; 4]; 5] {
        let ((tx, _), (sx, sy)) = (self.half(), self.shift);
        let ty = if tall { tx * (self.px.1 / self.px.0).max(1.0) } else { tx * self.px.1 / self.px.0 };
        [self.eye.extend(self.px.0 / self.ext.0).into(), self.x.extend(tx).into(), self.y.extend(ty).into(), self.z.extend(0.0).into(), [sx, sy, (1.0 + sx * sx).sqrt(), (1.0 + sy * sy).sqrt()]]
    }

    /// The same for the pictures between two finished ones (`TwCam` in shaders/60_tween_read.metal).
    pub(crate) fn tween_cam(&self) -> [[f32; 4]; 4] {
        [self.eye.extend(self.shift.0).into(), self.x.extend(self.ext.0).into(), self.y.extend(self.ext.1).into(), self.z.extend(self.shift.1).into()]
    }
}

/// Which of the shot's n pictures the light store takes its cameras from: up to `most`, evenly spread over all of tracks.json, so that a picture comes out the same in any run.
fn store_pictures(n: usize, most: usize) -> impl Iterator<Item = usize> {
    let m = n.min(most);
    (0..m).map(move |i| if m > 1 { i * (n - 1) / (m - 1) } else { 0 })
}

/// The windows of those cameras.
pub(crate) fn shot_windows(tracks: &[crate::scene::FrameTrack], most: usize, w: u32, h: u32) -> Vec<Window> {
    store_pictures(tracks.len(), most).map(|t| Window::of(&tracks[t].camera, w, h)).collect()
}

/// do the cameras a part of the light store works with (`cams`, as they go to the shaders; at most `most` of the shot's) show what the pictures show? Each is held against the four corners of
/// its picture, by the rays the picture is drawn with (the same sum as in render.rs): a shift, a fit or a sign that got lost on the way is found before anything is rendered, from a
/// thousandth of the picture on. None: all is well. Else what is wrong, for the log.
pub(crate) fn store_misses(what: &str, cams: &[[[f32; 4]; 5]], tracks: &[crate::scene::FrameTrack], most: usize, w: u32, h: u32) -> Option<String> {
    let mut off: Vec<i32> = vec![];
    let of: Vec<usize> = store_pictures(tracks.len(), most).collect();
    for (q, &t) in of.iter().enumerate() {
        let k = Window::of(&tracks[t].camera, w, h);
        let fwd = k.z + k.x * k.shift.0 + k.y * k.shift.1;
        let all = cams.get(q).is_some_and(|c| [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].iter().all(|&(u, v)| {
            shows(c, k.eye - Vec3::from_slice(&c[0]) + fwd + k.x * (u * 0.499 * k.ext.0) + k.y * (v * 0.499 * k.ext.1))
        }));
        if !all { off.push(tracks[t].frame); }
    }
    (!off.is_empty()).then(|| format!("{what}: {} of its {} cameras do not see the whole picture that is drawn, first at frame {}", off.len(), of.len(), off[0]))
}

/// Says so at once, before the first picture, and keeps it for the summary line.
pub(crate) fn store_warns(what: &str) {
    eprintln!("WARNING: {what}. Parts of the pictures may be without light points: stop here. (src/geometry.rs, `store_misses`)");
    STORE_WRONG.store(true, std::sync::atomic::Ordering::SeqCst);
}
pub(crate) static STORE_WRONG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `cam_shows` of the shaders, without a margin: does a camera of theirs show the place v (from its eye)?
fn shows(c: &[[f32; 4]; 5], v: Vec3) -> bool {
    let [_, x, y, z, win] = c;
    let d = v.dot(Vec3::from_slice(z));
    d > 0.0 && (v.dot(Vec3::from_slice(x)) - win[0] * d).abs() <= x[3] * d && (v.dot(Vec3::from_slice(y)) - win[1] * d).abs() <= y[3] * d
}

/// A camera with a negative scale (or under a mirrored parent) shows its picture mirrored, as in Blender. It is rendered by the camera
/// `cam_basis` gives, whose x axis is turned round, and the finished picture is turned back (render.rs).
pub(crate) fn mirrored(c: &CameraDesc) -> bool {
    mat3_of(&c.matrix).determinant() < 0.0
}

/// (for `Window`, and for the ways of a camera while the shutter is open)
pub(crate) fn cam_basis(c: &CameraDesc) -> (Vec3, Quat) {
    let m = &c.matrix;
    let r = mat3_of(m);
    let x = if mirrored(c) { -r.x_axis } else { r.x_axis };
    let r = Mat3::from_cols(x.normalize(), r.y_axis.normalize(), r.z_axis.normalize());
    (Vec3::new(m[3], m[7], m[11]), Quat::from_mat3(&r).normalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam(fit: &str, shift: (f32, f32), mirror: bool) -> CameraDesc {
        let (a, x) = (0.4f32, if mirror { -1.0 } else { 1.0 });
        // looks along +Y, turned by `a` about Z
        let m = [x * a.cos(), 0.0, a.sin(), 1.0, x * a.sin(), 0.0, -a.cos(), 2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        serde_json::from_value(serde_json::json!({"matrix": m, "lens_mm": 40.0, "sensor_width_mm": 36.0, "sensor_height_mm": 24.0, "sensor_fit": fit, "shift_x": shift.0, "shift_y": shift.1})).unwrap()
    }
    const SHIFTS: [(f32, f32); 6] = [(0.0, 0.0), (0.8, 0.0), (-0.8, 0.0), (0.0, 1.1), (0.0, -1.1), (0.6, -0.7)];
    const FITS: [&str; 4] = ["AUTO", "HORIZONTAL", "VERTICAL", ""];

    /// A place at (u, v) of the picture (-1 .. 1), `far` along the axis, by the ray the picture is drawn with
    fn at(k: &Window, u: f32, v: f32, far: f32) -> Vec3 {
        k.eye + (k.z + k.x * (k.shift.0 + 0.5 * k.ext.0 * u) + k.y * (k.shift.1 + 0.5 * k.ext.1 * v)) * far
    }

    #[test]
    fn a_shifted_window_sees_its_own_picture_and_no_more() {
        for (w, h) in [(1280, 720), (720, 1280), (800, 800)] {
            for fit in FITS {
                for s in SHIFTS {
                    for mirror in [false, true] {
                        let k = Window::of(&cam(fit, s, mirror), w, h);
                        for far in [0.3, 5.0, 200.0] {
                            for (u, v, inside) in [(0.0, 0.0, true), (0.98, 0.98, true), (-0.98, 0.98, true), (0.98, -0.98, true), (-0.98, -0.98, true), (1.02, 0.0, false), (-1.02, 0.0, false), (0.0, 1.02, false), (0.0, -1.02, false)] {
                                assert_eq!(k.sees(at(&k, u, v, far), 0.0), inside, "{w}x{h} {fit} shift {s:?} mirror {mirror} far {far} at {u} {v}");
                                // the shaders' numbers say the same
                                assert_eq!(shows(&k.place_cam(false), at(&k, u, v, far) - k.eye), inside);
                            }
                            assert!(!k.sees(at(&k, 0.0, 0.0, -far), 0.0));
                            // (a ball that touches the edge from outside)
                            assert!(k.sees(at(&k, 1.0, 0.0, far) + k.x * 0.09, 0.1));
                        }
                    }
                }
            }
        }
    }

    /// Blender's rule: 1 = the whole side the lens is fitted to, along both axes; a mirrored camera's picture is turned back later, so its shift is turned here.
    #[test]
    fn shift_counts_in_the_fitted_side() {
        for (w, h, fit, side) in [(1280, 720, "AUTO", 0.9), (720, 1280, "AUTO", 0.9), (720, 1280, "HORIZONTAL", 0.9), (1280, 720, "VERTICAL", 0.6), (720, 1280, "VERTICAL", 0.6)] {
            let k = Window::of(&cam(fit, (0.5, -0.25), false), w, h);
            assert!((k.shift.0 - 0.5 * side).abs() < 1e-6 && (k.shift.1 + 0.25 * side).abs() < 1e-6, "{w}x{h} {fit}: {:?}", k.shift);
            let m = Window::of(&cam(fit, (0.5, -0.25), true), w, h);
            assert_eq!((m.shift, m.ext), ((-k.shift.0, k.shift.1), k.ext));
        }
    }

    /// The picture's own corners in numbers worked out by hand, not by `Window`: 36 mm behind a 40 mm lens are 0.9 wide at distance 1; the camera looks along -Z.
    #[test]
    fn corners_by_hand() {
        for (w, h, fit, mirror, want) in [
            // (left, right, bottom, top of the picture at distance 1; shift 0.5 and -0.25)
            (1280, 720, "AUTO", false, [0.0, 0.9, -0.478125, 0.028125]),
            (720, 1280, "AUTO", false, [0.196875, 0.703125, -0.675, 0.225]),
            (720, 1280, "VERTICAL", false, [0.13125, 0.46875, -0.45, 0.15]), // (24 mm high)
            (1280, 720, "AUTO", true, [-0.9, 0.0, -0.478125, 0.028125]),
        ] {
            let c: CameraDesc = serde_json::from_value(serde_json::json!({"matrix": [if mirror { -1.0 } else { 1.0 }, 0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 7.0, 0.0, 0.0, 0.0, 1.0], "lens_mm": 40.0, "sensor_width_mm": 36.0, "sensor_height_mm": 24.0, "sensor_fit": fit, "shift_x": 0.5, "shift_y": -0.25})).unwrap();
            let k = Window::of(&c, w, h);
            let p = |x: f32, y: f32| Vec3::new(5.0 + 10.0 * x, 6.0 + 10.0 * y, -3.0);
            let (mx, my, e) = (0.5 * (want[0] + want[1]), 0.5 * (want[2] + want[3]), 0.002);
            for (x, y, inside) in [(want[0] + e, my, true), (want[0] - e, my, false), (want[1] - e, my, true), (want[1] + e, my, false), (mx, want[2] + e, true), (mx, want[2] - e, false), (mx, want[3] - e, true), (mx, want[3] + e, false)] {
                assert_eq!(k.sees(p(x, y), 0.0), inside, "{w}x{h} {fit} mirror {mirror}: {x} {y}");
                assert_eq!(shows(&k.place_cam(false), p(x, y) - k.eye), inside);
            }
            // (the pictures between two others: middle and size, as they go to the shaders)
            let t = k.tween_cam();
            for (is, want) in [(t[0][3], mx), (t[3][3], my), (t[1][3], want[1] - want[0]), (t[2][3], want[3] - want[2])] { assert!((is - want).abs() < 1e-5, "{w}x{h} {fit}: {is}, not {want}"); }
        }
    }

    /// A margin beside the picture is measured along the slanted axis x - z sx, which is longer than 1: it has to grow with it, or less of it is left the more the lens is shifted.
    #[test]
    fn the_margin_grows_with_the_shift() {
        for s in SHIFTS {
            let k = Window::of(&cam("HORIZONTAL", s, false), 1000, 1000);
            let c = k.place_cam(false);
            let want = [(k.x - k.z * k.shift.0).length(), (k.y - k.z * k.shift.1).length()];
            assert!((c[4][2] - want[0]).abs() < 1e-5 && (c[4][3] - want[1]).abs() < 1e-5, "{s:?}: {:?}, not {want:?}", c[4]);
            // a ball that touches the slanted side from outside, its middle straight away from that side (the far side of the shift)
            for (u, axis, t) in [(1.0f32, k.x, k.shift.0), (-1.0, k.x, k.shift.0)] {
                let side = t + u * 0.5 * k.ext.0;
                let n = (axis - k.z * side).normalize() * u;
                let edge = k.eye + (k.z + k.x * side + k.y * k.shift.1) * 5.0;
                assert!(k.sees(edge + n * 0.095, 0.1), "{s:?}, side {u}");
            }
        }
    }

    /// The store's pictures are spread over the whole shot, its first and its last among them. By hand, not by the program's own formula.
    #[test]
    fn the_store_looks_at_the_whole_shot() {
        let of = |n, most| store_pictures(n, most).collect::<Vec<_>>();
        assert_eq!(of(200, 48)[..6], [0, 4, 8, 12, 16, 21]);
        assert_eq!(of(200, 48)[44..], [186, 190, 194, 199]);
        assert_eq!(of(100, 5), [0, 24, 49, 74, 99]);
        assert_eq!(of(4, 48), [0, 1, 2, 3]);
        assert_eq!((of(1, 48), of(200, 1), of(0, 48)), (vec![0], vec![0], vec![]));
        for n in [49, 100, 192, 1440] {
            for most in [16, 48] {
                let v = of(n, most);
                let widest = v.windows(2).map(|w| w[1] - w[0]).max().unwrap();
                assert!(v.len() == most && v[0] == 0 && v[most - 1] == n - 1 && v.windows(2).all(|w| w[1] > w[0]) && widest <= (n - 1).div_ceil(most - 1), "{n} pictures, {most} cameras: {v:?}");
            }
        }
    }

    fn shot(n: usize, shift: impl Fn(usize) -> (f32, f32), mirror: bool) -> Vec<crate::scene::FrameTrack> {
        (0..n).map(|i| crate::scene::FrameTrack { frame: i as i32, camera: cam("AUTO", shift(i), mirror), cam_prev: None, cam_next: None, objects: vec![], materials: Default::default(), lights: Default::default() }).collect()
    }

    /// the check before the first picture. Cameras that lost the shift, or took the wrong sign, or those of other pictures are found out from 1 % on; the right ones never.
    #[test]
    fn a_store_with_other_windows_is_found_out() {
        for (w, h) in [(1280, 720), (720, 1280), (540, 960)] {
            for mirror in [false, true] {
                for (n, most) in [(1, 48), (7, 48), (200, 48), (200, 16)] {
                    for s in [(0.0, 0.0), (0.01, 0.0), (0.0, 0.05), (0.05, 0.0), (-0.3, 0.6)] {
                        let sc = shot(n, |i| (s.0 * (1.0 + i as f32 / 100.0), s.1), mirror);
                        for tall in [false, true] {
                            let of = |f: &dyn Fn(Window) -> Window| -> Vec<_> { shot_windows(&sc, most, w, h).into_iter().map(|k| f(k).place_cam(tall)).collect() };
                            let told = |c: &[[[f32; 4]; 5]]| store_misses("test", c, &sc, most, w, h).is_some();
                            assert!(!told(&of(&|k| k)), "a false alarm: {w}x{h} {n} {s:?}");
                            let lost = of(&|k| Window { shift: (0.0, 0.0), ..k });
                            // (`tall`: a wide picture's cells are asked for in a square, as high as wide: a small shift up loses nothing there)
                            if s != (0.0, 0.0) && !(tall && s.0 == 0.0 && w > h) { assert!(told(&lost), "not found: {w}x{h} {n} {s:?} tall {tall}"); }
                            if s.0 != 0.0 { assert!(told(&of(&|k| Window { shift: (-k.shift.0, k.shift.1), ..k }))); }
                            assert!(told(&of(&|k| k)[1..]) || n == 1 && told(&[]));
                        }
                    }
                }
            }
        }
    }

    fn files(d: &std::path::Path) -> Vec<(String, String)> {
        let mut v = vec![];
        for p in std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()) {
            if p.is_dir() { v.extend(files(&p)) } else if p.extension().is_some_and(|x| x == "rs" || x == "metal") { v.push((p.strip_prefix(env!("CARGO_MANIFEST_DIR")).unwrap().display().to_string(), std::fs::read_to_string(&p).unwrap())); }
        }
        v
    }

    /// Nobody works a camera's window out by himself. 0.1.3 named neither shift nor fit: it took the axes and sensor over lens. So all of these are read here alone, but for the lines named below.
    #[test]
    fn only_the_window_reads_the_lens() {
        const WORDS: [&str; 8] = [".shift_x", ".shift_y", ".sensor_fit", ".lens_mm", ".sensor_width_mm", ".sensor_height_mm", "cam_basis", "Window {"];
        const KNOWN: [(&str, &str); 6] = [
            ("src/render.rs", "let f = cam.lens_mm / r;"),                                // (`cover`: how large a thing is in the picture, wherever it stands)
            ("src/render.rs", "((e[0] * f * e[1] * f / (cam.sensor_width_mm"),
            ("src/render.rs", "let prev = tr.cam_prev.as_ref().map(cam_basis);"),          // (the camera's way while the shutter is open)
            ("src/render.rs", "let next = tr.cam_next.as_ref().map(cam_basis);"),
            ("src/render.rs", "if fs > 0.0 && fd > 0.0 { (cam.lens_mm * 1e-3 / (2.0 * fs)"), // (the lens' opening)
            ("src/scene/load.rs", "c.lens_mm = l as f32;"),
        ];
        let mut found = vec![];
        for (f, text) in files(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")).iter().filter(|x| x.0 != "src/geometry.rs") {
            for (i, l) in text.lines().map(str::trim).enumerate().filter(|(_, l)| !l.starts_with("//") && !l.starts_with("use ") && WORDS.iter().any(|w| l.contains(w))) {
                if !KNOWN.iter().any(|k| k.0 == f && l.starts_with(k.1)) { found.push(format!("{f}:{}: {l}", i + 1)); }
            }
        }
        assert!(found.is_empty(), "take geometry::Window instead (or name the line here, with the reason):\n{}", found.join("\n"));
    }

    /// The shaders' side: a camera of the store (`PlaceCam`) is asked through `cam_ray` and `cam_shows` alone, and these two read the shift.
    #[test]
    fn the_shaders_ask_the_window_too() {
        let all = files(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders"));
        let (mut found, mut asked) = (vec![], [0; 2]);
        for (f, text) in &all {
            // (the names a PlaceCam has: `PlaceCam C`, `PlaceCam* cams`)
            let names: std::collections::BTreeSet<&str> = text.split("PlaceCam").skip(1).map(|r| r.trim_start_matches(['*', '&', ' ']).split(|c: char| !c.is_alphanumeric() && c != '_').next().unwrap()).filter(|n| !n.is_empty()).collect();
            let mut inside = false;
            for (i, l) in text.lines().enumerate() {
                let code = l.split("//").next().unwrap();
                inside |= code.starts_with("inline float3 cam_ray(") || code.starts_with("inline bool cam_shows(");
                asked[0] += (!inside && code.contains("cam_ray(")) as usize;
                asked[1] += (!inside && code.contains("cam_shows(")) as usize;
                for n in &names {
                    for (at, _) in code.match_indices(n) {
                        let (before, mut after) = (code[..at].chars().last(), &code[at + n.len()..]);
                        if before.is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.') { continue; }
                        if after.starts_with('[') { after = after.split_once(']').map_or("", |x| x.1); }
                        if !inside && [".x", ".y", ".z", ".win"].iter().any(|m| after.strip_prefix(m).is_some_and(|r| !r.starts_with(|c: char| c.is_alphanumeric()))) { found.push(format!("{f}:{}: {}", i + 1, l.trim())); }
                    }
                }
                if code.starts_with('}') { inside = false; }
            }
        }
        assert!(found.is_empty(), "ask cam_ray or cam_shows instead:\n{}", found.join("\n"));
        assert_eq!(asked, [1, 2], "cam_ray is asked by cache_mark, cam_shows by cache_need and cell_close");
    }

    /// The window of a shifted picture is the same as that part of a wider one.
    #[test]
    fn a_shift_is_a_crop() {
        let wide = Window::of(&cam("HORIZONTAL", (0.0, 0.0), false), 3000, 3000);
        let part = Window::of(&{ let mut c = cam("HORIZONTAL", (0.8, -0.5), false); c.lens_mm *= 3.0; c }, 1000, 1000);
        assert!((at(&wide, 1.6 / 3.0, -1.0 / 3.0, 7.0) - at(&part, 0.0, 0.0, 7.0)).length() < 1e-4);
        assert!((at(&wide, 2.6 / 3.0, 0.0, 7.0) - at(&part, 1.0, 1.0, 7.0)).length() < 1e-4);
    }
}
