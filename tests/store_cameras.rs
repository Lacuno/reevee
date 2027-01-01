//! does every part of the light store look through the picture's own window? No pictures are compared: a camera looks straight down on a bare floor, so which light points it shows,
//! and how far beside the picture each part still reaches, follows from a line of arithmetic (`beside`, worked out here from lens and shift, not by the program). The program writes its points to
//! files (REEVEE_DUMP_CACHE), and each must be marked as the arithmetic says. A part that forgets the shift, or turns its sign, is wrong for thousands of points. About 0.1 s a camera:
//!   cargo test --release --offline --test store_cameras -- --nocapture --test-threads 1
//! REEVEE=/path/of/another/program tests that one (it must know open.bin: later than 0.1.3).
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;

const QUADS: usize = 48; // the floor: so many along each side,
const QUAD: f64 = 0.25; // so large (metres)
const HIGH: f64 = 2.0; // the camera above it
const EXT: f64 = 0.6; // the fitted side at distance 1

struct Temp(PathBuf);
impl Drop for Temp {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

fn floor() -> Temp {
    let d = std::env::temp_dir().join(format!("reevee_store_cameras_{}", std::process::id()));
    std::fs::create_dir_all(d.join("dump")).unwrap();
    let t = Temp(d);
    assert!(Command::new(program()).args(["testscene", "--out"]).arg(&t.0).output().unwrap().status.success()); // (for its sky and its colours)
    let n = QUADS + 1;
    let pos: Vec<f32> = corners().iter().flat_map(|p| [p[0] as f32, p[1] as f32, 0.0]).collect();
    let nrm: Vec<f32> = (0..n * n).flat_map(|_| [0.0, 0.0, 1.0]).collect();
    let uv: Vec<f32> = corners().iter().flat_map(|p| [p[0] as f32, p[1] as f32]).collect();
    let (mut bin, mut at): (Vec<u8>, Vec<usize>) = (vec![], vec![]);
    for a in [pos, nrm, uv] { at.push(bin.len()); bin.extend(a.iter().flat_map(|x| x.to_le_bytes())); }
    at.push(bin.len()); bin.extend(triangles().iter().flatten().flat_map(|&x| (x as u32).to_le_bytes()));
    at.push(bin.len()); bin.extend(vec![0u8; triangles().len() * 2]);
    std::fs::write(t.0.join("geom.bin"), bin).unwrap();
    let f = t.0.join("scene.json");
    let mut s: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
    s["meshes"] = json!([{"name": "floor", "positions": [at[0], n * n], "normals": [at[1], n * n], "uv0": [at[2], n * n], "indices": [at[3], triangles().len() * 3], "tri_material": [at[4], triangles().len()]}]);
    s["objects"] = json!([{"name": "Floor", "mesh": 0, "materials": [1], "matrix": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], "visible": true, "cast_shadow": true}]);
    std::fs::write(&f, s.to_string()).unwrap();
    t
}
fn program() -> PathBuf {
    std::env::var("REEVEE").map_or(env!("CARGO_BIN_EXE_reevee").into(), PathBuf::from)
}
fn corners() -> Vec<[f64; 2]> {
    let half = 0.5 * QUADS as f64;
    (0..=QUADS).flat_map(|j| (0..=QUADS).map(move |i| [(i as f64 - half) * QUAD, (j as f64 - half) * QUAD])).collect()
}
fn triangles() -> Vec<[usize; 3]> {
    (0..QUADS * QUADS).flat_map(|q| { let a = q / QUADS * (QUADS + 1) + q % QUADS; [[a, a + 1, a + QUADS + 2], [a, a + QUADS + 2, a + QUADS + 1]] }).collect()
}

#[derive(Clone, Copy)]
struct Cam { x: f64, shift: (f64, f64), mirror: bool }
impl Cam {
    fn json(&self, frame: usize) -> Value {
        let x = if self.mirror { -1.0 } else { 1.0 };
        json!({"frame": frame, "objects": [], "camera": {"matrix": [x, 0.0, 0.0, 0.1 + self.x, 0.0, 1.0, 0.0, -0.2, 0.0, 0.0, 1.0, HIGH, 0.0, 0.0, 0.0, 1.0], "lens_mm": 36.0 / EXT, "sensor_width_mm": 36.0, "sensor_height_mm": 36.0, "sensor_fit": "AUTO", "shift_x": self.shift.0, "shift_y": self.shift.1, "clip_start": 0.05}})
    }
    /// How far the floor's place p lies beside the picture of w x h pixels (less than 0: in it), along x and y; `tall`: a picture at least as high as wide. Blender: a shift of 1 is the longer side
    /// (AUTO) to the right and up; a mirrored camera's right is the world's left.
    fn beside(&self, p: [f64; 2], (w, h): (usize, usize), tall: bool) -> [f64; 2] {
        let side = EXT * HIGH;
        let long = w.max(h) as f64;
        let mid = [0.1 + self.x + side * self.shift.0 * if self.mirror { -1.0 } else { 1.0 }, -0.2 + side * self.shift.1];
        let half = [0.5 * side * w as f64 / long, 0.5 * side * if tall { w.max(h) } else { h } as f64 / long];
        [(p[0] - mid[0]).abs() - half[0], (p[1] - mid[1]).abs() - half[1]]
    }
    /// A margin m reaches so much further on the slanted axis
    fn slant(&self) -> [f64; 2] {
        [self.shift.0, self.shift.1].map(|s| (1.0 + (EXT * s).powi(2)).sqrt())
    }
}

#[test]
fn every_part_of_the_store_looks_through_the_picture() {
    let t = floor();
    let (corner, tri) = (corners(), triangles());
    let one = |x: f64, y: f64, mirror: bool| vec![Cam { x: 0.0, shift: (x, y), mirror }];
    let (wide, tall) = ((1280usize, 768usize), (768usize, 1280usize));
    let mut wrong = vec![];
    for (what, res, cams) in [
        ("no shift", wide, one(0.0, 0.0, false)),
        ("5 % right", tall, one(0.05, 0.0, false)),
        ("5 % up", tall, one(0.0, 0.05, false)),
        ("right", wide, one(0.9, 0.0, false)),
        ("left", wide, one(-0.9, 0.0, false)),
        ("up", tall, one(0.0, 0.9, false)),
        ("down", wide, one(0.0, -0.9, false)),
        ("far right", wide, one(1.5, 0.0, false)),
        ("far up", tall, one(0.0, 1.5, false)),
        ("mirrored", wide, one(0.7, 0.4, true)),
        ("mirrored", tall, one(-0.7, -0.4, true)),
        ("moving", tall, (0..5).map(|i| Cam { x: 0.0, shift: (0.15 * i as f64, -0.1 - 0.2 * i as f64), mirror: false }).collect()),
        // (more pictures than the store has cameras, 48 and 16. Straight along x, each camera's picture over the next one's: what some of them show, spread over the shot, is what all show)
        ("long", tall, (0..150).map(|i| { let t = i as f64 / 149.0; Cam { x: -1.5 + 2.5 * t, shift: (-0.5 + 1.2 * t, 0.2), mirror: false } }).collect()),
    ] {
        std::fs::write(t.0.join("tracks.json"), json!({"frames": cams.iter().enumerate().map(|(i, c)| c.json(i)).collect::<Vec<_>>()}).to_string()).unwrap();
        let r = Command::new(program()).args(["render", "--scene"]).arg(&t.0).arg("--out").arg(t.0.join("out")).args(["--frames", "0-0", "--samples", "1", "--bounces", "1", "--cache-rays", "64", "--res", &format!("{}x{}", res.0, res.1)])
            .env("REEVEE_DUMP_CACHE", t.0.join("dump")).output().unwrap();
        let said = String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr);
        assert!(r.status.success(), "{said}");
        let (pts, open) = (std::fs::read(t.0.join("dump/pts.bin")).unwrap(), std::fs::read(t.0.join("dump/open.bin")).unwrap());
        // (name, looked at, wrong)
        let mut tally = [("seen", 0, 0), ("in the open", 0, 0), ("close", 0, 0), ("fine grid", 0, 0)];
        let coarsest = pts.chunks_exact(16).map(|p| p[12]).filter(|&r| r != 0xff).min().unwrap();
        for (p, &open) in pts.chunks_exact(16).zip(&open) {
            let p: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(p[i * 4..i * 4 + 4].try_into().unwrap()));
            if p[0] == u32::MAX { continue; }
            let r = (p[3] & 0xff) as f64;
            let (b1, b2) = ((p[2] & 0xffff) as f64 / r, (p[2] >> 16 & 0x3fff) as f64 / r);
            let v = tri[p[1] as usize].map(|i| corner[i]);
            let at: [f64; 2] = std::array::from_fn(|c| v[0][c] + (v[1][c] - v[0][c]) * b1 + (v[2][c] - v[0][c]) * b2);
            let far = |c: &Cam, tall: bool| { let b = c.beside(at, res, tall); b[0].max(b[1]) };
            let nearest = cams.iter().map(|c| far(c, false)).fold(f64::MAX, f64::min);
            // (a margin of m metres, as the shaders take it: the nearest camera's rest of it. Within a tenth of a millimetre either answer is right)
            let margin = |m: f64, tall: bool| cams.iter().map(|c| { let (b, s) = (c.beside(at, res, tall), c.slant()); (b[0] - m * s[0]).max(b[1] - m * s[1]) }).fold(f64::MAX, f64::min);
            let mut say = |i: usize, is: bool, sure_in: bool, sure_out: bool| if sure_in || sure_out { tally[i].1 += 1; tally[i].2 += (is != sure_in) as u32; };
            // cache_mark: what the picture shows is seen, what lies more than a cell beside it is not (its rays reach 1 % further)
            say(0, p[0] & 0x4000_0000 != 0, nearest < -0.002, nearest > 0.02 + QUAD / r);
            // cache_need, pass 0: asked of what is not seen; four longest edges of a cell beside the picture count
            let m = margin(4.0 * QUAD * 2f64.sqrt() / r, false);
            if open != 0 { say(1, open == 2, m < -1e-4, m > 1e-4); }
            // cell_close: two cells beside it count (every cell here is large enough in the picture)
            let m = margin(2.0 * QUAD / r, true);
            say(2, p[2] >> 31 != 0, m < -1e-4, m > 1e-4);
            // layout.rs: what the picture shows gets a finer grid than what it does not (by whole triangles)
            say(3, p[3] & 0xff > coarsest as u32, nearest < -0.002, nearest > 2.5 * QUAD);
        }
        let line = tally.iter().map(|(n, of, bad)| format!("{n} {bad} of {of} wrong")).collect::<Vec<_>>().join(", ");
        let ok = tally.iter().all(|x| x.2 == 0 && x.1 > 1000) && !said.contains("WARNING") && said.contains("without light points: 0 of");
        println!("{} {what} {}x{}: {line}", if ok { "ok   " } else { "WRONG" }, res.0, res.1);
        if !ok { wrong.push(format!("{what} {}x{}: {line}{}", res.0, res.1, if said.contains("WARNING") { " (and the run warned)" } else { "" })); }
    }
    assert!(wrong.is_empty(), "the light store looks elsewhere than the pictures:\n{}", wrong.join("\n"));
}
