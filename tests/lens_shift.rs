//! a shifted lens must give the very picture that part of a wider, unshifted one shows, its light too. Needs the GPU, some 20 small pictures:
//!   cargo test --release --offline --test lens_shift -- --nocapture --test-threads 1
//! REEVEE=/path/of/another/program tests that one instead (0.1.3, before the mend, fails `light_is_that_of_a_wider_picture`).
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

fn program() -> PathBuf {
    std::env::var("REEVEE").map_or(env!("CARGO_BIN_EXE_reevee").into(), PathBuf::from)
}
/// (its folder goes when the test is over; a name of its own for every scene)
struct Folder(PathBuf);
impl Drop for Folder {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}
impl std::ops::Deref for Folder {
    type Target = Path;
    fn deref(&self) -> &Path { &self.0 }
}
fn folder(name: &str) -> Folder {
    let d = std::env::temp_dir().join(format!("reevee_lens_shift_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    Folder(d)
}

/// The test scene's house (`reevee testscene`), its glass out, lit through its window alone: what no light point was made for shows at once in here
fn house(name: &str, lights: &[Value]) -> Folder {
    let d = folder(name);
    assert!(Command::new(program()).args(["testscene", "--out"]).arg(&*d).output().unwrap().status.success());
    let f = d.join("scene.json");
    let mut s: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
    s["objects"].as_array_mut().unwrap().retain(|o| ["Ground", "House", "Frame"].contains(&o["name"].as_str().unwrap()));
    s["world"]["sky_strength"] = json!(12.0);
    s["lights"].as_array_mut().unwrap().extend(lights.iter().cloned());
    std::fs::write(&f, s.to_string()).unwrap();
    d
}

/// Inside, near the back wall, looking at the window (along -Y); `ext`: the fitted side at distance 1
fn camera(ext: f64, fit: &str, shift: (f64, f64), mirror: bool) -> Value {
    let x = if mirror { 1.0 } else { -1.0 };
    let m = [x, 0.0, 0.0, 0.3, 0.0, 0.0, 1.0, 2.4, 0.0, 1.0, 0.0, 1.45, 0.0, 0.0, 0.0, 1.0];
    json!({"matrix": m, "lens_mm": 36.0 / ext, "sensor_width_mm": 36.0, "sensor_height_mm": 36.0, "sensor_fit": fit, "shift_x": shift.0, "shift_y": shift.1, "clip_start": 0.05})
}

struct Img { w: usize, h: usize, px: Vec<u8> }
/// One picture a camera, and what the program said; `moves`: what changes in each
fn draw(scene: &Path, cams: &[Value], moves: &[Value], res: (usize, usize), more: &[&str], env: &[(&str, &str)]) -> (Vec<Img>, String) {
    let frames: Vec<Value> = cams.iter().enumerate().map(|(i, c)| {
        let mut f = json!({"frame": i, "camera": c, "objects": []});
        f.as_object_mut().unwrap().extend(moves.get(i).and_then(|m| m.as_object()).cloned().unwrap_or_default());
        f
    }).collect();
    std::fs::write(scene.join("tracks.json"), json!({"frames": frames}).to_string()).unwrap();
    let out = scene.join("out");
    let _ = std::fs::remove_dir_all(&out);
    let r = Command::new(program()).args(["render", "--scene"]).arg(scene).arg("--out").arg(&out)
        .args(["--samples", "16", "--bounces", "4", "--cache-rays", "2048", "--cache-rays2", "1024", "--res", &format!("{}x{}", res.0, res.1)]).args(more).envs(env.iter().copied()).output().unwrap();
    let said = String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "{said}");
    let mut files: Vec<_> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "jpg")).collect();
    files.sort();
    assert_eq!(files.len(), cams.len(), "{said}");
    (files.iter().map(|p| { let i = image::open(p).unwrap().to_rgb8(); Img { w: i.width() as usize, h: i.height() as usize, px: i.into_raw() } }).collect(), said)
}

/// The mean and the worst difference of 16 x 16 pixel blocks, in levels of 255; `part`: of the wide picture, from (x, y) on, turned round or not
fn apart(a: &Img, wide: &Img, x0: usize, y0: usize, turned: bool) -> (f64, f64) {
    let (mut sum, mut worst, mut n) = (0.0, 0f64, 0.0);
    for by in 0..a.h / 16 {
        for bx in 0..a.w / 16 {
            let mut d = [0i64; 3];
            for y in by * 16..by * 16 + 16 {
                for x in bx * 16..bx * 16 + 16 {
                    let wx = x0 + if turned { a.w - 1 - x } else { x };
                    for c in 0..3 { d[c] += a.px[(y * a.w + x) * 3 + c] as i64 - wide.px[((y0 + y) * wide.w + wx) * 3 + c] as i64; }
                }
            }
            let v = d.iter().map(|x| x.abs() as f64 / 256.0).fold(0.0, f64::max);
            (sum, worst, n) = (sum + v, worst.max(v), n + 1.0);
        }
    }
    (sum / n, worst)
}

// Up to so far apart (levels of 255): the light points stand elsewhere in a wider picture. Measured 31.12.2026: 0.4 to 1.2 and up to 5; 0.1.3, before the mend: 77 and 102.
const MEAN: f64 = 2.0;
const WORST: f64 = 8.0;

#[test]
fn light_is_that_of_a_wider_picture() {
    let scene = house("light", &[]);
    let mut wrong = vec![];
    // (320 x 192 or 192 x 320 pixels, a third of the wide picture's longer side; the shifts are whole pixels)
    for (w, h) in [(320usize, 192usize), (192, 320)] {
        let long = w.max(h);
        let wide = &draw(&scene, &[camera(1.8, "HORIZONTAL", (0.0, 0.0), false)], &[], (3 * long, 3 * long), &[], &[]).0[0];
        {
            let mut one = |what: &str, fit: &str, shifts: &[(f64, f64)], mirror: bool| {
                // (the fitted side has long pixels, or as many as the shorter side)
                let side = match fit { "HORIZONTAL" => w, "VERTICAL" => h, _ => long };
                let cams: Vec<Value> = shifts.iter().map(|&s| camera(0.6 * side as f64 / long as f64, fit, s, mirror)).collect();
                let (pics, said) = draw(&scene, &cams, &[], (w, h), &[], &[]);
                for (p, s) in pics.iter().zip(shifts) {
                    let sx = if mirror { -s.0 } else { s.0 } * side as f64;
                    let (x0, y0) = (1.5 * long as f64 + sx - 0.5 * w as f64, 1.5 * long as f64 - s.1 * side as f64 - 0.5 * h as f64);
                    let (mean, worst) = apart(p, wide, x0.round() as usize, y0.round() as usize, mirror);
                    let ok = mean < MEAN && worst < WORST && !said.contains("WARNING");
                    println!("{} {w}x{h} {what} {fit} shift {s:?}: mean {mean:.2}, worst block {worst:.2}", if ok { "ok   " } else { "WRONG" });
                    if !ok { wrong.push(format!("{w}x{h} {what} {fit} {s:?}: {mean:.2} / {worst:.2}")); }
                }
            };
            one("no shift", "AUTO", &[(0.0, 0.0)], false);
            one("right", "AUTO", &[(0.9, 0.0)], false);
            one("left", "AUTO", &[(-0.9, 0.0)], false);
            one("up", "AUTO", &[(0.0, 0.9)], false);
            one("down", "AUTO", &[(0.0, -0.9)], false);
            one("corner", "HORIZONTAL", &[(0.75, -0.75)], false);
            one("corner", "VERTICAL", &[(-0.75, 0.75)], false);
            // (each alone: a light store that took the sign the other way round would look at the other side)
            one("mirrored", "AUTO", &[(0.8, 0.5)], true);
            one("mirrored", "AUTO", &[(-0.8, -0.5)], true);
            // (never the opposite of one another: a wrong sign would else be hidden by the others' windows)
            one("moving", "AUTO", &[(0.1, 0.2), (0.3, 0.35), (0.5, 0.5), (0.7, 0.65), (0.9, 0.8)], false);
        }
    }
    assert!(wrong.is_empty(), "not the light of the wider picture:\n{}", wrong.join("\n"));
}

/// The same while a board crosses the room, a lamp comes on and the shift moves, with the light computed only where it changes (--local-mix and its friends), against all light in every picture.
#[test]
fn local_light_under_a_moving_shift() {
    let lamp = json!({"name": "lamp", "type": "POINT", "color": [1.0, 0.6, 0.3], "energy": 0.0, "matrix": [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0], "size": 0.05, "shadow": true});
    let scene = house("local", &[lamp]);
    let f = scene.join("scene.json");
    let mut s: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
    let n = s["objects"].as_array().unwrap().len();
    let at = |i: usize| json!([4.0, 0.0, 0.0, -2.2 + 0.25 * i as f64, 0.0, 0.0, -4.0, -0.6, 0.0, 3.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.0]);
    s["objects"].as_array_mut().unwrap().push(json!({"name": "Board", "mesh": 2, "materials": [4], "matrix": at(0), "visible": true, "cast_shadow": true}));
    std::fs::write(&f, s.to_string()).unwrap();
    let moves: Vec<Value> = (0..9).map(|i| json!({"objects": [{"object": n, "matrix": at(i)}], "lights": {"1": {"energy": 12.0 * (i as f64 / 5.0).min(1.0)}}})).collect();
    let (w, h) = (192usize, 320usize);
    let px: Vec<(i64, i64)> = (0..9).map(|i| (32 * i - 64, 24 * i - 160)).collect();      // the shift in pixels, right and up
    let wide = draw(&scene, &vec![camera(1.8, "HORIZONTAL", (0.0, 0.0), false); 9], &moves, (3 * h, 3 * h), &["--cache-full"], &[]).0;
    let cams: Vec<Value> = px.iter().map(|p| camera(0.6, "AUTO", (p.0 as f64 / h as f64, p.1 as f64 / h as f64), false)).collect();
    let mut wrong = vec![];
    let film = ["--cache-every", "4", "--local-mix", "1", "--grow-max", "2000000", "--lamp-mix", "0.05"];
    for more in [&film[..], &[&film[..], &["--move-mix", "0.01"]].concat()] {
        let (pics, said) = draw(&scene, &cams, &moves, (w, h), more, &[]);
        for (i, p) in pics.iter().enumerate() {
            let (mean, worst) = apart(p, &wide[i], (480 + px[i].0 - 96) as usize, (480 - px[i].1 - 160) as usize, false);
            let ok = mean < MEAN && worst < WORST && !said.contains("WARNING");
            println!("{} picture {i}, {} options: mean {mean:.2}, worst block {worst:.2}", if ok { "ok   " } else { "WRONG" }, more.len());
            if !ok { wrong.push(format!("picture {i}, {more:?}: {mean:.2} / {worst:.2}")); }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A list of two pictures far apart, as for proof stills: the first names no object, as the export leaves out what stands as in scene.json. Its light must not be the second's.
#[test]
fn a_list_of_pictures_with_a_jump() {
    let scene = house("list", &[]);
    let f = scene.join("scene.json");
    let mut s: Value = serde_json::from_slice(&std::fs::read(&f).unwrap()).unwrap();
    let n = s["objects"].as_array().unwrap().len();
    // (first behind the camera, then close before the window: a dark room)
    let at = |y: f64| json!([4.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0, y, 0.0, 3.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.0]);
    s["objects"].as_array_mut().unwrap().push(json!({"name": "Board", "mesh": 2, "materials": [4], "matrix": at(2.6), "visible": true, "cast_shadow": true}));
    std::fs::write(&f, s.to_string()).unwrap();
    let cams = vec![camera(1.4, "AUTO", (0.0, 0.0), false); 2];
    let moves = [json!({}), json!({"objects": [{"object": n, "matrix": at(-1.9)}]})];
    let (all, _) = draw(&scene, &cams, &moves, (320, 192), &["--cache-full"], &[]);
    let film = ["--cache-every", "4", "--local-mix", "1", "--grow-max", "2000000", "--lamp-mix", "0.05"];
    let mut wrong = 0;
    for more in [&[][..], &film[..]] {
        let (pics, _) = draw(&scene, &cams, &moves, (320, 192), more, &[]);
        // (exact: whether the first picture names the board's place or leaves it out is the same scene)
        let (named, _) = draw(&scene, &cams, &[json!({"objects": [{"object": n, "matrix": at(2.6)}]}), moves[1].clone()], (320, 192), more, &[]);
        for i in 0..2 {
            let same = pics[i].px == named[i].px;
            let (mean, worst) = apart(&pics[i], &all[i], 0, 0, false);
            println!("list, picture {i}, {} options: as if named: {same}; against all light anew: mean {mean:.2}, worst block {worst:.2}", more.len());
            // (a dark room made light again from the dark one's store: up to 9 off, named or not; the fault was 53)
            wrong += (!same || worst > 16.0) as u32;
        }
    }
    assert_eq!(wrong, 0);
}

/// Lens blur, and pictures made of their two neighbours while the shift moves.
#[test]
fn blur_and_pictures_between() {
    let scene = house("blur", &[]);
    let (w, h) = (320usize, 192usize);
    // (the same opening in metres: the wide picture's lens is a third as long)
    let blurred = |mut c: Value, stop: f64| { c["dof"] = json!({"use_dof": true, "focus_distance": 1.5, "aperture_fstop": stop}); c };
    let wide = &draw(&scene, &[blurred(camera(1.8, "HORIZONTAL", (0.0, 0.0), false), 0.4)], &[], (3 * w, 3 * w), &[], &[]).0[0];
    let p = &draw(&scene, &[blurred(camera(0.6, "AUTO", (0.25, -0.25), false), 1.2)], &[], (w, h), &[], &[]).0[0];
    let (mean, worst) = apart(p, wide, 480 + 80 - 160, 480 + 80 - 96, false);
    println!("lens blur: mean {mean:.2}, worst block {worst:.2}");
    assert!(mean < MEAN && worst < WORST);
    let cams: Vec<Value> = (0..9).map(|i| camera(0.6, "AUTO", (-0.3 + 0.05 * i as f64, 0.2 - 0.03 * i as f64), false)).collect();
    let (each, _) = draw(&scene, &cams, &[], (w, h), &[], &[]);
    let (between, said) = draw(&scene, &cams, &[], (w, h), &["--tween", "8"], &[]);
    println!("{}", said.lines().find(|l| l.contains("--tween:")).unwrap_or("--tween: none drawn in full"));
    for (i, (a, b)) in between.iter().zip(&each).enumerate() {
        let (mean, worst) = apart(a, b, 0, 0, false);
        println!("between, picture {i}: mean {mean:.2}, worst block {worst:.2}");
        assert!(mean < 1.0 && worst < 4.0);
    }
}

/// A lamp with `bounces` false that moves: its own light is there, the light store is made once.
#[test]
fn a_lamp_without_bounces_leaves_the_store_alone() {
    let at = |i: usize| [1.0, 0.0, 0.0, -1.0 + 0.3 * i as f64, 0.0, 1.0, 0.0, -1.2, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let lamp = |bounces: bool, energy: f64| json!({"name": "drop", "type": "POINT", "color": [0.2, 0.7, 1.0], "energy": energy, "matrix": at(0), "size": 0.02, "shadow": true, "bounces": bounces});
    let cams = vec![camera(1.4, "AUTO", (0.0, 0.0), false); 5];
    let ways: Vec<Value> = (0..5).map(|i| json!({"lights": {"1": {"matrix": at(i)}}})).collect();
    let run = |name: &str, bounces: bool, energy: f64| draw(&house(name, &[lamp(bounces, energy)]), &cams, &ways, (320, 192), &["--timing"], &[]);
    let ((with, a), (without, b), (dark, _)) = (run("lamp_all", true, 15.0), run("lamp_own", false, 15.0), run("lamp_off", false, 0.0));
    let mean = |i: &Img| i.px.iter().map(|&x| x as f64).sum::<f64>() / i.px.len() as f64;
    for i in 0..5 {
        let (x, y, z) = (mean(&with[i]), mean(&without[i]), mean(&dark[i]));
        println!("picture {i}: with bounces {x:.2}, without {y:.2}, lamp off {z:.2}");
        assert!(y > z + 0.5 * (x - z) && y < x, "its own light is missing, or it bounces");
    }
    let hashes = |s: &str| s.split("cache hash ").skip(1).map(|x| x[..16].to_string()).collect::<std::collections::HashSet<_>>().len();
    println!("light stores: {} with bounces, {} without", hashes(&a), hashes(&b));
    assert!(hashes(&b) <= 2 && hashes(&a) > hashes(&b), "{b}");
}
