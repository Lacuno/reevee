//! Reevee: a renderer for scenes exported from Blender (Rust + Metal). See README.md and docs/.
mod mirrors;
mod bend;
mod film;
mod geometry;
mod gpu;
mod fit;
mod book;
mod graph;
mod points;
mod prof;
mod records;
mod render;
mod room;
mod samples;
mod scene;
mod store;
mod testscene;
mod tie;
mod types;

use std::path::PathBuf;

const USAGE: &str = "usage:
  reevee render --scene DIR --out DIR [--frames a-b|a,b,c] [--samples N] [--res WxH] [--exr]
                [--light-threshold]                      EEVEE's light cutoff (to compare with an EEVEE final; default: physical)
                [--cache-rays N] [--cache-rays2 N] [--bounces N] [--texel M] [--cache-budget POINTS] [--subject-max M]
                [--cache-dir DIR] [--cache-dir-gb G]     keep finished light caches there and use them again (2 GB; the oldest used go first)
                [--cache-every N]                        while something changes, compute the light every N frames at most and mix between (8; 1 = every frame)
                [--move-mix X]                           with things that move: light everywhere only every --cache-every-th picture; between them, where they move over more than X of the picture's area, on all that is seen (0 = off: whatever turns back asks for new light everywhere; 0.01 is a good number, 0.002 catches slim things too and is slower)
                [--later-rays N]                         rays of the later bounces where small bright surfaces shine, times --cache-rays2 (0 = 8; 1 or 2 is faster)
                [--bright-places N]                      places on small bright surfaces that every point sends a ray to (0 = 1024, or 4096 for a glow; up to 4096)
                [--lamp-groups 0|1]                      lamps that change by one common factor while objects move: compute their light once and scale it (1; 0: compute it anew each time)
                [--cache-attach M] [--cache-full]        an object that stays within M of its place all through the shot keeps its light (0.02 m; 0 follows every move); recompute every point on each change (a test)
                [--shade-all]                            shade all samples of every pixel in full (the default does so only where they differ)
                [--shade-tol L]                          four samples may differ by this many 8-bit levels before a pixel is shaded in full (6)
                [--no-lean | --lean]                     --lean is the default, --no-lean shades every edge sample by itself. --lean: edge and glass pixels ask for light once per surface, wide lamp shadows from the pixels round about
                [--lean-tol A,B[,C,D]]                   --lean: levels a surface's samples may differ before it gets more samples, or all; C,D the same behind glass (10,24,4,10)
                [--no-jpeg]                              with --exr: write the EXR files only
                [--hold]                                 prepare everything, then wait for a line on the standard input before the first frame; the program ends when that input closes
                [--tween N]                              EXPERIMENTAL, faster films: in every group of up to N frames (16 is a good number) one is drawn in full; of the others only what the finished ones beside them do not show alike.
                                                         Needs 16 samples; frames with depth of field, more than 31 lamps or lamps that flicker are drawn in full (the run says so).
                                                         Moving things behind two or more panes or a half clear surface, and mirror images seen through glass, can lose pieces
                [--ahead N]                              with --hold: at most N finished pictures wait; every further line on the standard input says that one more was fetched
                [--raw]                                  also write the picture as raw 8-bit RGB
                [--hide NAME[,NAME]]                     leave objects out
                [--spec-trace R] [--filter-width PX] [--rays] [--timing] [--no-cache] [--show-cache]
                [--debug primary|traversal|noshadow|nosun|norefl|sun16|sunref|lamps-all|shade-map|no-tiebreak|tie-old|tie-all|tie-keep|tie-movers|no-place|no-close|cache-sunray|shadow-twostep[,...]]
                [--profile FILE.json [--profile-counts]]  where the wall time goes, pass by pass; with the rays counted (a slower run, its times mean nothing)
                [--ablate sun|lamps|reflections[,...]]  leave a kind out of the shading, to see what it costs
                [--pick x,y;x,y] [--ref-probe x,y;x,y [--ref-bounces N]]
  reevee film --out DIR [--at-once N] SCENE... [-- render options]     the scenes in this order, N on the GPU at once (2 from 48 GB of memory on, else 1), the next one prepared meanwhile; pictures in DIR/SCENE, logs in DIR/SCENE.log
                                                        (at 2560x1440 a shot takes up to 16 GB of memory, two at once up to 32)
  reevee testscene --out DIR
  reevee shaders SCENE...                                how many different shader programs these scenes need
  reevee exrstat FILE.exr x,y,w,h ...
  reevee exrdiff A.exr B.exr";

const RENDER_VALUES: &[&str] = &["--scene", "--out", "--frames", "--samples", "--res", "--cache-rays", "--cache-rays2", "--move-mix", "--local-mix", "--lamp-mix", "--grow-max", "--bright-places", "--later-rays", "--bounces", "--texel", "--cache-budget", "--subject-max", "--hide", "--cache-attach", "--cache-every", "--shade-tol", "--ahead", "--cache-dir", "--cache-dir-gb", "--spec-trace", "--filter-width", "--debug", "--pick", "--ref-probe", "--ref-bounces", "--profile", "--ablate", "--lean-tol", "--tween", "--lamp-groups"];
const RENDER_FLAGS: &[&str] = &["--exr", "--light-threshold", "--rays", "--timing", "--no-cache", "--cache-full", "--shade-all", "--no-lean", "--raw", "--show-cache", "--no-graphs", "--profile-counts", "--lean", "--hold", "--no-jpeg"];
const DEBUG_WORDS: &[&str] = &["primary", "traversal", "noshadow", "nosun", "norefl", "sun16", "sunref", "lamps-all", "nolamps", "no-tiebreak", "tie-old", "tie-all", "tie-keep", "tie-movers", "no-place", "no-close", "no-coarse", "no-need", "no-hot", "no-idle", "no-slots", "no-split", "vtx-mean", "cache-sunray", "shadow-twostep", "id", "shade-map", "lamp-rays", "none", "no-bend", "lean-1", "lean-2", "lean-4", "lean-8", "lean-16", "lean-32", "lean-map"];

/// Every argument of `render` is known, given once, and has its value.
fn check_args(a: &[String]) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    let mut i = 0;
    while i < a.len() {
        let k = a[i].as_str();
        if !seen.insert(k) {
            return Err(format!("{k} is given twice"));
        }
        if RENDER_VALUES.contains(&k) {
            if a.get(i + 1).map_or(true, |v| v.starts_with("--")) {
                return Err(format!("{k} needs a value"));
            }
            i += 2;
        } else if RENDER_FLAGS.contains(&k) {
            i += 1;
        } else {
            return Err(format!("unknown argument {k}\n{USAGE}"));
        }
    }
    Ok(())
}

fn parse_frames(s: &str) -> Result<Vec<i32>, String> {
    let mut v = Vec::new();
    for part in s.split(',') {
        // (a minus in front belongs to the number: -5--1)
        let part = part.trim();
        if let Some((a, b)) = part.char_indices().skip(1).find(|c| c.1 == '-').map(|(i, _)| (&part[..i], &part[i + 1..])) {
            let (a, b): (i32, i32) = (a.trim().parse().map_err(|_| "bad --frames")?, b.trim().parse().map_err(|_| "bad --frames")?);
            if b < a {
                return Err(format!("bad --frames: {a}-{b} is empty"));
            }
            v.extend(a..=b);
        } else {
            v.push(part.trim().parse().map_err(|_| "bad --frames")?);
        }
    }
    Ok(v)
}

fn main() {
    room::watch_messages();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let has = |k: &str| args.iter().any(|a| a == k);
    let res = match args[1].as_str() {
        "render" => (|| -> Result<(), String> {
            check_args(&args[2..])?;
            fn num<T: std::str::FromStr>(v: Option<String>, k: &str, d: T) -> Result<T, String> {
                v.map_or(Ok(d), |s| s.parse().map_err(|_| format!("bad {k}: {s}")))
            }
            let res = get("--res").map(|s| {
                s.split_once('x').and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?))).filter(|r| (1..=16384).contains(&r.0) && (1..=16384).contains(&r.1)).ok_or(format!("bad --res: {s} (WxH, 1 to 16384)"))
            }).transpose()?;
            let samples = get("--samples").map(|s| s.parse::<u32>().ok().filter(|n| (1..=256).contains(n)).ok_or(format!("bad --samples: {s} (1 to 256)"))).transpose()?;
            if let Some(w) = get("--debug").iter().flat_map(|d| d.split(',')).find(|w| !DEBUG_WORDS.contains(w)) {
                return Err(format!("unknown --debug word {w}"));
            }
            let bounces: u32 = num(get("--bounces"), "--bounces", 3)?;
            if !(1..=8).contains(&bounces) {
                return Err("--bounces: 1 to 8".into());
            }
            if has("--profile-counts") && !has("--profile") {
                return Err("--profile-counts needs --profile FILE.json".into());
            }
            if has("--profile") && has("--timing") {
                return Err("--profile and --timing exclude each other (--timing cuts the frame into more command buffers)".into());
            }
            if let Some(w) = get("--ablate").iter().flat_map(|d| d.split(',')).find(|w| !["sun", "lamps", "reflections"].contains(w)) {
                return Err(format!("unknown --ablate word {w}"));
            }
            if has("--profile") {
                prof::start(has("--profile-counts"));
            }
            let o = render::Opts {
                scene: PathBuf::from(get("--scene").ok_or("--scene missing")?),
                frames: get("--frames").map(|s| parse_frames(&s)).transpose()?,
                out: PathBuf::from(get("--out").ok_or("--out missing")?),
                samples,
                res,
                exr: has("--exr"),
                cache_rays: num(get("--cache-rays"), "--cache-rays", 256)?,
                texel: num(get("--texel"), "--texel", 0.04)?,
                show_cache: has("--show-cache"),
                no_cache: has("--no-cache"),
                spec_trace: num(get("--spec-trace"), "--spec-trace", 0.35)?,
                debug: if has("--pick") { "id".into() } else { get("--debug").unwrap_or_default() },
                pick: get("--pick"),
                cache_budget: num(get("--cache-budget"), "--cache-budget", 16_000_000)?,
                ref_probe: get("--ref-probe"),
                raster: !has("--rays"),
                timing: has("--timing"),
                profile: get("--profile").map(PathBuf::from),
                ablate: get("--ablate").unwrap_or_default(),
                no_graphs: has("--no-graphs"),
                ref_bounces: num(get("--ref-bounces"), "--ref-bounces", 3)?,
                cache_rays2: num(get("--cache-rays2"), "--cache-rays2", 64)?,
                bounces,
                subject_max: num(get("--subject-max"), "--subject-max", 60.0)?,
                filter_width: get("--filter-width").map(|s| s.parse::<f32>().ok().filter(|w| *w > 0.0).ok_or(format!("bad --filter-width: {s}"))).transpose()?,
                cache_dir: get("--cache-dir").map(PathBuf::from),
                cache_dir_gb: num(get("--cache-dir-gb"), "--cache-dir-gb", 2.0)?,
                cache_every: num(get("--cache-every"), "--cache-every", 8)?,
                move_mix: num(get("--move-mix"), "--move-mix", 0.0)?,
                local_mix: num::<u32>(get("--local-mix"), "--local-mix", 0)? > 0,
                lamp_mix: num(get("--lamp-mix"), "--lamp-mix", 0.01)?,
                grow_max: num(get("--grow-max"), "--grow-max", 0)?,
                later_rays: num(get("--later-rays"), "--later-rays", 0)?,
                bright_places: num(get("--bright-places"), "--bright-places", 0)?,
                lamp_groups: num::<u32>(get("--lamp-groups"), "--lamp-groups", 1)? > 0,
                cache_attach: num(get("--cache-attach"), "--cache-attach", 0.02)?,
                shade_all: has("--shade-all"),
                lean: !has("--no-lean"),       // (the default)
                lean_tol: {
                    let mut v = vec![10, 24, 4, 10];
                    if let Some(s) = get("--lean-tol") {
                        let u: Vec<u32> = s.split(',').filter_map(|x| x.parse().ok()).collect();
                        if u.len() != s.split(',').count() || !matches!(u.len(), 2 | 4) {
                            return Err(format!("bad --lean-tol: {s} (two or four whole numbers)"));
                        }
                        v[..u.len()].copy_from_slice(&u);
                    }
                    [v[0], v[1], v[2], v[3]]
                },
                raw: has("--raw"),
                no_jpeg: has("--no-jpeg") && has("--exr"),
                tween: num(get("--tween"), "--tween", 0)?,
                hold: has("--hold"),
                ahead: match get("--ahead") {
                    None => usize::MAX,
                    Some(s) => s.parse().ok().filter(|n| *n > 0 && has("--hold")).ok_or("--ahead: a whole number above 0, together with --hold")?,
                },
                shade_tol: num(get("--shade-tol"), "--shade-tol", 6.0)?,
                cache_full: has("--cache-full"),
                hide: get("--hide").map(|s| s.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default(),
                light_threshold: has("--light-threshold"),
            };
            if has("--lean") && has("--no-lean") {
                return Err("--lean and --no-lean exclude each other".into());
            }
            gpu::LEAN.store(o.lean, std::sync::atomic::Ordering::SeqCst);
            gpu::TWEEN.store(o.tween > 1, std::sync::atomic::Ordering::SeqCst);
            gpu::TWEEN_EXR.store(o.tween > 1 && o.exr, std::sync::atomic::Ordering::SeqCst);
            render::run(&o).map(|_| ())
        })(),
        "film" => film::run(&args[2..]),
        "exrstat" => (|| -> Result<(), String> {
            // reevee exrstat FILE.exr x,y,w,h ... : mean linear RGB per box
            let e = scene::read_exr_rgba(std::path::Path::new(args.get(2).ok_or("file missing")?))?;
            for b in &args[3..] {
                let v: Vec<usize> = b.split(',').filter_map(|x| x.parse().ok()).collect();
                if v.len() != 4 {
                    continue;
                }
                let mut acc = [0f64; 3];
                for y in v[1]..(v[1] + v[3]).min(e.h as usize) {
                    for x in v[0]..(v[0] + v[2]).min(e.w as usize) {
                        let i = (y * e.w as usize + x) * 4;
                        for c in 0..3 {
                            acc[c] += e.rgba[i + c] as f64;
                        }
                    }
                }
                let n = (v[2] * v[3]) as f64;
                println!("{b}: mean linear RGB {:.4} {:.4} {:.4}", acc[0] / n, acc[1] / n, acc[2] / n);
            }
            Ok(())
        })(),
        "exrdiff" => (|| -> Result<(), String> {
            // reevee exrdiff A.exr B.exr: pixels that differ in any bit, the largest difference and where
            let a = scene::read_exr_rgba(std::path::Path::new(args.get(2).ok_or("file missing")?))?;
            let b = scene::read_exr_rgba(std::path::Path::new(args.get(3).ok_or("file missing")?))?;
            if (a.w, a.h) != (b.w, b.h) {
                return Err("sizes differ".into());
            }
            let (mut n, mut m, mut at) = (0usize, 0f32, (0, 0));
            for (i, (x, y)) in a.rgba.chunks_exact(4).zip(b.rgba.chunks_exact(4)).enumerate() {
                if x[..3] != y[..3] {
                    n += 1;
                    let d = (0..3).map(|c| (x[c] - y[c]).abs()).fold(0f32, f32::max);
                    if d > m {
                        (m, at) = (d, (i % a.w as usize, i / a.w as usize));
                    }
                }
            }
            println!("{n} pixels differ, largest linear difference {m:.6} at {},{}", at.0, at.1);
            Ok(())
        })(),
        // Reevee shaders SCENE...: how many different shader programs these scenes need, alone and as one
        "shaders" => records::shader_report(&args[2..]),
        "testscene" => testscene::write(&PathBuf::from(get("--out").unwrap_or("testscene".into()))),
        _ => Err(USAGE.into()),
    };
    if let Err(e) = res {
        room::end(&e);
    }
}
