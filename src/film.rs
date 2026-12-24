//! `reevee film`: a film's shots, each in a process of its own (`reevee render --hold`), so many at once (--at-once) on the GPU. While they render, the next one already reads its
//! scene, compiles its shaders and prepares what needs no GPU, then waits for its turn: that is most of a shot's start.
//! Two at once. One shot alone leaves the GPU idle while its CPU part works and between its passes; a second one fills that. Measured: NOTES_RR33.md.
use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::Instant;

const USAGE: &str = "film: --out DIR [--at-once N] SCENE... [-- render options]";

/// Starts a shot's process; it prepares itself and waits. Its output goes to OUT/SHOT.log.
fn prepare(scene: &str, out: &Path, more: &[String]) -> Result<(String, Child), String> {
    let name = Path::new(scene).file_name().ok_or(format!("{scene}: not a scene's folder"))?.to_string_lossy().into_owned();
    let log = std::fs::File::create(out.join(format!("{name}.log"))).map_err(|e| format!("{name}.log: {e}"))?;
    let err = log.try_clone().map_err(|e| e.to_string())?;
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let child = Command::new(me).args(["render", "--scene", scene, "--hold", "--out"]).arg(out.join(&name)).args(more).stdin(Stdio::piped()).stdout(log).stderr(err).spawn();
    Ok((name, child.map_err(|e| format!("{scene}: {e}"))?))
}

/// Two shots at once where there is memory for them. Measured on a finished film (2560x1440, --tween 16): a shot takes up to 16 GB, two and the one being prepared up to 32 GB.
/// So only from 48 GB on; below that --at-once 2 may still do for smaller pictures or scenes.
fn usual() -> usize {
    let said = Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok().and_then(|o| String::from_utf8(o.stdout).ok());
    let bytes = said.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0);
    if bytes >= 48 << 30 { 2 } else { 1 }
}

/// A shot whose turn it is. `line` stays open until it is done: when it closes, the shot stops (`room::listen`).
struct Turn {
    name: String,
    since: Instant,
    _line: ChildStdin,
}

/// `args`: --out DIR, --at-once N, the scenes' folders, then after `--` options for every `render`. A shot that fails is reported and the film goes on.
pub fn run(args: &[String]) -> Result<(), String> {
    let (mine, more) = args.split_at(args.iter().position(|a| a == "--").unwrap_or(args.len()));
    let [flag, out, scenes @ ..] = mine else { return Err(USAGE.into()) };
    let (at_once, scenes) = match scenes {
        [f, n, rest @ ..] if f == "--at-once" => (n.parse::<usize>().ok().filter(|n| *n > 0).ok_or(format!("--at-once: '{n}' is not a number from 1 on"))?, rest),
        _ => (usual(), scenes),
    };
    if flag != "--out" || scenes.is_empty() {
        return Err(USAGE.into());
    }
    // the pictures go to OUT/NAME, NAME being the scene's folder: two of the same name would write over each other
    let mut names = std::collections::HashSet::new();
    if let Some(s) = scenes.iter().find(|s| !names.insert(Path::new(s.as_str()).file_name())) {
        return Err(format!("film: two scene folders have the same name as {s}: rename one, their pictures would go to the same place"));
    }
    let (out, more) = (Path::new(out), more.get(1..).unwrap_or(&[]));
    if more.iter().any(|a| a == "--ahead") {
        return Err("film: --ahead does not go with a film, nobody fetches its pictures".into());
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let (start, mut failed) = (Instant::now(), Vec::new());
    let mut scenes = scenes.iter();
    let mut next = scenes.next().map(|s| prepare(s, out, more));
    let mut turns: Vec<Turn> = Vec::new();
    let (tell, ended) = mpsc::channel::<(String, std::io::Result<ExitStatus>)>();
    loop {
        while turns.len() < at_once && let Some(shot) = next.take() {
            match shot {
                Ok((name, mut child)) => {
                    // its turn (a process that has already failed takes no line: its exit code tells)
                    let mut line = child.stdin.take().unwrap();
                    let _ = line.write_all(b"go\n");
                    turns.push(Turn { name: name.clone(), since: Instant::now(), _line: line });
                    let tell = tell.clone();
                    std::thread::spawn(move || tell.send((name, child.wait())));
                }
                Err(e) if crate::room::full(out) => return Err(crate::room::sentence(out, "(os error 28)") + &format!(" The film stopped: {e}")),
                Err(e) => {
                    println!("{e}  FAILED, not started");
                    failed.push(e);
                }
            }
            next = scenes.next().map(|s| prepare(s, out, more));
        }
        if turns.is_empty() {
            break;
        }
        let (name, end) = ended.recv().unwrap();
        let turn = turns.remove(turns.iter().position(|t| t.name == name).unwrap());
        let end = end.map_err(|e| format!("{name}: {e}"))?;
        let ok = end.success();
        // (the shots beside it and the one being prepared see their input close when we end, and end too)
        if end.code() == Some(crate::room::FULL_CODE) || !ok && crate::room::full(out) {
            return Err(crate::room::sentence(&out.join(&name), "(os error 28)") + " The film stopped at this shot.");
        }
        println!("{name} {:.2} s{}", turn.since.elapsed().as_secs_f64(), if ok { "" } else { "  FAILED, see its log" });
        if !ok {
            failed.push(name);
        }
    }
    println!("film {:.2} s", start.elapsed().as_secs_f64());
    if failed.is_empty() { Ok(()) } else { Err(format!("failed: {}", failed.join(" "))) }
}
