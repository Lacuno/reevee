//! `reevee film`: a film's shots, each in a process of its own (`reevee render --hold`), so many at once on the GPU
//! (--at-once). While they render, the next one already reads its scene, compiles its shaders and prepares what needs
//! no GPU, then waits for its turn: that is most of a shot's start. One shot alone leaves the GPU idle while its CPU
//! part works and between its passes; a second one fills that.
use crate::disk_full::{DISK_FULL_EXIT_CODE, disk_full_message, is_disk_full};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::Instant;

const FILM_USAGE: &str = "film: --out DIR [--at-once N] SCENE... [-- render options]";

struct FilmOptions<'a> {
    output_folder: &'a Path,
    shots_at_once: usize,
    scene_folders: &'a [String],
    /// for every `render`
    render_options: &'a [String],
}

/// --out DIR, --at-once N, the scenes' folders, then after `--` options for every `render`. A shot that fails is
/// reported, and the film goes on.
pub fn run_film(arguments: &[String]) -> Result<(), String> {
    let film_options = read_options(arguments)?;
    let output_folder = film_options.output_folder;
    std::fs::create_dir_all(output_folder).map_err(|error| format!("{}: {error}", output_folder.display()))?;
    let started_at = Instant::now();
    let mut failed_shots = Vec::new();
    let mut waiting_scenes = film_options.scene_folders.iter();
    let mut prepare_next = || waiting_scenes.next().map(|scene| prepare_shot(scene, &film_options));
    let mut next_shot = prepare_next();
    let mut running_shots: Vec<RunningShot> = Vec::new();
    let (end_sender, end_receiver) = mpsc::channel::<(String, std::io::Result<ExitStatus>)>();
    loop {
        while running_shots.len() < film_options.shots_at_once
            && let Some(prepare_result) = next_shot.take()
        {
            match prepare_result {
                Ok(shot) => running_shots.push(start_shot(shot, end_sender.clone())),
                Err(error) if is_disk_full(output_folder) => {
                    return Err(format!(
                        "{} The film stopped: {error}",
                        disk_full_message(output_folder)
                    ));
                }
                Err(error) => {
                    println!("{error}  FAILED, not started");
                    failed_shots.push(error);
                }
            }
            next_shot = prepare_next();
        }
        if running_shots.is_empty() {
            break;
        }
        let (shot_name, exit_status) = end_receiver.recv().unwrap();
        let running_index = running_shots
            .iter()
            .position(|shot| shot.shot_name == shot_name)
            .unwrap();
        let shot = running_shots.remove(running_index);
        let exit_status = exit_status.map_err(|error| format!("{shot_name}: {error}"))?;
        // (the shots beside it and the one being prepared see their input close when we end, and end too)
        if exit_status.code() == Some(DISK_FULL_EXIT_CODE) || !exit_status.success() && is_disk_full(output_folder) {
            let message = disk_full_message(&output_folder.join(&shot_name));
            return Err(format!("{message} The film stopped at this shot."));
        }
        let failure_note = if exit_status.success() {
            ""
        } else {
            "  FAILED, see its log"
        };
        println!(
            "{shot_name} {:.2} s{failure_note}",
            shot.started_at.elapsed().as_secs_f64()
        );
        if !exit_status.success() {
            failed_shots.push(shot_name);
        }
    }
    println!("film {:.2} s", started_at.elapsed().as_secs_f64());
    if failed_shots.is_empty() {
        Ok(())
    } else {
        Err(format!("failed: {}", failed_shots.join(" ")))
    }
}

fn read_options(arguments: &[String]) -> Result<FilmOptions<'_>, String> {
    let separator_index = arguments.iter().position(|argument| argument == "--");
    let (film_arguments, arguments_for_render) = arguments.split_at(separator_index.unwrap_or(arguments.len()));
    let [out_flag, output_folder, film_options @ ..] = film_arguments else {
        return Err(FILM_USAGE.into());
    };
    let (shots_at_once, scene_folders) = match film_options {
        [flag, shots_text, scenes @ ..] if flag == "--at-once" => {
            let shots = shots_text.parse::<usize>().ok().filter(|shots| *shots > 0);
            (
                shots.ok_or(format!("--at-once: '{shots_text}' is not a number from 1 on"))?,
                scenes,
            )
        }
        _ => (usual_shots_at_once(), film_options),
    };
    if out_flag != "--out" || scene_folders.is_empty() {
        return Err(FILM_USAGE.into());
    }
    // the pictures go to OUT/NAME, NAME being the scene's folder: two of the same name would write over each other
    let mut scene_names: HashSet<Option<&OsStr>> = HashSet::new();
    if let Some(scene) = scene_folders
        .iter()
        .find(|&scene| !scene_names.insert(Path::new(scene).file_name()))
    {
        return Err(format!(
            "film: two scene folders have the same name as {scene}: rename one, their pictures would go to the same \
             place"
        ));
    }
    let render_options = arguments_for_render.get(1..).unwrap_or(&[]);
    if render_options.iter().any(|option| option == "--ahead") {
        return Err("film: --ahead does not go with a film, nobody fetches its pictures".into());
    }
    Ok(FilmOptions {
        output_folder: Path::new(output_folder),
        shots_at_once,
        scene_folders,
        render_options,
    })
}

/// Two where there is memory for them. Measured on a film at 2560x1440 with --tween 16: a shot takes up to 16 GB, two
/// and the one being prepared up to 32 GB. So two only from 48 GB on; below that --at-once 2 may still do for smaller
/// pictures or scenes.
fn usual_shots_at_once() -> usize {
    const ENOUGH_FOR_TWO: u64 = 48 << 30;
    let sysctl_answer = Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok());
    let memory_byte_count = sysctl_answer
        .and_then(|text| text.trim().parse::<u64>().ok())
        .unwrap_or(0);
    if memory_byte_count >= ENOUGH_FOR_TWO { 2 } else { 1 }
}

/// A shot that gets ready, or waits for its turn.
struct PreparedShot {
    shot_name: String,
    process: Child,
}

/// Starts a shot's process; it prepares itself and waits. Its output goes to OUT/SHOT.log.
fn prepare_shot(scene_folder: &str, film_options: &FilmOptions) -> Result<PreparedShot, String> {
    let shot_name = Path::new(scene_folder)
        .file_name()
        .ok_or(format!("{scene_folder}: not a scene's folder"))?
        .to_string_lossy()
        .into_owned();
    let log_file = std::fs::File::create(film_options.output_folder.join(format!("{shot_name}.log")))
        .map_err(|error| format!("{shot_name}.log: {error}"))?;
    let log_for_errors = log_file.try_clone().map_err(|error| error.to_string())?;
    let this_program = std::env::current_exe().map_err(|error| error.to_string())?;
    let process = Command::new(this_program)
        .args(["render", "--scene", scene_folder, "--hold", "--out"])
        .arg(film_options.output_folder.join(&shot_name))
        .args(film_options.render_options)
        .stdin(Stdio::piped())
        .stdout(log_file)
        .stderr(log_for_errors)
        .spawn()
        .map_err(|error| format!("{scene_folder}: {error}"))?;
    Ok(PreparedShot { shot_name, process })
}

struct RunningShot {
    shot_name: String,
    started_at: Instant,
    /// stays open until the shot is done: when it closes, the shot stops (fetched_pictures.rs)
    _input: ChildStdin,
}

fn start_shot(shot: PreparedShot, end_sender: mpsc::Sender<(String, std::io::Result<ExitStatus>)>) -> RunningShot {
    let PreparedShot { shot_name, mut process } = shot;
    let mut process_input = process.stdin.take().unwrap();
    // (a process that has already failed takes no line: its exit code tells)
    let _ = process_input.write_all(b"go\n");
    let name_to_tell = shot_name.clone();
    std::thread::spawn(move || end_sender.send((name_to_tell, process.wait())));
    RunningShot {
        shot_name,
        started_at: Instant::now(),
        _input: process_input,
    }
}
