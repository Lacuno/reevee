//! `--debug id` stores what each pixel hits in the linear picture. Without `--exr` that buffer once had room for a
//! single pixel, and the kernel wrote past its end: the picture then showed whatever lay there. So the picture must be
//! the same with and without `--exr`, and in every run. Needs the GPU, a few small pictures:
//! python3 -I ../tools/gpu_alone.py --wait 3600 -- cargo test --release --offline --test debug_id
//! REEVEE=/path/of/another/program tests that one instead.
use std::path::{Path, PathBuf};
use std::process::Command;

struct TestFolder(PathBuf);

impl Drop for TestFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_renderer(arguments: &[&str]) {
    let program = std::env::var("REEVEE").map_or(env!("CARGO_BIN_EXE_reevee").into(), PathBuf::from);
    let output = Command::new(program).args(arguments).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

/// The JPEG of frame 1 with `--debug id` and these further options.
fn picture_of_ids(scene: &Path, pictures: &Path, more_options: &[&str]) -> Vec<u8> {
    let mut arguments = vec![
        "render",
        "--scene",
        scene.to_str().unwrap(),
        "--out",
        pictures.to_str().unwrap(),
    ];
    arguments.extend(["--res", "320x192", "--frames", "1", "--debug", "id"]);
    arguments.extend(["--bounces", "1", "--cache-rays", "16", "--cache-rays2", "16"]);
    arguments.extend(more_options);
    run_renderer(&arguments);
    std::fs::read(pictures.join("frame.0001.jpg")).unwrap()
}

#[test]
fn picture_of_ids_is_the_same_with_and_without_exr() {
    let folder = TestFolder(std::env::temp_dir().join(format!("reevee_debug_id_{}", std::process::id())));
    let scene = folder.0.join("scene");
    run_renderer(&["testscene", "--out", scene.to_str().unwrap()]);
    let with_exr = picture_of_ids(&scene, &folder.0.join("with_exr"), &["--exr"]);
    for run in 1..=3 {
        let without_exr = picture_of_ids(&scene, &folder.0.join(format!("run{run}")), &[]);
        assert!(without_exr == with_exr, "run {run} without --exr shows another picture");
    }
}
