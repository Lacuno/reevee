//! Puts the shader's parts (the numbered files of shaders/, one text in the order of their numbers) together as
//! reevee.metal and compiles it to a metallib at build time with the Metal Toolchain (xcrun metal). Without the
//! toolchain the build still succeeds: an empty metallib is embedded and the shaders compile at startup, and this
//! script runs again on every build until the toolchain is there (so installing it later takes effect).
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=build.rs");
    let out = std::env::var("OUT_DIR").unwrap();
    let src = format!("{out}/reevee.metal");
    let mut parts: Vec<_> = std::fs::read_dir("shaders")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(|c: char| c.is_ascii_digit())
        })
        .collect();
    parts.sort();
    // (#line: the compiler's messages name the part and its line)
    let text: String = parts
        .iter()
        .map(|p| format!("#line 1 \"{}\"\n{}", p.display(), std::fs::read_to_string(p).unwrap()))
        .collect();
    std::fs::write(&src, text).unwrap();
    let air = format!("{out}/reevee.air");
    let lib = format!("{out}/reevee.metallib");
    // Ok(()), or what the tool said
    let run = |args: &[&str]| -> Result<(), String> {
        match Command::new("xcrun").args(args).output() {
            Ok(o) if o.status.success() => Ok(()),
            Ok(o) => Err(String::from_utf8_lossy(&o.stderr).into_owned()),
            Err(e) => Err(e.to_string()),
        }
    };
    let have_tool = run(&["-sdk", "macosx", "metal", "--version"]).is_ok();
    if have_tool {
        // the toolchain works, so a failure here is an error in the shader: stop the build and show it
        for args in [
            &[
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-mmacosx-version-min=15.0",
                "-O3",
                "-c",
                &src,
                "-o",
                &air,
            ][..],
            &["-sdk", "macosx", "metallib", &air, "-o", &lib][..],
        ] {
            if let Err(e) = run(args) {
                eprintln!("{e}");
                panic!("the shaders do not compile (the compiler's message is above)");
            }
        }
    } else {
        std::fs::write(&lib, b"").unwrap();
        println!("cargo:warning=The Metal Toolchain is missing: Reevee will compile its shaders at startup.");
        println!(
            "cargo:warning=Install it once with:  xcodebuild -downloadComponent MetalToolchain   then run cargo build again."
        );
        // a path that never exists: Cargo then reruns this script on every build, until the offline compile works
        println!("cargo:rerun-if-changed={out}/metal-toolchain-missing");
    }
}
