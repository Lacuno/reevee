//! What happens when the disk is full, and how the program ends after an error.
use std::io::Write;
use std::path::Path;

/// The exit code for a full disk. (`film` stops at it: the next shot would fail as well.)
pub const DISK_FULL_EXIT_CODE: i32 = 28;
const DISK_FULL_MESSAGE: &str = "The disk is full";
/// macOS' number for it.
const NO_SPACE_LEFT: i32 = 28;

/// What a user reads when a file could not be written.
pub fn could_not_write(path: &Path, error: impl std::fmt::Display) -> String {
    let error = error.to_string();
    if error.contains("(os error 28)") || error.contains("No space left") {
        disk_full_message(path)
    } else {
        format!("{} could not be written: {error}", path.display())
    }
}

pub fn disk_full_message(path: &Path) -> String {
    format!(
        "{DISK_FULL_MESSAGE}: {} could not be written. The pictures finished before it are whole.",
        path.display()
    )
}

/// The program's end after an error. (Not with `eprintln!`: that panics when nobody reads, or when the messages go to a
/// file on the full disk.)
pub fn end_with_error(error: &str) -> ! {
    let _ = writeln!(std::io::stderr(), "error: {error}");
    std::process::exit(if error.starts_with(DISK_FULL_MESSAGE) {
        DISK_FULL_EXIT_CODE
    } else {
        1
    })
}

/// From now on messages that cannot be written stop the program with a sentence, and at once. (`println!` panics then.)
pub fn end_when_messages_fail() {
    let usual_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let reason = panic_info
            .payload()
            .downcast_ref::<String>()
            .map_or("", |reason| reason.as_str());
        if reason.starts_with("failed printing to") {
            end_with_error(&if reason.contains("(os error 28)") {
                format!("{DISK_FULL_MESSAGE}: the messages could not be written.")
            } else {
                "nobody reads the messages any more, stopped".into()
            })
        }
        usual_hook(panic_info)
    }));
}

/// Is the disk of this folder full? (Tried with 1 MB.)
pub fn is_disk_full(folder: &Path) -> bool {
    let test_file = folder.join(format!(".reevee_room_{}", std::process::id()));
    let write_result = std::fs::File::create(&test_file).and_then(|mut file| {
        file.write_all(&[1u8; 1 << 20])?;
        file.sync_all()
    });
    let _ = std::fs::remove_file(&test_file);
    write_result.is_err_and(|error| error.raw_os_error() == Some(NO_SPACE_LEFT))
}
