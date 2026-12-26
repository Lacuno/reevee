//! Room for the pictures: what happens when the disk is full, and `--ahead`: how many finished pictures may wait for the one who fetches them.
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// the exit code for a full disk (`film` stops at it: the next shot would fail as well)
pub const FULL_CODE: i32 = 28;
const FULL: &str = "The disk is full";

/// What a user reads when `path` could not be written.
pub fn sentence(path: &Path, e: impl std::fmt::Display) -> String {
    let e = e.to_string();
    if e.contains("(os error 28)") || e.contains("No space left") {
        format!("{FULL}: {} could not be written. The pictures finished before it are whole.", path.display())
    } else {
        format!("{} could not be written: {e}", path.display())
    }
}

/// The program's end after an error. (Not `eprintln!`: that panics when nobody reads, or when the messages go to a file on the full disk.)
pub fn end(e: &str) -> ! {
    let _ = writeln!(std::io::stderr(), "error: {e}");
    std::process::exit(if e.starts_with(FULL) { FULL_CODE } else { 1 })
}

/// Messages that cannot be written stop the program (println! panics then): with a sentence, and at once.
pub fn watch_messages() {
    let usual = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        let what = p.payload().downcast_ref::<String>().map_or("", |s| s.as_str());
        if what.starts_with("failed printing to") {
            end(&if what.contains("(os error 28)") { format!("{FULL}: the messages could not be written.") } else { "nobody reads the messages any more, stopped".into() })
        }
        usual(p)
    }));
}

/// Is the disk of this folder full? (Tried with 1 MB.)
pub fn full(dir: &Path) -> bool {
    let p = dir.join(format!(".reevee_room_{}", std::process::id()));
    let r = std::fs::File::create(&p).and_then(|mut f| f.write_all(&[1u8; 1 << 20]).and_then(|_| f.sync_all()));
    let _ = std::fs::remove_file(&p);
    r.is_err_and(|e| e.raw_os_error() == Some(28))
}

/// The first error of a writer thread. All others see it: the writers stop, the main thread draws no further picture.
#[derive(Default)]
pub struct Broken(Mutex<Option<String>>);
impl Broken {
    pub fn set(&self, e: String) {
        self.0.lock().unwrap().get_or_insert(e);
    }
    pub fn get(&self) -> Option<String> {
        self.0.lock().unwrap().clone()
    }
}

/// How many pictures have been fetched: one line on the standard input for each (--ahead).
static FETCHED: Mutex<usize> = Mutex::new(0);
static BELL: Condvar = Condvar::new();

/// Counts the lines; when the input closes, the one who started us is gone, and so are we.
pub fn listen() {
    std::thread::spawn(|| {
        let mut input = std::io::stdin().lock();
        let mut line = Vec::new();
        while input.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
            line.clear();
            *FETCHED.lock().unwrap() += 1;
            BELL.notify_all();
        }
        end("--hold: the process that started this one is gone, stopped")
    });
}

/// Waits until picture `n` (from 0) is less than `ahead` pictures in front of what has been fetched.
pub fn wait_for_turn(n: usize, ahead: usize, broken: &Broken) {
    let mut got = FETCHED.lock().unwrap();
    while n.saturating_sub(*got) >= ahead && broken.get().is_none() {
        got = BELL.wait_timeout(got, Duration::from_millis(200)).unwrap().0;
    }
}
