//! `--hold` and `--ahead`: the program that started this one says on the standard input how many pictures it has
//! fetched, and only so many finished ones may wait for it.
use std::io::BufRead;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// One line on the standard input for each.
static FETCHED_COUNT: Mutex<usize> = Mutex::new(0);
static COUNT_CHANGED: Condvar = Condvar::new();

/// The first error of a writer thread. All others see it: the writers stop, the main thread draws no further picture.
#[derive(Default)]
pub struct WriteError(Mutex<Option<String>>);

impl WriteError {
    pub fn set(&self, error: String) {
        self.0.lock().unwrap().get_or_insert(error);
    }

    pub fn get(&self) -> Option<String> {
        self.0.lock().unwrap().clone()
    }
}

/// Counts the lines from now on. When the input closes, the one who started us is gone, and we end too.
pub fn count_fetched_pictures() {
    std::thread::spawn(|| {
        let mut input = std::io::stdin().lock();
        let mut line = Vec::new();
        while input.read_until(b'\n', &mut line).is_ok_and(|bytes| bytes > 0) {
            line.clear();
            *FETCHED_COUNT.lock().unwrap() += 1;
            COUNT_CHANGED.notify_all();
        }
        crate::disk_full::end_with_error("--hold: the process that started this one is gone, stopped")
    });
}

/// Waits until this picture (from 0) is less than `most_pictures_ahead` pictures in front of what has been fetched.
pub fn wait_until_wanted(picture_index: usize, most_pictures_ahead: usize, write_error: &WriteError) {
    let mut fetched_count = FETCHED_COUNT.lock().unwrap();
    while picture_index.saturating_sub(*fetched_count) >= most_pictures_ahead && write_error.get().is_none() {
        fetched_count = COUNT_CHANGED
            .wait_timeout(fetched_count, Duration::from_millis(200))
            .unwrap()
            .0;
    }
}
