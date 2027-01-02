//! Writes finished pictures to the disk: four threads turn them into JPEG, EXR or raw files while the GPU goes on with
//! the next ones. Every file has another name until it is whole, so a run that is stopped leaves no half picture, and
//! whoever waits for a file never reads half of it. The first error (a full disk) stops the run.
use super::*;
use crate::fetched_pictures::WriteError;
use std::path::Path;

const WRITER_THREADS: usize = 4;
/// So many pictures may wait for the writers: memory stays flat on long runs.
const QUEUE_LENGTH: usize = 8;

/// A finished picture on its way to the disk.
pub(super) struct PictureToWrite {
    /// of the JPEG; the other files lie beside it
    pub(super) jpeg_path: PathBuf,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) eight_bit_picture: Arc<gpu::LentBuffer>,
    /// with --exr: before the view transform
    pub(super) linear_picture: Option<Vec<[f32; 4]>>,
    /// left and right are changed over
    pub(super) is_mirrored: bool,
}

type WriteResult = Result<(), String>;

pub(super) struct PictureWriters<'a> {
    options: &'a Options,
    picture_queue: mpsc::SyncSender<PictureToWrite>,
    write_error: Arc<WriteError>,
    writer_threads: Vec<std::thread::JoinHandle<WriteResult>>,
    /// Finished pictures that wait for one before them in the film, if somebody fetches them in its order.
    waiting_pictures: std::collections::HashMap<i32, PictureToWrite>,
    sent_picture_count: usize,
}

impl<'a> PictureWriters<'a> {
    pub(super) fn start(options: &'a Options) -> PictureWriters<'a> {
        let (picture_queue, picture_receiver) = mpsc::sync_channel::<PictureToWrite>(QUEUE_LENGTH);
        // (the threads alone hold it: without them `send_to_gpu` fails instead of waiting for ever)
        let picture_receiver = Arc::new(Mutex::new(picture_receiver));
        let write_error = Arc::new(WriteError::default());
        let (writes_raw, writes_jpeg) = (options.writes_raw, !options.skips_jpeg);
        let writer_threads = (0..WRITER_THREADS)
            .map(|_| {
                let (picture_receiver, write_error) = (picture_receiver.clone(), write_error.clone());
                std::thread::spawn(move || {
                    let write_result = write_pictures(&picture_receiver, &write_error, writes_raw, writes_jpeg);
                    if let Err(error) = &write_result {
                        write_error.set(error.clone());
                    }
                    write_result
                })
            })
            .collect();
        PictureWriters {
            options,
            picture_queue,
            write_error,
            writer_threads,
            waiting_pictures: Default::default(),
            sent_picture_count: 0,
        }
    }

    pub(super) fn have_failed(&self) -> bool {
        self.write_error.get().is_some()
    }

    /// Waits until picture `number` (from 0) is less than --ahead pictures in front of what has been fetched.
    pub(super) fn wait_for_turn(&self, picture_index: usize) {
        crate::fetched_pictures::wait_until_wanted(
            picture_index,
            self.options.unfetched_picture_limit,
            &self.write_error,
        );
    }

    /// Hands a picture over, or keeps it until those before it in the film are done. Out: false if the writers have
    /// failed.
    pub(super) fn send(&mut self, frame_number: i32, picture: PictureToWrite, picture_order: &PictureOrder) -> bool {
        if !picture_order.writes_in_film_order {
            return self.picture_queue.send(picture).is_ok();
        }
        self.waiting_pictures.insert(frame_number, picture);
        while let Some(next_picture) = picture_order
            .frame_numbers_in_film_order
            .get(self.sent_picture_count)
            .and_then(|frame_number| self.waiting_pictures.remove(frame_number))
        {
            self.wait_for_turn(self.sent_picture_count);
            if self.have_failed() || self.picture_queue.send(next_picture).is_err() {
                return false;
            }
            self.sent_picture_count += 1;
        }
        true
    }

    /// Waits for the last files.
    pub(super) fn finish(self) -> WriteResult {
        drop(self.picture_queue);
        let mut last_error = None;
        for writer_thread in self.writer_threads {
            if let Err(error) = writer_thread.join().unwrap_or(Err("writer thread panicked".into())) {
                last_error = Some(error);
            }
        }
        self.write_error.get().or(last_error).map_or(Ok(()), Err)
    }
}

/// What one thread does.
fn write_pictures(
    picture_receiver: &Mutex<mpsc::Receiver<PictureToWrite>>,
    write_error: &WriteError,
    writes_raw: bool,
    writes_jpeg: bool,
) -> WriteResult {
    loop {
        let next_picture = picture_receiver.lock().unwrap().recv();
        let Ok(PictureToWrite {
            jpeg_path,
            width,
            height,
            eight_bit_picture,
            linear_picture,
            is_mirrored,
        }) = next_picture
        else {
            return Ok(());
        };
        if write_error.get().is_some() {
            return Ok(());
        }
        let started_at = Instant::now();
        let colors = colors_without_alpha(&eight_bit_picture, width, height, is_mirrored);
        drop(eight_bit_picture);
        if writes_raw {
            write_raw(&jpeg_path, &colors)?;
        }
        if writes_jpeg {
            write_jpeg(&jpeg_path, &colors, width, height)?;
        }
        if crate::profiler::is_on() {
            use std::sync::atomic::Ordering::Relaxed;
            crate::profiler::JPEG_MICROSECONDS.fetch_add(started_at.elapsed().as_micros() as u64, Relaxed);
            crate::profiler::JPEG_COUNT.fetch_add(1, Relaxed);
        }
        if let Some(linear_picture) = linear_picture {
            write_exr(&jpeg_path, &linear_picture, width as usize, height as usize)?;
        }
    }
}

/// A picture that could not be finished does not stay behind.
fn remove_unfinished(unfinished_file: &Path, error: impl std::fmt::Display) -> String {
    let _ = std::fs::remove_file(unfinished_file);
    crate::disk_full::could_not_write(unfinished_file, error)
}

/// The picture without its fourth channel.
fn colors_without_alpha(eight_bit_picture: &GpuBuffer, width: u32, height: u32, is_mirrored: bool) -> Vec<u8> {
    let copy_row = |target_row: &mut [u8], source_row: &mut dyn Iterator<Item = &[u8; 4]>| {
        target_row
            .chunks_exact_mut(3)
            .zip(source_row)
            .for_each(|(target_row, source_row)| target_row.copy_from_slice(&source_row[..3]))
    };
    let mut colors = vec![0u8; (width * height * 3) as usize];
    let pixels = Gpu::read_buffer::<[u8; 4]>(eight_bit_picture, (width * height) as usize);
    for (target_row, source_row) in colors
        .chunks_exact_mut(width as usize * 3)
        .zip(pixels.chunks_exact(width as usize))
    {
        if is_mirrored {
            copy_row(target_row, &mut source_row.iter().rev());
        } else {
            copy_row(target_row, &mut source_row.iter());
        }
    }
    colors
}

fn write_raw(jpeg_path: &Path, colors: &[u8]) -> WriteResult {
    let (finished_file, unfinished_file) = (jpeg_path.with_extension("rgb"), jpeg_path.with_extension("rgb.part"));
    std::fs::write(&unfinished_file, colors).map_err(|error| remove_unfinished(&unfinished_file, error))?;
    std::fs::rename(&unfinished_file, &finished_file).map_err(|error| remove_unfinished(&unfinished_file, error))
}

fn write_jpeg(jpeg_path: &Path, colors: &[u8], width: u32, height: u32) -> WriteResult {
    const QUALITY: u8 = 95;
    let unfinished_file = jpeg_path.with_extension("jpg.part");
    let jpeg_file =
        std::fs::File::create(&unfinished_file).map_err(|error| crate::disk_full::could_not_write(jpeg_path, error))?;
    let mut jpeg_file = std::io::BufWriter::new(jpeg_file);
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_file, QUALITY)
        .encode(colors, width, height, image::ExtendedColorType::Rgb8)
        .map_err(|error| remove_unfinished(&unfinished_file, error))?;
    // (a drop would hide a full disk)
    std::io::Write::flush(&mut jpeg_file).map_err(|error| remove_unfinished(&unfinished_file, error))?;
    std::fs::rename(&unfinished_file, jpeg_path).map_err(|error| remove_unfinished(&unfinished_file, error))
}

fn write_exr(jpeg_path: &Path, linear_picture: &[[f32; 4]], width: usize, height: usize) -> WriteResult {
    let (finished_file, unfinished_file) = (jpeg_path.with_extension("exr"), jpeg_path.with_extension("exr.part"));
    exr::prelude::write_rgba_file(&unfinished_file, width, height, |x, y| {
        let [red, green, blue, _] = linear_picture[y * width + x];
        (red, green, blue, 1.0f32)
    })
    .map_err(|error| remove_unfinished(&unfinished_file, error))?;
    std::fs::rename(&unfinished_file, &finished_file)
        .map_err(|error| crate::disk_full::could_not_write(&finished_file, error))
}
