//! Writes finished pictures to the disk: four threads turn them into JPEG, EXR or raw files while the GPU goes on with the next ones.
//! In: a queue of at most 8 pictures. Out: the files, each under its real name only when it is whole. The first error (a full disk) stops the run.
use super::*;

/// a finished picture on its way to the disk: the JPEG's path, width, height, the 8-bit picture, whether left and right are changed over, the linear picture (--exr)
pub(super) type Job = (PathBuf, u32, u32, Arc<gpu::Lent>, bool, Option<Vec<f32>>);
type Writers = Vec<std::thread::JoinHandle<Result<(), String>>>;

pub(super) fn writers(o: &Opts) -> (mpsc::SyncSender<Job>, Arc<crate::room::Broken>, Writers) {
    // writer threads (JPEG 95 / EXR)
    // a bounded queue: at most 8 frames wait for the writers (memory stays flat on long runs)
    let (tx, rx) = mpsc::sync_channel::<Job>(8);
    let rx = Arc::new(Mutex::new(rx));
    let broken = Arc::new(crate::room::Broken::default()); // The first writer's error stops everything
    let (raw, no_jpeg) = (o.raw, o.no_jpeg);
    let writers: Vec<_> = (0..4)
        .map(|_| {
            let (rx, broken) = (rx.clone(), broken.clone());
            std::thread::spawn(move || -> Result<(), String> {
                let write = || -> Result<(), String> { loop {
                    let job = rx.lock().unwrap().recv();
                    let Ok((p, w, h, out, mirror, lin)) = job else { return Ok(()) };
                    if broken.get().is_some() {
                        return Ok(());
                    }
                    // (a picture that could not be finished does not stay behind)
                    let cut = |p: &std::path::Path, e: String| {
                        let _ = std::fs::remove_file(p);
                        crate::room::sentence(p, e)
                    };
                    let tj = Instant::now();
                    let mut rgb = vec![0u8; (w * h * 3) as usize];
                    let row = |d: &mut [u8], s: &mut dyn Iterator<Item = &[u8; 4]>| d.chunks_exact_mut(3).zip(s).for_each(|(d, s)| d.copy_from_slice(&s[..3]));
                    for (d, s) in rgb.chunks_exact_mut(w as usize * 3).zip(Gpu::read::<[u8; 4]>(&out, (w * h) as usize).chunks_exact(w as usize)) {
                        if mirror { row(d, &mut s.iter().rev()) } else { row(d, &mut s.iter()) }
                    }
                    drop(out);
                    // (every file has another name until it is whole, so a run that is stopped leaves no half picture)
                    if raw {
                        let (to, part) = (p.with_extension("rgb"), p.with_extension("rgb.part"));
                        std::fs::write(&part, &rgb).map_err(|e| cut(&part, e.to_string()))?;
                        std::fs::rename(&part, &to).map_err(|e| cut(&part, e.to_string()))?;
                    }
                    if !no_jpeg {
                        let part = p.with_extension("jpg.part");
                        let f = std::fs::File::create(&part).map_err(|e| crate::room::sentence(&p, e))?;
                        let mut bw = std::io::BufWriter::new(f);
                        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bw, 95).encode(&rgb, w, h, image::ExtendedColorType::Rgb8).map_err(|e| cut(&part, e.to_string()))?;
                        std::io::Write::flush(&mut bw).map_err(|e| cut(&part, e.to_string()))?; // a drop would hide a full disk
                        std::fs::rename(&part, &p).map_err(|e| cut(&part, e.to_string()))?;
                    }
                    if crate::prof::on() {
                        crate::prof::JPEG_US.fetch_add(tj.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                        crate::prof::JPEG_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if let Some(lin) = lin {
                        // (under another name until it is whole: whoever waits for the file never reads half of it)
                        let (pe, part) = (p.with_extension("exr"), p.with_extension("exr.part"));
                        exr::prelude::write_rgba_file(&part, w as usize, h as usize, |x, y| {
                            let i = (y * w as usize + x) * 4;
                            (lin[i], lin[i + 1], lin[i + 2], 1.0f32)
                        })
                        .map_err(|e| cut(&part, e.to_string()))?;
                        std::fs::rename(&part, &pe).map_err(|e| crate::room::sentence(&pe, e))?;
                    }
                } };
                let r = write();
                if let Err(e) = &r {
                    broken.set(e.clone());
                }
                r
            })
        })
        .collect();
    drop(rx); // (the writers alone hold it: without them `send` fails instead of waiting for ever)
    (tx, broken, writers)
}
