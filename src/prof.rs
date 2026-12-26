//! The profiler (`--profile FILE.json`): where the wall time of a run goes. The main thread is one line of time, cut into pieces
//! without a gap: CPU phases (`phase`), and for every command buffer the wait for it (`run`), which is divided into the
//! GPU's own passes (Metal timestamps at the start and end of every encoder; Apple GPUs sample at pass boundaries only) and the rest,
//! "waiting" (the GPU was not working on this command buffer). Off: one atomic load per call and the same Metal calls as before.
//! `--profile-counts` compiles the shaders with counters (ZN_COUNT) and counts rays; such a run is slower, its times mean nothing.
use crate::gpu::{Buf, Cmd, Gpu};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);
static COUNT: AtomicBool = AtomicBool::new(false);
static P: Mutex<Option<Prof>> = Mutex::new(None);
/// JPEG work on the writer threads, in microseconds (beside the main thread, so not a part of the sum)
pub static JPEG_US: AtomicU64 = AtomicU64::new(0);
pub static JPEG_N: AtomicU64 = AtomicU64::new(0);

const NSAMP: usize = 512;
/// ZN_COUNT's counters, in the shader's order (zn_count in the shaders)
pub const COUNTERS: [&str; 10] = ["sun", "lamp", "sky and bounce visibility", "camera", "reflection or bounce", "second any-hit walk", "pane query", "tiebreak query", "enclosure and placing", "touch test"];

struct Prof {
    start: Instant,
    last: Instant,
    frame: i32,
    phase: String,
    sub: String,
    /// (frame, kind, name) -> (ms, how often)
    parts: BTreeMap<(i32, &'static str, String), (f64, u32)>,
    counts: BTreeMap<(i32, String), Vec<u64>>,
    classes: BTreeMap<i32, serde_json::Value>,
    names: BTreeMap<usize, &'static str>,
    csb: Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    ns_per_tick: f64,
    pending: Vec<(String, usize)>,
    used: usize,
    cbuf: Option<Buf>,
    mismatch: (f64, f64),
    bad: u32,
}
// Metal objects are used from the main thread only
unsafe impl Send for Prof {}

pub fn on() -> bool {
    ON.load(Relaxed)
}
pub fn counting() -> bool {
    COUNT.load(Relaxed)
}
fn with<R>(f: impl FnOnce(&mut Prof) -> R) -> Option<R> {
    if !on() { None } else { P.lock().unwrap().as_mut().map(f) }
}

pub fn start(counts: bool) {
    let now = Instant::now();
    *P.lock().unwrap() = Some(Prof {
        start: now, last: now, frame: -1, phase: "start".into(), sub: String::new(), parts: BTreeMap::new(), counts: BTreeMap::new(), classes: BTreeMap::new(), names: BTreeMap::new(),
        csb: None, ns_per_tick: 1.0, pending: vec![], used: 0, cbuf: None, mismatch: (0.0, 0.0), bad: 0,
    });
    ON.store(true, Relaxed);
    COUNT.store(counts, Relaxed);
}

impl Prof {
    fn add(&mut self, kind: &'static str, name: String, ms: f64) {
        let e = self.parts.entry((self.frame, kind, name)).or_default();
        e.0 += ms;
        e.1 += 1;
    }
    fn close(&mut self) {
        let now = Instant::now();
        let ms = (now - self.last).as_secs_f64() * 1e3;
        self.last = now;
        let p = self.phase.clone();
        self.add("cpu", p, ms);
    }
}

/// CPU work from here on is `name`.
pub fn phase(name: &str) {
    with(|p| {
        p.close();
        p.phase = name.into();
    });
}
/// Work inside a phase that is booked under its own name.
pub fn aside<R>(name: &str, f: impl FnOnce() -> R) -> R {
    let old = with(|p| {
        p.close();
        std::mem::replace(&mut p.phase, name.into())
    });
    let r = f();
    with(|p| {
        p.close();
        p.phase = old.unwrap_or_default();
    });
    r
}
/// The frame the time belongs to (-1: the start and the key stage's light).
pub fn frame(f: i32) {
    with(|p| {
        p.close();
        p.frame = f;
    });
}
pub fn cur_frame() -> i32 {
    with(|p| p.frame).unwrap_or(-1)
}
/// A word added to the GPU passes' names (which bounce pass).
pub fn sub(s: impl FnOnce() -> String) {
    with(|p| p.sub = s());
}
pub fn class(v: serde_json::Value) {
    with(|p| {
        let f = p.frame;
        p.classes.insert(f, v);
    });
}
pub fn name(pso: *const ProtocolObject<dyn MTLComputePipelineState>, n: &'static str) {
    with(|p| p.names.insert(pso as *const () as usize, n));
}

/// The sample buffer (timestamps) and, when counting, the counters' buffer; returns the shader's extra lines.
pub fn device(d: &ProtocolObject<dyn MTLDevice>) -> String {
    with(|p| {
        let at = |x| d.supportsCounterSampling(x);
        eprintln!("profile: counter sampling: stage boundary {}, dispatch {}, draw {}, blit {}, tile {}", at(MTLCounterSamplingPoint::AtStageBoundary), at(MTLCounterSamplingPoint::AtDispatchBoundary), at(MTLCounterSamplingPoint::AtDrawBoundary), at(MTLCounterSamplingPoint::AtBlitBoundary), at(MTLCounterSamplingPoint::AtTileDispatchBoundary));
        let sets = d.counterSets();
        let set = sets.iter().flat_map(|s| s.iter()).find(|s| s.name().to_string() == "timestamp");
        if let (Some(set), true) = (set, at(MTLCounterSamplingPoint::AtStageBoundary)) {
            let ds = MTLCounterSampleBufferDescriptor::new();
            ds.setCounterSet(Some(&set));
            ds.setStorageMode(MTLStorageMode::Shared);
            unsafe { ds.setSampleCount(NSAMP) };
            match d.newCounterSampleBufferWithDescriptor_error(&ds) {
                Ok(b) => p.csb = Some(b),
                Err(e) => eprintln!("warn: profile: no sample buffer: {}", e.localizedDescription()),
            }
        }
        if !counting() {
            return String::new();
        }
        let b = d.newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared).expect("buffer alloc");
        unsafe { std::ptr::write_bytes(b.contents().as_ptr() as *mut u8, 0, 256) };
        let s = format!("#define ZN_COUNT {:#x}ul\n", b.gpuAddress());
        p.cbuf = Some(b);
        s
    })
    .unwrap_or_default()
}

/// A compute encoder; profiled: with its start and end stamped.
pub fn encoder(cmd: &Cmd, pso: &ProtocolObject<dyn MTLComputePipelineState>) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
    with(|p| {
        let n = p.names.get(&(pso as *const _ as *const () as usize)).copied().unwrap_or("compute");
        let n = if p.sub.is_empty() { n.to_string() } else { format!("{n} {}", p.sub) };
        let enc = match (&p.csb, p.used + 2 <= NSAMP) {
            (Some(b), true) => {
                let d = MTLComputePassDescriptor::computePassDescriptor();
                let a = unsafe { d.sampleBufferAttachments().objectAtIndexedSubscript(0) };
                a.setSampleBuffer(Some(b));
                unsafe {
                    a.setStartOfEncoderSampleIndex(p.used);
                    a.setEndOfEncoderSampleIndex(p.used + 1);
                }
                p.pending.push((n, p.used));
                p.used += 2;
                cmd.computeCommandEncoderWithDescriptor(&d).unwrap()
            }
            _ => cmd.computeCommandEncoder().unwrap(),
        };
        if let Some(b) = &p.cbuf {
            enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
        enc
    })
    .unwrap_or_else(|| cmd.computeCommandEncoder().unwrap())
}

/// The visibility raster's passes: vertex and fragment stage stamped.
pub fn render_pass(d: &MTLRenderPassDescriptor) {
    with(|p| {
        if let (Some(b), true) = (&p.csb, p.used + 4 <= NSAMP) {
            let a = unsafe { d.sampleBufferAttachments().objectAtIndexedSubscript(0) };
            a.setSampleBuffer(Some(b));
            unsafe {
                a.setStartOfVertexSampleIndex(p.used);
                a.setEndOfVertexSampleIndex(p.used + 1);
                a.setStartOfFragmentSampleIndex(p.used + 2);
                a.setEndOfFragmentSampleIndex(p.used + 3);
            }
            p.pending.push(("visibility raster, vertex".into(), p.used));
            p.pending.push(("visibility raster, pixels".into(), p.used + 2));
            p.used += 4;
        }
    });
}

/// Commits, waits, and books the time. `what` names a command buffer whose encoders carry no stamps.
pub fn run(cmd: &Cmd, what: &'static str) {
    if !on() {
        let foot = crate::book::before();
        cmd.commit();
        cmd.waitUntilCompleted();
        crate::gpu::check(cmd);
        crate::book::after(foot, what);
        return;
    }
    with(|p| p.close());
    cmd.commit();
    cmd.waitUntilCompleted();
    crate::gpu::check(cmd);
    with(|p| {
        let now = Instant::now();
        let wall = (now - p.last).as_secs_f64() * 1e3;
        p.last = now;
        let gpu = (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3;
        let mut iv: Vec<(u64, u64, String)> = Vec::new();
        if let (Some(b), true) = (&p.csb, p.used > 0) {
            if let Some(data) = unsafe { b.resolveCounterRange(NSRange::new(0, p.used)) } {
                let by = data.to_vec();
                let ts: Vec<u64> = by.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                for (n, i) in p.pending.drain(..) {
                    match (ts.get(i), ts.get(i + 1)) {
                        (Some(&a), Some(&b)) if a != u64::MAX && b != u64::MAX && a != 0 && b >= a => iv.push((a, b, n)),
                        _ => p.bad += 1,
                    }
                }
            }
        }
        p.pending.clear();
        p.used = 0;
        let mut names = std::collections::BTreeSet::new();
        let mut booked = 0.0;
        if iv.is_empty() {
            p.add("gpu", what.into(), gpu);
            booked = gpu;
        } else {
            // passes that overlap share the time: each moment goes to the pass that began first
            iv.sort();
            let mut cur = 0u64;
            for (a, b, n) in iv {
                let ms = b.saturating_sub(a.max(cur)) as f64 * p.ns_per_tick * 1e-6;
                cur = cur.max(b);
                booked += ms;
                names.insert(n.clone());
                p.add("gpu", n, ms);
            }
            p.mismatch.0 += booked;
            p.mismatch.1 += gpu;
        }
        p.add("wait", "between the GPU's passes".into(), (gpu - booked).max(0.0));
        p.add("wait", "for the GPU to begin and to report back".into(), wall - booked.max(gpu));
        if let Some(b) = &p.cbuf {
            let c = Gpu::bytes_mut(b, 256);
            let v: Vec<u64> = c.chunks_exact(4).take(COUNTERS.len()).map(|x| u32::from_le_bytes(x.try_into().unwrap()) as u64).collect();
            c.fill(0);
            let key = (p.frame, names.into_iter().filter(|n| !n.starts_with("visibility")).collect::<Vec<_>>().join(" + "));
            let e = p.counts.entry(key).or_insert_with(|| vec![0; COUNTERS.len()]);
            e.iter_mut().zip(&v).for_each(|(a, b)| *a += b);
        }
    });
}

thread_local! { static SENT: std::cell::RefCell<Vec<(Cmd, Vec<Buf>)>> = const { std::cell::RefCell::new(Vec::new()) }; }
/// Commits without waiting. The queue runs its command buffers in their order and Metal tracks what one writes and the next one reads, so only the CPU
/// has to wait, and only where it reads or overwrites something itself: every `run` waits for all that was sent before it, `sent_ms` for the rest. (A wait costs
/// 0.3 to 1 ms in which the GPU stands still; a picture with mixed light had ten of them.) Profiled: as `run`, or the passes could not be told apart.
pub fn send(cmd: &Cmd, what: &'static str) {
    send_with(cmd, what, vec![])
}
/// `held`: buffers that only a descriptor names, kept until the GPU is done.
pub fn send_with(cmd: &Cmd, what: &'static str, held: Vec<Buf>) {
    if on() || crate::book::level() > 3 { run(cmd, what) } else { cmd.commit() }
    SENT.with_borrow_mut(|v| v.push((cmd.clone(), held)));
}
/// Waits for all that was sent; the GPU ms it took since the last call.
pub fn sent_ms() -> f64 {
    let v = SENT.take();
    if let Some((c, _)) = v.last() { c.waitUntilCompleted() }
    v.iter().map(|(c, _)| crate::gpu::gpu_ms(c)).sum()
}

pub fn finish(path: &std::path::Path, info: serde_json::Value) -> Result<(), String> {
    let v = with(|p| {
        p.close();
        let wall = p.start.elapsed().as_secs_f64() * 1e3;
        let sum: f64 = p.parts.values().map(|x| x.0).sum();
        serde_json::json!({
            "info": info, "run_ms": wall, "sum_ms": sum, "counting": counting(),
            "gpu_check": { "stamps_ms": p.mismatch.0, "command_buffers_ms": p.mismatch.1, "bad_stamps": p.bad },
            "jpeg_threads_ms": JPEG_US.load(Relaxed) as f64 / 1e3, "jpegs": JPEG_N.load(Relaxed),
            "parts": p.parts.iter().map(|((f, k, n), (ms, c))| serde_json::json!({"frame": f, "kind": k, "name": n, "ms": ms, "n": c})).collect::<Vec<_>>(),
            "classes": p.classes.iter().map(|(f, c)| (f.to_string(), c.clone())).collect::<serde_json::Map<_, _>>(),
            "counters": COUNTERS,
            "counts": p.counts.iter().map(|((f, k), c)| serde_json::json!({"frame": f, "kernel": k, "n": c})).collect::<Vec<_>>(),
        })
    });
    match v {
        Some(v) => std::fs::write(path, serde_json::to_string(&v).unwrap()).map_err(|e| format!("{}: {e}", path.display())),
        None => Ok(()),
    }
}
