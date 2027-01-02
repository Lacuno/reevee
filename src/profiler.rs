//! Sends work to the GPU and waits for it, and measures where the wall time of a run goes (`--profile FILE.json`).
//!
//! The main thread is one line of time, cut into pieces without a gap: phases of the CPU (`start_phase`), and for every
//! command buffer the wait for it (`run_and_wait`). That wait is divided into the GPU's own passes (Metal's time stamps
//! at the start and the end of every encoder; Apple's GPUs take them at the borders of passes only) and the rest, when
//! the GPU was not at work on this command buffer. Without --profile: one atomic load for each call, and the same Metal
//! calls. `--profile-counts` compiles counters into the shaders and counts rays; such a run is slower, its times mean
//! nothing.
use crate::gpu::{CommandBuffer, Gpu, GpuBuffer};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

static IS_ON: AtomicBool = AtomicBool::new(false);
static COUNTS_RAYS: AtomicBool = AtomicBool::new(false);
static PROFILE: Mutex<Option<Profile>> = Mutex::new(None);
/// The work of the writer threads, in microseconds. It happens beside the main thread and is not a part of the sum.
pub static JPEG_MICROSECONDS: AtomicU64 = AtomicU64::new(0);
pub static JPEG_COUNT: AtomicU64 = AtomicU64::new(0);

/// Time stamps that one command buffer may take.
const MOST_TIME_STAMPS: usize = 512;
const COUNTER_BYTES: usize = 256;
/// The counters in the shaders' order.
const COUNTER_NAMES: [&str; 10] = [
    "sun",
    "lamp",
    "sky and bounce visibility",
    "camera",
    "reflection or bounce",
    "second any-hit walk",
    "pane query",
    "tiebreak query",
    "enclosure and placing",
    "touch test",
];

struct Profile {
    started_at: Instant,
    /// up to here all time is booked
    booked_until: Instant,
    /// that the time belongs to; -1: the start and the base frame's light
    frame_number: i32,
    /// what the CPU does now
    phase: String,
    /// added to the names of the GPU's passes
    pass_note: String,
    /// by frame, kind and name
    time_by_part: BTreeMap<(i32, &'static str, String), TimeSpent>,
    /// by frame and kernels
    ray_counts: BTreeMap<(i32, String), Vec<u64>>,
    /// by frame: how its pixels were drawn
    pixel_classes: BTreeMap<i32, serde_json::Value>,
    /// by the pipeline's address
    kernel_names: BTreeMap<usize, &'static str>,
    stamp_buffer: Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    /// passes of the command buffer that is being filled: the name, and the number of the first of its two stamps
    stamped_passes: Vec<(String, usize)>,
    used_stamp_count: usize,
    counter_buffer: Option<GpuBuffer>,
    /// to compare: all passes by their stamps, and the command buffers that hold them
    stamped_passes_ms: f64,
    command_buffers_ms: f64,
    bad_stamp_count: u32,
}
// Metal objects are used from the main thread only
unsafe impl Send for Profile {}

#[derive(Default)]
struct TimeSpent {
    ms: f64,
    entry_count: u32,
}

pub fn is_on() -> bool {
    IS_ON.load(Relaxed)
}

pub fn counts_rays() -> bool {
    COUNTS_RAYS.load(Relaxed)
}

fn with_profile<R>(use_profile: impl FnOnce(&mut Profile) -> R) -> Option<R> {
    if is_on() {
        PROFILE.lock().unwrap().as_mut().map(use_profile)
    } else {
        None
    }
}

pub fn start_profile(counts_rays: bool) {
    let now = Instant::now();
    *PROFILE.lock().unwrap() = Some(Profile {
        started_at: now,
        booked_until: now,
        frame_number: -1,
        phase: "start".into(),
        pass_note: String::new(),
        time_by_part: BTreeMap::new(),
        ray_counts: BTreeMap::new(),
        pixel_classes: BTreeMap::new(),
        kernel_names: BTreeMap::new(),
        stamp_buffer: None,
        stamped_passes: vec![],
        used_stamp_count: 0,
        counter_buffer: None,
        stamped_passes_ms: 0.0,
        command_buffers_ms: 0.0,
        bad_stamp_count: 0,
    });
    IS_ON.store(true, Relaxed);
    COUNTS_RAYS.store(counts_rays, Relaxed);
}

impl Profile {
    fn book_time(&mut self, kind: &'static str, name: String, ms: f64) {
        let time_spent = self.time_by_part.entry((self.frame_number, kind, name)).or_default();
        time_spent.ms += ms;
        time_spent.entry_count += 1;
    }

    /// The time since the last entry. From now on a new one runs.
    fn take_elapsed_ms(&mut self) -> f64 {
        let now = Instant::now();
        let ms = (now - self.booked_until).as_secs_f64() * 1e3;
        self.booked_until = now;
        ms
    }

    fn end_phase(&mut self) {
        let ms = self.take_elapsed_ms();
        self.book_time("cpu", self.phase.clone(), ms);
    }
}

/// What the CPU does from here on.
pub fn start_phase(name: &str) {
    with_profile(|profile| {
        profile.end_phase();
        profile.phase = name.into();
    });
}

/// Work inside a phase that is booked under its own name.
pub fn book_apart<R>(name: &str, work_to_do: impl FnOnce() -> R) -> R {
    let outer_phase = with_profile(|profile| {
        profile.end_phase();
        std::mem::replace(&mut profile.phase, name.into())
    });
    let result = work_to_do();
    with_profile(|profile| {
        profile.end_phase();
        profile.phase = outer_phase.unwrap_or_default();
    });
    result
}

/// The frame that the time from here on belongs to; -1: the start and the base frame's light.
pub fn set_frame(frame_number: i32) {
    with_profile(|profile| {
        profile.end_phase();
        profile.frame_number = frame_number;
    });
}

pub fn current_frame() -> i32 {
    with_profile(|profile| profile.frame_number).unwrap_or(-1)
}

/// Words added to the names of the GPU's passes from here on (which bounce).
pub fn set_pass_note(make_note: impl FnOnce() -> String) {
    with_profile(|profile| profile.pass_note = make_note());
}

pub fn note_pixel_classes(pixel_classes: serde_json::Value) {
    with_profile(|profile| profile.pixel_classes.insert(profile.frame_number, pixel_classes));
}

fn address_of(pipeline: &ProtocolObject<dyn MTLComputePipelineState>) -> usize {
    pipeline as *const _ as *const () as usize
}

pub fn set_kernel_name(pipeline: &ProtocolObject<dyn MTLComputePipelineState>, name: &'static str) {
    with_profile(|profile| profile.kernel_names.insert(address_of(pipeline), name));
}

/// Makes the buffers for time stamps and, when rays are counted, for the counters. Out: lines that the shaders need for
/// it.
pub fn make_measuring_buffers(device: &ProtocolObject<dyn MTLDevice>) -> String {
    with_profile(|profile| {
        profile.stamp_buffer = new_stamp_buffer(device);
        if !counts_rays() {
            return String::new();
        }
        let counter_buffer = device
            .newBufferWithLength_options(COUNTER_BYTES, MTLResourceOptions::StorageModeShared)
            .expect("buffer alloc");
        unsafe { std::ptr::write_bytes(counter_buffer.contents().as_ptr() as *mut u8, 0, COUNTER_BYTES) };
        let define_line = format!("#define ZN_COUNTER_ADDRESS {:#x}ul\n", counter_buffer.gpuAddress());
        profile.counter_buffer = Some(counter_buffer);
        define_line
    })
    .unwrap_or_default()
}

fn new_stamp_buffer(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>> {
    let can_stamp = |sampling_point| device.supportsCounterSampling(sampling_point);
    eprintln!(
        "profile: counter sampling: stage boundary {}, dispatch {}, draw {}, blit {}, tile {}",
        can_stamp(MTLCounterSamplingPoint::AtStageBoundary),
        can_stamp(MTLCounterSamplingPoint::AtDispatchBoundary),
        can_stamp(MTLCounterSamplingPoint::AtDrawBoundary),
        can_stamp(MTLCounterSamplingPoint::AtBlitBoundary),
        can_stamp(MTLCounterSamplingPoint::AtTileDispatchBoundary)
    );
    if !can_stamp(MTLCounterSamplingPoint::AtStageBoundary) {
        return None;
    }
    let counter_sets = device.counterSets()?;
    let time_stamps = counter_sets
        .iter()
        .find(|counter_set| counter_set.name().to_string() == "timestamp")?;
    let buffer_description = MTLCounterSampleBufferDescriptor::new();
    buffer_description.setCounterSet(Some(&time_stamps));
    buffer_description.setStorageMode(MTLStorageMode::Shared);
    unsafe { buffer_description.setSampleCount(MOST_TIME_STAMPS) };
    device
        .newCounterSampleBufferWithDescriptor_error(&buffer_description)
        .inspect_err(|error| eprintln!("warn: profile: no sample buffer: {}", error.localizedDescription()))
        .ok()
}

/// A compute encoder; profiled: with its start and end stamped.
pub fn compute_encoder(
    command: &CommandBuffer,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
    with_profile(|profile| {
        let kernel_name = profile.kernel_names.get(&address_of(pipeline));
        let mut pass_name = kernel_name.copied().unwrap_or("compute").to_string();
        if !profile.pass_note.is_empty() {
            pass_name = format!("{pass_name} {}", profile.pass_note);
        }
        let encoder = match &profile.stamp_buffer {
            Some(stamp_buffer) if profile.used_stamp_count + 2 <= MOST_TIME_STAMPS => {
                let pass_description = MTLComputePassDescriptor::computePassDescriptor();
                let stamp_attachment =
                    unsafe { pass_description.sampleBufferAttachments().objectAtIndexedSubscript(0) };
                stamp_attachment.setSampleBuffer(Some(stamp_buffer));
                unsafe {
                    stamp_attachment.setStartOfEncoderSampleIndex(profile.used_stamp_count);
                    stamp_attachment.setEndOfEncoderSampleIndex(profile.used_stamp_count + 1);
                }
                profile.stamped_passes.push((pass_name, profile.used_stamp_count));
                profile.used_stamp_count += 2;
                command.computeCommandEncoderWithDescriptor(&pass_description).unwrap()
            }
            _ => command.computeCommandEncoder().unwrap(),
        };
        if let Some(counter_buffer) = &profile.counter_buffer {
            encoder.useResource_usage(
                ProtocolObject::from_ref(&**counter_buffer),
                MTLResourceUsage::Read | MTLResourceUsage::Write,
            );
        }
        encoder
    })
    .unwrap_or_else(|| command.computeCommandEncoder().unwrap())
}

/// Stamps the raster's vertex and pixel stage.
pub fn stamp_raster(pass_description: &MTLRenderPassDescriptor) {
    with_profile(|profile| {
        let first_stamp = profile.used_stamp_count;
        let Some(stamp_buffer) = profile
            .stamp_buffer
            .as_ref()
            .filter(|_| first_stamp + 4 <= MOST_TIME_STAMPS)
        else {
            return;
        };
        let stamp_attachment = unsafe { pass_description.sampleBufferAttachments().objectAtIndexedSubscript(0) };
        stamp_attachment.setSampleBuffer(Some(stamp_buffer));
        unsafe {
            stamp_attachment.setStartOfVertexSampleIndex(first_stamp);
            stamp_attachment.setEndOfVertexSampleIndex(first_stamp + 1);
            stamp_attachment.setStartOfFragmentSampleIndex(first_stamp + 2);
            stamp_attachment.setEndOfFragmentSampleIndex(first_stamp + 3);
        }
        profile
            .stamped_passes
            .push(("visibility raster, vertex".into(), first_stamp));
        profile
            .stamped_passes
            .push(("visibility raster, pixels".into(), first_stamp + 2));
        profile.used_stamp_count += 4;
    });
}

/// Commits, waits, and books the time. `label` names a command buffer whose encoders carry no stamps.
pub fn run_and_wait(command: &CommandBuffer, label: &'static str) {
    if !is_on() {
        let footprint_before_mb = crate::memory_book::footprint_before();
        command.commit();
        command.waitUntilCompleted();
        crate::gpu::exit_on_gpu_error(command);
        crate::memory_book::print_growth(footprint_before_mb, label);
        return;
    }
    with_profile(Profile::end_phase);
    command.commit();
    command.waitUntilCompleted();
    crate::gpu::exit_on_gpu_error(command);
    let gpu_ms = (command.GPUEndTime() - command.GPUStartTime()) * 1e3;
    with_profile(|profile| profile.book_command(label, gpu_ms));
}

struct PassTime {
    start_ns: u64,
    end_ns: u64,
    name: String,
}

impl Profile {
    fn book_command(&mut self, label: &'static str, gpu_ms: f64) {
        let waited_ms = self.take_elapsed_ms();
        let mut pass_times = self.read_pass_times();
        let mut kernel_names = BTreeSet::new();
        let mut booked_ms = 0.0;
        if pass_times.is_empty() {
            self.book_time("gpu", label.into(), gpu_ms);
            booked_ms = gpu_ms;
        } else {
            // passes that overlap share the time: each moment goes to the pass that began first
            pass_times.sort_by(|left, right| {
                (left.start_ns, left.end_ns, &left.name).cmp(&(right.start_ns, right.end_ns, &right.name))
            });
            let mut booked_until_ns = 0;
            for pass_time in pass_times {
                let ms = pass_time.end_ns.saturating_sub(pass_time.start_ns.max(booked_until_ns)) as f64 * 1e-6;
                booked_until_ns = booked_until_ns.max(pass_time.end_ns);
                booked_ms += ms;
                kernel_names.insert(pass_time.name.clone());
                self.book_time("gpu", pass_time.name, ms);
            }
            self.stamped_passes_ms += booked_ms;
            self.command_buffers_ms += gpu_ms;
        }
        self.book_time("wait", "between the GPU's passes".into(), (gpu_ms - booked_ms).max(0.0));
        self.book_time(
            "wait",
            "for the GPU to begin and to report back".into(),
            waited_ms - booked_ms.max(gpu_ms),
        );
        self.book_ray_counts(kernel_names);
    }

    /// When the passes of the last command buffer ran.
    fn read_pass_times(&mut self) -> Vec<PassTime> {
        let used_stamp_count = std::mem::take(&mut self.used_stamp_count);
        let stamped_passes = std::mem::take(&mut self.stamped_passes);
        let stamp_buffer = self.stamp_buffer.as_ref().filter(|_| used_stamp_count > 0);
        let Some(stamp_bytes) = stamp_buffer
            .and_then(|stamp_buffer| unsafe { stamp_buffer.resolveCounterRange(NSRange::new(0, used_stamp_count)) })
        else {
            return vec![];
        };
        let stamp_bytes = stamp_bytes.to_vec();
        let stamps_ns: Vec<u64> = stamp_bytes
            .chunks_exact(8)
            .map(|stamp| u64::from_le_bytes(stamp.try_into().unwrap()))
            .collect();
        let mut pass_times = Vec::new();
        for (name, first_stamp) in stamped_passes {
            match (stamps_ns.get(first_stamp), stamps_ns.get(first_stamp + 1)) {
                (Some(&start_ns), Some(&end_ns))
                    if start_ns != u64::MAX && end_ns != u64::MAX && start_ns != 0 && end_ns >= start_ns =>
                {
                    pass_times.push(PassTime { start_ns, end_ns, name })
                }
                _ => self.bad_stamp_count += 1,
            }
        }
        pass_times
    }

    fn book_ray_counts(&mut self, kernel_names: BTreeSet<String>) {
        let Some(counter_buffer) = &self.counter_buffer else {
            return;
        };
        let counter_bytes = Gpu::buffer_bytes_mut(counter_buffer, COUNTER_BYTES);
        let new_counts: Vec<u64> = counter_bytes
            .chunks_exact(4)
            .take(COUNTER_NAMES.len())
            .map(|counter| u32::from_le_bytes(counter.try_into().unwrap()) as u64)
            .collect();
        counter_bytes.fill(0);
        let kernel_names: Vec<String> = kernel_names
            .into_iter()
            .filter(|name| !name.starts_with("visibility"))
            .collect();
        let count_sums = self
            .ray_counts
            .entry((self.frame_number, kernel_names.join(" + ")))
            .or_insert_with(|| vec![0; COUNTER_NAMES.len()]);
        count_sums
            .iter_mut()
            .zip(&new_counts)
            .for_each(|(count_sum, ray_count)| *count_sum += ray_count);
    }
}

/// Command buffers on their way, each with buffers that only a descriptor names: they are kept until the GPU is done.
type SentCommands = Vec<(CommandBuffer, Vec<GpuBuffer>)>;
thread_local!(static SENT_COMMANDS: RefCell<SentCommands> = const { RefCell::new(Vec::new()) });

/// Commits without waiting. The queue runs its command buffers in their order, and Metal tracks what one writes and the
/// next one reads. So only the CPU has to wait, and only where it reads or overwrites something itself: every
/// `run_and_wait` waits for all that was sent before it, `wait_for_sent_ms` for the rest. (A wait costs 0.3 to 1 ms in
/// which the GPU stands still; a picture with mixed light had ten of them.) Profiled, this waits as `run_and_wait`
/// does, or the passes could not be told apart.
pub fn send_to_gpu(command: &CommandBuffer, label: &'static str) {
    send_to_gpu_and_keep(command, label, vec![])
}

/// `kept_buffers`: buffers that only a descriptor names.
pub fn send_to_gpu_and_keep(command: &CommandBuffer, label: &'static str, kept_buffers: Vec<GpuBuffer>) {
    if is_on() || crate::memory_book::detail_level() > 3 {
        run_and_wait(command, label)
    } else {
        command.commit()
    }
    SENT_COMMANDS.with_borrow_mut(|sent| sent.push((command.clone(), kept_buffers)));
}

/// Waits for all that was sent. Out: the time that the GPU took for it since the last call.
pub fn wait_for_sent_ms() -> f64 {
    let sent_commands = SENT_COMMANDS.take();
    if let Some((last_command, _)) = sent_commands.last() {
        last_command.waitUntilCompleted()
    }
    sent_commands
        .iter()
        .map(|(command, _)| crate::gpu::gpu_ms(command))
        .sum()
}

/// Writes the file.
pub fn write_profile(path: &std::path::Path, run_info: serde_json::Value) -> Result<(), String> {
    let profile_json = with_profile(|profile| {
        profile.end_phase();
        profile.to_json(run_info)
    });
    let Some(profile_json) = profile_json else {
        return Ok(());
    };
    std::fs::write(path, serde_json::to_string(&profile_json).unwrap())
        .map_err(|error| format!("{}: {error}", path.display()))
}

impl Profile {
    fn to_json(&self, run_info: serde_json::Value) -> serde_json::Value {
        use serde_json::{Value, json};
        let parts: Vec<Value> = self
            .time_by_part
            .iter()
            .map(|((frame_number, kind, name), spent)| {
                json!({"frame": frame_number, "kind": kind, "name": name, "ms": spent.ms, "n": spent.entry_count})
            })
            .collect();
        let classes: serde_json::Map<String, Value> = self
            .pixel_classes
            .iter()
            .map(|(frame_number, classes)| (frame_number.to_string(), classes.clone()))
            .collect();
        let counts: Vec<Value> = self
            .ray_counts
            .iter()
            .map(|((frame_number, kernels), counts)| json!({"frame": frame_number, "kernel": kernels, "n": counts}))
            .collect();
        json!({
            "info": run_info,
            "run_ms": self.started_at.elapsed().as_secs_f64() * 1e3,
            "sum_ms": self.time_by_part.values().map(|spent| spent.ms).sum::<f64>(),
            "counting": counts_rays(),
            "gpu_check": {
                "stamps_ms": self.stamped_passes_ms,
                "command_buffers_ms": self.command_buffers_ms,
                "bad_stamps": self.bad_stamp_count,
            },
            "jpeg_threads_ms": JPEG_MICROSECONDS.load(Relaxed) as f64 / 1e3,
            "jpegs": JPEG_COUNT.load(Relaxed),
            "parts": parts,
            "classes": classes,
            "counters": COUNTER_NAMES,
            "counts": counts,
        })
    }
}
