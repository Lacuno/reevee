//! Where the memory goes, only for measuring. REEVEE_MEM=1: a line for each step of the run; =2: also every Metal
//! object that is alive, by the line of code that made it; =3: also what macOS says about the process; =4: also which
//! command buffers make the process grow, with the kernels in them. Without it: one atomic load for each call. Counting
//! the memory of Rust's own objects needs `--features memcount`.
use crate::gpu::{GpuBuffer, GpuTexture, RayStructure, footprint_mb};
use objc2::rc::{Retained, Weak};
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::panic::Location;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const MB: f64 = 1048576.0;
/// A test that takes more than this would stop the Mac from working.
const MOST_FOOTPRINT_KB: u64 = 34 << 20;

/// An object on the GPU, for as long as it lives.
enum GpuObject {
    Buffer(Weak<ProtocolObject<dyn MTLBuffer>>),
    Texture(Weak<ProtocolObject<dyn MTLTexture>>),
    Structure(Weak<ProtocolObject<dyn MTLAccelerationStructure>>),
}

impl GpuObject {
    /// None: it is gone.
    fn allocated_byte_count(&self) -> Option<usize> {
        match self {
            GpuObject::Buffer(buffer) => buffer.load().map(|buffer| MTLResource::allocatedSize(&*buffer)),
            GpuObject::Texture(texture) => texture.load().map(|texture| MTLResource::allocatedSize(&*texture)),
            GpuObject::Structure(structure) => structure
                .load()
                .map(|structure| MTLResource::allocatedSize(&*structure)),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            GpuObject::Buffer(_) => "buffer",
            GpuObject::Texture(_) => "picture",
            GpuObject::Structure(_) => "accel",
        }
    }
}

type SourceLine = &'static Location<'static>;
thread_local! {
    static OBJECT_BOOK: RefCell<Vec<(GpuObject, SourceLine)>> = const { RefCell::new(vec![]) };
    /// kernels since the last command buffer
    static USED_KERNELS: RefCell<Vec<&'static str>> = const { RefCell::new(vec![]) };
}

const NOT_READ_YET: u64 = 99;
static DETAIL_LEVEL: AtomicU64 = AtomicU64::new(NOT_READ_YET);
/// The process and Metal's part of it at their highest since the last printed line, and the process so far, in KB.
static HIGHEST_PROCESS_KB: AtomicU64 = AtomicU64::new(0);
static HIGHEST_METAL_KB: AtomicU64 = AtomicU64::new(0);
static HIGHEST_SO_FAR_KB: AtomicU64 = AtomicU64::new(0);
static IS_WATCHING: AtomicBool = AtomicBool::new(false);
/// Bytes of Rust's own objects, now and at their highest since the last printed line.
static RUST_BYTE_COUNT: AtomicU64 = AtomicU64::new(0);
static HIGHEST_RUST_BYTE_COUNT: AtomicU64 = AtomicU64::new(0);

/// REEVEE_MEM.
pub fn detail_level() -> u64 {
    let known_level = DETAIL_LEVEL.load(Relaxed);
    if known_level != NOT_READ_YET {
        return known_level;
    }
    let level = std::env::var("REEVEE_MEM").map_or(0, |text| text.parse().unwrap_or(1));
    DETAIL_LEVEL.store(level, Relaxed);
    level
}

fn note_object(make_object: impl FnOnce() -> GpuObject, source_line: SourceLine) {
    if detail_level() > 1 {
        OBJECT_BOOK.with_borrow_mut(|book| book.push((make_object(), source_line)));
    }
}

pub fn note_buffer(buffer: &GpuBuffer, source_line: SourceLine) {
    note_object(|| GpuObject::Buffer(Weak::from_retained(buffer)), source_line)
}

pub fn note_texture(texture: &GpuTexture, source_line: SourceLine) {
    note_object(|| GpuObject::Texture(Weak::from_retained(texture)), source_line)
}

pub fn note_structure(structure: &RayStructure, source_line: SourceLine) {
    note_object(|| GpuObject::Structure(Weak::from_retained(structure)), source_line)
}

struct WatchedDevice(Retained<ProtocolObject<dyn MTLDevice>>);
unsafe impl Send for WatchedDevice {}

/// Looks at the memory every 2 ms, in a thread of its own.
pub fn start_watching(device: &Retained<ProtocolObject<dyn MTLDevice>>) {
    if detail_level() == 0 || IS_WATCHING.swap(true, Relaxed) {
        return;
    }
    let watched = WatchedDevice(device.clone());
    std::thread::spawn(move || {
        let watched = watched;
        loop {
            let footprint_kb = (footprint_mb() * 1024.0) as u64;
            if footprint_kb > MOST_FOOTPRINT_KB {
                eprintln!("error: over 34 GB, stopped");
                std::process::exit(9);
            }
            HIGHEST_PROCESS_KB.fetch_max(footprint_kb, Relaxed);
            HIGHEST_SO_FAR_KB.fetch_max(footprint_kb, Relaxed);
            HIGHEST_METAL_KB.fetch_max(watched.0.currentAllocatedSize() as u64 / 1024, Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    });
}

/// `step`: what the run has just done.
pub fn print_memory(step: &str, device: &ProtocolObject<dyn MTLDevice>) {
    if detail_level() == 0 {
        return;
    }
    eprintln!(
        "mem {step}: Metal {:.0} MB, process footprint {:.0} MB; highest since the line before: Metal {:.0}, footprint {:.0}; \
         so far {:.0}; Rust {:.0}, highest {:.0}",
        device.currentAllocatedSize() as f64 / MB,
        footprint_mb(),
        HIGHEST_METAL_KB.swap(0, Relaxed) as f64 / 1024.0,
        HIGHEST_PROCESS_KB.swap(0, Relaxed) as f64 / 1024.0,
        HIGHEST_SO_FAR_KB.load(Relaxed) as f64 / 1024.0,
        RUST_BYTE_COUNT.load(Relaxed) as f64 / MB,
        HIGHEST_RUST_BYTE_COUNT.load(Relaxed) as f64 / MB
    );
    HIGHEST_RUST_BYTE_COUNT.store(RUST_BYTE_COUNT.load(Relaxed), Relaxed);
    if detail_level() > 2 && (step.starts_with("picture 1") || step == "visibility targets") {
        print_what_macos_says();
    }
    if detail_level() > 1 {
        print_book();
    }
}

fn print_what_macos_says() {
    let process = std::process::id().to_string();
    for (tool, arguments) in [("footprint", vec![&process[..]]), ("vmmap", vec!["-summary", &process])] {
        let output = Command::new(tool).args(arguments).output();
        let text = output.map_or(String::new(), |output| {
            String::from_utf8_lossy(&output.stdout).into_owned()
        });
        eprintln!("{text}");
    }
}

/// Every line of code that made objects which are alive, the largest first.
fn print_book() {
    const MOST_LINES: usize = 45;
    let mut sizes_by_source_line: BTreeMap<(&str, u32, &str), (usize, usize)> = BTreeMap::new();
    OBJECT_BOOK.with_borrow_mut(|book| {
        book.retain(|(gpu_object, source_line)| {
            let Some(bytes) = gpu_object.allocated_byte_count() else {
                return false;
            };
            let (byte_sum, object_count) = sizes_by_source_line
                .entry((source_line.file(), source_line.line(), gpu_object.kind()))
                .or_default();
            *byte_sum += bytes;
            *object_count += 1;
            true
        })
    });
    let mut source_lines: Vec<_> = sizes_by_source_line.into_iter().collect();
    source_lines.sort_by_key(|(_, (bytes, _))| std::cmp::Reverse(*bytes));
    let total_byte_count: usize = source_lines.iter().map(|(_, (bytes, _))| bytes).sum();
    eprintln!("  book {:.1} MB", total_byte_count as f64 / MB);
    for ((file, line, kind), (bytes, object_count)) in source_lines.iter().take(MOST_LINES) {
        if *bytes > 1 << 20 {
            eprintln!(
                "  {:9.1} MB {object_count:5} {kind} {}:{line}",
                *bytes as f64 / MB,
                file.trim_start_matches("src/")
            );
        }
    }
}

/// A kernel goes into the command buffer that is being filled.
pub fn note_kernel(name: &'static str) {
    if detail_level() > 3 {
        USED_KERNELS.with_borrow_mut(|kernels| kernels.push(name));
    }
}

pub fn footprint_before() -> f64 {
    if detail_level() > 3 { footprint_mb() } else { 0.0 }
}

/// Says so if the process has grown by more than 8 MB.
pub fn print_growth(before_mb: f64, command_label: &str) {
    if detail_level() <= 3 {
        return;
    }
    let now_mb = footprint_mb();
    let kernels = USED_KERNELS.take();
    if now_mb - before_mb > 8.0 {
        eprintln!(
            "  grew {before_mb:.0} -> {now_mb:.0} MB ({:+.0}) in {command_label}: {}",
            now_mb - before_mb,
            kernels.join(" ")
        );
    }
}

#[cfg(feature = "memcount")]
mod counting_allocator {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};

    struct CountingAllocator;

    fn add(bytes: usize) {
        let bytes_now = RUST_BYTE_COUNT.fetch_add(bytes as u64, Relaxed) + bytes as u64;
        HIGHEST_RUST_BYTE_COUNT.fetch_max(bytes_now, Relaxed);
    }

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            add(layout.size());
            unsafe { System.alloc(layout) }
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            add(layout.size());
            unsafe { System.alloc_zeroed(layout) }
        }
        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            RUST_BYTE_COUNT.fetch_sub(layout.size() as u64, Relaxed);
            unsafe { System.dealloc(pointer, layout) }
        }
        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_byte_count: usize) -> *mut u8 {
            add(new_byte_count);
            RUST_BYTE_COUNT.fetch_sub(layout.size() as u64, Relaxed);
            unsafe { System.realloc(pointer, layout, new_byte_count) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;
}
