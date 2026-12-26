//! Where the memory goes. `REEVEE_MEM=1`: a line per step; `=2`: also every Metal object that is alive, by the line that made it.
//! Cost when off: one look at an environment variable per call. The count of Rust's own memory needs `--features memcount`.
use crate::gpu::{Accel, Buf, Tex};
use objc2::rc::Weak;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::cell::RefCell;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

enum W {
    B(Weak<ProtocolObject<dyn MTLBuffer>>),
    T(Weak<ProtocolObject<dyn MTLTexture>>),
    A(Weak<ProtocolObject<dyn MTLAccelerationStructure>>),
}
thread_local!(static BOOK: RefCell<Vec<(W, &'static Location<'static>)>> = const { RefCell::new(vec![]) });
static LEVEL: AtomicU64 = AtomicU64::new(99);
static TOP: AtomicU64 = AtomicU64::new(0); // highest footprint since the last line, KB
static TOP_METAL: AtomicU64 = AtomicU64::new(0);
static ALL: AtomicU64 = AtomicU64::new(0);
static RUNS: AtomicBool = AtomicBool::new(false);
pub static HEAP: AtomicU64 = AtomicU64::new(0);
pub static HEAP_TOP: AtomicU64 = AtomicU64::new(0);

pub fn level() -> u64 {
    let l = LEVEL.load(Relaxed);
    if l != 99 {
        return l;
    }
    let l = std::env::var("REEVEE_MEM").map_or(0, |v| v.parse().unwrap_or(1));
    LEVEL.store(l, Relaxed);
    l
}
pub fn buf(b: &Buf, at: &'static Location<'static>) {
    if level() > 1 {
        BOOK.with(|k| k.borrow_mut().push((W::B(Weak::from_retained(b)), at)));
    }
}
pub fn tex(b: &Tex, at: &'static Location<'static>) {
    if level() > 1 {
        BOOK.with(|k| k.borrow_mut().push((W::T(Weak::from_retained(b)), at)));
    }
}
pub fn accel(b: &Accel, at: &'static Location<'static>) {
    if level() > 1 {
        BOOK.with(|k| k.borrow_mut().push((W::A(Weak::from_retained(b)), at)));
    }
}
struct Dev(objc2::rc::Retained<ProtocolObject<dyn MTLDevice>>);
unsafe impl Send for Dev {}
/// Looks at the footprint every 2 ms.
pub fn watch(dev: &objc2::rc::Retained<ProtocolObject<dyn MTLDevice>>) {
    if level() == 0 || RUNS.swap(true, Relaxed) {
        return;
    }
    let d = Dev(dev.clone());
    std::thread::spawn(move || {
        let d = d;
        loop {
            let f = (crate::gpu::footprint_mb() * 1024.0) as u64;
            if f > 34 << 20 {
                eprintln!("error: over 34 GB, stopped");
                std::process::exit(9);
            }
            TOP.fetch_max(f, Relaxed);
            ALL.fetch_max(f, Relaxed);
            TOP_METAL.fetch_max(d.0.currentAllocatedSize() as u64 / 1024, Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    });
}
pub fn line(what: &str, dev: &ProtocolObject<dyn MTLDevice>) {
    if level() == 0 {
        return;
    }
    let mb = |x: u64| x as f64 / 1024.0;
    let hb = |x: &AtomicU64| x.load(Relaxed) as f64 / 1048576.0;
    eprintln!(
        "mem {what}: Metal {:.0} MB, process footprint {:.0} MB; highest since the line before: Metal {:.0}, footprint {:.0}; so far {:.0}; Rust {:.0}, highest {:.0}",
        dev.currentAllocatedSize() as f64 / 1048576.0, crate::gpu::footprint_mb(), mb(TOP_METAL.swap(0, Relaxed)), mb(TOP.swap(0, Relaxed)), mb(ALL.load(Relaxed)), hb(&HEAP), hb(&HEAP_TOP)
    );
    HEAP_TOP.store(HEAP.load(Relaxed), Relaxed);
    if level() < 2 {
        return;
    }
    if level() > 2 && (what.starts_with("picture 1") || what == "visibility targets") {
        let id = std::process::id().to_string();
        for c in [vec!["footprint", &id], vec!["vmmap", "-summary", &id]] {
            let r = std::process::Command::new(c[0]).args(&c[1..]).output();
            eprintln!("{}", r.map_or(String::new(), |r| String::from_utf8_lossy(&r.stdout).into_owned()));
        }
    }
    let mut by: std::collections::BTreeMap<(&str, u32, &str), (usize, usize)> = Default::default();
    BOOK.with(|k| k.borrow_mut().retain(|(w, at)| {
        let (kind, size) = match w {
            W::B(w) => ("buffer", w.load().map(|b| MTLResource::allocatedSize(&*b))),
            W::T(w) => ("picture", w.load().map(|b| MTLResource::allocatedSize(&*b))),
            W::A(w) => ("accel", w.load().map(|b| MTLResource::allocatedSize(&*b))),
        };
        let Some(size) = size else { return false };
        let e = by.entry((at.file(), at.line(), kind)).or_default();
        e.0 += size;
        e.1 += 1;
        true
    }));
    let mut v: Vec<_> = by.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
    let sum: usize = v.iter().map(|x| x.1.0).sum();
    eprintln!("  book {:.1} MB", sum as f64 / 1048576.0);
    for ((f, l, kind), (s, n)) in v.iter().take(45).filter(|x| x.1.0 > 1 << 20) {
        eprintln!("  {:9.1} MB {n:5} {kind} {}:{l}", *s as f64 / 1048576.0, f.trim_start_matches("src/"));
    }
}

#[cfg(feature = "memcount")]
pub mod count {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    pub struct Count;
    fn up(n: usize) {
        let h = HEAP.fetch_add(n as u64, Relaxed) + n as u64;
        HEAP_TOP.fetch_max(h, Relaxed);
    }
    unsafe impl GlobalAlloc for Count {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            up(l.size());
            unsafe { System.alloc(l) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            up(l.size());
            unsafe { System.alloc_zeroed(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            HEAP.fetch_sub(l.size() as u64, Relaxed);
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            up(n);
            HEAP.fetch_sub(l.size() as u64, Relaxed);
            unsafe { System.realloc(p, l, n) }
        }
    }
    #[global_allocator]
    static A: Count = Count;
}

// ---- `=4`: which command buffers make the footprint grow, with the kernels in them
thread_local!(static USED: RefCell<Vec<&'static str>> = const { RefCell::new(vec![]) });
pub fn used(n: &'static str) {
    if level() > 3 {
        USED.with(|u| u.borrow_mut().push(n));
    }
}
pub fn before() -> f64 {
    if level() > 3 { crate::gpu::footprint_mb() } else { 0.0 }
}
pub fn after(was: f64, what: &str) {
    if level() > 3 {
        let now = crate::gpu::footprint_mb();
        let names = USED.with(|u| std::mem::take(&mut *u.borrow_mut()));
        if now - was > 8.0 {
            eprintln!("  grew {:.0} -> {now:.0} MB ({:+.0}) in {what}: {}", was, now - was, names.join(" "));
        }
    }
}
