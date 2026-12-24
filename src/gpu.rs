//! Thin Metal layer (objc2-metal): device, buffers, textures, acceleration structures, compute dispatch.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::*;
use std::ffi::c_void;
use std::cell::OnceCell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};

const METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/reevee.metallib"));

pub type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Tex = Retained<ProtocolObject<dyn MTLTexture>>;
pub type Accel = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;
/// A compute pipeline and the tables of its intersection functions (`FNS`; none: the kernel sends no such rays).
/// These functions replace the shaders' intersection queries. A kernel that merely contains a query is slower in all its rays (a test shot's pictures 21 %).
pub struct Pso {
    pub pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    tables: Vec<Retained<ProtocolObject<dyn MTLIntersectionFunctionTable>>>,
}
impl std::ops::Deref for Pso {
    type Target = ProtocolObject<dyn MTLComputePipelineState>;
    fn deref(&self) -> &Self::Target {
        &self.pso
    }
}
/// The intersection functions of the shaders, one table each, in the order of `Rays` there.
/// kernels that trace nothing
const NO_RAYS: [&str; 23] = ["cache_add", "cache_fill", "lamps_ask", "lamps_sum", "cache_combine", "cache_copy", "cache_mix", "cache_lamps", "quick_decide", "lean_plan", "lean_look", "lean_join", "late_ask", "layers_sum", "lean_sum", "lean_lamps", "tween", "tween_test", "tween_mask_x", "tween_mask_y", "tween_keep", "tween_lin", "tween_half"];
const FNS: [&str; 7] = ["fn_tie", "fn_pane", "fn_skin", "fn_lift", "fn_solid", "fn_thru", "fn_via"];
/// The first so many are linked into every kernel that traces, the others into `tween_seen` alone (each function linked costs time to compile).
const FNS_ALL: usize = 5;
/// What `encode_opt` adds behind the frame's record for those functions (`Rays`): the bound buffers' addresses by slot, the tables.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Rays {
    at: [u64; 32],
    tables: [u64; FNS.len()],
    pad: u64,
}
pub const FRAME_SLOT: usize = 13;
pub type Cmd = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// A pipeline that is compiled beside the other work (the first time a scene's shaders are compiled takes 9-12 s; most kernels
/// are needed only after the light of the key stage). Used like the pipeline itself: the first use waits until it is there. One
/// that no thread has begun is compiled then (the kernels a normal run does not use).
pub struct Later<T> {
    slot: Arc<Slot<T>>,
    got: OnceCell<T>,
    name: &'static str,
}
struct Slot<T> {
    ready: Mutex<Option<Result<T, String>>>,
    bell: Condvar,
    begun: AtomicBool,
    make: Box<dyn Fn() -> Result<T, String>>,
}
// Metal's devices, libraries and pipelines may be used from any thread
unsafe impl<T> Send for Slot<T> {}
unsafe impl<T> Sync for Slot<T> {}
trait Job: Send + Sync {
    fn go(&self);
    /// until it is there: what went wrong, if anything
    fn wait(&self) -> Option<String>;
}
impl<T> Job for Slot<T> {
    fn go(&self) {
        if !self.begun.swap(true, SeqCst) {
            let r = (self.make)();
            *self.ready.lock().unwrap() = Some(r);
            self.bell.notify_all();
        }
    }
    fn wait(&self) -> Option<String> {
        self.go();
        let mut r = self.ready.lock().unwrap();
        while r.is_none() {
            r = self.bell.wait(r).unwrap();
        }
        r.as_ref().unwrap().as_ref().err().cloned()
    }
}
/// milliseconds the main thread waited for shaders
static WAITED_US: AtomicU64 = AtomicU64::new(0);
pub fn compile_wait_ms() -> f64 {
    WAITED_US.load(SeqCst) as f64 / 1e3
}
impl<T: 'static> Later<T> {
    fn new(name: &'static str, make: impl Fn() -> Result<T, String> + 'static) -> Later<T> {
        Later { slot: Arc::new(Slot { ready: Mutex::new(None), bell: Condvar::new(), begun: AtomicBool::new(false), make: Box::new(make) }), got: OnceCell::new(), name }
    }
}
impl<T: Named> std::ops::Deref for Later<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.got.get_or_init(|| {
            let t = std::time::Instant::now();
            let r = crate::prof::aside("shader compile: waiting for a pipeline", || {
                self.slot.go();
                let mut g = self.slot.ready.lock().unwrap();
                while g.is_none() {
                    g = self.slot.bell.wait(g).unwrap();
                }
                g.take().unwrap()
            });
            WAITED_US.fetch_add(t.elapsed().as_micros() as u64, SeqCst);
            if t.elapsed().as_millis() > 50 {
                eprintln!("shaders: waited {} ms for {}", t.elapsed().as_millis(), self.name);
            }
            match r {
                Ok(p) => {
                    p.named(self.name);
                    p
                }
                // (nothing has been rendered with it, and nothing can be)
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1)
                }
            }
        })
    }
}
pub trait Named {
    fn named(&self, _: &'static str) {}
}
impl Named for Pso {
    fn named(&self, n: &'static str) {
        crate::prof::name(&*self.pso, n);
    }
}
pub type VisPso = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
impl Named for VisPso {}

/// --lean
/// The shot has probably lamps with a buffer of their own: `cache_own` is begun at the start instead of `cache` (else each is made when it is asked for).
pub static OWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static LEAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// --tween: its kernels are begun at the start like the others (before, each shot waited for them in its first two pictures: 200 s of a finished film's 2,028)
pub static TWEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// ... and with --exr, which needs two more of them
pub static TWEEN_EXR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub struct Gpu {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub render: Later<Pso>,
    pub cache: Later<Pso>,
    pub cache_old: Later<Pso>,
    pub cache_own: Later<Pso>,
    pub combine: Later<Pso>,
    pub add: Later<Pso>,
    pub fill: Later<Pso>,
    pub refp: Later<Pso>,
    pub copy: Later<Pso>,
    pub mix: Later<Pso>,
    pub lamps: Later<Pso>,
    pub touch: Later<Pso>,
    pub place: Later<Pso>,
    pub mark: Later<Pso>,
    pub reach: Later<Pso>,
    pub need: Later<Pso>,
    /// quick_shade, quick_decide, render_list, quick_lamps, quick_sun, quick_layers, quick_lampbits
    pub quick: [Later<Pso>; 7],
    /// --lean: lean_plan, lean_shade1, lean_look, lean_shade2, lean_join, lean_lamps
    pub lean: [Later<Pso>; 7],
    pub late: [Later<Pso>; 10],
    /// the kernels of --tween: a frame taken from two finished ones, what must be drawn of it all the same
    pub tween: [Later<Pso>; 8],
    /// the visibility raster: for objects whose every hit counts, and with the alpha test
    pub vis_pso: [Later<VisPso>; 2],
    /// the pipelines a normal run uses
    jobs: Arc<Vec<Arc<dyn Job>>>,
    pub vis_ds: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
}

/// Matches MTLAccelerationStructureInstanceDescriptor (Default type, 64 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstDesc {
    pub transform: [[f32; 3]; 4], // column-major 4x3 (MTLPackedFloat4x3)
    pub options: u32,
    pub mask: u32,
    pub ift_offset: u32,
    pub as_index: u32,
}

/// An instance's options for its ray mask: a shadow ray calls the shader for panes only (mask bit 8), any other triangle stops it (shaders, `transmittance`).
pub fn as_options(mask: u32) -> u32 {
    if mask & 8 != 0 { 1 | 8 } else { AS_OPTIONS }
}
const AS_OPTIONS: u32 = 1 | 4; // no culling, opaque; Metal's default winding = Blender's front (tested on the test scene)

impl Gpu {
    /// `defs`: #define lines for the pictures' kernels and for the light's (used where the scene has code of its own).
    pub fn new(shader_src: &str, graphs: Option<String>, defs: [String; 2], bend: bool, soft: usize) -> Result<Gpu, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        if !device.supportsRaytracing() {
            return Err("this GPU has no Metal ray tracing".into());
        }
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        // a scene with material graphs has its own code (graph.rs): the whole library is compiled now (macOS keeps the result,
        // so the next run of the same scene gets it at once)
        let later = graphs.is_some() && defs[0].contains("ZN_RECTS");
        let extra = crate::prof::device(&device);
        // (counting: the shaders are compiled from the source, with the counters)
        // (REEVEE_COLD, a test: a constant macOS has not seen, so that nothing comes from its shader store)
        let cold = std::env::var("REEVEE_COLD").is_ok();
        // (REEVEE_DEFS="A=1;B", a test: #define lines in front of the shaders)
        let test_defs: String = std::env::var("REEVEE_DEFS").unwrap_or_default().split(';').filter(|d| !d.is_empty()).map(|d| format!("#define {}\n", d.replacen('=', " ", 1))).collect();
        let extra = format!("{extra}{test_defs}{}{}", if bend { "#define ZN_BEND 1\n" } else { "" }, if soft > 0 { format!("#define ZN_SOFT {soft}\n") } else { String::new() }); // (the code for solid glass, only where there is some)
        let extra = if cold { format!("{extra}#define ZN_COLD {}u\n", std::time::UNIX_EPOCH.elapsed().map_or(1, |t| t.as_millis() as u32 | 1)) } else { extra };
        let counted = format!("{extra}{shader_src}");
        let shader_src: &str = if extra.is_empty() { shader_src } else { &counted };
        // Two libraries, the pictures' kernels and the light's, compiled side by side; without material graphs one library holds both
        let t0 = std::time::Instant::now();
        let lib_of = |part: usize| {
        let joined = graphs.as_ref().map(|g| format!("{test_defs}{}#define ZN_GRAPHS 1\n{g}\n{shader_src}", defs[part]));
        let source: String = joined.clone().unwrap_or_else(|| shader_src.to_string());
        let extra = extra.clone();
        let dev = device.clone();
        let make_lib = move || -> Result<(Retained<ProtocolObject<dyn MTLLibrary>>, &'static str), String> {
        let device = &dev;
        // the metallib compiled at build time (build.rs); the source compile at startup is the fallback
        let how = if joined.is_some() { "compiled with the scene's materials" } else { "startup source compile" };
        if joined.is_none() && extra.is_empty() && !METALLIB.is_empty() && std::env::var("REEVEE_SOURCE_SHADERS").is_err() {
            let h = METALLIB.iter().fold(1469598103934665603u64, |a, &b| (a ^ b as u64).wrapping_mul(1099511628211));
            // Metal loads a library from a file: write it to the temp folder, load it, remove it again
            let p = std::env::temp_dir().join(format!("reevee_{h:016x}_{}.metallib", std::process::id()));
            let _ = std::fs::write(&p, METALLIB);
            let url = objc2_foundation::NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()));
            let res = device.newLibraryWithURL_error(&url);
            let _ = std::fs::remove_file(&p);
            match res {
                Ok(l) => {
                    return Ok((l, "build-time metallib"));
                }
                Err(e) => eprintln!("warn: metallib: {} (compiling the source)", e.localizedDescription()),
            }
        }
        let opts = MTLCompileOptions::new();
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
        opts.setMathMode(MTLMathMode::Fast);
        let l = device.newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&opts)).map_err(|e| format!("shader compile: {}", e.localizedDescription()))?;
        Ok((l, how))
        };
        // the library, made once by the first pipeline that needs it
        let library = Arc::new(Mutex::new(None::<Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>>));
        Arc::new(move || -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
            let mut g = library.lock().unwrap();
            g.get_or_insert_with(|| {
                make_lib().map(|(l, how)| {
                    eprintln!("shaders: {how}, library after {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
                    l
                })
            }).clone()
        })
        };
        let get_lib = lib_of(0);
        let light_lib = if graphs.is_some() { lib_of(1) } else { get_lib.clone() };
        device.setShouldMaximizeConcurrentCompilation(true);
        let tell = std::env::var("REEVEE_COLD").is_ok();
        let mk = |name: &'static str| -> Later<Pso> {
            let light = name.starts_with("cache_");
            let (get_lib, device) = (if light { &light_lib } else { &get_lib }.clone(), device.clone());
            Later::new(name, move || {
                let f = get_lib()?.newFunctionWithName(&NSString::from_str(name)).ok_or(format!("no kernel {name}"))?;
                let t = std::time::Instant::now();
                let err = |e: Retained<objc2_foundation::NSError>| format!("pipeline {name}: {}", e.localizedDescription());
                let p = if NO_RAYS.contains(&name) {
                    Pso { pso: device.newComputePipelineStateWithFunction_error(&f).map_err(err)?, tables: vec![] }
                } else {
                    let lib = get_lib()?;
                    let fns: Vec<_> = FNS[..if name == "tween_seen" { FNS.len() } else { FNS_ALL }].iter().map(|n| lib.newFunctionWithName(&NSString::from_str(n)).ok_or(format!("no function {n}"))).collect::<Result<_, _>>()?;
                    let linked = MTLLinkedFunctions::linkedFunctions();
                    linked.setFunctions(Some(&NSArray::from_retained_slice(&fns)));
                    let d = MTLComputePipelineDescriptor::new();
                    d.setComputeFunction(Some(&f));
                    d.setLinkedFunctions(Some(&linked));
                    let pso = device.newComputePipelineStateWithDescriptor_options_reflection_error(&d, MTLPipelineOption::empty(), None).map_err(err)?;
                    let tables = fns.iter().map(|f| {
                        let d = MTLIntersectionFunctionTableDescriptor::intersectionFunctionTableDescriptor();
                        d.setFunctionCount(1);
                        let t = pso.newIntersectionFunctionTableWithDescriptor(&d).ok_or(format!("{name}: no function table"))?;
                        let h = pso.functionHandleWithFunction(f).ok_or(format!("{name}: no function handle"))?;
                        t.setFunction_atIndex(Some(&h), 0);
                        Ok(t)
                    }).collect::<Result<_, String>>()?;
                    Pso { pso, tables }
                };
                if tell {
                    eprintln!("shaders: {name} {:.0} ms, there after {:.0} ms", t.elapsed().as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3);
                }
                Ok(p)
            })
        };
        let render = mk("render");
        let cache = mk("cache_pass");
        let cache_own = mk("cache_pass_own"); // (for lamps with a buffer of their own)
        let cache_old = mk("cache_pass_old"); // (compiled only when it is asked for)
        let combine = mk("cache_combine");
        let add = mk("cache_add");
        let fill = mk("cache_fill");
        let refp = mk("ref_probe");
        let copy = mk("cache_copy");
        let mix = mk("cache_mix");
        let lamps = mk("cache_lamps");
        let touch = mk("cache_touch");
        let place = mk("cache_place");
        let mark = mk("cache_mark");
        let reach = mk("cache_reach");
        let need = mk("cache_need");
        let quick = [mk("quick_shade"), mk("quick_decide"), mk("render_list"), mk("quick_lamps"), mk("quick_sun"), mk("quick_layers"), mk("quick_lampbits")];
        let lean = [mk("lean_plan"), mk("lean_shade1"), mk("lean_look"), mk("lean_shade2"), mk("lean_join"), mk("lean_lamps"), mk("lean_pre")];
        let late = [mk("layers_shade"), mk("late_mirror"), mk("late_ask"), mk("late_trace"), mk("layers_sum"), mk("lean_sum"), mk("lamps_ask"), mk("lamps_trace"), mk("lamps_sum"), mk("mirror_sun")];
        let tween = [mk("tween"), mk("tween_test"), mk("tween_mask_x"), mk("tween_mask_y"), mk("tween_seen"), mk("tween_keep"), mk("tween_lin"), mk("tween_half")];
        // the visibility raster: (object, triangle) into RG32Uint, reversed-Z Depth32Float
        let vis_pso = ["vis_fs_solid", "vis_fs"].map(|fragment| {
            let (get_lib, device) = (get_lib.clone(), device.clone());
            Later::new("vis", move || {
                let lib = get_lib()?;
                let rpd = MTLRenderPipelineDescriptor::new();
                let vf = lib.newFunctionWithName(&NSString::from_str("vis_vs")).ok_or("no vis_vs")?;
                let ff = lib.newFunctionWithName(&NSString::from_str(fragment)).ok_or("no vis_fs")?;
                rpd.setVertexFunction(Some(&vf));
                rpd.setFragmentFunction(Some(&ff));
                unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(MTLPixelFormat::RG32Uint);
                rpd.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
                device.newRenderPipelineStateWithDescriptor_error(&rpd).map_err(|e| format!("pipeline vis: {}", e.localizedDescription()))
            })
        });
        let dsd = MTLDepthStencilDescriptor::new();
        dsd.setDepthCompareFunction(MTLCompareFunction::Greater);
        dsd.setDepthWriteEnabled(true);
        let vis_ds = device.newDepthStencilStateWithDescriptor(&dsd).ok_or("depth state")?;
        // in the order of their need; `render` (--shade-all, other sample counts) and `ref_probe` are not begun here
        // (big ones first: five threads take one after the other)
        let slot = |p: &Later<Pso>| p.slot.clone() as Arc<dyn Job>;
        let mut jobs = vec![slot(if OWN.load(SeqCst) { &cache_own } else { &cache }), slot(&place), slot(&mark), slot(&reach)];
        if !LEAN.load(SeqCst) {
            jobs.extend([&quick[2], &quick[5], &quick[0], &quick[1], &quick[3], &quick[4], &quick[6]].map(slot));
        } else {
            jobs.extend([&lean[1], &lean[3], &quick[0], &quick[3], &quick[4], &quick[6], &lean[6]].map(slot));
            // (`later` in render.rs: the rays in lists, or in place)
            if later { jobs.extend(late.iter().map(slot)) } else { jobs.extend([&quick[5], &lean[5]].map(slot)) }
            jobs.extend([&quick[2], &quick[1], &lean[0], &lean[2], &lean[4]].map(slot)); // (quick[2], render_list: compiled on demand it cost 1.2 s in nearly every shot)
        }
        jobs.extend([&need, &touch, &copy, &mix, &lamps, &combine, &add, &fill].map(slot));
        jobs.extend(vis_pso.iter().map(|p| p.slot.clone() as Arc<dyn Job>));
        if TWEEN.load(SeqCst) {
            jobs.insert(4, slot(&tween[4])); // (tween_seen: one of the big ones)
            jobs.extend([&tween[0], &tween[1], &tween[2], &tween[3], &tween[5]].map(slot));
            if TWEEN_EXR.load(SeqCst) { jobs.extend([&tween[6], &tween[7]].map(slot)) }
        }
        let (jobs, next) = (Arc::new(jobs), Arc::new(AtomicUsize::new(0)));
        let all = jobs.clone();
        for _ in 0..5 {
            let (jobs, next) = (jobs.clone(), next.clone());
            std::thread::spawn(move || {
                while let Some(j) = jobs.get(next.fetch_add(1, SeqCst)) {
                    j.go();
                }
            });
        }
        Ok(Gpu { device, queue, render, cache, cache_old, cache_own, combine, add, fill, refp, copy, mix, lamps, touch, place, mark, reach, need, quick, lean, late, tween, vis_pso, vis_ds, jobs: all })
    }

    /// Waits for all pipelines of a normal run (--hold).
    pub fn compile_all(&self) -> Result<usize, String> {
        self.jobs.iter().find_map(|j| j.wait()).map_or(Ok(self.jobs.len()), Err)
    }

    pub fn buffer_from<T: bytemuck::Pod>(&self, data: &[T]) -> Buf {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return self.buffer(16);
        }
        unsafe {
            self.device
                .newBufferWithBytes_length_options(NonNull::new(bytes.as_ptr() as *mut c_void).unwrap(), bytes.len(), MTLResourceOptions::StorageModeShared)
                .unwrap_or_else(|| self.no_room(bytes.len()))
        }
    }

    /// A true limit: said, not a panic.
    fn no_room(&self, len: usize) -> ! {
        let gb = |n: usize| n as f64 / (1u64 << 30) as f64;
        stop(&format!("the scene needs {:.2} GB of memory in one piece; this GPU gives up to {:.2} GB, or the Mac's memory is full. Fewer light points help (--texel larger, --cache-budget smaller), or a smaller --res", gb(len), gb(self.device.maxBufferLength())))
    }

    pub fn buffer(&self, len: usize) -> Buf {
        self.device.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared).unwrap_or_else(|| self.no_room(len))
    }

    pub fn private_buffer(&self, len: usize) -> Buf {
        self.device.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModePrivate).unwrap_or_else(|| self.no_room(len))
    }

    pub fn write<T: bytemuck::Pod>(buf: &Buf, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        assert!(bytes.len() <= buf.length());
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.contents().as_ptr() as *mut u8, bytes.len()) };
    }

    /// Writes `data` at element offset `at` (counted in T) of a shared buffer.
    pub fn write_at<T: bytemuck::Pod>(buf: &Buf, at: usize, data: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let off = at * std::mem::size_of::<T>();
        assert!(off + bytes.len() <= buf.length());
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (buf.contents().as_ptr() as *mut u8).add(off), bytes.len()) };
    }

    /// A buffer's memory to write into (no command that uses it may be running).
    #[allow(clippy::mut_from_ref)]
    pub fn bytes_mut(buf: &Buf, n: usize) -> &mut [u8] {
        assert!(n <= buf.length());
        unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut u8, n) }
    }
    /// The GPU and the macOS version: a stored cache of another one is not used.
    pub fn machine(&self) -> String {
        format!("{} {}", self.device.name(), std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").unwrap_or_default())
    }

    pub fn read<T: bytemuck::Pod>(buf: &Buf, n: usize) -> &[T] {
        unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const T, n) }
    }

    /// 2D texture with a full mip chain (mips made by a blit). rgba8 (sRGB or not) or rgba32f.
    pub fn texture2d(&self, w: u32, h: u32, rgba8: Option<&[u8]>, rgbaf: Option<&[f32]>, srgb: bool, mips: bool) -> Tex {
        let (fmt, size) = if rgbaf.is_some() { (MTLPixelFormat::RGBA32Float, 16) } else if srgb { (MTLPixelFormat::RGBA8Unorm_sRGB, 4) } else { (MTLPixelFormat::RGBA8Unorm, 4) };
        self.texture2d_of(w, h, fmt, size, rgbaf.map(bytemuck::cast_slice).or(rgba8), mips)
    }
    /// ... of 16-bit floats, with mips.
    pub fn texture2d_half(&self, w: u32, h: u32, v: &[u16]) -> Tex {
        self.texture2d_of(w, h, MTLPixelFormat::RGBA16Float, 8, Some(bytemuck::cast_slice(v)), true)
    }
    fn texture2d_of(&self, w: u32, h: u32, fmt: MTLPixelFormat, size: usize, data: Option<&[u8]>, mips: bool) -> Tex {
        let d = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(fmt, w as usize, h as usize, mips) };
        d.setUsage(MTLTextureUsage::ShaderRead);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = self.device.newTextureWithDescriptor(&d).unwrap_or_else(|| stop(&format!("no room on the GPU for a picture of {w}x{h}")));
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w as usize, height: h as usize, depth: 1 } };
        unsafe {
            if let Some(b) = data {
                assert_eq!(b.len(), w as usize * h as usize * size);
                t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::new(b.as_ptr() as *mut c_void).unwrap(), w as usize * size);
            }
        }
        if mips && (w > 1 || h > 1) {
            let cmd = self.queue.commandBuffer().unwrap();
            let blit = cmd.blitCommandEncoder().unwrap();
            blit.generateMipmapsForTexture(&t);
            blit.endEncoding();
            crate::prof::run(&cmd, "texture mipmaps");
        }
        t
    }

    pub fn texture3d(&self, n: u32, rgbaf: &[f32]) -> Tex {
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type3D);
        d.setPixelFormat(MTLPixelFormat::RGBA32Float);
        unsafe {
            d.setWidth(n as usize);
            d.setHeight(n as usize);
            d.setDepth(n as usize);
        }
        d.setUsage(MTLTextureUsage::ShaderRead);
        d.setStorageMode(MTLStorageMode::Shared);
        let t = self.device.newTextureWithDescriptor(&d).expect("3d texture");
        let region = MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: n as usize, height: n as usize, depth: n as usize } };
        unsafe {
            t.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(region, 0, 0, NonNull::new(rgbaf.as_ptr() as *mut c_void).unwrap(), n as usize * 16, (n * n) as usize * 16);
        }
        t
    }

    /// Private render targets for the visibility raster: an RG32Uint array (one slice per sample) and a depth.
    pub fn vis_targets(&self, w: u32, h: u32, n: u32) -> (Tex, Tex) {
        let d = MTLTextureDescriptor::new();
        d.setTextureType(MTLTextureType::Type2DArray);
        d.setPixelFormat(MTLPixelFormat::RG32Uint);
        unsafe {
            d.setWidth(w as usize);
            d.setHeight(h as usize);
            d.setArrayLength(n as usize);
        }
        d.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        d.setStorageMode(MTLStorageMode::Private);
        let vis = self.device.newTextureWithDescriptor(&d).unwrap_or_else(|| stop(&format!("{w}x{h} with {n} samples at once is more than this GPU takes in one piece: render it smaller, or in tiles (a camera with shift_x and shift_y for each)")));
        let dd = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::Depth32Float, w as usize, h as usize, false) };
        dd.setUsage(MTLTextureUsage::RenderTarget);
        dd.setStorageMode(MTLStorageMode::Private);
        let depth = self.device.newTextureWithDescriptor(&dd).unwrap_or_else(|| stop(&format!("no room on the GPU for a depth picture of {w}x{h}: render it smaller")));
        (vis, depth)
    }

    pub fn resource_id(t: &Tex) -> u64 {
        let id = t.gpuResourceID();
        unsafe { std::mem::transmute::<MTLResourceID, u64>(id) }
    }

    /// One primitive acceleration structure per mesh (one triangle geometry each), built in one command buffer.
    /// Returns the structures and the GPU time in ms.
    pub fn build_blas(&self, pos: &Buf, idx: &Buf, meshes: &[(usize, usize, usize)]) -> (Vec<Accel>, f64) {
        let groups: Vec<Vec<(usize, usize, usize)>> = meshes.iter().map(|m| vec![*m]).collect();
        self.build_blas_groups(pos, idx, &groups)
    }

    /// One BLAS per group; a group's entries become its geometries (geometry_id = entry index).
    /// Entry: (vertex offset in vertices, index offset in u32, triangle count).
    pub fn build_blas_groups(&self, pos: &Buf, idx: &Buf, groups: &[Vec<(usize, usize, usize)>]) -> (Vec<Accel>, f64) {
        // the pool frees the scratch memory now (without one, Metal's autoreleased objects stay until the program ends)
        objc2::rc::autoreleasepool(|_| self.build_blas_groups_inner(pos, idx, groups))
    }

    fn build_blas_groups_inner(&self, pos: &Buf, idx: &Buf, groups: &[Vec<(usize, usize, usize)>]) -> (Vec<Accel>, f64) {
        let mut descs = Vec::new();
        let mut scratch_total = 0usize;
        let mut plan = Vec::new();
        let first_ok = groups.iter().flatten().find(|m| m.2 > 0).copied().unwrap_or((0, 0, 0));
        for grp in groups {
          let mut geos = Vec::new();
          for &(vo, io, nt) in grp {
            // an empty mesh gets a stand-in (no instance uses it; the array index must exist)
            let (vo, io, nt) = if nt == 0 { (first_ok.0, first_ok.1, first_ok.2.min(1)) } else { (vo, io, nt) };
            let geo = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();
            geo.setVertexBuffer(Some(pos));
            geo.setVertexFormat(MTLAttributeFormat::Float3);
            geo.setIndexBuffer(Some(idx));
            geo.setIndexType(MTLIndexType::UInt32);
            geo.setOpaque(true);
            geo.setAllowDuplicateIntersectionFunctionInvocation(false); // `fn_pane` sums and `fn_lift` counts: once per triangle
            unsafe {
                geo.setVertexBufferOffset(vo * 12);
                geo.setVertexStride(12);
                geo.setIndexBufferOffset(io * 4);
                geo.setTriangleCount(nt);
            }
            geos.push(Retained::into_super(geo));
          }
            let desc = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
            let arr = NSArray::from_retained_slice(&geos);
            desc.setGeometryDescriptors(Some(&arr));
            desc.setUsage(if std::env::var("REEVEE_AS_DEFAULT").is_ok() { MTLAccelerationStructureUsage::None } else { MTLAccelerationStructureUsage::PreferFastIntersection });
            let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
            let off = scratch_total;
            scratch_total += (sizes.buildScratchBufferSize + 255) & !255;
            plan.push((sizes.accelerationStructureSize, off));
            descs.push(desc);
        }
        let mut out = Vec::new();
        let scratch = self.private_buffer(scratch_total);
        let cmd = self.queue.commandBuffer().unwrap();
        let enc = cmd.accelerationStructureCommandEncoder().unwrap();
        for (desc, (size, off)) in descs.iter().zip(plan.iter()) {
            let a = self.device.newAccelerationStructureWithSize(*size).expect("BLAS alloc");
            enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&a, desc, &scratch, *off);
            out.push(a);
        }
        enc.endEncoding();
        crate::prof::run(&cmd, "BLAS build");
        (out, gpu_ms(&cmd))
    }

    /// (sent, not waited for: `prof::send`)
    pub fn build_tlas(&self, blas: &[Accel], inst: &Buf, count: usize) -> Accel {
        objc2::rc::autoreleasepool(|_| self.build_tlas_inner(blas, inst, count))
    }

    fn build_tlas_inner(&self, blas: &[Accel], inst: &Buf, count: usize) -> Accel {
        let desc = MTLInstanceAccelerationStructureDescriptor::descriptor();
        let arr = NSArray::from_retained_slice(blas);
        desc.setInstancedAccelerationStructures(Some(&arr));
        desc.setInstanceCount(count);
        desc.setInstanceDescriptorBuffer(Some(inst));
        desc.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::Default);
        let sizes = self.device.accelerationStructureSizesWithDescriptor(&desc);
        let scratch = self.private_buffer(sizes.buildScratchBufferSize);
        let a = self.device.newAccelerationStructureWithSize(sizes.accelerationStructureSize).expect("TLAS alloc");
        let cmd = self.queue.commandBuffer().unwrap();
        let enc = cmd.accelerationStructureCommandEncoder().unwrap();
        enc.buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(&a, &desc, &scratch, 0);
        enc.endEncoding();
        crate::prof::send_with(&cmd, "TLAS build", vec![inst.clone(), scratch]);
        a
    }
}

/// Buffers of one size that go round: who has done with one drops it, and the next picture gets it. (A new private buffer is zeroed and mapped by the system
/// each time; `--tween` took 150 MB a picture.) What is in it is what its last user left.
pub struct Pool {
    len: usize,
    shared: bool,
    back: Arc<Mutex<Vec<Kept>>>,
}
struct Kept(Buf);
// (Metal's buffers may be used and released from any thread)
unsafe impl Send for Kept {}
pub struct Lent {
    buf: Kept,
    back: Arc<Mutex<Vec<Kept>>>,
}
unsafe impl Sync for Lent {}
impl Pool {
    pub fn new(len: usize, shared: bool) -> Pool {
        Pool { len, shared, back: Default::default() }
    }
    pub fn take(&self, gpu: &Gpu) -> Arc<Lent> {
        let old = self.back.lock().unwrap().pop();
        let buf = old.unwrap_or_else(|| Kept(if self.shared { gpu.buffer(self.len) } else { gpu.private_buffer(self.len) }));
        Arc::new(Lent { buf, back: self.back.clone() })
    }
}
impl Drop for Lent {
    fn drop(&mut self) {
        self.back.lock().unwrap().push(Kept(self.buf.0.clone()));
    }
}
impl std::ops::Deref for Lent {
    type Target = Buf;
    fn deref(&self) -> &Buf {
        &self.buf.0
    }
}

/// Ends the program with a message.
fn stop(why: &str) -> ! {
    eprintln!("error: {why}");
    std::process::exit(1)
}

pub fn gpu_ms(cmd: &Cmd) -> f64 {
    if let Some(e) = cmd.error() {
        eprintln!("GPU error: {}", e.localizedDescription());
    }
    (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1e3
}

/// The resources every kernel binds (buffers by index, as in the shaders).
pub struct Bound<'a> {
    pub tlas: &'a Accel,
    pub blas: &'a [Accel],
    pub textures: &'a [Tex],
    pub buffers: Vec<(usize, &'a Buf)>,
    pub bytes: Vec<(usize, &'a [u8])>,
    pub tex_slots: Vec<(usize, &'a Tex)>,
}

pub type Draw = (usize, usize, isize, usize, bool, u32);
/// One raster pass per sample into slice s of `vis`: every draw is (index offset, triangle count, base vertex,
/// object index, whether its hits need the alpha test, the samples that can see it as bits). `vbuf`/`fbuf` are the vertex and fragment buffers by index; `frame` and `samples[s]` go by bytes.
#[allow(clippy::too_many_arguments)]
pub fn encode_vis(gpu: &Gpu, cmd: &Cmd, vis: &Tex, depth: &Tex, idx: &Buf, draws: &[Draw], vbuf: &[(usize, &Buf)], fbuf: &[(usize, &Buf)], textures: &[Tex], frame: &[u8], samples: &[&[u8]]) {
    for (s, sp) in samples.iter().enumerate() {
        if sp.is_empty() {
            continue; // (this frame does not shade that sample)
        }
        let rpd = MTLRenderPassDescriptor::new();
        let ca = unsafe { rpd.colorAttachments().objectAtIndexedSubscript(0) };
        ca.setTexture(Some(vis));
        ca.setSlice(s);
        ca.setLoadAction(MTLLoadAction::Clear);
        ca.setClearColor(MTLClearColor { red: 4294967295.0, green: 0.0, blue: 0.0, alpha: 0.0 });
        ca.setStoreAction(MTLStoreAction::Store);
        let da = rpd.depthAttachment();
        da.setTexture(Some(depth));
        da.setLoadAction(MTLLoadAction::Clear);
        da.setClearDepth(0.0);
        da.setStoreAction(MTLStoreAction::DontCare);
        crate::prof::render_pass(&rpd);
        let enc = cmd.renderCommandEncoderWithDescriptor(&rpd).unwrap();
        enc.setDepthStencilState(Some(&gpu.vis_ds));
        enc.setCullMode(MTLCullMode::None);
        enc.setFrontFacingWinding(MTLWinding::CounterClockwise);
        unsafe {
            for (i, b) in vbuf {
                enc.setVertexBuffer_offset_atIndex(Some(b), 0, *i);
            }
            for (i, b) in fbuf {
                enc.setFragmentBuffer_offset_atIndex(Some(b), 0, *i);
            }
            enc.setVertexBytes_length_atIndex(NonNull::new(frame.as_ptr() as *mut c_void).unwrap(), frame.len(), 13);
            enc.setVertexBytes_length_atIndex(NonNull::new(sp.as_ptr() as *mut c_void).unwrap(), sp.len(), 14);
        }
        for t in textures {
            enc.useResource_usage_stages(ProtocolObject::from_ref(&**t), MTLResourceUsage::Read, MTLRenderStages::Fragment);
        }
        let mut set = None; // (the order of the draws stays: of two faces at one depth the first one wins)
        for &(ioff, ntri, bv, k, test, _) in draws.iter().filter(|d| d.5 >> (s % 32) & 1 != 0) {
            if set != Some(test) {
                enc.setRenderPipelineState(&gpu.vis_pso[test as usize]);
                set = Some(test);
            }
            unsafe { enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(MTLPrimitiveType::Triangle, ntri * 3, MTLIndexType::UInt32, idx, ioff * 4, 1, bv, k) };
        }
        enc.endEncoding();
    }
}

pub fn encode(cmd: &Cmd, pso: &Pso, b: &Bound, grid: MTLSize, group: MTLSize) {
    encode_opt(cmd, pso, &[(0, b.tlas)], b, grid, group, None)
}

/// As many threadgroups of 32 as the GPU wrote into `args` at byte `at` (three u32).
pub fn encode_indirect(cmd: &Cmd, pso: &Pso, b: &Bound, args: &Buf, at: usize) {
    let g = MTLSize { width: 32, height: 1, depth: 1 };
    encode_opt(cmd, pso, &[(0, b.tlas)], b, g, g, Some((args, at)))
}

/// The same without an acceleration structure.
pub fn encode_indirect_plain(cmd: &Cmd, pso: &Pso, b: &Bound, args: &Buf, at: usize) {
    let g = MTLSize { width: 32, height: 1, depth: 1 };
    encode_opt(cmd, pso, &[], b, g, g, Some((args, at)))
}

/// A kernel without an acceleration structure (`b.tlas` is not bound).
pub fn encode_plain(cmd: &Cmd, pso: &Pso, b: &Bound, grid: MTLSize, group: MTLSize) {
    encode_opt(cmd, pso, &[], b, grid, group, None)
}

/// A kernel with more acceleration structures than `b.tlas` (which is bound at 0).
pub fn encode_with(cmd: &Cmd, pso: &Pso, b: &Bound, more: &[(usize, &Accel)], grid: MTLSize, group: MTLSize) {
    let all: Vec<(usize, &Accel)> = std::iter::once((0, b.tlas)).chain(more.iter().copied()).collect();
    encode_opt(cmd, pso, &all, b, grid, group, None)
}

fn encode_opt(cmd: &Cmd, pso: &Pso, tlas: &[(usize, &Accel)], b: &Bound, grid: MTLSize, group: MTLSize, indirect: Option<(&Buf, usize)>) {
    let enc = crate::prof::encoder(cmd, pso);
    enc.setComputePipelineState(pso);
    unsafe {
        for (i, t) in tlas {
            enc.setAccelerationStructure_atBufferIndex(Some(*t), *i);
        }
        for (i, buf) in &b.buffers {
            enc.setBuffer_offset_atIndex(Some(buf), 0, *i);
        }
        for (i, by) in &b.bytes {
            if *i == FRAME_SLOT && !pso.tables.is_empty() {
                let n = by.len() - std::mem::size_of::<Rays>();
                assert!(by[n..].iter().all(|x| *x == 0), "slot {FRAME_SLOT} is the frame's record, whose end is left empty for `Rays`");
                let mut r = Rays { at: [0; 32], tables: [0; FNS.len()], pad: 0 };
                b.buffers.iter().for_each(|(k, buf)| r.at[*k] = buf.gpuAddress());
                for (id, t) in r.tables.iter_mut().zip(&pso.tables) {
                    *id = std::mem::transmute::<MTLResourceID, u64>(t.gpuResourceID());
                    enc.useResource_usage(ProtocolObject::from_ref(&**t), MTLResourceUsage::Read);
                }
                let all = [&by[..n], bytemuck::bytes_of(&r)].concat();
                enc.setBytes_length_atIndex(NonNull::new(all.as_ptr() as *mut c_void).unwrap(), all.len(), *i);
                continue;
            }
            enc.setBytes_length_atIndex(NonNull::new(by.as_ptr() as *mut c_void).unwrap(), by.len(), *i);
        }
        for (i, t) in &b.tex_slots {
            enc.setTexture_atIndex(Some(t), *i);
        }
    }
    if indirect.is_some() {
        unsafe { enc.setThreadgroupMemoryLength_atIndex(4096, 0) }; // (render_list's 32 samples)
    }
    for a in b.blas {
        enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
    }
    for t in b.textures {
        enc.useResource_usage(ProtocolObject::from_ref(&**t), MTLResourceUsage::Read);
    }
    match indirect {
        Some((a, at)) => unsafe { enc.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(a, at, group) },
        None => enc.dispatchThreads_threadsPerThreadgroup(grid, group),
    }
    enc.endEncoding();
}

/// The process's memory footprint now (macOS: what Activity Monitor shows as Memory), in MB; 0 when not known.
pub fn footprint_mb() -> f64 {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }
    // rusage_info_v0: a 16 byte uuid, then u64 fields; ri_phys_footprint is the eighth
    let mut b = [0u64; 32];
    let ok = unsafe { proc_pid_rusage(std::process::id() as i32, 0, b.as_mut_ptr()) } == 0;
    if ok { b[2 + 7] as f64 / 1048576.0 } else { 0.0 }
}

/// Fills a whole buffer with zeros, on the GPU.
pub fn clear(cmd: &Cmd, b: &Buf) {
    let e = cmd.blitCommandEncoder().unwrap();
    e.fillBuffer_range_value(b, objc2_foundation::NSRange::new(0, b.length()), 0);
    e.endEncoding();
}
