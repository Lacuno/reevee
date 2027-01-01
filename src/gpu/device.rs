//! `Gpu`: the graphics chip, its queue and all compiled kernels. `Gpu::new` runs once at the start: it takes the library made at build time, or compiles the shaders together with the
//! scene's material code, and starts the pipelines on several threads.
use super::*;

pub struct Gpu {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub render: Later<Pso>,
    pub cache: Later<Pso>,
    pub cache_old: Later<Pso>,
    pub cache_own: Later<Pso>,
    pub cache_glow: Later<Pso>,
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
    pub unlit: Later<Pso>,
    /// quick_shade, quick_decide, render_list, quick_lamps, quick_sun, quick_layers, quick_lampbits
    pub quick: [Later<Pso>; 9],
    /// --lean: lean_plan, lean_shade1, lean_look, lean_shade2, lean_join, lean_lamps
    pub lean: [Later<Pso>; 7],
    pub late: [Later<Pso>; 10],
    /// the kernels of --tween: a frame taken from two finished ones, what must be drawn of it all the same
    pub tween: [Later<Pso>; 8],
    /// the visibility raster: for objects whose every hit counts, and with the alpha test
    pub vis_pso: [Later<VisPso>; 2],
    /// the pipelines a normal run uses
    pub(super) jobs: Arc<Vec<Arc<dyn Job>>>,
    pub vis_ds: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    /// Several objects in one draw? (`probe.rs`, asked when it first matters)
    pub(super) one_draw: std::sync::OnceLock<bool>,
}

impl Gpu {
    /// `defs`: #define lines for the pictures' kernels and for the light's (used where the scene has code of its own).
    pub fn new(shader_src: &str, graphs: Option<String>, defs: [String; 2], bend: bool, soft: usize, lampsee: bool, direct: bool) -> Result<Gpu, String> {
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
        // (the code for lamps that mirrors show, only where there are some: every other scene keeps its shaders to the letter)
        let extra = if lampsee { format!("{extra}#define ZN_LAMPSEE 1\n") } else { extra };
        let extra = if direct { format!("{extra}#define ZN_DIRECT_LAMPS 1\n") } else { extra };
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
                let foot = crate::book::before();
                let p = if NO_RAYS.contains(&name) {
                    Pso { pso: device.newComputePipelineStateWithFunction_error(&f).map_err(err)?, tables: vec![], name }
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
                    Pso { pso, tables, name }
                };
                crate::book::after(foot, name);
                if tell {
                    eprintln!("shaders: {name} {:.0} ms, there after {:.0} ms", t.elapsed().as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3);
                }
                Ok(p)
            })
        };
        let render = mk("render");
        let cache = mk("cache_pass");
        let cache_own = mk("cache_pass_own"); // (for lamps with a buffer of their own)
        let cache_glow = mk("cache_pass_glow"); // (where glowing things light the scene: known only at the first look for them)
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
        let unlit = mk("cache_unlit");
        let quick = [mk("quick_shade"), mk("quick_decide"), mk("render_list"), mk("quick_lamps"), mk("quick_sun"), mk("quick_layers"), mk("quick_lampbits"), mk("mirror_more"), mk("mirror_mean")];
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
            jobs.extend([&quick[2], &quick[5], &quick[0], &quick[1], &quick[3], &quick[4], &quick[6], &quick[7], &quick[8]].map(slot));
        } else {
            jobs.extend([&lean[1], &lean[3], &quick[7], &quick[0], &quick[8], &quick[3], &quick[4], &quick[6], &lean[6]].map(slot));
            // (`later` in render.rs: the rays in lists, or in place)
            if later { jobs.extend(late.iter().map(slot)) } else { jobs.extend([&quick[5], &lean[5]].map(slot)) }
            jobs.extend([&quick[2], &quick[1], &lean[0], &lean[2], &lean[4]].map(slot)); // (quick[2], render_list: compiled on demand it cost 1.2 s in nearly every shot)
        }
        jobs.extend([&need, &unlit, &touch, &copy, &mix, &lamps, &combine, &add, &fill].map(slot));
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
        Ok(Gpu { device, queue, render, cache, cache_old, cache_own, cache_glow, combine, add, fill, refp, copy, mix, lamps, touch, place, mark, reach, need, unlit, quick, lean, late, tween, vis_pso, vis_ds, one_draw: Default::default(), jobs: all })
    }

    /// Waits for all pipelines of a normal run (--hold).
    pub fn compile_all(&self) -> Result<usize, String> {
        self.jobs.iter().find_map(|j| j.wait()).map_or(Ok(self.jobs.len()), Err)
    }
}
