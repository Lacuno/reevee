//! The shaders' code, and the pipelines made from it. A scene without materials of its own takes the library that was
//! compiled at build time. One with material graphs has its own code (graph.rs): the whole library is then compiled at
//! the start, in two parts side by side, the pictures' kernels and the light's. macOS keeps the result for the next run
//! of the scene.
use super::*;

const LIBRARY_FROM_BUILD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/reevee.metallib"));

type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Device = Retained<ProtocolObject<dyn MTLDevice>>;

pub struct ShaderSource {
    pub common_code: &'static str,
    pub material_code: Option<String>,
    /// #define lines for the pictures' kernels and for the light's; used with `material_code`
    pub define_lines: [String; 2],
    /// there is solid glass, which bends what lies behind it
    pub has_bending_glass: bool,
    /// so many lamps get smoother soft shadows
    pub smooth_lamp_count: usize,
    /// some lamps show in mirrors
    pub mirrors_show_lamps: bool,
    /// some lamps light only what they shine on, without bounces
    pub has_lamps_without_bounces: bool,
}

impl ShaderSource {
    /// Shadow rays and mirror images go to lists.
    pub(super) fn uses_late_rays(&self) -> bool {
        self.material_code.is_some() && self.define_lines[0].contains("ZN_ONLY_RECTANGLE_LAMPS")
    }

    /// Lines in front of everything, each only where it is needed: every other scene keeps its shaders to the letter.
    fn extra_define_lines(&self, device: &Device) -> String {
        let mut define_lines = crate::profiler::make_measuring_buffers(device);
        define_lines += &defines_from_environment();
        if self.has_bending_glass {
            define_lines += "#define ZN_SOLID_GLASS 1\n";
        }
        if self.smooth_lamp_count > 0 {
            define_lines += &format!("#define ZN_SOFT_LAMP_COUNT {}\n", self.smooth_lamp_count);
        }
        if self.mirrors_show_lamps {
            define_lines += "#define ZN_MIRRORS_SHOW_LAMPS 1\n";
        }
        if self.has_lamps_without_bounces {
            define_lines += "#define ZN_DIRECT_LAMPS 1\n";
        }
        if logs_compile_times() {
            // (a number macOS has not seen, so that nothing comes from its store of shaders)
            let cold_number = std::time::UNIX_EPOCH
                .elapsed()
                .map_or(1, |time| time.as_millis() as u32 | 1);
            define_lines += &format!("#define ZN_COLD_NUMBER {cold_number}u\n");
        }
        define_lines
    }
}

/// A test, REEVEE_COLD: all shaders are compiled anew, and the log tells how long each took.
fn logs_compile_times() -> bool {
    std::env::var("REEVEE_COLD").is_ok()
}

/// A test, REEVEE_DEFS="A=1;B": #define lines in front of the shaders.
fn defines_from_environment() -> String {
    std::env::var("REEVEE_DEFS")
        .unwrap_or_default()
        .split(';')
        .filter(|define_text| !define_text.is_empty())
        .map(|define_text| format!("#define {}\n", define_text.replacen('=', " ", 1)))
        .collect()
}

/// A compute pipeline and the tables of its intersection functions (`INTERSECTION_FUNCTIONS`; none: it sends no such
/// rays). These functions replace the shaders' intersection queries: a kernel that merely contains a query is slower in
/// all its rays (21 % in one shot).
pub struct Pipeline {
    pub(super) metal_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(super) intersection_tables: Vec<Retained<ProtocolObject<dyn MTLIntersectionFunctionTable>>>,
    pub(super) kernel_name: &'static str,
}

impl std::ops::Deref for Pipeline {
    type Target = ProtocolObject<dyn MTLComputePipelineState>;
    fn deref(&self) -> &Self::Target {
        &self.metal_pipeline
    }
}

pub type RasterPipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

/// One table each, in the order of `IntersectionArguments` in the shaders.
pub(super) const INTERSECTION_FUNCTIONS: [&str; 7] = [
    "find_nearest_coincident",
    "pass_pane",
    "find_outer_skin",
    "count_ways_in",
    "accept_solid",
    "note_layer",
    "note_mirror_way",
];
/// The first so many are linked into every kernel that traces, the others into `tween_seen` alone: each one linked
/// costs time to compile.
const COUNT_LINKED_EVERYWHERE: usize = 5;

const KERNELS_WITHOUT_RAYS: [&str; 24] = [
    "mirror_mean",
    "light_add",
    "light_fill",
    "lamps_ask",
    "lamps_sum",
    "light_combine",
    "light_copy",
    "light_mix",
    "light_lamps",
    "quick_decide",
    "lean_plan",
    "lean_look",
    "lean_join",
    "late_ask",
    "layers_sum",
    "lean_sum",
    "lean_lamps",
    "tween",
    "tween_test",
    "tween_mask_x",
    "tween_mask_y",
    "tween_keep",
    "tween_lin",
    "tween_half",
];

/// A library that the first pipeline that needs it compiles.
struct LazyLibrary {
    device: Device,
    code: String,
    may_use_build_library: bool,
    source_description: &'static str,
    run_started_at: std::time::Instant,
    compiled: Mutex<Option<Result<Library, String>>>,
}

impl LazyLibrary {
    fn compile_once(&self) -> Result<Library, String> {
        let mut compiled = self.compiled.lock().unwrap();
        compiled
            .get_or_insert_with(|| {
                let (library, source_description) = self.load_or_compile()?;
                let compile_ms = self.run_started_at.elapsed().as_secs_f64() * 1e3;
                eprintln!("shaders: {source_description}, library after {compile_ms:.0} ms");
                Ok(library)
            })
            .clone()
    }

    fn load_or_compile(&self) -> Result<(Library, &'static str), String> {
        if self.may_use_build_library {
            match self.load_from_build() {
                Ok(library) => return Ok((library, "build-time metallib")),
                Err(load_error) => eprintln!("warn: metallib: {load_error} (compiling the source)"),
            }
        }
        let compile_options = MTLCompileOptions::new();
        compile_options.setLanguageVersion(MTLLanguageVersion::Version3_1);
        compile_options.setMathMode(MTLMathMode::Fast);
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(&self.code), Some(&compile_options))
            .map_err(|error| format!("shader compile: {}", error.localizedDescription()))?;
        Ok((library, self.source_description))
    }

    /// Metal loads a library from a file: it is written to the folder for temporary files, loaded and removed again.
    fn load_from_build(&self) -> Result<Library, String> {
        let library_hash = LIBRARY_FROM_BUILD
            .iter()
            .fold(1469598103934665603u64, |library_hash, &byte| {
                (library_hash ^ byte as u64).wrapping_mul(1099511628211)
            });
        let file_name = format!("reevee_{library_hash:016x}_{}.metallib", std::process::id());
        let path = std::env::temp_dir().join(file_name);
        let _ = std::fs::write(&path, LIBRARY_FROM_BUILD);
        let url = objc2_foundation::NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
        let library = self.device.newLibraryWithURL_error(&url);
        let _ = std::fs::remove_file(&path);
        library.map_err(|error| error.localizedDescription().to_string())
    }

    fn function_named(&self, function_name: &str) -> Result<Option<Retained<ProtocolObject<dyn MTLFunction>>>, String> {
        Ok(self
            .compile_once()?
            .newFunctionWithName(&NSString::from_str(function_name)))
    }
}

/// Makes pipelines that are compiled later.
pub(super) struct PipelineCompiler {
    device: Device,
    library: Arc<LazyLibrary>,
    /// for the kernels of the light; the same one where the scene has no code of its own
    light_library: Arc<LazyLibrary>,
}

impl PipelineCompiler {
    pub(super) fn new(device: &Device, shaders: ShaderSource) -> PipelineCompiler {
        let extra_define_lines = shaders.extra_define_lines(device);
        let whole_code = format!("{extra_define_lines}{}", shaders.common_code);
        let run_started_at = std::time::Instant::now();
        let make_library = |whole_code: String, may_use_build_library: bool, source_description: &'static str| {
            Arc::new(LazyLibrary {
                device: device.clone(),
                code: whole_code,
                may_use_build_library,
                source_description,
                run_started_at,
                compiled: Mutex::new(None),
            })
        };
        let (new_library, light_library) = if let Some(material_code) = &shaders.material_code {
            let test_defines = defines_from_environment();
            let [picture_library, light_library] = shaders.define_lines.each_ref().map(|define_lines| {
                let whole_code =
                    format!("{test_defines}{define_lines}#define ZN_GRAPHS 1\n{material_code}\n{whole_code}");
                make_library(whole_code, false, "compiled with the scene's materials")
            });
            (picture_library, light_library)
        } else {
            let may_use_build_library = extra_define_lines.is_empty()
                && !LIBRARY_FROM_BUILD.is_empty()
                && std::env::var("REEVEE_SOURCE_SHADERS").is_err();
            let new_library = make_library(whole_code, may_use_build_library, "startup source compile");
            (new_library.clone(), new_library)
        };
        PipelineCompiler {
            device: device.clone(),
            library: new_library,
            light_library,
        }
    }

    pub(super) fn compute_pipeline(&self, kernel_name: &'static str) -> CompiledLater<Pipeline> {
        let is_for_light = kernel_name.starts_with("light_");
        let library = if is_for_light {
            &self.light_library
        } else {
            &self.library
        }
        .clone();
        let device = self.device.clone();
        CompiledLater::new(kernel_name, move || {
            let started_at = std::time::Instant::now();
            let footprint = crate::memory_book::footprint_before();
            let pipeline = compile_compute_pipeline(&device, &library, kernel_name)?;
            crate::memory_book::print_growth(footprint, kernel_name);
            if logs_compile_times() {
                eprintln!(
                    "shaders: {kernel_name} {:.0} ms, there after {:.0} ms",
                    started_at.elapsed().as_secs_f64() * 1e3,
                    library.run_started_at.elapsed().as_secs_f64() * 1e3
                );
            }
            Ok(pipeline)
        })
    }

    /// The raster writes object and triangle of the nearest hit, and its depth.
    pub(super) fn raster_pipeline(&self, fragment_function: &'static str) -> CompiledLater<RasterPipeline> {
        let (library, device) = (self.library.clone(), self.device.clone());
        CompiledLater::new("vis", move || {
            let vertex_function = library.function_named("raster_vertex")?.ok_or("no raster_vertex")?;
            let fragment_function_handle = library
                .function_named(fragment_function)?
                .ok_or("no fragment function")?;
            let pipeline_descriptor = MTLRenderPipelineDescriptor::new();
            pipeline_descriptor.setVertexFunction(Some(&vertex_function));
            pipeline_descriptor.setFragmentFunction(Some(&fragment_function_handle));
            let color_attachment = unsafe { pipeline_descriptor.colorAttachments().objectAtIndexedSubscript(0) };
            color_attachment.setPixelFormat(MTLPixelFormat::RG32Uint);
            pipeline_descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
            device
                .newRenderPipelineStateWithDescriptor_error(&pipeline_descriptor)
                .map_err(|error| format!("pipeline vis: {}", error.localizedDescription()))
        })
    }
}

fn compile_compute_pipeline(
    device: &Device,
    library: &LazyLibrary,
    kernel_name: &'static str,
) -> Result<Pipeline, String> {
    let kernel = library
        .function_named(kernel_name)?
        .ok_or(format!("no kernel {kernel_name}"))?;
    let pipeline_error = |error: Retained<objc2_foundation::NSError>| {
        format!("pipeline {kernel_name}: {}", error.localizedDescription())
    };
    if KERNELS_WITHOUT_RAYS.contains(&kernel_name) {
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&kernel)
            .map_err(pipeline_error)?;
        return Ok(Pipeline {
            metal_pipeline: pipeline,
            intersection_tables: vec![],
            kernel_name,
        });
    }
    let linked_count = if kernel_name == "tween_seen" {
        INTERSECTION_FUNCTIONS.len()
    } else {
        COUNT_LINKED_EVERYWHERE
    };
    let intersection_functions = INTERSECTION_FUNCTIONS[..linked_count]
        .iter()
        .map(|function_name| {
            library
                .function_named(function_name)?
                .ok_or(format!("no function {function_name}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let linked_functions = MTLLinkedFunctions::linkedFunctions();
    linked_functions.setFunctions(Some(&NSArray::from_retained_slice(&intersection_functions)));
    let descriptor = MTLComputePipelineDescriptor::new();
    descriptor.setComputeFunction(Some(&kernel));
    descriptor.setLinkedFunctions(Some(&linked_functions));
    let pipeline = device
        .newComputePipelineStateWithDescriptor_options_reflection_error(&descriptor, MTLPipelineOption::empty(), None)
        .map_err(pipeline_error)?;
    let new_table_for = |function_name: &Retained<ProtocolObject<dyn MTLFunction>>| {
        let descriptor = MTLIntersectionFunctionTableDescriptor::intersectionFunctionTableDescriptor();
        descriptor.setFunctionCount(1);
        let table = pipeline
            .newIntersectionFunctionTableWithDescriptor(&descriptor)
            .ok_or(format!("{kernel_name}: no function table"))?;
        let resource_handle = pipeline
            .functionHandleWithFunction(function_name)
            .ok_or(format!("{kernel_name}: no function handle"))?;
        table.setFunction_atIndex(Some(&resource_handle), 0);
        Ok(table)
    };
    let intersection_tables = intersection_functions
        .iter()
        .map(new_table_for)
        .collect::<Result<_, String>>()?;
    Ok(Pipeline {
        metal_pipeline: pipeline,
        intersection_tables,
        kernel_name,
    })
}
