//! Pipelines that are compiled on other threads while the scene is loaded: the first time a scene's shaders are
//! compiled takes 9 to 12 s, and most kernels are needed only after the light of the base frame. `CompiledLater` is used like
//! the finished pipeline: whoever needs it first waits until it is there. One that no thread has begun is compiled
//! then.
use super::*;

/// What a run will need, so that it is begun at the start.
#[derive(Clone, Copy, Default)]
pub struct KernelNeeds {
    pub uses_lean_way: bool,
    /// every picture goes through `render`: the quick way's kernels are not begun. (Before this was known, such a shot
    /// waited 6 s in its first picture, while kernels were made that nobody asked for)
    pub shades_all_samples: bool,
    /// --tween
    pub makes_tween_frames: bool,
    /// --exr
    pub writes_linear_pictures: bool,
    /// probably: the lamps' light is kept apart
    pub lamps_have_own_buffers: bool,
}

pub struct CompiledLater<T> {
    shared_result: Arc<SharedResult<T>>,
    taken_result: OnceCell<T>,
    kernel_name: &'static str,
}

struct SharedResult<T> {
    compile_result: Mutex<Option<Result<T, String>>>,
    result_is_ready: Condvar,
    is_compile_begun: AtomicBool,
    compile_function: Box<dyn Fn() -> Result<T, String>>,
}

// SAFETY: Metal's devices, libraries and pipelines may be used from any thread
unsafe impl<T> Send for SharedResult<T> {}
unsafe impl<T> Sync for SharedResult<T> {}

pub(super) trait CompileJob: Send + Sync {
    /// Makes it, unless somebody has begun to.
    fn compile_unless_begun(&self);
    /// Waits until it is there. Out: what went wrong, if anything.
    fn wait_for_compile_error(&self) -> Option<String>;
}

impl<T> SharedResult<T> {
    fn wait_for_result(&self) -> std::sync::MutexGuard<'_, Option<Result<T, String>>> {
        self.compile_unless_begun();
        let result = self.compile_result.lock().unwrap();
        self.result_is_ready
            .wait_while(result, |result| result.is_none())
            .unwrap()
    }
}

impl<T> CompileJob for SharedResult<T> {
    fn compile_unless_begun(&self) {
        if !self.is_compile_begun.swap(true, SeqCst) {
            let result = (self.compile_function)();
            *self.compile_result.lock().unwrap() = Some(result);
            self.result_is_ready.notify_all();
        }
    }

    fn wait_for_compile_error(&self) -> Option<String> {
        self.wait_for_result().as_ref().unwrap().as_ref().err().cloned()
    }
}

static WAITED_MICROSECONDS: AtomicU64 = AtomicU64::new(0);

/// How long the main thread has waited for shaders.
pub fn total_compile_wait_ms() -> f64 {
    WAITED_MICROSECONDS.load(SeqCst) as f64 / 1e3
}

impl<T: 'static> CompiledLater<T> {
    pub(super) fn new(
        kernel_name: &'static str,
        compile: impl Fn() -> Result<T, String> + 'static,
    ) -> CompiledLater<T> {
        let shared_result = SharedResult {
            compile_result: Mutex::new(None),
            result_is_ready: Condvar::new(),
            is_compile_begun: AtomicBool::new(false),
            compile_function: Box::new(compile),
        };
        CompiledLater {
            shared_result: Arc::new(shared_result),
            taken_result: OnceCell::new(),
            kernel_name,
        }
    }

    pub(super) fn compile_job(&self) -> Arc<dyn CompileJob> {
        self.shared_result.clone()
    }
}

impl<T: ReportsToProfiler> std::ops::Deref for CompiledLater<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.taken_result.get_or_init(|| {
            let started_at = std::time::Instant::now();
            let result = crate::profiler::book_apart("shader compile: waiting for a pipeline", || {
                self.shared_result.wait_for_result().take().unwrap()
            });
            let waited = started_at.elapsed();
            WAITED_MICROSECONDS.fetch_add(waited.as_micros() as u64, SeqCst);
            if waited.as_millis() > 50 {
                eprintln!("shaders: waited {} ms for {}", waited.as_millis(), self.kernel_name);
            }
            // (nothing has been rendered with it, and nothing can be)
            let pipeline = result.unwrap_or_else(|error| exit_with_error(&error));
            pipeline.tell_kernel_name(self.kernel_name);
            pipeline
        })
    }
}

pub trait ReportsToProfiler {
    /// To the profiler.
    fn tell_kernel_name(&self, _kernel_name: &'static str) {}
}

impl ReportsToProfiler for Pipeline {
    fn tell_kernel_name(&self, kernel_name: &'static str) {
        crate::profiler::set_kernel_name(&self.metal_pipeline, kernel_name);
    }
}

impl ReportsToProfiler for RasterPipeline {}
