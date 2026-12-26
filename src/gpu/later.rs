//! Pipelines that are compiled on other threads while the scene is loaded. `Later` is used like the finished pipeline: whoever needs it first waits until it is there.
//! The time the main thread waited is counted for the summary line.
use super::*;

/// A pipeline that is compiled beside the other work (the first time a scene's shaders are compiled takes 9-12 s; most kernels
/// are needed only after the light of the key stage). Used like the pipeline itself: the first use waits until it is there. One
/// that no thread has begun is compiled then (the kernels a normal run does not use).
pub struct Later<T> {
    pub(super) slot: Arc<Slot<T>>,
    got: OnceCell<T>,
    name: &'static str,
}

pub(super) struct Slot<T> {
    ready: Mutex<Option<Result<T, String>>>,
    bell: Condvar,
    begun: AtomicBool,
    make: Box<dyn Fn() -> Result<T, String>>,
}

// Metal's devices, libraries and pipelines may be used from any thread
unsafe impl<T> Send for Slot<T> {}

unsafe impl<T> Sync for Slot<T> {}

pub(super) trait Job: Send + Sync {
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
    pub(super) fn new(name: &'static str, make: impl Fn() -> Result<T, String> + 'static) -> Later<T> {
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
