//! What a run was asked for (`Opts`, filled from the command line by main.rs) and what it reports at the end (`Stats`).
//! Read at the start and by every part of the run; nothing is computed here.
use super::*;

pub struct Opts {
    pub scene: PathBuf,
    pub frames: Option<Vec<i32>>,
    pub out: PathBuf,
    pub samples: Option<u32>,
    pub res: Option<(u32, u32)>,
    pub exr: bool,
    pub cache_rays: u32,
    pub texel: f32,
    pub show_cache: bool,
    pub no_cache: bool,
    pub spec_trace: f32,
    pub cache_budget: usize,
    pub debug: String,
    pub pick: Option<String>,
    pub subject_max: f32,
    pub bounces: u32,
    pub cache_rays2: u32,
    pub ref_probe: Option<String>,
    pub raster: bool,
    pub timing: bool,
    /// Where the time goes, to this file
    pub profile: Option<PathBuf>,
    /// Leave one kind of light out of the shading (not of the light cache): a test of its share of the time
    pub ablate: String,
    pub ref_bounces: u32,
    pub filter_width: Option<f32>,
    pub cache_every: usize,
    /// 0: off, whatever turns back asks for new light everywhere. Above: only every --cache-every-th picture gets that, and those between, where things that move cover and leave more than this part of the picture, all that is seen
    pub move_mix: f32,
    /// --move-mix computes only what a moving thing reaches in this very picture, not all that is seen
    pub local_mix: bool,
    /// a lamp's strength may lie so far (a part of its greatest) off the way between two anchors
    pub lamp_mix: f32,
    /// a thing with up to so many points that grows from picture to picture asks for no new light everywhere (0: 200,000)
    pub grow_max: u32,
    /// how many times --cache-rays2 what is seen gets in the later bounces where small bright surfaces shine (0: 8 times, or 4 for a glow)
    pub later_rays: u32,
    /// how many places on small bright surfaces get rays (0: as many as before, 1024 or 4096)
    pub bright_places: usize,
    /// The light of lamps that change by one common factor while objects move is computed once and scaled
    pub lamp_groups: bool,
    pub cache_dir: Option<PathBuf>,
    pub cache_dir_gb: f64,
    pub cache_attach: f32,
    pub shade_all: bool,
    /// Light per surface, not per sample
    pub lean: bool,
    /// --lean: levels by which a surface's samples may differ, times its share of the pixel: more samples, all samples
    pub lean_tol: [u32; 4],
    pub raw: bool,
    pub no_jpeg: bool,
    /// Only every n-th frame is drawn, the pixels of the others come from those two where they agree (0: off)
    pub tween: usize,
    /// `reevee film`: prepare everything that needs no GPU, then wait for a line on stdin
    pub hold: bool,
    /// --ahead: so many finished pictures may wait to be fetched
    pub ahead: usize,
    pub shade_tol: f32,
    pub cache_full: bool,
    pub hide: Vec<String>,
    pub light_threshold: bool,
    /// test: shade with the constant records, without the graphs
    pub no_graphs: bool,
}

#[derive(Default)]
pub struct Stats {
    pub load_ms: f64,
    pub upload_ms: f64,
    pub blas_ms: f64,
    pub cache_ms: Vec<f64>,
    pub cache_points: usize,
    pub cache_hash: u64,
    pub frame_gpu_ms: Vec<f64>,
    pub frame_wall_ms: Vec<f64>,
}

/// Up to how many lamps besides the sun a scene gets smoother shadows.
pub(super) const SOFT_LAMPS: usize = 4;
