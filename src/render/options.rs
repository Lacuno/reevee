//! What a run was asked for (`Options`, filled from the command line by command_line.rs) and what it reports at the end
//! (`RunStatistics`). Read at the start and by every part of the run; nothing is computed here. What each option does to a
//! picture stands in usage.txt.
use super::*;

pub struct Options {
    /// --scene
    pub scene_folder: PathBuf,
    /// --frames; None: all of the scene
    pub frame_numbers: Option<Vec<i32>>,
    /// --out
    pub output_folder: PathBuf,
    /// --samples for a pixel; None: as the scene says
    pub sample_count: Option<u32>,
    /// --res
    pub resolution: Option<(u32, u32)>,
    /// --exr
    pub writes_exr: bool,
    /// --raw: also the plain bytes
    pub writes_raw: bool,
    /// --no-jpeg
    pub skips_jpeg: bool,

    // the stored light
    /// --cache-rays from every light point in the first pass
    pub rays_first_pass: u32,
    /// --cache-rays2, in each pass after it
    pub rays_later_passes: u32,
    pub bounce_count: u32,
    /// --texel: between the light points on a subject
    pub point_spacing_m: f32,
    /// --cache-budget
    pub light_point_budget: usize,
    /// --subject-max: a larger object is not a subject
    pub largest_subject_m: f32,
    /// --show-cache: the picture shows the stored light alone
    pub shows_stored_light: bool,
    /// --no-cache
    pub ignores_stored_light: bool,
    /// --cache-full: every point again at each change (a test)
    pub recomputes_all_light: bool,
    /// --cache-dir: finished light is kept here
    pub light_folder: Option<PathBuf>,
    /// --cache-dir-gb: it may hold so much
    pub light_folder_limit_gb: f64,
    /// --later-rays: how many times `rays_later_passes` what is seen gets in the later bounces where small bright
    /// surfaces shine; 0: 8 times, or 4 where an emitter changes
    pub later_rays_factor: u32,
    /// --bright-places: so many places on small bright surfaces get rays; 0: 1024, or 4096 where an emitter changes
    pub bright_place_count: usize,

    // the light while things move or change
    /// --cache-every: new light at most every so many frames, mixed between
    pub light_keyframe_interval: usize,
    /// --cache-attach: an object that stays this close to its place keeps its light
    pub attached_motion_limit_m: f32,
    /// --move-mix. 0: whatever turns back asks for new light everywhere. Above: only every `light_keyframe_interval`-th
    /// picture gets that; those between get new light on all that is seen where moving things cover and leave more than
    /// this part of the picture
    pub largest_mixed_picture_share: f32,
    /// --local-mix: then only what a moving thing reaches in this very picture, not all that is seen
    pub updates_only_reached_points: bool,
    /// --lamp-mix: a lamp's strength may lie this far (a part of its greatest) off the way between two light keyframes
    pub lamp_mix_tolerance: f32,
    /// --grow-max: a thing with up to so many points that grows from picture to picture asks for no new light
    /// everywhere; 0: 200,000
    pub growing_object_point_limit: u32,
    /// --lamp-groups: the light of lamps that change by one common factor while objects move is computed once and
    /// scaled
    pub scales_lamp_groups: bool,

    // the picture
    /// --spec-trace: up to this roughness a surface gets mirror rays
    pub mirror_roughness_limit: f32,
    /// --filter-width; None: as the scene says
    pub filter_width_pixels: Option<f32>,
    /// --shade-all: all samples of every pixel in full
    pub shades_all_samples: bool,
    /// --shade-tol: four samples may differ by so many levels (of 255) before the pixel is shaded in full
    pub shade_tolerance: f32,
    /// --lean: edge and glass pixels ask for light once for each surface, not for each sample
    pub uses_lean_way: bool,
    /// --lean-tol: by so many levels, times its share of the pixel, a surface's samples may differ before it gets more
    /// samples, and before it gets all; then the same two behind glass
    pub lean_tolerance: [u32; 4],
    /// --tween: of every group of so many frames one is drawn in full; 0: all
    pub tween_group: usize,
    /// --light-threshold: EEVEE's cutoff of weak light
    pub uses_eevee_light_threshold: bool,
    /// --hide
    pub hidden_objects: Vec<String>,

    // together with another program
    /// --hold: prepare everything that needs no GPU, then wait for a line on the standard input
    pub waits_for_start_signal: bool,
    /// --ahead: so many finished pictures may wait to be fetched
    pub unfetched_picture_limit: usize,

    // tests and measuring
    /// --debug, separated by commas; see `has_debug_word`
    pub debug_words: String,
    /// --pick: pixels whose surface is printed
    pub picked_pixels: Option<String>,
    /// --ref-probe: pixels whose light is printed beside a reference that follows all rays
    pub reference_pixels: Option<String>,
    /// --ref-bounces
    pub reference_bounces: u32,
    /// not --rays: what each pixel shows first is found by the raster
    pub uses_raster: bool,
    pub prints_timing: bool,
    /// --profile: where the time goes, to this file
    pub profile_file: Option<PathBuf>,
    pub profile_counts_rays: bool,
    /// --ablate: kinds of light left out of the shading (not of the stored light), to see what they cost
    pub left_out_light_kinds: String,
    /// --no-graphs: shade with the materials' plain numbers
    pub ignores_material_graphs: bool,
}

impl Options {
    /// Whether a picture of this run may take the quick way (draw_quick.rs). If not, every picture is drawn with all
    /// its samples in full. (If so, one may still not: with lens blur, or more than 31 lamps.)
    pub(super) fn allows_quick_way(&self, sample_count: usize) -> bool {
        const WORDS_FOR_FULL_DRAWING: [&str; 7] =
            ["primary", "traversal", "noshadow", "sun16", "sunref", "lamps-all", "id"];
        sample_count == 16
            && !self.shades_all_samples
            && !self.shows_stored_light
            && !self.ignores_stored_light
            && !WORDS_FOR_FULL_DRAWING
                .iter()
                .any(|debug_word| self.has_debug_word(debug_word))
    }

    /// --debug names this word.
    pub(crate) fn has_debug_word(&self, debug_word: &str) -> bool {
        self.debug_words.split(',').any(|given_word| given_word == debug_word)
    }
}

#[derive(Default)]
pub struct RunStatistics {
    pub load_ms: f64,
    pub upload_ms: f64,
    pub ray_structures_ms: f64,
    /// by frame
    pub light_cache_ms_by_frame: Vec<f64>,
    pub light_point_count: usize,
    pub light_hash: u64,
    pub gpu_ms_by_frame: Vec<f64>,
    pub wall_ms_by_frame: Vec<f64>,
}

/// Up to so many lamps besides the sun a scene gets smoother shadows.
pub(super) const SMOOTH_LAMP_LIMIT: usize = 4;

/// A number from an environment variable: switches for tests.
pub(crate) fn number_from_environment(variable_name: &str, default_number: f32) -> f32 {
    std::env::var(variable_name)
        .ok()
        .and_then(|number_text| number_text.parse::<f32>().ok())
        .unwrap_or(default_number)
}
