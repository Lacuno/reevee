//! The records and flags the kernels share with the frame loop (the shaders have the same ones), and what the shaders may take as fixed for a run.
use crate::gpu::{self, Buf, Gpu};
use crate::render::Opts;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct GMesh {
    pub(crate) vtx_off: u32,
    pub(crate) idx_off: u32,
    pub(crate) tri_off: u32,
    pub(crate) tri_count: u32,
    pub(crate) vtx_count: u32,
    pub(crate) cache_vertex_mode: u32,
    pub(crate) cache_two_sided: u32,
    pub(crate) cache_half: u32,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct GInst {
    pub(crate) m: [[f32; 4]; 3],
    pub(crate) n: [[f32; 4]; 3],
    pub(crate) mesh: u32,
    pub(crate) mat_off: u32,
    pub(crate) mat_count: u32,
    pub(crate) cache_base: u32,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct GMat {
    pub(crate) base_color: [f32; 4],
    pub(crate) emission: [f32; 4],
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    pub(crate) ior: f32,
    pub(crate) transmission: f32,
    pub(crate) specular: f32,
    pub(crate) slot_rho: i32, // linear cache slot of the reflectance (animated materials), -1 none
    pub(crate) slot_em: i32,  // linear cache slot of the emission, -1 none
    pub(crate) pad_s2: f32,
    pub(crate) alpha: f32,
    pub(crate) normal_strength: f32,
    pub(crate) sh_alpha: f32,
    pub(crate) bsdf: f32,
    pub(crate) tex_base: i32,
    pub(crate) tex_metal: i32,
    pub(crate) tex_rough: i32,
    pub(crate) tex_normal: i32,
    pub(crate) tex_alpha: i32,
    pub(crate) tex_emission: i32,
    pub(crate) alpha_mode: i32,
    pub(crate) flags: i32,
    pub(crate) zfunc: u32,
    pub(crate) zpar: u32,
    pub(crate) zlobe: u32,
    pub(crate) zpad: u32,
    pub(crate) zattr: [i32; 4],
}
/// The touch kernel's own values: the changes' box, the ray counts of its two sets, and what kinds of change there are.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct TouchP {
    pub(crate) lo: [f32; 4],
    pub(crate) hi: [f32; 4],
    pub(crate) k0: u32,
    pub(crate) k1: u32,
    pub(crate) any_tr: u32,
    pub(crate) any_mat: u32,
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct Frame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) nsamples: u32,
    pub(crate) flags: u32,
    pub(crate) sun_irr: [f32; 4],
    pub(crate) sun_dir: [f32; 4],
    pub(crate) ambient: [f32; 4],
    pub(crate) haze: [f32; 4],
    pub(crate) shaper: [f32; 4],
    pub(crate) box_lo: [f32; 4], // (cache_pass: the box of the changed triangles)
    pub(crate) box_hi: [f32; 4],
    pub(crate) haze_dist: f32,
    pub(crate) sky_strength: f32,
    pub(crate) pixel_angle: f32,
    pub(crate) lut_n: f32,
    pub(crate) sun_tan: f32,
    pub(crate) clip_start: f32,
    pub(crate) spec_rough_trace: f32,
    pub(crate) near_max: f32,
    pub(crate) ntex: u32,
    pub(crate) npoints: u32,
    pub(crate) nrays: u32,
    pub(crate) pass: u32,
    pub(crate) nlights: u32,
    pub(crate) nslots: u32,
    pub(crate) sample0: u32,
    pub(crate) pad3: u32,
    pub(crate) acols: u32,
    pub(crate) tie_cells: u32, // where in the material slots' buffer (in words) the cells of tie.rs begin, and their bits
    pub(crate) tie_bits: u32,
    pub(crate) pad6: u32,
    pub(crate) pad: [u32; 3],
    pub(crate) lean: u32, // the LEAN_ bits (shaders, `lean`)
    pub(crate) coarse: u32,
    pub(crate) last: u32,
    pub(crate) split: u32,
    pub(crate) hot: u32, // (light passes: where the places on small bright surfaces begin in the lamps' buffer << 16 | how many)
    pub(crate) rays: gpu::Rays, // (filled in by gpu.rs, for the shaders' intersection functions)
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct SampleP {
    pub(crate) cam_pos: [f32; 4],
    pub(crate) cam_fwd: [f32; 4],
    pub(crate) cam_x: [f32; 4],
    pub(crate) cam_y: [f32; 4],
    pub(crate) jit: [f32; 4],
    pub(crate) sun: [f32; 4],
    pub(crate) lsmp: [f32; 4],  // the sample's point on area / sphere lights
    pub(crate) lens: [f32; 4],  // world offset on the aperture, w = focus distance (0: pinhole)
    pub(crate) cam_z: [f32; 4], // the camera's view direction
    pub(crate) sunt: [f32; 4],  // the penumbra test's sun direction
    pub(crate) sun4: [[f32; 4]; 4], // the penumbra estimate's (4 x nsamples in all)
    pub(crate) sun16: [[f32; 4]; 16], // a wide penumbra's: 64 for each 4 x 4 block of pixels, others in each of four blocks
}
/// A light for the kernels (see GLight in the shaders).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default, PartialEq)]
pub(crate) struct GLight {
    pub(crate) c: [f32; 4],
    pub(crate) u: [f32; 4],
    pub(crate) v: [f32; 4],
    pub(crate) nl: [f32; 4],
    pub(crate) rad: [f32; 4],
    pub(crate) p: [f32; 4],
}
/// Room for so many places on small bright surfaces behind the lamps (the shaders' HOT_MAX).
pub(crate) const HOT_MAX: usize = 4096;
/// ... and so many are used.
pub(crate) const HOT_N: usize = 1024;
/// How many of them a seen point sends a ray to where glowing things light the scene.
pub(crate) const GLOW_RAYS: usize = 128;
/// Room for so many cells in the table of their densities.
pub(crate) const HOT_TABLE: usize = 1 << 20;
pub(crate) const ROUNDS: [u32; 3] = [0, 1, 2];
/// shaders/21_lists_layers.metal, `Later`: the bytes of a mirror image (LMir), a surface (LSurf), a use of an image (LUse), a ray (LRay) and a sample's list heads.
pub(crate) const LATER_BYTES: [usize; 5] = [40, 80, 24, 16, 8];
/// Memory with room for so many of each.
pub(crate) fn later_room(gpu: &Gpu, room: [u32; 5]) -> (Buf, Buf, [u32; 5]) {
    let bytes = room.iter().zip(LATER_BYTES).map(|(&n, b)| n as usize * b).sum::<usize>() + room[0] as usize * 24; // (24: LSun)
    (gpu.buffer(512), gpu.private_buffer(bytes), room)
}
/// What the first pictures of a run needed of these lists. Before them nobody knows, so the first room is large (a test shot used 110 of its 606 bytes a pixel).
#[derive(Default)]
pub(crate) struct LaterSeen {
    most: [u32; 5],
    lamp_rays: u32,
    pictures: u32,
}
impl LaterSeen {
    /// Counts a finished picture; after the first and the second one a smaller room, where that saves a quarter or more (after the first too, for three times its need: a shot whose
    /// light is mixed stores two anchors before its second picture, and a test shot needed the most memory just then). `lamp_rays`: these lie in the same memory, behind 32 bytes a pixel.
    pub(crate) fn fit(&mut self, need: [u32; 5], lamp_rays: u32, room: [u32; 5], pixels: u32) -> Option<[u32; 5]> {
        self.most = std::array::from_fn(|i| self.most[i].max(need[i]));
        self.lamp_rays = self.lamp_rays.max(lamp_rays);
        self.pictures += 1;
        // (REEVEE_LATER_FIT: how many times the need; 0: never smaller. Under 1 the next picture has too little: a test of the drawing again)
        let times = std::env::var("REEVEE_LATER_FIT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(2.0);
        if self.pictures > 2 || times <= 0.0 {
            return None;
        }
        let times = if self.pictures == 1 { 1.5 * times } else { times };
        let bytes = |r: &[u32; 5]| r.iter().zip(LATER_BYTES).map(|(&n, b)| n as usize * b).sum::<usize>();
        let mut less: [u32; 5] = std::array::from_fn(|i| ((self.most[i] as f64 * times) as u32).max(pixels / 4).min(room[i])); // (a quarter: a test shot went from hardly any mirror images to 0.08 a pixel)
        let lamps = pixels as usize * 32 + (self.lamp_rays as f64 * times) as usize * 16;
        less[3] += (lamps.saturating_sub(bytes(&less)) as u32).div_ceil(LATER_BYTES[3] as u32);
        (bytes(&less) < bytes(&room) / 4 * 3).then_some(less)
    }
}
/// What the shaders may take as given for the whole run (shaders, `fl` and `lean`): the bits `mask` of a frame's flags have the value `val`.
#[derive(Clone, Copy, Default)]
pub(crate) struct Fixed {
    pub(crate) part: u32,
    pub(crate) mask: u32,
    pub(crate) val: u32,
    pub(crate) lean: Option<u32>,
    pub(crate) rects: bool,
    /// some surface can be a rough mirror (`mirrors.rs`), or a test leaves it open
    pub(crate) mirrors: bool,
}
impl Fixed {
    pub(crate) fn defines(&self) -> String {
        let mut s = format!("#define ZN_PART {}\n#define ZN_FL_MASK {}u\n#define ZN_FL_VAL {}u\n", self.part, self.mask, self.val);
        if let Some(l) = self.lean {
            s += &format!("#define ZN_LEAN {l}u\n");
        }
        if self.rects {
            s += "#define ZN_RECTS 1\n";
        }
        if !self.mirrors {
            s += "#define ZN_NO_MORE 1\n";
        }
        s
    }
    /// A frame whose flags are not what its kernels were compiled for would be drawn wrong without a word.
    pub(crate) fn check(&self, flags: u32) -> Result<(), String> {
        if flags & self.mask != self.val { Err(format!("flags {flags:#x}, but the shaders were compiled for {:#x} in {:#x}", self.val, self.mask)) } else { Ok(()) }
    }
}
/// Only suns and rectangles for lamps.
pub(crate) fn only_rects(j: &crate::scene::SceneJson) -> bool {
    j.lights.iter().all(|l| l.kind.eq_ignore_ascii_case("SUN") || l.kind.eq_ignore_ascii_case("AREA") && !matches!(l.shape.as_deref().unwrap_or("").to_ascii_uppercase().as_str(), "DISK" | "ELLIPSE"))
}
/// The pictures' kernels' and the light's (test switches leave everything open).
pub(crate) fn fixed_flags(j: &crate::scene::SceneJson, o: &Opts, has_sky: bool, mirrors: bool) -> [Fixed; 2] {
    let rects = only_rects(j);
    if !o.debug.is_empty() || !o.ablate.is_empty() || o.show_cache || o.shade_all || o.no_cache || std::env::var("REEVEE_OPEN").is_ok() {
        return [1, 2].map(|part| Fixed { part, mirrors: true, ..Default::default() });
    }
    const TESTS: u32 = F_SHOW_CACHE | F_DBG_PRIMARY | F_DBG_NOSHADOW | F_DBG_NOREFL | F_DBG_ID | F_DBG_TRAVERSAL | F_ACCUM | F_RESOLVE | F_CACHE_SUNRAY | F_NO_TIEBREAK | F_SUN16 | F_SUNREF | F_LAMPS_ALL | F_TIE_ALL;
    let sun = j.lights.iter().any(|l| l.kind.eq_ignore_ascii_case("SUN"));
    let glossy = has_sky && (j.world.ambient.is_none() || j.world.sky_rays.as_deref().is_some_and(|r| r.contains("glossy")));
    let bit = |on: bool, b: u32| if on { b } else { 0 };
    let world = bit(sun, F_SUN) | bit(j.world.ambient.is_some(), F_AMBIENT) | bit(j.world.haze.is_some(), F_HAZE) | bit(has_sky, F_SKY) | bit(glossy, F_GLOSSY_SKY);
    let mask = TESTS | F_SUN | F_AMBIENT | F_HAZE | F_SKY | F_GLOSSY_SKY | F_ONCE | F_SH_ONEWALK;
    let lean = Some(if o.lean { 63 } else { 0 });
    [Fixed { part: 1, mask, val: world | F_ONCE | F_SH_ONEWALK, lean, rects, mirrors }, Fixed { part: 2, mask, val: world, lean: None, rects, mirrors: true }]
}
/// The four samples of the quick pass (their numbers), their points on a glossy lobe, and the 16 points of the sun's rim in order.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct QuickP {
    pub(crate) si: [u32; 4],
    pub(crate) u: [[f32; 4]; 4],
    pub(crate) rim: [[f32; 4]; 16],
}
pub(crate) const MAX_SLOTS: usize = 12;
/// The pixel filter's window = FILTER_SCALE x Blender's filter_size (measured against EEVEE's finals:
/// one frame 1.565 px, Reevee at 2.8 px 1.571; another 1.503 and 1.506; 3.0 px was 3 % soft)
pub(crate) const FILTER_SCALE: f32 = 1.87;

pub(crate) const F_HAZE: u32 = 1;
pub(crate) const F_AMBIENT: u32 = 2;
pub(crate) const F_SKY: u32 = 4;
pub(crate) const F_LUT: u32 = 8;
pub(crate) const F_EXR: u32 = 16;
pub(crate) const F_CACHE: u32 = 32;
pub(crate) const F_SUN: u32 = 64;
pub(crate) const F_SHOW_CACHE: u32 = 128;
// (what each one does: shaders/11_flags_scene.metal)
pub(crate) const F_DBG_PRIMARY: u32 = 256;
pub(crate) const F_DBG_NOSHADOW: u32 = 512;
pub(crate) const F_DBG_NOREFL: u32 = 1024;
pub(crate) const F_GLOSSY_SKY: u32 = 2048;
pub(crate) const F_DBG_ID: u32 = 8192;
pub(crate) const F_DBG_TRAVERSAL: u32 = 16384;
pub(crate) const F_ACCUM: u32 = 32768;
pub(crate) const F_RESOLVE: u32 = 65536;
pub(crate) const F_SH_ONEWALK: u32 = 262144;
pub(crate) const F_CACHE_SUNRAY: u32 = 524288;
pub(crate) const F_NO_TIEBREAK: u32 = 1048576;
pub(crate) const F_SUN16: u32 = 2097152;
pub(crate) const F_ONCE: u32 = 4194304;
pub(crate) const F_SUNREF: u32 = 8388608;
pub(crate) const F_LAMPS_ALL: u32 = 16777216;
pub(crate) const F_TIE_ALL: u32 = 33554432;
pub(crate) const F_CELL_MEAN: u32 = 67108864;
pub(crate) const F_VIS: u32 = 131072;
pub(crate) const MF_CULL: i32 = 1;
pub(crate) const MF_ALPHA: i32 = 2;
pub(crate) const MF_ALPHA_FROM_A: i32 = 4;
pub(crate) const MF_HAZE: i32 = 8;
pub(crate) const MF_SH_ALPHA: i32 = 16;
pub(crate) const MF_GRAPH: i32 = 32;
pub(crate) const MF_CLEAR: i32 = 64;
pub(crate) const MF_TINTED: i32 = 128;
pub(crate) const MF_NO_MIRROR: i32 = 256;
pub(crate) const MF_ABSORB: i32 = 512;
