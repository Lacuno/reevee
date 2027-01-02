//! What the shaders may take as given for the whole run: with these #define lines the compiler drops the code for what
//! a scene has not, and for the tests.
use crate::render::Options;
use crate::scene::SceneDescription;
use crate::types::*;

/// One library of kernels; the bits `mask` of a frame's flags always have the values `value`.
#[derive(Clone, Copy, Default)]
pub(crate) struct CompiledFlags {
    library_number: u32,
    fixed_flag_mask: u32,
    fixed_flag_values: u32,
    /// the LEAN_ bits; none: they can change
    lean_bits: Option<u32>,
    pub(crate) has_only_rectangle_lamps: bool,
    /// some surface can be a rough mirror (rough_mirrors.rs), or a test leaves it open
    pub(crate) has_rough_mirrors: bool,
}

const PICTURE_LIBRARY: u32 = 1;
const LIGHT_LIBRARY: u32 = 2;

impl CompiledFlags {
    pub(crate) fn define_lines(&self) -> String {
        let mut define_lines = format!(
            "#define ZN_PART {}\n#define ZN_FLAG_MASK {}u\n#define ZN_FLAG_VALUES {}u\n",
            self.library_number, self.fixed_flag_mask, self.fixed_flag_values
        );
        if let Some(lean_bits) = self.lean_bits {
            define_lines += &format!("#define ZN_LEAN_BITS {lean_bits}u\n");
        }
        if self.has_only_rectangle_lamps {
            define_lines += "#define ZN_ONLY_RECTANGLE_LAMPS 1\n";
        }
        if !self.has_rough_mirrors {
            define_lines += "#define ZN_NO_ROUGH_MIRRORS 1\n";
        }
        define_lines
    }

    /// A frame whose flags are not what its kernels were compiled for would be drawn wrong without a word.
    pub(crate) fn check_frame_flags(&self, frame_flags: u32) -> Result<(), String> {
        if frame_flags & self.fixed_flag_mask == self.fixed_flag_values {
            return Ok(());
        }
        Err(format!(
            "flags {frame_flags:#x}, but the shaders were compiled for {:#x} in {:#x}",
            self.fixed_flag_values, self.fixed_flag_mask
        ))
    }
}

/// All lamps but suns are rectangles.
pub(crate) fn has_only_rectangle_lamps(description: &SceneDescription) -> bool {
    description.lights.iter().all(|light| {
        let shape = light.shape.as_deref().unwrap_or("").to_ascii_uppercase();
        let is_round = matches!(shape.as_str(), "DISK" | "ELLIPSE");
        light.kind.eq_ignore_ascii_case("SUN") || light.kind.eq_ignore_ascii_case("AREA") && !is_round
    })
}

/// For the library of the pictures and for that of the light. Tests leave everything open.
pub(crate) fn flags_to_compile(
    description: &SceneDescription,
    options: &Options,
    has_sky: bool,
    has_rough_mirrors: bool,
) -> [CompiledFlags; 2] {
    let is_a_test = !options.debug_words.is_empty()
        || !options.left_out_light_kinds.is_empty()
        || options.shows_stored_light
        || options.shades_all_samples
        || options.ignores_stored_light
        || std::env::var("REEVEE_OPEN").is_ok();
    if is_a_test {
        return [PICTURE_LIBRARY, LIGHT_LIBRARY].map(|library_number| CompiledFlags {
            library_number,
            has_rough_mirrors: true,
            ..Default::default()
        });
    }
    const TEST_FLAGS: u32 = F_SHOW_STORED_LIGHT
        | F_ONLY_FIRST_HITS
        | F_NO_SUN_SHADOWS
        | F_NO_REFLECTIONS
        | F_SHOW_IDS
        | F_ONLY_TRAVERSAL
        | F_TRACE_SUN_AT_BOUNCES
        | F_NO_TIEBREAK
        | F_SIXTEEN_SUNS
        | F_ALL_SUNS
        | F_ASK_ALL_LAMPS
        | F_ALWAYS_CHECK_COINCIDENCE;
    const WORLD_FLAGS: u32 = F_SUN | F_AMBIENT | F_HAZE | F_SKY | F_GLOSSY_SKY;
    const PICTURE_FLAGS: u32 = F_SHADE_ONCE | F_ONE_SHADOW_WALK;
    const ALL_LEAN_BITS: u32 = 63;
    let world = &description.world;
    let has_sun = description
        .lights
        .iter()
        .any(|light_flags| light_flags.kind.eq_ignore_ascii_case("SUN"));
    let glossy_rays_see_sky = world.sky_rays.as_deref().is_some_and(|rays| rays.contains("glossy"));
    let world_flag_values = [
        (has_sun, F_SUN),
        (world.ambient.is_some(), F_AMBIENT),
        (world.haze.is_some(), F_HAZE),
        (has_sky, F_SKY),
        (
            has_sky && (world.ambient.is_none() || glossy_rays_see_sky),
            F_GLOSSY_SKY,
        ),
    ]
    .into_iter()
    .filter(|(is_set, _)| *is_set)
    .fold(0, |flags, (_, flag)| flags | flag);
    let light_flags = CompiledFlags {
        library_number: LIGHT_LIBRARY,
        fixed_flag_mask: TEST_FLAGS | WORLD_FLAGS | PICTURE_FLAGS,
        fixed_flag_values: world_flag_values,
        lean_bits: None,
        has_only_rectangle_lamps: has_only_rectangle_lamps(description),
        has_rough_mirrors: true,
    };
    let picture_flags = CompiledFlags {
        library_number: PICTURE_LIBRARY,
        fixed_flag_values: world_flag_values | PICTURE_FLAGS,
        lean_bits: Some(if options.uses_lean_way { ALL_LEAN_BITS } else { 0 }),
        has_rough_mirrors,
        ..light_flags
    };
    [picture_flags, light_flags]
}
