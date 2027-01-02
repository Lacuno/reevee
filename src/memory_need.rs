//! Does the shot fit into the memory? Asked once, when the light points are laid out: from then on nearly all sizes are
//! known, and nothing large but the geometry and the textures is there yet. Apple says of
//! `recommendedMaxWorkingSetSize`: about what the GPU can use "without affecting its runtime performance". More than
//! that is slow, not impossible: a warning. An error only for what no Mac can do: one buffer over `maxBufferLength`, or
//! more in use at the same time than the Mac has memory.
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

const GB: f64 = (1u64 << 30) as f64;

pub(crate) struct ShotSize {
    pub light_points: usize,
    pub light_passes: usize,
    /// lamps that have a place of their own in every light point
    pub lamp_slots: usize,
    /// as they stand in the scene, all still objects together
    pub placed_triangles: usize,
    pub pixels: usize,
    pub takes_pictures_from_others: bool,
    /// something moves or changes: the light of several moments is kept
    pub light_changes: bool,
    /// the lists of later rays are in use (late_rays.rs)
    pub keeps_late_rays: bool,
}

impl ShotSize {
    /// How many passes keep each lamp's own light.
    fn passes_with_slots(&self) -> usize {
        self.light_passes.saturating_sub(1).clamp(1, 3)
    }

    fn bytes_of_light_point(&self) -> usize {
        let lamp_slots = self.lamp_slots;
        let (position_byte_count, sun_byte_count, lamps_byte_count, lamp_list_byte_count, marks_byte_count) =
            (16, 8, 8 * (lamp_slots + 1), 8 + if lamp_slots > 0 { 8 } else { 0 }, 3);
        position_byte_count
            + 8 * self.light_passes
            + sun_byte_count
            + 8 * lamp_slots * self.passes_with_slots()
            + lamps_byte_count
            + lamp_list_byte_count
            + marks_byte_count
    }

    /// Measured on four scenes.
    fn bytes_of_pixel(&self) -> usize {
        match (self.keeps_late_rays, self.takes_pictures_from_others) {
            (false, false) => 555,
            (false, true) => 940,
            (true, false) => 1130,
            (true, true) => 1200,
        }
    }
}

/// Measured on the same scenes: the program with Metal's own part.
const PROGRAM_BYTE_COUNT: usize = 1757 << 20;
/// The light of other moments.
const BYTES_OF_OTHER_MOMENTS_PER_POINT: usize = 120;
/// The merged ray structures and what makes them.
const BYTES_OF_PLACED_TRIANGLE: usize = 164;
/// A picture full of glass leaves twice as many rays for later; nobody knows before it is drawn.
const LATE_RAY_BYTES_OF_PIXEL: usize = 1200;

struct MacMemory {
    /// what the GPU may use and stay fast
    gpu_byte_limit: usize,
    memory_byte_count: usize,
    buffer_byte_limit: usize,
}

impl MacMemory {
    /// REEVEE_FIT_TEST=GPU,MEMORY,BUFFER in GB: a smaller Mac, to test this.
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> MacMemory {
        let test_gb: Vec<f64> = std::env::var("REEVEE_FIT_TEST").map_or(vec![], |text| {
            text.split(',').filter_map(|number| number.parse().ok()).collect()
        });
        let test_value_or = |test_index: usize, real_byte_count: usize| {
            test_gb.get(test_index).map_or(real_byte_count, |gb| (gb * GB) as usize)
        };
        let physical_memory = objc2_foundation::NSProcessInfo::processInfo().physicalMemory();
        MacMemory {
            gpu_byte_limit: test_value_or(0, device.recommendedMaxWorkingSetSize() as usize),
            memory_byte_count: test_value_or(1, physical_memory as usize),
            buffer_byte_limit: test_value_or(2, device.maxBufferLength()),
        }
    }
}

/// Says what the shot needs and what there is; an error if it surely cannot fit.
pub(crate) fn check_shot_fits_memory(
    device: &ProtocolObject<dyn MTLDevice>,
    shot_size: &ShotSize,
) -> Result<(), String> {
    const ADVICE: &str = "Fewer light points help (--texel larger, --cache-budget smaller), or a smaller --res";
    let in_gb = |bytes: usize| bytes as f64 / GB;
    let mac_memory = MacMemory::new(device);
    let used_now = device.currentAllocatedSize();
    let light_point_byte_count = shot_size.light_points * shot_size.bytes_of_light_point();
    let other_moments_byte_count = if shot_size.light_changes {
        shot_size.light_points * BYTES_OF_OTHER_MOMENTS_PER_POINT
    } else {
        0
    };
    let least_byte_count = PROGRAM_BYTE_COUNT
        + used_now
        + light_point_byte_count
        + other_moments_byte_count
        + shot_size.placed_triangles * BYTES_OF_PLACED_TRIANGLE
        + shot_size.pixels * shot_size.bytes_of_pixel();
    let most_byte_count_at_once = least_byte_count
        + if shot_size.keeps_late_rays {
            shot_size.pixels * LATE_RAY_BYTES_OF_PIXEL
        } else {
            0
        };
    if crate::memory_book::detail_level() > 0 {
        eprintln!(
            "fit: now {used_now}, points {} x {}, placed {}, pixels {}, tween {}, moving {}, later {}",
            shot_size.light_points,
            shot_size.bytes_of_light_point(),
            shot_size.placed_triangles,
            shot_size.pixels,
            shot_size.takes_pictures_from_others,
            shot_size.light_changes,
            shot_size.keeps_late_rays
        );
    }
    // the largest buffer: each lamp's own light, or what the lamps give without a shadow
    let colors_per_point = (shot_size.lamp_slots * shot_size.passes_with_slots())
        .max(shot_size.lamp_slots + 1)
        .max(2);
    let largest_buffer_byte_count = shot_size.light_points * 8 * colors_per_point;
    if largest_buffer_byte_count > mac_memory.buffer_byte_limit {
        return Err(format!(
            "the light points need {:.1} GB in one piece, and this GPU gives up to {:.1} GB. {ADVICE}",
            in_gb(largest_buffer_byte_count),
            in_gb(mac_memory.buffer_byte_limit)
        ));
    }
    // (surely needed: what is there already and the light points, which stay to the end)
    if used_now + light_point_byte_count > mac_memory.memory_byte_count {
        return Err(format!(
            "the geometry, the textures and the light points alone need {:.1} GB, and this Mac has {:.1} GB. {ADVICE}",
            in_gb(used_now + light_point_byte_count),
            in_gb(mac_memory.memory_byte_count)
        ));
    }
    let needed_gb_text = if in_gb(most_byte_count_at_once) - in_gb(least_byte_count) < 0.5 {
        format!("{:.1}", in_gb(most_byte_count_at_once))
    } else {
        format!(
            "{:.1} to {:.1}",
            in_gb(least_byte_count),
            in_gb(most_byte_count_at_once)
        )
    };
    let (warning, advice) = if most_byte_count_at_once > mac_memory.gpu_byte_limit {
        ("warning: ", format!(". That may not fit, or be very slow. {ADVICE}"))
    } else {
        ("", String::new())
    };
    eprintln!(
        "{warning}memory: this shot needs about {needed_gb_text} GB, and {:.1} GB are available to the GPU{advice}",
        in_gb(mac_memory.gpu_byte_limit)
    );
    Ok(())
}
