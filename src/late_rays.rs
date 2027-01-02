//! The memory for rays that the shading leaves in lists, to be traced together (shaders/21_lists_layers.metal).
use crate::gpu::{Gpu, GpuBuffer};

/// So many entries of each list: mirror images, surfaces, uses of an image, rays, and the heads of the samples' lists.
pub(crate) type LateEntryCounts = [u32; 5];
/// The bytes of one entry (`LaterMirror`, `LaterSurface`, `MirrorUse`, `LaterRay` there, and the heads).
pub(crate) const BYTES_PER_LATE_ENTRY: [usize; 5] = [40, 80, 24, 16, 8];
/// Beside each mirror image: how the sun falls on it (`LaterSun`).
const BYTES_PER_SUN_OF_IMAGE: usize = 24;
const RAY_LIST: usize = 3;
/// The rounds that the kernels go through, as they read them: 0 and 1 for surfaces, 2 for what lies behind glass.
pub(crate) const ROUND_NUMBERS: [u32; 3] = [0, 1, 2];

fn bytes_of_lists(entry_counts: &LateEntryCounts) -> usize {
    entry_counts
        .iter()
        .zip(BYTES_PER_LATE_ENTRY)
        .map(|(&entry_count, bytes_per_entry)| entry_count as usize * bytes_per_entry)
        .sum()
}

/// Out: the buffer of the counters and the one of the lists.
pub(crate) fn new_late_ray_buffers(gpu: &Gpu, list_capacities: &LateEntryCounts) -> (GpuBuffer, GpuBuffer) {
    const COUNTER_BYTES: usize = 512;
    let lists_byte_count = bytes_of_lists(list_capacities) + list_capacities[0] as usize * BYTES_PER_SUN_OF_IMAGE;
    (
        gpu.new_shared_buffer(COUNTER_BYTES),
        gpu.new_private_buffer(lists_byte_count),
    )
}

/// What the first pictures of a run needed of these lists. Before them nobody knows, so the first room is large (one
/// shot used 110 of its 606 bytes a pixel).
#[derive(Default)]
pub(crate) struct LateRaysUsed {
    most_entries: LateEntryCounts,
    most_lamp_rays: u32,
    picture_count: u32,
}

impl LateRaysUsed {
    /// Counts a finished picture. After the first one (with room for three times its need) and after the second one
    /// (twice): a smaller room, where that saves a quarter or more. After the first too, because a shot whose light is
    /// mixed stores two light keyframes before its second picture and may need the most memory just then. The lamps'
    /// rays lie in the same memory, behind 32 bytes a pixel.
    pub(crate) fn smaller_capacities(
        &mut self,
        needed_entries: LateEntryCounts,
        lamp_ray_count: u32,
        list_capacities: &LateEntryCounts,
        pixel_count: u32,
    ) -> Option<LateEntryCounts> {
        const LAMP_BYTES_OF_PIXEL: usize = 32;
        self.most_entries =
            std::array::from_fn(|list_index| self.most_entries[list_index].max(needed_entries[list_index]));
        self.most_lamp_rays = self.most_lamp_rays.max(lamp_ray_count);
        self.picture_count += 1;
        // REEVEE_LATER_FIT: how many times the need; 0: never smaller. Under 1 the next picture has too little: a test
        // of drawing again
        let reserve_factor = std::env::var("REEVEE_LATER_FIT")
            .ok()
            .and_then(|text| text.parse::<f64>().ok())
            .unwrap_or(2.0);
        if self.picture_count > 2 || reserve_factor <= 0.0 {
            return None;
        }
        let reserve_factor = if self.picture_count == 1 {
            1.5 * reserve_factor
        } else {
            reserve_factor
        };
        // (at least one for every fourth pixel: one shot went from hardly any mirror images to 0.08 a pixel)
        let least_entries = pixel_count / 4;
        let mut smaller: LateEntryCounts = std::array::from_fn(|list_index| {
            ((self.most_entries[list_index] as f64 * reserve_factor) as u32)
                .max(least_entries)
                .min(list_capacities[list_index])
        });
        let lamp_byte_count = pixel_count as usize * LAMP_BYTES_OF_PIXEL
            + (self.most_lamp_rays as f64 * reserve_factor) as usize * BYTES_PER_LATE_ENTRY[RAY_LIST];
        let missing_byte_count = lamp_byte_count.saturating_sub(bytes_of_lists(&smaller));
        smaller[RAY_LIST] += (missing_byte_count as u32).div_ceil(BYTES_PER_LATE_ENTRY[RAY_LIST] as u32);
        (bytes_of_lists(&smaller) < bytes_of_lists(list_capacities) / 4 * 3).then_some(smaller)
    }
}
