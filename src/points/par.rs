//! Loops over millions of points on all cores: pick those that pass a test, copy a light, compare two, and the checksum
//! that the log prints. The result is the same however many threads take part.
use super::*;

const THREADS: usize = 12;

/// When two lights of a point count as different.
#[derive(Clone, Copy)]
pub(crate) struct Tolerance {
    /// the difference of a colour, as a share of the smaller one ...
    pub(crate) relative_share: f32,
    /// ... and so much on top
    pub(crate) absolute_floor: f32,
}

impl Tolerance {
    fn is_exceeded_by(self, [one_color, other_color]: [[f32; 3]; 2]) -> bool {
        (0..3).any(|channel| {
            (one_color[channel] - other_color[channel]).abs()
                > self.relative_share * one_color[channel].min(other_color[channel]) + self.absolute_floor
        })
    }
}

/// The points on which two light keyframes disagree: buried in one of them alone, or too different. `lamp_lights`: a group of
/// lamps whose light is kept apart counts too, at its greatest strength; else what only a lamp lights would be mixed
/// across the edge of a shadow.
pub(crate) fn points_that_differ(
    lights: [&GpuBuffer; 2],
    lamp_lights: Option<[&GpuBuffer; 2]>,
    point_count: usize,
    tolerance: Tolerance,
) -> Vec<u32> {
    const IS_BURIED: usize = 3; // (the fourth number)
    let [one_light, other_light] = lights.map(|buffer| Gpu::read_buffer::<[u16; 4]>(buffer, point_count));
    let Some(lamp_lights) = lamp_lights else {
        return indices_where(point_count, &|point_index| {
            let (one_light, other_light) = (&one_light[point_index], &other_light[point_index]);
            one_light != other_light
                && (one_light[IS_BURIED] != other_light[IS_BURIED]
                    || tolerance.is_exceeded_by([one_light, other_light].map(color_from_halves)))
        });
    };
    let [one_lamp_light, other_lamp_light] =
        lamp_lights.map(|buffer| Gpu::read_buffer::<[u16; 4]>(buffer, point_count));
    let sum_of_light = |stored_light: &[u16; 4], lamp_lights: &[u16; 4]| {
        let (stored_light, lamp_lights) = (color_from_halves(stored_light), color_from_halves(lamp_lights));
        [0, 1, 2].map(|channel| stored_light[channel] + lamp_lights[channel])
    };
    indices_where(point_count, &|point_index| {
        let is_same_light = one_light[point_index] == other_light[point_index]
            && one_lamp_light[point_index] == other_lamp_light[point_index];
        !is_same_light
            && (one_light[point_index][IS_BURIED] != other_light[point_index][IS_BURIED]
                || tolerance.is_exceeded_by([
                    sum_of_light(&one_light[point_index], &one_lamp_light[point_index]),
                    sum_of_light(&other_light[point_index], &other_lamp_light[point_index]),
                ]))
    })
}

/// The numbers below `count` for which `condition` is true, in order.
pub(crate) fn indices_where(candidate_count: usize, condition: &(dyn Fn(usize) -> bool + Sync)) -> Vec<u32> {
    let indices_per_part = candidate_count.div_ceil(THREADS).max(1);
    std::thread::scope(|scope| {
        let parts: Vec<_> = (0..candidate_count)
            .step_by(indices_per_part)
            .map(|first_index| {
                scope.spawn(move || {
                    (first_index..(first_index + indices_per_part).min(candidate_count))
                        .filter(|&candidate_index| condition(candidate_index))
                        .map(|candidate_index| candidate_index as u32)
                        .collect::<Vec<u32>>()
                })
            })
            .collect();
        let found_by_part: Vec<_> = parts.into_iter().map(|part| part.join().unwrap()).collect();
        found_by_part.concat()
    })
}

/// `change_element` for every element with its number.
pub(crate) fn for_each_in_parallel<T: Send>(all_elements: &mut [T], change_element: &(dyn Fn(usize, &mut T) + Sync)) {
    let elements_per_part = all_elements.len().div_ceil(THREADS).max(1);
    std::thread::scope(|scope| {
        for (part_index, elements_of_part) in all_elements.chunks_mut(elements_per_part).enumerate() {
            scope.spawn(move || {
                let first_index = part_index * elements_per_part;
                elements_of_part
                    .iter_mut()
                    .enumerate()
                    .for_each(|(index_in_part, element)| change_element(first_index + index_in_part, element));
            });
        }
    });
}

/// Copies the light of the first points.
pub(crate) fn copy_stored_light(target_buffer: &GpuBuffer, source_buffer: &GpuBuffer, point_count: usize) {
    const COPYING_THREADS: usize = 8;
    /// (a shared Metal buffer; every thread writes its own part)
    struct SharedBuffer(GpuBuffer);
    unsafe impl Send for SharedBuffer {}
    let light_bits: &[u64] = Gpu::read_buffer(source_buffer, point_count);
    let points_per_part = point_count.div_ceil(COPYING_THREADS).max(1);
    std::thread::scope(|scope| {
        for (part_index, light_bits_of_part) in light_bits.chunks(points_per_part).enumerate() {
            let target_buffer = SharedBuffer(target_buffer.clone());
            scope.spawn(move || {
                let target_buffer = target_buffer;
                Gpu::write_buffer_at(&target_buffer.0, part_index * points_per_part, light_bits_of_part)
            });
        }
    });
}

/// A hash of the light of the first points, the same in every process.
pub(crate) fn hash_of_stored_light(light_buffer: &GpuBuffer, point_count: usize) -> u64 {
    const PARTS: usize = 16;
    const HASH_START: u64 = 0xcbf29ce484222325; // (FNV's numbers, with a turn of the bits)
    let add_to_hash = |hash: u64, &light_bits: &u64| (hash ^ light_bits).wrapping_mul(0x100000001b3).rotate_left(23);
    if point_count == 0 {
        return 0;
    }
    let light_bits: &[u64] = Gpu::read_buffer(light_buffer, point_count);
    let hashes: Vec<u64> = std::thread::scope(|scope| {
        let parts: Vec<_> = light_bits
            .chunks(point_count.div_ceil(PARTS))
            .map(|part| scope.spawn(move || part.iter().fold(HASH_START, add_to_hash)))
            .collect();
        parts.into_iter().map(|part| part.join().unwrap()).collect()
    });
    hashes.iter().fold(point_count as u64, add_to_hash)
}
