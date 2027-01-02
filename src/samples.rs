//! The samples of a pixel: how numbers are spread over the pixel, the shutter and the sun's disc, and which four of the
//! 16 stand for all.
use crate::types::*;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

/// The numbers 0 to `count` - 1 in an order that looks random and is the same in every run.
pub(crate) fn shuffled_numbers(length: usize, seed: u64) -> Vec<usize> {
    let mut numbers: Vec<usize> = (0..length).collect();
    let mut random_state = seed;
    for last_index in (1..length).rev() {
        random_state = random_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let other_index = ((random_state >> 33) as usize) % (last_index + 1);
        numbers.swap(last_index, other_index);
    }
    numbers
}

/// Van der Corput's sequence: 0, 1/2, 1/4, 3/4, ... Any stretch of it covers 0 to 1 evenly.
pub(crate) fn radical_inverse(index: u32) -> f32 {
    index.reverse_bits() as f32 * 2.328_306_4e-10
}

/// Blender's pixel filter, a Blackman-Harris window of this width. Out: a function from a number between 0 and 1 to a
/// distance from the pixel's middle, so that evenly spread numbers fall as densely as the filter is high.
pub(crate) fn new_blackman_harris_filter(width_pixels: f32) -> impl Fn(f32) -> f32 {
    const FILTER_STEPS: usize = 1024;
    // the filter summed up from the left, then scaled to end at 1
    let mut share_left_of = vec![0f64; FILTER_STEPS + 1];
    for step in 0..FILTER_STEPS {
        let angle = 2.0 * std::f64::consts::PI * ((step as f64 + 0.5) / FILTER_STEPS as f64);
        let filter_height =
            0.35875 - 0.48829 * angle.cos() + 0.14128 * (2.0 * angle).cos() - 0.01168 * (3.0 * angle).cos();
        share_left_of[step + 1] = share_left_of[step] + filter_height.max(0.0);
    }
    let total = share_left_of[FILTER_STEPS];
    share_left_of.iter_mut().for_each(|share| *share /= total);
    move |wanted_share: f32| {
        let wanted_share = wanted_share as f64;
        let step = share_left_of
            .partition_point(|&share| share < wanted_share)
            .clamp(1, FILTER_STEPS);
        let (share_before, share_after) = (share_left_of[step - 1], share_left_of[step]);
        let within_step = if share_after > share_before {
            (wanted_share - share_before) / (share_after - share_before)
        } else {
            0.5
        };
        let place_in_window = ((step - 1) as f64 + within_step) / FILTER_STEPS as f64;
        ((place_in_window - 0.5) * width_pixels as f64) as f32
    }
}

/// A point of the unit square as a point of the unit disc; evenly spread ones stay evenly spread (Shirley and Chiu).
pub(crate) fn point_on_disc(u: f32, v: f32) -> (f32, f32) {
    let (x, y) = (2.0 * u - 1.0, 2.0 * v - 1.0);
    if x == 0.0 && y == 0.0 {
        return (0.0, 0.0);
    }
    let (radius, angle) = if x.abs() > y.abs() {
        (x, FRAC_PI_4 * (y / x))
    } else {
        (y, FRAC_PI_2 - FRAC_PI_4 * (x / y))
    };
    (radius * angle.cos(), radius * angle.sin())
}

/// The four samples of the quick pass: those whose places in the pixel (and so in the shutter's time) have the mean and
/// the spread of all 16. One choice for every pixel and, the pattern being fixed, for every frame.
pub(crate) fn choose_quick_samples(samples: &[CameraSample], rim_points: [[f32; 4]; 16]) -> QuickSamples {
    let sample_indices: Vec<usize> = (0..samples.len()).collect();
    let mean_and_spread_of_all = mean_and_spread(samples, &sample_indices);
    let mut best = (f32::MAX, [0usize; 4]);
    for first_sample in 0..samples.len() {
        for second_sample in first_sample + 1..samples.len() {
            for third_sample in second_sample + 1..samples.len() {
                for fourth_sample in third_sample + 1..samples.len() {
                    let four_samples = [first_sample, second_sample, third_sample, fourth_sample];
                    let error = weighted_difference(&mean_and_spread(samples, &four_samples), &mean_and_spread_of_all);
                    if error < best.0 {
                        best = (error, four_samples);
                    }
                }
            }
        }
    }
    QuickSamples {
        sample_indices: best.1.map(|sample_index| sample_index as u32),
        lobe_points: std::array::from_fn(|point_index| {
            let share_along_lobe = (point_index as f32 + 0.5) / 4.0;
            [share_along_lobe, radical_inverse(point_index as u32) + 0.125, 0.0, 0.0]
        }),
        rim_points,
    }
}

/// The means of x, y, x * x, y * y and x * y of these samples' places in the pixel.
fn mean_and_spread(samples: &[CameraSample], chosen_indices: &[usize]) -> [f32; 5] {
    let mean = |term_of: fn([f32; 2]) -> f32| {
        let term_values = chosen_indices.iter().map(|&sample_index| {
            let [x, y, ..] = samples[sample_index].pixel_offset_lamp_and_lobe_numbers;
            term_of([x, y])
        });
        term_values.sum::<f32>() / chosen_indices.len() as f32
    };
    [
        mean(|[x, _]| x),
        mean(|[_, y]| y),
        mean(|[x, _]| x * x),
        mean(|[_, y]| y * y),
        mean(|[x, y]| x * y),
    ]
}

/// The two means count four times as much as the spread.
fn weighted_difference(of_four: &[f32; 5], of_all: &[f32; 5]) -> f32 {
    of_four
        .iter()
        .zip(of_all)
        .zip([4.0, 4.0, 1.0, 1.0, 1.0])
        .map(|((mean_of_four, mean_of_all), weight)| (mean_of_four - mean_of_all).powi(2) * weight)
        .sum()
}
