//! `reevee exrstat` and `reevee exrdiff`: numbers about finished EXR pictures, for tests.
use crate::scene::{SkyImage, read_exr};
use std::path::Path;

/// FILE.exr x,y,w,h ...: the mean linear colour of each box.
pub fn print_means(arguments: &[String]) -> Result<(), String> {
    let picture = read_exr(Path::new(arguments.first().ok_or("file missing")?))?;
    let (picture_width, picture_height) = (picture.width as usize, picture.height as usize);
    for box_text in &arguments[1..] {
        let box_numbers: Vec<usize> = box_text.split(',').filter_map(|number| number.parse().ok()).collect();
        let [left, top, width, height] = box_numbers[..] else {
            continue;
        };
        let mut color_sums = [0f64; 3];
        for y in top..(top + height).min(picture_height) {
            for x in left..(left + width).min(picture_width) {
                let pixel_index = (y * picture_width + x) * 4;
                for (color, color_sum) in color_sums.iter_mut().enumerate() {
                    *color_sum += picture.rgba_values[pixel_index + color] as f64;
                }
            }
        }
        let [red, green, blue] = color_sums.map(|color_sum| color_sum / (width * height) as f64);
        println!("{box_text}: mean linear RGB {red:.4} {green:.4} {blue:.4}");
    }
    Ok(())
}

/// A.exr B.exr: how many pixels differ in any bit, the largest difference and where it is.
pub fn print_differences(arguments: &[String]) -> Result<(), String> {
    let read_picture = |argument_index: usize| -> Result<SkyImage, String> {
        read_exr(Path::new(arguments.get(argument_index).ok_or("file missing")?))
    };
    let (first_picture, second_picture) = (read_picture(0)?, read_picture(1)?);
    if (first_picture.width, first_picture.height) != (second_picture.width, second_picture.height) {
        return Err("sizes differ".into());
    }
    let (mut differing_count, mut largest_difference, mut largest_index) = (0usize, 0f32, 0usize);
    let pairs = first_picture
        .rgba_values
        .chunks_exact(4)
        .zip(second_picture.rgba_values.chunks_exact(4));
    for (pixel_index, (first_pixel, second_pixel)) in pairs
        .enumerate()
        .filter(|(_, (first_pixel, second_pixel))| first_pixel[..3] != second_pixel[..3])
    {
        differing_count += 1;
        let difference = (0..3)
            .map(|color| (first_pixel[color] - second_pixel[color]).abs())
            .fold(0f32, f32::max);
        if difference > largest_difference {
            (largest_difference, largest_index) = (difference, pixel_index);
        }
    }
    let width = first_picture.width as usize;
    println!(
        "{differing_count} pixels differ, largest linear difference {largest_difference:.6} at {},{}",
        largest_index % width,
        largest_index / width
    );
    Ok(())
}
