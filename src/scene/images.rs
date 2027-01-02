//! Images, the sky and the table of colours.
use super::*;

/// The largest picture that Metal takes on Apple's GPUs, in pixels a side.
const LARGEST_TEXTURE_SIDE: u32 = 16_384;

/// All images of a scene, in parallel: unpacking PNG and JPEG is slow. One that cannot be read becomes grey.
pub(super) fn read_textures(
    scene_folder: &Path,
    descriptions: &[TextureDescription],
    warnings: &mut Vec<String>,
) -> Vec<Texture> {
    let equal_images = find_equal_images(scene_folder, descriptions);
    let read_results: Vec<Result<Texture, String>> = std::thread::scope(|scope| {
        let threads: Vec<_> = descriptions
            .iter()
            .zip(equal_images)
            .map(|(description, equal_image)| {
                let image_path = scene_folder.join(&description.file);
                let is_srgb = is_srgb_texture(description);
                scope.spawn(move || match equal_image {
                    Some(_) => Ok(Texture {
                        width: 1,
                        height: 1,
                        is_srgb,
                        same_as_texture: equal_image,
                        ..Default::default()
                    }),
                    None => read_texture(&image_path, is_srgb),
                })
            })
            .collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    read_results
        .into_iter()
        .enumerate()
        .map(|(image_index, texture)| {
            texture.unwrap_or_else(|error| {
                warnings.push(format!("texture {image_index}: {error} (grey used)"));
                Texture {
                    width: 1,
                    height: 1,
                    bytes: Some(vec![128, 128, 128, 255]),
                    ..Default::default()
                }
            })
        })
        .collect()
}

fn is_srgb_texture(texture_description: &TextureDescription) -> bool {
    !texture_description.colorspace.to_ascii_lowercase().contains("non") // ("Non-Color")
}

/// For each image the first one with the same contents, of the same kind. Exports often hold one image many times (one
/// scene: 106, 67 of them different). Only those are read whose length another one has too.
fn find_equal_images(scene_folder: &Path, descriptions: &[TextureDescription]) -> Vec<Option<usize>> {
    let image_kinds: Vec<_> = descriptions
        .iter()
        .map(|description| {
            let extension = Path::new(&description.file).extension();
            (
                is_srgb_texture(description),
                extension.map(|extension| extension.to_ascii_lowercase()),
            )
        })
        .collect();
    let file_lengths: Vec<u64> = descriptions
        .iter()
        .map(|description| std::fs::metadata(scene_folder.join(&description.file)).map_or(0, |file| file.len()))
        .collect();
    let may_have_equal = |image_index: usize| {
        let looks_equal = |other_image_index: usize| {
            file_lengths[other_image_index] == file_lengths[image_index]
                && image_kinds[other_image_index] == image_kinds[image_index]
        };
        file_lengths[image_index] > 0
            && (0..descriptions.len())
                .any(|other_image_index| other_image_index != image_index && looks_equal(other_image_index))
    };
    let file_contents: Vec<Option<Vec<u8>>> = std::thread::scope(|scope| {
        let threads: Vec<_> = descriptions
            .iter()
            .enumerate()
            .map(|(image_index, description)| {
                let image_path = may_have_equal(image_index).then(|| scene_folder.join(&description.file));
                scope.spawn(move || std::fs::read(image_path?).ok())
            })
            .collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).collect()
    });
    let mut equal_images: Vec<Option<usize>> = vec![];
    for image_index in 0..descriptions.len() {
        let is_equal_to_this = |&other_image_index: &usize| {
            equal_images[other_image_index].is_none()
                && image_kinds[other_image_index] == image_kinds[image_index]
                && file_contents[other_image_index] == file_contents[image_index]
        };
        let equal_image = file_contents[image_index]
            .as_ref()
            .and_then(|_| (0..image_index).find(is_equal_to_this));
        equal_images.push(equal_image);
    }
    equal_images
}

fn read_texture(path: &Path, is_srgb: bool) -> Result<Texture, String> {
    let texture = read_image(path, is_srgb)?;
    if texture.width.max(texture.height) > LARGEST_TEXTURE_SIDE {
        return Err(format!(
            "{} is {} x {} points, more than the GPU's {LARGEST_TEXTURE_SIDE} a side: make it smaller",
            path.display(),
            texture.width,
            texture.height
        ));
    }
    Ok(texture)
}

pub fn read_image(path: &Path, is_srgb: bool) -> Result<Texture, String> {
    let extension = path.extension().and_then(|extension| extension.to_str());
    if extension.is_some_and(|extension| extension.eq_ignore_ascii_case("exr")) {
        let image = read_exr(path)?;
        return Ok(texture_from_floats(image.width, image.height, image.rgba_values));
    }
    let image = image::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if matches!(image.color(), image::ColorType::Rgb32F | image::ColorType::Rgba32F) {
        let image = image.to_rgba32f();
        return Ok(texture_from_floats(image.width(), image.height(), image.into_raw()));
    }
    let image = image.to_rgba8();
    Ok(Texture {
        width: image.width(),
        height: image.height(),
        is_srgb,
        bytes: Some(image.into_raw()),
        ..Default::default()
    })
}

fn texture_from_floats(width: u32, height: u32, rgba_values: Vec<f32>) -> Texture {
    use exr::prelude::f16;
    let fits_half_float = |&x: &f32| f16::from_f32(x).to_f32().to_bits() == x.to_bits();
    let texture_without_values = Texture {
        width,
        height,
        ..Default::default()
    };
    if rgba_values.iter().all(fits_half_float) {
        let half_floats = rgba_values.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        Texture {
            half_floats: Some(half_floats),
            ..texture_without_values
        }
    } else {
        Texture {
            floats: Some(rgba_values),
            ..texture_without_values
        }
    }
}

pub fn read_exr(path: &Path) -> Result<SkyImage, String> {
    use exr::prelude::*;
    let image = read_first_rgba_layer_from_file(
        path,
        |size, _| (size.width(), vec![0f32; size.width() * size.height() * 4]),
        |(image_width, pixels): &mut (usize, Vec<f32>), pixel_position, color: (f32, f32, f32, f32)| {
            let first_value_of_pixel = (pixel_position.y() * *image_width + pixel_position.x()) * 4;
            pixels[first_value_of_pixel..first_value_of_pixel + 4]
                .copy_from_slice(&[color.0, color.1, color.2, color.3]);
        },
    );
    let Ok(image) = image else {
        return read_exr_of_other_names(path);
    };
    let size = image.layer_data.size;
    let (_, pixels) = image.layer_data.channel_data.pixels;
    Ok(SkyImage {
        width: size.width() as u32,
        height: size.height() as u32,
        rgba_values: pixels,
    })
}

/// An EXR with channels like Blender's "ViewLayer.Combined.R": the last part of a name tells the colour.
fn read_exr_of_other_names(path: &Path) -> Result<SkyImage, String> {
    use exr::prelude::*;
    let image = read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .all_layers()
        .all_attributes()
        .from_file(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let exr_layer = image.layer_data.first().ok_or("no layer")?;
    let (width, height) = (exr_layer.size.width(), exr_layer.size.height());
    let mut pixels = [0.0, 0.0, 0.0, 1.0].repeat(width * height);
    for channel in exr_layer.channel_data.list.iter() {
        let channel_name = channel.name.to_string();
        let last_part = channel_name.rsplit('.').next().unwrap_or("");
        let Some(color_index) = ["R", "G", "B", "A"]
            .iter()
            .position(|color_index| *color_index == last_part)
        else {
            continue;
        };
        let channel_values = channel.sample_data.values_as_f32().take(width * height);
        for (pixel_index, value) in channel_values.enumerate() {
            pixels[pixel_index * 4 + color_index] = value;
        }
    }
    Ok(SkyImage {
        width: width as u32,
        height: height as u32,
        rgba_values: pixels,
    })
}

/// A .cube file. How light becomes a place in it says a .json file of the same name, or else scene.json (`shaper`).
pub(super) fn read_color_table(table_path: &Path, shaper: &Value) -> Result<ColorTable, String> {
    let (side_length, colors) = read_cube(table_path)?;
    let json_beside_table: Option<Value> = std::fs::read_to_string(table_path.with_extension("json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok());
    let shaper = json_beside_table
        .as_ref()
        .and_then(|json| json.get("shaper"))
        .unwrap_or(shaper);
    Ok(ColorTable {
        side_length,
        rgba_values: colors,
        shaper_values: read_shaper(shaper),
    })
}

fn read_cube(table_path: &Path) -> Result<(u32, Vec<f32>), String> {
    let table_text =
        std::fs::read_to_string(table_path).map_err(|error| format!("{}: {error}", table_path.display()))?;
    let mut side_length = 0u32;
    let mut colors: Vec<f32> = Vec::new();
    for line in table_text.lines().map(str::trim) {
        if let Some(number) = line.strip_prefix("LUT_3D_SIZE") {
            side_length = number.trim().parse().map_err(|_| "bad LUT_3D_SIZE".to_string())?;
            continue;
        }
        // (comments, TITLE, DOMAIN_MIN and DOMAIN_MAX)
        if line.starts_with(|first_letter: char| first_letter == '#' || first_letter.is_ascii_alphabetic()) {
            continue;
        }
        let line_numbers: Vec<f32> = line.split_whitespace().filter_map(|word| word.parse().ok()).collect();
        if let [red, green, blue] = line_numbers[..] {
            colors.extend([red, green, blue, 1.0]);
        }
    }
    if side_length == 0 || colors.len() != (side_length * side_length * side_length * 4) as usize {
        return Err(format!(
            "{}: LUT size {side_length} but {} entries",
            table_path.display(),
            colors.len() / 4
        ));
    }
    Ok((side_length, colors))
}

/// {"type": "linear" | "log2" | "srgb", "min", "max", "mid"}, some with a second name; or "xmin" and "xmax" as light.
/// Out: `ColorTable::shaper_values`.
fn read_shaper(json: &Value) -> [f32; 4] {
    const LINEAR: f32 = 0.0;
    const LOG2: f32 = 1.0;
    const SRGB: f32 = 2.0;
    let number_named = |type_name: &str| {
        json.get(type_name)
            .and_then(Value::as_f64)
            .map(|number_named| number_named as f32)
    };
    if let (Some(lowest), Some(highest)) = (number_named("xmin"), number_named("xmax")) {
        return [LOG2, lowest.log2(), highest.log2(), 1.0];
    }
    let type_name = json["type"].as_str().unwrap_or("srgb").to_ascii_lowercase();
    // (Blender's log2 range: so many stops around middle grey)
    let (shaper_kind, lowest, highest) = if type_name.contains("log") {
        (LOG2, -12.473931, 12.526069)
    } else if type_name.contains("lin") {
        (LINEAR, 0.0, 1.0)
    } else {
        (SRGB, 0.0, 1.0)
    };
    let first_number_of = |names: &[&str], default_number: f32| {
        names
            .iter()
            .find_map(|type_name| number_named(type_name))
            .unwrap_or(default_number)
    };
    [
        shaper_kind,
        first_number_of(&["min", "lo", "log2_min"], lowest),
        first_number_of(&["max", "hi", "log2_max"], highest),
        first_number_of(&["mid", "middle_grey"], 1.0),
    ]
}
