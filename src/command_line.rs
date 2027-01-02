//! The command line of `reevee render`.
use crate::render::Options;
use std::path::PathBuf;
use std::str::FromStr;

pub const USAGE: &str = include_str!("usage.txt");

const OPTIONS_WITH_VALUE: &[&str] = &[
    "--scene",
    "--out",
    "--frames",
    "--samples",
    "--res",
    "--cache-rays",
    "--cache-rays2",
    "--move-mix",
    "--local-mix",
    "--lamp-mix",
    "--grow-max",
    "--bright-places",
    "--later-rays",
    "--bounces",
    "--texel",
    "--cache-budget",
    "--subject-max",
    "--hide",
    "--cache-attach",
    "--cache-every",
    "--shade-tol",
    "--ahead",
    "--cache-dir",
    "--cache-dir-gb",
    "--spec-trace",
    "--filter-width",
    "--debug",
    "--pick",
    "--ref-probe",
    "--ref-bounces",
    "--profile",
    "--ablate",
    "--lean-tol",
    "--tween",
    "--lamp-groups",
];
const SWITCHES: &[&str] = &[
    "--exr",
    "--light-threshold",
    "--rays",
    "--timing",
    "--no-cache",
    "--cache-full",
    "--shade-all",
    "--no-lean",
    "--raw",
    "--show-cache",
    "--no-graphs",
    "--profile-counts",
    "--lean",
    "--hold",
    "--no-jpeg",
];
const DEBUG_WORDS: &[&str] = &[
    "primary",
    "traversal",
    "noshadow",
    "nosun",
    "norefl",
    "sun16",
    "sunref",
    "lamps-all",
    "nolamps",
    "no-tiebreak",
    "tie-old",
    "tie-all",
    "tie-keep",
    "tie-movers",
    "no-place",
    "no-close",
    "no-coarse",
    "no-need",
    "no-hot",
    "no-idle",
    "no-slots",
    "no-split",
    "vtx-mean",
    "cache-sunray",
    "shadow-twostep",
    "id",
    "shade-map",
    "lamp-rays",
    "none",
    "no-bend",
    "lean-1",
    "lean-2",
    "lean-4",
    "lean-8",
    "lean-16",
    "lean-32",
    "lean-map",
];

/// Words of --ablate: kinds of light.
const LIGHT_KINDS: &[&str] = &["sun", "lamps", "reflections"];
const LARGEST_PICTURE_SIDE: u32 = 16384;

/// What stands behind `reevee render`. Every word of it is known, stands there once, and has its value.
struct Arguments<'a>(&'a [String]);

impl<'a> Arguments<'a> {
    fn new(words: &'a [String]) -> Result<Arguments<'a>, String> {
        let mut given_words = std::collections::HashSet::new();
        let mut words_left = words.iter();
        while let Some(word) = words_left.next() {
            if !given_words.insert(word) {
                return Err(format!("{word} is given twice"));
            }
            if OPTIONS_WITH_VALUE.contains(&&word[..]) {
                if words_left.next().is_none_or(|value| value.starts_with("--")) {
                    return Err(format!("{word} needs a value"));
                }
            } else if !SWITCHES.contains(&&word[..]) {
                return Err(format!("unknown argument {word}\n{USAGE}"));
            }
        }
        Ok(Arguments(words))
    }

    fn has_switch(&self, switch: &str) -> bool {
        self.0.iter().any(|word| word == switch)
    }

    fn text_of(&self, option: &str) -> Option<&'a str> {
        let word_index = self.0.iter().position(|word| word == option)?;
        self.0.get(word_index + 1).map(|text| text.as_str())
    }

    fn path_of(&self, option: &str) -> Option<PathBuf> {
        self.text_of(option).map(PathBuf::from)
    }

    fn number_or<T: FromStr>(&self, option: &str, default_value: T) -> Result<T, String> {
        match self.text_of(option) {
            None => Ok(default_value),
            Some(text) => text.parse().map_err(|_| format!("bad {option}: {text}")),
        }
    }

    /// None: not given. `expected_text`: what it should be, for the message.
    fn checked_value<T>(
        &self,
        option: &str,
        expected_text: &str,
        read_value: impl Fn(&str) -> Option<T>,
    ) -> Result<Option<T>, String> {
        self.text_of(option)
            .map(|text| read_value(text).ok_or(format!("bad {option}: {text}{expected_text}")))
            .transpose()
    }

    /// The words of an option, separated by commas, are all among these.
    fn check_words(&self, option: &str, known_words: &[&str]) -> Result<(), String> {
        let mut words = self.text_of(option).into_iter().flat_map(|words| words.split(','));
        match words.find(|word| !known_words.contains(word)) {
            Some(word) => Err(format!("unknown {option} word {word}")),
            None => Ok(()),
        }
    }
}

/// `words`: what stands behind `reevee render`.
pub fn read_render_options(words: &[String]) -> Result<Options, String> {
    let arguments = Arguments::new(words)?;
    let resolution = arguments.checked_value("--res", " (WxH, 1 to 16384)", read_resolution)?;
    let sample_count = arguments.checked_value("--samples", " (1 to 256)", |text| {
        text.parse().ok().filter(|samples| (1..=256).contains(samples))
    })?;
    arguments.check_words("--debug", DEBUG_WORDS)?;
    let bounces = arguments.number_or("--bounces", 3)?;
    if !(1..=8).contains(&bounces) {
        return Err("--bounces: 1 to 8".into());
    }
    arguments.check_words("--ablate", LIGHT_KINDS)?;
    check_combinations(&arguments)?;
    Ok(Options {
        scene_folder: arguments.path_of("--scene").ok_or("--scene missing")?,
        frame_numbers: arguments.text_of("--frames").map(read_frame_numbers).transpose()?,
        output_folder: arguments.path_of("--out").ok_or("--out missing")?,
        sample_count,
        resolution,
        writes_exr: arguments.has_switch("--exr"),
        rays_first_pass: arguments.number_or("--cache-rays", 256)?,
        point_spacing_m: arguments.number_or("--texel", 0.04)?,
        shows_stored_light: arguments.has_switch("--show-cache"),
        ignores_stored_light: arguments.has_switch("--no-cache"),
        mirror_roughness_limit: arguments.number_or("--spec-trace", 0.35)?,
        debug_words: if arguments.has_switch("--pick") {
            "id".into()
        } else {
            arguments.text_of("--debug").unwrap_or_default().into()
        },
        picked_pixels: arguments.text_of("--pick").map(String::from),
        light_point_budget: arguments.number_or("--cache-budget", 16_000_000)?,
        reference_pixels: arguments.text_of("--ref-probe").map(String::from),
        uses_raster: !arguments.has_switch("--rays"),
        prints_timing: arguments.has_switch("--timing"),
        profile_file: arguments.path_of("--profile"),
        profile_counts_rays: arguments.has_switch("--profile-counts"),
        left_out_light_kinds: arguments.text_of("--ablate").unwrap_or_default().into(),
        ignores_material_graphs: arguments.has_switch("--no-graphs"),
        reference_bounces: arguments.number_or("--ref-bounces", 3)?,
        rays_later_passes: arguments.number_or("--cache-rays2", 64)?,
        bounce_count: bounces,
        largest_subject_m: arguments.number_or("--subject-max", 60.0)?,
        filter_width_pixels: arguments.checked_value("--filter-width", "", |text| {
            text.parse().ok().filter(|width: &f32| *width > 0.0)
        })?,
        light_folder: arguments.path_of("--cache-dir"),
        light_folder_limit_gb: arguments.number_or("--cache-dir-gb", 2.0)?,
        light_keyframe_interval: arguments.number_or("--cache-every", 8)?,
        largest_mixed_picture_share: arguments.number_or("--move-mix", 0.0)?,
        updates_only_reached_points: arguments.number_or("--local-mix", 0u32)? > 0,
        lamp_mix_tolerance: arguments.number_or("--lamp-mix", 0.01)?,
        growing_object_point_limit: arguments.number_or("--grow-max", 0)?,
        later_rays_factor: arguments.number_or("--later-rays", 0)?,
        bright_place_count: arguments.number_or("--bright-places", 0)?,
        scales_lamp_groups: arguments.number_or("--lamp-groups", 1u32)? > 0,
        attached_motion_limit_m: arguments.number_or("--cache-attach", 0.02)?,
        shades_all_samples: arguments.has_switch("--shade-all"),
        uses_lean_way: !arguments.has_switch("--no-lean"),
        lean_tolerance: read_lean_tolerance(&arguments)?,
        writes_raw: arguments.has_switch("--raw"),
        skips_jpeg: arguments.has_switch("--no-jpeg") && arguments.has_switch("--exr"),
        tween_group: arguments.number_or("--tween", 0)?,
        waits_for_start_signal: arguments.has_switch("--hold"),
        unfetched_picture_limit: match arguments.text_of("--ahead") {
            None => usize::MAX,
            Some(text) => text
                .parse()
                .ok()
                .filter(|pictures| *pictures > 0 && arguments.has_switch("--hold"))
                .ok_or("--ahead: a whole number above 0, together with --hold")?,
        },
        shade_tolerance: arguments.number_or("--shade-tol", 6.0)?,
        recomputes_all_light: arguments.has_switch("--cache-full"),
        hidden_objects: arguments
            .text_of("--hide")
            .map(|names| names.split(',').map(|name| name.trim().to_string()).collect())
            .unwrap_or_default(),
        uses_eevee_light_threshold: arguments.has_switch("--light-threshold"),
    })
}

fn check_combinations(arguments: &Arguments) -> Result<(), String> {
    if arguments.has_switch("--profile-counts") && !arguments.has_switch("--profile") {
        return Err("--profile-counts needs --profile FILE.json".into());
    }
    if arguments.has_switch("--profile") && arguments.has_switch("--timing") {
        return Err(
            "--profile and --timing exclude each other (--timing cuts the frame into more command buffers)".into(),
        );
    }
    if arguments.has_switch("--lean") && arguments.has_switch("--no-lean") {
        return Err("--lean and --no-lean exclude each other".into());
    }
    Ok(())
}

fn read_resolution(text: &str) -> Option<(u32, u32)> {
    let (width, height) = text.split_once('x')?;
    let read_side = |text: &str| {
        text.parse()
            .ok()
            .filter(|read_side| (1..=LARGEST_PICTURE_SIDE).contains(read_side))
    };
    Some((read_side(width)?, read_side(height)?))
}

/// "1,4,10-20"
fn read_frame_numbers(text: &str) -> Result<Vec<i32>, String> {
    let read_number = |text: &str| text.trim().parse::<i32>().map_err(|_| "bad --frames".to_string());
    let mut frame_numbers = Vec::new();
    for range_text in text.split(',').map(str::trim) {
        // (a minus in front belongs to the number: -5--1)
        let dash_position = range_text
            .char_indices()
            .skip(1)
            .find(|(_, character)| *character == '-');
        let Some((dash_position, _)) = dash_position else {
            frame_numbers.push(read_number(range_text)?);
            continue;
        };
        let (first_frame, last_frame) = (
            read_number(&range_text[..dash_position])?,
            read_number(&range_text[dash_position + 1..])?,
        );
        if last_frame < first_frame {
            return Err(format!("bad --frames: {first_frame}-{last_frame} is empty"));
        }
        frame_numbers.extend(first_frame..=last_frame);
    }
    Ok(frame_numbers)
}

/// Two numbers, or four (the last two for what is behind glass).
fn read_lean_tolerance(arguments: &Arguments) -> Result<[u32; 4], String> {
    let mut tolerance_levels = [10, 24, 4, 10];
    let given_levels = arguments.checked_value("--lean-tol", " (two or four whole numbers)", |text| {
        let numbers: Option<Vec<u32>> = text.split(',').map(|number| number.parse().ok()).collect();
        numbers.filter(|numbers| matches!(numbers.len(), 2 | 4))
    })?;
    if let Some(given_levels) = given_levels {
        tolerance_levels[..given_levels.len()].copy_from_slice(&given_levels);
    }
    Ok(tolerance_levels)
}
