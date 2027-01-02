//! Reevee: a renderer for scenes exported from Blender (Rust and Metal). See README.md, src/README.md and
//! shaders/README.md.
mod coincident_faces;
mod command_line;
mod compiled_flags;
mod disk_full;
mod fetched_pictures;
mod film;
mod geometry;
mod gpu;
mod graph;
mod late_rays;
mod light_files;
mod memory_book;
mod memory_need;
mod picture_tools;
mod points;
mod profiler;
mod records;
mod render;
mod rough_mirrors;
mod samples;
mod scene;
mod solid_glass;
mod testscene;
mod types;

fn main() {
    disk_full::end_when_messages_fail();
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, arguments)) = arguments.split_first() else {
        eprintln!("{}", command_line::USAGE);
        std::process::exit(2);
    };
    let result = match command.as_str() {
        "render" => command_line::read_render_options(arguments).and_then(|options| {
            if options.profile_file.is_some() {
                profiler::start_profile(options.profile_counts_rays);
            }
            render::render_shot(&options).map(|_| ())
        }),
        "film" => film::run_film(arguments),
        "exrstat" => picture_tools::print_means(arguments),
        "exrdiff" => picture_tools::print_differences(arguments),
        "shaders" => graph::print_shader_report(arguments),
        "testscene" => testscene::write_test_scene(arguments),
        _ => Err(command_line::USAGE.into()),
    };
    if let Err(error) = result {
        disk_full::end_with_error(&error);
    }
}
