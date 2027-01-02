//! What the run says of itself: a line for each picture, a summary at the end, and the numbers of --profile.
use super::*;

/// The numbers that the log tells of one picture.
pub(super) struct PictureTimes<'p> {
    pub(super) frame_number: i32,
    pub(super) wall_ms: f64,
    pub(super) painted_picture: &'p PaintedPicture,
    pub(super) light_ms: f64,
    pub(super) light_log_note: &'p str,
    pub(super) instance_count: usize,
}

pub(super) fn print_picture(loaded_scene: &LoadedScene, picture_times: PictureTimes) {
    let PictureTimes {
        frame_number,
        wall_ms,
        painted_picture,
        light_ms,
        light_log_note,
        instance_count,
    } = picture_times;
    let gpu_ms = painted_picture.gpu_ms;
    let raster_note = painted_picture.raster_ms.map_or(String::new(), |raster_ms| {
        format!(
            " [visibility raster {raster_ms:.1} ms + shading {:.1} ms]",
            gpu_ms - raster_ms
        )
    });
    let light_log_note = if light_ms > 0.0 {
        format!(", cache {light_ms:.1} ms GPU{light_log_note}")
    } else {
        String::new()
    };
    println!(
        "frame {frame_number}: {wall_ms:.1} ms wall, render {gpu_ms:.1} ms GPU ({:.2} \
         ms/sample){raster_note}{}{light_log_note}, {instance_count} instances",
        gpu_ms / loaded_scene.sample_count as f64,
        painted_picture.log_note,
    );
}

pub(super) fn print_summary(
    loaded_scene: &LoadedScene,
    shot: &ShotScene,
    run_statistics: &RunStatistics,
    unlit_check: &UnlitCheck,
    writers_wait_ms: f64,
) {
    let mean_gpu_ms = mean_of(&run_statistics.gpu_ms_by_frame);
    println!(
        "summary: {} frames {}x{} x{} samples | load {:.0} ms, upload {:.0} ms, waited for shaders {:.0} ms, BLAS \
         {:.1} ms GPU ({} meshes, {} tris), cache {:.0} ms GPU ({} points) | render GPU mean {mean_gpu_ms:.1} \
        ms/frame ({:.2} ms/sample), wall mean {:.1} ms/frame, writer drain {writers_wait_ms:.0} ms | key cache hash \
        {:016x}{}",
        run_statistics.gpu_ms_by_frame.len(),
        loaded_scene.width,
        loaded_scene.height,
        loaded_scene.sample_count,
        run_statistics.load_ms,
        run_statistics.upload_ms,
        gpu::total_compile_wait_ms(),
        run_statistics.ray_structures_ms,
        shot.mesh_records.len(),
        loaded_scene.triangle_count,
        run_statistics.light_cache_ms_by_frame.iter().sum::<f64>(),
        run_statistics.light_point_count,
        mean_gpu_ms / loaded_scene.sample_count as f64,
        mean_of(&run_statistics.wall_ms_by_frame),
        run_statistics.light_hash,
        unlit_check.summary_text(),
    );
}

pub(super) fn write_profile(
    options: &Options,
    loaded_scene: &LoadedScene,
    run_statistics: &RunStatistics,
    lamp_count: u32,
) -> Result<(), String> {
    let Some(profile_path) = &options.profile_file else {
        return Ok(());
    };
    let scene_name = options
        .scene_folder
        .file_name()
        .map(|name| name.to_string_lossy().into_owned());
    let run_summary = serde_json::json!({
        "scene": scene_name,
        "frames": run_statistics.gpu_ms_by_frame.len(),
        "width": loaded_scene.width,
        "height": loaded_scene.height,
        "samples": loaded_scene.sample_count,
        "points": run_statistics.light_point_count,
        "triangles": loaded_scene.triangle_count,
        "slots": loaded_scene.lamps_and_changes.lamp_slot_count,
        "lights": lamp_count,
        "debug": options.debug_words,
        "frame_wall_ms": run_statistics.wall_ms_by_frame,
    });
    crate::profiler::write_profile(profile_path, run_summary)
}
