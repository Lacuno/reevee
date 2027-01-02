//! Renders a shot: `render_shot` is the table of contents, each step has its file in src/render/. Loading (start) -> what moves
//! when (timeline), the scene on the GPU (shot, shot_scene, still_objects) -> the light of its surfaces, kept in points
//! (light_*) -> the order of the pictures (order, tween_plan) -> for each picture its scene state (scene_state,
//! picture), its samples (camera_samples), the drawing (draw, raster, draw_quick, draw_between) and the files (write).
mod camera_samples;
mod draw;
mod draw_between;
mod draw_quick;
mod light_base;
mod light_bright;
mod light_difference;
mod light_emitters;
mod light_local;
mod light_mix;
mod light_passes;
mod light_plan;
mod light_reach;
mod light_seen;
mod light_step;
mod light_store;
mod light_update;
mod motion;
mod options;
mod order;
mod picture;
mod probe;
mod raster;
mod report;
mod scene_state;
mod tween_plan;
mod unlit;
pub(crate) use options::*;
mod shot;
mod shot_scene;
mod start;
mod still_objects;
mod timeline;
mod write;
use crate::compiled_flags::*;
use crate::geometry::*;
use crate::gpu::{self, Geometry, Gpu, GpuBuffer, GpuTexture, Pixels, PlacedStructure, RasterTextures, RayStructure};
use crate::graph::compile_graphs;
use crate::late_rays::*;
use crate::light_files::{Checksum, LightFileFacts, LightFolder};
use crate::points::*;
use crate::records::*;
use crate::samples::*;
use crate::scene::split_triangles;
use crate::scene::{Matrix, ObjectState, Scene};
use crate::types::*;
use camera_samples::*;
use draw::*;
use draw_between::*;
use draw_quick::*;
use glam::Vec3;
use light_base::*;
use light_bright::*;
use light_difference::*;
use light_emitters::*;
use light_local::*;
use light_mix::*;
use light_passes::*;
use light_plan::*;
use light_reach::*;
use light_seen::*;
use light_step::*;
use light_store::*;
use light_update::*;
use motion::*;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLPurgeableState, MTLResource, MTLSize};
use order::*;
use picture::*;
use raster::*;
use report::*;
use scene_state::*;
use shot::*;
use shot_scene::*;
use start::*;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use still_objects::*;
use timeline::*;
use tween_plan::*;
use unlit::*;
use write::*;

pub fn render_shot(options: &Options) -> Result<RunStatistics, String> {
    let mut loaded_scene = load_and_upload_scene(options)?;
    let mesh_records = std::mem::take(&mut loaded_scene.mesh_records);
    let triangle_material_slots = std::mem::take(&mut loaded_scene.triangle_material_slots);
    let loaded_scene = loaded_scene;
    crate::profiler::start_phase("output buffers");
    let frame_numbers = frame_numbers_to_make(options, &loaded_scene);
    std::fs::create_dir_all(&options.output_folder)
        .map_err(|error| format!("{}: {error}", options.output_folder.display()))?;
    let mut writers = PictureWriters::start(options);

    crate::profiler::start_phase("layout of the light points and the stage plan");
    let timeline = Timeline::new(options, &loaded_scene);
    let (shot, ray_structures_ms) =
        ShotScene::new(options, &loaded_scene, &timeline, mesh_records, triangle_material_slots)?;
    let light_store = LightStore::new(options, &loaded_scene, &timeline, &shot)?;
    let motion_meter = MotionMeter::new(options, &loaded_scene, &timeline, &shot);
    let light_plan = LightPlan::new(options, &loaded_scene, &light_store, &motion_meter)?;
    light_store.emission_changes.set(light_plan.emission_changes);
    let mut run_statistics = RunStatistics {
        load_ms: loaded_scene.load_ms,
        upload_ms: loaded_scene.upload_ms,
        ray_structures_ms,
        light_point_count: shot.shot_plan.point_count,
        ..Default::default()
    };
    if std::env::var("REEVEE_PLAN_ONLY").is_ok() {
        // (for tests: only which pictures are light keyframes)
        return Ok(run_statistics);
    }
    loaded_scene.log_memory("cache");

    let lean_way_bits = lean_bits(options);
    let quick_way_allowed = options.allows_quick_way(loaded_scene.sample_count);
    let switches_allow_tween = options.uses_raster && quick_way_allowed && lean_way_bits & LEAN_ONE_LAMP_RAY != 0;
    let picture_order = PictureOrder::new(options, &loaded_scene, &light_plan, frame_numbers, switches_allow_tween);
    let mut painter = Painter::new(&light_store, &picture_order, lean_way_bits, quick_way_allowed);
    let camera_sampler = CameraSampler::new(options, &loaded_scene);
    if options.waits_for_start_signal {
        wait_for_start_signal(&loaded_scene)?;
    }

    let mut light_updater = LightUpdater::new(&light_store, &motion_meter, &light_plan, &picture_order);
    let mut unlit_check = UnlitCheck::default();
    let mut last_shown_scene_state: Option<ShownSceneState> = None;
    let mut counted_pictures = 0; // (a frame that tracks.json does not have is no picture that anybody fetches)
    for (order_index, &frame_number) in picture_order.frame_numbers.iter().enumerate() {
        let Some(track_index) = loaded_scene
            .scene
            .tracks
            .iter()
            .position(|track| track.frame_number == frame_number)
        else {
            eprintln!("frame {frame_number}: not in tracks.json, skipped");
            continue;
        };
        if !picture_order.writes_in_film_order {
            writers.wait_for_turn(counted_pictures);
        }
        if writers.have_failed() {
            break; // (the other writers finish what they have begun; the error follows below)
        }
        counted_pictures += 1;
        let picture_started_at = Instant::now();
        crate::profiler::set_frame(frame_number);
        crate::profiler::start_phase("frame setup (tracks, materials, instances)");
        let track = &loaded_scene.scene.tracks[track_index];
        let object_states = timeline.object_states_at(track);
        match &mut last_shown_scene_state {
            Some(shown_scene_state) if shown_scene_state.still_fits(&object_states, track) => {
                shown_scene_state.clear_light_update_notes()
            }
            _ => last_shown_scene_state = Some(ShownSceneState::new(&mut light_updater, track_index, order_index)?),
        }
        let shown_scene_state = last_shown_scene_state.as_ref().unwrap();

        crate::profiler::start_phase("camera and commands");
        let camera_samples = camera_sampler.samples_of_frame(options, &loaded_scene, track, &shown_scene_state.sun);
        let mut picture = Picture {
            frame_number,
            track,
            shown_scene_state,
            camera_samples: &camera_samples,
            takes_first_hits_from_raster: painter.can_take_hits_from_raster(&camera_samples),
            frame_record: frame_record_of_picture(
                &light_store,
                &track.camera,
                shown_scene_state,
                &camera_samples,
                lean_way_bits,
            )?,
        };
        unlit_check.check_picture(&light_store, &picture);
        let painted_picture = painter.paint_picture(&mut picture);
        if let Some(pixel_list) = &options.picked_pixels {
            probe::print_picked_pixels(&light_store, &picture, pixel_list, painter.linear_picture());
        }
        if let Some(pixel_list) = &options.reference_pixels {
            probe::print_reference_light(&light_store, &picture, pixel_list);
        }
        let picture_to_write = picture_to_write(
            options,
            &loaded_scene,
            &picture,
            &painted_picture,
            painter.linear_picture(),
        );
        crate::profiler::start_phase("waiting for the JPEG writers");
        if !writers.send(frame_number, picture_to_write, &picture_order) {
            break;
        }

        crate::profiler::start_phase("frame setup (tracks, materials, instances)");
        let wall_ms = picture_started_at.elapsed().as_secs_f64() * 1e3;
        run_statistics.record_picture(&loaded_scene, &shot, &picture, &painted_picture, wall_ms);
    }
    loaded_scene.log_memory("end");

    let writers_wait_ms = wait_for_writers(writers)?;
    if run_statistics.gpu_ms_by_frame.is_empty() {
        return Err("no frame rendered (none of the requested frames is in tracks.json)".into());
    }
    run_statistics.light_hash = light_updater.base_light_hash.unwrap_or(0);
    print_summary(&loaded_scene, &shot, &run_statistics, &unlit_check, writers_wait_ms);
    unlit_check.print_worst_picture();
    painter.tween_way.print_pictures_drawn_in_full();
    write_profile(
        options,
        &loaded_scene,
        &run_statistics,
        last_shown_scene_state.map_or(0, |shown_scene_state| shown_scene_state.lamp_count),
    )?;
    Ok(run_statistics)
}

impl RunStatistics {
    /// Keeps a finished picture's times and prints its line.
    fn record_picture(
        &mut self,
        loaded_scene: &LoadedScene,
        shot: &ShotScene,
        picture: &Picture,
        painted_picture: &PaintedPicture,
        wall_ms: f64,
    ) {
        let picture_light = &picture.shown_scene_state.picture_light;
        let light_cache_ms = picture_light.gpu_ms + painted_picture.late_light_ms;
        if light_cache_ms > 0.0 {
            self.light_cache_ms_by_frame.push(light_cache_ms);
        }
        self.gpu_ms_by_frame.push(painted_picture.gpu_ms);
        self.wall_ms_by_frame.push(wall_ms);
        if crate::memory_book::detail_level() > 0 && self.gpu_ms_by_frame.len() <= 2 {
            loaded_scene.log_memory(&format!("picture {}", self.gpu_ms_by_frame.len()));
        }
        print_picture(
            loaded_scene,
            PictureTimes {
                frame_number: picture.frame_number,
                wall_ms,
                painted_picture,
                light_ms: light_cache_ms,
                light_log_note: &picture_light.log_note,
                instance_count: shot.shot_plan.shot_objects.object_of_instance.len(),
            },
        );
    }
}

/// The ms that the last pictures still took.
fn wait_for_writers(writers: PictureWriters) -> Result<f64, String> {
    // (a frame that no picture has: this time belongs to none)
    crate::profiler::set_frame(-2);
    crate::profiler::start_phase("waiting for the last JPEGs");
    let waiting_since = Instant::now();
    writers.finish()?;
    Ok(waiting_since.elapsed().as_secs_f64() * 1e3)
}

/// The frame numbers of this run. With --tween in the order of the film, each once, and only those there are: a picture
/// is taken from one before it and one after it.
fn frame_numbers_to_make(options: &Options, loaded_scene: &LoadedScene) -> Vec<i32> {
    let tracks = &loaded_scene.scene.tracks;
    let mut frame_numbers = match &options.frame_numbers {
        Some(frame_numbers) => frame_numbers.clone(),
        None => tracks.iter().map(|track| track.frame_number).collect(),
    };
    if options.tween_group > 1 {
        frame_numbers.retain(|&frame_number| {
            let has_track = tracks.iter().any(|track| track.frame_number == frame_number);
            if !has_track {
                eprintln!("frame {frame_number}: not in tracks.json, skipped");
            }
            has_track
        });
        frame_numbers.sort();
        frame_numbers.dedup();
    }
    frame_numbers
}

/// --hold: all is prepared; the process that renders the film calls when it is this shot's turn.
fn wait_for_start_signal(loaded_scene: &LoadedScene) -> Result<(), String> {
    loaded_scene.gpu.wait_for_all_pipelines()?;
    eprintln!(
        "prepared after {:.2} s",
        loaded_scene.run_started_at.elapsed().as_secs_f64()
    );
    if !std::io::stdin()
        .read_line(&mut String::new())
        .is_ok_and(|byte_count| byte_count > 0)
    {
        return Err("--hold: the film's process is gone".into());
    }
    // the film keeps the line open while this shot renders: its end means the film was stopped, and the GPU is no
    // longer ours
    crate::fetched_pictures::count_fetched_pictures();
    Ok(())
}

fn picture_to_write(
    options: &Options,
    loaded_scene: &LoadedScene,
    picture: &Picture,
    painted_picture: &PaintedPicture,
    linear_picture: &GpuBuffer,
) -> PictureToWrite {
    let is_mirrored = crate::geometry::is_mirrored_camera(&picture.track.camera);
    let mut linear_picture = (options.writes_exr && options.picked_pixels.is_none()).then(|| {
        Gpu::read_buffer::<[f32; 4]>(linear_picture, (loaded_scene.width * loaded_scene.height) as usize).to_vec()
    });
    if let (true, Some(linear_picture)) = (is_mirrored, &mut linear_picture) {
        linear_picture
            .chunks_exact_mut(loaded_scene.width as usize)
            .for_each(|row| row.reverse());
    }
    PictureToWrite {
        jpeg_path: options
            .output_folder
            .join(format!("frame.{:04}.jpg", picture.frame_number)),
        width: loaded_scene.width,
        height: loaded_scene.height,
        eight_bit_picture: painted_picture.eight_bit.clone(),
        linear_picture,
        is_mirrored,
    }
}
