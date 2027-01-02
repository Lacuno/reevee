//! `Gpu`: the graphics chip, its queue and all its pipelines. Made once at the start; the pipelines are compiled on
//! several threads while the scene is loaded.
use super::*;

pub struct Gpu {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// a whole picture, all samples of every pixel
    pub render_all_samples: CompiledLater<Pipeline>,
    pub light_kernels: LightKernels,
    pub quick_kernels: QuickKernels,
    pub lean_kernels: LeanKernels,
    pub late_ray_kernels: LateRayKernels,
    pub tween_kernels: TweenKernels,
    pub raster_pipelines: RasterPipelines,
    pub(super) depth_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    /// those that this run uses, begun at the start
    compile_jobs: Arc<Vec<Arc<dyn CompileJob>>>,
    /// several objects in one draw? (`probe.rs`, asked when it first matters)
    pub(super) can_draw_several_instances: std::sync::OnceLock<bool>,
}

impl Gpu {
    pub fn new(shaders: ShaderSource, kernel_needs: KernelNeeds) -> Result<Gpu, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        if !device.supportsRaytracing() {
            return Err("this GPU has no Metal ray tracing".into());
        }
        let queue = device.newCommandQueue().ok_or("no command queue")?;
        device.setShouldMaximizeConcurrentCompilation(true);
        let uses_late_rays = shaders.uses_late_rays();
        let pipeline_compiler = PipelineCompiler::new(&device, shaders);
        let render_all_samples = pipeline_compiler.compute_pipeline("render");
        let light_kernels = LightKernels::new(&pipeline_compiler);
        let quick_kernels = QuickKernels::new(&pipeline_compiler);
        let lean_kernels = LeanKernels::new(&pipeline_compiler);
        let late_ray_kernels = LateRayKernels::new(&pipeline_compiler);
        let tween_kernels = TweenKernels::new(&pipeline_compiler);
        let raster_pipelines = RasterPipelines::new(&pipeline_compiler);
        // the greater depth is the nearer one
        let depth_descriptor = MTLDepthStencilDescriptor::new();
        depth_descriptor.setDepthCompareFunction(MTLCompareFunction::Greater);
        depth_descriptor.setDepthWriteEnabled(true);
        let depth_state = device
            .newDepthStencilStateWithDescriptor(&depth_descriptor)
            .ok_or("depth state")?;
        let mut gpu = Gpu {
            device,
            queue,
            render_all_samples,
            light_kernels,
            quick_kernels,
            lean_kernels,
            late_ray_kernels,
            tween_kernels,
            raster_pipelines,
            depth_state,
            compile_jobs: Default::default(),
            can_draw_several_instances: Default::default(),
        };
        gpu.compile_jobs = Arc::new(gpu.pipelines_to_compile(kernel_needs, uses_late_rays));
        gpu.start_compile_threads();
        Ok(gpu)
    }

    /// The pipelines that a run uses, in the order of their need, the big ones first. The others are made when they are
    /// asked for.
    fn pipelines_to_compile(&self, kernel_needs: KernelNeeds, uses_late_rays: bool) -> Vec<Arc<dyn CompileJob>> {
        let Gpu {
            light_kernels,
            quick_kernels,
            lean_kernels,
            late_ray_kernels,
            tween_kernels,
            ..
        } = self;
        let light_pass = if kernel_needs.lamps_have_own_buffers {
            &light_kernels.compute_pass_with_own_lamps
        } else {
            &light_kernels.compute_pass
        };
        let mut kernels = vec![
            light_pass,
            &light_kernels.move_points_out_of_solids,
            &light_kernels.mark_seen_points,
            &light_kernels.mark_nearby_points,
        ];
        if kernel_needs.shades_all_samples {
            kernels.insert(1, &self.render_all_samples);
        } else if !kernel_needs.uses_lean_way {
            kernels.extend([
                &quick_kernels.render_listed_pixels,
                &quick_kernels.shade_behind_glass,
                &quick_kernels.shade_four_samples,
                &quick_kernels.sort_pixels_into_lists,
                &quick_kernels.soften_lamp_shadows,
                &quick_kernels.soften_sun_shadow,
                &quick_kernels.trace_lamp_shadows,
                &quick_kernels.trace_more_mirror_rays,
                &quick_kernels.average_rough_mirrors,
            ]);
        } else {
            kernels.extend([
                &lean_kernels.shade_first_samples,
                &lean_kernels.shade_second_samples,
                &quick_kernels.trace_more_mirror_rays,
                &quick_kernels.shade_four_samples,
                &quick_kernels.average_rough_mirrors,
                &quick_kernels.soften_lamp_shadows,
                &quick_kernels.soften_sun_shadow,
                &quick_kernels.trace_lamp_shadows,
                &lean_kernels.trace_one_ray_per_lamp,
            ]);
            if uses_late_rays {
                kernels.extend([
                    &late_ray_kernels.shade_behind_glass,
                    &late_ray_kernels.shade_mirror_images,
                    &late_ray_kernels.list_shadow_rays,
                    &late_ray_kernels.trace_shadow_rays,
                    &late_ray_kernels.sum_behind_glass,
                    &late_ray_kernels.sum_samples,
                    &late_ray_kernels.list_edge_rays,
                    &late_ray_kernels.trace_edge_rays,
                    &late_ray_kernels.sum_edge_rays,
                    &late_ray_kernels.trace_mirror_sun_shadows,
                ]);
            } else {
                kernels.extend([
                    &quick_kernels.shade_behind_glass,
                    &lean_kernels.take_lamps_from_neighbours,
                ]);
            }
            kernels.extend([
                &quick_kernels.render_listed_pixels,
                &quick_kernels.sort_pixels_into_lists,
                &lean_kernels.choose_samples,
                &lean_kernels.weigh_first_samples,
                &lean_kernels.weigh_all_samples,
            ]);
        }
        kernels.extend([
            &light_kernels.find_needed_passes,
            &light_kernels.find_unlit_places,
            &light_kernels.find_changed_points,
            &light_kernels.save_or_restore_points,
            &light_kernels.mix_scene_states,
            &light_kernels.sum_lamps,
            &light_kernels.add_scaled_slots,
            &light_kernels.add_values,
            &light_kernels.fill_copied_points,
        ]);
        let mut compile_jobs: Vec<Arc<dyn CompileJob>> =
            kernels.into_iter().map(|pipeline| pipeline.compile_job()).collect();
        compile_jobs.extend([
            self.raster_pipelines.solid.compile_job(),
            self.raster_pipelines.with_alpha_test.compile_job(),
        ]);
        if kernel_needs.makes_tween_frames {
            compile_jobs.insert(4, tween_kernels.note_visible_surfaces.compile_job()); // (one of the big ones)
            let kernels = [
                &tween_kernels.take_from_neighbours,
                &tween_kernels.compare_neighbours,
                &tween_kernels.widen_mask_along_rows,
                &tween_kernels.widen_mask_along_columns,
                &tween_kernels.save_picture_layers,
            ];
            compile_jobs.extend(kernels.map(|pipeline| pipeline.compile_job()));
            if kernel_needs.writes_linear_pictures {
                compile_jobs.extend([
                    tween_kernels.make_linear_picture.compile_job(),
                    tween_kernels.round_to_half_floats.compile_job(),
                ]);
            }
        }
        compile_jobs
    }

    fn start_compile_threads(&self) {
        const THREAD_COUNT: usize = 5;
        let next_job_index = Arc::new(AtomicUsize::new(0));
        for _ in 0..THREAD_COUNT {
            let (compile_jobs, next_job_index) = (self.compile_jobs.clone(), next_job_index.clone());
            std::thread::spawn(move || {
                while let Some(job) = compile_jobs.get(next_job_index.fetch_add(1, SeqCst)) {
                    job.compile_unless_begun();
                }
            });
        }
    }

    /// Waits for all pipelines of this run (--hold).
    pub fn wait_for_all_pipelines(&self) -> Result<(), String> {
        self.compile_jobs
            .iter()
            .find_map(|job| job.wait_for_compile_error())
            .map_or(Ok(()), Err)
    }

    /// The GPU and the macOS version: a light stored by another one is not used.
    pub fn gpu_and_system_version(&self) -> String {
        const SYSTEM_VERSION_FILE: &str = "/System/Library/CoreServices/SystemVersion.plist";
        format!(
            "{} {}",
            self.device.name(),
            std::fs::read_to_string(SYSTEM_VERSION_FILE).unwrap_or_default()
        )
    }
}

/// Ends the program with a message.
pub(super) fn exit_with_error(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(1)
}
