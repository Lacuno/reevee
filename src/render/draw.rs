//! Draws a picture: the raster finds what each sample hits first, then the pixels are shaded: taken from finished
//! pictures where --tween can (draw_between.rs), the quick way where four samples tell enough (draw_quick.rs), or all
//! samples at once.
use super::*;

pub(super) struct Painter<'a> {
    light_store: &'a LightStore<'a>,
    pub(super) lean_way_bits: u32,
    /// Pictures may take the quick way. If not, every one goes through the kernel `render` alone, with all its samples:
    /// that is how tests of the full way shade, and what the quick way does not know. (If so, one may still not: with
    /// lens blur, or more than 31 lamps.)
    quick_way_allowed: bool,
    raster_textures: Option<RasterTextures>,
    /// A picture stays in the buffer it was made in, for the writer and for the pictures between it and the next one.
    picture_pool: gpu::BufferPool,
    /// 4 floats a pixel: the picture before the view transform (--exr), or what its first sample hits (--pick)
    linear_picture: GpuBuffer,
    quick_way: QuickDrawing<'a>,
    pub(super) tween_way: PicturesBetween<'a>,
    /// for a slot of the shaders, which they do not read without the raster
    empty_texture: Option<GpuTexture>,
}

pub(super) struct PaintedPicture {
    pub(super) eight_bit: Arc<gpu::LentBuffer>,
    pub(super) gpu_ms: f64,
    /// of them the raster, with --timing
    pub(super) raster_ms: Option<f64>,
    /// of the light's commands, which were still on their way when the drawing began
    pub(super) late_light_ms: f64,
    /// for the log
    pub(super) log_note: String,
}

/// The lamps' bits of a pixel have room for so many.
const QUICK_WAY_LAMP_LIMIT: u32 = 31;

impl<'a> Painter<'a> {
    pub(super) fn new(
        light_store: &'a LightStore<'a>,
        picture_order: &'a PictureOrder,
        lean_way_bits: u32,
        quick_way_allowed: bool,
    ) -> Painter<'a> {
        let (options, loaded_scene) = (light_store.options, light_store.loaded_scene);
        let pixel_count = loaded_scene.width as usize * loaded_scene.height as usize;
        let needs_linear_picture = options.writes_exr
            || options.picked_pixels.is_some()
            || options.tween_group > 1
            || loaded_scene.shader_flags & (F_EXR | F_SHOW_IDS) != 0; // (--debug id writes it too)
        let raster_textures = options.uses_raster.then(|| {
            RasterTextures::new(
                &loaded_scene.gpu,
                loaded_scene.width,
                loaded_scene.height,
                loaded_scene.sample_count as u32,
            )
        });
        loaded_scene.log_memory("visibility targets");
        Painter {
            light_store,
            lean_way_bits,
            quick_way_allowed,
            raster_textures,
            picture_pool: gpu::BufferPool::new(pixel_count * 4, true),
            linear_picture: loaded_scene.gpu.new_shared_buffer(if needs_linear_picture {
                pixel_count * 16
            } else {
                16
            }),
            quick_way: QuickDrawing::new(light_store, lean_way_bits),
            tween_way: PicturesBetween::new(light_store, picture_order),
            empty_texture: None,
        }
    }

    /// The first hits come from the raster, unless the lens needs rays.
    pub(super) fn can_take_hits_from_raster(&self, camera_samples: &CameraSamples) -> bool {
        self.raster_textures.is_some()
            && camera_samples
                .samples
                .iter()
                .all(|sample| sample.lens_offset_and_focus_distance[3] == 0.0)
    }

    /// The picture before the view transform, or what each pixel's first sample hits.
    pub(super) fn linear_picture(&self) -> &GpuBuffer {
        &self.linear_picture
    }

    pub(super) fn paint_picture(&mut self, picture: &mut Picture) -> PaintedPicture {
        let (options, loaded_scene) = (self.light_store.options, self.light_store.loaded_scene);
        let fits_quick_way = self.quick_way_allowed && picture.shown_scene_state.lamp_count <= QUICK_WAY_LAMP_LIMIT;
        let has_16_samples = loaded_scene.sample_count == 16;
        let mut painted_picture = PaintedPicture {
            eight_bit: self.picture_pool.take_buffer(&loaded_scene.gpu),
            gpu_ms: 0.0,
            raster_ms: None,
            late_light_ms: 0.0,
            log_note: String::new(),
        };
        let command = self.raster_first_hits(picture, &mut painted_picture);

        let visible_surfaces = (options.tween_group > 1 && picture.takes_first_hits_from_raster).then(|| {
            let saves_layers = self.quick_way.uses_late_lists
                && fits_quick_way
                && has_16_samples
                && number_from_environment("REEVEE_TW_TWO", 1.0) > 0.0;
            let first_hits = &self.raster_textures.as_ref().unwrap().first_hits;
            self.tween_way
                .encode_visible_surfaces(&command, picture, first_hits, saves_layers)
        });
        if visible_surfaces
            .as_ref()
            .is_some_and(|visible_surfaces| visible_surfaces.keeps_glass_layers)
        {
            picture.frame_record.tween_mode_or_later_rays = TWEEN_KEEPS_LAYERS;
            picture.frame_record.flags |= F_EXR;
        }

        let can_be_tweened = self.tween_way.can_be_taken_from_neighbours(picture)
            && self.quick_way_allowed
            && has_16_samples
            && self.lean_way_bits & LEAN_ONE_LAMP_RAY != 0;
        let mut tween_blend = None;
        if can_be_tweened {
            self.tween_way.make_blend_buffers();
            let blend_target = BlendTarget {
                eight_bit_picture: &painted_picture.eight_bit,
                linear_picture: &self.linear_picture,
                first_hits: &self.raster_textures.as_ref().unwrap().first_hits,
                pixels_to_draw_buffer: self.quick_way.sample_sum_buffer(),
            };
            tween_blend = Some(
                self.tween_way
                    .plan_blend(picture, visible_surfaces.as_ref().unwrap(), blend_target),
            );
        }
        let mut frame_record = picture.frame_record;
        if let Some(tween_blend) = &tween_blend {
            tween_blend.encode_all_passes(&command);
            frame_record.tween_mode_or_later_rays = TWEEN_IS_BLENDED;
        }

        let kernel_arguments = drawing_kernel_arguments(
            self.light_store,
            picture,
            &frame_record,
            [&painted_picture.eight_bit, &self.linear_picture],
            match &self.raster_textures {
                Some(raster_textures) => &raster_textures.first_hits,
                None => self
                    .empty_texture
                    .get_or_insert_with(|| loaded_scene.gpu.new_texture(1, 1, Pixels::Bytes(&[0; 4]), false)),
            },
        );
        let encode_last_steps = |command: &gpu::CommandBuffer| {
            if let Some(visible_surfaces) = &visible_surfaces {
                self.tween_way.encode_saving_layers(
                    command,
                    &frame_record,
                    visible_surfaces,
                    &self.linear_picture,
                    tween_blend.is_some(),
                );
            }
        };
        // (a test: only what comes from the neighbours)
        let shows_only_neighbours = tween_blend.is_some() && number_from_environment("REEVEE_TW_ONLY", 0.0) > 0.0;
        if shows_only_neighbours {
            crate::profiler::run_and_wait(&command, "compute");
            painted_picture.gpu_ms += gpu::gpu_ms(&command);
        } else if fits_quick_way && picture.takes_first_hits_from_raster {
            let quick_picture = self.quick_way.draw_picture(
                &QuickJob {
                    frame_number: picture.frame_number,
                    camera_samples: picture.camera_samples,
                    kernel_arguments: &kernel_arguments,
                    mirror_images: self.tween_way.mirror_images(),
                    encode_preparation_again: &|command| {
                        if let Some(tween_blend) = &tween_blend {
                            tween_blend.encode_all_passes(command);
                        }
                    },
                    encode_end_of_picture: &encode_last_steps,
                },
                command,
            );
            painted_picture.gpu_ms += quick_picture.gpu_ms;
            painted_picture.late_light_ms += quick_picture.stored_light_ms;
            painted_picture.log_note += &quick_picture.log_note;
        } else {
            let all_pixels = gpu::thread_grid(loaded_scene.width as usize, loaded_scene.height as usize);
            gpu::encode_over_grid(
                &command,
                &loaded_scene.gpu.render_all_samples,
                &kernel_arguments,
                all_pixels,
                gpu::thread_grid(8, 8),
            );
            encode_last_steps(&command);
            crate::profiler::run_and_wait(&command, "compute");
            painted_picture.gpu_ms += gpu::gpu_ms(&command);
        }
        painted_picture.late_light_ms += crate::profiler::wait_for_sent_ms(); // (all is done by now: its time alone)
        crate::profiler::start_phase("read the picture back");
        if let Some(tween_blend) = &tween_blend {
            painted_picture.log_note += &tween_blend.report_drawn_pixels();
        }
        drop(tween_blend);
        picture.frame_record = frame_record;
        if options.tween_group > 1 {
            self.keep_for_tween_frames(picture, visible_surfaces, &mut painted_picture);
        }
        painted_picture
    }

    /// Out: the commands to go on with.
    fn raster_first_hits(&self, picture: &mut Picture, painted_picture: &mut PaintedPicture) -> gpu::CommandBuffer {
        let (options, loaded_scene) = (self.light_store.options, self.light_store.loaded_scene);
        let command = loaded_scene.gpu.queue.commandBuffer().unwrap();
        let Some(raster_textures) = self
            .raster_textures
            .as_ref()
            .filter(|_| picture.takes_first_hits_from_raster)
        else {
            return command;
        };
        picture.frame_record.flags |= F_HITS_FROM_RASTER;
        encode_first_hits(raster_textures, &command, self.light_store.shot, loaded_scene, picture);
        if !options.prints_timing {
            painted_picture.log_note = " [raster visibility]".into();
            return command;
        }
        crate::profiler::run_and_wait(&command, "compute");
        painted_picture.raster_ms = Some(gpu::gpu_ms(&command));
        painted_picture.gpu_ms += gpu::gpu_ms(&command);
        // (these commands are sent off: all that follows, --tween's first of all, needs new ones)
        loaded_scene.gpu.queue.commandBuffer().unwrap()
    }

    fn keep_for_tween_frames(
        &mut self,
        picture: &Picture,
        visible_surfaces: Option<SeenPicture>,
        painted_picture: &mut PaintedPicture,
    ) {
        let linear_picture = self.light_store.options.writes_exr.then(|| {
            let (linear_copy, gpu_ms) = self
                .tween_way
                .keep_linear_picture(&picture.frame_record, &self.linear_picture);
            painted_picture.gpu_ms += gpu_ms;
            linear_copy
        });
        let (surface_tables, layers) = visible_surfaces
            .map(|visible_surfaces| (visible_surfaces.visible_surfaces, visible_surfaces.glass_layers))
            .unzip();
        let source_picture = SourcePicture {
            eight_bit_picture: painted_picture.eight_bit.clone(),
            visible_surfaces: surface_tables,
            glass_layers: layers,
            linear_picture,
        };
        self.tween_way
            .keep_finished_picture(picture.frame_number, source_picture);
    }
}

/// What every drawing kernel reads. `targets`: the picture, and the linear one.
fn drawing_kernel_arguments<'b>(
    light_store: &'b LightStore,
    picture: &'b Picture,
    frame_record: &'b FrameRecord,
    [eight_bit, linear_picture]: [&'b GpuBuffer; 2],
    first_hits: &'b GpuTexture,
) -> gpu::KernelArguments<'b> {
    let (loaded_scene, shot) = (light_store.loaded_scene, light_store.shot);
    let scene_state_on_gpu = &picture.shown_scene_state.scene_state_on_gpu;
    let mut buffers = shot.buffers_for_materials(
        scene_state_on_gpu,
        &loaded_scene.material_buffer,
        &loaded_scene.parameter_buffer,
    );
    buffers.extend([
        (12, &picture.shown_scene_state.picture_light.light_buffer),
        (14, &picture.camera_samples.sample_buffer),
        (15, eight_bit),
        (16, linear_picture),
        (22, &light_store.picture_lamp_buffer),
        (24, &light_store.unused_buffer),
        (26, &light_store.lamp_buffer),
    ]);
    gpu::KernelArguments {
        top_structure: &scene_state_on_gpu.top_structure.ray_structure,
        lower_structures: &shot.ray_structures.mesh_and_still_group_structures,
        material_textures: &loaded_scene.textures,
        buffers,
        small_records: vec![(13, bytemuck::bytes_of(frame_record))],
        slot_textures: vec![
            (0, &loaded_scene.sky_texture),
            (1, &loaded_scene.sky_light_texture),
            (2, &loaded_scene.color_table_texture),
            (3, first_hits),
        ],
    }
}
