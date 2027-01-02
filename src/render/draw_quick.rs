//! The quick way to a picture of 16 samples a pixel: four samples of every pixel first; then a look round, and only
//! where they differ more: the lamps, the sun, what lies behind glass, or all samples. With --lean a pixel's surfaces
//! are shaded once each, not for every sample. Shadow rays and mirror images can be left in lists, to be traced
//! together. Each step is a kernel; how many pixels it has to do, the GPU itself wrote into `list_heads` before.
use super::*;

/// Bits of --lean (LEAN_ in the shaders); --debug lean-1, lean-2 ... leaves one out.
const LEAN_SHADES_SURFACES_ONCE: u32 = 2;
const LEAN_REUSES_LAMP_RAYS: u32 = 8;
pub(super) const LEAN_ONE_LAMP_RAY: u32 = 32;
const LEAN_ALL: u32 = 63;

/// Where in `list_heads` (in bytes) the numbers of each list of pixels begin.
mod list_at {
    pub(super) const ALL_SAMPLES: usize = 0;
    pub(super) const LAMPS: usize = 16;
    pub(super) const SUN: usize = 32;
    pub(super) const LAYERS: usize = 48;
    pub(super) const MIRRORS: usize = 64;
}

/// An empty list: no groups of threads yet, 1 x 1, no entries.
const EMPTY_LIST_HEAD: [u32; 4] = [0, 1, 1, 0];

pub(super) fn lean_bits(options: &Options) -> u32 {
    if !options.uses_lean_way {
        return 0;
    }
    let lean_words = options
        .debug_words
        .split(',')
        .filter_map(|word| word.strip_prefix("lean-"));
    let left_out_bits = lean_words
        .filter_map(|bit_text| bit_text.parse::<u32>().ok())
        .fold(0, |joined_bits, bit_text| joined_bits | bit_text);
    LEAN_ALL & !left_out_bits
}

pub(super) struct QuickDrawing<'a> {
    options: &'a Options,
    loaded_scene: &'a LoadedScene,
    light_store: &'a LightStore<'a>,
    lean_bits: u32,
    /// rays go to lists (`late` in the shaders), or are traced in place
    pub(super) uses_late_lists: bool,
    quick_buffers: Option<QuickBuffers>,
    surface_buffers: Option<SurfaceBuffers>,
    late_ray_lists: Option<LateLists>,
    late_rays_used: LateRaysUsed,
    pixels_with_unsettled_lamps: Option<PixelList>,
}

/// Made with the first picture, like all that follow: they are large.
struct QuickBuffers {
    /// per pixel: what its four samples hit, 96 bytes
    first_hits: GpuBuffer,
    /// per pixel: the sum of its four samples
    sample_sums: GpuBuffer,
    /// per pixel: its place in the other lists
    list_places: GpuBuffer,
    /// the lists of pixels that need more, one behind the other
    pixel_lists: GpuBuffer,
    /// how many entries each list has
    list_heads: GpuBuffer,
    /// per pixel: which lamps its samples see
    visible_lamp_bits: GpuBuffer,
}

/// A list of pixels that the GPU writes, and how many they are.
struct PixelList {
    pixel_buffer: GpuBuffer,
    list_heads: GpuBuffer,
}

/// --lean: the surfaces of the pixels that need all samples.
struct SurfaceBuffers {
    sample_plans: GpuBuffer,
    list_heads: GpuBuffer,
    surface_list: GpuBuffer,
    /// the light of each surface
    surface_light: GpuBuffer,
}

/// The shadow rays and mirror images that are left for later: how many, the lists, and for how many of each there is
/// room (mirror images, surfaces, uses of an image, rays, samples' list heads).
struct LateLists {
    list_heads: GpuBuffer,
    list_buffer: GpuBuffer,
    list_capacities: [u32; 5],
}

/// What the quick way draws into and from.
pub(super) struct QuickJob<'j> {
    pub(super) frame_number: i32,
    pub(super) camera_samples: &'j CameraSamples,
    pub(super) kernel_arguments: &'j gpu::KernelArguments<'j>,
    /// --tween: the picture's mirror images alone
    pub(super) mirror_images: Option<&'j GpuBuffer>,
    /// encodes again what has to come before the picture, if it is drawn a second time
    pub(super) encode_preparation_again: &'j dyn Fn(&gpu::CommandBuffer),
    /// encodes what belongs to the end of the picture's commands
    pub(super) encode_end_of_picture: &'j dyn Fn(&gpu::CommandBuffer),
}

pub(super) struct QuickResult {
    pub(super) gpu_ms: f64,
    /// of the light's commands, which were still on their way
    pub(super) stored_light_ms: f64,
    pub(super) log_note: String,
}

/// The commands of a picture. With --timing each step has commands of its own.
struct StepCommands<'s> {
    gpu: &'s Gpu,
    commands: Vec<gpu::CommandBuffer>,
    has_own_commands: bool,
}

impl StepCommands<'_> {
    fn current_command(&self) -> &gpu::CommandBuffer {
        self.commands.last().unwrap()
    }

    fn end_step(&mut self) {
        if self.has_own_commands {
            if crate::profiler::is_on() {
                crate::profiler::run_and_wait(self.current_command(), "compute");
            } else {
                self.current_command().commit();
            }
            self.commands.push(self.gpu.queue.commandBuffer().unwrap());
        }
    }
}

/// The same resources, some slots with other buffers.
fn with_replaced_buffers<'b>(
    kernel_arguments: &gpu::KernelArguments<'b>,
    new_buffers: &[(usize, &'b GpuBuffer)],
) -> gpu::KernelArguments<'b> {
    let is_replaced = |buffer_slot: usize| new_buffers.iter().any(|(other_slot, _)| *other_slot == buffer_slot);
    let kept_buffers = kernel_arguments
        .buffers
        .iter()
        .filter(|(buffer_slot, _)| !is_replaced(*buffer_slot));
    gpu::KernelArguments {
        top_structure: kernel_arguments.top_structure,
        lower_structures: kernel_arguments.lower_structures,
        material_textures: kernel_arguments.material_textures,
        buffers: kept_buffers.chain(new_buffers).copied().collect(),
        small_records: kernel_arguments.small_records.clone(),
        slot_textures: kernel_arguments.slot_textures.clone(),
    }
}

/// The same, and in one slot the number of a round of late rays: 0 and 1 for the surfaces, 2 for what lies behind
/// glass.
fn with_round_of_late_rays<'b>(
    kernel_arguments: &gpu::KernelArguments<'b>,
    new_buffers: &[(usize, &'b GpuBuffer)],
    buffer_slot: usize,
    round_index: usize,
) -> gpu::KernelArguments<'b> {
    let mut kernel_arguments = with_replaced_buffers(kernel_arguments, new_buffers);
    kernel_arguments
        .buffers
        .retain(|(other_slot, _)| *other_slot != buffer_slot);
    kernel_arguments
        .small_records
        .push((buffer_slot, bytemuck::bytes_of(&ROUND_NUMBERS[round_index])));
    kernel_arguments
}

const ROUND_BEHIND_GLASS: usize = 2;
const ROUND_SLOT: usize = 17;

impl LateLists {
    fn new(gpu: &Gpu, list_capacities: [u32; 5]) -> LateLists {
        let (list_heads, list_buffer) = new_late_ray_buffers(gpu, &list_capacities);
        LateLists {
            list_heads,
            list_buffer,
            list_capacities,
        }
    }

    fn bytes_of_entries(entries: &[u32; 5]) -> usize {
        let sizes = entries.iter().zip(BYTES_PER_LATE_ENTRY);
        sizes
            .map(|(&entry_count, bytes_per_entry)| entry_count as usize * bytes_per_entry)
            .sum()
    }

    fn write_empty_list_heads(&self, pixel_count: usize) {
        // (the lamps' rays lie in the same memory, behind 32 bytes a pixel)
        let lamp_ray_capacity =
            LateLists::bytes_of_entries(&self.list_capacities).saturating_sub(pixel_count * 32) / 16;
        let empty_lists = EMPTY_LIST_HEAD.repeat(17);
        Gpu::write_buffer(
            &self.list_heads,
            &[
                self.list_capacities.as_slice(),
                &[lamp_ray_capacity as u32, 0, 0],
                &empty_lists,
            ]
            .concat(),
        );
    }
}

impl<'a> QuickDrawing<'a> {
    pub(super) fn new(light_store: &'a LightStore<'a>, lean_bits: u32) -> QuickDrawing<'a> {
        let loaded_scene = light_store.loaded_scene;
        QuickDrawing {
            options: light_store.options,
            loaded_scene,
            light_store,
            lean_bits,
            uses_late_lists: loaded_scene.compiled_flags_of_libraries[0].has_only_rectangle_lamps
                && loaded_scene.material_graphs.is_some(),
            quick_buffers: None,
            surface_buffers: None,
            late_ray_lists: None,
            late_rays_used: LateRaysUsed::default(),
            pixels_with_unsettled_lamps: None,
        }
    }

    fn pixel_count(&self) -> usize {
        (self.loaded_scene.width * self.loaded_scene.height) as usize
    }

    fn get_or_make_buffers(&mut self) -> &QuickBuffers {
        let (gpu, pixel_count) = (&self.loaded_scene.gpu, self.pixel_count());
        self.quick_buffers.get_or_insert_with(|| QuickBuffers {
            first_hits: gpu.new_private_buffer(pixel_count * 96),
            sample_sums: gpu.new_private_buffer(pixel_count * 16),
            list_places: gpu.new_private_buffer(pixel_count * 4),
            pixel_lists: gpu.new_private_buffer(pixel_count * 40),
            list_heads: gpu.new_shared_buffer(80),
            visible_lamp_bits: gpu.new_private_buffer(pixel_count * 16),
        })
    }

    /// Where the pictures between two others find out which pixels to draw.
    pub(super) fn sample_sum_buffer(&mut self) -> GpuBuffer {
        self.get_or_make_buffers().sample_sums.clone()
    }

    fn make_all_buffers(&mut self) {
        let (gpu, pixel_count) = (&self.loaded_scene.gpu, self.pixel_count());
        self.get_or_make_buffers();
        self.surface_buffers.get_or_insert_with(|| SurfaceBuffers {
            sample_plans: gpu.new_private_buffer(pixel_count * 16),
            list_heads: gpu.new_shared_buffer(32),
            surface_list: gpu.new_private_buffer(pixel_count * 64),
            surface_light: gpu.new_private_buffer(pixel_count * 128),
        });
        let uses_late_lists = self.uses_late_lists;
        self.late_ray_lists.get_or_insert_with(|| {
            // Enough for all but the shots full of glass: 600 bytes a pixel. (With 440, 79 pictures of a film had to be
            // drawn again, and 37 of its 87 shots had one.)
            let pixel_count = pixel_count as u32;
            let list_capacities = [
                pixel_count * 13 / 4,
                pixel_count * 17 / 10,
                pixel_count * 7,
                pixel_count * 5,
                pixel_count * 17 / 10,
            ];
            LateLists::new(gpu, if uses_late_lists { list_capacities } else { [0; 5] })
        });
        if uses_late_lists || self.lean_bits & LEAN_REUSES_LAMP_RAYS != 0 {
            self.pixels_with_unsettled_lamps.get_or_insert_with(|| PixelList {
                pixel_buffer: gpu.new_private_buffer(pixel_count * 16),
                list_heads: gpu.new_shared_buffer(64),
            });
        }
    }

    /// `picture_command`: what was encoded for this picture before.
    pub(super) fn draw_picture(&mut self, quick_job: &QuickJob, picture_command: gpu::CommandBuffer) -> QuickResult {
        let gpu = &self.loaded_scene.gpu;
        let (mut gpu_ms, mut light_cache_ms) = (0.0, 0.0);
        let mut picture_command = picture_command;
        loop {
            self.make_all_buffers();
            let (step_commands, first_step) = self.encode_picture(quick_job, picture_command);
            crate::profiler::run_and_wait(step_commands.current_command(), "compute");
            light_cache_ms += crate::profiler::wait_for_sent_ms();
            let step_ms: Vec<f64> = step_commands
                .commands
                .iter()
                .map(|picture_command| gpu::gpu_ms(picture_command))
                .collect();
            gpu_ms += step_ms.iter().sum::<f64>();
            if self.uses_late_lists && self.adapt_late_ray_room(quick_job.frame_number) {
                // (the look at the surfaces adds up in `mirror_images`, which only the kernel `tween_seen` empties:
                // without this the second drawing went on from the first one's sums, and the pictures between took over
                // a wrong share of mirror images)
                picture_command = gpu.queue.commandBuffer().unwrap();
                if let Some(mirror_images) = quick_job.mirror_images {
                    gpu::encode_clear(&picture_command, mirror_images);
                }
                (quick_job.encode_preparation_again)(&picture_command);
                continue;
            }
            return QuickResult {
                gpu_ms,
                stored_light_ms: light_cache_ms,
                log_note: self.report_step_times(&step_ms, first_step),
            };
        }
    }

    /// Out: the steps, and the number of the one that shades the first four samples.
    fn encode_picture(&self, quick_job: &QuickJob, picture_command: gpu::CommandBuffer) -> (StepCommands<'a>, usize) {
        let gpu = &self.loaded_scene.gpu;
        let (quick_buffers, surface_buffers) = (
            self.quick_buffers.as_ref().unwrap(),
            self.surface_buffers.as_ref().unwrap(),
        );
        Gpu::write_buffer(&quick_buffers.list_heads, &EMPTY_LIST_HEAD.repeat(5));
        let sample_statistics = gpu.new_buffer_with(&[choose_quick_samples(
            &quick_job.camera_samples.samples,
            quick_job.camera_samples.sun_rim_directions,
        )]);
        let all_pixels = gpu::thread_grid(self.loaded_scene.width as usize, self.loaded_scene.height as usize);
        let group_size = gpu::thread_grid(8, 8);
        let mut step_commands = StepCommands {
            gpu,
            commands: vec![picture_command],
            has_own_commands: self.options.prints_timing || crate::profiler::counts_rays(),
        };
        let traces_one_ray_per_lamp = self.lean_bits & LEAN_ONE_LAMP_RAY != 0;
        if traces_one_ray_per_lamp {
            // one ray a lamp and pixel; its answers lie where the lamps' bits come later
            let half_the_pixels = MTLSize {
                width: all_pixels.width.div_ceil(2),
                ..all_pixels
            };
            let kernel_arguments = with_replaced_buffers(
                quick_job.kernel_arguments,
                &[(17, &quick_buffers.visible_lamp_bits), (18, &quick_buffers.sample_sums)],
            );
            gpu::encode_over_grid(
                step_commands.current_command(),
                &gpu.lean_kernels.trace_one_ray_per_lamp,
                &kernel_arguments,
                half_the_pixels,
                group_size,
            );
            step_commands.end_step();
        }
        let late_ray_lists = self.late_ray_lists.as_ref().unwrap();
        late_ray_lists.write_empty_list_heads(self.pixel_count());
        let first_step = step_commands.commands.len() - 1;
        let mut arguments_of_first_samples = vec![
            (17, &quick_buffers.first_hits),
            (18, &quick_buffers.sample_sums),
            (19, &quick_buffers.list_places),
            (24, &quick_buffers.pixel_lists),
            (27, &quick_buffers.list_heads),
            (29, &sample_statistics),
        ];
        if traces_one_ray_per_lamp {
            arguments_of_first_samples.push((16, &quick_buffers.visible_lamp_bits));
        }
        let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &arguments_of_first_samples);
        gpu::encode_over_grid(
            step_commands.current_command(),
            &gpu.quick_kernels.shade_four_samples,
            &kernel_arguments,
            all_pixels,
            group_size,
        );
        step_commands.end_step();
        self.encode_behind_glass(quick_job, &mut step_commands, &sample_statistics);
        step_commands.end_step();
        if self.light_store.has_rough_mirrors {
            // what rough mirrors show, over the pixels round each (`shaded` is free until the surfaces are shaded)
            let kernel_arguments = with_replaced_buffers(
                quick_job.kernel_arguments,
                &[
                    (17, &quick_buffers.first_hits),
                    (18, &quick_buffers.sample_sums),
                    (20, &surface_buffers.surface_light),
                ],
            );
            gpu::encode_over_grid_without_rays(
                step_commands.current_command(),
                &gpu.quick_kernels.average_rough_mirrors,
                &kernel_arguments,
                all_pixels,
                group_size,
            );
            step_commands.end_step();
        }
        let kernel_arguments = with_replaced_buffers(
            quick_job.kernel_arguments,
            &[
                (17, &quick_buffers.first_hits),
                (18, &quick_buffers.sample_sums),
                (19, &quick_buffers.list_places),
                (20, &surface_buffers.surface_light),
                (24, &quick_buffers.pixel_lists),
                (27, &quick_buffers.list_heads),
                (29, &quick_buffers.visible_lamp_bits),
            ],
        );
        gpu::encode_over_grid_without_rays(
            step_commands.current_command(),
            &gpu.quick_kernels.sort_pixels_into_lists,
            &kernel_arguments,
            all_pixels,
            group_size,
        );
        if !self.options.has_debug_word("shade-map") {
            self.encode_refinement(quick_job, &mut step_commands, &sample_statistics);
        }
        (quick_job.encode_end_of_picture)(step_commands.current_command());
        (step_commands, first_step)
    }

    /// The pixels whose four samples lie behind glass.
    fn encode_behind_glass(
        &self,
        quick_job: &QuickJob,
        step_commands: &mut StepCommands,
        sample_statistics: &GpuBuffer,
    ) {
        let gpu = &self.loaded_scene.gpu;
        let (quick_buffers, surface_buffers) = (
            self.quick_buffers.as_ref().unwrap(),
            self.surface_buffers.as_ref().unwrap(),
        );
        let late_ray_lists = self.late_ray_lists.as_ref().unwrap();
        let list_heads = &quick_buffers.list_heads;
        if !self.uses_late_lists {
            let kernel_arguments = with_replaced_buffers(
                quick_job.kernel_arguments,
                &quick_buffers.arguments_for_listed_pixels(sample_statistics),
            );
            gpu::encode_over_list(
                step_commands.current_command(),
                &gpu.quick_kernels.shade_behind_glass,
                &kernel_arguments,
                list_heads,
                list_at::LAYERS,
            );
            return;
        }
        let shading_arguments = [
            (15, &late_ray_lists.list_heads),
            (16, &late_ray_lists.list_buffer),
            (18, &surface_buffers.surface_light),
            (19, &quick_buffers.pixel_lists),
            (27, list_heads),
            (29, sample_statistics),
        ];
        let kernel_arguments = with_round_of_late_rays(
            quick_job.kernel_arguments,
            &shading_arguments,
            ROUND_SLOT,
            ROUND_BEHIND_GLASS,
        );
        gpu::encode_over_list(
            step_commands.current_command(),
            &gpu.late_ray_kernels.shade_behind_glass,
            &kernel_arguments,
            list_heads,
            list_at::LAYERS,
        );
        step_commands.end_step();
        self.encode_late_rays(quick_job, step_commands, ROUND_BEHIND_GLASS);
        let sum_arguments = [
            (15, &late_ray_lists.list_heads),
            (16, &late_ray_lists.list_buffer),
            (18, &surface_buffers.surface_light),
            (19, &quick_buffers.pixel_lists),
            (20, &quick_buffers.first_hits),
            (21, &quick_buffers.sample_sums),
            (22, self.mirror_images_or_any(quick_job)),
            (27, list_heads),
        ];
        let kernel_arguments = with_round_of_late_rays(
            quick_job.kernel_arguments,
            &sum_arguments,
            ROUND_SLOT,
            ROUND_BEHIND_GLASS,
        );
        gpu::encode_over_list_without_rays(
            step_commands.current_command(),
            &gpu.late_ray_kernels.sum_behind_glass,
            &kernel_arguments,
            list_heads,
            list_at::LAYERS,
        );
    }

    /// (a slot must be filled, though nothing reads it without --tween)
    fn mirror_images_or_any<'b>(&'b self, quick_job: &'b QuickJob) -> &'b GpuBuffer {
        quick_job.mirror_images.unwrap_or(&self.light_store.picture_lamp_buffer)
    }

    /// The mirror images and the shadow rays that a round has left: the images, the sun on what they show, the
    /// questions for the lamps, and all shadow rays.
    fn encode_late_rays(&self, quick_job: &QuickJob, step_commands: &mut StepCommands, round_index: usize) {
        let (gpu, late_ray_lists) = (&self.loaded_scene.gpu, self.late_ray_lists.as_ref().unwrap());
        // (each with the place where the number of its list stands)
        let kernels_and_list_heads = [
            (&gpu.late_ray_kernels.shade_mirror_images, 32 + round_index * 64, true),
            (
                &gpu.late_ray_kernels.trace_mirror_sun_shadows,
                256 + round_index * 16,
                true,
            ),
            (&gpu.late_ray_kernels.list_shadow_rays, 48 + round_index * 64, false),
            (&gpu.late_ray_kernels.trace_shadow_rays, 80 + round_index * 64, true),
        ];
        for (kernel, list_head_offset, traces_rays) in kernels_and_list_heads {
            let late_ray_buffers = [(15, &late_ray_lists.list_heads), (16, &late_ray_lists.list_buffer)];
            let kernel_arguments =
                with_round_of_late_rays(quick_job.kernel_arguments, &late_ray_buffers, ROUND_SLOT, round_index);
            if traces_rays {
                gpu::encode_over_list(
                    step_commands.current_command(),
                    kernel,
                    &kernel_arguments,
                    &late_ray_lists.list_heads,
                    list_head_offset,
                );
            } else {
                gpu::encode_over_list_without_rays(
                    step_commands.current_command(),
                    kernel,
                    &kernel_arguments,
                    &late_ray_lists.list_heads,
                    list_head_offset,
                );
            }
            step_commands.end_step();
        }
    }

    /// What the look round found to differ.
    fn encode_refinement(&self, quick_job: &QuickJob, step_commands: &mut StepCommands, sample_statistics: &GpuBuffer) {
        let gpu = &self.loaded_scene.gpu;
        let quick_buffers = self.quick_buffers.as_ref().unwrap();
        let list_heads = &quick_buffers.list_heads;
        let arguments_of_list = quick_buffers.arguments_for_listed_pixels(sample_statistics);
        if self.light_store.has_rough_mirrors {
            // rough mirrors whose own and whose neighbours' rays do not settle what they show
            step_commands.end_step();
            let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &arguments_of_list);
            gpu::encode_over_list(
                step_commands.current_command(),
                &gpu.quick_kernels.trace_more_mirror_rays,
                &kernel_arguments,
                list_heads,
                list_at::MIRRORS,
            );
        }
        step_commands.end_step();
        let mut arguments_for_sun = arguments_of_list.clone();
        arguments_for_sun.push((24, &self.light_store.unused_buffer));
        let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &arguments_for_sun);
        gpu::encode_over_list(
            step_commands.current_command(),
            &gpu.quick_kernels.soften_sun_shadow,
            &kernel_arguments,
            list_heads,
            list_at::SUN,
        );
        step_commands.end_step();
        let mut arguments_for_lamps = arguments_of_list.clone();
        arguments_for_lamps.push((24, &quick_buffers.visible_lamp_bits));
        let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &arguments_for_lamps);
        gpu::encode_over_list(
            step_commands.current_command(),
            &gpu.quick_kernels.trace_lamp_shadows,
            &kernel_arguments,
            list_heads,
            list_at::LAMPS,
        );
        step_commands.end_step();
        let unsettled_pixels = if self.uses_late_lists {
            Some(self.encode_shared_lamp_rays(quick_job, step_commands))
        } else if self.lean_bits & LEAN_REUSES_LAMP_RAYS != 0 {
            Some(self.encode_lamps_from_neighbours(quick_job, step_commands))
        } else {
            None
        };
        if let Some(unsettled_pixels) = unsettled_pixels {
            arguments_for_lamps.retain(|(buffer_slot, _)| !matches!(buffer_slot, 19 | 27));
            arguments_for_lamps.extend([(19, &unsettled_pixels.pixel_buffer), (27, &unsettled_pixels.list_heads)]);
        }
        let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &arguments_for_lamps);
        let lamp_list_heads = unsettled_pixels.map_or(list_heads, |unsettled_pixels| &unsettled_pixels.list_heads);
        gpu::encode_over_list(
            step_commands.current_command(),
            &gpu.quick_kernels.soften_lamp_shadows,
            &kernel_arguments,
            lamp_list_heads,
            list_at::LAMPS,
        );
        step_commands.end_step();
        if self.lean_bits & LEAN_SHADES_SURFACES_ONCE != 0 {
            self.encode_surface_shading(quick_job, step_commands, sample_statistics);
        }
        let mut arguments_for_all_samples = arguments_for_sun;
        arguments_for_all_samples.retain(|(buffer_slot, _)| *buffer_slot != 17);
        arguments_for_all_samples.push((17, &quick_buffers.list_places));
        let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &arguments_for_all_samples);
        gpu::encode_over_list(
            step_commands.current_command(),
            &gpu.quick_kernels.render_listed_pixels,
            &kernel_arguments,
            list_heads,
            list_at::ALL_SAMPLES,
        );
    }

    /// The pixels whose lamp rays all stand in the pixels round them are done here. Out: the others.
    fn encode_lamps_from_neighbours(&self, quick_job: &QuickJob, step_commands: &mut StepCommands) -> &PixelList {
        let quick_buffers = self.quick_buffers.as_ref().unwrap();
        let unsettled_pixels = self.pixels_with_unsettled_lamps.as_ref().unwrap();
        Gpu::write_buffer(&unsettled_pixels.list_heads, &EMPTY_LIST_HEAD.repeat(3));
        let kernel_arguments = with_replaced_buffers(
            quick_job.kernel_arguments,
            &[
                (17, &quick_buffers.first_hits),
                (18, &quick_buffers.sample_sums),
                (19, &quick_buffers.pixel_lists),
                (20, &unsettled_pixels.pixel_buffer),
                (21, &unsettled_pixels.list_heads),
                (24, &quick_buffers.visible_lamp_bits),
                (27, &quick_buffers.list_heads),
            ],
        );
        gpu::encode_over_list_without_rays(
            step_commands.current_command(),
            &self.loaded_scene.gpu.lean_kernels.take_lamps_from_neighbours,
            &kernel_arguments,
            &quick_buffers.list_heads,
            list_at::LAMPS,
        );
        step_commands.end_step();
        unsettled_pixels
    }

    /// What the pixels round it know of a pixel's lamps, else the missing rays from a list. Out: the pixels that must
    /// be shaded again.
    fn encode_shared_lamp_rays(&self, quick_job: &QuickJob, step_commands: &mut StepCommands) -> &PixelList {
        let gpu = &self.loaded_scene.gpu;
        let (quick_buffers, late_ray_lists) = (
            self.quick_buffers.as_ref().unwrap(),
            self.late_ray_lists.as_ref().unwrap(),
        );
        let unsettled_pixels = self.pixels_with_unsettled_lamps.as_ref().unwrap();
        Gpu::write_buffer(&unsettled_pixels.list_heads, &EMPTY_LIST_HEAD.repeat(3));
        let listing_arguments = [
            (17, &quick_buffers.first_hits),
            (18, &quick_buffers.sample_sums),
            (19, &quick_buffers.pixel_lists),
            (20, &late_ray_lists.list_heads),
            (21, &late_ray_lists.list_buffer),
            (24, &quick_buffers.visible_lamp_bits),
            (27, &quick_buffers.list_heads),
            (28, &unsettled_pixels.pixel_buffer),
            (29, &unsettled_pixels.list_heads),
        ];
        let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &listing_arguments);
        gpu::encode_over_list_without_rays(
            step_commands.current_command(),
            &gpu.late_ray_kernels.list_edge_rays,
            &kernel_arguments,
            &quick_buffers.list_heads,
            list_at::LAMPS,
        );
        for round_index in 0..2 {
            step_commands.end_step();
            let late_ray_buffers = [(15, &late_ray_lists.list_heads), (16, &late_ray_lists.list_buffer)];
            let kernel_arguments =
                with_round_of_late_rays(quick_job.kernel_arguments, &late_ray_buffers, ROUND_SLOT, round_index);
            let list_head_offset = 224 + round_index * 16;
            gpu::encode_over_list(
                step_commands.current_command(),
                &gpu.late_ray_kernels.trace_edge_rays,
                &kernel_arguments,
                &late_ray_lists.list_heads,
                list_head_offset,
            );
            step_commands.end_step();
            let sum_arguments = [
                (17, &quick_buffers.first_hits),
                (20, &late_ray_lists.list_heads),
                (21, &late_ray_lists.list_buffer),
                (29, &unsettled_pixels.list_heads),
            ];
            let kernel_arguments = with_round_of_late_rays(quick_job.kernel_arguments, &sum_arguments, 18, round_index);
            gpu::encode_over_list_without_rays(
                step_commands.current_command(),
                &gpu.late_ray_kernels.sum_edge_rays,
                &kernel_arguments,
                &unsettled_pixels.list_heads,
                32,
            );
        }
        step_commands.end_step();
        unsettled_pixels
    }

    /// The surfaces of the pixels that need all samples, not their samples: one sample of each surface first, a look at
    /// how they differ, then the samples that are still missing.
    fn encode_surface_shading(
        &self,
        quick_job: &QuickJob,
        step_commands: &mut StepCommands,
        sample_statistics: &GpuBuffer,
    ) {
        let gpu = &self.loaded_scene.gpu;
        let (quick_buffers, surface_buffers) = (
            self.quick_buffers.as_ref().unwrap(),
            self.surface_buffers.as_ref().unwrap(),
        );
        let late_ray_lists = self.late_ray_lists.as_ref().unwrap();
        let list_heads = &quick_buffers.list_heads;
        Gpu::write_buffer(&surface_buffers.list_heads, &EMPTY_LIST_HEAD.repeat(2));
        let tolerance_buffer = gpu.new_buffer_with(&[self.options.lean_tolerance]);
        let plan_arguments = [
            (0, sample_statistics),
            (15, &quick_buffers.first_hits),
            (17, &surface_buffers.sample_plans),
            (18, &quick_buffers.sample_sums),
            (19, &quick_buffers.pixel_lists),
            (24, &surface_buffers.list_heads),
            (27, list_heads),
            (29, &surface_buffers.surface_list),
        ];
        let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &plan_arguments);
        gpu::encode_over_list_without_rays(
            step_commands.current_command(),
            &gpu.lean_kernels.choose_samples,
            &kernel_arguments,
            list_heads,
            list_at::ALL_SAMPLES,
        );
        step_commands.end_step();
        let shading_arguments = [
            (15, &late_ray_lists.list_heads),
            (16, &late_ray_lists.list_buffer),
            (17, &quick_buffers.list_places),
            (18, &quick_buffers.sample_sums),
            (19, &quick_buffers.pixel_lists),
            (24, &surface_buffers.list_heads),
            (27, &surface_buffers.surface_light),
            (29, &surface_buffers.surface_list),
        ];
        let weighing_arguments = [
            (8, &quick_buffers.list_places),
            (17, &quick_buffers.first_hits),
            (18, &quick_buffers.sample_sums),
            (19, &quick_buffers.pixel_lists),
            (20, &surface_buffers.sample_plans),
            (21, &surface_buffers.surface_light),
            (22, sample_statistics),
            (23, &tolerance_buffer),
            (24, &surface_buffers.list_heads),
            (27, list_heads),
            (28, self.mirror_images_or_any(quick_job)),
            (29, &surface_buffers.surface_list),
        ];
        let kernels_of_rounds = [
            (
                &gpu.lean_kernels.shade_first_samples,
                &gpu.lean_kernels.weigh_first_samples,
            ),
            (
                &gpu.lean_kernels.shade_second_samples,
                &gpu.lean_kernels.weigh_all_samples,
            ),
        ];
        for (round_index, (shade_kernel, weigh_kernel)) in kernels_of_rounds.into_iter().enumerate() {
            let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &shading_arguments);
            gpu::encode_over_list(
                step_commands.current_command(),
                shade_kernel,
                &kernel_arguments,
                &surface_buffers.list_heads,
                round_index * 16,
            );
            step_commands.end_step();
            if self.uses_late_lists {
                self.encode_late_rays(quick_job, step_commands, round_index);
                let sum_arguments = [
                    (15, &late_ray_lists.list_heads),
                    (16, &late_ray_lists.list_buffer),
                    (24, &surface_buffers.list_heads),
                    (27, &surface_buffers.surface_light),
                    (29, &surface_buffers.surface_list),
                ];
                let kernel_arguments =
                    with_round_of_late_rays(quick_job.kernel_arguments, &sum_arguments, ROUND_SLOT, round_index);
                gpu::encode_over_list_without_rays(
                    step_commands.current_command(),
                    &gpu.late_ray_kernels.sum_samples,
                    &kernel_arguments,
                    &surface_buffers.list_heads,
                    round_index * 16,
                );
                step_commands.end_step();
            }
            let kernel_arguments = with_replaced_buffers(quick_job.kernel_arguments, &weighing_arguments);
            gpu::encode_over_list_without_rays(
                step_commands.current_command(),
                weigh_kernel,
                &kernel_arguments,
                list_heads,
                list_at::ALL_SAMPLES,
            );
            step_commands.end_step();
        }
    }

    /// Makes more room where more was left for later than there was room for, or nearly so (then the next picture would
    /// have to be drawn again), and less where much of it is never used. Out: the picture has to be drawn again.
    fn adapt_late_ray_room(&mut self, frame_number: i32) -> bool {
        const NEARLY_FULL: f32 = 0.85;
        let gpu = &self.loaded_scene.gpu;
        let pixel_count = self.loaded_scene.width * self.loaded_scene.height;
        let (mut entries_needed, lamp_rays) = self.late_ray_entries_needed();
        let list_capacities = self.late_ray_lists.as_ref().unwrap().list_capacities;
        if crate::memory_book::detail_level() > 0 {
            print_late_ray_room(frame_number, &entries_needed, &list_capacities, pixel_count);
        }
        let some_list_exceeds = |capacity_share: f32| {
            let mut needed_and_capacity = entries_needed.iter().zip(list_capacities);
            needed_and_capacity.any(|(&entry_count_needed, list_capacity)| {
                entry_count_needed as f32 > capacity_share * list_capacity as f32
            })
        };
        if some_list_exceeds(NEARLY_FULL) {
            let is_full = some_list_exceeds(1.0);
            // (surfaces that found no room left no rays, so these are not counted yet: room for one each, or the
            // picture is drawn a third time)
            if entries_needed[1] > list_capacities[1] {
                entries_needed[3] = entries_needed[3].max(entries_needed[1]);
            }
            if is_full {
                eprintln!(
                    "frame {frame_number}: {entries_needed:?} mirror images, surfaces, uses, rays and samples left for later, room \
                     for {list_capacities:?}: drawn again"
                );
            }
            let reserve_share = number_from_environment("REEVEE_LATER_MORE", 0.25);
            let larger_capacities = std::array::from_fn(|list_index| {
                if entries_needed[list_index] as f32 > NEARLY_FULL * list_capacities[list_index] as f32 {
                    entries_needed[list_index] + (entries_needed[list_index] as f32 * reserve_share) as u32
                } else {
                    list_capacities[list_index]
                }
            });
            drop(self.late_ray_lists.take()); // (its memory first)
            self.late_ray_lists = Some(LateLists::new(gpu, larger_capacities));
            if is_full {
                return true;
            }
        }
        // After the first two pictures: as much as three times, then twice what they needed. (More than that later: the
        // picture is drawn again, as above)
        let list_capacities = self.late_ray_lists.as_ref().unwrap().list_capacities;
        if let Some(smaller_capacities) =
            self.late_rays_used
                .smaller_capacities(entries_needed, lamp_rays, &list_capacities, pixel_count)
        {
            gpu.end_residency(
                self.late_ray_lists
                    .iter()
                    .map(|late_ray_lists| &late_ray_lists.list_buffer),
            );
            drop(self.late_ray_lists.take());
            self.late_ray_lists = Some(LateLists::new(gpu, smaller_capacities));
        }
        false
    }

    /// How many entries of each list the picture needed (the order of `LateLists::list_capacities`), and how many lamp rays.
    fn late_ray_entries_needed(&self) -> ([u32; 5], u32) {
        let late_ray_lists = self.late_ray_lists.as_ref().unwrap();
        let list_numbers: &[u32] = Gpu::read_buffer(&late_ray_lists.list_heads, 76);
        let surface_list_numbers: &[u32] = Gpu::read_buffer(&self.surface_buffers.as_ref().unwrap().list_heads, 8);
        let pixels_behind_glass = Gpu::read_buffer::<u32>(&self.quick_buffers.as_ref().unwrap().list_heads, 16)[15];
        let most_in_a_round = |list_index: usize| {
            (0..3)
                .map(|round_index| list_numbers[8 + 16 * round_index + 4 * list_index + 3])
                .max()
                .unwrap()
        };
        let sun_ray_count = (0..3)
            .map(|round_index| list_numbers[64 + 4 * round_index + 3])
            .max()
            .unwrap();
        let lamp_ray_count = list_numbers[59] + list_numbers[63];
        let lamp_rays_without_room = lamp_ray_count.saturating_sub(list_numbers[5]);
        let entries_needed = [
            most_in_a_round(0).max(sun_ray_count),
            most_in_a_round(1),
            most_in_a_round(2),
            if lamp_rays_without_room > 0 {
                late_ray_lists.list_capacities[3] + lamp_rays_without_room
            } else {
                most_in_a_round(3)
            },
            surface_list_numbers[3]
                .max(surface_list_numbers[7])
                .max(2 * pixels_behind_glass),
        ];
        (entries_needed, lamp_ray_count)
    }

    /// For the profile, and with --timing for the log.
    fn report_step_times(&self, step_ms: &[f64], first_step: usize) -> String {
        let list_numbers: &[u32] = Gpu::read_buffer(&self.quick_buffers.as_ref().unwrap().list_heads, 16);
        let (all_sample_pixels, lamp_pixels, sun_pixels, glass_pixels) =
            (list_numbers[3], list_numbers[7], list_numbers[11], list_numbers[15]);
        let pixel_count = self.loaded_scene.width * self.loaded_scene.height;
        if crate::profiler::is_on() {
            crate::profiler::note_pixel_classes(serde_json::json!({
                "pixels": pixel_count, "full": all_sample_pixels, "lamps": lamp_pixels, "sun": sun_pixels, "layers": glass_pixels
            }));
        }
        if !self.options.prints_timing {
            return String::new();
        }
        let percent = |counted_pixels: u32| counted_pixels as f64 * 100.0 / pixel_count as f64;
        let samples_per_full_pixel = self.surface_buffers.as_ref().map(|surface_buffers| {
            let numbers_of_surface_lists: &[u32] = Gpu::read_buffer(&surface_buffers.list_heads, 8);
            let per_pixel = |counted_rays: u32| counted_rays as f64 / all_sample_pixels.max(1) as f64;
            (
                per_pixel(numbers_of_surface_lists[3]),
                per_pixel(numbers_of_surface_lists[7]),
            )
        });
        let first_rays_ms = if first_step > 0 { step_ms[0] } else { 0.0 };
        let step_ms = &step_ms[first_step..];
        let rounded_step_ms: Vec<f64> = step_ms[1..].iter().map(|ms| (ms * 10.0).round() / 10.0).collect();
        format!(
            " [first rays {first_rays_ms:.1} ms] [4 samples {:.1} ms; full {:.2} %, lamps {:.2} %, sun {:.2} %, \
             layers {:.2} % of pixels; layers, look, sun, lamps, lamps, full {rounded_step_ms:?} ms; lean samples a full \
            pixel {samples_per_full_pixel:.2?}]",
            step_ms[0],
            percent(all_sample_pixels),
            percent(lamp_pixels),
            percent(sun_pixels),
            percent(glass_pixels)
        )
    }
}

impl QuickBuffers {
    /// What a kernel reads that goes through a list of pixels.
    fn arguments_for_listed_pixels<'b>(&'b self, sample_statistics: &'b GpuBuffer) -> Vec<(usize, &'b GpuBuffer)> {
        vec![
            (17, &self.first_hits),
            (18, &self.sample_sums),
            (19, &self.pixel_lists),
            (27, &self.list_heads),
            (29, sample_statistics),
        ]
    }
}

fn print_late_ray_room(frame_number: i32, entries_needed: &[u32; 5], list_capacities: &[u32; 5], pixel_count: u32) {
    // (24: the sun's ray of a mirror image)
    let bytes_per_pixel = |entry_counts: &[u32; 5]| {
        (LateLists::bytes_of_entries(entry_counts) + entry_counts[0] as usize * 24) as f64 / pixel_count as f64
    };
    let entries_per_pixel: Vec<f32> = entries_needed
        .iter()
        .map(|&counted_pixels| (counted_pixels as f32 / pixel_count as f32 * 100.0).round() / 100.0)
        .collect();
    eprintln!(
        "later {frame_number}: bytes a pixel needed {:.0}, room {:.0}; per list {entries_per_pixel:?}",
        bytes_per_pixel(entries_needed),
        bytes_per_pixel(list_capacities)
    );
}
