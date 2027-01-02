//! All kernels of the shaders, by what they belong to. Each is compiled on its own, when it is needed or before
//! (`CompiledLater`).
use super::*;

/// The light that is kept in points on the surfaces.
pub struct LightKernels {
    /// one bounce for a list of points
    pub compute_pass: CompiledLater<Pipeline>,
    /// the older way, to compare
    pub compute_pass_old_way: CompiledLater<Pipeline>,
    /// for lamps with a buffer of their own
    pub compute_pass_with_own_lamps: CompiledLater<Pipeline>,
    /// where glowing things light the scene: known only at the first look for them
    pub compute_pass_with_emitters: CompiledLater<Pipeline>,
    pub add_scaled_slots: CompiledLater<Pipeline>,
    pub add_values: CompiledLater<Pipeline>,
    pub fill_copied_points: CompiledLater<Pipeline>,
    pub save_or_restore_points: CompiledLater<Pipeline>,
    pub mix_scene_states: CompiledLater<Pipeline>,
    pub sum_lamps: CompiledLater<Pipeline>,
    pub find_changed_points: CompiledLater<Pipeline>,
    pub move_points_out_of_solids: CompiledLater<Pipeline>,
    pub mark_seen_points: CompiledLater<Pipeline>,
    pub mark_nearby_points: CompiledLater<Pipeline>,
    pub find_needed_passes: CompiledLater<Pipeline>,
    pub find_unlit_places: CompiledLater<Pipeline>,
    /// --ref-probe
    pub compute_reference_light: CompiledLater<Pipeline>,
}

impl LightKernels {
    pub(super) fn new(pipeline_compiler: &PipelineCompiler) -> LightKernels {
        LightKernels {
            compute_pass: pipeline_compiler.compute_pipeline("light_pass"),
            compute_pass_old_way: pipeline_compiler.compute_pipeline("light_pass_old"),
            compute_pass_with_own_lamps: pipeline_compiler.compute_pipeline("light_pass_own"),
            compute_pass_with_emitters: pipeline_compiler.compute_pipeline("light_pass_glow"),
            add_scaled_slots: pipeline_compiler.compute_pipeline("light_combine"),
            add_values: pipeline_compiler.compute_pipeline("light_add"),
            fill_copied_points: pipeline_compiler.compute_pipeline("light_fill"),
            save_or_restore_points: pipeline_compiler.compute_pipeline("light_copy"),
            mix_scene_states: pipeline_compiler.compute_pipeline("light_mix"),
            sum_lamps: pipeline_compiler.compute_pipeline("light_lamps"),
            find_changed_points: pipeline_compiler.compute_pipeline("light_touch"),
            move_points_out_of_solids: pipeline_compiler.compute_pipeline("light_place"),
            mark_seen_points: pipeline_compiler.compute_pipeline("light_mark"),
            mark_nearby_points: pipeline_compiler.compute_pipeline("light_reach"),
            find_needed_passes: pipeline_compiler.compute_pipeline("light_need"),
            find_unlit_places: pipeline_compiler.compute_pipeline("light_unlit"),
            compute_reference_light: pipeline_compiler.compute_pipeline("reference_probe"),
        }
    }
}

/// The quick way to a picture: four samples a pixel first, the rest only where they differ.
pub struct QuickKernels {
    pub shade_four_samples: CompiledLater<Pipeline>,
    pub sort_pixels_into_lists: CompiledLater<Pipeline>,
    pub render_listed_pixels: CompiledLater<Pipeline>,
    pub soften_lamp_shadows: CompiledLater<Pipeline>,
    pub soften_sun_shadow: CompiledLater<Pipeline>,
    pub shade_behind_glass: CompiledLater<Pipeline>,
    pub trace_lamp_shadows: CompiledLater<Pipeline>,
    pub trace_more_mirror_rays: CompiledLater<Pipeline>,
    pub average_rough_mirrors: CompiledLater<Pipeline>,
}

impl QuickKernels {
    pub(super) fn new(pipeline_compiler: &PipelineCompiler) -> QuickKernels {
        QuickKernels {
            shade_four_samples: pipeline_compiler.compute_pipeline("quick_shade"),
            sort_pixels_into_lists: pipeline_compiler.compute_pipeline("quick_decide"),
            render_listed_pixels: pipeline_compiler.compute_pipeline("render_list"),
            soften_lamp_shadows: pipeline_compiler.compute_pipeline("quick_lamps"),
            soften_sun_shadow: pipeline_compiler.compute_pipeline("quick_sun"),
            shade_behind_glass: pipeline_compiler.compute_pipeline("quick_layers"),
            trace_lamp_shadows: pipeline_compiler.compute_pipeline("quick_lamp_rays"),
            trace_more_mirror_rays: pipeline_compiler.compute_pipeline("mirror_more"),
            average_rough_mirrors: pipeline_compiler.compute_pipeline("mirror_mean"),
        }
    }
}

/// --lean: a pixel's surfaces are shaded once each, not for every sample.
pub struct LeanKernels {
    pub choose_samples: CompiledLater<Pipeline>,
    pub shade_first_samples: CompiledLater<Pipeline>,
    pub weigh_first_samples: CompiledLater<Pipeline>,
    pub shade_second_samples: CompiledLater<Pipeline>,
    pub weigh_all_samples: CompiledLater<Pipeline>,
    pub take_lamps_from_neighbours: CompiledLater<Pipeline>,
    pub trace_one_ray_per_lamp: CompiledLater<Pipeline>,
}

impl LeanKernels {
    pub(super) fn new(pipeline_compiler: &PipelineCompiler) -> LeanKernels {
        LeanKernels {
            choose_samples: pipeline_compiler.compute_pipeline("lean_plan"),
            shade_first_samples: pipeline_compiler.compute_pipeline("lean_shade1"),
            weigh_first_samples: pipeline_compiler.compute_pipeline("lean_look"),
            shade_second_samples: pipeline_compiler.compute_pipeline("lean_shade2"),
            weigh_all_samples: pipeline_compiler.compute_pipeline("lean_join"),
            take_lamps_from_neighbours: pipeline_compiler.compute_pipeline("lean_lamps"),
            trace_one_ray_per_lamp: pipeline_compiler.compute_pipeline("lean_first_rays"),
        }
    }
}

/// Shadow rays and mirror images that the shading leaves in lists, to be traced together.
pub struct LateRayKernels {
    pub shade_behind_glass: CompiledLater<Pipeline>,
    pub shade_mirror_images: CompiledLater<Pipeline>,
    pub list_shadow_rays: CompiledLater<Pipeline>,
    pub trace_shadow_rays: CompiledLater<Pipeline>,
    pub sum_behind_glass: CompiledLater<Pipeline>,
    pub sum_samples: CompiledLater<Pipeline>,
    pub list_edge_rays: CompiledLater<Pipeline>,
    pub trace_edge_rays: CompiledLater<Pipeline>,
    pub sum_edge_rays: CompiledLater<Pipeline>,
    pub trace_mirror_sun_shadows: CompiledLater<Pipeline>,
}

impl LateRayKernels {
    pub(super) fn new(pipeline_compiler: &PipelineCompiler) -> LateRayKernels {
        LateRayKernels {
            shade_behind_glass: pipeline_compiler.compute_pipeline("layers_shade"),
            shade_mirror_images: pipeline_compiler.compute_pipeline("late_mirror"),
            list_shadow_rays: pipeline_compiler.compute_pipeline("late_ask"),
            trace_shadow_rays: pipeline_compiler.compute_pipeline("late_trace"),
            sum_behind_glass: pipeline_compiler.compute_pipeline("layers_sum"),
            sum_samples: pipeline_compiler.compute_pipeline("lean_sum"),
            list_edge_rays: pipeline_compiler.compute_pipeline("lamps_ask"),
            trace_edge_rays: pipeline_compiler.compute_pipeline("lamps_trace"),
            sum_edge_rays: pipeline_compiler.compute_pipeline("lamps_sum"),
            trace_mirror_sun_shadows: pipeline_compiler.compute_pipeline("mirror_sun"),
        }
    }
}

/// --tween: a frame taken from two finished ones, and what must be drawn of it all the same.
pub struct TweenKernels {
    pub take_from_neighbours: CompiledLater<Pipeline>,
    pub compare_neighbours: CompiledLater<Pipeline>,
    pub widen_mask_along_rows: CompiledLater<Pipeline>,
    pub widen_mask_along_columns: CompiledLater<Pipeline>,
    pub note_visible_surfaces: CompiledLater<Pipeline>,
    pub save_picture_layers: CompiledLater<Pipeline>,
    pub make_linear_picture: CompiledLater<Pipeline>,
    pub round_to_half_floats: CompiledLater<Pipeline>,
}

impl TweenKernels {
    pub(super) fn new(pipeline_compiler: &PipelineCompiler) -> TweenKernels {
        TweenKernels {
            take_from_neighbours: pipeline_compiler.compute_pipeline("tween"),
            compare_neighbours: pipeline_compiler.compute_pipeline("tween_test"),
            widen_mask_along_rows: pipeline_compiler.compute_pipeline("tween_mask_x"),
            widen_mask_along_columns: pipeline_compiler.compute_pipeline("tween_mask_y"),
            note_visible_surfaces: pipeline_compiler.compute_pipeline("tween_seen"),
            save_picture_layers: pipeline_compiler.compute_pipeline("tween_keep"),
            make_linear_picture: pipeline_compiler.compute_pipeline("tween_lin"),
            round_to_half_floats: pipeline_compiler.compute_pipeline("tween_half"),
        }
    }
}

/// What each sample of a picture hits first.
pub struct RasterPipelines {
    /// for objects whose every hit counts
    pub solid: CompiledLater<RasterPipeline>,
    pub with_alpha_test: CompiledLater<RasterPipeline>,
}

impl RasterPipelines {
    pub(super) fn new(pipeline_compiler: &PipelineCompiler) -> RasterPipelines {
        RasterPipelines {
            solid: pipeline_compiler.raster_pipeline("raster_solid"),
            with_alpha_test: pipeline_compiler.raster_pipeline("raster_with_alpha_test"),
        }
    }
}
