//! The records, flags and sizes that the kernels share with this program. The shaders have the same ones
//! (shaders/10_records.metal, 11_flags_scene.metal), field by field and in the same order: a field added on one side
//! only gives garbage without an error.
use crate::gpu;

/// Where a mesh lies in the buffers that all meshes share, and how the light's points lie on it.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct MeshRecord {
    pub(crate) first_vertex: u32,
    pub(crate) first_index: u32,
    pub(crate) first_triangle: u32,
    pub(crate) triangle_count: u32,
    pub(crate) vertex_count: u32,
    /// the light's points are its vertices; otherwise they lie in a grid on each triangle
    pub(crate) has_points_at_vertices: u32,
    /// it has points on both sides
    pub(crate) is_two_sided: u32,
    /// with two sides: so many points further on are those of the back
    pub(crate) point_count_of_one_side: u32,
}

/// An object in the scene.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct InstanceRecord {
    /// three rows
    pub(crate) to_world: [[f32; 4]; 3],
    pub(crate) normals_to_world: [[f32; 4]; 3],
    pub(crate) mesh_index: u32,
    /// its place in the list of material numbers
    pub(crate) first_material: u32,
    /// the low 29 bits: how many. Bit 31: its hits need the alpha test; bit 30: and the check for coincident faces; bit
    /// 29: it is flat glass
    pub(crate) material_count_and_hit_bits: u32,
    /// of the light's points
    pub(crate) first_point: u32,
}

/// With MF_GRAPH the surface comes from the material's graph; the record then holds only the last block and the flags.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct MaterialRecord {
    /// with MF_ABSORB: what a metre of the glass takes away (Beer's law), 1/m
    pub(crate) base_color: [f32; 4],
    pub(crate) emission: [f32; 4],
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    pub(crate) ior: f32,
    pub(crate) transmission: f32,
    pub(crate) specular: f32,
    /// the slot of stored light that its changing reflectance scales, -1: none
    pub(crate) reflectance_slot: i32,
    pub(crate) emission_slot: i32,
    pub(crate) unused: f32,
    pub(crate) alpha: f32,
    pub(crate) normal_strength: f32,
    pub(crate) shadow_alpha: f32,
    /// of the closure, in a mix with a transparent one
    pub(crate) surface_weight: f32,
    /// numbers of textures, -1: none
    pub(crate) base_color_texture: i32,
    pub(crate) metallic_texture: i32,
    pub(crate) roughness_texture: i32,
    pub(crate) normal_texture: i32,
    pub(crate) alpha_texture: i32,
    pub(crate) emission_texture: i32,
    /// 0 opaque, 1 clip, 2 blend, 3 hashed
    pub(crate) alpha_mode: i32,
    /// MF_*
    pub(crate) flags: i32,
    pub(crate) graph_function: u32,
    pub(crate) first_parameter: u32,
    /// the closure that light falls on: 0 principled, 1 diffuse, 2 glossy
    pub(crate) graph_lobe: u32,
    pub(crate) also_unused: u32,
    /// the columns of the attribute table that the graph reads, -1: none
    pub(crate) graph_attributes: [i32; 4],
}

/// For the kernel that looks which points a change touches.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ChangeTestParameters {
    /// the box around all changes; w: how far along a bounce ray it is looked for, in metres
    pub(crate) box_low_and_ray_reach: [f32; 4],
    /// w: the least share of its rays that must meet a change
    pub(crate) box_high_and_least_ray_share: [f32; 4],
    pub(crate) rays_of_first_set: u32,
    pub(crate) rays_of_second_set: u32,
    pub(crate) some_let_light_through: u32,
    pub(crate) some_change_material: u32,
}

/// What all kernels know of the picture, or of the light's pass. Some fields mean another thing in a light kernel; the
/// kernel says so.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct FrameRecord {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sample_count: u32,
    /// F_*
    pub(crate) flags: u32,
    pub(crate) sun_irradiance: [f32; 4],
    pub(crate) sun_direction: [f32; 4],
    pub(crate) ambient_light: [f32; 4],
    pub(crate) haze_color: [f32; 4],
    pub(crate) color_shaper: [f32; 4],
    /// light passes: the box of the changed triangles
    pub(crate) changed_box_low: [f32; 4],
    pub(crate) changed_box_high: [f32; 4],
    pub(crate) haze_distance: f32,
    pub(crate) sky_strength: f32,
    /// the angle that a pixel sees, in radians
    pub(crate) pixel_angle: f32,
    pub(crate) color_table_size: f32,
    /// the tangent of half the angle under which the sun's disc is seen
    pub(crate) sun_radius_tangent: f32,
    pub(crate) clip_start: f32,
    /// a surface up to this rough shows a traced mirror image
    pub(crate) roughest_mirror: f32,
    pub(crate) nearness_limit: f32,
    pub(crate) texture_count: u32,
    pub(crate) point_count: u32,
    /// of each point; a picture: which map a test shows
    pub(crate) ray_count: u32,
    pub(crate) light_pass_index: u32,
    pub(crate) lamp_count: u32,
    pub(crate) lamp_slot_count: u32,
    pub(crate) first_sample: u32,
    /// a picture: how much four samples may differ, in 1/16 levels; a light pass: 1 when it goes over a list of points
    pub(crate) tolerance_or_is_listed: u32,
    pub(crate) attribute_count: u32,
    /// where the cells of coincident_faces.rs begin in the buffer of material slots, in words, and their bits
    pub(crate) coincident_cells_start: u32,
    pub(crate) coincident_bits_start: u32,
    /// a picture: TWEEN_*, what --tween does with it; a light pass: --later-rays, how many times more rays a seen point
    /// gets in the later bounces (0: the shader chooses)
    pub(crate) tween_mode_or_later_rays: u32,
    pub(crate) unused: [u32; 3],
    /// the LEAN_ bits (shaders, `lean`)
    pub(crate) lean_bits: u32,
    /// how many rays the points get that no camera sees: a byte for each pass, `ray_count` shifted right by it
    pub(crate) ray_halvings_of_unseen: u32,
    pub(crate) last_pass: u32,
    /// the lowest byte: threads for each point; bit 8: add up what they found; from bit 16 on: rays to glowing places
    pub(crate) point_splitting: u32,
    /// where the places on small bright surfaces begin in the lamps' buffer << 16 | how many
    pub(crate) bright_place_start_and_count: u32,
    /// filled in by gpu/encode.rs, for the shaders' intersection functions
    pub(crate) intersection_arguments: gpu::IntersectionArguments,
}

/// For `FrameRecord::tween_mode_or_later_rays`. Not set (0): drawn as if there were no --tween.
/// The picture is taken from two others where it can be.
pub(crate) const TWEEN_IS_BLENDED: u32 = 1;
/// The picture is drawn, and what lies behind a pane and what it mirrors is kept apart, for the pictures between.
pub(crate) const TWEEN_KEEPS_LAYERS: u32 = 2;

/// One of a pixel's samples: its own moment, its own place in the lens, in the sun and in the lamps.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct CameraSample {
    pub(crate) eye: [f32; 4],
    /// to the picture's middle, one metre along the view direction; a shifted lens moves it to the side
    pub(crate) to_picture_middle: [f32; 4],
    /// the picture's two sides in the plane one metre away
    pub(crate) picture_width_vector: [f32; 4],
    pub(crate) picture_height_vector: [f32; 4],
    /// x, y: where in the pixel it looks, in pixels from the middle; z: its number in the lamps' pattern; w: the first of
    /// the two numbers for a place on a rough mirror's lobe (both in 0..1)
    pub(crate) pixel_offset_lamp_and_lobe_numbers: [f32; 4],
    /// to its own point of the sun; w: the second number for a place on the lobe
    pub(crate) sun_direction_and_lobe_number: [f32; 4],
    /// x, y: on areas and spheres that give light; z: its moment, -1..1 within the shutter's time
    pub(crate) lamp_place_and_shutter_time: [f32; 4],
    /// in the lens, in world space; w: the distance in focus (0: a pinhole)
    pub(crate) lens_offset_and_focus_distance: [f32; 4],
    pub(crate) view_direction: [f32; 4],
    /// on the sun's rim, to test for a half shadow
    pub(crate) rim_direction: [f32; 4],
    /// in the sun, to measure a half shadow: those of 16 samples are 64
    pub(crate) penumbra_directions: [[f32; 4]; 4],
    /// for a wide half shadow: 64 for each 4 x 4 block of pixels, others in each of four blocks
    pub(crate) wide_penumbra_directions: [[f32; 4]; 16],
}

/// A lamp. The last word of each name is the fourth number.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default, PartialEq)]
pub(crate) struct LampRecord {
    /// the kind: 0 rectangle, 1 disk, 2 point, 3 spot
    pub(crate) center_and_kind: [f32; 4],
    /// half a side of an area; a stretched spot: the cone's ellipse. 1: it throws shadows
    pub(crate) side_u_and_shadow: [f32; 4],
    /// the other half side; the radius of a point or spot, in metres
    pub(crate) side_v_and_radius: [f32; 4],
    /// where it shines to. Spot: the cosine of half the cone; -3: an area that mirrors show; otherwise -2
    pub(crate) direction_and_cone: [f32; 4],
    /// radiance of an area, intensity of a point or spot; the width of a spot's soft edge, in cosines
    pub(crate) radiance_and_blend: [f32; 4],
    /// the slot of its stored light (-1: none, -2: it has no stored light), its area in m2, nothing, the distance where
    /// it ends (0: never)
    pub(crate) slot_area_and_cutoff: [f32; 4],
}

/// Which four of the samples the quick pass shades.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Default)]
pub(crate) struct QuickSamples {
    pub(crate) sample_indices: [u32; 4],
    /// their places on a glossy lobe
    pub(crate) lobe_points: [[f32; 4]; 4],
    /// the 16 directions of the sun's rim, in order
    pub(crate) rim_points: [[f32; 4]; 16],
}

/// So many lamps and materials that only get brighter and darker keep their light apart.
pub(crate) const LAMP_SLOT_LIMIT: usize = 12;
/// Room for so many places on small bright surfaces behind the lamps, and so many are used.
pub(crate) const BRIGHT_PLACE_CAPACITY: usize = 4096;
pub(crate) const MOST_USED_BRIGHT_PLACES: usize = 1024;
/// Room for so many cells in the table of their densities.
pub(crate) const DENSITY_TABLE_CAPACITY: usize = 1 << 20;
/// To so many of the places a seen point sends a ray where glowing things light the scene.
pub(crate) const RAYS_TO_EMITTERS: usize = 128;
/// The width of the pixel filter's window in Blender's filter_size, measured against finals of EEVEE: an edge was 1.565
/// pixels wide there and 1.571 here.
pub(crate) const FILTER_WINDOW_SCALE: f32 = 1.87;

// A run's flags: what the scene has
pub(crate) const F_HAZE: u32 = 1;
pub(crate) const F_AMBIENT: u32 = 2;
pub(crate) const F_SKY: u32 = 4;
pub(crate) const F_GLOSSY_SKY: u32 = 2048;
pub(crate) const F_SUN: u32 = 64;
pub(crate) const F_COLOR_TABLE: u32 = 8;
// ... how the kernels go about it
pub(crate) const F_EXR: u32 = 16; // the linear picture is written too
pub(crate) const F_STORED_LIGHT: u32 = 32;
pub(crate) const F_HITS_FROM_RASTER: u32 = 131072;
pub(crate) const F_SHADE_ONCE: u32 = 4194304; // only what differs is shaded in full
pub(crate) const F_ONE_SHADOW_WALK: u32 = 262144; // a shadow ray asks for panes in the same walk
pub(crate) const F_LIGHT_IS_CELL_MEAN: u32 = 67108864; // a big cell's light is its mean, not that at its middle
// ... and tests (what each one does: shaders/11_flags_scene.metal)
pub(crate) const F_SHOW_STORED_LIGHT: u32 = 128;
pub(crate) const F_ONLY_FIRST_HITS: u32 = 256;
pub(crate) const F_NO_SUN_SHADOWS: u32 = 512;
pub(crate) const F_NO_REFLECTIONS: u32 = 1024;
pub(crate) const F_SHOW_IDS: u32 = 8192;
pub(crate) const F_ONLY_TRAVERSAL: u32 = 16384;
pub(crate) const F_TRACE_SUN_AT_BOUNCES: u32 = 524288;
pub(crate) const F_NO_TIEBREAK: u32 = 1048576;
pub(crate) const F_SIXTEEN_SUNS: u32 = 2097152;
pub(crate) const F_ALL_SUNS: u32 = 8388608;
pub(crate) const F_ASK_ALL_LAMPS: u32 = 16777216;
pub(crate) const F_ALWAYS_CHECK_COINCIDENCE: u32 = 33554432;

// A material's flags
pub(crate) const MF_CULLS_BACK: i32 = 1;
pub(crate) const MF_ALPHA: i32 = 2;
pub(crate) const MF_ALPHA_FROM_BASE_COLOR: i32 = 4;
pub(crate) const MF_HAZE: i32 = 8;
pub(crate) const MF_SHADOW_ALPHA: i32 = 16;
pub(crate) const MF_GRAPH: i32 = 32; // the surface comes from the material's graph
pub(crate) const MF_LETS_VIEW_THROUGH: i32 = 64; // a graph's surface that may let the view through, like glass
pub(crate) const MF_TINTED: i32 = 128; // a Glass node: its colour is on the mirror image too
pub(crate) const MF_NO_MIRROR: i32 = 256; // a Refraction node
pub(crate) const MF_ABSORB: i32 = 512; // see `base_color`
