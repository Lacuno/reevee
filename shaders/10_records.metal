// The kernels begin here. The numbered files are one text for the compiler, in the order of their numbers; README.md in
// this folder tells the way of a picture through them. This one holds the records that the Rust side fills in
// (src/types.rs explains every field; the same bytes in the same order). Nothing runs here. Places are in Blender's
// world: metres, Z up.

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

// The scene's material graphs: the program puts nodes.metal and the code made of them (src/graph) in front of this text
// and defines ZN_GRAPHS. The library made at build time has neither and renders scenes without graphs only.
#ifndef ZN_GRAPHS
struct ZnPoint {
    float3 place_in_object, place, normal, face_normal, to_viewer;
    float view_distance, footprint, footprint_in_object, is_back;
    bool uses_bumps;
    float3x3 to_object;
    float4 attributes[4];
};

struct ZnSurface {
    float3 base_color;
    float principled_weight, metallic, roughness, ior, specular, transmission;
    float3 normal, diffuse, glossy;
    float glossy_roughness;
    float3 emission, behind, plain_normal;
};

static ZnSurface zn_material(uint, thread const ZnPoint& point, constant float4*) {
    ZnSurface surface;
    surface.base_color = 0;
    surface.principled_weight = 0;
    surface.metallic = 0;
    surface.roughness = 1;
    surface.ior = 1.5f;
    surface.specular = 0;
    surface.transmission = 0;
    surface.normal = point.normal;
    surface.diffuse = 0;
    surface.glossy = 0;
    surface.glossy_roughness = 1;
    surface.emission = 0;
    surface.behind = 0;
    surface.plain_normal = point.normal;
    return surface;
}

static float3 zn_behind(uint, thread const ZnPoint&, constant float4*) {
    return float3(0.0f);
}
#endif

struct MeshRecord {
    uint first_vertex, first_index, first_triangle, triangle_count, vertex_count, has_points_at_vertices, is_two_sided,
        point_count_of_one_side;
};

struct InstanceRecord {
    float4 to_world_0, to_world_1, to_world_2;
    float4 normals_to_world_0, normals_to_world_1, normals_to_world_2;
    uint mesh_index, first_material, material_count_and_hit_bits, first_point;
};

struct MaterialRecord {
    float4 base_color;
    float4 emission;
    float metallic, roughness, ior, transmission;
    float specular;
    int reflectance_slot;
    int emission_slot;
    float unused;
    float alpha, normal_strength, shadow_alpha, surface_weight;
    int base_color_texture, metallic_texture, roughness_texture, normal_texture;
    int alpha_texture, emission_texture, alpha_mode, flags;
    uint graph_function, first_parameter, graph_lobe, also_unused;
    int4 graph_attributes;
};
#ifndef ZN_IMAGES
struct TexArg {
    texture2d<float> t;
};
#endif
// What the intersection functions need, filled in for every pass by src/gpu/encode.rs: the addresses of the bound
// buffers by slot, and a table for each function. These functions look at every triangle along a stretch of a ray. An
// intersection query can do that too, but a kernel that contains one is slower in all its rays, also in those that
// never use it (measured: 21 % of a picture).
typedef intersection_function_table<triangle_data, instancing> HitFunctions;

struct HitFunctionTables {
    ulong address_of_slot[32];
    HitFunctions coincident, panes, skins, lifts, solids, through, via;
};

struct FrameRecord {
    uint width, height, sample_count, flags;
    float4 sun_irradiance;
    float4 sun_direction;
    float4 ambient_light;
    float4 haze_color;
    float4 color_shaper;
    float4 changed_box_low, changed_box_high;
    float haze_distance, sky_strength, pixel_angle, color_table_size;
    float sun_radius_tangent, clip_start, roughest_mirror, nearness_limit;
    uint texture_count, point_count, ray_count, light_pass_index;
    uint lamp_count, lamp_slot_count, first_sample, tolerance_or_is_listed;
    uint attribute_count, coincident_cells_start, coincident_bits_start;
    // pictures: TWEEN_*, 0 without --tween; light passes: --later-rays, the factor of the later bounces' rays, or 0
    uint tween_mode_or_later_rays;
    uint unused0, unused1, unused2, lean_bits;
    uint ray_halvings_of_unseen, last_pass, point_splitting, bright_place_start_and_count;
    HitFunctionTables intersection_arguments;
};

struct CameraSample {
    float4 eye, to_picture_middle, picture_width_vector, picture_height_vector, pixel_offset_lamp_and_lobe_numbers,
    sun_direction_and_lobe_number, lamp_place_and_shutter_time, lens_offset_and_focus_distance,
        view_direction, rim_direction, penumbra_directions[4], wide_penumbra_directions[16];
};

// The last word of each name is the fourth number.
struct LampRecord {
    float4 center_and_kind, side_u_and_shadow, side_v_and_radius, direction_and_cone, radiance_and_blend,
        slot_area_and_cutoff;
};
#ifdef ZN_ONLY_RECTANGLE_LAMPS // (all lamps of the scene are rectangles)
inline float kind_of_lamp(LampRecord) {
    return 0.0f;
}
#else
inline float kind_of_lamp(LampRecord lamp) {
    return lamp.center_and_kind.w;
}
#endif
