// `shade_simple` colours what a mirror image shows: the first thing that the mirrored ray meets, with the stored light,
// the sun and the sky, but without a second mirror image. `view_transform` turns finished light into the colour on the
// screen. Below them stand the records that the picture's kernels hand to each other for each pixel, and the soft lamp
// shadows of scenes with few lamps.

// What a surface sends back at a bounce, as if it were matt: the matt part and what it mirrors. (Without the second one
// dark materials lost a third of their bounce.)
inline float3 reflectance_at_bounce(thread const Scene& scene, Surface surface, float3 direction) {
    if (surface.lobe != LOBE_PRINCIPLED)
        return surface.base_color; // a Diffuse or Glossy closure: its colour (and weight)
    float f0_matt = (surface.ior - 1.0f) / (surface.ior + 1.0f);
    f0_matt *= f0_matt * 2.0f * surface.specular;
    float2 lobe_reflectance = reflectance_of_lobe(scene, abs(dot(surface.normal, direction)), surface.roughness);
    float3 f0 = mix(float3(f0_matt), surface.base_color, surface.metallic);
    return (1.0f - surface.transmission) *
        (surface.base_color * (1.0f - surface.metallic) * (1.0f - reflectance_with_f0(
            float3(f0_matt), lobe_reflectance
        ).x) +
         reflectance_with_f0(f0, lobe_reflectance));
}

// The light of the sun at a mirrored place, for a ray that is sent later: it is put here instead of being added.
struct LaterSunRay {
    float3 origin, light;
    bool is_asked;
};

float3 shade_simple(
    instance_acceleration_structure structure, thread const Scene& scene, texture2d<float> sky,
    texture2d<float> sky_for_light, float3 origin, float3 direction, float way_before, float3 to_sun,
    float2 lamp_random, float3 eye, float cone_spread, thread float* hit_distance = nullptr,
    thread LaterSunRay* later_sun = nullptr
#if defined(ZN_SOLID_GLASS) || defined(ZN_MIRRORS_SHOW_LAMPS)
    ,
    bool sees_lamps = false
#endif
) {
    // through thin glass (up to 8 faces: a pane's inner face mirrors what lies beyond its outer face)
    float3 through_glass = float3(1.0f);
    Hit hit;
    Surface surface;
    float nearest = 0.0f;
#if defined(ZN_SOLID_GLASS) || defined(ZN_MIRRORS_SHOW_LAMPS)
    float3 lamps_light = float3(0.0f);
#define WITH_LAMP_LIGHT(light_so_far) (lamps_light + (light_so_far))
#else
#define WITH_LAMP_LIGHT(light_so_far) (light_so_far)
#endif
    for (int face_index = 0;; ++face_index) {
        hit = trace_closest(
            structure, scene, origin, direction, nearest, INFINITY,
            MASK_INDIRECT_OPAQUE | ((lean_bits_of(*scene.frame) & 16u) ? MASK_MIRROR_CLEAR : MASK_INDIRECT_CLEAR), 0.5f
        );
        if (hit_distance) *hit_distance = hit.found ? hit.distance : 1e9f;
#ifdef ZN_MIRRORS_SHOW_LAMPS
        lamps_light += through_glass *
            light_of_seen_lamps(
                           scene, origin, direction, hit.found ? hit.distance : INFINITY, cone_spread, nearest,
                           sees_lamps
            );
#elif defined(ZN_SOLID_GLASS)
        if (sees_lamps)
            lamps_light += through_glass *
                light_of_seen_lamps(
                    scene, origin, direction, hit.found ? hit.distance : INFINITY, cone_spread, nearest
                );
#endif
        if (!hit.found)
            return WITH_LAMP_LIGHT(
                through_glass *
                ((flags_of(*scene.frame) & F_GLOSSY_SKY) ? sky_of_camera(scene, sky, direction)
                                                         : sky_of_other_rays(scene, sky_for_light, direction))
            );
        surface = surface_at(
            scene, hit, direction, way_before + hit.distance,
            RayView{(way_before + hit.distance) * scene.frame->pixel_angle + hit.distance * cone_spread,
                float4(eye, 1.0f)}
        );
#ifdef ZN_SOLID_GLASS
        if (surface.is_solid_glass && surface.transmission >= 0.5f) {
            // (one way on, the one that carries more, stands for both)
            through_glass *= light_after_way(surface, hit.is_front, hit.distance);
            if (face_index >= 11 || max3(through_glass.x, through_glass.y, through_glass.z) < 1e-3f)
                return WITH_LAMP_LIGHT(
                    through_glass *
                    ((flags_of(*scene.frame) & F_STORED_LIGHT)
                         ? stored_light_at(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front) / PI
                         : sky_of_other_rays(scene, sky_for_light, direction))
                );
            BentRays bent_rays = bend_ray(surface, hit.is_front, direction, float2(0.0f), true, uint2(0u));
            bool is_mirrored = max3(
                bent_rays.mirrored_share.x, bent_rays.mirrored_share.y, bent_rays.mirrored_share.z
            ) >
                max3(bent_rays.bent_share.x, bent_rays.bent_share.y, bent_rays.bent_share.z);
            float3 passed_share = is_mirrored ? bent_rays.mirrored_share : bent_rays.bent_share;
            through_glass *= (surface.material_flags & MF_NO_MIRROR) ? passed_share
                                                                     : passed_share /
                    max(is_mirrored
                            ? fresnel_dielectric(
                                  dot(surface.normal, direction), hit.is_front ? surface.ior : 1.0f / surface.ior
                              )
                            : 1.0f -
                                fresnel_dielectric(
                                    dot(surface.normal, direction), hit.is_front ? surface.ior : 1.0f / surface.ior
                                ),
                        0.4f);
            // (a rough mirror's 16 rays would show a lamp in the glass 16 times)
            float off_face = 1e-4f + 2e-6f * length(surface.place);
            way_before += hit.distance;
            sees_lamps = sees_lamps || cone_spread < 0.002f;
            cone_spread += bent_rays.half_width;
            direction = is_mirrored ? bent_rays.mirrored_direction : bent_rays.bent_direction;
            origin = is_mirrored ? surface.place + surface.face_normal * off_face
                                 : surface.place - surface.face_normal * off_face;
            nearest = 0.0f;
            continue;
        }
#endif
        if (surface.transmission < 0.5f || face_index >= 7) break;
        float mirrored_root = (surface.ior - 1.0f) / (surface.ior + 1.0f);
        mirrored_root *= mirrored_root;
        through_glass *= surface.transmission * (1.0f - mirrored_root) * surface.base_color;
        nearest = hit.distance * 1.00002f + 1e-5f;
    }
    // taken as solid (it covers more than half): undo its weight
    if (surface.is_from_graph)
        through_glass /= max(1.0f - max3(surface.behind.x, surface.behind.y, surface.behind.z), 0.5f);
    float3 matt_reflectance = surface.surface_weight * reflectance_at_bounce(scene, surface, direction) / PI;
    hit = face_with_light(structure, scene, hit, direction);
    float3 arriving_light = (flags_of(*scene.frame) & F_STORED_LIGHT)
        ? stored_light_at(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front)
        : scene.frame->ambient_light.rgb * PI;
    float ray_start_lift = 1e-4f + 2e-6f * length(surface.place);
    // the lamps' light in a mirror image comes from the stored light: one lookup, no shadow ray
    if (scene.frame->lamp_count > 0u) {
        if ((flags_of(*scene.frame) & F_STORED_LIGHT) && !(flags_of(*scene.frame) & F_ASK_ALL_LAMPS)) {
            PointsAround corners = points_around(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
            float3 valid_sum = float3(0.0f), any_sum = float3(0.0f);
            float valid_weight = 0.0f, any_weight = 0.0f;
            for (int corner_index = 0; corner_index < 3; ++corner_index) {
                float3 lamp_light = float3(scene.stored_sun[corners.points[corner_index]].rgb);
                float valid_share =
                    corners.weights[corner_index] * fmod(
                        float(scene.stored_light[corners.points[corner_index]].w), 2.0f
                    );
                valid_sum += valid_share * lamp_light;
                valid_weight += valid_share;
                any_sum += corners.weights[corner_index] * lamp_light;
                any_weight += corners.weights[corner_index];
            }
            arriving_light += valid_weight > 1e-7f ? valid_sum / valid_weight : any_sum / max(any_weight, 1e-7f);
#ifdef ZN_DIRECT_LAMPS
            // (a lamp that throws no light on is not in the stored light: it is asked itself, or what a mirror shows
            // would lack it)
            for (uint lamp_index = 0; lamp_index < scene.frame->lamp_count; ++lamp_index)
                if (scene.lamps[lamp_index].slot_area_and_cutoff.x < -1.5f) {
                    float3 to_lamp;
                    float has_highlight;
                    arriving_light += light_of_lamp(
                        structure, scene, scene.lamps[lamp_index], surface.place, surface.normal, surface.face_normal,
                        ray_start_lift, lamp_random, to_lamp, has_highlight
                    );
                }
#endif
        } else
            for (uint lamp_index = 0; lamp_index < scene.frame->lamp_count; ++lamp_index)
                if (scene.lamps[lamp_index].slot_area_and_cutoff.z < 0.5f) {
                    float3 to_lamp;
                    float has_highlight;
                    arriving_light += light_of_lamp(
                        structure, scene, scene.lamps[lamp_index], surface.place, surface.normal, surface.face_normal,
                        ray_start_lift, lamp_random, to_lamp, has_highlight
                    );
                }
    }
    float3 light = surface.emission + matt_reflectance * arriving_light;
    if (flags_of(*scene.frame) & F_SUN) {
        float cos_sun = dot(surface.normal, to_sun);
        if (cos_sun > 0.0f && dot(surface.face_normal, to_sun) > 0.0f) {
            float3 sunlight = matt_reflectance * scene.frame->sun_irradiance.rgb * cos_sun,
                   ray_start = surface.place + surface.face_normal * ray_start_lift;
            if (later_sun) {
                later_sun->origin = ray_start;
                later_sun->light = through_glass * sunlight;
                later_sun->is_asked = true;
            } else
                light += sunlight *
                    transmittance(structure, scene, ray_start, to_sun, INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR);
        }
    }
    return WITH_LAMP_LIGHT(through_glass * light);
#undef WITH_LAMP_LIGHT
}

// ZN_NO_ROUGH_MIRRORS: no surface of the scene can be a rough mirror (src/rough_mirrors.rs). What is done for them
// falls away.
#ifdef ZN_NO_ROUGH_MIRRORS
#define HAS_ROUGH_MIRRORS false
#else
#define HAS_ROUGH_MIRRORS true
#endif
#ifndef LEAST_ALPHA_FOR_MORE_RAYS
#define LEAST_ALPHA_FOR_MORE_RAYS 0.004f // a mirror lobe wide enough for more rays (roughness 0.063)
#endif
#ifndef MIRROR_RAYS_OF_ROUGH
#define MIRROR_RAYS_OF_ROUGH 32u // so many (or 64) where the neighbours do not help
#endif
inline float3 view_transform(constant FrameRecord& frame, texture3d<float> color_table, float3 light) {
    float3 color = max(light, 0.0f);
    float3 table_place;
    if (frame.color_shaper.x == 1.0f)
        table_place = (log2(max(color, 1e-10f) / frame.color_shaper.w) - frame.color_shaper.y) /
            (frame.color_shaper.z - frame.color_shaper.y);
    else if (frame.color_shaper.x == 0.0f)
        table_place = (color - frame.color_shaper.y) / (frame.color_shaper.z - frame.color_shaper.y);
    else {
        color = saturate(color);
        table_place = select(1.055f * pow(color, 1.0f / 2.4f) - 0.055f, 12.92f * color, color <= 0.0031308f);
    }
    table_place = saturate(table_place);
    float3 display_color = table_place;
    if (flags_of(frame) & F_COLOR_TABLE)
        display_color =
            color_table
                .sample(
                    clamping_sampler, (table_place * (frame.color_table_size - 1.0f) + 0.5f) / frame.color_table_size
                )
                .rgb;
    return saturate(display_color);
}

Hit hit_from_raster(thread const Scene& scene, uint2 object_and_triangle, float3 origin, float3 direction);
Hit hit_and_face_from_raster(
    thread const Scene& scene, uint2 object_and_triangle, float3 origin, float3 direction, thread float3& face_normal
);
#define F_HITS_FROM_RASTER 131072u // what each sample shows first comes from the raster (texture 3)

#ifdef ZN_SOFT_LAMP_COUNT // (its number: the scene's lamps)
#define SOFT_LAMP_COUNT uint(ZN_SOFT_LAMP_COUNT)

// Where a lamp is seen in part, 64 points of it are asked, four for each sample, instead of 16: those give a large
// lamp's shadow 16 steps. The same 64 in every pixel and picture (an R2 sequence), so what is left of the steps stays
// where it is on the wall and nothing crawls.
inline float2 soft_lamp_point(uint point_of_lamp) {
    return fract((float(point_of_lamp) + 0.5f) * float2(0.7548776662f, 0.5698402910f));
}

inline float3 light_of_soft_lamp(
    uint sample_index, float3 origin, LampRecord lamp, instance_acceleration_structure structure,
    thread const Scene& scene
) {
    float3 sum = 0.0f, target;
    for (uint quarter_index = 0; quarter_index < 4u; ++quarter_index) {
        aim_at_lamp(lamp, origin, soft_lamp_point(sample_index + 16u * quarter_index), target);
        float3 to_target = target - origin;
        float distance = length(to_target);
        sum += distance > 1e-6f
            ? transmittance(
                  structure, scene, origin, to_target / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE,
                  MASK_SHADOW_CLEAR
              )
            : float3(1.0f);
    }
    return 0.25f * sum;
}
#endif
// The lamps as seen from one surface of a pixel, in the samples so far. `lit`: the same light came through every time
// (all, or what a pane lets through); `dark`: blocked every time.
struct LampsOfSurface {
    uint instance_index;
    float3 place, normal;
    uint lit, dark, sample_count;
    half3 passed[16];
};

inline bool is_same_light(float3 a, float3 b) {
    float3 difference = abs(a - b);
    return max3(difference.x, difference.y, difference.z) <= 0.01f;
}

inline bool is_same_plane(float3 place, float3 normal, float3 other_place, float3 other_normal) {
    return dot(normal, other_normal) > 0.98f &&
        abs(dot(place - other_place, other_normal)) <= 0.1f * length(place - other_place) + 1e-4f;
}

// One pixel, every sample shaded in full, and the lamps whose light a pixel keeps apart from the rest, as it may yet
// change by their shadows.
#define KEPT_LAMP_COUNT 6u

// How the quick pass hands a pixel on. `rest`: everything but the sun and the kept lamps. `sunlight`: the sun's light
// without its shadow (for what lies behind glass: the colour on the screen). `lamps`: up to six lamps' light without
// its shadow; .w: what is known of the shadow. `lamp_indices`: 5 bits each, 31: none. `rays`: what `quick_shade` knows
// of their rays, 5 bits each. `sun_count`: 1 + how many of the four samples see the sun, 0: not known.
struct QuickPixel {
    float4 rest, sunlight;
    half4 lamps[KEPT_LAMP_COUNT];
    uint lamp_indices, rays, sun_count, unused;
};

// Four samples only, and how they agree. `known_lit_lamp_bits`, `known_dark_lamp_bits`: lamps known to be seen, or not
// to count, at the first hit. `is_single`: one sample, whose sun light is left to the caller.
struct FourSamples {
    thread const uint* sample_indices;
    float3 sum, lowest, highest;
    uint surface_hash;
    bool is_even;
    bool is_single, has_sun;
    float3 sun_light, sun_start, normal;
    uint instance_index, known_lit_lamp_bits, known_dark_lamp_bits;
};

inline uint number_of_set_bit(uint bits, uint number) {
    for (; number > 0u; --number)
        bits &= bits - 1u;
    return ctz(bits);
}
