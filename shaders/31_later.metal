// Works off the rays that were put off. `late_mirror` shades the mirror images, `mirror_sun` sends the sun rays of what
// they show, `late_ask` finds out which lamps really need a shadow ray, `late_trace` sends them. In and out: the lists
// of file 21. Runs after `lean_shade1`, `lean_shade2` and `layers_shade`, once for each.

#if ZN_PART != 2
#define MIRROR_SUN_COUNTS(round) (64u + 4u * (round)) // (where their numbers stand in `later_counts`)

// A mirror image each.
kernel void late_mirror(uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, LATER_ARGUMENTS) {
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    if (entry_index >= count_later(lists_for_later, LIST_MIRRORS)) return;
    MAKE_SCENE;
    LaterMirror later_mirror = lists_for_later.mirrors[entry_index];
    constant CameraSample& sample = camera_samples[later_mirror.sample_and_faces & 0xffu];
    float hit_distance;
    float3 to_second_face = float3(later_mirror.to_second_face);
    LaterSunRay sun_rays[2];
    sun_rays[0].is_asked = sun_rays[1].is_asked = false;
    float3 light = shade_simple(
        structure, scene, sky, sky_for_light, later_mirror.origin, later_mirror.direction, later_mirror.way_before,
        sample.sun_direction_and_lobe_number.xyz, sample.lamp_place_and_shutter_time.xy, sample.eye.xyz,
        later_mirror.spread, &hit_distance, sun_rays
#ifdef ZN_SOLID_GLASS
        ,
        (later_mirror.sample_and_faces & SEES_LAMPS_FROM_GLASS) != 0
#endif
    );
    lists_for_later.mirrors[entry_index].origin = light;
    bool has_second_face = (later_mirror.sample_and_faces & 0x100u) && length(to_second_face) >= 0.001f * hit_distance;
    if (has_second_face)
        light = shade_simple(
            structure, scene, sky, sky_for_light, float3(later_mirror.origin) + to_second_face, later_mirror.direction,
            later_mirror.way_before, sample.sun_direction_and_lobe_number.xyz, sample.lamp_place_and_shutter_time.xy,
            sample.eye.xyz,
            later_mirror.spread,
            &hit_distance, sun_rays + 1
        );
    lists_for_later.mirrors[entry_index].direction = light;
    uint ray_count = uint(sun_rays[0].is_asked) + uint(sun_rays[1].is_asked),
         free_entry = take_entries(
             later_counts + MIRROR_SUN_COUNTS(round), ray_count, lists_for_later.list_capacities[LIST_MIRRORS]
         );
    if (free_entry == 0xffffffffu) return;
    for (uint face_index = 0; face_index < 2u; ++face_index)
        if (sun_rays[face_index].is_asked) {
            device LaterSun& later_sun = lists_for_later.suns[free_entry++];
            later_sun.origin = sun_rays[face_index].origin;
            later_sun.mirror_and_faces = entry_index * 4u + (has_second_face ? 1u + face_index : 3u);
            later_sun.light = half3(min(sun_rays[face_index].light, 6e4f));
            later_sun.sample_index = later_mirror.sample_and_faces & 0xffu;
        }
}

// The sun's shadow in a mirror image, a ray each. (In `late_mirror` itself these rays took up to half of its time.)
kernel void mirror_sun(uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, LATER_ARGUMENTS) {
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    if (entry_index >= min(atomic_load_explicit(&later_counts[MIRROR_SUN_COUNTS(round) + 3u], memory_order_relaxed),
                     lists_for_later.list_capacities[LIST_MIRRORS]))
        return;
    MAKE_SCENE;
    LaterSun later_sun = lists_for_later.suns[entry_index];
    float3 light = float3(later_sun.light) *
        transmittance(structure, scene, later_sun.origin,
            camera_samples[later_sun.sample_index].sun_direction_and_lobe_number.xyz,
            INFINITY,
                      MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR);
    device LaterMirror& later_mirror = lists_for_later.mirrors[later_sun.mirror_and_faces >> 2];
    if (later_sun.mirror_and_faces & 1u) later_mirror.origin = float3(later_mirror.origin) + light;
    if (later_sun.mirror_and_faces & 2u) later_mirror.direction = float3(later_mirror.direction) + light;
}

// A surface each: lamp by lamp, all threads the same one, as neighbours mostly ask the same lamps.
kernel void late_ask(
    uint entry_index [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device const LampRecord* lamps [[buffer(22)]], LATER_ARGUMENTS
) {
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    if (entry_index >= count_later(lists_for_later, LIST_SURFACES)) return;
    LaterSurface surface = lists_for_later.surfaces[entry_index];
    float3 place = surface.place, normal = surface.normal, matt_weight = surface.matt_weight, known_light = 0.0f,
           asked_light = 0.0f;
    float faint_sum = 0.0f;
    uint last_ray = 0xffffffffu;
    for (uint lamp_index = 0; lamp_index < 32u; ++lamp_index) {
        if (!((surface.asked_lamps >> lamp_index) & 1u)) continue;
        float3 light = surface.sunlight;
        if (lamp_index < 31u) {
            LampRecord lamp = lamps[lamp_index];
            if (lamp.slot_area_and_cutoff.z > 0.5f) continue;
            float3 unshadowed_light = light_of_area(place, normal, lamp, surface.other_light);
            float light_level = max3(unshadowed_light.x, unshadowed_light.y, unshadowed_light.z);
            light = matt_weight * unshadowed_light;
            if (light_level <= 0.0f) continue;
            if (lamp.side_u_and_shadow.w < 0.5f || ((surface.seen_lamps >> lamp_index) & 1u)) {
                known_light += light;
                continue;
            }
            // (a lamp under 1/500 of what is there needs no ray; all such together at most 1/100: half of it)
            if (light_level < 0.002f * surface.other_light && faint_sum + light_level < 0.01f * surface.other_light) {
                faint_sum += light_level;
                known_light += 0.5f * light;
                continue;
            }
            asked_light += light;
        }
        uint ray_index = take_later(lists_for_later, LIST_RAYS);
        if (ray_index == 0xffffffffu) continue;
        device LaterRay& later_ray = lists_for_later.rays[ray_index];
        later_ray.surface = entry_index;
        later_ray.light = half3(min(light, 6e4f));
        later_ray.lamp_index = ushort(lamp_index);
        later_ray.next = last_ray;
        last_ray = ray_index;
    }
    lists_for_later.surfaces[entry_index].normal = known_light;
    lists_for_later.surfaces[entry_index].matt_weight = asked_light;
    lists_for_later.surfaces[entry_index].seen_lamps = last_ray;
}

// A shadow ray each.
kernel void late_trace(uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, LATER_ARGUMENTS) {
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    if (entry_index >= count_later(lists_for_later, LIST_RAYS)) return;
    MAKE_SCENE;
    uint lamp_index = lists_for_later.rays[entry_index].lamp_index;
    device const LaterSurface& surface = lists_for_later.surfaces[lists_for_later.rays[entry_index].surface];
    constant CameraSample& sample = camera_samples[(surface.owner >> 4) & 15u];
    float3 place = surface.place, ray_start = place + float3(surface.face_normal) * (1e-4f + 2e-6f * length(place)),
           ray_direction = (surface.owner >> 2) & 1u ? sample.wide_penumbra_directions[surface.owner >> 8].xyz
                                                     : sample.sun_direction_and_lobe_number.xyz;
    float distance = INFINITY;
    if (lamp_index < 31u) {
        aim_at_lamp(lamps[lamp_index], place, sample.lamp_place_and_shutter_time.xy, ray_direction);
        ray_direction -= ray_start;
        distance = max(length(ray_direction), 1e-6f);
        ray_direction /= distance;
        distance *= 0.9999f;
    }
    float3 passed_light =
        transmittance(structure, scene, ray_start, ray_direction, distance, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR);
    lists_for_later.rays[entry_index].light = half3(float3(lists_for_later.rays[entry_index].light) * passed_light);
}

inline bool is_finite_light(float3 light) {
    return all((as_type<uint3>(light) & 0x7f800000u) != 0x7f800000u);
}
#endif
