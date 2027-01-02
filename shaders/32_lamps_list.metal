// Shadow edges of lamps and of the sun on even surfaces, with the rays in a list: `lamps_ask` writes down the rays that
// a pixel still misses, `lamps_trace` sends them, `lamps_sum` adds up and writes the pixel, or asks for a second round
// where the sun's edge is soft. In: the pixels that `quick_decide` (22) put on its lamp list.

#if ZN_PART != 2
// A pixel of the lamps' list: what is known of it, then its rays. A half shadow of the sun narrower than 5 x 5 pixels
// gets 16 rays to the sun and, where they differ, 64 in a second round. `light`: all but what the missing rays bring.
// `first_ray`: where its rays begin; first `lamp_rays` of them go to lamps (0xffffffff: the pixel is written), then
// `sun_rays` to the sun.
struct LampListPixel {
    packed_float3 light;
    uint pixel_index, first_ray, lamp_ray_count, sun_ray_count, unused;
};

// `target`: the lamp (31: the sun), sample << 5, part of the sun << 9 (4: the 16 rays' own). `light`: a lamp's light,
// then what came through of it.
struct LampListRay {
    uint pixel_index, target;
    half4 light;
};

// The two rounds' numbers in `later_counts`; the room is later_counts[5]. The rays lie behind the pixels' records,
// which `list_sizes_out` counts as its list 2.
#define LAMP_RAY_COUNTS(round) (56u + 4u * (round))

kernel void lamps_ask(
    uint entry_index [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    texture3d<float> color_table [[texture(2)]], device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]], device const QuickPixel* quick_pixels [[buffer(17)]],
    device const uint4* pixel_states [[buffer(18)]], device const uint2* pixel_lists [[buffer(19)]],
    device atomic_uint* later_counts [[buffer(20)]], device uchar* later_memory [[buffer(21)]],
    device const uint4* lamp_rays [[buffer(24)]], device const uint* list_sizes [[buffer(27)]],
    device uint2* lists_out [[buffer(28)]], device atomic_uint* list_sizes_out [[buffer(29)]]
) {
    if (entry_index >= list_sizes[7]) return;
    device LampListPixel* pixels = reinterpret_cast<device LampListPixel*>(later_memory);
    device LampListRay* rays = reinterpret_cast<device LampListRay*>(pixels + frame.width * frame.height);
    uint2 list_entry = pixel_lists[frame.width * frame.height + entry_index];
    uint pixel_index = list_entry.x & 0x7fffffffu;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    QuickPixel quick_pixel = quick_pixels[pixel_index];
    uint kept_lamp_bits = 0u, missing_ray_bits[KEPT_LAMP_COUNT] = {}, lamp_ray_count = 0u, sun_ray_count = 0u;
    float3 light = quick_pixel.rest.rgb;
    for (uint kept_index = 0; kept_index < KEPT_LAMP_COUNT; ++kept_index) {
        uint lamp_index = (quick_pixel.lamp_indices >> (5u * kept_index)) & 31u;
        if (lamp_index != 31u) kept_lamp_bits |= 1u << lamp_index;
    }
    // (it must be shaded again: `quick_lamps`)
    if (list_entry.y & ~kept_lamp_bits) {
        lists_out[frame.width * frame.height + append_to_list(list_sizes_out, 1u)] = list_entry;
        return;
    }
    for (uint kept_index = 0; kept_index < KEPT_LAMP_COUNT; ++kept_index) {
        uint lamp_index = (quick_pixel.lamp_indices >> (5u * kept_index)) & 31u;
        if (lamp_index == 31u) continue;
        float3 passed_light = float3(quick_pixel.lamps[kept_index].w);
        if ((list_entry.y >> lamp_index) & 1u) {
            missing_ray_bits[kept_index] = ~rays_of_neighbours(
                pixel, lamp_index, frame, lamp_rays, pixel_states, passed_light
            ) & 0xffffu;
#ifdef ZN_SOFT_LAMP_COUNT
            // (four entries of four samples with four rays each)
            if (!is_all_or_nothing(~missing_ray_bits[kept_index] & 0xffffu, passed_light)) {
                missing_ray_bits[kept_index] = 0xfu;
                passed_light = 0.0f;
            }
#endif
            passed_light /= 16.0f;
            lamp_ray_count += popcount(missing_ray_bits[kept_index]);
        }
        light += float3(quick_pixel.lamps[kept_index].rgb) * passed_light;
    }
    float sun_share = SUN_STATE_OF(pixel_states[pixel_index].x) == 1u ? 1.0f : 0.0f;
    if ((list_entry.x & 0x80000000u) && !wide_sun(pixel, frame, quick_pixels, pixel_states, sun_share)) {
        sun_ray_count = 16u;
        sun_share = 0.0f;
    }
    light += quick_pixel.sunlight.rgb * sun_share;
    if (lamp_ray_count + sun_ray_count == 0u) {
        write_pixel(pixel_index, light, frame, color_table, picture, linear_picture);
        return;
    }
    uint next_ray = take_entries(
        later_counts + LAMP_RAY_COUNTS(0u), lamp_ray_count + sun_ray_count,
        atomic_load_explicit(&later_counts[5], memory_order_relaxed)
    );
    device LampListPixel& list_record = pixels[append_to_list(list_sizes_out, 2u)];
    list_record.light = light;
    list_record.pixel_index = pixel_index;
    list_record.first_ray = next_ray;
    list_record.lamp_ray_count = lamp_ray_count;
    list_record.sun_ray_count = sun_ray_count;
    if (next_ray == 0xffffffffu) return;
    for (uint kept_index = 0; kept_index < KEPT_LAMP_COUNT; ++kept_index)
        for (uint rays_left = missing_ray_bits[kept_index]; rays_left; rays_left &= rays_left - 1u) {
            device LampListRay& ray = rays[next_ray++];
            ray.pixel_index = pixel_index;
            ray.target = ((quick_pixel.lamp_indices >> (5u * kept_index)) & 31u) | ctz(rays_left) << 5;
#ifdef ZN_SOFT_LAMP_COUNT
            ray.light = half4(quick_pixel.lamps[kept_index].rgb / 4.0h, 1.0h);
#else
            ray.light = half4(quick_pixel.lamps[kept_index].rgb / 16.0h, 1.0h);
#endif
        }
    for (uint sample_index = 0; sample_index < sun_ray_count; ++sample_index) {
        device LampListRay& ray = rays[next_ray++];
        ray.pixel_index = pixel_index;
        ray.target = 31u | sample_index << 5 | 4u << 9;
        ray.light = 1.0h;
    }
}

kernel void lamps_trace(uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, LATER_ARGUMENTS) {
    uint first_of_round =
             round ? atomic_load_explicit(&later_counts[LAMP_RAY_COUNTS(0u) + 3u], memory_order_relaxed) : 0u,
         count = atomic_load_explicit(&later_counts[LAMP_RAY_COUNTS(round) + 3u], memory_order_relaxed);
    if (entry_index >= count ||
        first_of_round + entry_index >= atomic_load_explicit(&later_counts[5], memory_order_relaxed))
        return;
    MAKE_SCENE;
    device LampListRay& entry_record = reinterpret_cast<device LampListRay*>(
        later_memory + frame.width * frame.height * sizeof(LampListPixel)
    )[first_of_round + entry_index];
    uint target = entry_record.target, lamp_index = target & 31u, sample_index = (target >> 5) & 15u,
         sun_part = target >> 9;
    uint2 pixel = uint2(entry_record.pixel_index % frame.width, entry_record.pixel_index / frame.width);
    constant CameraSample& sample = camera_samples[sample_index];
#ifdef ZN_SOFT_LAMP_COUNT
    if (lamp_index < 31u) {
        float3 passed = 0.0f;
        for (uint sample_of_four = sample_index; sample_of_four < 16u; sample_of_four += 4u) {
            float3 direction = camera_ray(frame, camera_samples[sample_of_four], pixel), face_normal;
            Hit hit = hit_and_face_from_raster(
                scene, raster.read(pixel, sample_of_four).xy, camera_samples[sample_of_four].eye.xyz, direction,
                face_normal
            );
            passed += light_of_soft_lamp(
                sample_of_four,
                start_of_soft_ray(camera_samples[sample_of_four].eye.xyz + direction * hit.distance, face_normal),
                lamps[lamp_index], structure, scene
            );
        }
        entry_record.light.rgb = half3(float3(entry_record.light.rgb) * passed * 0.25f);
        return;
    }
#endif
    float3 direction = camera_ray(frame, sample, pixel), face_normal;
    Hit hit =
        hit_and_face_from_raster(scene, raster.read(pixel, sample_index).xy, sample.eye.xyz, direction, face_normal);
    float3 place = sample.eye.xyz + direction * hit.distance,
           ray_start = place + face_normal * (1e-4f + 2e-6f * length(place)),
           ray_direction = sun_part < 4u ? sample.penumbra_directions[sun_part & 3u].xyz : sample.rim_direction.xyz;
    float distance = INFINITY;
    if (lamp_index < 31u) {
        aim_at_lamp(lamps[lamp_index], place, sample.lamp_place_and_shutter_time.xy, ray_direction);
        ray_direction -= ray_start;
        distance = max(length(ray_direction), 1e-6f);
        ray_direction /= distance;
        distance *= 0.9999f;
    }
    entry_record.light.rgb = half3(
        float3(entry_record.light.rgb) *
        transmittance(structure, scene, ray_start, ray_direction, distance, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR)
    );
}

kernel void lamps_sum(
    uint entry_index [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    texture3d<float> color_table [[texture(2)]], device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]], device const QuickPixel* quick_pixels [[buffer(17)]],
    constant uint& round [[buffer(18)]], device atomic_uint* later_counts [[buffer(20)]],
    device uchar* later_memory [[buffer(21)]], device const uint* list_sizes_out [[buffer(29)]]
) {
    if (entry_index >= list_sizes_out[11]) return;
    device LampListPixel* pixels = reinterpret_cast<device LampListPixel*>(later_memory);
    device LampListRay* rays = reinterpret_cast<device LampListRay*>(pixels + frame.width * frame.height);
    LampListPixel list_record = pixels[entry_index];
    uint pixel_index = list_record.pixel_index, more_rays = 0u;
    float3 light = list_record.light;
    if (list_record.lamp_ray_count == 0xffffffffu || list_record.first_ray == 0xffffffffu) return;
    for (uint ray = 0; ray < list_record.lamp_ray_count; ++ray)
        light += float3(rays[list_record.first_ray + ray].light.rgb);
    if (list_record.sun_ray_count) {
        float3 lowest = 1e9f, highest = -1e9f, passed_sum = 0.0f;
        for (uint ray = 0; ray < list_record.sun_ray_count; ++ray) {
            float3 passed = float3(rays[list_record.first_ray + list_record.lamp_ray_count + ray].light.rgb);
            lowest = min(lowest, passed);
            highest = max(highest, passed);
            passed_sum += passed;
        }
        if (round == 0u && any(highest - lowest > 0.02f))
            more_rays = 64u;
        else
            light += quick_pixels[pixel_index].sunlight.rgb * passed_sum / float(list_record.sun_ray_count);
    }
    if (round == 0u) {
        uint first_of_round = atomic_load_explicit(&later_counts[LAMP_RAY_COUNTS(0u) + 3u], memory_order_relaxed),
             room = atomic_load_explicit(&later_counts[5], memory_order_relaxed);
        uint first_new_ray = take_entries(
            later_counts + LAMP_RAY_COUNTS(1u), more_rays, room - min(room, first_of_round)
        );
        if (more_rays) { // (written in the next round)
            pixels[entry_index].light = light;
            pixels[entry_index].lamp_ray_count = 0u;
            pixels[entry_index].sun_ray_count = 64u;
            pixels[entry_index].first_ray =
                first_new_ray == 0xffffffffu ? first_new_ray : first_of_round + first_new_ray;
            if (first_new_ray != 0xffffffffu)
                for (uint ray = 0; ray < 64u; ++ray) {
                    device LampListRay& entry_record = rays[first_of_round + first_new_ray + ray];
                    entry_record.pixel_index = pixel_index;
                    entry_record.target = 31u | (ray >> 2) << 5 | (ray & 3u) << 9;
                    entry_record.light = 1.0h;
                }
            return;
        }
        pixels[entry_index].lamp_ray_count = 0xffffffffu;
    }
    write_pixel(pixel_index, light, frame, color_table, picture, linear_picture);
}
#endif
