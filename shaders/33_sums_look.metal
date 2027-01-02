// Puts the parts of edge and glass pixels together. `lean_sum` and `layers_sum` add the lists' light to the samples;
// `lean_look` weighs each surface with its share of the pixel, writes the pixel, or asks for more samples where they
// differ too much; `lean_join` does the same after that second round. Out: finished pixels.

#if ZN_PART != 2
// A sample of `lean_shade1` or `lean_shade2` with all that was put off.
kernel void lean_sum(
    uint entry_index [[thread_position_in_grid]], device const uint* shade_counts [[buffer(24)]],
    device const uint* shade_entries [[buffer(29)]], device half4* sample_colors [[buffer(27)]], LATER_ARGUMENTS
) {
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    if (entry_index >= min(shade_counts[round * 4u + 3u], lists_for_later.head_count)) return;
    uint2 last_surface_and_use = lists_for_later.sample_heads[entry_index];
    if (all(last_surface_and_use == 0xffffffffu)) return;
    uint entry_index_and_sample = shade_entries[(round ? shade_counts[3] : 0u) + entry_index];
    float3 light = float3(sample_colors[entry_index_and_sample].rgb), mirror_light = 0.0f;
    for (uint use_index = last_surface_and_use.y; use_index != 0xffffffffu; use_index =
        lists_for_later.mirror_uses[use_index].next) {
        device const LaterMirror& later_mirror =
            lists_for_later.mirrors[lists_for_later.mirror_uses[use_index].mirror_and_face >> 1];
        float3 mirrored = float3(lists_for_later.mirror_uses[use_index].weight) *
            ((lists_for_later.mirror_uses[use_index].mirror_and_face & 1u)
                ? float3(later_mirror.direction) : float3(later_mirror.origin));
        light += mirrored;
        mirror_light += mirrored;
    }
    float mirror_level = dot(mirror_light, float3(1.0f / 3.0f));
    for (uint surface = last_surface_and_use.x; surface != 0xffffffffu; surface =
        lists_for_later.surfaces[surface].next) {
        light += float3(lists_for_later.surfaces[surface].normal);
        for (uint ray = lists_for_later.surfaces[surface].seen_lamps; ray != 0xffffffffu; ray =
            lists_for_later.rays[ray].next)
            light += float3(lists_for_later.rays[ray].light);
    }
    if (is_finite_light(light))
        sample_colors[entry_index_and_sample] = half4(
            half3(min(light, 6e4f)), half(is_finite_light(mirror_level) ? clamp(mirror_level, 0.0f, 6e4f) : 0.0f)
        );
}

// `quick_layers` with its rays left for later: two threads a pixel, two samples each. `sample_results`: 16 bytes a
// sample, its light and the hash of the surfaces it met.
kernel void layers_shade(
    uint half_pixel [[thread_position_in_grid]], SCENE_ARGUMENTS, LATER_ARGUMENTS,
    device const uint* list_sizes [[buffer(27)]], device const uint2* pixel_lists [[buffer(19)]],
    device uint4* sample_results [[buffer(18)]], constant QuickSamples& quick_samples [[buffer(29)]]
) {
    if (half_pixel >= 2u * list_sizes[15]) return;
    uint pixel_index = pixel_lists[3u * frame.width * frame.height + (half_pixel >> 1)].x;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    MAKE_SCENE;
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    float4 pane_mirrors[7];
    float3 kept_apart[4];
    uint surfaces_hash, place_in_four = (pixel.x & 1u) + 2u * (pixel.y & 1u);
    for (uint pane_index = 0; pane_index < 7u; ++pane_index)
        pane_mirrors[pane_index] = float4(-1.0f);
    for (uint sample_turn = 2u * (half_pixel & 1u),
        end_turn = sample_turn + 2u; sample_turn < end_turn; ++sample_turn) {
        uint sample_index = (sample_turn * 2u + (sample_turn >> 1)) & 3u; // 0 2 1 3
        // (a pane's weak mirror image is traced in the first and the third sample, the next one takes it over)
        pane_mirrors[0].w = float(sample_turn & 1u);
        lists_for_later.sum_index = sample_turn;
        float3 light = lean_sample<true>(
            pixel, quick_samples.sample_indices[sample_index], 4u * sample_index + place_in_four, surfaces_hash,
            kept_apart,
            pane_mirrors,
            structure, scene, frame, camera_samples, lamps, sky, sky_for_light, raster, nullptr, nullptr,
            lists_for_later
        );
        sample_results[2u * half_pixel + (sample_turn & 1u)] = uint4(as_type<uint3>(light), surfaces_hash);
    }
    if (half_pixel < lists_for_later.head_count) lists_for_later.sample_heads[half_pixel] = lists_for_later.last;
}

kernel void layers_sum(
    uint entry_index [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    texture3d<float> color_table [[texture(2)]], LATER_ARGUMENTS, device const uint* list_sizes [[buffer(27)]],
    device const uint2* pixel_lists [[buffer(19)]], device const uint4* sample_results [[buffer(18)]],
    device QuickPixel* quick_pixels [[buffer(20)]], device uint4* pixel_states [[buffer(21)]],
    device half4* mirror_shares [[buffer(22)]]
) {
    if (entry_index >= list_sizes[15]) return;
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    if (2u * entry_index + 1u >= lists_for_later.head_count) return;
    bool is_solid_first = false;
    float3 own_shadowed[4];
    float3 light_of_sample[4], unshadowed_light[4], sunlight = 0.0f, sunlight_passed = 0.0f, lamp_light = 0.0f,
                                     lamp_light_passed = 0.0f;
    bool is_even = true;
    for (uint sample_index = 0; sample_index < 4u; ++sample_index) {
        uint4 result = sample_results[4u * entry_index + sample_index];
        light_of_sample[sample_index] = as_type<float3>(result.xyz);
        unshadowed_light[sample_index] = own_shadowed[sample_index] = 0.0f;
        is_even = is_even && result.w == sample_results[4u * entry_index].w;
    }
    float3 mirror_sum = 0.0f; // (--tween: what of it is mirror images)
    for (uint half_pixel = 0; half_pixel < 2u; ++half_pixel) {
        uint2 last_surface_and_use = lists_for_later.sample_heads[2u * entry_index + half_pixel];
        for (uint use_index = last_surface_and_use.y; use_index != 0xffffffffu; use_index =
            lists_for_later.mirror_uses[use_index].next) {
            device const LaterMirror& later_mirror =
                lists_for_later.mirrors[lists_for_later.mirror_uses[use_index].mirror_and_face >> 1];
            float3 mirrored = float3(lists_for_later.mirror_uses[use_index].weight) *
                ((lists_for_later.mirror_uses[use_index].mirror_and_face & 1u)
                    ? float3(later_mirror.direction) : float3(later_mirror.origin));
            light_of_sample[lists_for_later.mirror_uses[use_index].owner] += mirrored;
            if (KEEPS_MIRROR_APART) mirror_sum += mirrored;
        }
        for (uint surface = last_surface_and_use.x; surface != 0xffffffffu; surface =
            lists_for_later.surfaces[surface].next) {
            device const LaterSurface& later_surface = lists_for_later.surfaces[surface];
            uint sample_index = later_surface.owner & 3u;
            bool is_apart = (later_surface.owner >> 2) & 1u;
            is_solid_first = is_solid_first || (is_apart && ((later_surface.owner >> 3) & 1u));
            float3 sun_part = 0.0f, lamp_part = 0.0f;
            for (uint ray = later_surface.seen_lamps; ray != 0xffffffffu; ray = lists_for_later.rays[ray].next)
                if (lists_for_later.rays[ray].lamp_index == 31u)
                    sun_part += float3(lists_for_later.rays[ray].light);
                else
                    lamp_part += float3(lists_for_later.rays[ray].light);
            light_of_sample[sample_index] += float3(later_surface.normal);
            if (is_apart) {
                if (later_surface.asked_lamps >> 31) {
                    sunlight += float3(later_surface.sunlight);
                    sunlight_passed += sun_part;
                    unshadowed_light[sample_index] += float3(later_surface.sunlight);
                }
                lamp_light += float3(later_surface.matt_weight);
                lamp_light_passed += lamp_part;
                unshadowed_light[sample_index] += float3(later_surface.matt_weight);
                own_shadowed[sample_index] += sun_part + lamp_part;
            } else
                light_of_sample[sample_index] += sun_part + lamp_part;
        }
    }
    float3 sum = 0.0f, lowest_light = 1e9f, highest_light = -1e9f;
    for (uint sample_index = 0; sample_index < 4u; ++sample_index) {
        if (!is_finite_light(light_of_sample[sample_index])) light_of_sample[sample_index] = 0.0f;
        sum += light_of_sample[sample_index];
        lowest_light = min(lowest_light, light_of_sample[sample_index] + unshadowed_light[sample_index]);
        highest_light = max(highest_light, light_of_sample[sample_index] + unshadowed_light[sample_index]);
    }
    uint own_difference = 0u;
    if (is_solid_first) {
        float3 lowest_own = 1e9f, highest_own = -1e9f;
        for (uint sample_index = 0; sample_index < 4u; ++sample_index) {
            lowest_own = min(lowest_own, light_of_sample[sample_index] + own_shadowed[sample_index]);
            highest_own = max(highest_own, light_of_sample[sample_index] + own_shadowed[sample_index]);
        }
        lowest_own = view_transform(frame, color_table, highest_own) - view_transform(frame, color_table, lowest_own);
        own_difference = uint(255.0f * max3(lowest_own.x, lowest_own.y, lowest_own.z));
    }
    if (KEEPS_MIRROR_APART)
        mirror_shares[pixel_lists[3u * frame.width * frame.height + entry_index].x] =
            half4(half3(is_finite_light(mirror_sum) ? min(mirror_sum * 0.25f, 6e4f) : float3(0.0f)), 1.0h);
    store_layer(
        pixel_lists[3u * frame.width * frame.height + entry_index].x, frame, color_table, sum * 0.25f, sunlight * 0.25f,
        sunlight_passed * 0.25f, lamp_light * 0.25f, lamp_light_passed * 0.25f, lowest_light, highest_light,
        sample_results[4u * entry_index].w, is_even, quick_pixels, pixel_states, is_solid_first, own_difference
    );
}

// What the even pixels round an edge pixel show of the same face, from the darkest to the brightest: two to four picked
// samples that all lie in a shadow agree and say nothing of the lit ones beside them. `object_index` = ~0: of any face
// (no pixel shows this one; a speck darker or brighter than all round it is suspect). Gives 0: no such pixel, 2: a
// pane.
uint range_of_face(
    uint2 pixel, constant FrameRecord& frame, uint object_index, uint face_id, device const QuickPixel* quick_pixels,
    device const uint4* pixel_states, device const uint* first_objects, thread float3& lowest_light,
    thread float3& highest_light,
    int reach_pixels
) {
    uint face_kind = 0u;
    lowest_light = 1e9f;
    highest_light = 0.0f;
    for (int y = max(int(pixel.y) - reach_pixels, 0); y <= min(int(pixel.y) + reach_pixels, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - reach_pixels, 0); x <= min(int(pixel.x) + reach_pixels,
            int(frame.width) - 1); ++x) {
            uint other_pixel_index = uint(y) * frame.width + uint(x);
            uint4 other_state = pixel_states[other_pixel_index];
            if ((other_state.x & PIXEL_LAYERED) && (lean_bits_of(frame) & 4u) &&
                first_objects[other_pixel_index] == object_index) { // (a pane: what its four samples show)
                device const half4* kept_light = quick_pixels[other_pixel_index].lamps;
                float3 light =
                    quick_pixels[other_pixel_index].rest.rgb + float3(kept_light[1].rgb) + float3(
                        kept_light[0].w, kept_light[1].w, kept_light[2].w
                    );
                lowest_light = min(lowest_light, light);
                highest_light = max(highest_light, light);
                face_kind = 2u;
                continue;
            }
            if (!(other_state.x & PIXEL_SHADED) || (other_state.x & (PIXEL_LAYERED | PIXEL_SKY)) ||
                (object_index != 0xffffffffu &&
                 (first_objects[other_pixel_index] != object_index || (other_state.x >> 16) != (face_id >> 16))))
                continue;
            float3 light = quick_pixels[other_pixel_index].rest.rgb + light_of_kept_lamps(
                quick_pixels[other_pixel_index]
            ),
                   sunlight = quick_pixels[other_pixel_index].sunlight.rgb;
            uint sun_state = SUN_STATE_OF(other_state.x), sun_count = quick_pixels[other_pixel_index].sun_count;
            lowest_light =
                min(lowest_light,
                    light +
                        (sun_state == 1u                    ? sunlight
                             : sun_state == 3u && sun_count ? sunlight * (float(sun_count - 1u) * 0.25f)
                                                            : float3(0.0f)));
            highest_light =
                max(highest_light,
                    light +
                        (sun_state == 1u       ? sunlight
                             : sun_state == 3u ? sunlight * (sun_count ? float(sun_count - 1u) * 0.25f : 1.0f)
                                               : float3(0.0f)));
            face_kind = max(face_kind, 1u);
        }
    return face_kind;
}

// The two looks: how far a surface's samples lie apart on the screen, and the sum.
template <bool IS_LAST>
void look_at_surfaces(
    uint entry_index, constant FrameRecord& frame, device uchar4* picture, device float4* linear_picture,
    texture3d<float> color_table, device const QuickPixel* quick_pixels, device const uint4* pixel_states,
    device const uint2* pixel_lists, device const uint* list_sizes, device PixelPlan* plans,
    device atomic_uint* shade_counts,
    device uint* shade_entries, device const half4* sample_colors, constant QuickSamples& quick_samples,
    constant uint4& limits, constant CameraSample* camera_samples, thread const Scene& scene,
    texture2d_array<uint> raster, device const uint* first_objects, device half4* mirror_shares
) {
    if (entry_index >= list_sizes[3]) return;
    uint pixel_index = pixel_lists[entry_index].x;
    PixelPlan pixel_plan = plans[entry_index];
    if (IS_LAST && !(pixel_plan.sample_bits_of_both_rounds >> 16)) return; // (done by the first look)
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    uint first_four_bits = (1u << quick_samples.sample_indices[0]) | (1u << quick_samples.sample_indices[1]) |
        (1u << quick_samples.sample_indices[2]) | (1u << quick_samples.sample_indices[3]),
         more_sample_bits = 0u, shaded_sample_bits =
             (pixel_plan.sample_bits_of_both_rounds | pixel_plan.sample_bits_of_both_rounds >> 16) & 0xffffu;
    // (how bright the mirror images in it are, for --tween's two layers)
    float3 light = 0.0f;
    float mirror_level = 0.0f;
    // (a rough mirror's image, from the pixels round it)
    const uint mirror_is_known = PIXEL_SHADED | PIXEL_KEEPS_MIRROR;
    float3 mirror = HAS_ROUGH_MIRRORS &&
            (pixel_states[pixel_index].x & (mirror_is_known | PIXEL_LAYERED | PIXEL_ASKS_RAYS)) == mirror_is_known
        ? unpack_light(quick_pixels[pixel_index].unused)
        : float3(0.0f);
    float mirror_brightness = dot(mirror, float3(1.0f / 3.0f));
    // In levels, weighted by the surface's share: from here on more samples, from here on all.
    float limit_for_more = float(limits.x), limit_for_all = float(limits.y);
    if (pixel_plan.kind_bits & 1u) {
        float3 own_light;
        bool is_sharp = has_sharp_edge(pixel, frame, color_table, quick_pixels, pixel_states, own_light);
        light = is_sharp ? own_light : sun_of_layer(pixel, frame, quick_pixels, pixel_states);
        // (all 16 anew at a sharp shadow edge: the first four look at other parts of the lamps in each pixel of a 2 x 2
        // block, which would show as dots)
        if (IS_LAST) {
            uint samples_so_far =
                shaded_sample_bits == 0xffffu ? 0u : (lean_bits_of(frame) & 4u)
                    ? pixel_states[pixel_index].w & 255u : 4u;
            float3 sum = float(samples_so_far) * light;
            if (KEEPS_MIRROR_APART)
                mirror_level = float(samples_so_far) * dot(float3(mirror_shares[pixel_index].rgb), float3(1.0f / 3.0f));
            for (uint left_sample_bits =
                shaded_sample_bits; left_sample_bits; left_sample_bits &= left_sample_bits - 1u) {
                half4 result = sample_colors[entry_index * 16u + ctz(left_sample_bits)];
                sum += float3(result.rgb);
                mirror_level += float(result.w);
                samples_so_far++;
            }
            light = sum / float(samples_so_far);
            mirror_level /= float(samples_so_far);
        } else {
            // (its own shadows count, its neighbours' do not)
            bool is_alone = HAS_SOLID_FIRST_SURFACE(pixel_states[pixel_index]) && !pixel_lists[entry_index].y &&
                stands_alone(pixel, frame, quick_pixels, pixel_states);
            // its four samples' own range, and the steps to the pixels round it (an edge between the four samples)
            float display_difference = float(
                is_alone ? max(pixel_states[pixel_index].z & 0xffffu, pixel_states[pixel_index].z >> 16)
                         : pixel_states[pixel_index].z & 0xffffu
            );
            float3 own_shown = view_transform(frame, color_table, own_light);
            for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
                for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x) {
                    uint other_pixel_index = uint(y) * frame.width + uint(x);
                    if (!(pixel_states[other_pixel_index].x & PIXEL_LAYERED)) continue;
                    // (another thing: with the shadows it has)
                    float3 light_step = abs(
                        quick_pixels[other_pixel_index].sunlight.rgb - quick_pixels[pixel_index].sunlight.rgb
                    );
                    if ((is_alone || pixel_states[other_pixel_index].y != pixel_states[pixel_index].y) &&
                        (lean_bits_of(frame) & 4u)) {
                        device const half4* kept_light = quick_pixels[other_pixel_index].lamps;
                        light_step =
                            abs(view_transform(
                                    frame, color_table,
                                    quick_pixels[other_pixel_index].rest.rgb + float3(kept_light[1].rgb) +
                                        float3(kept_light[0].w, kept_light[1].w, kept_light[2].w)
                                ) -
                                own_shown);
                    }
                    display_difference =
                        max(display_difference,
                            (pixel_states[other_pixel_index].y == pixel_states[pixel_index].y ? 0.5f : 1.0f) * 255.0f *
                                max3(light_step.x, light_step.y, light_step.z));
                }
            if (is_sharp)
                more_sample_bits = 0xffffu;
            else if (display_difference > float(limits.w))
                more_sample_bits = 0xffffu & ~first_four_bits;
            else if (display_difference > float(limits.z))
                more_sample_bits = pick_samples(0xffffu & ~first_four_bits, 4u, 0u);
        }
    } else
        for (uint leading_sample = 0; leading_sample < 16u; ++leading_sample) {
            uint sample_bits_of_group = 0u;
            for (uint sample_index = leading_sample; sample_index < 16u; ++sample_index)
                if (((pixel_plan.leading_samples[sample_index / 8u] >> (4u *
                    (sample_index % 8u))) & 15u) == leading_sample)
                    sample_bits_of_group |= 1u << sample_index;
            if (!(sample_bits_of_group & (1u << leading_sample))) continue;
            uint shaded_bits_of_group = sample_bits_of_group & shaded_sample_bits,
                group_size = popcount(sample_bits_of_group),
                used_count = popcount(shaded_bits_of_group);
            float3 lowest_light = 1e9f, highest_light = 0.0f, sum = 0.0f;
            float mirror_sum = 0.0f;
            for (uint left_sample_bits =
                shaded_bits_of_group; left_sample_bits; left_sample_bits &= left_sample_bits - 1u) {
                half4 result = sample_colors[entry_index * 16u + ctz(left_sample_bits)];
                mirror_sum += float(result.w) + mirror_brightness;
                float3 color = float3(result.rgb) + mirror;
                lowest_light = min(lowest_light, color);
                highest_light = max(highest_light, color);
                sum += color;
            }
            bool is_known = pixel_plan.kind_bits & 4u;
            if (is_known) {
                float3 known_light = quick_pixels[pixel_index].rest.rgb +
                    light_of_kept_lamps(quick_pixels[pixel_index]) +
                    quick_pixels[pixel_index].sunlight.rgb * (float(pixel_lists[entry_index].y - 1u) / 65535.0f);
                lowest_light = min(lowest_light, known_light);
                highest_light = max(highest_light, known_light);
                sum += 4.0f * known_light;
                used_count += 4u;
                mirror_sum *= float(used_count) / float(used_count - 4u);
            }
            light += sum * (float(group_size) / float(used_count));
            mirror_level += mirror_sum * (float(group_size) / float(used_count));
            if (IS_LAST || used_count == group_size) continue;
            float3 range = view_transform(
                frame, color_table, highest_light
            ) - view_transform(frame, color_table, lowest_light);
            float display_difference = 255.0f * max3(range.x, range.y, range.z) * float(group_size) / 16.0f;
            uint2 seen_id = raster.read(pixel, leading_sample).xy;
            if (is_known) {
                if (display_difference > 12.0f) more_sample_bits |= sample_bits_of_group & ~shaded_bits_of_group & ~first_four_bits;
                continue;
            }
            // The mean against the pixels beside it. (A pattern too: four picks that all hit a thin line gave the whole
            // pixel its colour, and cut bricks sparkled.)
            if (display_difference <= limit_for_all && seen_id.x != 0xffffffffu) {
                float3 lowest_around, highest_around, face_normal;
                hit_and_face_from_raster(
                    scene, seen_id, camera_samples[leading_sample].eye.xyz, camera_ray(
                        frame, camera_samples[leading_sample], pixel
                    ),
                    face_normal
                );
                sum /= float(used_count);
                // (5 x 5 at once: the one dark pixel of a fence slat vouched for dark picks beside the shadow's edge)
                uint face_kind = range_of_face(
                    pixel, frame, seen_id.x, id_of_face(face_normal), quick_pixels, pixel_states, first_objects,
                    lowest_around, highest_around, 2
                );

                // (an edge behind the pane close by, or a shadow's edge on the face: between dark and bright every
                // wrong mean would pass)
                if (face_kind) {
                    range = view_transform(frame, color_table, highest_around) -
                        view_transform(frame, color_table, lowest_around);
                    if (255.0f * max3(range.x, range.y, range.z) * float(group_size) / 16.0f >
                        (face_kind == 2u ? limit_for_all : limit_for_more))
                        display_difference = 1e9f;
                }
                if (face_kind) {
                    range =
                        abs(view_transform(frame, color_table, sum) -
                            view_transform(frame, color_table, clamp(sum, lowest_around, highest_around)));
                    if (255.0f * max3(range.x, range.y, range.z) * float(group_size) / 16.0f > limit_for_more * 0.5f)
                        display_difference = 1e9f;
                }
                // (A face that fills the pixel is no edge: a floor whose pixels are all shaded here has nobody to ask.
                // Slivers under 4 samples too: compared with any face round them they gave dark specks on a fence and a
                // wire in dashes.)
                else if (group_size < 16u)
                    display_difference = 1e9f;
            }
            if (display_difference > ((pixel_plan.kind_bits & 2u) ? 6.0f : limit_for_all))
                more_sample_bits |= sample_bits_of_group & ~shaded_bits_of_group;
            else if (display_difference > limit_for_more)
                more_sample_bits |= pick_samples(sample_bits_of_group & ~shaded_bits_of_group, 4u, 0u);
        }
    if (!IS_LAST && more_sample_bits) {
        for (uint left_sample_bits = more_sample_bits; left_sample_bits; left_sample_bits &= left_sample_bits - 1u)
            shade_entries
                [atomic_load_explicit(&shade_counts[3], memory_order_relaxed) + append_shade_entry(shade_counts, 1u)] =
                    entry_index << 4 | ctz(left_sample_bits);
        plans[entry_index].sample_bits_of_both_rounds = pixel_plan.sample_bits_of_both_rounds | more_sample_bits << 16;
        return;
    }
    if (!(pixel_plan.kind_bits & 1u)) {
        light /= 16.0f;
        mirror_level /= 16.0f;
    }
    if (KEEPS_MIRROR_APART && (IS_LAST || !(pixel_plan.kind_bits & 1u))) {
        float3 old_mirror = float3(mirror_shares[pixel_index].rgb);
        float old_level = dot(old_mirror, float3(1.0f / 3.0f));
        mirror_shares[pixel_index] = half4(
            half3(old_level > 1e-6f ? min(old_mirror * (mirror_level / old_level), 6e4f) : float3(mirror_level)), 1.0h
        );
    }
    // (--debug lean-map)
    if (frame.ray_count == 3u) {
        uint shown_sample_count = popcount(shaded_sample_bits) + ((pixel_plan.kind_bits & 1u) ? 4u : 0u);
        picture[pixel_index] = uchar4(
            (pixel_plan.kind_bits & 1u) ? 255 : 0, uchar(shown_sample_count * 15u), IS_LAST ? 255 : 0, 255
        );
        return;
    }
    write_pixel(pixel_index, light, frame, color_table, picture, linear_picture);
}

#define LEAN_LOOK_ARGUMENTS                                                                                            \
    uint entry_index [[thread_position_in_grid]], constant FrameRecord &frame [[buffer(13)]], device uchar4 *picture [[buffer(15)]], \
        device float4 *linear_picture [[buffer(16)]], texture3d<float> color_table [[texture(2)]],                     \
        device const QuickPixel *quick_pixels [[buffer(17)]], device const uint4 *pixel_states [[buffer(18)]],         \
        device const uint2 *pixel_lists [[buffer(19)]], device const uint *list_sizes [[buffer(27)]],                  \
        device PixelPlan *plans [[buffer(20)]], device atomic_uint *shade_counts [[buffer(24)]],                       \
        device uint *shade_entries [[buffer(29)]], device const half4 *sample_colors [[buffer(21)]],                   \
        constant QuickSamples &quick_samples [[buffer(22)]], constant uint4 &W [[buffer(23)]],                         \
        device const packed_float3 *positions [[buffer(1)]], device const uint *indices [[buffer(4)]],                 \
        device const MeshRecord *meshes [[buffer(6)]], device const InstanceRecord *objects [[buffer(7)]],             \
        device const uint *first_objects [[buffer(8)]], device half4 *mirror_shares [[buffer(28)]],                    \
        constant CameraSample *camera_samples [[buffer(14)]], texture2d_array<uint> raster [[texture(3)]]

kernel void lean_look(LEAN_LOOK_ARGUMENTS) {
    Scene scene = {};
    scene.positions = positions;
    scene.indices = indices;
    scene.meshes = meshes;
    scene.objects = objects;
    scene.frame = &frame;
    look_at_surfaces<false>(
        entry_index, frame, picture, linear_picture, color_table, quick_pixels, pixel_states, pixel_lists, list_sizes,
        plans,
        shade_counts, shade_entries, sample_colors, quick_samples, W, camera_samples, scene, raster, first_objects,
        mirror_shares
    );
}

kernel void lean_join(LEAN_LOOK_ARGUMENTS) {
    Scene scene = {};
    scene.positions = positions;
    scene.indices = indices;
    scene.meshes = meshes;
    scene.objects = objects;
    scene.frame = &frame;
    look_at_surfaces<true>(
        entry_index, frame, picture, linear_picture, color_table, quick_pixels, pixel_states, pixel_lists, list_sizes,
        plans,
        shade_counts, shade_entries, sample_colors, quick_samples, W, camera_samples, scene, raster, first_objects,
        mirror_shares
    );
}
#endif
