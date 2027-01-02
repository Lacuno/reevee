// `tween_test` compares the two colours: where they agree the pixel is done, the others are drawn as always.
// `tween_mask_x` and `tween_mask_y` widen the drawn areas to what their shading reads round about. `tween_keep` stores
// a drawn picture's glass as two layers for the next pictures; `tween_lin` and `tween_half` do the same work for EXR
// files.

#if ZN_PART != 2
// Two of the pictures read at a pixel (`first`: 0 its neighbours, 2 the same after the mirror image, 4 the group's
// ends): their mean, by time; how far they are from agreeing, 1 = the limit.
struct Comparison {
    float3 color, mean;
    float disagreement;
    uint first;
};

Comparison compare(
    device const half4* colors, uint2 pixel, constant FrameRecord& frame, constant BlendSettings& settings,
    uint first_color,
    float time_share, bool is_plain = false
) {
    uint pixel_index = pixel.y * frame.width + pixel.x;
    float3 own_before = float3(colors[6u * pixel_index + first_color].rgb),
           own_after = float3(colors[6u * pixel_index + first_color + 1u].rgb), difference_sum = 0.0f, color_sum = 0.0f;
    float count = 0.0f, size_sum = 0.0f, count_near = 0.0f;
    float3 near_before = 0.0f, near_after = 0.0f;
    for (int y = max(int(pixel.y) - 2, 0); y <= min(int(pixel.y) + 2, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - 2, 0); x <= min(int(pixel.x) + 2, int(frame.width) - 1); ++x) {
            uint neighbour_index = uint(y) * frame.width + uint(x);
            if (first_color && colors[6u * neighbour_index + first_color].w > 5.0h) continue;
            float3 color_before = float3(colors[6u * neighbour_index + first_color].rgb), color_after = float3(
                colors[6u * neighbour_index + first_color + 1u].rgb
            ),
                   difference = color_before - color_after;
            difference_sum += difference;
            color_sum += mix(color_before, color_after, time_share);
            if (abs(x - int(pixel.x)) <= 1 && abs(y - int(pixel.y)) <= 1) {
                near_before += color_before;
                near_after += color_after;
                count_near += 1.0f;
            }
            count += 1.0f;
            size_sum += max3(abs(difference.x), abs(difference.y), abs(difference.z));
        }
    // The fine detail from the one read nearer to its pixels' middles, the slow changes by time; what the reading lost
    // is given back in part (`sharpening`).
    float loss_before = saturate((first_color == 4u ? 1.0f : 2.5f) * colors[6u * pixel_index + first_color].w),
          loss_after = saturate(fmod(float(colors[6u * pixel_index + first_color + 1u].w), 2.0f)),
          weight_before = (1.0f - time_share) / (0.15f + loss_before), weight_after = time_share / (0.15f + loss_after),
          share_of_after = weight_after / (weight_before + weight_after);
    float sharpening = is_plain ? 0.0f : first_color == 4u ? settings.ends_sharpening : settings.sharpening;
    Comparison result;
    result.first = first_color;
    result.mean = color_sum / count;
    result.color = mix(own_before + sharpening * loss_before * (own_before - near_before / count_near),
                       own_after + sharpening * loss_after * (own_after - near_after / count_near), share_of_after) +
        (share_of_after - time_share) * (difference_sum / count);
    difference_sum = abs(difference_sum / count);
    float3 difference = abs(own_before - own_after);
    result.disagreement =
        max(max3(difference_sum.x, difference_sum.y, difference_sum.z) / settings.mean_limit,
            max(max3(difference.x, difference.y, difference.z) / settings.pixel_limit,
                size_sum / count / settings.detail_limit));
    return result;
}

kernel void tween_test(
    uint2 pixel [[thread_position_in_grid]], constant BlendSettings& settings [[buffer(10)]],
    constant FrameRecord& frame [[buffer(13)]], device uchar4* picture [[buffer(15)]],
    device const half4* colors [[buffer(16)]], device uint* ray_mask [[buffer(17)]],
    device atomic_uint* counts [[buffer(11)]], device const uint4* seen [[buffer(12)]],
    constant GroupSettings& group_settings [[buffer(24)]], device float4* linear_picture [[buffer(18)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint pixel_index = pixel.y * frame.width + pixel.x;
    bool is_pane = seen[pixel_index].w & SEEN_PANE, has_image_motion = colors[6u * pixel_index + 2u].w < 5.0h;
    uint seen_marks = seen[pixel_index].w;
    Comparison usual_motion = compare(
                   colors, pixel, frame, settings, 0u,
                   colors[6u * pixel_index + 1u].w > 15.5h ? 0.0f : settings.time_share
               ),
               chosen_motion = usual_motion;
    float disagreement_limit = is_pane || fmod(
        float(colors[6u * pixel_index + 1u].w), 8.0f
    ) > 3.5f ? settings.strict_limit : 1.0f;
    // a mirroring surface: whichever of the two motions explains the two pictures better; where one does so clearly it
    // alone is what one sees there, and the usual limits hold
    bool is_lost = colors[6u * pixel_index].w > 0.5h;
    // (two layers, each read by its own motion: both must agree)
    bool has_two_layers = !is_lost && fmod(float(colors[6u * pixel_index + 1u].w), 16.0f) > 7.5f;
    float3 image_change = 0.0f;
    if (has_two_layers) {
        disagreement_limit = fmod(
            float(colors[6u * pixel_index + 1u].w), 8.0f
        ) < 3.5f ? 1.0f : group_settings.layers_limit;
        Comparison image_motion = compare(colors, pixel, frame, settings, 2u, settings.time_share, true);
        image_change = image_motion.color -
            mix(
                float3(colors[6u * pixel_index + 2u].rgb), float3(
                    colors[6u * pixel_index + 3u].rgb
                ), settings.time_share
            );
        chosen_motion.disagreement = max(usual_motion.disagreement, image_motion.disagreement);
    } else if (!is_lost && (seen_marks & SEEN_MIRROR)) {
        // two motions, one picture: that both neighbours agree along one of them proves nothing about what moves along
        // the other (a shadow behind the pane, a trunk in it). Taken is the usual motion where it fits well; the
        // mirror's where the usual one is clearly wrong; else only what comes out the same either way (the usual motion
        // finds the same mirrored object there)
        bool mirrors_same = fmod(float(colors[6u * pixel_index + 1u].w), 4.0f) > 1.5f;
        float usual_limit = disagreement_limit;
        if (fmod(float(colors[6u * pixel_index + 1u].w), 8.0f) < 3.5f) disagreement_limit = 1.0f;
        // (a strong image that moves otherwise than what mirrors it: that the usual motion fits proves nothing, both
        // must)
        if (!(mirrors_same && usual_motion.disagreement <= usual_limit) ||
            (!is_pane && (seen_marks & SEEN_STRONG_MIRROR) && fmod(
                float(colors[6u * pixel_index + 1u].w), 8.0f
            ) > 3.5f)) {
            if (!has_image_motion)
                is_lost = true;
            else {
                Comparison image_motion = compare(colors, pixel, frame, settings, 2u, settings.time_share);
                float3 color_difference = abs(image_motion.color - usual_motion.color);
                // (only what is nothing but a mirror: else two places of the pattern on it, or behind it, may agree by
                // chance)
                if (usual_motion.disagreement > 2.0f && (seen_marks & SEEN_PURE_MIRROR)) {
                    chosen_motion = image_motion;
                    chosen_motion.first = 2u;
                } else if (max3(color_difference.x, color_difference.y, color_difference.z) <= settings.same_limit) {
                    chosen_motion.color = 0.5f * (usual_motion.color + image_motion.color);
                    chosen_motion.disagreement = max(usual_motion.disagreement, image_motion.disagreement);
                    chosen_motion.first = 2u;
                } else
                    is_lost = true;
            }
        }
    }
    // (a shadow only this picture has, asked of one pixel in 2 x 2 and one place on the sun: its soft edge is drawn
    // with it, 4 pixels round)
    for (int y = -4; y <= 4 && !is_lost; y += 2)
        for (int x = -4; x <= 4; x += 2) {
            int2 neighbour = int2(pixel) + int2(x, y);
            if (all(neighbour >= 0) && neighbour.x < int(frame.width) && neighbour.y < int(frame.height) &&
                (colors[6u * (uint(neighbour.y) * frame.width + uint(neighbour.x))].w == 5.0h ||
                 (colors[6u * (uint(neighbour.y) * frame.width + uint(neighbour.x))].w == 4.5h &&
                  max(abs(x), abs(y)) <= 2)))
                is_lost = true;
        }
    bool must_draw = is_lost || chosen_motion.disagreement > disagreement_limit;
    float3 color = chosen_motion.color;
    // the fine detail from the group's ends, where they agree with what the neighbours say
    if (!must_draw && chosen_motion.first == 0u && colors[6u * pixel_index + 4u].w < 5.0h) {
        Comparison of_ends = compare(colors, pixel, frame, settings, 4u, group_settings.time_share);
        if (of_ends.disagreement < 1.0f) {
            float3 color_of_ends = of_ends.color + chosen_motion.mean - of_ends.mean,
                color_difference = abs(color_of_ends - color);
            color =
                mix(color, color_of_ends,
                    saturate(
                        2.0f - max3(color_difference.x, color_difference.y, color_difference.z) / settings.ends_limit
                    ));
        }
    }
    color += image_change;
    // (counted by cause: behind a pane 8 more; 0 two motions, 1 to 6 as in `tween`, 7 the colours differ.
    // REEVEE_TW_BOUND, a test: 1 << cause is not drawn)
    if (must_draw) {
        uint draw_cause = (is_pane ? 8u : 0u) + (is_lost ? min(uint(colors[6u * pixel_index].w), 6u) : 7u);
        atomic_fetch_add_explicit(&counts[4u + draw_cause], 1u, memory_order_relaxed);
        if ((uint(settings.causes_not_drawn) >> draw_cause) & 1u) must_draw = false;
    }
    // (made linear by `tween_lin`)
    picture[pixel_index] = uchar4(uchar3(rint(clamp(color, 0.0f, 255.0f))), 255);
    ray_mask[pixel_index] = must_draw ? 1u : 0u;
    if (group_settings.rule_bits & 16u) linear_picture[pixel_index] = float4(clamp(color, 0.0f, 255.0f) / 255.0f, 1.0f);
    if (settings.test_view == 4.0f) {
        picture[pixel_index] = uchar4(
            colors[6u * pixel_index + 2u].w > 5.0h ? uchar(colors[6u * pixel_index + 3u].x * 50.0h) : 0,
            has_two_layers ? 255 : 0, must_draw ? 255 : 0, 255
        );
        return;
    }
    // (REEVEE_TW_ONLY=4: what `tween_seen` noted, for looking into a fault)
    if (settings.test_view == 3.0f) {
        picture[pixel_index] = uchar4(
            seen[pixel_index].x & 255u,
            reinterpret_cast<device const uint2*>(seen + frame.width * frame.height)[pixel_index].x & 255u,
            (seen[pixel_index].w & 63u) | (chosen_motion.first ? 64u : 0u) | (must_draw ? 128u : 0u), 255
        );
        return;
    }
    if (settings.test_view > 0.0f && must_draw)
        picture[pixel_index] = is_lost ? uchar4(uchar(colors[6u * pixel_index].w * 50.0h), 0, 0, 255)
            : chosen_motion.first              ? uchar4(0, 0, 255, 255)
            : is_pane                   ? uchar4(0, 255, 0, 255)
                                        : uchar4(255, 255, 0, 255);
    if (must_draw) atomic_fetch_add_explicit(&counts[0], 1u, memory_order_relaxed);
}

// a drawn pixel's two layers: the linear picture less the mirror images that its four samples have found
kernel void tween_keep(
    uint2 pixel [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device const float4* linear_picture [[buffer(16)]], device const uint* ray_mask [[buffer(17)]],
    device const half4* mirror_shares [[buffer(27)]], device half4* layers [[buffer(29)]],
    constant uint& keeps_all [[buffer(18)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint pixel_index = pixel.y * frame.width + pixel.x;
    if (!keeps_all && !ray_mask[pixel_index]) return;
    float3 light = linear_picture[pixel_index].rgb, mirror_light = min(float3(mirror_shares[pixel_index].rgb), light);
    half has_layers = mirror_shares[pixel_index].w;
    layers[2u * pixel_index] = half4(half3(sqrt(max(light - mirror_light, 0.0f))), has_layers);
    layers[2u * pixel_index + 1u] = half4(half3(sqrt(max(mirror_light, 0.0f))), has_layers);
}

// (--tween with --exr) The linear picture of the pixels taken from the neighbours. It begins with the neighbours'
// linear pictures at the two places (what the display clips is known there alone) and is then moved until the view
// transform shows the colour that `tween_test` found
inline float3 read_linear(device const half4* picture, float2 place, uint2 size) {
    place -= 0.5f;
    float2 whole_place = floor(place), subpixel_shift = place - whole_place;
    int2 corner = int2(whole_place), last_pixel = int2(size) - 1;
    float3 four_colors[4];
    for (int corner_index = 0; corner_index < 4; ++corner_index) {
        int2 neighbour = clamp(corner + int2(corner_index & 1, corner_index >> 1), int2(0), last_pixel);
        four_colors[corner_index] = float3(picture[neighbour.y * int(size.x) + neighbour.x].rgb);
    }
    return mix(
        mix(four_colors[0], four_colors[1], subpixel_shift.x), mix(
            four_colors[2], four_colors[3], subpixel_shift.x
        ), subpixel_shift.y
    );
}

kernel void tween_lin(
    uint2 pixel [[thread_position_in_grid]], constant BlendSettings& settings [[buffer(10)]],
    constant FrameRecord& frame [[buffer(13)]], device float4* linear_picture [[buffer(18)]],
    device const uint* ray_mask [[buffer(17)]], device const float4* places [[buffer(16)]],
    device const half4* linear_before [[buffer(19)]], device const half4* linear_after [[buffer(20)]],
    texture3d<float> color_table [[texture(2)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint pixel_index = pixel.y * frame.width + pixel.x;
    if (ray_mask[pixel_index]) return;
    uint2 size = uint2(frame.width, frame.height);
    float4 pixels_there = places[pixel_index];
    float3 wanted_color = linear_picture[pixel_index].rgb;
    float time_share = pixels_there.x < -5.0f ? 1.0f : pixels_there.z < -5.0f ? 0.0f : settings.time_share;
    float3 light = 0.0f;
    if (time_share < 1.0f) light += (1.0f - time_share) * read_linear(linear_before, pixels_there.xy, size);
    if (time_share > 0.0f) light += time_share * read_linear(linear_after, pixels_there.zw, size);
    light = max(light, 1e-5f);
    for (int step_index = 0; step_index < 8; ++step_index) {
        float3 shown_color = view_transform(frame, color_table, light), missing_color = wanted_color - shown_color;
        if (max3(abs(missing_color.x), abs(missing_color.y), abs(missing_color.z)) < 0.0005f) break;
        // (a stop's worth, from an eighth of one)
        float3 color_slope = (view_transform(frame, color_table, light * 1.0905077f) - shown_color) * 8.0f;
        light *= exp2(
            select(float3(0.0f), clamp(missing_color / max(color_slope, 1e-4f), -1.0f, 1.0f), color_slope > 0.002f)
        );
    }
    linear_picture[pixel_index] = float4(light, 1.0f);
}

kernel void tween_half(
    uint2 pixel [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device const float4* linear_picture [[buffer(16)]], device half4* half_picture [[buffer(17)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint pixel_index = pixel.y * frame.width + pixel.x;
    half_picture[pixel_index] = half4(min(linear_picture[pixel_index], 65000.0f));
}

// the mask: bit 0 draw it, 1 its four samples are read by a pixel that is drawn (3 px), 2 its first rays are (7 px)
kernel void tween_mask_x(
    uint2 pixel [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device const uint* ray_mask [[buffer(17)]], device uint* widened_mask [[buffer(16)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint mask_bits = 0u, row_start = pixel.y * frame.width;
    for (int x = max(int(pixel.x) - 7, 0); x <= min(int(pixel.x) + 7, int(frame.width) - 1); ++x)
        if (ray_mask[row_start + uint(x)]) {
            int distance = abs(x - int(pixel.x));
            mask_bits |= distance == 0 ? 15u : distance <= 1 ? 14u : distance <= 3 ? 6u : 4u;
        }
    widened_mask[row_start + pixel.x] = mask_bits;
}

kernel void tween_mask_y(
    uint2 pixel [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device const uint* mask_of_rows [[buffer(16)]], device uint4* pixel_states [[buffer(18)]],
    device atomic_uint* counts [[buffer(11)]], device const uint4* seen [[buffer(12)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    // (what `sun_of_layer` and `has_sharp_edge` read behind a pane is a cross, 3 pixels wide: its corners need no
    // samples there)
    bool is_pane = seen[pixel.y * frame.width + pixel.x].w & SEEN_PANE;
    uint mask_bits = 0u;
    for (int y = max(int(pixel.y) - 7, 0); y <= min(int(pixel.y) + 7, int(frame.height) - 1); ++y) {
        int distance = abs(y - int(pixel.y));
        uint bits_there = mask_of_rows[uint(y) * frame.width + pixel.x];
        mask_bits |= bits_there &
            (distance == 0                                                             ? 7u
                 : distance <= 1 || (distance <= 3 && (!is_pane || (bits_there & 8u))) ? 6u
                                                                                       : 4u);
    }
    pixel_states[pixel.y * frame.width + pixel.x] = uint4(mask_bits, 0u, 0u, 0u);
    if (mask_bits & 2u) atomic_fetch_add_explicit(&counts[1], 1u, memory_order_relaxed);
    if (mask_bits & 4u) atomic_fetch_add_explicit(&counts[2], 1u, memory_order_relaxed);
}
#endif
