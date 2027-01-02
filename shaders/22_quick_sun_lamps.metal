// `quick_decide` looks at each pixel's state and its neighbours: finished, or onto one of four lists (all samples,
// lamps, sun, layers). The kernels after it settle the sun's and the lamps' shadow edges with more rays.
// `lean_first_rays` runs before all of them: one ray to each lamp and the sun from every second pixel, so that even
// areas need no more.

#if ZN_PART != 2
// Does a pixel fit the mean share of the sun that the pixels round it see? A joint one or two pixels wide belongs to
// the same brick and hardly moves that mean, but lies in shadow. So neither the pixel itself (four parts of the sun)
// nor the row of 2 * REACH + 1 pixels through it, in each of the four directions, may stand far from it. How much of
// the sun a pixel sees: `SunShareOfLayer` behind a pane, `SunShareOfFace` else; below 0: another thing.
struct SunShareOfLayer {
    device const QuickPixel* quick_pixels;
    device const uint4* pixel_states;
    uint width, height, pixel_index;

    float share_at(int2 place) const {
        if (place.x < 0 || place.y < 0 || place.x >= int(width) || place.y >= int(height)) return -1.0f;
        uint other_pixel_index = uint(place.y) * width + uint(place.x);
        return (pixel_states[other_pixel_index].x & PIXEL_LAYERED) &&
            pixel_states[other_pixel_index].y == pixel_states[pixel_index].y &&
                quick_pixels[other_pixel_index].lamps[0].g > 0.0h
            ? float(quick_pixels[other_pixel_index].lamps[1].g) / float(quick_pixels[other_pixel_index].lamps[0].g)
            : -1.0f;
    }
};

struct SunShareOfFace {
    device const QuickPixel* quick_pixels;
    device const uint4* pixel_states;
    uint width, height, pixel_index;

    float share_at(int2 place) const {
        if (place.x < 0 || place.y < 0 || place.x >= int(width) || place.y >= int(height)) return -1.0f;
        uint other_pixel_index = uint(place.y) * width + uint(place.x);
        return (pixel_states[other_pixel_index].x & (PIXEL_SHADED | PIXEL_LAYERED | PIXEL_SKY)) == PIXEL_SHADED &&
                (pixel_states[other_pixel_index].x >> 16) == (pixel_states[pixel_index].x >> 16) &&
                    quick_pixels[other_pixel_index].sun_count
            ? 0.25f * float(quick_pixels[other_pixel_index].sun_count - 1u)
            : -1.0f;
    }
};

template <int REACH_PIXELS, class ShareReader> bool is_near_mean(
    ShareReader sun_shares, float mean_share, float most_off
) {
    int2 own_place = int2(sun_shares.pixel_index % sun_shares.width, sun_shares.pixel_index / sun_shares.width);
    float own_share = sun_shares.share_at(own_place);
    if (own_share < 0.0f) return true;
    if (abs(own_share - mean_share) > 0.6f) return false;
    const int2 row_directions[4] = {int2(1, 0), int2(0, 1), int2(1, 1), int2(1, -1)};
    for (uint direction_index = 0; direction_index < 4u; ++direction_index) {
        float sum = own_share, count = 1.0f;
        for (int pixels_away = 1; pixels_away <= REACH_PIXELS; ++pixels_away)
            for (int before_or_after = -1; before_or_after <= 1; before_or_after += 2) {
                float share = sun_shares.share_at(
                    own_place + before_or_after * pixels_away * row_directions[direction_index]
                );
                if (share >= 0.0f) {
                    sum += share;
                    count++;
                }
            }
        // (Nearly dark all along: a joint. A row in a half shadow is not. And the other way round: a thin lit strip in
        // the shade.)
        float row_mean = sum / count;
        if (count > float(2 * REACH_PIXELS) &&
            (abs(row_mean - mean_share) > most_off ||
                (REACH_PIXELS > 1 && mean_share - row_mean > 0.12f && row_mean < 0.35f * mean_share) ||
             (REACH_PIXELS > 1 && row_mean - mean_share > 0.15f && mean_share < 0.35f * row_mean)))
            return false;
    }
    return true;
}

// In a wide half shadow 3 x 3 pixels see 16 to 64 parts of the sun, whose single edges show as lines: there the 9 x 9
// pixels count, all 256. Wide means: the 2 x 2 blocks (16 parts each) hardly differ.
bool is_wide_in_layer(
    uint2 pixel, constant FrameRecord& frame, device const QuickPixel* quick_pixels, device const uint4* pixel_states,
    thread float3& share
) {
    uint pixel_index = pixel.y * frame.width + pixel.x;
    if (!(lean_bits_of(frame) & 4u) || frame.width < 16u || frame.height < 16u) return false;
    // (at the picture's border the window beside it)
    pixel = clamp(pixel, uint2(6u), uint2(frame.width, frame.height) - 7u);
    int2 corner = (int2(pixel) - 4) & ~1;
    float lowest_share = 1.0f, highest_share = 0.0f;
    float3 sunlight_sum = 0.0f, passed_sum = 0.0f;
    uint full_blocks = 0u;
    for (int block_y = 0; block_y < 5; ++block_y)
        for (int block_x = 0; block_x < 5; ++block_x) {
            float block_sunlight = 0.0f, block_passed = 0.0f;
            uint usable_count = 0u;
            for (uint in_block = 0u; in_block < 4u; ++in_block) {
                int2 place = corner + 2 * int2(block_x, block_y) + int2(in_block & 1u, in_block >> 1);
                uint other_pixel_index = uint(place.y) * frame.width + uint(place.x);
                if (!(pixel_states[other_pixel_index].x & PIXEL_LAYERED) ||
                    pixel_states[other_pixel_index].y != pixel_states[pixel_index].y)
                    continue;
                device const half4* kept_light = quick_pixels[other_pixel_index].lamps;
                int2 distance = abs(place - int2(pixel));
                block_sunlight += kept_light[0].g;
                block_passed += kept_light[1].g;
                usable_count++;
                if (distance.x > 4 || distance.y > 4) continue;
                float weight = (distance.x == 4 ? 1.0f : 2.0f) * (distance.y == 4 ? 1.0f : 2.0f);
                sunlight_sum += weight * float3(kept_light[0].rgb);
                passed_sum += weight * float3(kept_light[1].rgb);
            }
            if (usable_count == 4u && block_sunlight > 0.0f) {
                float block_share = block_passed / block_sunlight;
                lowest_share = min(lowest_share, block_share);
                highest_share = max(highest_share, block_share);
                full_blocks++;
            }
        }
    share = passed_sum / max(sunlight_sum, 1e-9f);
    if (full_blocks < 13u || highest_share - lowest_share >= 0.4f) return false;
    SunShareOfLayer sun_shares = {quick_pixels, pixel_states, frame.width, frame.height, pixel_index};
    return is_near_mean<2>(sun_shares, share.y, 0.35f);
}

// A first surface whose samples do not fit even the 3 x 3 pixels round it: only its own shadows count.
bool stands_alone(
    uint2 pixel, constant FrameRecord& frame, device const QuickPixel* quick_pixels, device const uint4* pixel_states
) {
    SunShareOfLayer sun_shares =
        {quick_pixels, pixel_states, frame.width, frame.height, pixel.y * frame.width + pixel.x};
    float sum = 0.0f, weight_sum = 0.0f;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            float share = sun_shares.share_at(int2(pixel) + int2(x, y)), weight = (x ? 1.0f : 2.0f) * (y ? 1.0f : 2.0f);
            if (share >= 0.0f) {
                sum += weight * share;
                weight_sum += weight;
            }
        }
    return weight_sum > 0.0f && !is_near_mean<1>(sun_shares, sum / weight_sum, 0.3f);
}

// The light of a pixel behind a pane, with the sun's shadow of the pixels round it that show the same things.
float3 sun_of_layer(
    uint2 pixel, constant FrameRecord& frame, device const QuickPixel* quick_pixels, device const uint4* pixel_states
) {
    uint pixel_index = pixel.y * frame.width + pixel.x;
    float3 light = quick_pixels[pixel_index].rest.rgb;
    if (!(lean_bits_of(frame) & 4u)) return light;
    float3 sunlight = 0.0f, sunlight_passed = 0.0f, lamp_light = 0.0f, lamp_light_passed = 0.0f;
    for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x) {
            uint other_pixel_index = uint(y) * frame.width + uint(x);
            if (!(pixel_states[other_pixel_index].x & PIXEL_LAYERED) ||
                pixel_states[other_pixel_index].y != pixel_states[pixel_index].y)
                continue;
            float weight = (x == int(pixel.x) ? 2.0f : 1.0f) * (y == int(pixel.y) ? 2.0f : 1.0f);
            device const half4* kept_light = quick_pixels[other_pixel_index].lamps;
            sunlight += weight * float3(kept_light[0].rgb);
            sunlight_passed += weight * float3(kept_light[1].rgb);
            lamp_light += weight * float3(kept_light[2].rgb);
            lamp_light_passed += weight * float3(kept_light[0].w, kept_light[1].w, kept_light[2].w);
        }
    float3 sun_share = sunlight_passed / max(sunlight, 1e-9f);
    float3 wide_share;
    bool is_partly = sun_share.y > 0.004f && sun_share.y < 0.996f;
    if (is_partly && is_wide_in_layer(pixel, frame, quick_pixels, pixel_states, wide_share))
        sun_share = wide_share;
    else if (is_partly && HAS_SOLID_FIRST_SURFACE(pixel_states[pixel_index]) &&
             stands_alone(pixel, frame, quick_pixels, pixel_states)) {
        device const half4* own_kept = quick_pixels[pixel_index].lamps;
        return light + float3(own_kept[1].rgb) + float3(own_kept[0].w, own_kept[1].w, own_kept[2].w);
    }
    return light + float3(quick_pixels[pixel_index].lamps[0].rgb) * sun_share +
        float3(quick_pixels[pixel_index].lamps[2].rgb) * (lamp_light_passed / max(lamp_light, 1e-9f));
}

// A sharp shadow edge behind a pane, which the 3 x 3 pixels of `sun_of_layer` would smear: along x or y two pixels on
// either side of it agree with each other and not with those across (means of three rows; in a wide half shadow the
// light goes on changing). It runs through this pixel or beside it: all samples. `own_light`: the first four with their
// own shadow.
bool has_sharp_edge(
    uint2 pixel, constant FrameRecord& frame, texture3d<float> color_table, device const QuickPixel* quick_pixels,
    device const uint4* pixel_states, thread float3& own_light
) {
    uint pixel_index = pixel.y * frame.width + pixel.x;
    device const half4* kept_light = quick_pixels[pixel_index].lamps;
    own_light = quick_pixels[pixel_index].rest.rgb;
    if (!(lean_bits_of(frame) & 4u) || pixel.x < 3u || pixel.y < 3u || pixel.x + 3u >= frame.width ||
        pixel.y + 3u >= frame.height)
        return false;
    float3 sunlight = float3(kept_light[0].rgb), lamp_light = float3(kept_light[2].rgb),
        light_without_shadowed = own_light;
    own_light += float3(kept_light[1].rgb) + float3(kept_light[0].w, kept_light[1].w, kept_light[2].w);
    if (sunlight.y + lamp_light.y <= 0.0f) return false;
    for (uint axis_index = 0; axis_index < 2u; ++axis_index) {
        float2 passed_shares[7];
        bool is_row_usable[7];
        for (int across_index = 0; across_index < 7; ++across_index) {
            float2 passed_sum = 0.0f, light = 0.0f;
            is_row_usable[across_index] = true;
            for (int along_offset = -1; along_offset <= 1; ++along_offset) {
                int2 place = int2(pixel) + (axis_index == 0u ? int2(
                    across_index - 3, along_offset
                ) : int2(along_offset, across_index - 3));
                uint other_pixel_index = uint(place.y) * frame.width + uint(place.x);
                if (!(pixel_states[other_pixel_index].x & PIXEL_LAYERED) ||
                    pixel_states[other_pixel_index].y != pixel_states[pixel_index].y) {
                    if (along_offset == 0) is_row_usable[across_index] = false;
                    continue;
                }
                device const half4* other_kept = quick_pixels[other_pixel_index].lamps;
                passed_sum += float2(other_kept[1].g, other_kept[1].w);
                light += float2(other_kept[0].g, other_kept[2].g);
            }
            passed_shares[across_index] =
                float2(light.x > 0.0f ? passed_sum.x / light.x : 0.0f, light.y > 0.0f ? passed_sum.y / light.y : 0.0f);
        }
        // (beside another thing behind the pane too few pixels tell: any step of the shadow counts)
        if (!(is_row_usable[1] && is_row_usable[2] && is_row_usable[4] && is_row_usable[5])) {
            float2 lowest_share = passed_shares[3], highest_share = passed_shares[3];
            if (is_row_usable[2]) {
                lowest_share = min(lowest_share, passed_shares[2]);
                highest_share = max(highest_share, passed_shares[2]);
            }
            if (is_row_usable[4]) {
                lowest_share = min(lowest_share, passed_shares[4]);
                highest_share = max(highest_share, passed_shares[4]);
            }
            float3 display_difference =
                view_transform(
                    frame, color_table, light_without_shadowed + sunlight * highest_share.x +
                        lamp_light * highest_share.y
                ) -
                view_transform(
                    frame, color_table, light_without_shadowed + sunlight * lowest_share.x + lamp_light * lowest_share.y
                );
            if (255.0f * max3(display_difference.x, display_difference.y, display_difference.z) > 20.0f) return true;
        }
        // the edge through this pixel, the one before, the one after
        for (int edge_index = 0; edge_index < 3; ++edge_index) {
            int middle_row = edge_index == 0 ? 3 : edge_index == 1 ? 2 : 4;
            if (!(is_row_usable[middle_row - 2] && is_row_usable[middle_row - 1] && is_row_usable[middle_row + 1] &&
                is_row_usable[middle_row + 2])) continue;
            float2 weight = float2(sunlight.y, lamp_light.y);
            float share_a = dot(
                weight, passed_shares[middle_row - 2]
            ), share_b = dot(weight, passed_shares[middle_row - 1]),
                  share_c = dot(
                      weight, passed_shares[middle_row + 1]
                  ), share_d = dot(weight, passed_shares[middle_row + 2]),
                  edge_step = 0.5f * abs(share_a + share_b - share_c - share_d);
            if (max(abs(share_a - share_b), abs(share_c - share_d)) > 0.3f * edge_step) continue;
            float3 display_difference = view_transform(
                                    frame, color_table,
                                    light_without_shadowed + sunlight * passed_shares[middle_row - 1].x +
                                        lamp_light * passed_shares[middle_row - 1].y
                                ) -
                view_transform(frame, color_table,
                               light_without_shadowed + sunlight * passed_shares[middle_row + 1].x +
                                   lamp_light * passed_shares[middle_row + 1].y);
            if (255.0f * max3(abs(display_difference.x), abs(display_difference.y),
                abs(display_difference.z)) > 10.0f) return true;
        }
    }
    return false;
}

// The light of rough mirror images over 4 x 4 pixels of one face (`mirror_means`: their sum, .w how many).
// `list_sizes` in these kernels: the sizes of indirect dispatches (threadgroups of 32) and their counts: [0..3] full,
// [4..7] lamps, [8..11] sun, [12..15] layers. The lists follow one another in `lists`.
kernel void mirror_mean(
    uint2 pixel [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device const QuickPixel* quick_pixels [[buffer(17)]], device const uint4* pixel_states [[buffer(18)]],
    device half4* mirror_means [[buffer(20)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint pixel_index = pixel.y * frame.width + pixel.x, own_state = pixel_states[pixel_index].x;
    const uint wanted_state_bits = PIXEL_SHADED | PIXEL_KEEPS_MIRROR;
    if ((own_state & (wanted_state_bits | PIXEL_LAYERED)) != wanted_state_bits) return;
    bool only_asks = own_state & PIXEL_ASKS_RAYS;
    if (only_asks && !(own_state & PIXEL_MAY_ASK_RAYS)) return;
    float3 own_mirror = unpack_light(quick_pixels[pixel_index].unused),
           own_light =
               quick_pixels[pixel_index].rest.rgb + light_of_kept_lamps(quick_pixels[pixel_index]) + own_mirror;
    float most_off = 0.012f * max3(own_light.x, own_light.y, own_light.z) + 1e-4f;
    float4 sum = 0.0f;
    for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 2, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 2, int(frame.width) - 1); ++x) {
            uint other_pixel_index = uint(y) * frame.width + uint(x), other_state = pixel_states[other_pixel_index].x;
            if (only_asks) {
                if ((other_state & (wanted_state_bits | PIXEL_LAYERED)) == wanted_state_bits &&
                    (other_state >> 16) == (own_state >> 16)) {
                    float3 light_difference = abs(unpack_light(quick_pixels[other_pixel_index].unused) - own_mirror);
                    if (max3(light_difference.x, light_difference.y, light_difference.z) > most_off) sum.w = 1.0f;
                }
                continue;
            }
            if ((other_state & (wanted_state_bits | PIXEL_LAYERED | PIXEL_ASKS_RAYS)) != wanted_state_bits ||
                !is_like_mirror(own_state, other_state))
                continue;
            sum += float4(unpack_light(quick_pixels[other_pixel_index].unused), 1.0f);
        }
    mirror_means[pixel_index] = half4(min(sum, 6e4f));
}

// Four of them side by side: 8 x 8 pixels. False: too few of one face.
bool mirror_from_neighbours(
    uint2 pixel, constant FrameRecord& frame, device const uint4* pixel_states, device const half4* mirror_means,
    thread float3& mirror
) {
    uint own_state = pixel_states[pixel.y * frame.width + pixel.x].x;
    const uint wanted_state_bits = PIXEL_SHADED | PIXEL_KEEPS_MIRROR;
    float4 sum = 0.0f;
    for (int y = -2; y <= 2; y += 4)
        for (int x = -2; x <= 2; x += 4) {
            int2 place = int2(pixel) + int2(x, y);
            if (place.x < 0 || place.y < 0 || place.x >= int(frame.width) || place.y >= int(frame.height)) continue;
            uint other_pixel_index = uint(place.y) * frame.width + uint(place.x),
                other_state = pixel_states[other_pixel_index].x;
            if ((other_state & (wanted_state_bits | PIXEL_LAYERED | PIXEL_ASKS_RAYS)) != wanted_state_bits ||
                !is_like_mirror(own_state, other_state))
                continue;
            sum += float4(mirror_means[other_pixel_index]);
        }
    mirror = sum.rgb / max(sum.w, 1.0f);
    return sum.w >= 24.0f;
}

kernel void quick_decide(
    uint2 pixel [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device uchar4* picture [[buffer(15)]], device float4* linear_picture [[buffer(16)]],
    device QuickPixel* quick_pixels [[buffer(17)]], device uint4* pixel_states [[buffer(18)]],
    device const uint* first_objects [[buffer(19)]], device atomic_uint* list_sizes [[buffer(27)]],
    device uint2* pixel_lists [[buffer(24)]], device uint4* lamp_rays [[buffer(29)]],
    texture3d<float> color_table [[texture(2)]], device const half4* mirror_means [[buffer(20)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint pixel_index = pixel.y * frame.width + pixel.x, pixel_count = frame.width * frame.height;
    uint4 own_state = pixel_states[pixel_index];
    lamp_rays[pixel_index] = uint4(0x7fffu, 0u, 0u, 0u);
    if (IS_TWEEN && (own_state.x & PIXEL_ONLY_READ)) {
        if (HAS_ROUGH_MIRRORS &&
            (own_state.x & (PIXEL_SHADED | PIXEL_KEEPS_MIRROR)) == (PIXEL_SHADED | PIXEL_KEEPS_MIRROR))
            quick_pixels[pixel_index].rest.rgb += unpack_light(quick_pixels[pixel_index].unused);
        return;
    }
    uint list_index = 3u, asked_lamps = 0u;
    if ((own_state.x & (PIXEL_SHADED | PIXEL_EVEN)) != (PIXEL_SHADED | PIXEL_EVEN))
        list_index = 0u;
    else if (own_state.x & PIXEL_LAYERED) {
        bool has_step = false;
        // the same things behind the pane in all pixels round it, their samples even too, and no step from one to the
        // next
        for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
            for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x) {
                uint other_pixel_index = uint(y) * frame.width + uint(x);
                uint4 other_state = pixel_states[other_pixel_index];
                // (beside an edge)
                if (!(other_state.x & PIXEL_LAYERED)) {
                    if (!(other_state.x & PIXEL_SHADED)) list_index = 0u;
                    continue;
                }
                float3 difference = abs(
                    quick_pixels[other_pixel_index].sunlight.rgb - quick_pixels[pixel_index].sunlight.rgb
                );
                if (HAS_SOLID_FIRST_SURFACE(own_state)) {
                    float4 lights = float4(
                        quick_pixels[pixel_index].lamps[0].g, quick_pixels[pixel_index].lamps[1].g,
                        quick_pixels[other_pixel_index].lamps[0].g, quick_pixels[other_pixel_index].lamps[1].g
                    );
                    has_step = has_step ||
                        (lights.x > 0.0f && lights.z > 0.0f && abs(lights.y / lights.x - lights.w / lights.z) > 0.02f);
                }
                if (!(other_state.x & PIXEL_EVEN) || other_state.y != own_state.y ||
                    max3(difference.x, difference.y, difference.z) * 255.0f * 16.0f >
                        float(frame.tolerance_or_is_listed))
                    list_index = 0u;
            }
        // (a shadow in it or beside it, and no wide one)
        if (list_index == 3u && HAS_SOLID_FIRST_SURFACE(own_state) &&
            (has_step || (own_state.z >> 16) * 16u > frame.tolerance_or_is_listed)) {
            float3 wide_share;
            if (!is_wide_in_layer(pixel, frame, quick_pixels, pixel_states, wide_share) &&
                (!has_step || stands_alone(pixel, frame, quick_pixels, pixel_states)))
                list_index = 0u;
        }
        float3 own_light;
        if (list_index == 3u) {
            if (has_sharp_edge(pixel, frame, color_table, quick_pixels, pixel_states, own_light)) list_index = 0u;
        }
    } else if (!(own_state.x & PIXEL_SKY)) {
        uint sun_state = SUN_STATE_OF(own_state.x);
        bool asks_sun = sun_state == 3u;
        asked_lamps = own_state.w;
        for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
            for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x) {
                uint other_pixel_index = uint(y) * frame.width + uint(x);
                uint4 other_state = pixel_states[other_pixel_index];
                // beside an edge fewer pixels vouch for the sun: its 16 rays
                if (!(other_state.x & PIXEL_SHADED) && sun_state != 0u) asks_sun = true;
                if (!(other_state.x & PIXEL_SHADED) || (other_state.x & (PIXEL_LAYERED | PIXEL_SKY)) ||
                    first_objects[other_pixel_index] != first_objects[pixel_index])
                    continue;
                float2 own_color = float2(quick_pixels[pixel_index].rest.w, quick_pixels[pixel_index].sunlight.w),
                       other_color = float2(
                           quick_pixels[other_pixel_index].rest.w, quick_pixels[other_pixel_index].sunlight.w
                       );
                // the surface's colour changes here
                if (!(other_state.x & PIXEL_EVEN) ||
                    any(abs(own_color - other_color) > 0.05f * max(own_color, other_color) + 0.002f))
                    list_index = 0u;
                uint other_sun = SUN_STATE_OF(other_state.x);
                if (sun_state != 0u && other_sun != 0u && other_sun != sun_state) asks_sun = true;
                // (a lamp left out over there, as too faint or behind, says nothing)
                uint known_there = other_state.y | other_state.z | other_state.w,
                    known_here = own_state.y | own_state.z | own_state.w;
                asked_lamps |=
                    known_here & known_there & ((own_state.y ^ other_state.y) | (own_state.z ^ other_state.z) | other_state.w);
            }
        if (list_index == 3u) {
            if (asked_lamps)
                list_index = 1u;
            else if (asks_sun)
                list_index = 2u;
        }
        own_state.x = (own_state.x & 0xfcffu) | (asks_sun ? 0x100u : 0u);
    }
    // (--debug shade-map)
    if (frame.ray_count == 1u) {
        picture[pixel_index] = list_index == 3u ? uchar4(0, 90, 0, 255)
            : list_index == 2u                   ? uchar4(255, 220, 0, 255)
            : list_index == 1u
            ? uchar4(uchar(ctz(asked_lamps) * 8u), uchar(popcount(asked_lamps) * 16u), own_state.w ? 255 : 120, 255)
            : (own_state.x & PIXEL_LAYERED) ? uchar4(0, 220, 220, 255)
            : (own_state.x & PIXEL_SHADED)  ? uchar4(255, 0, 255, 255)
                                      : uchar4(230, 40, 30, 255);
        return;
    }
    // the mirror image of a rough surface
    if (HAS_ROUGH_MIRRORS &&
        (own_state.x & (PIXEL_SHADED | PIXEL_KEEPS_MIRROR)) == (PIXEL_SHADED | PIXEL_KEEPS_MIRROR)) {
        float3 mirror = 0.0f;
        bool asks_rays;
        if (own_state.x & PIXEL_ASKS_RAYS) {
            asks_rays = !(own_state.x & PIXEL_MAY_ASK_RAYS) || mirror_means[pixel_index].w > 0.0h;
            mirror = unpack_light(quick_pixels[pixel_index].unused);
        } else
            asks_rays = !mirror_from_neighbours(pixel, frame, pixel_states, mirror_means, mirror);
        // (few rays: a pixel at an edge)
        if (asks_rays && list_index == 0u) {
            mirror = unpack_light(quick_pixels[pixel_index].unused);
            asks_rays = false;
        }
        if (!asks_rays)
            quick_pixels[pixel_index].unused =
                pack_light(mirror); // (for those who shade it again: `lean_look`, `quick_lamps`)
        if (asks_rays)
            pixel_lists[4u * pixel_count + append_to_list(list_sizes, 4u)] = uint2(
                pixel_index, list_index == 3u ? 1u : 0u
            );
        else
            quick_pixels[pixel_index].rest.rgb += mirror;
        if (asks_rays && list_index == 3u) return;
    }
    if (list_index == 3u) {
        write_pixel(
            pixel_index,
            ((own_state.x & PIXEL_LAYERED) ? sun_of_layer(pixel, frame, quick_pixels, pixel_states)
                                     : quick_pixels[pixel_index].rest.rgb) +
                light_of_kept_lamps(quick_pixels[pixel_index]) +
                (SUN_STATE_OF(own_state.x) == 1u ? quick_pixels[pixel_index].sunlight.rgb : float3(0.0f)),
            frame, color_table, picture, linear_picture
        );
        return;
    }
    pixel_lists[list_index * pixel_count + append_to_list(list_sizes, list_index)] =
        uint2(pixel_index | (list_index == 1u && (own_state.x & 0x100u) ? 0x80000000u : 0u), asked_lamps);
}

// The mirror image of a rough surface where four rays do not settle it (PIXEL_ASKS_RAYS): MIRROR_RAYS_OF_ROUGH in its
// lobe, 32 threads; a threadgroup is one pixel.
kernel void mirror_more(
    uint thread_index [[thread_position_in_grid]], uint ray_in_pixel [[thread_position_in_threadgroup]],
    SCENE_ARGUMENTS, device QuickPixel* quick_pixels [[buffer(17)]], device const uint4* pixel_states [[buffer(18)]],
    device const uint2* pixel_lists [[buffer(19)]], device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]], device const uint* list_sizes [[buffer(27)]],
    constant QuickSamples& quick_samples [[buffer(29)]]
) {
    threadgroup float3 light_of_rays[32];
    uint entry_index = thread_index / 32u;
    light_of_rays[ray_in_pixel] = 0.0f;
    bool is_used = entry_index < list_sizes[19];
    uint pixel_index = is_used ? pixel_lists[4u * frame.width * frame.height + entry_index].x : 0u;
    if (is_used) {
        uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
        uint sample_index = ray_in_pixel & 3u;
        constant CameraSample& sample_record = camera_samples[quick_samples.sample_indices[sample_index]];
        MAKE_SCENE;
        float3 direction = camera_ray(frame, sample_record, pixel), face_normal;
        Hit hit = hit_and_face_from_raster(
            scene, raster.read(pixel, quick_samples.sample_indices[sample_index]).xy, sample_record.eye.xyz, direction,
            face_normal
        );
        hit.coverage = 1.0f;
        Surface surface = surface_at(
            scene, hit, direction, hit.distance,
            RayView{hit.distance * frame.pixel_angle, float4(sample_record.eye.xyz, 1.0f)}
        );
        float f0_matt = (surface.ior - 1.0f) / (surface.ior + 1.0f);
        f0_matt *= f0_matt * 2.0f * surface.specular;
        float3 mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, direction),
               mirror_weight = surface.surface_weight *
            share_outside_face(mirror_normal, surface.normal, surface.face_normal) *
            (surface.lobe != LOBE_PRINCIPLED
                 ? mix(float3(f0_matt), surface.base_color, surface.metallic)
                 : reflectance_with_f0(
                       mix(float3(f0_matt), surface.base_color, surface.metallic),
                       reflectance_of_lobe(scene, max(dot(mirror_normal, -direction), 1e-4f), surface.roughness)
                   ));
        if ((flags_of(frame) & F_HAZE) && surface.gets_haze)
            mirror_weight *= 1.0f - (1.0f - exp(-hit.distance / frame.haze_distance)) * frame.haze_color.w;
#ifdef ZN_MIRRORS_SHOW_LAMPS
        if (surface.roughness >= frame.roughest_mirror)
            mirror_weight = (flags_of(frame) & F_HAZE) && surface.gets_haze ? surface.surface_weight *
                    (1.0f - (1.0f - exp(-hit.distance / frame.haze_distance)) * frame.haze_color.w)
                                                                            : surface.surface_weight;
#endif
        if (surface.roughness < frame.roughest_mirror) mirror_weight *= share_of_turned_metal(surface, direction);
        float alpha = max(
            surface.roughness * surface.roughness, 1e-4f
        ), ray_start_lift = 1e-4f + 2e-6f * length(surface.place);
        float3 light = 0.0f;
        for (uint ray = ray_in_pixel; ray < MIRROR_RAYS_OF_ROUGH; ray += 32u) {
            uint place_in_lobe = (ray * 37u) & (MIRROR_RAYS_OF_ROUGH - 1u);
            float random_1 = (float(place_in_lobe) + 0.5f) / float(MIRROR_RAYS_OF_ROUGH);
            float tilt_angle = atan(alpha * sqrt(random_1 / (1.0f - random_1))),
                  turn_angle = 2.0f * PI * (radical_inverse(place_in_lobe) + 0.0078125f);
#ifdef ZN_MIRRORS_SHOW_LAMPS
            if (surface.roughness >= frame.roughest_mirror) {
                float3 f0 = mix(float3(f0_matt), surface.base_color, surface.metallic);
                float2 reflectance =
                    reflectance_of_lobe(scene, max(dot(mirror_normal, -direction), 1e-4f), surface.roughness);
                bool is_principled = surface.lobe == LOBE_PRINCIPLED;
                light += (is_principled ? gain_of_more_bounces(f0, reflectance)
                                        : float3(1.0f / max(reflectance.x + reflectance.y, 0.05f))) *
                    shine_of_lamps(
                             structure, scene, surface, -direction, ray_start_lift, float2(
                                 random_1, fract(turn_angle / (2.0f * PI))
                             ),
                             f0, is_principled ? float3(1.0f) : f0
                    );
                continue;
            }
#endif
            float3 mirrored_direction = reflect(
                direction,
                direction_around(
                    mirror_normal, float3(
                        sin(tilt_angle) * cos(turn_angle), sin(tilt_angle) * sin(turn_angle), cos(tilt_angle)
                    )
                )
            );
            if (dot(mirrored_direction, surface.face_normal) <= 0.0f)
                mirrored_direction = reflect(direction, mirror_normal);
            light += shade_simple(
                structure, scene, sky, sky_for_light, surface.place + surface.face_normal * ray_start_lift,
                mirrored_direction,
                hit.distance, sample_record.sun_direction_and_lobe_number.xyz,
                sample_record.lamp_place_and_shutter_time.xy, sample_record.eye.xyz,
                0.5f * alpha
            );
        }
        light *= mirror_weight / float(MIRROR_RAYS_OF_ROUGH);
        light_of_rays[ray_in_pixel] = all(isfinite(light)) ? light : float3(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_used && ray_in_pixel == 0u) {
        float3 light = 0.0f;
        for (uint ray_in_group = 0; ray_in_group < 32u; ++ray_in_group)
            light += light_of_rays[ray_in_group];
        quick_pixels[pixel_index].rest.rgb += light;
        quick_pixels[pixel_index].unused = pack_light(light);
        if (pixel_lists[4u * frame.width * frame.height + entry_index].y)
            write_pixel(
                pixel_index,
                quick_pixels[pixel_index].rest.rgb + light_of_kept_lamps(quick_pixels[pixel_index]) +
                    (SUN_STATE_OF(pixel_states[pixel_index].x) == 1u ? quick_pixels[pixel_index].sunlight.rgb
                                                                      : float3(0.0f)),
                frame, color_table, picture, linear_picture
            );
    }
}

// How much of the sun a pixel in a wide half shadow sees. Wider than 5 x 5 pixels: the four rays of each, all 64 parts
// of the disc with the same weight. A still wider one (the sun at 3 degrees) shows the edges of 64 fixed directions as
// lines, so there the four rays of 9 x 9 pixels, 256 directions. Whether it is that wide is asked of the 2 x 2 blocks
// (16 rays spread over the disc each): four rays alone differ by more than the shadow does.
bool wide_sun(
    uint2 pixel, constant FrameRecord& frame, device const QuickPixel* quick_pixels, device const uint4* pixel_states,
    thread float& share
) {
    if (!(lean_bits_of(frame) & 8u) || frame.width < 16u || frame.height < 16u) return false;
    uint face_id = pixel_states[pixel.y * frame.width + pixel.x].x >> 16;
    float sum = 0.0f, weight_sum = 0.0f;
    int2 own_place = int2(pixel);
    pixel = clamp(pixel, uint2(6u), uint2(frame.width, frame.height) - 7u);
    int2 corner = (int2(pixel) - 4) & ~1;
    uint lowest_count = 16u, highest_count = 0u, full_blocks = 0u;
    for (int block_y = 0; block_y < 5; ++block_y)
        for (int block_x = 0; block_x < 5; ++block_x) {
            uint seen_in_block = 0u, neighbour_count = 0u;
            for (uint in_block = 0u; in_block < 4u; ++in_block) {
                int2 place = corner + 2 * int2(block_x, block_y) + int2(in_block & 1u, in_block >> 1);
                uint other_pixel_index = uint(place.y) * frame.width + uint(place.x);
                uint4 other_state = pixel_states[other_pixel_index];
                uint other_count = (other_state.x & (PIXEL_SHADED | PIXEL_LAYERED | PIXEL_SKY)) == PIXEL_SHADED &&
                        (other_state.x >> 16) == face_id
                    ? quick_pixels[other_pixel_index].sun_count
                    : 0u;
                if (other_count == 0u) continue;
                int2 distance = abs(place - int2(pixel));
                seen_in_block += other_count - 1u;
                neighbour_count++;
                if (distance.x > 4 || distance.y > 4) continue;
                float weight = (distance.x == 4 ? 1.0f : 2.0f) * (distance.y == 4 ? 1.0f : 2.0f);
                sum += weight * float(other_count - 1u);
                weight_sum += 4.0f * weight;
            }
            if (neighbour_count == 4u) {
                lowest_count = min(lowest_count, seen_in_block);
                highest_count = max(highest_count, seen_in_block);
                full_blocks++;
            }
        }
    if (full_blocks < 15u || highest_count - lowest_count > 6u) return false;
    share = sum / weight_sum;
    SunShareOfFace sun_shares = {
        quick_pixels, pixel_states, frame.width, frame.height, uint(own_place.y) * frame.width + uint(own_place.x)
    };
    return sun_shares.share_at(own_place) >= 0.0f && is_near_mean<2>(sun_shares, share, 0.35f);
}

float3 sun_of_pixel(
    uint2 pixel, instance_acceleration_structure structure, thread const Scene& scene, constant FrameRecord& frame,
    constant CameraSample* camera_samples, texture2d_array<uint> raster, device const QuickPixel* quick_pixels,
    device const uint4* pixel_states
) {
    // (Beside an edge, where all round it is dark or lit, the wide window says nothing of a lit strip narrower than a
    // pixel that runs along the edge: there its own 16 rays.)
    float wide_share;
    if (wide_sun(pixel, frame, quick_pixels, pixel_states, wide_share)) {
        bool is_beside_edge = false;
        if (wide_share < 0.15f || wide_share > 0.85f)
            for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
                for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x)
                    is_beside_edge =
                        is_beside_edge || !(pixel_states[uint(y) * frame.width + uint(x)].x & PIXEL_SHADED);
        if (!is_beside_edge) return float3(wide_share);
    }
    float3 ray_starts[16], lowest_light = 1e9f, highest_light = -1e9f, sum = 0.0f;
    uint sample_count = min(frame.sample_count, 16u);
    for (uint sample_index = 0; sample_index < sample_count; ++sample_index) {
        float3 direction = camera_ray(frame, camera_samples[sample_index], pixel), face_normal;
        Hit hit = hit_and_face_from_raster(
            scene, raster.read(pixel, sample_index).xy, camera_samples[sample_index].eye.xyz, direction, face_normal
        );
        float3 place = camera_samples[sample_index].eye.xyz + direction * hit.distance;
        ray_starts[sample_index] = place + face_normal * (1e-4f + 2e-6f * length(place));
        float3 passed_light = transmittance(
            structure, scene, ray_starts[sample_index], camera_samples[sample_index].rim_direction.xyz, INFINITY,
            MASK_SHADOW_OPAQUE,
            MASK_SHADOW_CLEAR
        );
        lowest_light = min(lowest_light, passed_light);
        highest_light = max(highest_light, passed_light);
        sum += passed_light;
    }
    if (!any(highest_light - lowest_light > 0.02f)) return sum / float(sample_count);
    sum = 0.0f;
    for (uint sample_index = 0; sample_index < sample_count; ++sample_index)
        for (uint part_index = 0; part_index < 4u; ++part_index)
            sum += transmittance(
                structure, scene, ray_starts[sample_index],
                camera_samples[sample_index].penumbra_directions[part_index].xyz, INFINITY,
                MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
            );
    return sum / float(4u * sample_count);
}

kernel void quick_sun(
    uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]],
    device const QuickPixel* quick_pixels [[buffer(17)]], device const uint4* pixel_states [[buffer(18)]],
    device const uint* list_sizes [[buffer(27)]], device const uint2* pixel_lists [[buffer(19)]]
) {
    if (entry_index >= list_sizes[11]) return;
    uint pixel_index = pixel_lists[2u * frame.width * frame.height + entry_index].x;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    MAKE_SCENE;
    write_pixel(
        pixel_index,
        quick_pixels[pixel_index].rest.rgb + light_of_kept_lamps(quick_pixels[pixel_index]) +
            quick_pixels[pixel_index].sunlight.rgb *
                sun_of_pixel(pixel, structure, scene, frame, camera_samples, raster, quick_pixels, pixel_states),
        frame, color_table, picture, linear_picture
    );
}

kernel void quick_lamp_rays(
    uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]], device const QuickPixel* quick_pixels [[buffer(17)]],
    device const uint* list_sizes [[buffer(27)]], device const uint2* pixel_lists [[buffer(19)]],
    device uint4* lamp_rays [[buffer(24)]], constant QuickSamples& quick_samples [[buffer(29)]]
) {
    if (entry_index >= list_sizes[7]) return;
    uint2 list_entry = pixel_lists[frame.width * frame.height + entry_index];
    uint pixel_index = list_entry.x & 0x7fffffffu;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    MAKE_SCENE;
    uint place_in_four = (pixel.x & 1u) + 2u * (pixel.y & 1u), count = 0u;
    uint4 rays = uint4(0x7fffu, 0u, 0u, 0u);
    float2 tint_powers = 0.0f;
    for (uint lamp_index = 0; lamp_index < frame.lamp_count && count < 3u; ++lamp_index) {
        if (!((list_entry.y >> lamp_index) & 1u)) continue;
        uint ray_bytes = 0u;
        bool is_same_glass = true;
        if (lean_bits_of(frame) & 8u) { // (`quick_shade` has traced these four)
            uint known_ray_bits = 0u;
            for (uint kept_index = 0; kept_index < KEPT_LAMP_COUNT; ++kept_index)
                if (((quick_pixels[pixel_index].lamp_indices >> (5u * kept_index)) & 31u) == lamp_index)
                    known_ray_bits = (quick_pixels[pixel_index].rays >> (5u * kept_index)) & 31u;
            if (known_ray_bits) {
                for (uint ray = 0; ray < 4u; ++ray)
                    if ((known_ray_bits >> ray) & 1u) ray_bytes |= 255u << (8u * ray);
                rays.x = (rays.x & ~(31u << (5u * count))) | (lamp_index << (5u * count));
                rays[1u + count++] = ray_bytes;
                continue;
            }
        }
        for (uint ray = 0; ray < 4u; ++ray) {
            float3 passed = lamp_ray_of_sample(
                4u * ray + place_in_four, pixel, lamps[lamp_index], structure, scene, frame, camera_samples, raster
            );
            if (passed.y > 1e-3f && passed.y < 0.998f) {
                float2 color_powers = min(log(max(passed.xz, 1e-4f)) / log(passed.y), 3.9f);
                if (tint_powers.x == 0.0f) tint_powers = color_powers;
                // (another glass: not shared)
                is_same_glass = is_same_glass && abs(pow(passed.y, tint_powers.x) - passed.x) < 0.01f &&
                    abs(pow(passed.y, tint_powers.y) - passed.z) < 0.01f;
            }
            ray_bytes |= uint(rint(saturate(passed.y) * 255.0f)) << (8u * ray);
        }
        if (is_same_glass) {
            rays.x = (rays.x & ~(31u << (5u * count))) | (lamp_index << (5u * count));
            rays[1u + count++] = ray_bytes;
        }
    }
    rays.x |= (uint(rint(tint_powers.x * 64.0f)) << 15) | (uint(rint(tint_powers.y * 64.0f)) << 23);
    lamp_rays[pixel_index] = rays;
}

// One ray ahead to each lamp and the sun (see `sure_lamps`). `first_rays`: object, face, seen, blocked; bit 31 the sun.
// Only every second pixel, as on a chessboard, sends rays. A thread takes such a pixel and the one beside it, which has
// bit 0 of its face set.
kernel void lean_first_rays(
    uint2 pixel [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]],
    device uint4* first_rays [[buffer(17)]], device const uint4* pixel_states [[buffer(18)]]
) {
    if (pixel.y >= frame.height) return;
    MAKE_SCENE;
    uint2 quiet_pixel = uint2(2u * pixel.x + (~pixel.y & 1u), pixel.y);
    pixel.x = 2u * pixel.x + (pixel.y & 1u);
    if (quiet_pixel.x < frame.width) {
        uint sample_index = first_ray_of(quiet_pixel);
        uint2 seen_id = raster.read(quiet_pixel, sample_index).xy;
        uint4 result = uint4(0xffffffffu, 0u, 0u, 0u);
        if (seen_id.x != 0xffffffffu) {
            float3 face_normal;
            Hit hit = hit_and_face_from_raster(
                scene, seen_id, camera_samples[sample_index].eye.xyz, camera_ray(
                    frame, camera_samples[sample_index], quiet_pixel
                ),
                face_normal
            );
            if (hit.found) result = uint4(seen_id.x, id_of_face(face_normal) | 1u, 0u, 0u);
        }
        first_rays[quiet_pixel.y * frame.width + quiet_pixel.x] = result;
    }
    if (pixel.x >= frame.width) return;
    uint pixel_index = pixel.y * frame.width + pixel.x, sample_index = first_ray_of(pixel);
    first_rays[pixel_index] = uint4(0xffffffffu, 0u, 0u, 0u);
    if (IS_TWEEN && !(pixel_states[pixel_index].x & 4u)) return;
    uint2 seen_id = raster.read(pixel, sample_index).xy;
    if (seen_id.x == 0xffffffffu) return;
    InstanceRecord object = objects[seen_id.x];
    MaterialRecord material = materials[material_index(scene, object, meshes[object.mesh_index], seen_id.y)];
    if ((material.flags & MF_ALPHA) || material.transmission > 0.0f ||
        ((material.flags & MF_GRAPH) && material.graph_lobe == LOBE_GLOSSY))
        return;
    float3 direction = camera_ray(frame, camera_samples[sample_index], pixel), face_normal;
    Hit hit = hit_and_face_from_raster(scene, seen_id, camera_samples[sample_index].eye.xyz, direction, face_normal);
    if (!hit.found) return;
    float3 place = camera_samples[sample_index].eye.xyz + direction * hit.distance;
    uint lit_lamp_bits = 0u, dark_lamp_bits = 0u;
    hit = face_with_light(structure, scene, hit, direction);
    float3 light_at_hit = stored_light_at(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
    float stored_light_level = max3(light_at_hit.x, light_at_hit.y, light_at_hit.z), faint_sum = 0.0f;
    for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index) {
        LampRecord lamp = lamps[lamp_index];
        if (lamp.slot_area_and_cutoff.z > 0.5f || lamp.side_u_and_shadow.w < 0.5f ||
            is_lamp_behind(lamp, place, face_normal))
            continue;
        float3 light, unused;
        float has_highlight;
        light = light_of_lamp(
            structure, scene, lamp, place, face_normal, face_normal, 1e-4f,
            camera_samples[sample_index].lamp_place_and_shutter_time.xy,
            unused, has_highlight, float3(1.0f), unused, stored_light_level
        );
        float light_level = max3(light.x, light.y, light.z);
        if (has_highlight == 0.0f && light_level < 0.001f * stored_light_level &&
            faint_sum + light_level < 0.005f * stored_light_level) {
            faint_sum += light_level;
            lit_lamp_bits |= 1u << lamp_index;
            dark_lamp_bits |= 1u << lamp_index;
            continue;
        }
        float3 passed_light = lamp_ray_of_sample(
            sample_index, pixel, lamp, structure, scene, frame, camera_samples, raster
        );
        if (min3(passed_light.x, passed_light.y, passed_light.z) >= 0.998f)
            lit_lamp_bits |= 1u << lamp_index;
        else if (max3(passed_light.x, passed_light.y, passed_light.z) <= 1e-3f)
            dark_lamp_bits |= 1u << lamp_index;
    }
    if ((flags_of(frame) & F_SUN) &&
        dot(face_normal, camera_samples[sample_index].sun_direction_and_lobe_number.xyz) > 0.0f) {
        float3 sun_passed = transmittance(
            structure, scene, place + face_normal * (1e-4f + 2e-6f * length(place)),
            camera_samples[sample_index].rim_direction.xyz, INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
        );
        if (min3(sun_passed.x, sun_passed.y, sun_passed.z) >= 0.998f)
            lit_lamp_bits |= 1u << 31;
        else if (max3(sun_passed.x, sun_passed.y, sun_passed.z) <= 1e-3f)
            dark_lamp_bits |= 1u << 31;
    }
    first_rays[pixel_index] = uint4(seen_id.x, id_of_face(face_normal), lit_lamp_bits, dark_lamp_bits);
}

// The pixels of the lamps' list whose rays all stand in their neighbours: no ray, no scene. The rest goes on to
// `quick_lamps` (`lists_out`, `list_sizes_out`).
kernel void lean_lamps(
    uint entry_index [[thread_position_in_grid]], constant FrameRecord& frame [[buffer(13)]],
    device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]], device const QuickPixel* quick_pixels [[buffer(17)]],
    device const uint4* pixel_states [[buffer(18)]], device const uint2* pixel_lists [[buffer(19)]],
    device const uint4* lamp_rays [[buffer(24)]], device const uint* list_sizes [[buffer(27)]],
    device uint2* lists_out [[buffer(20)]], device atomic_uint* list_sizes_out [[buffer(21)]],
    texture3d<float> color_table [[texture(2)]]
) {
    if (entry_index >= list_sizes[7]) return;
    uint2 list_entry = pixel_lists[frame.width * frame.height + entry_index];
    uint pixel_index = list_entry.x & 0x7fffffffu;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    uint sun_state = SUN_STATE_OF(pixel_states[pixel_index].x), lamps_left = list_entry.y;
    bool all_known = true;
    float sun_share = sun_state == 1u ? 1.0f : 0.0f;
    float3 light = quick_pixels[pixel_index].rest.rgb;
    if (list_entry.x & 0x80000000u) all_known = wide_sun(pixel, frame, quick_pixels, pixel_states, sun_share);
    for (uint kept_index = 0; kept_index < KEPT_LAMP_COUNT && all_known; ++kept_index) {
        uint lamp_index = (quick_pixels[pixel_index].lamp_indices >> (5u * kept_index)) & 31u;
        if (lamp_index == 31u) continue;
        float3 passed_light = float3(quick_pixels[pixel_index].lamps[kept_index].w);
        if ((list_entry.y >> lamp_index) & 1u) {
            uint known_ray_bits = rays_of_neighbours(pixel, lamp_index, frame, lamp_rays, pixel_states, passed_light);
            all_known = known_ray_bits == 0xffffu;
#ifdef ZN_SOFT_LAMP_COUNT
            all_known = is_all_or_nothing(known_ray_bits, passed_light);
#endif
            passed_light /= 16.0f;
            lamps_left &= ~(1u << lamp_index);
        }
        light += float3(quick_pixels[pixel_index].lamps[kept_index].rgb) * passed_light;
    }
    if (all_known && lamps_left == 0u)
        write_pixel(
            pixel_index, light + quick_pixels[pixel_index].sunlight.rgb * sun_share, frame, color_table, picture,
            linear_picture
        );
    else
        lists_out[frame.width * frame.height + append_to_list(list_sizes_out, 1u)] = list_entry;
}

kernel void quick_lamps(
    uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]], device const QuickPixel* quick_pixels [[buffer(17)]],
    device const uint4* pixel_states [[buffer(18)]], device const uint* list_sizes [[buffer(27)]],
    device const uint2* pixel_lists [[buffer(19)]], device const uint4* lamp_rays [[buffer(24)]],
    constant QuickSamples& quick_samples [[buffer(29)]]
) {
    if (entry_index >= list_sizes[7]) return;
    uint2 list_entry = pixel_lists[frame.width * frame.height + entry_index];
    uint pixel_index = list_entry.x & 0x7fffffffu;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    MAKE_SCENE;
    uint sun_state = SUN_STATE_OF(pixel_states[pixel_index].x), kept_lamp_bits = 0u;
    for (uint kept_index = 0; kept_index < KEPT_LAMP_COUNT; ++kept_index) {
        uint lamp_index = (quick_pixels[pixel_index].lamp_indices >> (5u * kept_index)) & 31u;
        if (lamp_index != 31u) kept_lamp_bits |= 1u << lamp_index;
    }
    float3 light, sunlight;
    // every lamp in question is kept apart: only its rays are missing (with `lamps_ask` there are no such pixels here)
    if ((list_entry.y & ~kept_lamp_bits) == 0u) {
        float3 refined_lamp_light[32];
        refine_lamps(
            pixel, structure, scene, frame, camera_samples, lamps, raster, list_entry.y, lamp_rays, pixel_states,
            refined_lamp_light
        );
        light = quick_pixels[pixel_index].rest.rgb;
        sunlight = quick_pixels[pixel_index].sunlight.rgb;
        for (uint kept_index = 0; kept_index < KEPT_LAMP_COUNT; ++kept_index) {
            uint lamp_index = (quick_pixels[pixel_index].lamp_indices >> (5u * kept_index)) & 31u;
            if (lamp_index != 31u)
                light += float3(quick_pixels[pixel_index].lamps[kept_index].rgb) *
                    (((list_entry.y >> lamp_index) & 1u) ? refined_lamp_light[lamp_index]
                                                      : float3(quick_pixels[pixel_index].lamps[kept_index].w));
        }
    } else {
        QuickPixel quick_pixel;
        uint4 state;
        if (!shade_four_samples(
                pixel, structure, scene, frame, camera_samples, quick_samples, lamps, sky, sky_for_light, color_table,
                raster, 0u, list_entry.y, quick_pixel, state, uint2(0u), uint2(0u), lamp_rays, pixel_states
            ))
            return;
        light = quick_pixel.rest.rgb;
        sunlight = quick_pixel.sunlight.rgb;
        if (HAS_ROUGH_MIRRORS && (state.x & PIXEL_KEEPS_MIRROR))
            light += unpack_light(quick_pixels[pixel_index].unused);
    }
    float3 sun_passed = (list_entry.x & 0x80000000u)
        ? sun_of_pixel(pixel, structure, scene, frame, camera_samples, raster, quick_pixels, pixel_states)
        : float3(sun_state == 1u ? 1.0f : 0.0f);
    if (frame.ray_count == 2u) {
        uint missing_lamp_bits = 0u;
        for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index)
            if ((list_entry.y >> lamp_index) & 1u) {
                float3 unused;
                missing_lamp_bits +=
                    16u - popcount(rays_of_neighbours(pixel, lamp_index, frame, lamp_rays, pixel_states, unused));
            }
        picture[pixel_index] = uchar4(
            missing_lamp_bits * 2u, popcount(list_entry.y) * 20u, (list_entry.y & ~kept_lamp_bits) ? 255 : 0, 255
        );
        return;
    }
    write_pixel(pixel_index, light + sunlight * sun_passed, frame, color_table, picture, linear_picture);
}
#endif
