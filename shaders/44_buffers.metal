// Small jobs on whole light buffers, no rays: add the parts of dimmed lamps, mix two scene states of light for the
// pictures between them, fill points that nobody reads, save and restore a list of points. Run between the passes of 42
// and before a picture. In and out: the buffers of the stored light.

#if ZN_PART != 1
// The light of this picture: what never changes + for each slot its light at strength 1, times this picture's factor.
kernel void light_combine(
    uint point_index [[thread_position_in_grid]], device const half4* steady_light [[buffer(12)]],
    constant FrameRecord& frame [[buffer(13)]], device half4* light_out [[buffer(18)]],
    device const half4* bounce_slots [[buffer(24)]], constant float4* slot_factors [[buffer(25)]]
) {
    if (point_index >= frame.point_count) return;
    float4 steady_part = float4(steady_light[point_index]);
    float3 light = steady_part.rgb;
    for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index)
        light += slot_factors[slot_index].rgb * float3(bounce_slots[slot_index * frame.point_count + point_index].rgb);
    light_out[point_index] = half4(float4(light, steady_part.w));
}

// Adds a run of values to another one of the same buffer.
kernel void light_add(
    uint thread_index [[thread_position_in_grid]], device half4* values [[buffer(24)]],
    constant uint4& to_from_count [[buffer(14)]]
) {
    if (thread_index >= to_from_count.z) return;
    values[to_from_count.x + thread_index] += values[to_from_count.y + thread_index];
}

// Points whose light is not needed take another one's (src/points/sources.rs).
kernel void light_fill(
    uint point_index [[thread_position_in_grid]], device const uint* taken_from [[buffer(1)]],
    device uint2* values [[buffer(2)]], constant uint2& start_and_count [[buffer(14)]]
) {
    if (point_index < start_and_count.y && taken_from[point_index] != 0xffffffffu)
        values[start_and_count.x + point_index] = values[start_and_count.x + taken_from[point_index]];
}

// The light between two scene states, `share_of_second` of the way from the first to the second. A point that is buried
// in one of them takes the other's light; one that looks to the other side takes the nearer scene state's.
kernel void light_mix(
    uint point_index [[thread_position_in_grid]], device const half4* light_a [[buffer(12)]],
    device const half4* light_b [[buffer(11)]], constant FrameRecord& frame [[buffer(13)]],
    constant float& share_of_second [[buffer(14)]], device half4* light_out [[buffer(18)]],
    device const half4* slots_a [[buffer(24)]], device const half4* slots_b [[buffer(26)]],
    device half4* slots_out [[buffer(27)]]
) {
    if (point_index >= frame.point_count) return;
    float4 at_a = float4(light_a[point_index]), at_b = float4(light_b[point_index]);
    float valid_a = fmod(at_a.w, 2.0f), valid_b = fmod(at_b.w, 2.0f), used_share = share_of_second;
    if (valid_a != valid_b)
        used_share = valid_a > valid_b ? 0.0f : 1.0f;
    else if (at_a.w != at_b.w)
        used_share = share_of_second < 0.5f ? 0.0f : 1.0f;
    light_out[point_index] =
        half4(float4(at_a.rgb + (at_b.rgb - at_a.rgb) * used_share, used_share < 0.5f ? at_a.w : at_b.w));
    for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index) {
        uint slot_value_index = slot_index * frame.point_count + point_index;
        float3 light_from = float3(slots_a[slot_value_index].rgb), light_to = float3(slots_b[slot_value_index].rgb);
        slots_out[slot_value_index] = half4(float4(light_from + (light_to - light_from) * used_share, 0.0f));
    }
}

// The lamps' direct light at every point for this picture (the slots times their factors, between two scene states),
// and in .w the lamps that are blocked in both.
kernel void light_lamps(
    uint point_index [[thread_position_in_grid]], device const half4* direct_a [[buffer(12)]],
    device const half4* direct_b [[buffer(11)]], constant FrameRecord& frame [[buffer(13)]],
    constant float& share_of_second [[buffer(14)]], device ushort4* lamp_light [[buffer(18)]],
    constant float4* slot_factors [[buffer(25)]], constant uint2& start_and_count [[buffer(19)]]
) {
    if (point_index >= start_and_count.y) return;
    point_index += start_and_count.x;
    uint sum_entry = frame.lamp_slot_count * frame.point_count + point_index;
    float3 light = mix(float3(direct_a[sum_entry].rgb), float3(direct_b[sum_entry].rgb), share_of_second);
    for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index) {
        uint slot_value_index = slot_index * frame.point_count + point_index;
        light += slot_factors[slot_index].rgb * mix(
            float3(direct_a[slot_value_index].rgb), float3(direct_b[slot_value_index].rgb), share_of_second
        );
    }
    lamp_light[point_index] = ushort4(
        as_type<ushort3>(half3(light)),
        ((device const ushort4*)direct_a)[sum_entry].w & ((device const ushort4*)direct_b)[sum_entry].w
    );
}

// Saves (mode 0) or restores (mode 1) a light buffer at a list of points; with slots theirs go along (one slot after
// the other).
kernel void light_copy(
    uint list_index [[thread_position_in_grid]], device const uint* chosen_points [[buffer(1)]],
    device uint2* all_values [[buffer(2)]], device uint2* saved_values [[buffer(3)]],
    device uint2* all_slots [[buffer(4)]], device uint2* saved_slots [[buffer(5)]],
    constant uint4& count_mode_slots_points [[buffer(6)]]
) {
    if (list_index >= count_mode_slots_points.x) return;
    uint point_index = chosen_points[list_index];
    if (count_mode_slots_points.y == 0u)
        saved_values[list_index] = all_values[point_index];
    else
        all_values[point_index] = saved_values[list_index];
    for (uint slot_index = 0; slot_index < count_mode_slots_points.z; ++slot_index) {
        if (count_mode_slots_points.y == 0u)
            saved_slots[slot_index * count_mode_slots_points.x + list_index] =
                all_slots[slot_index * count_mode_slots_points.w + point_index];
        else
            all_slots[slot_index * count_mode_slots_points.w + point_index] =
                saved_slots[slot_index * count_mode_slots_points.x + list_index];
    }
}

#endif
