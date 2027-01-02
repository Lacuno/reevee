// What the finished pixels round an edge pixel know of the lamps (`lamps_known_to_neighbours`), so it need not ask
// again, and `render_list`: the edge pixels with all 16 samples, one thread a sample. `render_list` has work only with
// --no-lean; the usual way for edge pixels is in 30 to 33.

#if ZN_PART != 2
// What the even pixels round an edge pixel know of the lamps, for a sample on the same face as at least two of them
// (each knows 4 of the 16 rays): seen by all, or blocked, behind the face or too faint in all.
// Below: every sample of a pixel in full, a thread for each. So the 32 threads that run together see two pixels, not 32
// unlike ones. The sun's shadow goes surface by surface: an edge between a lit wall and a dark reveal is no half
// shadow. 16 rays to the sun's rim from the samples of one surface, and only where those differ their part of the 64
// directions.
void lamps_known_to_neighbours(
    uint2 pixel, constant FrameRecord& frame, uint object_index, uint face_id, device const uint4* pixel_states,
    device const uint* first_objects, thread uint& known_lit_lamp_bits, thread uint& known_dark_lamp_bits
) {
    uint neighbour_count = 0u;
    known_lit_lamp_bits = 0xffffffffu;
    known_dark_lamp_bits = 0xffffffffu;
    for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x) {
            uint other_pixel_index = uint(y) * frame.width + uint(x);
            uint4 other_state = pixel_states[other_pixel_index];
            if (!(other_state.x & PIXEL_SHADED) || (other_state.x & (PIXEL_LAYERED | PIXEL_SKY)) ||
                first_objects[other_pixel_index] != object_index || (other_state.x >> 16) != (face_id >> 16))
                continue;
            neighbour_count++;
            known_lit_lamp_bits &= other_state.y & ~other_state.z & ~other_state.w;
            known_dark_lamp_bits &= ~other_state.y & ~other_state.w;
        }
    if (neighbour_count < 2u) {
        known_lit_lamp_bits = 0u;
        known_dark_lamp_bits = 0u;
    }
}

struct EdgeSample {
    float3 sunlight, start, normal, lowest, highest, sum;
    uint instance_index, has_sun, first_of_surface;
};

kernel void render_list(
    uint thread_in_group [[thread_position_in_threadgroup]], threadgroup EdgeSample* edge_samples [[threadgroup(0)]],
    uint thread_index [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]],
    device const uint* first_objects [[buffer(17)]], device const uint4* pixel_states [[buffer(18)]],
    device const uint* list_sizes [[buffer(27)]], device const uint2* pixel_lists [[buffer(19)]]
) {
    uint entry_index = thread_index / 16u, sample_index = thread_index % 16u, first_of_pixel = thread_in_group & ~15u;
    bool is_used = entry_index < list_sizes[3] && !(lean_bits_of(frame) & 2u); // (--lean: nothing is left for this one)
    uint pixel_index = is_used ? pixel_lists[entry_index].x : 0u;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    MAKE_SCENE;
    threadgroup EdgeSample& own_sample = edge_samples[thread_in_group];
    own_sample.has_sun = 0u;
    own_sample.sum = 0.0f;
    if (is_used) {
        uint sample_indices[1] = {sample_index};
        FourSamples four_samples;
        four_samples.sample_indices = sample_indices;
        four_samples.is_single = true;
        four_samples.known_lit_lamp_bits = 0u;
        four_samples.known_dark_lamp_bits = 0u;
        uint2 seen_id = raster.read(pixel, sample_index).xy;
        if (seen_id.x != 0xffffffffu) {
            float3 face_normal;
            Hit hit = hit_and_face_from_raster(
                scene, seen_id, camera_samples[sample_index].eye.xyz,
                camera_ray(frame, camera_samples[sample_index], pixel), face_normal
            );
            if (hit.found)
                lamps_known_to_neighbours(
                    pixel, frame, seen_id.x, id_of_face(face_normal), pixel_states, first_objects,
                    four_samples.known_lit_lamp_bits,
                    four_samples.known_dark_lamp_bits
                );
        }
        shade_full<1>(
            pixel, structure, scene, frame, camera_samples, lamps, picture, linear_picture, sky,
            sky_for_light, color_table, raster, &four_samples
        );
        own_sample.sum = four_samples.sum;
        if (four_samples.has_sun) {
            own_sample.has_sun = 1u;
            own_sample.sunlight = four_samples.sun_light;
            own_sample.start = four_samples.sun_start;
            own_sample.normal = four_samples.normal;
            own_sample.instance_index = four_samples.instance_index;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint first_of_surface = 16u;
    if (own_sample.has_sun)
        for (first_of_surface = 0u; first_of_surface < sample_index; ++first_of_surface) {
            threadgroup EdgeSample& other_sample = edge_samples[first_of_pixel + first_of_surface];
            if (other_sample.has_sun && other_sample.instance_index == own_sample.instance_index &&
                is_same_plane(own_sample.start, own_sample.normal, other_sample.start, other_sample.normal))
                break;
        }
    own_sample.first_of_surface = first_of_surface;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (own_sample.has_sun) {
        uint surface_samples = 0u, before_own = 0u;
        for (uint other_sample_index = 0; other_sample_index < 16u; ++other_sample_index)
            if (edge_samples[first_of_pixel + other_sample_index].first_of_surface == first_of_surface) {
                before_own += other_sample_index < sample_index ? 1u : 0u;
                surface_samples++;
            }
        float3 lowest_light = 1e9f, highest_light = -1e9f;
        for (uint direction_index = before_own; direction_index < 16u; direction_index += surface_samples) {
            float3 passed_light = transmittance(
                structure, scene, own_sample.start, camera_samples[direction_index].rim_direction.xyz, INFINITY,
                MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
            );
            lowest_light = min(lowest_light, passed_light);
            highest_light = max(highest_light, passed_light);
        }
        own_sample.lowest = lowest_light;
        own_sample.highest = highest_light;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (own_sample.has_sun) {
        float3 lowest_light = 1e9f, highest_light = -1e9f;
        for (uint other_sample_index = 0; other_sample_index < 16u; ++other_sample_index)
            if (edge_samples[first_of_pixel + other_sample_index].first_of_surface == first_of_surface) {
                lowest_light = min(lowest_light, edge_samples[first_of_pixel + other_sample_index].lowest);
                highest_light = max(highest_light, edge_samples[first_of_pixel + other_sample_index].highest);
            }
        float3 passed_light = 0.5f * (lowest_light + highest_light);
        if (any(highest_light - lowest_light > 0.02f)) {
            passed_light = 0.0f;
            for (uint part_index = 0; part_index < 4u; ++part_index)
                passed_light += 0.25f *
                    transmittance(
                              structure, scene, own_sample.start,
                              camera_samples[sample_index].penumbra_directions[part_index].xyz,
                              INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                    );
        }
        float3 sunlight = own_sample.sunlight * passed_light;
        if (all(isfinite(sunlight))) own_sample.sum += sunlight;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_used && sample_index == 0u) {
        float3 sum = 0.0f;
        for (uint other_sample_index = 0; other_sample_index < 16u; ++other_sample_index)
            sum += edge_samples[first_of_pixel + other_sample_index].sum;
        write_pixel(pixel_index, sum / 16.0f, frame, color_table, picture, linear_picture);
    }
}
#endif
