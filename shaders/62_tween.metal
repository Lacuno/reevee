// `tween` follows each pixel's surface, and what it mirrors, to the finished pictures before and after, and fetches
// both colours. Where the surface was hidden there, or moves in a way nobody knows, the pixel is marked to be drawn.
// In: both pictures and their tables (61). Out: `colors`, six entries a pixel (before and after by the surface's
// motion, the same by the mirror image's, the group's first and last picture; .w: how much detail the reading lost, or
// why the pixel must be drawn), and the marks.

#if ZN_PART != 2
// the mirror images near `place` show the same thing at the same depth
bool mirrors_same_near(device const uint4* seen, float2 place, uint2 size, uint mirrored_object, float depth) {
    device const uint2* mirrored_table = reinterpret_cast<device const uint2*>(seen + size.x * size.y);
    int2 corner = int2(floor(place));
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int2 neighbour = clamp(corner + int2(x, y), int2(0), int2(size) - 1);
            uint2 mirrored_entry = mirrored_table[neighbour.y * int(size.x) + neighbour.x];
            if (mirrored_entry.x == mirrored_object &&
                ((mirrored_object & 0xffffu) == 0xffffu ||
                 abs(as_type<float>(mirrored_entry.y) - depth) < 0.02f * depth + 0.02f))
                return true;
        }
    return false;
}

// exactly at `place`: the same object behind the pane / in the mirror image
inline bool shows_same_at(device const uint4* seen, float2 place, uint2 size, uint4 seen_here) {
    int2 neighbour = clamp(int2(floor(place)), int2(0), int2(size) - 1);
    uint4 seen_there = seen[neighbour.y * int(size.x) + neighbour.x];
    float depth = as_type<float>(seen_here.z);
    return seen_there.x == seen_here.x && LAYERS_OF_MARKS(seen_there.w) == LAYERS_OF_MARKS(seen_here.w) &&
        (seen_here.x == 0xffffffffu || abs(as_type<float>(seen_there.z) - depth) < 0.1f * depth);
}

inline bool mirrors_same_at(device const uint4* seen, float2 place, uint2 size, uint mirrored_object) {
    int2 neighbour = clamp(int2(floor(place)), int2(0), int2(size) - 1);
    return reinterpret_cast<device const uint2*>(seen + size.x * size.y)[neighbour.y * int(size.x) + neighbour.x].x ==
        mirrored_object;
}

// A shadow or a light that only this picture has: near `place` at most one in `part` + 1 of the asked pixels of that
// picture answer as `answers_here` does (a bit each, as in the table: how much comes through differs by more than a
// seventh). (Not none at all: a shadow's edge 3 pixels away would be enough to take the light on this side of it in
// both neighbours for this picture's shadow.)
inline uint level_of_answer(uint4 answers, uint bit) {
    return ((answers.y >> bit) & 1u) | ((answers.z >> bit) & 1u) << 1 | ((answers.w >> bit) & 1u) << 2;
}

uint find_lone_answers(device const uint4* seen, float2 place, uint2 size, uint4 answers_here, int part_index) {
    uint lone_answer_bits = 0u, block_count = 0u;
    int2 block_corner = int2(floor(place)) & ~1;
    device const uint4* answers_table = answers_of(seen, size);
    uint4 answers[9];
    for (int y = -2; y <= 2; y += 2)
        for (int x = -2; x <= 2; x += 2) {
            int2 neighbour = block_corner + int2(x, y);
            if (all(neighbour >= 0) && all(neighbour < int2(size)))
                answers[block_count++] = answers_table[block_of_pixel(uint2(neighbour), size)];
        }
    for (uint bits_left = answers_here.x; bits_left; bits_left &= bits_left - 1u) {
        uint answer_bit = ctz(bits_left), answer_level = level_of_answer(answers_here, answer_bit);
        int2 differ_and_agree = 0;
        for (uint block_index = 0; block_index < block_count; ++block_index)
            if ((answers[block_index].x >> answer_bit) & 1u) {
                if (absdiff(answer_level, level_of_answer(answers[block_index], answer_bit)) > 1u)
                    differ_and_agree.x++;
                else
                    differ_and_agree.y++;
            }
        if (differ_and_agree.x &&
            differ_and_agree.y * part_index <= differ_and_agree.x) lone_answer_bits |= 1u << answer_bit;
    }
    return lone_answer_bits;
}

// Exactly at `place` something else stands in the way there, or a layer lies over it that is not here. One such
// neighbour gives itself away by its colour; two may show the same wrong thing and agree (a ribbon each, two laths of a
// fence): then the pixel is drawn.
inline bool is_hidden_at(device const uint4* seen, float2 place, uint2 size, uint4 seen_here, float depth) {
    int2 neighbour = clamp(int2(floor(place)), int2(0), int2(size) - 1);
    uint4 seen_there = seen[neighbour.y * int(size.x) + neighbour.x];
    return seen_there.x != seen_here.x || LAYERS_OF_MARKS(seen_there.w) != LAYERS_OF_MARKS(seen_here.w) ||
        (seen_here.x != 0xffffffffu && abs(as_type<float>(seen_there.z) - depth) > 0.03f * depth);
}

bool shows_same_near(device const uint4* seen, float2 place, uint2 size, uint object_index, float depth) {
    int2 corner = int2(floor(place));
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int2 neighbour = clamp(corner + int2(x, y), int2(0), int2(size) - 1);
            uint4 seen_there = seen[neighbour.y * int(size.x) + neighbour.x];
            if (seen_there.x == object_index &&
                (object_index == 0xffffffffu || abs(as_type<float>(seen_there.z) - depth) < 0.01f * depth + 0.01f))
                return true;
        }
    return false;
}

// A place on an object (`local_place`: in the object's own space, `bary`: in its triangle) in the other picture. A mesh
// of its own there counts only if it has the same points and faces.
float3 place_there(
    InstanceRecord object, uint mesh_now, uint triangle_index, float2 bary, float3 local_place,
    device const packed_float3* positions, device const uint* indices, device const MeshRecord* meshes,
    thread bool& is_lost, thread bool& is_doubtful
) {
    if (object.mesh_index & 0x80000000u) {
        is_lost = true;
        return 0.0f;
    }
    if (object.mesh_index != mesh_now) {
        MeshRecord mesh_here = meshes[mesh_now], mesh_there = meshes[object.mesh_index];
        uint index_here = mesh_here.first_index + triangle_index * 3u,
            index_there = mesh_there.first_index + triangle_index * 3u;
        // (as many points and faces: the same ones, moved. Another number, a thing that grows: the face of the same
        // number if it stands where this one does, else the place itself, in doubt)
        bool has_same_faces = mesh_here.vertex_count == mesh_there.vertex_count &&
            mesh_here.triangle_count == mesh_there.triangle_count &&
            indices[index_here] == indices[index_there] && indices[index_here + 1u] == indices[index_there + 1u] &&
            indices[index_here + 2u] == indices[index_there + 2u];
        if (has_same_faces) {
            float3 corner = float3(positions[mesh_there.first_vertex + indices[index_there]]);
            local_place = corner +
                (float3(positions[mesh_there.first_vertex + indices[index_there + 1u]]) - corner) * bary.x +
                (float3(positions[mesh_there.first_vertex + indices[index_there + 2u]]) - corner) * bary.y;
        } else if (triangle_index >= mesh_there.triangle_count ||
                   distance(
                       float3(positions[mesh_here.first_vertex + indices[index_here]]),
                       float3(positions[mesh_there.first_vertex + indices[index_there]])
                   ) +
                           distance(
                               float3(positions[mesh_here.first_vertex + indices[index_here + 1u]]),
                               float3(positions[mesh_there.first_vertex + indices[index_there + 1u]])
                           ) +
                           distance(
                               float3(positions[mesh_here.first_vertex + indices[index_here + 2u]]),
                               float3(positions[mesh_there.first_vertex + indices[index_there + 2u]])
                           ) >
                       1e-3f)
            is_doubtful = true;
    }
    return place_to_world(object, local_place);
}

// How much of the finest detail is lost when a picture is read there: 0 on a pixel's middle, 1 between four.
inline float detail_lost(float2 place) {
    float2 shift = fract(place - 0.5f);
    shift *= 1.0f - shift;
    return 2.0f * (shift.x + shift.y);
}

inline __attribute__((always_inline)) uint sample_nearest_middle(
    constant FrameRecord& frame, constant CameraSample* camera_samples
) {
    uint middle_sample = 0u;
    float least_yet = 1e9f;
    for (uint sample_index = 0; sample_index < frame.sample_count; ++sample_index) {
        float2 pixel_shift = camera_samples[sample_index].pixel_offset_lamp_and_lobe_numbers.xy;
        float from_middle = dot(pixel_shift, pixel_shift) + 0.02f * abs(
            camera_samples[sample_index].lamp_place_and_shutter_time.z
        );
        if (from_middle < least_yet) {
            least_yet = from_middle;
            middle_sample = sample_index;
        }
    }
    return middle_sample;
}

// Something thinner than 4 pixels, the grass between two laths: one neighbour that hides it is enough, its colour may
// not tell.
inline __attribute__((always_inline)) bool is_hidden_in_both(
    device const uint4* seen, device const uint4* seen_before, device const uint4* seen_after, float2 pixel_middle,
    float2 pixel_before, float2 pixel_after, uint2 size, uint4 seen_here, float depth_before, float depth_after
) {
    bool is_hidden_before = is_hidden_at(seen_before, pixel_before, size, seen_here, depth_before),
         is_hidden_after = is_hidden_at(seen_after, pixel_after, size, seen_here, depth_after);
    float depth = as_type<float>(seen_here.z);
    if (is_hidden_before != is_hidden_after) {
        float2 neighbour_step = float2(2.0f, 0.0f);
        is_hidden_before = is_hidden_after = (is_hidden_at(
            seen, pixel_middle - neighbour_step, size, seen_here, depth
        ) &&
                                              is_hidden_at(
                                                  seen, pixel_middle + neighbour_step, size, seen_here, depth
                                              )) ||
            (is_hidden_at(seen, pixel_middle - neighbour_step.yx, size, seen_here, depth) &&
             is_hidden_at(seen, pixel_middle + neighbour_step.yx, size, seen_here, depth));
    }
    return is_hidden_before && is_hidden_after;
}

kernel void tween(
    uint2 pixel [[thread_position_in_grid]], device const packed_float3* positions [[buffer(1)]],
    device const uint* indices [[buffer(4)]], device const MeshRecord* meshes [[buffer(6)]],
    device const InstanceRecord* objects [[buffer(7)]], device const InstanceRecord* objects_before [[buffer(2)]],
    device const InstanceRecord* objects_after [[buffer(3)]], device const uchar4* picture_before [[buffer(5)]],
    device const uchar4* picture_after [[buffer(8)]], constant PictureCamera* cameras [[buffer(9)]],
    constant BlendSettings& settings [[buffer(10)]], constant FrameRecord& frame [[buffer(13)]],
    constant CameraSample* camera_samples [[buffer(14)]], device half4* colors [[buffer(16)]],
    device const uint4* seen [[buffer(11)]], device const uint4* seen_before [[buffer(12)]],
    device const uint4* seen_after [[buffer(15)]], device const uint4* mirror_hits [[buffer(17)]],
    device const InstanceRecord* objects_first [[buffer(18)]], device const InstanceRecord* objects_last [[buffer(19)]],
    device const uchar4* picture_first [[buffer(20)]], device const uchar4* picture_last [[buffer(21)]],
    device const uint4* seen_first [[buffer(22)]], device const uint4* seen_last [[buffer(23)]],
    constant GroupSettings& group_settings [[buffer(24)]], device const half4* layers_before [[buffer(25)]],
    device const half4* layers_after [[buffer(26)]], device const half4* layers_first [[buffer(27)]],
    device const half4* layers_last [[buffer(28)]], device half4* layers [[buffer(29)]],
    device float4* places [[buffer(30)]], texture3d<float> color_table [[texture(2)]],
    texture2d_array<uint> raster [[texture(3)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    uint pixel_index = pixel.y * frame.width + pixel.x;
    uint2 size = uint2(frame.width, frame.height);
    float2 pixel_middle = float2(pixel) + 0.5f;
    // the surfaces of the pixel, each by its sample nearest the middle; the one nearest the middle of all leads
    float2 motion_before = 0.0f, motion_after = 0.0f, least_motion = 1e9f, most_motion = -1e9f;
    float least_distance = 1e9f;
    uint2 last_looked_at = 0xfffffffeu;
    bool must_draw = false;
    float lost_cause = 1.0f;
    uint4 seen_here = seen[pixel_index];
    float depth_before = 1e9f, depth_after = 1e9f;
    float3 place_first = 0.0f, place_last = 0.0f;
    float2 to_middle = 0.0f;
    bool has_no_ends = false, is_doubtful = false, is_at_edge = false;
    // (at frame.sample_count: what `tween_seen` found; behind a pane it alone counts)
    uint middle_sample = sample_nearest_middle(frame, camera_samples);
    // behind a pane: what the 3 x 3 pixels show there stands for the samples (`look_index` above the sample count)
    for (uint look_index = 0; look_index <= frame.sample_count + ((seen_here.w & SEEN_PANE) ? 9u : 0u); ++look_index) {
        bool is_middle = look_index == frame.sample_count, is_neighbour = look_index > frame.sample_count;
        if (look_index < frame.sample_count && (seen_here.w & SEEN_PANE)) continue;
        int2 offset = is_neighbour
            ? int2(int(look_index - frame.sample_count - 1u) % 3, int(look_index - frame.sample_count - 1u) / 3) - 1
            : int2(0);
        int2 neighbour = int2(pixel) + offset;
        if (any(neighbour < 0) || neighbour.x >= int(size.x) || neighbour.y >= int(size.y)) continue;
        // (the edge of something looked through, a ribbon that is half clear: it moves its own way)
        uint4 seen_there = is_neighbour ? seen[uint(neighbour.y) * size.x + uint(neighbour.x)] : seen_here;
        if (is_neighbour && LAYERS_OF_MARKS(seen_there.w) != LAYERS_OF_MARKS(seen_here.w)) {
            must_draw = is_at_edge = true;
            break;
        }
        if (is_neighbour && seen_there.x == seen_here.x && seen_there.y == seen_here.y) continue;
        uint sample_index = look_index < frame.sample_count ? look_index : middle_sample;
        float2 looked_at = pixel_middle + float2(offset);
        uint2 object_and_triangle = is_middle || is_neighbour ? seen_there.xy : raster.read(pixel, sample_index).xy;
        if (!is_middle && all(object_and_triangle == last_looked_at)) continue;
        last_looked_at = object_and_triangle;
        float2 pixel_shift = camera_samples[sample_index].pixel_offset_lamp_and_lobe_numbers.xy;
        float from_middle = is_middle ? -1.0f : is_neighbour ? 1e8f : dot(pixel_shift, pixel_shift);
        float across_picture = (looked_at.x + pixel_shift.x) / float(frame.width) - 0.5f,
              up_picture = 0.5f - (looked_at.y + pixel_shift.y) / float(frame.height);
        float3 origin = camera_samples[sample_index].eye.xyz,
               direction = camera_samples[sample_index].to_picture_middle.xyz +
            across_picture * camera_samples[sample_index].picture_width_vector.xyz +
            up_picture * camera_samples[sample_index].picture_height_vector.xyz;
        float3 place_now, place_before, place_after, place_at_first = 0.0f, place_at_last = 0.0f;
        if (object_and_triangle.x == 0xffffffffu) {
            direction = normalize(direction) * 1e5f;
            place_now = cameras[0].place.xyz + direction;
            place_before = cameras[1].place.xyz + direction;
            place_after = cameras[2].place.xyz + direction;
            place_at_first = cameras[3].place.xyz + direction;
            place_at_last = cameras[4].place.xyz + direction;
        } else {
            InstanceRecord object = objects[object_and_triangle.x];
            MeshRecord mesh = meshes[object.mesh_index];
            uint first_index = mesh.first_index + object_and_triangle.y * 3u;
            float3 local_a = float3(positions[mesh.first_vertex + indices[first_index]]),
                   local_b = float3(positions[mesh.first_vertex + indices[first_index + 1u]]),
                   local_c = float3(positions[mesh.first_vertex + indices[first_index + 2u]]);
            float3 corner_a = place_to_world(object, local_a), edge_ab = place_to_world(object, local_b) - corner_a,
                   edge_ac = place_to_world(object, local_c) - corner_a, across_ac = cross(direction, edge_ac),
                   from_corner = origin - corner_a, across_ab = cross(from_corner, edge_ab);
            float determinant = dot(edge_ab, across_ac);
            if (abs(determinant) < 1e-20f) {
                must_draw = true;
                continue;
            }
            float bary_b = clamp(dot(from_corner, across_ac) / determinant, 0.0f, 1.0f),
                  bary_c = clamp(dot(direction, across_ab) / determinant, 0.0f, 1.0f);
            float bary_sum = bary_b + bary_c;
            if (bary_sum > 1.0f) {
                bary_b /= bary_sum;
                bary_c /= bary_sum;
            }
            float3 local_place = local_a + (local_b - local_a) * bary_b + (local_c - local_a) * bary_c;
            place_now = place_to_world(object, local_place);
            bool is_growing = false;
            place_before = place_there(
                objects_before[object_and_triangle.x], object.mesh_index, object_and_triangle.y, float2(bary_b, bary_c),
                local_place, positions, indices, meshes, must_draw, is_growing
            );
            place_after = place_there(
                objects_after[object_and_triangle.x], object.mesh_index, object_and_triangle.y, float2(bary_b, bary_c),
                local_place, positions, indices, meshes, must_draw, is_growing
            );
            is_doubtful = is_doubtful || is_growing;
            // (something that grows stands beside the thing seen here: its edge may not have been there in either
            // neighbour, and nothing of the background tells)
            if (is_growing && object_and_triangle.x != seen_here.x) {
                must_draw = true;
                continue;
            }
            if (group_settings.compares_ends) {
                bool is_lost = false;
                place_at_first = place_there(
                    objects_first[object_and_triangle.x], object.mesh_index, object_and_triangle.y,
                    float2(bary_b, bary_c),
                    local_place, positions, indices, meshes, is_lost, is_lost
                );
                place_at_last = place_there(
                    objects_last[object_and_triangle.x], object.mesh_index, object_and_triangle.y,
                    float2(bary_b, bary_c),
                    local_place, positions, indices, meshes, is_lost, is_lost
                );
                has_no_ends = has_no_ends || is_lost;
            }
        }
        float depth_now, depth_at_before, depth_at_after;
        float2 pixel_now = pixel_of_place(cameras[0], place_now, size, depth_now),
               moved_before = pixel_of_place(cameras[1], place_before, size, depth_at_before) - pixel_now,
               moved_after = pixel_of_place(cameras[2], place_after, size, depth_at_after) - pixel_now;
        if (min(depth_now, min(depth_at_before, depth_at_after)) <= frame.clip_start) {
            must_draw = true;
            continue;
        }
        least_motion = min(least_motion, moved_before);
        most_motion = max(most_motion, moved_before);
        if (from_middle < least_distance) {
            least_distance = from_middle;
            motion_before = moved_before;
            motion_after = moved_after;
            depth_before = depth_at_before;
            depth_after = depth_at_after;
            place_first = place_at_first;
            place_last = place_at_last;
            to_middle = pixel_middle - pixel_now;
        }
    }
    float2 pixel_before = pixel_middle + motion_before, pixel_after = pixel_middle + motion_after,
        picture_limits = float2(size);
    float2 motion_spread = most_motion - least_motion;
    // what one of the two neighbours no longer or not yet has in the picture: the other one and the group's end beyond
    // it, which must agree in the same way
    bool is_outside_before = any(pixel_before < 0.0f) || any(pixel_before > picture_limits),
         is_outside_after = any(pixel_after < 0.0f) || any(pixel_after > picture_limits);
    if (!must_draw && group_settings.compares_ends && !has_no_ends && is_outside_before != is_outside_after &&
        !(group_settings.rule_bits & (is_outside_before ? 8u : 4u)) && max(
            motion_spread.x, motion_spread.y
        ) <= settings.most_spread &&
        !(seen_here.w & (SEEN_PANE | SEEN_MIRROR | SEEN_UNEVEN_CHANGE | SEEN_VEIL | SEEN_CURVED_MIRROR)) &&
        highlights_of(seen, size.x * size.y)[pixel_index] < 4.0f &&
        !(seen[(pixel.y & ~1u) * size.x + (pixel.x & ~1u)].w & (SEEN_SUN_ASKED | SEEN_LAMP_ASKED))) {
        float end_depth;
        float2 end_pixel = pixel_of_place(
                               is_outside_before ? cameras[4] : cameras[3],
                               is_outside_before ? place_last : place_first, size, end_depth
                           ) +
            to_middle,
               neighbour_pixel = is_outside_before ? pixel_after : pixel_before;
        if (end_depth > frame.clip_start && all(end_pixel >= 0.0f) && all(end_pixel <= picture_limits) &&
            (is_outside_before ? shows_same_near(seen_after, neighbour_pixel, size, seen_here.x, depth_after) &&
                     shows_same_near(seen_last, end_pixel, size, seen_here.x, end_depth)
                               : shows_same_near(seen_before, neighbour_pixel, size, seen_here.x, depth_before) &&
                     shows_same_near(seen_first, end_pixel, size, seen_here.x, end_depth)) &&
            !(is_hidden_at(
                  is_outside_before ? seen_after : seen_before, neighbour_pixel, size, seen_here,
                  is_outside_before ? depth_after : depth_before
              ) &&
              is_hidden_at(is_outside_before ? seen_last : seen_first, end_pixel, size, seen_here, end_depth))) {
            colors[6u * pixel_index] = half4(
                half3(read_picture(is_outside_before ? picture_after : picture_before, neighbour_pixel, size)),
                half(0.4f * detail_lost(neighbour_pixel))
            );
            colors[6u * pixel_index + 1u] = half4(
                half3(read_picture(is_outside_before ? picture_last : picture_first, end_pixel, size)),
                half(detail_lost(end_pixel) + (is_doubtful ? 4.0f : 0.0f) + 16.0f)
            );
            colors[6u * pixel_index + 2u] = half4(0.0h, 0.0h, 0.0h, 9.0h);
            colors[6u * pixel_index + 3u] = half4(0.0h);
            colors[6u * pixel_index + 4u] = half4(0.0h, 0.0h, 0.0h, 9.0h);
            colors[6u * pixel_index + 5u] = half4(0.0h);
            layers[2u * pixel_index] = 0.0h;
            layers[2u * pixel_index + 1u] = 0.0h;
            if (group_settings.rule_bits & 16u)
                places[pixel_index] = float4(
                    is_outside_before ? float2(-9.0f) : pixel_before, is_outside_after ? float2(-9.0f) : pixel_after
                );
            return;
        }
    }
    must_draw = must_draw || any(pixel_before < 0.0f) || any(pixel_before > picture_limits) ||
        any(pixel_after < 0.0f) ||
        any(pixel_after > picture_limits) || max(motion_spread.x, motion_spread.y) > settings.most_spread;
    if (must_draw) lost_cause = max(motion_spread.x, motion_spread.y) > settings.most_spread ? 2.0f : 1.0f;
    if (!must_draw &&
        !(shows_same_near(seen_before, pixel_before, size, seen_here.x, depth_before) &&
          shows_same_near(seen_after, pixel_after, size, seen_here.x, depth_after))) {
        must_draw = true;
        lost_cause = 4.0f;
    }
    if (!must_draw) {
        if (is_hidden_in_both(seen, seen_before, seen_after, pixel_middle, pixel_before, pixel_after, size, seen_here,
            depth_before, depth_after)) {
            must_draw = true;
            lost_cause = 4.0f;
        }
    }
    // a shadow, a light that neither neighbour has there: the pixel asked in this 2 x 2 answers for all four
    // (round it is drawn too, for its soft edge: 4 pixels where none has it, else 2)
    if (!must_draw) {
        uint seen_marks = seen[(pixel.y & ~1u) * size.x + (pixel.x & ~1u)].w;
        if (seen_marks & (SEEN_SUN_ASKED | SEEN_LAMP_ASKED)) {
            uint4 answers = answers_of(seen, size)[block_of_pixel(pixel, size)];
            if (find_lone_answers(seen_before, pixel_before, size, answers, 2) &
                find_lone_answers(seen_after, pixel_after, size, answers, 2)) {
                must_draw = true;
                lost_cause = (find_lone_answers(seen_before, pixel_before, size, answers, 64) &
                         find_lone_answers(seen_after, pixel_after, size, answers, 64))
                    ? 5.0f
                    : 4.5f;
            }
        }
    }
    if (is_at_edge) lost_cause = 3.0f;
    // a highlight slides over what it shines on: drawn where the two neighbours' do not give this picture's, by more
    // than 4 levels
    if (!must_draw) {
        uint pixel_count = size.x * size.y;
        int2 nearest_before = clamp(int2(floor(pixel_before)), int2(0), int2(size) - 1),
             nearest_after = clamp(int2(floor(pixel_after)), int2(0), int2(size) - 1);
        float highlight_here = highlights_of(seen, pixel_count)[pixel_index],
              highlight_before =
                  highlights_of(seen_before, pixel_count)[uint(nearest_before.y) * size.x + uint(nearest_before.x)],
              highlight_after =
                  highlights_of(seen_after, pixel_count)[uint(nearest_after.y) * size.x + uint(nearest_after.x)];
        // (up to 16 levels the mean of 3 x 3 pixels decides: on a rough surface single points of its relief sparkle in
        // one picture and not in the next)
        float difference = abs(highlight_here - mix(highlight_before, highlight_after, settings.time_share));
        if (difference > 4.0f && difference <= 16.0f)
            difference =
                abs(highlight_around(seen, int2(pixel), size) -
                    mix(highlight_around(seen_before, nearest_before, size),
                        highlight_around(seen_after, nearest_after, size), settings.time_share));
        if (difference > 4.0f) {
            must_draw = true;
            lost_cause = 6.0f;
        }
    }
    // a curved mirror: the same thing must be mirrored there in both
    if (!must_draw && (seen_here.w & SEEN_CURVED_MIRROR)) {
        uint mirrored_entry = reinterpret_cast<device const uint2*>(seen + size.x * size.y)[pixel_index].x;
        if (!(mirrors_same_at(seen_before, pixel_before, size, mirrored_entry) &&
              mirrors_same_at(seen_after, pixel_after, size, mirrored_entry))) {
            must_draw = true;
            lost_cause = 6.0f;
        }
    }
    if (!must_draw && (seen_here.w & SEEN_UNEVEN_CHANGE)) {
        must_draw = true;
        lost_cause = 3.0f;
    }
    // (the panes behind the first one mirror the same thing a little beside it: up to 18 pixels round something that
    // changes unevenly the glass is drawn too)
    if (!must_draw && (group_settings.rule_bits & 2u) && (seen_here.w & SEEN_PANE))
        for (int y = -18; y <= 18 && !must_draw; y += 6)
            for (int x = -18; x <= 18; x += 6) {
                int2 neighbour = int2(pixel) + int2(x, y);
                if (all(neighbour >= 0) && all(neighbour < int2(size)) &&
                    (seen[uint(neighbour.y) * size.x +
                        uint(neighbour.x)].w & (SEEN_UNEVEN_CHANGE | SEEN_UNEVEN_CHANGE_IN_MIRROR))) {
                    must_draw = true;
                    lost_cause = 3.0f;
                }
            }
    if (!must_draw && (seen_here.w & SEEN_PANE)) {
        int2 nearest_before = clamp(int2(floor(pixel_before)), int2(0), int2(size) - 1),
             nearest_after = clamp(int2(floor(pixel_after)), int2(0), int2(size) - 1);
        uint first_object = raster.read(pixel, middle_sample).x;
        if (LAYERS_OF_MARKS(seen_before[uint(nearest_before.y) * size.x + uint(nearest_before.x)].w) !=
                LAYERS_OF_MARKS(seen_here.w) ||
            LAYERS_OF_MARKS(seen_after[uint(nearest_after.y) * size.x + uint(nearest_after.x)].w) !=
                LAYERS_OF_MARKS(seen_here.w) ||
            (first_object != 0xffffffffu &&
             ((objects_before[first_object].mesh_index | objects_after[first_object].mesh_index) >> 31))) {
            must_draw = true;
            lost_cause = 3.0f;
        }
    }
    // half clear and with a colour of its own: both things must move alike
    if (!must_draw && (seen_here.w & SEEN_VEIL)) {
        uint2 first_hit = raster.read(pixel, middle_sample).xy;
        if (first_hit.x != 0xffffffffu) {
            InstanceRecord object = objects[first_hit.x];
            MeshRecord mesh = meshes[object.mesh_index];
            uint first_index = mesh.first_index + first_hit.y * 3u;
            float3 local_a = float3(positions[mesh.first_vertex + indices[first_index]]),
                   corner_a = place_to_world(object, local_a);
            float unused_depth;
            bool is_lost = false;
            float3 direction = camera_samples[middle_sample].to_picture_middle.xyz +
                ((pixel_middle.x + camera_samples[middle_sample].pixel_offset_lamp_and_lobe_numbers.x) / float(frame.width) - 0.5f) *
                    camera_samples[middle_sample].picture_width_vector.xyz +
                (0.5f - (pixel_middle.y +
                    camera_samples[middle_sample].pixel_offset_lamp_and_lobe_numbers.y) / float(frame.height)) *
                    camera_samples[middle_sample].picture_height_vector.xyz,
                   origin = camera_samples[middle_sample].eye.xyz;
            // (its plane seen from the two cameras: the point under this pixel, moved with the thing)
            float3 local_b = float3(positions[mesh.first_vertex + indices[first_index + 1u]]),
                   local_c = float3(positions[mesh.first_vertex + indices[first_index + 2u]]),
                   edge_ab = place_to_world(object, local_b) - corner_a,
                   edge_ac = place_to_world(object, local_c) - corner_a, across_ac = cross(direction, edge_ac),
                   from_corner = origin - corner_a, across_ab = cross(from_corner, edge_ab);
            float determinant = dot(edge_ab, across_ac);
            float2 bary = abs(determinant) < 1e-20f
                ? float2(0.0f)
                : float2(dot(from_corner, across_ac), dot(direction, across_ab)) / determinant;
            float3 local_place = local_a + (local_b - local_a) * bary.x + (local_c - local_a) * bary.y;
            float2 pixel_now = pixel_of_place(cameras[0], place_to_world(object, local_place), size, unused_depth),
                   veil_before = pixel_middle +
                pixel_of_place(cameras[1],
                               place_there(
                                   objects_before[first_hit.x], object.mesh_index, first_hit.y, bary, local_place,
                                   positions,
                                   indices, meshes, is_lost, is_lost
                               ),
                               size, unused_depth) -
                pixel_now,
                   veil_after = pixel_middle +
                pixel_of_place(cameras[2],
                               place_there(
                                   objects_after[first_hit.x], object.mesh_index, first_hit.y, bary, local_place,
                                   positions,
                                   indices, meshes, is_lost, is_lost
                               ),
                               size, unused_depth) -
                pixel_now;
            if (is_lost ||
                max(max(abs(veil_before.x - pixel_before.x), abs(veil_before.y - pixel_before.y)),
                    max(abs(veil_after.x - pixel_after.x), abs(veil_after.y - pixel_after.y))) > 0.5f) {
                must_draw = true;
                lost_cause = 3.0f;
            }
        }
    }
    if (group_settings.rule_bits & 16u) places[pixel_index] = float4(pixel_before, pixel_after);
    colors[6u * pixel_index + 1u].w = half(detail_lost(pixel_after) + (is_doubtful ? 4.0f : 0.0f));
    layers[2u * pixel_index] = 0.0h;
    layers[2u * pixel_index + 1u] = 0.0h;
    bool has_two_layers = false;
    float3 mirrored_mean = 0.0f;
    // the mirror image moves its own way: the mirrored place, itself moved, seen in the plane of the mirroring surface
    // at the other picture's time (w: 9 there is none to follow)
    colors[6u * pixel_index + 2u] = half4(0.0h, 0.0h, 0.0h, 9.0h);
    colors[6u * pixel_index + 3u] = half4(0.0h);
    if ((seen_here.w & SEEN_MIRROR) && lost_cause < 4.25f) {
        uint2 mirrored_entry = reinterpret_cast<device const uint2*>(seen + size.x * size.y)[pixel_index];
        uint mirrored_index = mirrored_entry.x & 0xffffu;
        uint4 mirror_hit = mirror_hits[pixel_index];
        float2 image_pixels[2];
        float image_depths[2];
        bool is_known = true;
        float across_picture =
            (pixel_middle.x + camera_samples[middle_sample].pixel_offset_lamp_and_lobe_numbers.x) / float(frame.width) -
                0.5f,
              up_picture = 0.5f - (pixel_middle.y +
                  camera_samples[middle_sample].pixel_offset_lamp_and_lobe_numbers.y) / float(frame.height);
        float3 direction = normalize(
                   camera_samples[middle_sample].to_picture_middle.xyz +
                   across_picture * camera_samples[middle_sample].picture_width_vector.xyz +
                   up_picture * camera_samples[middle_sample].picture_height_vector.xyz
               ),
               image_places[3];
        InstanceRecord object = objects[mirror_hit.z];
        MeshRecord mesh = meshes[object.mesh_index];
        uint first_index = mesh.first_index + mirror_hit.w * 3u;
        float3 local_a = float3(positions[mesh.first_vertex + indices[first_index]]),
               local_b = float3(positions[mesh.first_vertex + indices[first_index + 1u]]),
               local_c = float3(positions[mesh.first_vertex + indices[first_index + 2u]]), mirrored_local = 0.0f;
        if (mirrored_index != 0xffffu) {
            InstanceRecord mirrored_object = objects[mirrored_index];
            MeshRecord mirrored_mesh = meshes[mirrored_object.mesh_index];
            uint first_mirrored_index = mirrored_mesh.first_index + mirror_hit.x * 3u;
            float2 bary = unpack_unorm2x16_to_float(mirror_hit.y);
            float3 mirrored_corner = float3(positions[mirrored_mesh.first_vertex + indices[first_mirrored_index]]);
            mirrored_local = mirrored_corner +
                (float3(positions[mirrored_mesh.first_vertex + indices[first_mirrored_index + 1u]]) - mirrored_corner) *
                    bary.x +
                (float3(positions[mirrored_mesh.first_vertex + indices[first_mirrored_index + 2u]]) - mirrored_corner) *
                    bary.y;
        }
        // (another mesh of the same faces, as `place_there` follows it)
        float2 mirrored_bary = mirrored_index != 0xffffu ? unpack_unorm2x16_to_float(mirror_hit.y) : float2(0.0f);
        bool is_lost = false, is_unsure = false;
        float3 way_to_sky = 0.0f;
        for (uint picture_index = 0; picture_index < 3u; ++picture_index) {
            InstanceRecord mirror_object = picture_index == 0u ? objects[mirror_hit.z]
                : picture_index == 1u                   ? objects_before[mirror_hit.z]
                                                         : objects_after[mirror_hit.z];
            float3 mirror_corner = place_there(
                       mirror_object, object.mesh_index, mirror_hit.w, float2(0.0f), local_a, positions, indices,
                       meshes,
                       is_lost,
                       is_unsure
                   ),
                   mirror_normal = normalize(cross(
                       place_there(
                           mirror_object, object.mesh_index, mirror_hit.w, float2(1.0f, 0.0f), local_b, positions,
                           indices,
                           meshes,
                           is_lost, is_unsure
                       ) - mirror_corner,
                       place_there(
                           mirror_object, object.mesh_index, mirror_hit.w, float2(0.0f, 1.0f), local_c, positions,
                           indices,
                           meshes,
                           is_lost, is_unsure
                       ) - mirror_corner
                   ));
            if (mirrored_index == 0xffffu) {
                if (picture_index == 0u) way_to_sky = reflect(direction, mirror_normal);
                image_places[picture_index] =
                    cameras[picture_index].place.xyz + reflect(way_to_sky, mirror_normal) * 1e5f;
            } else {
                float3 mirrored_place = place_there(
                    picture_index == 0u       ? objects[mirrored_index]
                        : picture_index == 1u ? objects_before[mirrored_index]
                                               : objects_after[mirrored_index],
                    objects[mirrored_index].mesh_index, mirror_hit.x, mirrored_bary, mirrored_local, positions, indices,
                    meshes, is_lost, is_unsure
                );
                image_places[picture_index] =
                    mirrored_place - 2.0f * dot(mirrored_place - mirror_corner, mirror_normal) * mirror_normal;
            }
        }
        is_known = is_known && !is_lost;
        is_doubtful = is_doubtful || is_unsure;
        float image_depth;
        float2 image_now = pixel_of_place(cameras[0], image_places[0], size, image_depth);
        for (uint side_index = 0; side_index < 2u; ++side_index) {
            image_pixels[side_index] =
                pixel_middle + pixel_of_place(
                    cameras[side_index + 1u], image_places[side_index + 1u], size, image_depths[side_index]
                ) - image_now;
            is_known = is_known && image_depths[side_index] > frame.clip_start && all(
                image_pixels[side_index] >= 0.0f
            ) &&
                all(image_pixels[side_index] <= picture_limits);
        }
        // (the image moves more than a pixel otherwise than what mirrors it: that the two pictures agree at one place
        // proves less, the stricter limits hold)
        if (!(seen_here.w & SEEN_PANE) && !is_doubtful &&
            (!is_known ||
             max(max(abs(image_pixels[0].x - pixel_before.x), abs(image_pixels[0].y - pixel_before.y)),
                 max(abs(image_pixels[1].x - pixel_after.x), abs(image_pixels[1].y - pixel_after.y))) > 1.0f))
            colors[6u * pixel_index + 1u].w += 4.0h;
        // (the edge of something half clear in the mirror image: it moves in its own way, as `is_at_edge`)
        if (!must_draw)
            for (int y = -1; y <= 1; ++y)
                for (int x = -1; x <= 1; ++x) {
                    int2 neighbour = clamp(int2(pixel) + int2(x, y), int2(0), int2(size) - 1);
                    uint neighbour_index = uint(neighbour.y) * size.x + uint(neighbour.x);
                    if ((seen[neighbour_index].w & SEEN_MIRROR) &&
                        ((reinterpret_cast<device const uint2*>(seen +
                            size.x * size.y)[neighbour_index].x ^ mirrored_entry.x) >>
                         16)) {
                        must_draw = true;
                        lost_cause = 3.0f;
                    }
                }
        // the panes behind the first one show each mirrored thing again, a little beside it, where the first pane
        // mirrors something else: up to 30 pixels round a thing that would move more than a pixel otherwise than this
        // one (its distance tells) the glass is drawn
        if (!must_draw && is_known && (seen_here.w & SEEN_PANE)) {
            float3 way_to_image = image_places[0] - cameras[0].place.xyz;
            way_to_image /= dot(way_to_image, cameras[0].forward.xyz);
            for (int y = -30; y <= 30 && !must_draw; y += 6)
                for (int x = -30; x <= 30; x += 6) {
                    int2 neighbour = int2(pixel) + int2(x, y);
                    if (any(neighbour < 0) || any(neighbour >= int2(size))) continue;
                    uint neighbour_index = uint(neighbour.y) * size.x + uint(neighbour.x);
                    if (!(seen[neighbour_index].w & SEEN_MIRROR)) continue;
                    uint2 other_entry = reinterpret_cast<device const uint2*>(seen + size.x * size.y)[neighbour_index];
                    if (other_entry.x == mirrored_entry.x) continue;
                    float3 other_image = cameras[0].place.xyz + way_to_image * min(as_type<float>(other_entry.y), 1e5f);
                    float unused_depth;
                    float2 apart_before = pixel_middle + pixel_of_place(cameras[1], other_image, size, unused_depth) -
                        image_now - image_pixels[0],
                           apart_after = pixel_middle + pixel_of_place(cameras[2], other_image, size, unused_depth) -
                        image_now - image_pixels[1];
                    if (max(max(abs(apart_before.x), abs(apart_before.y)),
                            max(abs(apart_after.x), abs(apart_after.y))) > 1.0f) {
                        must_draw = true;
                        lost_cause = 3.0f;
                        break;
                    }
                }
        }
        // (each motion only where the other layer still shows the same object at that place: a bar behind the pane, a
        // trunk in the mirror image is never read past)
        if (!must_draw && mirrors_same_at(seen_before, pixel_before, size, mirrored_entry.x) &&
            mirrors_same_at(seen_after, pixel_after, size, mirrored_entry.x))
            colors[6u * pixel_index + 1u].w += 2.0h;
        // The two layers of the finished pictures, each at its own place: then neither has to know of the other.
        // Written as the pixel's colour with the one layer from the picture before or after and the other their mean.
        if ((group_settings.rule_bits & 1u) && is_known && !must_draw && (seen_here.w & SEEN_PANE) &&
            image_depth > frame.clip_start &&
            mirrors_same_near(seen_before, image_pixels[0], size, mirrored_entry.x, image_depths[0]) &&
            mirrors_same_near(seen_after, image_pixels[1], size, mirrored_entry.x, image_depths[1])) {
            // (the finest detail comes from the finished picture itself, read as it was seen; the layers only say how
            // that colour changes when another mirror image lies over it)
            has_two_layers = true;
            float3 behind_before, behind_after, old_image_before, old_image_after;
            read_both_layers(layers_before, pixel_before, size, has_two_layers, behind_before, old_image_before);
            read_both_layers(layers_after, pixel_after, size, has_two_layers, behind_after, old_image_after);
            float3 image_before = read_layer(layers_before, 1u, image_pixels[0], size, has_two_layers),
                   image_after = read_layer(layers_after, 1u, image_pixels[1], size, has_two_layers);
            if (has_two_layers) {
                float3 behind_mean = mix(behind_before, behind_after, settings.time_share),
                       color_before = read_picture(picture_before, pixel_before, size),
                       color_after = read_picture(picture_after, pixel_after, size);
                mirrored_mean = mix(image_before, image_after, settings.time_share);
                colors[6u * pixel_index] = half4(
                    half3(
                        color_before +
                        (view_transform(frame, color_table, behind_before + mirrored_mean) -
                         view_transform(frame, color_table, behind_before + old_image_before)) *
                            255.0f
                    ),
                    half(0.4f * detail_lost(pixel_before))
                );
                colors[6u * pixel_index + 1u] = half4(
                    half3(
                        color_after +
                        (view_transform(frame, color_table, behind_after + mirrored_mean) -
                         view_transform(frame, color_table, behind_after + old_image_after)) *
                            255.0f
                    ),
                    half(detail_lost(pixel_after) + (is_doubtful ? 4.0f : 0.0f) + 8.0f)
                );
                colors[6u * pixel_index + 2u] = half4(
                    half3(view_transform(frame, color_table, behind_mean + image_before) * 255.0f),
                    half(0.4f * detail_lost(image_pixels[0]))
                );
                colors[6u * pixel_index + 3u] = half4(
                    half3(view_transform(frame, color_table, behind_mean + image_after) * 255.0f),
                    half(detail_lost(image_pixels[1]))
                );
                // (for the pictures between this one and its neighbours: each layer more from the one read nearer to
                // its pixels' middles)
                float2 weights_behind = float2(detail_lost(pixel_before), detail_lost(pixel_after)),
                       weights_of_image = float2(detail_lost(image_pixels[0]), detail_lost(image_pixels[1])),
                       time_shares = float2(1.0f - settings.time_share, settings.time_share);
                weights_behind = time_shares / (0.15f + weights_behind);
                weights_of_image = time_shares / (0.15f + weights_of_image);
                layers[2u * pixel_index] = half4(
                    half3(
                        (sqrt(behind_before) * weights_behind.x + sqrt(behind_after) * weights_behind.y) /
                        (weights_behind.x + weights_behind.y)
                    ),
                    1.0h
                );
                layers[2u * pixel_index + 1u] = half4(
                    half3(
                        (sqrt(image_before) * weights_of_image.x + sqrt(image_after) * weights_of_image.y) /
                        (weights_of_image.x + weights_of_image.y)
                    ),
                    1.0h
                );
            }
        }
        // (for REEVEE_TW_ONLY=5)
        if (!has_two_layers && (seen_here.w & SEEN_PANE))
            colors[6u * pixel_index + 3u].x = !is_known                                                    ? 1.0h
                : must_draw                                                                                 ? 2.0h
                : !mirrors_same_near(seen_before, image_pixels[0], size, mirrored_entry.x, image_depths[0]) ? 3.0h
                : !mirrors_same_near(seen_after, image_pixels[1], size, mirrored_entry.x, image_depths[1])  ? 4.0h
                                                                                                            : 5.0h;
        // (nor may a highlight lie there that is not here, or one here that is not there)
        bool has_other_highlight = false;
        if (!has_two_layers && is_known && !must_draw) {
            uint pixel_count = size.x * size.y;
            int2 nearest_before = clamp(int2(floor(image_pixels[0])), int2(0), int2(size) - 1),
                 nearest_after = clamp(int2(floor(image_pixels[1])), int2(0), int2(size) - 1);
            has_other_highlight =
                abs(highlights_of(seen, pixel_count)[pixel_index] -
                    mix(highlights_of(
                            seen_before, pixel_count
                        )[uint(nearest_before.y) * size.x + uint(nearest_before.x)],
                        highlights_of(seen_after, pixel_count)[uint(nearest_after.y) * size.x + uint(nearest_after.x)],
                        settings.time_share)) > 4.0f;
        }
        if (!has_two_layers && is_known && !must_draw && !has_other_highlight && image_depth > frame.clip_start &&
            shows_same_at(seen_before, image_pixels[0], size, seen_here) &&
            shows_same_at(seen_after, image_pixels[1], size, seen_here) &&
            mirrors_same_near(seen_before, image_pixels[0], size, mirrored_entry.x, image_depths[0]) &&
            mirrors_same_near(seen_after, image_pixels[1], size, mirrored_entry.x, image_depths[1])) {
            colors[6u * pixel_index + 2u] = half4(
                half3(read_picture(picture_before, image_pixels[0], size)), half(0.4f * detail_lost(image_pixels[0]))
            );
            colors[6u * pixel_index + 3u] =
                half4(half3(read_picture(picture_after, image_pixels[1], size)), half(detail_lost(image_pixels[1])));
        }
    }
    if (!has_two_layers) {
        colors[6u * pixel_index] = half4(
            half3(read_picture(picture_before, pixel_before, size)),
            must_draw ? half(lost_cause) : half(0.4f * detail_lost(pixel_before))
        );
        colors[6u * pixel_index + 1u].rgb = half3(read_picture(picture_after, pixel_after, size));
    }
    // the group's own ends, read once and not by way of pictures already read (w: 9 not to be had)
    colors[6u * pixel_index + 4u] = half4(0.0h, 0.0h, 0.0h, 9.0h);
    colors[6u * pixel_index + 5u] = half4(0.0h);
    if (group_settings.compares_ends && !must_draw && !has_no_ends) {
        float depth_first, depth_last;
        float2 pixel_first = pixel_of_place(cameras[3], place_first, size, depth_first) + to_middle,
               pixel_last = pixel_of_place(cameras[4], place_last, size, depth_last) + to_middle;
        if (depth_first > frame.clip_start && depth_last > frame.clip_start && all(pixel_first >= 0.0f) &&
            all(pixel_first <= picture_limits) && all(pixel_last >= 0.0f) && all(pixel_last <= picture_limits) &&
            shows_same_near(seen_first, pixel_first, size, seen_here.x, depth_first) &&
            shows_same_near(seen_last, pixel_last, size, seen_here.x, depth_last)) {
            if (has_two_layers) {
                bool is_usable = true;
                float3 behind_first, behind_last, image_first, image_last;
                read_both_layers(layers_first, pixel_first, size, is_usable, behind_first, image_first);
                read_both_layers(layers_last, pixel_last, size, is_usable, behind_last, image_last);
                if (is_usable) {
                    colors[6u * pixel_index + 4u] = half4(
                        half3(
                            read_picture(picture_first, pixel_first, size) +
                            (view_transform(frame, color_table, behind_first + mirrored_mean) -
                             view_transform(frame, color_table, behind_first + image_first)) *
                                255.0f
                        ),
                        half(detail_lost(pixel_first))
                    );
                    colors[6u * pixel_index + 5u] = half4(
                        half3(
                            read_picture(picture_last, pixel_last, size) +
                            (view_transform(frame, color_table, behind_last + mirrored_mean) -
                             view_transform(frame, color_table, behind_last + image_last)) *
                                255.0f
                        ),
                        half(detail_lost(pixel_last))
                    );
                }
            } else {
                colors[6u * pixel_index + 4u] =
                    half4(half3(read_picture(picture_first, pixel_first, size)), half(detail_lost(pixel_first)));
                colors[6u * pixel_index + 5u] =
                    half4(half3(read_picture(picture_last, pixel_last, size)), half(detail_lost(pixel_last)));
            }
        }
    }
}
#endif
