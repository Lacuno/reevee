// When things move, most points keep their light. `light_touch` finds the others: it sends each point's own rays
// against the changed objects alone, before and after the change. In: the points and both states. Out: a byte a point,
// which passes must run again for it. Runs once for each scene state of light that differs from the shot's base frame.

// Does a change reach a light point? The point's own fixed directions (the very rays that its passes trace) are traced
// against the changed objects alone, in the base frame (`structure_before`) and in this one (`structure_after`);
// `structure_of_rest` holds everything that did not change. Result: 1 its sky light or validity changes (pass 0), 2 its
// bounce rays meet a change (pass 1), 4 the direct sun or a lamp on it changes, 16 something near by changed. This is a
// test and no bound: a ray that meets the same surface in both states, or whose changed hit lies behind an unchanged
// solid surface, changes nothing.
// The mask's bit for objects whose materials changed (beside their indirect bits).
#define MASK_CHANGED 64u

// The box of the changed triangles. box_low_and_ray_reach.w: how far along a bounce ray they are looked for.
// box_high_and_least_ray_share.w: the part of a point's rays that must meet them (0: one ray is enough).
struct ChangeTestParameters {
    float4 box_low_and_ray_reach, box_high_and_least_ray_share;
    uint rays_of_first_set, rays_of_second_set, some_let_light_through, some_change_material;
};

inline bool is_apart(float first_distance, float second_distance) {
    return abs(first_distance - second_distance) > 1e-4f * (1.0f + min(first_distance, second_distance));
}
#if ZN_PART != 1
kernel void light_touch(
    uint point_index [[thread_position_in_grid]], instance_acceleration_structure structure_of_rest [[buffer(0)]],
    device const packed_float3* positions [[buffer(1)]], device const packed_float3* normals [[buffer(2)]],
    device const uint* indices [[buffer(4)]], device const MeshRecord* meshes [[buffer(6)]],
    device const InstanceRecord* objects [[buffer(7)]], constant FrameRecord& frame [[buffer(13)]],
    constant ChangeTestParameters& change_test [[buffer(14)]],
    instance_acceleration_structure structure_before [[buffer(15)]],
    instance_acceleration_structure structure_after [[buffer(16)]],
    instance_acceleration_structure structure_of_both [[buffer(3)]], device const uint4* points [[buffer(17)]],
    constant uint2& range [[buffer(19)]],
    // (those of `structure_of_rest`)
    device const uint2* triangle_grids [[buffer(11)]], device const uint* first_geometry [[buffer(20)]],
    device const uint* object_of_geometry [[buffer(21)]], device const LampRecord* lamps [[buffer(22)]],
    device const half4* base_light [[buffer(12)]], device uchar* change_reach_bits_of_point [[buffer(18)]],
    device const uint* chosen_points [[buffer(27)]]
) {
    point_index += range.x;
    if (point_index >= range.y) return;
    // (the points that something looks up, `light_need`; the result is 0 for the others)
    point_index = chosen_points[point_index];
    uint4 point = points[point_index];
    if (point.x == 0xffffffffu) return;
    // a copy follows its point (the program adds it to the lists)
    if (frame.ray_halvings_of_unseen != 0u && !(point.x & POINT_SEEN) && (point.x & POINT_COPIES) &&
        fmod(float(base_light[copied_point(point_index, point)].w), 2.0f) > 0.5f)
        return;
    InstanceRecord object = objects[OBJECT_OF_POINT(point.x)];
    MeshRecord mesh = meshes[object.mesh_index];
    float3 place, normal, face_normal;
    float spacing;
    place_of_point(
        object, mesh, point, positions, normals, indices, frame.nearness_limit, place, normal, face_normal, spacing
    );
    if (!all(isfinite(normal))) return;
    if (!all(isfinite(face_normal))) face_normal = normal;
    Scene scene = {positions,      normals, nullptr, indices,        nullptr,
                   meshes,         objects, nullptr, nullptr,        nullptr,
                   triangle_grids, nullptr, &frame,  first_geometry, object_of_geometry,
                   nullptr,        nullptr, nullptr, nullptr,        nullptr,
                   nullptr,        0u};
    // (a changed object's own points are listed in any case: src/render/light_reach.rs)
    float ray_start_lift = lift_out_of_skin(
        structure_of_rest, scene, OBJECT_OF_POINT(point.x), point, place, face_normal, 2e-4f + 4e-6f * length(place)
    );
    float3 box_low = change_test.box_low_and_ray_reach.xyz, box_high = change_test.box_high_and_least_ray_share.xyz;
    uint change_reach_bits = 0;
    // the validity rays (32 a side, 0.5 m), both sides: the point may turn over
    float3 gap_to_box = max(max(box_low - place, place - box_high), 0.0f);
    if (dot(gap_to_box, gap_to_box) < 0.26f) {
        for (int side_index = 0; side_index < 2 && !change_reach_bits; ++side_index) {
            float3 side_normal = side_index ? -normal : normal,
                side_face_normal = side_index ? -face_normal : face_normal;
            float3 tangent =
                       abs(side_normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), side_normal)) : float3(1, 0, 0),
                   bitangent = cross(side_normal, tangent);
            float3 origin = place + side_face_normal * ray_start_lift;
            for (uint ray_index = 0; ray_index < 32u; ++ray_index) {
                float3 direction = direction_of_ray(ray_index, 32, tangent, bitangent, side_normal);
                if (dot(direction, side_face_normal) <= 0.0f ||
                    !does_ray_meet_box(origin, direction, box_low, box_high, 0.5f) ||
                    distance_to_hit(
                        structure_of_both, origin, direction, 0.5f, MASK_INDIRECT_OPAQUE, true
                    ) == NO_HIT_DISTANCE)
                    continue;
                if (is_apart(
                        distance_to_hit(structure_before, origin, direction, 0.5f, MASK_INDIRECT_OPAQUE, false),
                        distance_to_hit(structure_after, origin, direction, 0.5f, MASK_INDIRECT_OPAQUE, false)
                    )) {
                    change_reach_bits = 1u;
                    break;
                }
            }
        }
    }
    if (float(base_light[point_index].w) >= 2.0f) {
        normal = -normal;
        face_normal = -face_normal;
    }
    float3 origin = place + face_normal * ray_start_lift;
    float3 tangent = abs(normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), normal)) : float3(1, 0, 0),
           bitangent = cross(normal, tangent);
    turn_directions(point_index, point, frame, tangent, bitangent);
    // (The rays of a big cell start all over it. A change that close may open or close one of those spots: then all is
    // computed anew.)
    CellSpots spots = spots_of_cell(
        object, mesh, point, positions, indices, frame, place, face_normal, ray_start_lift, spacing
    );
    float cell_reach = spots.is_spread
        ? 0.5f * (length(spots.cell_edge_a) + length(spots.cell_edge_b)) + ray_start_lift : 0.0f;
    if (spots.is_spread) {
        if (dot(gap_to_box, gap_to_box) < (cell_reach + spots.needed_free_height) *
            (cell_reach + spots.needed_free_height))
            for (uint spot_index = 0; spot_index < SPOTS_PER_CELL && (change_reach_bits & 3u) != 3u; ++spot_index) {
                float3 spot_shift = shift_in_cell(spots, spot_index);
                if (is_spot_open(structure_before, spots, spot_shift) != is_spot_open(structure_after, spots,
                    spot_shift))
                    change_reach_bits |= 3u;
            }
    }
    // the box wholly behind the surface: no ray of the half space can meet it
    if (dot(select(box_low, box_high, face_normal > 0.0f) - place, face_normal) > 0.0f) {
        for (int ray_set = 0; ray_set < 2; ++ray_set) {
            uint ray_count = rays_of_point(
                     ray_set ? change_test.rays_of_second_set : change_test.rays_of_first_set, uint(ray_set), point,
                     frame
                 ),
                 result_bit = ray_set ? 2u : 1u;
            if (change_reach_bits & result_bit) continue;
            // (Also for what no camera sees: without it the dark end of a brace beside a glowing beam kept the base
            // scene state's light. Sky seen through a new gap matters at any distance: in a dark room one ray is much
            // of the light.)
            float ray_reach = ray_set ? change_test.box_low_and_ray_reach.w : NO_HIT_DISTANCE;
            // (A bounce that one ray in 128 sees is under 1 %. A point close to the camera has four times the rays for
            // a smooth picture; whether anything changed for it a quarter of them tells as well as at any other point.)
            uint ray_step = ray_set          ? (frame.ray_halvings_of_unseen != 0u ? 2u : 1u)
                : (point.z & 0x80000000u) ? RAYS_WHEN_CLOSE(0u)
                                          : 1u;
            uint most_ignored = uint(
                change_test.box_high_and_least_ray_share.w * float(ray_count / ray_step)
            ), met_count = 0u;
            for (uint ray_index = 0; ray_index < ray_count; ray_index += ray_step) {
                float3 direction = direction_of_ray(ray_index, ray_count, tangent, bitangent, normal);
                // (first the cheap test: from anywhere in the cell)
                if (dot(direction, face_normal) <= 0.0f ||
                    (spots.is_spread &&
                     !does_ray_meet_box(place, direction, box_low - cell_reach, box_high + cell_reach, ray_reach)))
                    continue;
                if (spots.is_spread) origin =
                    start_in_cell(structure_of_rest, spots, ray_index) + face_normal * ray_start_lift;
                if (!does_ray_meet_box(origin, direction, box_low, box_high, ray_reach)) continue;
                // most rays end here: they meet no changed triangle, or an unchanged solid one first (for the sky
                // light: any)
                float first_change = distance_to_hit(
                    structure_of_both, origin, direction, ray_reach, MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR,
                    ray_set == 0
                );
                if (first_change == NO_HIT_DISTANCE ||
                    distance_to_hit(
                        structure_of_rest, origin, direction, ray_set == 0 ? NO_HIT_DISTANCE : first_change,
                        MASK_INDIRECT_OPAQUE, true
                    ) < NO_HIT_DISTANCE)
                    continue;
                float solid_before =
                          distance_to_hit(
                              structure_before, origin, direction, NO_HIT_DISTANCE, MASK_INDIRECT_OPAQUE, false
                          ),
                      solid_after =
                          distance_to_hit(
                              structure_after, origin, direction, NO_HIT_DISTANCE, MASK_INDIRECT_OPAQUE, false
                          );
                float nearest_solid = min(solid_before, solid_after), clear_before = NO_HIT_DISTANCE,
                    clear_after = NO_HIT_DISTANCE,
                      changed_material = NO_HIT_DISTANCE;
                bool shows_new_material = false, has_clear_change = false;
                if (change_test.some_let_light_through) {
                    clear_before =
                        distance_to_hit(structure_before, origin, direction, nearest_solid, MASK_INDIRECT_CLEAR, false);
                    clear_after =
                        distance_to_hit(structure_after, origin, direction, nearest_solid, MASK_INDIRECT_CLEAR, false);
                    has_clear_change = is_apart(clear_before, clear_after) ||
                        (change_test.some_change_material && min(clear_before, clear_after) < NO_HIT_DISTANCE);
                }
                if (change_test.some_change_material && ray_set) {
                    changed_material =
                        min(distance_to_hit(structure_before, origin, direction, NO_HIT_DISTANCE, MASK_CHANGED, false),
                            distance_to_hit(structure_after, origin, direction, NO_HIT_DISTANCE, MASK_CHANGED, false));
                    shows_new_material =
                        changed_material < NO_HIT_DISTANCE && changed_material <= nearest_solid * 1.0001f + 1e-4f;
                }
                if (ray_set == 0) {
                    if ((has_clear_change || (solid_before < NO_HIT_DISTANCE) != (solid_after < NO_HIT_DISTANCE)) &&
                        ++met_count > most_ignored) {
                        change_reach_bits |= result_bit;
                        break;
                    }
                } else if (is_apart(solid_before, solid_after) || has_clear_change || shows_new_material) {
                    if (distance_to_hit(
                            structure_of_rest, origin, direction,
                            min(nearest_solid, min3(clear_before, clear_after, changed_material)), MASK_INDIRECT_OPAQUE,
                            true
                        ) == NO_HIT_DISTANCE &&
                        ++met_count > most_ignored) {
                        change_reach_bits |= result_bit;
                        break;
                    }
                }
            }
        }
    }
    origin = place + face_normal * ray_start_lift;
    // (the rays to small bright surfaces, every fourth)
    uint met_count = 0u, most_ignored = uint(
        change_test.box_high_and_least_ray_share.w * float((frame.bright_place_start_and_count & 0xffffu) / 4u)
    );
    if (point.x & POINT_SEEN)
        for (uint bright_place = point_index & 3u; bright_place < (frame.bright_place_start_and_count & 0xffffu) &&
            !(change_reach_bits & 2u);
             bright_place += 4u) {
            LampRecord lamp = lamps[(frame.bright_place_start_and_count >> 16) + bright_place];
            float3 to_lamp = lamp.center_and_kind.xyz - origin;
            float distance = length(to_lamp) * 0.9999f - 2e-4f;
            float3 direction = normalize(to_lamp);
            if (distance <= 0.0f || dot(normal, direction) <= 0.0f || dot(face_normal, direction) <= 0.0f ||
                !does_ray_meet_box(origin, direction, box_low, box_high, distance))
                continue;
            uint ray_mask = MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR;
            if (distance_to_hit(structure_of_both, origin, direction, distance, ray_mask,
                true) == NO_HIT_DISTANCE) continue;
            bool is_met_before = distance_to_hit(
                structure_before, origin, direction, distance, ray_mask, true
            ) < NO_HIT_DISTANCE,
                 is_met_after = distance_to_hit(
                     structure_after, origin, direction, distance, ray_mask, true
                 ) < NO_HIT_DISTANCE;
            if ((is_met_before != is_met_after || (change_test.some_let_light_through && is_met_before)) &&
                distance_to_hit(
                    structure_of_rest, origin, direction, distance, MASK_INDIRECT_OPAQUE, true
                ) == NO_HIT_DISTANCE &&
                ++met_count > most_ignored)
                change_reach_bits |= 2u;
        }
    // the direct sun and the lamps that the later passes look up
    if (flags_of(frame) & F_SUN) {
        float3 direction = frame.sun_direction.xyz;
        if (dot(normal, direction) > 0.0f && dot(face_normal, direction) > 0.0f &&
            does_ray_meet_box(origin, direction, box_low, box_high, NO_HIT_DISTANCE)) {
            uint ray_mask = MASK_SHADOW_OPAQUE | MASK_SHADOW_CLEAR;
            float distance_before = distance_to_hit(
                structure_before, origin, direction, NO_HIT_DISTANCE, ray_mask, false
            ),
                  distance_after = distance_to_hit(
                      structure_after, origin, direction, NO_HIT_DISTANCE, ray_mask, false
                  );
            if (((distance_before < NO_HIT_DISTANCE) != (distance_after < NO_HIT_DISTANCE) ||
                 (change_test.some_let_light_through && (distance_before < NO_HIT_DISTANCE))) &&
                distance_to_hit(
                    structure_of_rest, origin, direction, NO_HIT_DISTANCE, MASK_SHADOW_OPAQUE, true
                ) == NO_HIT_DISTANCE)
                change_reach_bits |= 4u;
        }
    }
    uint point_hash = point_index * 0x9E3779B9u;
    point_hash ^= point_hash >> 16;
    point_hash *= 0x85EBCA6Bu;
    point_hash ^= point_hash >> 13;
    float2 random = float2(float(point_hash & 0xffffu), float(point_hash >> 16)) * (1.0f / 65536.0f);
    for (uint lamp_index = 0; lamp_index < frame.lamp_count && !(change_reach_bits & 4u); ++lamp_index) {
        LampRecord lamp = lamps[lamp_index];
        if (lamp.slot_area_and_cutoff.z > 0.5f || lamp.side_u_and_shadow.w < 0.5f) continue;
        float3 to_center = lamp.center_and_kind.xyz - origin;
        float lamp_distance = length(to_center);
        float lamp_radius = kind_of_lamp(lamp) < 1.5f
            ? length(lamp.side_u_and_shadow.xyz) + length(lamp.side_v_and_radius.xyz)
                                                      : lamp.side_v_and_radius.w;
        if (dot(face_normal, to_center) < -lamp_radius ||
            !does_ray_meet_box(
                origin, to_center / max(lamp_distance, 1e-6f), box_low - lamp_radius, box_high + lamp_radius,
                lamp_distance + lamp_radius
            ))
            continue;
        for (uint lamp_place = 0; lamp_place < 2u; ++lamp_place) {
            // the same two places on the lamp as in `light_pass`
            float3 target;
            aim_at_lamp(lamp, place, fract(random + float2(0.7548776662f, 0.5698402910f) * float(lamp_place)), target);
            float3 to_lamp = target - origin;
            float distance = length(to_lamp) * 0.9999f;
            float3 direction = normalize(to_lamp);
            uint ray_mask = MASK_SHADOW_OPAQUE | MASK_SHADOW_CLEAR;
            if (distance_to_hit(structure_of_both, origin, direction, distance, ray_mask,
                true) == NO_HIT_DISTANCE) continue;
            float distance_before = distance_to_hit(structure_before, origin, direction, distance, ray_mask, false),
                  distance_after = distance_to_hit(structure_after, origin, direction, distance, ray_mask, false);
            if (((distance_before < NO_HIT_DISTANCE) != (distance_after < NO_HIT_DISTANCE) ||
                 (change_test.some_let_light_through && (distance_before < NO_HIT_DISTANCE))) &&
                distance_to_hit(
                    structure_of_rest, origin, direction, distance, MASK_SHADOW_OPAQUE, true
                ) == NO_HIT_DISTANCE) {
                change_reach_bits |= 4u;
                break;
            }
        }
    }
    // (something near by changed: nothing of the base frame's pass 0 may be kept)
    float close_by = max(0.51f, cell_reach + spots.needed_free_height);
    if (change_reach_bits != 0u && dot(gap_to_box, gap_to_box) < close_by * close_by) change_reach_bits |= 16u;
    change_reach_bits_of_point[point_index] = uchar(change_reach_bits);
}
#endif
