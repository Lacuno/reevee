// Computes the light at the points, the heaviest kernel of a run. Pass 0 collects the sky, the sun and the lamps; each
// further pass one more bounce, read from the pass before. The directions are the same in every run, so the result is
// too. In: a list of points. Out: light a point (half4) and which lamps are blocked there. Runs at the start of a shot
// and wherever something changes.

#if ZN_PART != 1
#define NO_HIT_DISTANCE 1e20f
#define MOST_BRIGHT_PLACES 4096u // (the same number in src/types.rs)
#ifndef PLACE_STEP_LATER_PASSES
#define PLACE_STEP_LATER_PASSES 4u
#endif
// How densely the places lie at a hit on a small bright surface, per m2, by the cell of the triangle's grid (the table
// comes from src/render/light_bright.rs). 0: none.
inline float density_of_places(thread const Scene& scene, device const uint* place_table, thread const Hit& hit) {
    uint instance_entry = place_table[hit.instance_index];
    if (instance_entry == 0xffffffffu ||
        (instance_entry = place_table[instance_entry + hit.triangle_index]) == 0u) return 0.0f;
    MeshRecord mesh = scene.meshes[scene.objects[hit.instance_index].mesh_index];
    int cells_per_side =
        mesh.has_points_at_vertices ? 1 : int(
            scene.triangle_grids[mesh.first_triangle + hit.triangle_index].y & 0xffffu
        );
    float x = saturate(hit.bary.x) * float(cells_per_side), y = saturate(hit.bary.y) * float(cells_per_side);
    int column = min(int(x), cells_per_side - 1), row = min(int(y), cells_per_side - 1);
    if (column + row > cells_per_side - 1) {
        if (column > row)
            column = cells_per_side - 1 - row;
        else
            row = cells_per_side - 1 - column;
    }
    int is_upper = column + row + 2 <= cells_per_side && x - float(column) + y - float(row) > 1.0f ? 1 : 0;
    return as_type<float>(place_table[instance_entry + uint(row * (2 * cells_per_side - row) + 2 * column + is_upper)]);
}

inline bool does_ray_meet_box(float3 origin, float3 direction, float3 box_low, float3 box_high, float farthest) {
    float3 inverse_direction = 1.0f / select(direction, float3(1e-12f), abs(direction) < 1e-12f);
    float3 to_low = (box_low - origin) * inverse_direction, to_high = (box_high - origin) * inverse_direction;
    float enter_distance = max(
        max3(min(to_low.x, to_high.x), min(to_low.y, to_high.y), min(to_low.z, to_high.z)), 0.0f
    ),
          leave_distance = min(
              min3(max(to_low.x, to_high.x), max(to_low.y, to_high.y), max(to_low.z, to_high.z)), farthest
          );
    return enter_distance <= leave_distance;
}

inline float distance_to_hit(
    instance_acceleration_structure structure, float3 origin, float3 direction, float farthest, uint ray_mask,
    bool any_hit
) {
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(any_hit);
    COUNT_RAYS(9);
    auto result = tracer.intersect(ray(origin, direction, 0.0f, farthest), structure, ray_mask);
    return result.type == intersection_type::none ? NO_HIT_DISTANCE : result.distance;
}

// Pass 0 of a local update takes what it can from the base frame's value, which stands in `light_out`. Two bits of a
// point's number in the list say how. KEEP_FACE: nothing near by changed, so its validity and side stay. KEEP_SKY: nor
// does a sky ray meet the change, so only the sun and the lamps are computed.
#define KEEPS_FACE_BIT 0x40000000u
#define KEEPS_SKY_BIT 0x80000000u
// The light of a lamp whose strength alone changes, at strength 1: pass 1's comes first in its buffer, then what the
// later passes add, in turns (`light_add` puts it to the first).
#define SLOTS_OF_PASS(pass) (((pass) < 2u ? 0u : 1u + ((pass) & 1u)) * frame.lamp_slot_count * frame.point_count)

// Where on the lamps a point looks: the same two places for all points, shifted for each.
inline __attribute__((always_inline)) float2 lamp_place_shift(uint point_index) {
    uint point_hash = point_index * 0x9E3779B9u;
    point_hash ^= point_hash >> 16;
    point_hash *= 0x85EBCA6Bu;
    point_hash ^= point_hash >> 13;
    return float2(float(point_hash & 0xffffu), float(point_hash >> 16)) * (1.0f / 65536.0f);
}

// HAS_COPIES: points that no camera sees copy or take fewer rays. HAS_LAMP_SLOTS: a pipeline of its own for shots with
// lamps whose strength changes. (The other's code stays as it was to the letter, or the last digits move.)
// IS_LIT_BY_EMITTERS: a pipeline of its own too. Where glowing things are what lights a scene, each seen point would
// send a ray to all 1024 places on them, nine tenths of all rays, most of them to places too far or too flat to matter.
// There a point weighs all places first, by what each would give if nothing stood between (no ray), and sends
// `point_splitting` >> 16 rays, spread evenly over that sum.
template <bool HAS_COPIES, bool HAS_LAMP_SLOTS, bool IS_LIT_BY_EMITTERS>
kernel void light_pass(
    uint point_index [[thread_position_in_grid]], instance_acceleration_structure structure [[buffer(0)]],
    device const packed_float3* positions [[buffer(1)]], device const packed_float3* normals [[buffer(2)]],
    device const float2* uvs [[buffer(3)]], device const uint* indices [[buffer(4)]],
    device const ushort* material_slots [[buffer(5)]], device const MeshRecord* meshes [[buffer(6)]],
    device const InstanceRecord* objects [[buffer(7)]], device const uint* material_indices [[buffer(8)]],
    device const MaterialRecord* materials [[buffer(9)]], device const TexArg* textures [[buffer(10)]],
    device const uint2* triangle_grids [[buffer(11)]], device const half4* light_before [[buffer(12)]],
    constant FrameRecord& frame [[buffer(13)]], device const uint4* points [[buffer(17)]],
    device half4* light_out [[buffer(18)]], constant uint2& range [[buffer(19)]],
    device const uint* first_geometry [[buffer(20)]], device const uint* object_of_geometry [[buffer(21)]],
    device const LampRecord* lamps [[buffer(22)]], device const float2* reflectance_table [[buffer(28)]],
    device half4* bounce_slots [[buffer(24)]], device half4* stored_sun [[buffer(26)]],
    device const uint* chosen_points [[buffer(27)]], device const half4* light_two_before [[buffer(29)]],
    device half4* direct_slots [[buffer(14)]], device const float* attribute_values [[buffer(23)]],
    device const uint2* attribute_table [[buffer(25)]], constant float4* graph_parameters [[buffer(30)]],
    device float4* part_sums [[buffer(15)]], instance_acceleration_structure structure_of_both [[buffer(16)]],
    texture2d<float> sky_for_light [[texture(1)]]
) {
    // A short list of points with many rays each leaves most of the GPU idle until its slowest thread is done. There
    // `part_count` threads share a point's rays, and a second run (`gathers_parts`) adds their sums up and finishes the
    // point.
    uint part_count = HAS_COPIES ? max(frame.point_splitting & 0xffu, 1u) : 1u, own_part_index = 0u;
    bool gathers_parts = HAS_COPIES && (frame.point_splitting & 0x100u) != 0u,
        shares_rays = part_count > 1u && !gathers_parts;
    if (shares_rays) {
        own_part_index = point_index % part_count;
        point_index /= part_count;
    }
    uint first_part = point_index * part_count;
    point_index += range.x;
    if (point_index >= range.y) return;
    // a local update runs over a list of points
    bool keeps_sky = false, keeps_face = false;
    if (frame.tolerance_or_is_listed & 1u) {
        point_index = chosen_points[point_index];
        keeps_sky = HAS_COPIES && (point_index & KEEPS_SKY_BIT);
        keeps_face = HAS_COPIES && (point_index & KEEPS_FACE_BIT);
        point_index &= ~(KEEPS_SKY_BIT | KEEPS_FACE_BIT);
    }
    Scene scene = {
        positions,
        normals,
        uvs,
        indices,
        material_slots,
        meshes,
        objects,
        material_indices,
        materials,
        textures,
        triangle_grids,
        light_before,
        &frame,
        first_geometry,
        object_of_geometry,
        lamps,
        reflectance_table,
        stored_sun,
        attribute_values,
        attribute_table,
        graph_parameters,
        frame.attribute_count
    };
    uint4 point = points[point_index];
    // an unused point of a slot (the slot holds the largest of the object's meshes)
    if (point.x == 0xffffffffu) {
        light_out[point_index] = half4(0.0h);
        if (frame.light_pass_index == 0u) {
            stored_sun[point_index] = half4(0.0h);
            for (uint slot_index = 0; slot_index <= frame.lamp_slot_count; ++slot_index)
                direct_slots[slot_index * frame.point_count + point_index] = half4(0.0h);
        }
        for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index) {
            if (HAS_LAMP_SLOTS)
                bounce_slots[SLOTS_OF_PASS(frame.light_pass_index) + slot_index * frame.point_count + point_index] =
                    half4(0.0h);
            else
                bounce_slots[slot_index * frame.point_count + point_index] = half4(0.0h);
        }
        return;
    }
    InstanceRecord object = objects[OBJECT_OF_POINT(point.x)];
    MeshRecord mesh = meshes[object.mesh_index];
    float3 place, normal, face_normal;
    float spacing;
    place_of_point(
        object, mesh, point, positions, normals, indices, frame.nearness_limit, place, normal, face_normal, spacing
    );
    if (!all(isfinite(normal))) {
        light_out[point_index] = half4(0.0h);
        if (frame.light_pass_index == 0u) stored_sun[point_index] = half4(0.0h);
        return;
    }
    if (!all(isfinite(face_normal))) face_normal = normal;
    float ray_start_lift = 2e-4f + 4e-6f * length(place);
    bool is_seen = !HAS_COPIES || (point.x & POINT_SEEN);
    // a copy: its block's point (the computed points of the list ran before); where that one is buried and this one is
    // not, its own light
    uint corners = point_index;
    bool is_copy = !is_seen && (point.x & POINT_COPIES);
#define COPY_CORNER_LIGHT                                                                                              \
    {                                                                                                                  \
        light_out[point_index] = light_out[corners];                                                                   \
        if (frame.light_pass_index == 0u) {                                                                            \
            stored_sun[point_index] = stored_sun[corners];                                                             \
            for (uint slot_index = 0; slot_index <= frame.lamp_slot_count; ++slot_index)                               \
                direct_slots[slot_index * frame.point_count + point_index] =                                           \
                    direct_slots[slot_index * frame.point_count + corners];                                            \
        } else                                                                                                         \
            for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index) {                              \
                if (HAS_LAMP_SLOTS)                                                                                    \
                    bounce_slots[SLOTS_OF_PASS(frame.light_pass_index) + slot_index * frame.point_count + point_index] = \
                        bounce_slots[SLOTS_OF_PASS(frame.light_pass_index) + slot_index * frame.point_count + corners]; \
                else                                                                                                   \
                    bounce_slots[slot_index * frame.point_count + point_index] =                                       \
                        bounce_slots[slot_index * frame.point_count + corners];                                        \
            }                                                                                                          \
        return;                                                                                                        \
    }
    if (is_copy) {
        corners = copied_point(point_index, point);
        if (fmod(float(frame.light_pass_index == 0u ? light_out[corners].w : light_before[corners].w), 2.0f) > 0.5f ||
            (frame.light_pass_index > 0u && fmod(float(light_before[point_index].w), 2.0f) < 0.5f))
            COPY_CORNER_LIGHT
    }
    if (!is_seen && frame.light_pass_index > 1u && frame.light_pass_index == frame.last_pass) {
        light_out[point_index] = light_before[point_index];
        if (HAS_LAMP_SLOTS)
            for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index)
                bounce_slots[SLOTS_OF_PASS(frame.light_pass_index) + slot_index * frame.point_count + point_index] =
                    half4(0.0h);
        return;
    }
    if (HAS_COPIES)
        ray_start_lift = lift_out_of_skin(
            structure, scene, OBJECT_OF_POINT(point.x), point, place, face_normal, ray_start_lift
        );
    uint ray_count = HAS_COPIES ? rays_of_point(frame.ray_count, frame.light_pass_index, point, frame)
                                : frame.ray_count * ((point.z & 0x80000000u)
                                    ? RAYS_WHEN_CLOSE(frame.light_pass_index) : 1u);
    // lamps stored directly: still area lamps without a shadow (exact and smooth)
    float side_flag = 0.0f;
    if (frame.light_pass_index == 0u && keeps_face) {
        side_flag = light_out[point_index].w >= 2.0h ? 2.0f : 0.0f;
        if (side_flag > 0.0f) {
            normal = -normal;
            face_normal = -face_normal;
        }
    }
    if (frame.light_pass_index == 0u) {
        // One-sided meshes: a point whose side is closed all round within 0.5 m while the other side is open faces into
        // its solid (a skin turned inside out, even where the mesh is not a clean closed shell): use the other side.
        // Then the validity: a point whose near surroundings (within the grid spacing) are mostly closed is buried
        // (under a lap, inside another solid) and never bleeds into its neighbours.
        if (!keeps_face && !mesh.is_two_sided &&
            closed_share(structure, place + face_normal * ray_start_lift, normal, face_normal, 0.5f) >= 0.95f &&
            closed_share(structure, place - face_normal * ray_start_lift, -normal, -face_normal, 0.5f) <= 0.5f) {
            normal = -normal;
            face_normal = -face_normal;
            side_flag = 2.0f;
        }
        float3 origin = place + face_normal * ray_start_lift;
        // (A moved point stands in the open right beside a wall: in a room's corner three sides close 3/4 of its view.
        // It is looked at over 10 cm at least, or the 6 mm between a sheet and the wool behind it would count as open.)
        bool is_moved = point.w > 0xffu;
        float valid_share = keeps_face ? fmod(float(light_out[point_index].w), 2.0f)
            : closed_share(
                  structure, origin, normal, face_normal, reach_of_burying(spacing, frame.nearness_limit, is_moved)
              ) <= (is_moved ? 0.85f : 0.7f)
            ? 1.0f
            : 0.0f;
        if (is_copy && valid_share == 0.0f) COPY_CORNER_LIGHT
        float3 tangent = abs(normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), normal)) : float3(1, 0, 0);
        float3 bitangent = cross(normal, tangent);
        if (HAS_COPIES) turn_directions(point_index, point, frame, tangent, bitangent);
        float3 sum = float3(0.0f);
        CellSpots spots =
            spots_of_cell(object, mesh, point, positions, indices, frame, place, face_normal, ray_start_lift, spacing);
        for (uint ray_index = own_part_index, end_ray = (ray_count + SPOTS_PER_CELL - 1u) & ~(SPOTS_PER_CELL - 1u);
             ray_index < (gathers_parts || keeps_sky ? 0u : end_ray); ray_index += part_count) {
            uint ray = ray_of_index(ray_index);
            if (ray >= ray_count) continue;
            float3 direction = direction_of_ray(ray, ray_count, tangent, bitangent, normal);
            if (dot(direction, face_normal) <= 0.0f) continue;
            float3 passed_light = transmittance(
                structure, scene, spots.is_spread
                    ? start_in_cell(structure, spots, ray) + face_normal * ray_start_lift : origin,
                direction, INFINITY, MASK_INDIRECT_OPAQUE, MASK_INDIRECT_CLEAR
            );
            if (max3(passed_light.x, passed_light.y, passed_light.z) > 0.0f)
                sum += passed_light * sky_of_other_rays(scene, sky_for_light, direction);
        }
        if (shares_rays) {
            part_sums[first_part + own_part_index] = float4(sum, 0.0f);
            return;
        }
        if (gathers_parts)
            for (uint part_index = 0; part_index < part_count; ++part_index)
                sum += part_sums[first_part + part_index].rgb;
        float3 stored_directly = float3(0.0f);
        for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index)
            if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f)
                stored_directly += light_of_area(place, normal, lamps[lamp_index]);
        if (!keeps_sky)
            light_out[point_index] = half4(
                float4(sum * (PI / float(ray_count)) + stored_directly, valid_share + side_flag)
            );
        // the direct sun here, for the lookups of the later passes (they then need no shadow ray per ray)
        float3 direct_light = float3(0.0f);
        if (flags_of(frame) & F_SUN) {
            float cos_sun = dot(normal, frame.sun_direction.xyz);
            if (cos_sun > 0.0f && dot(face_normal, frame.sun_direction.xyz) > 0.0f)
                direct_light = frame.sun_irradiance.rgb * cos_sun *
                    transmittance(structure, scene, origin, frame.sun_direction.xyz, INFINITY, MASK_SHADOW_OPAQUE,
                                  MASK_SHADOW_CLEAR);
        }
        // And the direct light of the traced lamps (area lamps with a shadow or a change, points and spots; not those
        // with a slot): two places on each lamp (a fixed R2 pair, shifted per point), for the same lookups. The slot
        // after the last one keeps the lamps' own sum and which of them are blocked.
        uint blocked_lamp_bits = 0u;
        // (several lamps in one slot: added up in full precision, rounded once)
        float3 lamps_light = float3(0.0f), slot_light = float3(0.0f);
        if (!(flags_of(frame) & F_TRACE_SUN_AT_BOUNCES)) {
            float2 lamp_shift = lamp_place_shift(point_index);
            uint2 spots_known = 0u, spots_free = 0u;
            for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index) {
                LampRecord lamp = lamps[lamp_index];
                if (lamp.slot_area_and_cutoff.z > 0.5f) continue;
                float3 lamp_light = float3(0.0f);
                for (uint lamp_place = 0; lamp_place < 2u; ++lamp_place) {
                    float2 random = fract(lamp_shift + float2(0.7548776662f, 0.5698402910f) * float(lamp_place));
                    float3 to_lamp;
                    float has_highlight;
                    lamp_light += 0.5f *
                        light_of_lamp(structure, scene, lamp, place, normal, face_normal, ray_start_lift, random,
                            to_lamp,
                                      has_highlight);
                }
                // blocked: neither these two places nor the lamp's four corners send anything here
                if (is_seen && lamp_index < 16u && lamp.side_u_and_shadow.w > 0.5f &&
                    max3(lamp_light.x, lamp_light.y, lamp_light.z) <= 0.0f) {
                    bool is_blocked = true;
                    // (Where nothing near by changed, a lamp that was blocked in the base frame still is along every
                    // ray that meets no change. And no ray to where the lamp does not shine from or the face does not
                    // look to.)
                    bool was_blocked = keeps_face &&
                        (uint(((device const ushort4*)
                                   direct_slots)[frame.lamp_slot_count * frame.point_count + point_index]
                                  .w) &
                         (1u << lamp_index));
                    bool is_one_sided = kind_of_lamp(lamp) < 1.5f;
#define GETS_NO_LIGHT(from, to_target, distance)                                                                       \
    (dot(to_target, face_normal) <= 0.0f || (is_one_sided && dot(to_target, lamp.direction_and_cone.xyz) >= 0.0f) ||   \
     (was_blocked &&                                                                                                   \
      (!does_ray_meet_box(from, to_target / distance, frame.changed_box_low.xyz, frame.changed_box_high.xyz, distance) || \
       distance_to_hit(                                                                                                \
           structure_of_both, from, to_target / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE | MASK_SHADOW_CLEAR, true \
       ) == NO_HIT_DISTANCE)))
                    for (uint corner_index = 0; corner_index < 4u && is_blocked; ++corner_index) {
                        float3 target;
                        aim_at_lamp(lamp, place, LAMP_TEST_POINTS[corner_index], target);
                        float3 to_target = target - origin;
                        float distance = length(to_target);
                        if (distance > 1e-6f && !GETS_NO_LIGHT(origin, to_target, distance)) {
                            float3 passed_light = transmittance(
                                structure, scene, origin, to_target / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE,
                                MASK_SHADOW_CLEAR
                            );
                            is_blocked = max3(passed_light.x, passed_light.y, passed_light.z) <= 1e-3f;
                        }
                    }
                    // Nor from anywhere in the cells round it. Beside a tape on a window's reveal a lamp came through a
                    // slit between the points: its light was missing in whole cells, and half the pixels, whose first
                    // ray had met it, had it (a screen of dots).
                    if (spots.is_spread)
                        for (uint cell_place = 0; cell_place < 48u && is_blocked; ++cell_place) {
                            float3 cell_shift = 2.0f * shift_in_cell(spots, cell_place);
                            float3 target;
                            aim_at_lamp(
                                lamp, place,
                                fract(float2(0.5f) + float2(0.8191725134f, 0.6710436067f) * float(cell_place)), target
                            );
                            float3 to_target = target - (origin + cell_shift);
                            float distance = length(to_target);
                            if (distance <= 1e-6f || GETS_NO_LIGHT(origin + cell_shift, to_target, distance)) continue;
                            // (each place tested once for all lamps)
                            uint2 place_bit =
                                cell_place < 32u ? uint2(1u << cell_place, 0u) : uint2(0u, 1u << (cell_place - 32u));
                            if (!any((spots_known & place_bit) != 0u)) {
                                spots_known |= place_bit;
                                if (is_spot_open(structure, spots, cell_shift)) spots_free |= place_bit;
                            }
                            if (any((spots_free & place_bit) != 0u)) {
                                float3 passed_light = transmittance(
                                    structure, scene, origin + cell_shift, to_target / distance, distance * 0.9999f,
                                    MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                                );
                                is_blocked = max3(passed_light.x, passed_light.y, passed_light.z) <= 1e-3f;
                            }
                        }
#undef GETS_NO_LIGHT
                    if (is_blocked) blocked_lamp_bits |= 1u << lamp_index;
                }
                // the direct light of a lamp with a slot goes to its own buffer
                if (lamp.slot_area_and_cutoff.x >= 0.0f) {
                    if (HAS_LAMP_SLOTS && frame.lamp_slot_count == 1u)
                        slot_light += lamp_light;
                    else
                        direct_slots[uint(lamp.slot_area_and_cutoff.x) * frame.point_count + point_index] =
                            half4(float4(lamp_light, 0.0f));
                } else {
                    direct_light += lamp_light;
                    lamps_light += lamp_light;
                }
            }
        }
        if (HAS_LAMP_SLOTS && frame.lamp_slot_count == 1u) direct_slots[point_index] = half4(float4(slot_light, 0.0f));
        stored_sun[point_index] = half4(float4(direct_light, 0.0f));
        ((device ushort4*)direct_slots)[frame.lamp_slot_count * frame.point_count + point_index] =
            ushort4(as_type<ushort3>(half3(lamps_light)), ushort(blocked_lamp_bits));
        return;
    }
    float stored_validity = light_before[point_index].w;
    // A buried point (0 or 2: a bar in the concrete, the lap under a tile) counts only where all three corners of a
    // cell are buried: half the rays. (No bounces at all there showed, by up to 65 levels in a window frame's
    // chambers.)
    if (fmod(stored_validity, 2.0f) < 0.5f && is_seen) ray_count = max(ray_count / 2u, 8u);
    if (stored_validity >= 2.0f) {
        normal = -normal;
        face_normal = -face_normal;
    }
    float3 origin = place + face_normal * ray_start_lift;
    float3 tangent = abs(normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), normal)) : float3(1, 0, 0);
    float3 bitangent = cross(normal, tangent);
    if (HAS_COPIES) turn_directions(point_index, point, frame, tangent, bitangent);
    // pass 1: walk through glass and clear layers to the surfaces where light bounces
    float3 sum = float3(0.0f);
    float3 buffer_in_slot[LAMP_SLOT_LIMIT];
    for (uint slot_index = 0; slot_index < LAMP_SLOT_LIMIT; ++slot_index)
        buffer_in_slot[slot_index] = float3(0.0f);
    // Passes 2 and up: the light of one more bounce comes only from what the previous pass added (its light minus that
    // of the pass before it) at the surfaces that a ray meets, so this pass adds that difference to the previous
    // result. It is a tenth of the light, so a quarter of the rays carry it.
    bool adds_difference = frame.light_pass_index >= 2u;
    Scene scene_before = scene;
    scene_before.stored_light = light_two_before;
    CellSpots spots = spots_of_cell(
        object, mesh, point, positions, indices, frame, place, face_normal, ray_start_lift, spacing
    );
    // After the rays spread over the half space, one to each place on a small bright surface. It counts only where it
    // meets that surface. What either way may meet counts by how densely each samples that direction (the balance
    // heuristic): near by the spread rays find it, far away its places do. (In the later bounces too, every
    // LATER_PLACES-th of them, as they have fewer other rays: a shade's inside passes light on to itself.)
    uint every_nth = adds_difference ? (IS_LIT_BY_EMITTERS ? 4u : 1u) * PLACE_STEP_LATER_PASSES : 1u,
         place_count = HAS_COPIES && is_seen ? (frame.bright_place_start_and_count & 0xffffu) / every_nth : 0u;
    // (What is bright by then is not only what was at first; such scenes are small, and it costs a tenth of their
    // light. In a room with daylight outside it is two thirds: --later-rays.)
    if (adds_difference && place_count > 0u)
        ray_count *= frame.tween_mode_or_later_rays ? frame.tween_mode_or_later_rays : IS_LIT_BY_EMITTERS ? 4u : 8u;
    device const uint* place_table =
        (device const uint*)(lamps + (frame.bright_place_start_and_count >> 16) + MOST_BRIGHT_PLACES);
    // (For IS_LIT_BY_EMITTERS: the places' sum, how many give anything; then the one it stands at, what those before it
    // gave, and what it gives. Threads that share a point all walk the same way and take turns, so a point gets the
    // same rays whether it is computed among millions or among a few: a local update compares the two.)
    const float3 point_place = origin; // (`origin` moves on through the cell from ray to ray)
    uint giving_places = 0u, place_at = 0u, parts_passed = 0u;
    float all_weights = 0.0f, weights_before = 0.0f, weight_at = 0.0f, weight_step = 0.0f;
#define WEIGH_PLACE(k, result)                                                                                         \
    {                                                                                                                  \
        LampRecord place_record = lamps[(frame.bright_place_start_and_count >> 16) + (k) * every_nth];                 \
        float3 way_to_place = place_record.center_and_kind.xyz - point_place;                                          \
        float distance_squared = max(dot(way_to_place, way_to_place), 1e-6f),                                          \
              inverse_distance = rsqrt(distance_squared);                                                              \
        float cos_here = dot(way_to_place, normal) * inverse_distance,                                                 \
              cos_there = abs(dot(way_to_place, place_record.side_u_and_shadow.xyz)) * inverse_distance;               \
        float spread_density = float(ray_count) * cos_here / PI,                                                       \
              aimed_density = place_record.center_and_kind.w / float(every_nth);                                       \
        result = cos_here > 0.0f && cos_there >= 1e-4f && dot(way_to_place, face_normal) > 0.0f                        \
            ? aimed_density * spread_density / (spread_density + aimed_density * distance_squared / cos_there)         \
            : 0.0f;                                                                                                    \
    }
    bool is_picked = false;
    uint aimed_count = place_count;
    if (IS_LIT_BY_EMITTERS && place_count > 0u && !gathers_parts) {
        uint aimed_rays = max((frame.point_splitting >> 16) / (adds_difference ? PLACE_STEP_LATER_PASSES : 1u), 16u);
        for (uint place_index = 0u; place_index < place_count; ++place_index) {
            float place_weight;
            WEIGH_PLACE(place_index, place_weight) all_weights += place_weight;
            giving_places += place_weight > 0.0f ? 1u : 0u;
        }
        if (giving_places > aimed_rays) {
            is_picked = true;
            aimed_count = aimed_rays * part_count;
            weight_step = all_weights / float(aimed_rays);
            WEIGH_PLACE(place_at, weight_at)
        } else if (giving_places == 0u)
            aimed_count = 0u;
    }
    for (uint ray_index = own_part_index, end_ray = (ray_count + SPOTS_PER_CELL - 1u) & ~(SPOTS_PER_CELL - 1u);
         ray_index < (gathers_parts ? 0u : end_ray + aimed_count); ray_index += part_count) {
        bool is_aimed = ray_index >= end_ray;
        uint ray = is_aimed ? ray_index - end_ray : ray_of_index(ray_index);
        float ray_weight = 1.0f;
        if (IS_LIT_BY_EMITTERS && is_aimed && is_picked) {
            float goal_weight = (float((ray_index - end_ray) / part_count) + 0.5f) * weight_step;
            while (weights_before + weight_at <= goal_weight && place_at + 1u < place_count) {
                weights_before += weight_at;
                ++place_at;
                WEIGH_PLACE(place_at, weight_at)
            }
            if (weight_at <= 0.0f) continue;
            ray = place_at;
            ray_weight = 0.0f;
            // (those that fall on the same place: one ray)
            for (; ray_index < end_ray + aimed_count &&
                 (float((ray_index - end_ray) / part_count) + 0.5f) * weight_step < weights_before + weight_at;
                 ray_index += part_count)
                ray_weight += 1.0f;
            ray_index -= ray_weight > 0.0f ? part_count : 0u;
            ray_weight = max(ray_weight, 1.0f) * weight_step / weight_at;
            if (parts_passed++ % part_count != own_part_index) continue;
        }
        if (!is_aimed && ray >= ray_count) continue;
        if (spots.is_spread) origin = start_in_cell(structure, spots, ray) + face_normal * ray_start_lift;
        float3 direction;
        float place_distance = 0.0f, share_of_way = 1.0f;
        if (is_aimed) {
            LampRecord bright_place = lamps[(frame.bright_place_start_and_count >> 16) + ray * every_nth];
            bright_place.center_and_kind.w /= float(every_nth);
            direction = bright_place.center_and_kind.xyz - origin;
            place_distance = length(direction);
            direction /= max(place_distance, 1e-6f);
            float cos_normal = dot(direction, normal), cos_place = abs(
                dot(direction, bright_place.side_u_and_shadow.xyz)
            );
            if (cos_normal <= 0.0f || cos_place < 1e-4f || place_distance < 1e-3f) continue;
            float spread_density = float(ray_count) * cos_normal / PI;
            share_of_way = spread_density /
                (spread_density + bright_place.center_and_kind.w * place_distance * place_distance / cos_place) *
                (IS_LIT_BY_EMITTERS ? ray_weight : 1.0f);
        } else
            direction = direction_of_ray(ray, ray_count, tangent, bitangent, normal);
        if (dot(direction, face_normal) <= 0.0f) continue;
        float2 lamp_random = float2(fract(float(ray) * 0.6180339887f + 0.31f), radical_inverse(ray + 7u));
        float3 weight = float3(1.0f);
        float nearest = 0.0f;
        for (int layer_index = 0; layer_index < 8; ++layer_index) {
            Hit hit = trace_closest(
                structure, scene, origin, direction, nearest, INFINITY, MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR, 0.0f
            );
            if (!hit.found) {
                if (!adds_difference && !is_aimed) sum += weight * sky_of_other_rays(scene, sky_for_light, direction);
                break;
            }
            // a graph is averaged over what one of the rays stands for (its share of the half space at this distance)
            Surface surface = surface_at(
                scene, hit, direction, hit.distance + 1000.0f,
                RayView{hit.distance * sqrt(PI / float(ray_count)), float4(0.0f)}
            );
            float coverage = surface.is_from_graph ? 1.0f : hit.coverage;
            if (surface.lobe == LOBE_GLOSSY) { // glass: straight on (the mirrored light is not followed here)
                weight *= surface.behind;
                if (max3(weight.x, weight.y, weight.z) < 1e-3f) break;
                nearest = hit.distance * 1.00002f + 1e-5f;
                continue;
            }
            float3 weight_here = weight * coverage * share_of_way;
            if (place_count > 0u) {
                if (is_aimed) {
                    if (abs(hit.distance - place_distance) > 1e-3f * place_distance + 2e-4f) {
                        if (hit.distance > place_distance) break;
                        weight_here = float3(0.0f);
                    }
                } else if (float place_density = density_of_places(scene, place_table, hit) / float(every_nth);
                           place_density > 0.0f) {
                    float spread_density = float(ray_count) * max(dot(direction, normal), 0.0f) / PI;
                    weight_here *= spread_density /
                        max(spread_density +
                                place_density * hit.distance * hit.distance /
                                    max(abs(dot(surface.face_normal, direction)), 1e-4f),
                            1e-9f);
                }
            }
            float3 reflected_share = surface.surface_weight * reflectance_at_bounce(scene, surface, direction);
            // The light that arrives where the ray ends: the previous pass's light plus the direct sun, both looked up
            // (F_TRACE_SUN_AT_BOUNCES, a test: trace the sun from there instead).
            float lift_there = 2e-4f + 4e-6f * length(surface.place);
            float3 arriving_light = stored_light_at(
                scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front,
                !adds_difference && !(flags_of(frame) & F_TRACE_SUN_AT_BOUNCES)
            );
            if (adds_difference)
                arriving_light -= stored_light_at(
                    scene_before, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front
                );
            else if ((flags_of(frame) & F_SUN) && (flags_of(frame) & F_TRACE_SUN_AT_BOUNCES)) {
                float cos_sun = dot(surface.normal, frame.sun_direction.xyz);
                if (cos_sun > 0.0f && dot(surface.face_normal, frame.sun_direction.xyz) > 0.0f) {
                    float3 sun_passed = transmittance(
                        structure, scene, surface.place + surface.face_normal * lift_there, frame.sun_direction.xyz,
                        INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                    );
                    arriving_light += frame.sun_irradiance.rgb * sun_passed * cos_sun;
                }
            }
            PointsAround corners_to_copy;
            bool has_corners = false;
            // (the later bounces of a lamp with a buffer of its own: what the pass before added to it)
            if (HAS_LAMP_SLOTS && adds_difference) {
                corners_to_copy = points_around(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
                float3 corner_shares;
                for (int corner_index = 0; corner_index < 3; ++corner_index)
                    corner_shares[corner_index] =
                        corners_to_copy.weights[corner_index] * fmod(
                            float(scene.stored_light[corners_to_copy.points[corner_index]].w), 2.0f
                        );
                float valid_weight = corner_shares.x + corner_shares.y + corner_shares.z;
                if (valid_weight > 1e-7f)
                    corner_shares /= valid_weight;
                else {
                    corner_shares = float3(
                        corners_to_copy.weights[0], corners_to_copy.weights[1], corners_to_copy.weights[2]
                    );
                    corner_shares /= max(corner_shares.x + corner_shares.y + corner_shares.z, 1e-7f);
                }
                uint slot_entry = SLOTS_OF_PASS(frame.light_pass_index - 1u);
                for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index,
                    slot_entry += frame.point_count)
                    buffer_in_slot[slot_index] += weight_here * reflected_share / PI *
                        (corner_shares.x * float3(bounce_slots[slot_entry + corners_to_copy.points[0]].rgb) +
                         corner_shares.y * float3(bounce_slots[slot_entry + corners_to_copy.points[1]].rgb) +
                         corner_shares.z * float3(bounce_slots[slot_entry + corners_to_copy.points[2]].rgb));
            }
            for (uint lamp_index = 0; lamp_index < (adds_difference ? 0u : frame.lamp_count); ++lamp_index) {
                // stored directly: already in `arriving_light`
                if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f) continue;
                // looked up with the sun (pass 0), unless it has a slot or the test F_TRACE_SUN_AT_BOUNCES runs
                int lamp_slot = int(lamps[lamp_index].slot_area_and_cutoff.x);
                if (!(flags_of(frame) & F_TRACE_SUN_AT_BOUNCES)) {
                    // (one slot: read once for all its lamps)
                    if (lamp_slot < 0 || (HAS_LAMP_SLOTS && frame.lamp_slot_count == 1u && has_corners)) continue;
                    if (!has_corners) {
                        corners_to_copy = points_around(
                            scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front
                        );
                        has_corners = true;
                    }
                    float3 valid_sum = float3(0.0f), any_sum = float3(0.0f);
                    float valid_weight = 0.0f, any_weight = 0.0f;
                    for (int corner_index = 0; corner_index < 3; ++corner_index) {
                        float3 slot_light_there =
                            float3(
                                direct_slots[uint(lamp_slot) * frame.point_count +
                                    corners_to_copy.points[corner_index]].rgb
                            );
                        float corner_share =
                            corners_to_copy.weights[corner_index] * fmod(
                                float(scene.stored_light[corners_to_copy.points[corner_index]].w), 2.0f
                            );
                        valid_sum += corner_share * slot_light_there;
                        valid_weight += corner_share;
                        any_sum += corners_to_copy.weights[corner_index] * slot_light_there;
                        any_weight += corners_to_copy.weights[corner_index];
                    }
                    buffer_in_slot[lamp_slot] += weight_here * reflected_share / PI *
                        (valid_weight > 1e-7f ? valid_sum / valid_weight : any_sum / max(any_weight, 1e-7f));
                    continue;
                }
                float3 to_lamp;
                float has_highlight;
                float3 lamp_light = light_of_lamp(
                    structure, scene, lamps[lamp_index], surface.place, surface.normal, surface.face_normal,
                    lift_there, lamp_random, to_lamp, has_highlight
                );
                if (lamp_slot >= 0)
                    buffer_in_slot[lamp_slot] += weight_here * reflected_share / PI * lamp_light;
                else
                    arriving_light += lamp_light;
            }
            // The surface's reflectance and glow: a slot if they change (a material with a slot has no base or metallic
            // texture: its reflectance is the picture's own factor).
            if (surface.reflectance_slot >= 0)
                buffer_in_slot[surface.reflectance_slot] += weight_here * (1.0f - surface.transmission) / PI *
                    arriving_light;
            else
                sum += weight_here * reflected_share / PI * arriving_light;
            if (!adds_difference) {
                if (surface.emission_slot >= 0)
                    buffer_in_slot[surface.emission_slot] += weight_here;
                else
                    sum += weight_here * surface.emission;
            }
            float3 passed_on = surface.is_from_graph ? weight * surface.behind : weight * (1.0f - coverage);
            if (surface.transmission > 0.0f) {
                float mirrored_root = (surface.ior - 1.0f) / (surface.ior + 1.0f);
                mirrored_root *= mirrored_root;
                passed_on += weight * coverage * surface.surface_weight * surface.transmission *
                    (1.0f - mirrored_root) *
                    surface.base_color;
            }
            if (max3(passed_on.x, passed_on.y, passed_on.z) < 1e-3f) break;
            weight = passed_on;
            nearest = hit.distance * 1.00002f + 1e-5f;
        }
    }
    first_part *= 1u + frame.lamp_slot_count;
    if (shares_rays) {
        uint sum_index = first_part + own_part_index * (1u + frame.lamp_slot_count);
        part_sums[sum_index] = float4(sum, 0.0f);
        for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index)
            part_sums[sum_index + 1u + slot_index] = float4(buffer_in_slot[slot_index], 0.0f);
        return;
    }
    if (gathers_parts)
        for (uint part_index = 0; part_index < part_count; ++part_index) {
            uint sum_index = first_part + part_index * (1u + frame.lamp_slot_count);
            sum += part_sums[sum_index].rgb;
            for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index)
                buffer_in_slot[slot_index] += part_sums[sum_index + 1u + slot_index].rgb;
        }
    float3 stored_directly = float3(0.0f);
    if (adds_difference)
        stored_directly = float3(light_before[point_index].rgb);
    else
        for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index)
            if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f)
                stored_directly += light_of_area(place, normal, lamps[lamp_index]);
    light_out[point_index] =
        half4(float4(max(sum * (PI / float(ray_count)) + stored_directly, 0.0f), stored_validity));
    for (uint slot_index = 0; slot_index < frame.lamp_slot_count; ++slot_index) {
        if (HAS_LAMP_SLOTS) {
            bounce_slots[SLOTS_OF_PASS(frame.light_pass_index) + slot_index * frame.point_count + point_index] =
                half4(half3(buffer_in_slot[slot_index] * (PI / float(ray_count))), 0.0h);
            continue;
        }
        uint slot_value_index = slot_index * frame.point_count + point_index;
        bounce_slots[slot_value_index] = half4(
            half3(buffer_in_slot[slot_index] * (PI / float(ray_count))) +
                (adds_difference ? bounce_slots[slot_value_index].rgb : half3(0.0h)),
            0.0h
        );
    }
}

// light_pass_old (--debug no-coarse) has no copies and no reduced rays; that code alone moves the last digits (0.07 %
// of one picture's pixels, by up to 5 levels).
template [[host_name("light_pass")]] kernel decltype(light_pass<true, false, false>) light_pass<true, false, false>;
template [[host_name("light_pass_own")]] kernel decltype(light_pass<true, true, false>) light_pass<true, true, false>;
template
    [[host_name("light_pass_old")]] kernel decltype(light_pass<false, false, false>) light_pass<false, false, false>;
template [[host_name("light_pass_glow")]] kernel decltype(light_pass<true, false, true>) light_pass<true, false, true>;

#endif
