// Reads the stored light: the light that comes from the sky and from other surfaces, kept at points on every surface
// (made by the files 40 to 44). `stored_light_at` gives it at any place between those points. The file also tells which
// lamps are known to be blocked there. In: a hit. Out: light, without a ray but for the odd face that lies on another.

// The three points around a hit, in the triangle's grid or at its vertices, and their weights. Each point says in .w
// whether it is valid (0: buried, for example under the lap of the tile above or inside another solid). Only valid ones
// are used when there are any, so buried darkness never bleeds into what is seen. Closed meshes store the outside only,
// whichever face the ray hits; open ones store both sides.
struct PointsAround {
    uint points[3];
    float weights[3];
};

inline PointsAround points_around(
    thread const Scene& scene, uint instance_index, uint triangle_index, float2 bary, bool is_front
) {
    InstanceRecord object = scene.objects[instance_index];
    MeshRecord meshes = scene.meshes[object.mesh_index];
    float weight_1 = bary.x, weight_2 = bary.y, weight_0 = 1.0f - weight_1 - weight_2;
    uint first_point = object.first_point + ((meshes.is_two_sided && !is_front) ? meshes.point_count_of_one_side : 0u);
    uint point_0, point_1, point_2;
    float share_0, share_1, share_2;
    if (meshes.has_points_at_vertices) {
        uint first_index = meshes.first_index + triangle_index * 3;
        point_0 = first_point + scene.indices[first_index];
        point_1 = first_point + scene.indices[first_index + 1];
        point_2 = first_point + scene.indices[first_index + 2];
        share_0 = weight_0;
        share_1 = weight_1;
        share_2 = weight_2;
    } else {
        uint2 grid_record = scene.triangle_grids[meshes.first_triangle + triangle_index];
        int cells_per_side = int(grid_record.y & 0xffffu); // (the high bits are for `light_place`)
        uint first_in_triangle = first_point + grid_record.x;
        float x = clamp(weight_1, 0.0f, 1.0f) * float(cells_per_side),
            y = clamp(weight_2, 0.0f, 1.0f) * float(cells_per_side);
        int column = max(
            min(int(floor(x)), cells_per_side - 1), 0
        ), row = max(min(int(floor(y)), cells_per_side - 1), 0);
        if (column + row > cells_per_side - 1) {
            if (column > row)
                column = cells_per_side - 1 - row;
            else
                row = cells_per_side - 1 - column;
        }
        float within_x = x - float(column), within_y = y - float(row);
#define POINT_AT(at_column, at_row)                                                                                    \
    (first_in_triangle + uint((at_column) * (cells_per_side + 1) - ((at_column) * ((at_column) - 1)) / 2 + (at_row)))
        if (within_x + within_y <= 1.0f || column + row + 2 > cells_per_side) {
            point_0 = POINT_AT(column, row);
            point_1 = POINT_AT(column + 1, row);
            point_2 = POINT_AT(column, row + 1);
            share_0 = 1.0f - within_x - within_y;
            share_1 = within_x;
            share_2 = within_y;
        } else {
            point_0 = POINT_AT(column + 1, row + 1);
            point_1 = POINT_AT(column + 1, row);
            point_2 = POINT_AT(column, row + 1);
            share_0 = clamp(within_x + within_y - 1.0f, 0.0f, 1.0f);
            share_1 = 1.0f - within_y;
            share_2 = 1.0f - within_x;
        }
#undef POINT_AT
    }
    return PointsAround{{point_0, point_1, point_2}, {max(share_0, 0.0f), max(share_1, 0.0f), max(share_2, 0.0f)}};
}

float3 stored_light_at(
    thread const Scene& scene, uint instance_index, uint triangle_index, float2 bary, bool is_front,
    bool with_sun = false
) {
    PointsAround corners = points_around(scene, instance_index, triangle_index, bary, is_front);
    uint point_0 = corners.points[0], point_1 = corners.points[1], point_2 = corners.points[2];
    float share_0 = corners.weights[0], share_1 = corners.weights[1], share_2 = corners.weights[2];
    float4 light_0 = float4(scene.stored_light[point_0]), light_1 = float4(scene.stored_light[point_1]),
           light_2 = float4(scene.stored_light[point_2]);
    if (with_sun) {
        light_0.rgb += float3(scene.stored_sun[point_0].rgb);
        light_1.rgb += float3(scene.stored_sun[point_1].rgb);
        light_2.rgb += float3(scene.stored_sun[point_2].rgb);
    }
    float valid_0 = share_0 * fmod(light_0.w, 2.0f), valid_1 = share_1 * fmod(light_1.w, 2.0f),
          valid_2 = share_2 * fmod(light_2.w, 2.0f);
    float valid_sum = valid_0 + valid_1 + valid_2;
    if (valid_sum > 1e-7f) return (valid_0 * light_0.rgb + valid_1 * light_1.rgb + valid_2 * light_2.rgb) / valid_sum;
    return (share_0 * light_0.rgb + share_1 * light_1.rgb + share_2 * light_2.rgb) /
        max(share_0 + share_1 + share_2, 1e-7f);
}

// A closed shell whose two skins cross: blue tape, 2 mm thick, folded into a corner. Each skin splits its twisted quads
// along the other diagonal, so the back skin comes out some mm in front of the front one, and a camera sees it from
// inside. Stored light knows only the outside of a closed shell, there the dark side towards the wall: dark quads. Two
// mends. `face_with_light`: what is seen from inside takes its light from the shell's outer face right behind it
// (within SKIN). `lift_out_of_skin`: a light point of that outer face lies under the other skin, in a pocket as thin as
// paper; its rays start above the pocket.
#define DEEPEST_POCKET_M 1e-2f // (up to 5.4 mm were measured)

inline bool is_closed_shell(
    thread const Scene& scene, uint instance_index, uint triangle_index, thread bool& is_turned
) {
    uint grid_record = scene.triangle_grids[scene.meshes[scene.objects[instance_index].mesh_index].first_triangle +
        triangle_index].y;
    is_turned = (grid_record & 0x40000000u) != 0u;
    return (grid_record & 0x80000000u) != 0u;
}

struct SkinPayload {
    constant FrameRecord* frame;
    float nearest;
    uint instance_index, own_triangle, triangle_index;
    packed_float2 bary;
};

[[intersection(triangle, triangle_data, instancing)]] bool
find_outer_skin(HIT_ARGUMENTS, ray_data SkinPayload& question [[payload]]) {
    Scene scene = scene_of_frame(question.frame);
    bool is_turned;
    if (scene.object_of_geometry[scene.first_geometry[placed] + geometry] != question.instance_index ||
        triangle_index == question.own_triangle || !is_front ||
        !is_closed_shell(scene, question.instance_index, triangle_index, is_turned) || is_turned)
        return false;
    if (distance > question.nearest ||
        (distance == question.nearest && triangle_index > question.triangle_index)) return false;
    question.nearest = distance;
    question.triangle_index = triangle_index;
    question.bary = bary;
    return false;
}

Hit outer_skin_behind(instance_acceleration_structure structure, thread const Scene& scene, Hit hit, float3 direction) {
    InstanceRecord object = scene.objects[hit.instance_index];
    MeshRecord meshes = scene.meshes[object.mesh_index];
    uint first_index = meshes.first_index + hit.triangle_index * 3;
    float3 place_0 = scene.positions[meshes.first_vertex + scene.indices[first_index]],
           place_1 = scene.positions[meshes.first_vertex + scene.indices[first_index + 1]],
           place_2 = scene.positions[meshes.first_vertex + scene.indices[first_index + 2]];
    float3 backward_direction =
        normalize(cross(direction_to_world(object, place_1 - place_0), direction_to_world(object, place_2 - place_0)));
    if (!all(isfinite(backward_direction))) return hit;
    if (dot(backward_direction, direction) < 0.0f) backward_direction = -backward_direction; // away from the eye
    float3 place = place_to_world(
        object, (1.0f - hit.bary.x - hit.bary.y) * place_0 + hit.bary.x * place_1 + hit.bary.y * place_2
    );
    // (from a little before: where the skins cross they are as good as in one plane, and the rule for coincident faces
    // may name the back one)
    SkinPayload question =
        {scene.frame, 1e20f, hit.instance_index, hit.triangle_index, hit.triangle_index, float2(0.0f)};
    visit_all_hits(
        structure, scene.frame->intersection_arguments.skins, ray(
            place - backward_direction * 5e-4f, backward_direction, 0.0f, DEEPEST_POCKET_M
        ),
        MASK_CAMERA_OPAQUE | MASK_INDIRECT_OPAQUE, question
    );
    if (question.nearest > 1e19f) return hit;
    Hit hit_behind = hit;
    hit_behind.triangle_index = question.triangle_index;
    hit_behind.bary = question.bary;
    hit_behind.is_front = true;
    return hit_behind;
}

inline Hit
face_with_light(instance_acceleration_structure structure, thread const Scene& scene, Hit hit, float3 direction) {
    if (hit.is_front || !(flags_of(*scene.frame) & F_STORED_LIGHT) ||
        scene.meshes[scene.objects[hit.instance_index].mesh_index].is_two_sided)
        return hit;
    bool is_turned;
    if (!is_closed_shell(scene, hit.instance_index, hit.triangle_index, is_turned) || is_turned) return hit;
    return outer_skin_behind(structure, scene, hit, direction);
}

struct LiftPayload {
    constant FrameRecord* frame;
    uint instance_index;
    int ways_in;
    float first_way_in;
};

[[intersection(triangle, triangle_data, instancing)]] bool
count_ways_in(HIT_ARGUMENTS, ray_data LiftPayload& question [[payload]]) {
    Scene scene = scene_of_frame(question.frame);
    bool is_turned;
    if (scene.object_of_geometry[scene.first_geometry[placed] + geometry] != question.instance_index ||
        !is_closed_shell(scene, question.instance_index, triangle_index, is_turned))
        return false;
    bool goes_in = is_front != is_turned;
    question.ways_in += goes_in ? 1 : -1;
    if (goes_in) question.first_way_in = min(question.first_way_in, distance);
    return false;
}

// How far above its face a point's rays start; `ray_start_lift` where it lies in no pocket.
inline float lift_out_of_skin(
    instance_acceleration_structure structure, thread const Scene& scene, uint instance_index, uint4 point,
    float3 place,
    float3 face_normal, float ray_start_lift
) {
    bool is_turned;
    if ((point.w & 0xffu) == 0u || (point.z & 0x40000000u) ||
        scene.meshes[scene.objects[instance_index].mesh_index].is_two_sided ||
        !is_closed_shell(scene, instance_index, point.y, is_turned) || is_turned)
        return ray_start_lift;
    float3 ray_start = place + face_normal * ray_start_lift;
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(true);
    if (tracer.intersect(ray(ray_start, face_normal, 0.0f, DEEPEST_POCKET_M), structure, MASK_INDIRECT_OPAQUE).type ==
        intersection_type::none)
        return ray_start_lift;
    // Ways into the shell less ways out of it, all along a ray: one more way in, and the point lies where the shell is
    // inside out. Asked along the normal, against it and aslant: a shell with a wall left out (a face covered by
    // another object's) looks so from one side only, and its points went into the plastic.
    float3 face_tangent = abs(face_normal.z) < 0.9f ? normalize(cross(float3(0, 0, 1), face_normal)) : float3(1, 0, 0);
    float pocket_depth = 1e20f;
    for (int attempt_index = 0; attempt_index < 4; ++attempt_index) {
        float3 asked_direction = attempt_index == 0 ? face_normal
            : attempt_index == 1
            ? -face_normal
            : normalize(
                  face_normal * (attempt_index == 2 ? 1.0f : -1.0f) + face_tangent * 0.37f +
                      cross(face_normal, face_tangent) * 0.23f
              );
        LiftPayload question = {scene.frame, instance_index, 0, 1e20f};
        visit_all_hits(
            structure, scene.frame->intersection_arguments.lifts, ray(
                ray_start, asked_direction, 0.0f, INFINITY
            ), MASK_INDIRECT_OPAQUE,
            question
        );
        if (attempt_index == 0) pocket_depth = question.first_way_in;
        if (question.ways_in != 1 || pocket_depth >= DEEPEST_POCKET_M) return ray_start_lift;
    }
    return 2.0f * ray_start_lift + pocket_depth;
}

// Which of the first 16 lamps give no light here: a bit for each, set where every valid point around the hit says so.
// It is kept in .w of the lamps' buffer.
inline uint blocked_lamp_bits_at(thread const Scene& scene, Hit hit) { // (the hit: what `face_with_light` gives)
    if (!(flags_of(*scene.frame) & F_STORED_LIGHT) || (flags_of(*scene.frame) & F_ASK_ALL_LAMPS) ||
        scene.frame->lamp_count == 0u)
        return 0u;
    PointsAround corners = points_around(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
    uint blocked_bits = 0xffffu;
    bool has_valid = false;
    for (int corner_index = 0; corner_index < 3; ++corner_index)
        if (fmod(float(scene.stored_light[corners.points[corner_index]].w), 2.0f) > 0.5f) {
            blocked_bits &= uint(((device const ushort4*)scene.stored_sun)[corners.points[corner_index]].w);
            has_valid = true;
        }
    return has_valid ? blocked_bits : 0u;
}
