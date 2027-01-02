// Before light is computed: which points are worth it. `light_mark` sends rays from the shot's cameras and marks the
// points that a picture will read, `light_need` those that they read in turn, `light_reach` the ones close behind.
// `light_place` moves points out of walls and other solids. In: the points. Out: marks and shifts, a number a point.
// The points near by (within the frame's `nearness_limit`) that a seen point's bounce rays look up: a few of them make
// much of its light, so they are computed themselves and copy nothing. Their mark is 2.

#if ZN_PART != 1
kernel void light_reach(
    uint point_index [[thread_position_in_grid]], instance_acceleration_structure structure [[buffer(0)]],
    device const packed_float3* positions [[buffer(1)]], device const packed_float3* normals [[buffer(2)]],
    device const uint* indices [[buffer(4)]], device const ushort* material_slots [[buffer(5)]],
    device const MeshRecord* meshes [[buffer(6)]], device const InstanceRecord* objects [[buffer(7)]],
    device const uint2* triangle_grids [[buffer(11)]], constant FrameRecord& frame [[buffer(13)]],
    device const uint4* points [[buffer(17)]], device uchar* marks [[buffer(18)]], constant uint2& range [[buffer(19)]],
    device const uint* first_geometry [[buffer(20)]], device const uint* object_of_geometry [[buffer(21)]],
    device const uint* chosen_points [[buffer(27)]]
) {
    point_index += range.x;
    if (point_index >= range.y) return;
    point_index = chosen_points[point_index];
    // (material_slots: here the marks of src/coincident_faces.rs)
    Scene scene = {positions,      normals, nullptr, indices,        material_slots,
                   meshes,         objects, nullptr, nullptr,        nullptr,
                   triangle_grids, nullptr, &frame,  first_geometry, object_of_geometry,
                   nullptr,        nullptr, nullptr, nullptr,        nullptr,
                   nullptr,        0u};
    uint4 point = points[point_index];
    InstanceRecord object = objects[OBJECT_OF_POINT(point.x)];
    MeshRecord mesh = meshes[object.mesh_index];
    float3 place, normal, face_normal;
    float spacing;
    place_of_point(object, mesh, point, positions, normals, indices, 0.25f, place, normal, face_normal, spacing);
    if (!all(isfinite(normal))) return;
    if (!all(isfinite(face_normal))) face_normal = normal;
    float ray_start_lift = lift_out_of_skin(
        structure, scene, OBJECT_OF_POINT(point.x), point, place, face_normal, 2e-4f + 4e-6f * length(place)
    );
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(false);
    // (which side a point looks to is known only after pass 0)
    for (int side_index = 0; side_index < 2; ++side_index) {
        float3 side_normal = side_index ? -normal : normal, side_face_normal = side_index ? -face_normal : face_normal,
               origin = place + side_face_normal * ray_start_lift;
        if (side_index && mesh.is_two_sided) break;
        float3 tangent = abs(side_normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), side_normal)) : float3(1, 0, 0),
               bitangent = cross(side_normal, tangent);
        CellSpots spots =
            spots_of_cell(
                object, mesh, point, positions, indices, frame, place, side_face_normal, ray_start_lift, spacing
            );
        // (others for each point and scene state)
        for (uint ray = (point_index + frame.first_sample) % frame.point_splitting; ray < frame.ray_count;
             ray += frame.point_splitting) {
            float3 direction = direction_of_ray(ray, frame.ray_count, tangent, bitangent, side_normal);
            if (dot(direction, side_face_normal) <= 0.0f) continue;
            if (spots.is_spread) origin = start_in_cell(structure, spots, ray) + side_face_normal * ray_start_lift;
            // (with the rule for coincident faces: which of two faces in one plane is met must not differ between runs)
            Hit hit;
            if (!find_closest(
                    tracer, structure, scene, origin, direction, 0.0f, frame.nearness_limit,
                    MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR, hit
                ))
                continue;
            PointsAround corners = points_around(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
            for (int corner_index = 0; corner_index < 3; ++corner_index)
                if (!marks[corners.points[corner_index]]) marks[corners.points[corner_index]] = 2;
        }
    }
}

// Which points the rays of one pass from the listed points look up (the very rays of `light_pass`): `needed_until` = at
// least that pass, so their light is needed up to the pass before. What a copy takes its light from is needed too. The
// program goes from the last pass to the first; a point that ends with 0 is looked up by nothing that a camera sees,
// and no local update computes it. Pass 0 comes before all that: the points that stand in the open before a camera
// though none of `light_mark`'s rays met their cells (an edge thinner than its pixels).
kernel void light_need(
    uint point_index [[thread_position_in_grid]], instance_acceleration_structure structure [[buffer(0)]],
    device const packed_float3* positions [[buffer(1)]], device const packed_float3* normals [[buffer(2)]],
    device const uint* indices [[buffer(4)]], device const ushort* material_slots [[buffer(5)]],
    device const MeshRecord* meshes [[buffer(6)]], device const InstanceRecord* objects [[buffer(7)]],
    device const uint2* triangle_grids [[buffer(11)]], constant FrameRecord& frame [[buffer(13)]],
    device const uint4* points [[buffer(17)]], device uchar* needed_until [[buffer(18)]],
    constant uint2& range [[buffer(19)]], device const uint* first_geometry [[buffer(20)]],
    device const uint* object_of_geometry [[buffer(21)]], device const uint* chosen_points [[buffer(27)]],
    device const half4* base_light [[buffer(12)]], device const PlaceCamera* cameras [[buffer(22)]]
) {
    point_index += range.x;
    if (point_index >= range.y) return;
    point_index = chosen_points[point_index];
    uint4 point = points[point_index];
    if (point.x == 0xffffffffu) return;
    // is the point itself, or a place up to its block's size away, in the open before one of the cameras (their number
    // is in `ray_count`)?
    if (frame.light_pass_index == 0u) {
        InstanceRecord object = objects[OBJECT_OF_POINT(point.x)];
        float3 place, normal, face_normal;
        float spacing;
        place_of_point(
            object, meshes[object.mesh_index], point, positions, normals, indices, 0.25f, place, normal, face_normal,
            spacing
        );
        if (!all(isfinite(place)) || !all(isfinite(normal))) return;
        float margin = max(4.0f * spacing, frame.nearness_limit);
        Tracer tracer;
        tracer.assume_geometry_type(geometry_type::triangle);
        tracer.force_opacity(forced_opacity::opaque);
        tracer.accept_any_intersection(true);
        for (uint camera_index = 0; camera_index < frame.ray_count; ++camera_index) {
            PlaceCamera camera = cameras[camera_index * frame.point_splitting];
            float3 eye_to_place = place - camera.eye.xyz;
            float distance = length(eye_to_place);
            if (distance < 1e-3f || !place_camera_shows(camera, eye_to_place, margin) ||
                (meshes[object.mesh_index].is_two_sided && dot(eye_to_place, face_normal) > 0.1f * distance))
                continue;
            if (tracer
                    .intersect(
                        ray(
                            camera.eye.xyz, eye_to_place / distance, frame.clip_start,
                            distance - min(margin, 0.5f * distance)
                        ),
                        structure, MASK_CAMERA_OPAQUE
                    )
                    .type == intersection_type::none) {
                needed_until[point_index] = 1;
                return;
            }
        }
        return;
    }
    bool is_seen = point.x & POINT_SEEN;
    if (!is_seen && frame.light_pass_index == frame.last_pass) return;
    Scene scene = {positions,      normals, nullptr, indices,        material_slots,
                   meshes,         objects, nullptr, nullptr,        nullptr,
                   triangle_grids, nullptr, &frame,  first_geometry, object_of_geometry,
                   nullptr,        nullptr, nullptr, nullptr,        nullptr,
                   nullptr,        0u};
    InstanceRecord object = objects[OBJECT_OF_POINT(point.x)];
    MeshRecord mesh = meshes[object.mesh_index];
    float3 place, normal, face_normal;
    float spacing;
    place_of_point(object, mesh, point, positions, normals, indices, 0.25f, place, normal, face_normal, spacing);
    if (!all(isfinite(normal))) return;
    if (!all(isfinite(face_normal))) face_normal = normal;
    float ray_start_lift = lift_out_of_skin(
        structure, scene, OBJECT_OF_POINT(point.x), point, place, face_normal, 2e-4f + 4e-6f * length(place)
    );
    uint ray_count = rays_of_point(frame.ray_count, frame.light_pass_index, point, frame);
    float base_validity = base_light[point_index].w;
    // (it copies: no rays of its own)
    if (!is_seen && (point.x & POINT_COPIES) &&
        (fmod(float(base_light[copied_point(point_index, point)].w), 2.0f) > 0.5f || fmod(base_validity, 2.0f) < 0.5f))
        return;
    if (fmod(base_validity, 2.0f) < 0.5f && is_seen) ray_count = max(ray_count / 2u, 8u);
    if (base_validity >= 2.0f) {
        normal = -normal;
        face_normal = -face_normal;
    }
    float3 tangent = abs(normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), normal)) : float3(1, 0, 0),
           bitangent = cross(normal, tangent), origin = place + face_normal * ray_start_lift;
    turn_directions(point_index, point, frame, tangent, bitangent);
    CellSpots spots = spots_of_cell(
        object, mesh, point, positions, indices, frame, place, face_normal, ray_start_lift, spacing
    );
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(false);
    uchar pass = uchar(frame.light_pass_index);
#define MARK_NEEDED_POINTS(met_hit)                                                                                    \
    {                                                                                                                  \
        PointsAround corners = points_around(scene, (met_hit).instance_index, (met_hit).triangle_index, (met_hit).bary, (met_hit).is_front); \
        for (int corner_index = 0; corner_index < 3; ++corner_index) {                                                 \
            uint needed_point = corners.points[corner_index];                                                          \
            if (needed_until[needed_point] < pass) needed_until[needed_point] = pass;                                  \
            uint4 other_point = points[needed_point];                                                                  \
            if ((other_point.x & POINT_COPIES) && other_point.x != 0xffffffffu) {                                      \
                needed_point = copied_point(needed_point, other_point);                                                \
                if (needed_until[needed_point] < pass) needed_until[needed_point] = pass;                              \
            }                                                                                                          \
        }                                                                                                              \
    }
    // (only every `point_splitting`-th ray of a seen point, others for each point and each scene state: its neighbours'
    // rays meet the same cells. Of the few rays of an unseen one every fourth.)
    uint ray_step = is_seen ? frame.point_splitting : min(frame.point_splitting, 4u);
    for (uint ray_index = (point_index + frame.first_sample * 5u) % ray_step; ray_index < ray_count;
         ray_index += ray_step) {
        float3 direction = direction_of_ray(ray_index, ray_count, tangent, bitangent, normal);
        if (dot(direction, face_normal) <= 0.0f) continue;
        if (spots.is_spread) origin = start_in_cell(structure, spots, ray_index) + face_normal * ray_start_lift;
        Hit met_hit;
        float last_distance = INFINITY, nearest = 0.0f;
        if (find_closest(tracer, structure, scene, origin, direction, 0.0f, INFINITY, MASK_INDIRECT_OPAQUE, met_hit)) {
            last_distance = met_hit.distance;
            MARK_NEEDED_POINTS(met_hit)
        }
        for (int pane_index = 0; pane_index < 8 &&
             find_closest(tracer, structure, scene, origin, direction, nearest, last_distance, MASK_INDIRECT_CLEAR,
                          met_hit);
             ++pane_index) {
            MARK_NEEDED_POINTS(met_hit) nearest = met_hit.distance * 1.00002f + 1e-5f;
        }
    }
#undef MARK_NEEDED_POINTS
}

struct MarkSizes {
    uint width, height, camera_count, unused;
};

kernel void light_mark(
    uint ray_index [[thread_position_in_grid]], instance_acceleration_structure structure [[buffer(0)]],
    device const packed_float3* positions [[buffer(1)]], device const packed_float3* normals [[buffer(2)]],
    device const float2* uvs [[buffer(3)]], device const uint* indices [[buffer(4)]],
    device const ushort* material_slots [[buffer(5)]], device const MeshRecord* meshes [[buffer(6)]],
    device const InstanceRecord* objects [[buffer(7)]], device const uint* material_indices [[buffer(8)]],
    device const MaterialRecord* materials [[buffer(9)]], device const TexArg* textures [[buffer(10)]],
    device const uint2* triangle_grids [[buffer(11)]], constant FrameRecord& frame [[buffer(13)]],
    constant MarkSizes& mark_sizes [[buffer(14)]], device uchar* marks [[buffer(18)]],
    constant uint2& range [[buffer(19)]],
    device const uint* first_geometry [[buffer(20)]], device const uint* object_of_geometry [[buffer(21)]],
    device const float2* reflectance_table [[buffer(28)]], device const PlaceCamera* cameras [[buffer(17)]],
    device const float* attribute_values [[buffer(23)]], device const uint2* attribute_table [[buffer(25)]],
    constant float4* graph_parameters [[buffer(30)]]
) {
    ray_index += range.x;
    if (ray_index >= range.y) return;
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
        nullptr,
        &frame,
        first_geometry,
        object_of_geometry,
        nullptr,
        reflectance_table,
        nullptr,
        attribute_values,
        attribute_table,
        graph_parameters,
        frame.attribute_count
    };
    uint camera_index = ray_index / (mark_sizes.width * mark_sizes.height),
         pixel_index = ray_index - camera_index * (mark_sizes.width * mark_sizes.height);
    PlaceCamera camera = cameras[camera_index];
    // another place in the pixel for each camera
    float2 place_in_pixel = fract(float2(0.5f) + float2(0.7548776662f, 0.5698402910f) * float(camera_index));
    float2 place_in_picture = (float2(
        pixel_index % mark_sizes.width, pixel_index / mark_sizes.width
    ) + place_in_pixel) /
            float2(mark_sizes.width, mark_sizes.height) * 2.0f -
        1.0f;
    float3 origin = camera.eye.xyz, direction = ray_of_place_camera(camera, place_in_picture, 1.01f);
    float nearest = frame.clip_start;
    float weight = 1.0f;
    // (one list further on: ... in cells over SMALL_PIXELS wide, so many metres of ray away)
    float pixels_per_radian = camera.eye.w;
#define MARK_SEEN_POINTS(met_hit, met_direction, way_length)                                                           \
    {                                                                                                                  \
        Hit lit_hit = face_with_light(structure, scene, met_hit, met_direction);                                       \
        PointsAround corners =                                                                                         \
            points_around(scene, lit_hit.instance_index, lit_hit.triangle_index, lit_hit.bary, lit_hit.is_front);      \
        for (int corner_index = 0; corner_index < 3; ++corner_index)                                                   \
            marks[corners.points[corner_index]] = 1;                                                                   \
        InstanceRecord object = objects[lit_hit.instance_index];                                                       \
        MeshRecord mesh = meshes[object.mesh_index];                                                                   \
        uint first_index = mesh.first_index + lit_hit.triangle_index * 3;                                              \
        float3 place_0 = positions[mesh.first_vertex + indices[first_index]];                                          \
        float3 twice_area_normal = cross(                                                                              \
            direction_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 1]]) - place_0),     \
            direction_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 2]]) - place_0)      \
        );                                                                                                             \
        float cell_size = sqrt(length(twice_area_normal)) /                                                            \
            (mesh.has_points_at_vertices ? 1.0f                                                                        \
                                         : float(triangle_grids[mesh.first_triangle + lit_hit.triangle_index].y & 0xffffu)); \
        if (cell_size * pixels_per_radian > LARGEST_SMALL_CELL_PIXELS * (way_length))                                  \
            for (int corner_index = 0; corner_index < 3; ++corner_index)                                               \
                marks[frame.point_count + corners.points[corner_index]] = 1;                                           \
    }
// (Two lists further on, in the runs that ask for it: ... and also what only a faint or a rough mirror image shows.
// Such points keep their few rays, but none may be left out.)
#define MARK_USED_POINTS(met_hit, met_direction)                                                                       \
    {                                                                                                                  \
        Hit lit_hit = face_with_light(structure, scene, met_hit, met_direction);                                       \
        PointsAround corners =                                                                                         \
            points_around(scene, lit_hit.instance_index, lit_hit.triangle_index, lit_hit.bary, lit_hit.is_front);      \
        for (int corner_index = 0; corner_index < 3; ++corner_index)                                                   \
            marks[2u * frame.point_count + corners.points[corner_index]] = 1;                                          \
    }
    float2 random = fract(float2(0.5f) + float2(0.7548776662f, 0.5698402910f) * float(ray_index & 0xffffu));
    for (int depth = 0; depth < 12; ++depth) {
        Hit hit = trace_closest(
            structure, scene, origin, direction, nearest, INFINITY, MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR, 0.0f
        );
        if (!hit.found) break;
        Surface surface =
            surface_at(scene, hit, direction, hit.distance, RayView{hit.distance * frame.pixel_angle, float4(0.0f)});
        float3 see_through_color = surface.is_from_graph ? surface.behind : float3(1.0f - hit.coverage);
        if (surface.lobe != LOBE_GLOSSY) MARK_SEEN_POINTS(hit, direction, hit.distance)
        MARK_USED_POINTS(hit, direction)
        float3 mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, direction);
        float f0_matt = (surface.ior - 1.0f) / (surface.ior + 1.0f);
        f0_matt *= f0_matt * 2.0f * surface.specular;
        float3 mirrored_reflectance = reflectance_with_f0(
            mix(float3(f0_matt), surface.base_color, surface.metallic),
            reflectance_of_lobe(scene, max(-dot(mirror_normal, direction), 1e-4f), surface.roughness)
        );
        if (surface.lobe == LOBE_GLOSSY) mirrored_reflectance = surface.base_color;
        float mirror_weight = weight * surface.surface_weight * max3(
            mirrored_reflectance.x, mirrored_reflectance.y, mirrored_reflectance.z
        );
        bool has_image =
                 surface.roughness < frame.roughest_mirror && surface.lobe != LOBE_DIFFUSE && mirror_weight > 0.003f,
             is_strong = (has_image && mirror_weight > 0.03f) || surface.transmission > 0.0f;
#ifdef ZN_SOLID_GLASS
        BentRays bent_rays;
        if (surface.is_solid_glass)
            bent_rays = bend_ray(
                surface, hit.is_front, direction, random, false,
                uint2(pixel_index % mark_sizes.width, pixel_index / mark_sizes.width)
            );
#endif
        // (the plain mirror direction, and one of those that the picture's rays take on a rough surface)
        for (int direction_index = is_strong ? 0 : 1; direction_index < (has_image && frame.point_splitting ? 2 : 1);
             ++direction_index) {
            float alpha = max(surface.roughness * surface.roughness, 1e-4f),
                  tilt_angle = direction_index ? atan(alpha * sqrt(random.x / max(1.0f - random.x, 1e-6f))) : 0.0f,
                  turn_angle = 2.0f * PI * random.y;
            float3 mirrored_direction = reflect(
                direction,
                direction_index
                    ? direction_around(
                        mirror_normal, float3(
                            sin(tilt_angle) * cos(turn_angle), sin(tilt_angle) * sin(turn_angle), cos(tilt_angle)
                        )
                    )
                    : mirror_normal
            );
            if (dot(mirrored_direction, surface.face_normal) <= 0.0f)
                mirrored_direction = reflect(direction, direction_index ? mirror_normal : surface.face_normal);
            float mirror_nearest = 0.0f;
            float3 mirror_origin = surface.place + surface.face_normal * (1e-4f + 2e-6f * length(surface.place));
#ifdef ZN_SOLID_GLASS
            if (surface.is_solid_glass && !direction_index) mirrored_direction = bent_rays.mirrored_direction;
#endif
            // (as many panes as a mirror ray of the picture passes)
            for (int pane_index = 0; pane_index < 8; ++pane_index) {
                Hit mirror_hit = trace_closest(
                    structure, scene, mirror_origin, mirrored_direction, mirror_nearest, INFINITY,
                    MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR, 0.5f
                );
                if (!mirror_hit.found) break;
                Surface mirror_surface = surface_at(
                    scene, mirror_hit, mirrored_direction, mirror_hit.distance,
                    RayView{mirror_hit.distance * frame.pixel_angle, float4(0.0f)}
                );
                if (mirror_surface.transmission <= 0.5f) MARK_USED_POINTS(mirror_hit, mirrored_direction)
                if (mirror_surface.lobe != LOBE_GLOSSY && mirror_surface.transmission <= 0.5f) {
                    if (direction_index == 0)
                        MARK_SEEN_POINTS(mirror_hit, mirrored_direction, hit.distance + mirror_hit.distance) break;
                }
#ifdef ZN_SOLID_GLASS
                if (mirror_surface.is_solid_glass) {
                    BentRays bent_there =
                        bend_ray(mirror_surface, mirror_hit.is_front, mirrored_direction, random, false, uint2(0u));
                    bool is_mirrored =
                        max3(bent_there.mirrored_share.x, bent_there.mirrored_share.y, bent_there.mirrored_share.z) >
                        max3(bent_there.bent_share.x, bent_there.bent_share.y, bent_there.bent_share.z);
                    float off_face = 1e-4f + 2e-6f * length(mirror_surface.place);
                    mirrored_direction = is_mirrored ? bent_there.mirrored_direction : bent_there.bent_direction;
                    mirror_origin = is_mirrored ? mirror_surface.place + mirror_surface.face_normal * off_face
                                                : mirror_surface.place - mirror_surface.face_normal * off_face;
                    mirror_nearest = 0.0f;
                    continue;
                }
#endif
                mirror_nearest = mirror_hit.distance * 1.00002f + 1e-5f;
            }
        }
#ifdef ZN_SOLID_GLASS
        if (surface.is_solid_glass) {
            float off_face = 1e-4f + 2e-6f * length(surface.place);
            bool is_mirrored = max3(bent_rays.bent_share.x, bent_rays.bent_share.y, bent_rays.bent_share.z) <= 0.0f;
            direction = is_mirrored ? bent_rays.mirrored_direction : bent_rays.bent_direction;
            origin = is_mirrored ? surface.place + surface.face_normal * off_face
                                 : surface.place - surface.face_normal * off_face;
            nearest = 0.0f;
            continue;
        }
#endif
        weight *= max3(see_through_color.x, see_through_color.y, see_through_color.z) + surface.transmission;
        if (!(weight > 3e-3f)) break;
        nearest = hit.distance * 1.00002f + 1e-5f;
    }
#undef MARK_SEEN_POINTS
#undef MARK_USED_POINTS
}

// Does what a picture shows have light points of its own? A ray through every `step`-th pixel, with the very camera
// that the picture is drawn with. (Not with the list of the shot's cameras, from which `light_mark` chose the points: a
// fault there would hide itself.) Out: the three points of the cell that it meets and their weights, 10 bits each; the
// program knows what was computed for them. 0xffffffff: it meets nothing, or something first that may let the view
// through (glass, leaves). No material is asked: with the scene's materials in it this kernel took a second and more to
// compile.
kernel void light_unlit(
    uint2 pixel [[thread_position_in_grid]], instance_acceleration_structure structure [[buffer(0)]],
    device const packed_float3* positions [[buffer(1)]], device const packed_float3* normals [[buffer(2)]],
    device const uint* indices [[buffer(4)]], device const ushort* material_slots [[buffer(5)]],
    device const MeshRecord* meshes [[buffer(6)]], device const InstanceRecord* objects [[buffer(7)]],
    device const uint2* triangle_grids [[buffer(11)]], constant CameraSample& sample [[buffer(12)]],
    constant FrameRecord& frame [[buffer(13)]], constant uint2& size_and_step [[buffer(14)]],
    device uint4* unlit_points [[buffer(18)]], device const uint* first_geometry [[buffer(20)]],
    device const uint* object_of_geometry [[buffer(21)]]
) {
    Scene scene = {positions,      normals, nullptr, indices,        material_slots,
                   meshes,         objects, nullptr, nullptr,        nullptr,
                   triangle_grids, nullptr, &frame,  first_geometry, object_of_geometry,
                   nullptr,        nullptr, nullptr, nullptr,        nullptr,
                   nullptr,        0u};
    device uint4& result = unlit_points[pixel.y * size_and_step.x + pixel.x];
    result = uint4(0xffffffffu);
    float2 pixel_place = float2(pixel * size_and_step.y) + 0.5f * float(size_and_step.y);
    float3 origin = sample.eye.xyz,
           direction = normalize(
               sample.to_picture_middle.xyz +
                   (pixel_place.x / float(frame.width) - 0.5f) * sample.picture_width_vector.xyz +
               (0.5f - pixel_place.y / float(frame.height)) * sample.picture_height_vector.xyz
           );
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(false);
    Hit hit, clear_hit;
    if (!find_closest(
            tracer, structure, scene, origin, direction, frame.clip_start, INFINITY, MASK_CAMERA_OPAQUE, hit
        ) ||
        find_closest(
            tracer, structure, scene, origin, direction, frame.clip_start, hit.distance, MASK_CAMERA_CLEAR, clear_hit
        ))
        return;
    hit = face_with_light(structure, scene, hit, direction);
    PointsAround corners = points_around(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
    uint3 weights = uint3(float3(corners.weights[0], corners.weights[1], corners.weights[2]) * 1000.0f + 0.5f);
    result =
        uint4(corners.points[0], corners.points[1], corners.points[2], weights.x | weights.y << 10 | weights.z << 20);
}

// Where a grid point stands. The grid of a big face runs on into what stands on it (a ceiling's edge lies 15 mm behind
// the wall's plaster, on the bricks), and such a point would see the dark or bright inside of the wall and spread it
// over the visible cell beside it. So: from every point, short rays along the face to its neighbours in the grid. A
// solid that is left and was not entered holds the point; it moves to where the ray comes out (at most one cell, in up
// to three steps for a corner of three walls). Solids are the closed shells (triangle_grids.y bit 31; bit 30: wound
// inside out); joints under 5 mm count as part of them. Of an open mesh (a yard with its pit) only a face met from
// behind within 2 cm counts. The shift goes into the point's record, so every pass and `light_touch` see the same
// place. A vertex point does the same along its largest flat triangle (a lawn whose edge touches a step).
kernel void light_place(
    uint point_index [[thread_position_in_grid]], instance_acceleration_structure structure [[buffer(0)]],
    device const packed_float3* positions [[buffer(1)]], device const uint* indices [[buffer(4)]],
    device const MeshRecord* meshes [[buffer(6)]], device const InstanceRecord* objects [[buffer(7)]],
    device const uint2* triangle_grids [[buffer(11)]], device uint4* points [[buffer(17)]],
    constant uint2& range [[buffer(19)]], device const uint* first_geometry [[buffer(20)]],
    device const uint* object_of_geometry [[buffer(21)]], constant PlaceCamera* cameras [[buffer(12)]],
    constant uint& camera_count [[buffer(14)]]
) {
    point_index += range.x;
    if (point_index >= range.y) return;
    uint4 point = points[point_index];
    if (point.x == 0xffffffffu) return;
    // A cell that covers many pixels of the shot gets more rays (RAYS_WHEN_CLOSE): on a plain wall seen from two metres
    // the few directions, the same for every point, draw soft blotches of 1 to 2 levels. Seen from one of up to 16 of
    // the shot's cameras. Not on what changes in the shot (bit 31 from the start): its light is computed again and
    // again.
    bool is_still = !(point.z & 0x80000000u);
    point.z &= 0x7fffffffu;
    if (is_still &&
        is_cell_close(
            structure, objects[OBJECT_OF_POINT(point.x)], meshes[objects[OBJECT_OF_POINT(point.x)].mesh_index], point,
            positions, indices, cameras, camera_count
        ))
        point.z |= 0x80000000u;
    points[point_index].z = point.z;
    InstanceRecord object = objects[OBJECT_OF_POINT(point.x)];
    MeshRecord mesh = meshes[object.mesh_index];
    int cells_per_side = int(point.w & 0xffu), column = int(point.z & 0xffffu), row = int((point.z >> 16) & 0x3fffu);
    float3 cell_place, edge_a, edge_b;
    if (cells_per_side > 0) {
        uint first_index = mesh.first_index + point.y * 3;
        cell_place = place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index]]));
        edge_a =
            (place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 1]])) - cell_place) /
            float(cells_per_side);
        edge_b =
            (place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 2]])) - cell_place) /
            float(cells_per_side);
    } else {
        // a vertex: along its largest flat triangle, whose two edges are the cell
        if (!cell_of_vertex(object, mesh, point, positions, indices, edge_a, edge_b)) return;
        cell_place = place_to_world(object, float3(positions[mesh.first_vertex + point.y]));
        column = 0;
        row = 0;
    }
    float3 face_normal = normalize(cross(edge_a, edge_b));
    if (!all(isfinite(face_normal))) return;
    if (point.z & 0x40000000u) face_normal = -face_normal;
    const int2 NEIGHBOURS[6] = {int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1), int2(1, -1), int2(-1, 1)};
    const float TOLERANCE_M = 1e-3f, JOINT_GAP_M = 5e-3f, NEAR_BEHIND = 2e-2f;
    float2 point_shift = float2(0.0f);
    intersection_params parameters;
    parameters.assume_geometry_type(geometry_type::triangle);
    parameters.force_opacity(forced_opacity::non_opaque);
    for (int step_index = 0; step_index < 3; ++step_index) {
        float3 place = cell_place + edge_a * (float(column) + point_shift.x) + edge_b * (float(row) + point_shift.y);
        float3 origin = place + face_normal * (5e-4f + 4e-6f * length(place));
        float shortest_way = 1e20f;
        float2 next_shift = float2(0.0f);
        for (int neighbour_index = 0; neighbour_index < 6; ++neighbour_index) {
            int2 grid_place = int2(column, row) + NEIGHBOURS[neighbour_index];
            if (grid_place.x < 0 || grid_place.y < 0 || grid_place.x + grid_place.y > max(cells_per_side, 1)) continue;
            float3 to_neighbour =
                edge_a * float(NEIGHBOURS[neighbour_index].x) + edge_b * float(NEIGHBOURS[neighbour_index].y);
            float way_length = length(to_neighbour);
            if (!(way_length > 2.0f * TOLERANCE_M)) continue;
            // Every solid's surface along the way: its distance, and +1 out or -1 in; on a tie "in" comes first. A way
            // in within GAP is a joint only if a solid's way out comes before it (looked for from GAP behind the
            // point); then a way out before the joint's far side leads nowhere. Without that rule the parquet 1 mm
            // under a point just lifted out of it counted as a joint too, the point went down again and ended below the
            // plank, in the dark, and the crack between two planks was taken for the open.
            float crossing_distances[16];
            float crossing_signs[16];
            int crossing_count = 0;
            float first_way_out = 1e20f, first_way_in = 1e20f, last_way_in = -1e20f;
            intersection_query<triangle_data, instancing> hit_query;
            hit_query.reset(
                ray(
                    origin - to_neighbour / way_length * JOINT_GAP_M, to_neighbour / way_length, 0.0f,
                    way_length + JOINT_GAP_M
                ), structure,
                MASK_INDIRECT_OPAQUE, parameters
            );
            while (hit_query.next()) {
                uint met_object = object_of_geometry
                    [first_geometry[hit_query.get_candidate_instance_id()] + hit_query.get_candidate_geometry_id()];
                uint triangle_mark_bits =
                    triangle_grids[meshes[objects[met_object].mesh_index].first_triangle +
                        hit_query.get_candidate_primitive_id()]
                        .y;
                bool is_open = !(triangle_mark_bits & 0x80000000u);
                bool goes_in = hit_query.is_candidate_triangle_front_facing() != ((triangle_mark_bits & 0x40000000u) != 0u);
                float distance = hit_query.get_candidate_triangle_distance() - JOINT_GAP_M;
                if (!is_open && !goes_in) first_way_out = min(first_way_out, distance);
                if (distance < -TOLERANCE_M) continue;
                if (is_open && (goes_in || distance > NEAR_BEHIND)) continue;
                if (goes_in) {
                    if (distance <= JOINT_GAP_M) {
                        if (distance > 1e-4f) {
                            first_way_in = min(first_way_in, distance);
                            last_way_in = max(last_way_in, distance);
                        }
                        continue;
                    }
                    distance -= JOINT_GAP_M;
                }
                float crossing_sign = goes_in ? -1.0f : 1.0f;
                if (crossing_count == 16) {
                    if (distance >= crossing_distances[15]) continue;
                    --crossing_count;
                }
                int insert_at = crossing_count++;
                while (insert_at > 0 &&
                       (crossing_distances[insert_at - 1] > distance ||
                        (crossing_distances[insert_at - 1] == distance &&
                            crossing_signs[insert_at - 1] > crossing_sign))) {
                    crossing_distances[insert_at] = crossing_distances[insert_at - 1];
                    crossing_signs[insert_at] = crossing_signs[insert_at - 1];
                    --insert_at;
                }
                crossing_distances[insert_at] = distance;
                crossing_signs[insert_at] = crossing_sign;
            }
            bool is_joint = first_way_out <= first_way_in;
            float solid_depth = first_way_in < 1e19f && !is_joint ? -1.0f : 0.0f, deepest_depth = 0.0f,
                comes_out = -1.0f;
            for (int crossing_index = 0; crossing_index < crossing_count; ++crossing_index) {
                solid_depth += crossing_signs[crossing_index];
                if (solid_depth > deepest_depth) {
                    deepest_depth = solid_depth;
                    comes_out = crossing_distances[crossing_index];
                }
            }
            if (deepest_depth <= 0.0f || (is_joint && last_way_in >= comes_out)) continue;
            float moved_length = max(comes_out, 0.0f) + max(TOLERANCE_M, way_length * POINT_SHIFT_STEP * 2.0f);
            if (moved_length <= way_length && moved_length < shortest_way) {
                shortest_way = moved_length;
                next_shift = float2(NEIGHBOURS[neighbour_index]) * (moved_length / way_length);
            }
        }
        if (shortest_way > 1e19f) break;
        point_shift += next_shift;
    }
    if (all(point_shift == 0.0f)) return;
    int2 shift_steps = clamp(int2(round(point_shift / POINT_SHIFT_STEP)), int2(-2047), int2(2047));
    if (all(shift_steps == 0)) return;
    points[point_index].w =
        uint(cells_per_side) | ((uint(shift_steps.x) & 0xfffu) << 8) | ((uint(shift_steps.y) & 0xfffu) << 20);
}
#endif
