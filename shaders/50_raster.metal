// What each pixel shows: the chip's rasterizer draws the scene once for each of the 16 samples and stores object and
// triangle, much cheaper than a camera ray (`raster_vertex`, `raster_with_alpha_test`). `hit_and_face_from_raster`
// turns such an entry back into a hit. First step of every picture. Above it `reference_probe`, a slow exact reference
// for the stored light, for tests only.

// The reference for the stored light (tests only): at the first hit of each listed pixel's centre ray, the irradiance
// from 4096 cosine-weighted paths of up to `frame.ray_count` diffuse bounces (sun and lamps asked directly at each
// bounce, the sky where a path ends), against the stored value at the same hit. Out, for each pixel: the reference;
// behind all of them the stored light and the distance.
inline uint next_random_bits(thread uint& state) {
    state = state * 747796405u + 2891336453u;
    uint mixed_bits = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (mixed_bits >> 22u) ^ mixed_bits;
}

inline float next_random(thread uint& state) {
    return float(next_random_bits(state) >> 8) * (1.0f / 16777216.0f);
}

#if ZN_PART != 2
kernel void reference_probe(
    uint thread_index [[thread_position_in_grid]], SCENE_ARGUMENTS, device float4* linear_picture [[buffer(16)]],
    device const uint2* pixels [[buffer(17)]], device const uint4* points [[buffer(18)]]
) {
    uint probe_count = frame.point_count; // (here the number of listed pixels)
    uint probe_index = thread_index / 64u, path_group = thread_index % 64u;
    if (probe_index >= probe_count) return;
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
        stored_light,
        &frame,
        first_geometry,
        object_of_geometry,
        lamps,
        reflectance_table,
        nullptr,
        attribute_values,
        attribute_table,
        graph_parameters,
        frame.attribute_count
    };
    CameraSample sample = camera_samples[0];
    float2 picture_place = float2(pixels[probe_index]) + 0.5f;
    float across_picture = picture_place.x / float(frame.width) - 0.5f,
        up_picture = 0.5f - picture_place.y / float(frame.height);
    float3 direction =
        normalize(
            sample.to_picture_middle.xyz + across_picture * sample.picture_width_vector.xyz +
                up_picture * sample.picture_height_vector.xyz
        );
    Hit hit = trace_closest(
        structure, scene, sample.eye.xyz, direction, frame.clip_start, INFINITY, MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR,
        0.5f
    );
    if (!hit.found) {
        if (path_group == 0) {
            linear_picture[probe_index] = float4(-1.0f);
            linear_picture[probe_count + probe_index] = float4(-1.0f);
        }
        return;
    }
    Surface surface = surface_at(
        scene, hit, direction, hit.distance, RayView{hit.distance * frame.pixel_angle, float4(sample.eye.xyz, 1.0f)}
    );
    hit = face_with_light(structure, scene, hit, direction);
    if (path_group == 0)
        linear_picture[probe_count + probe_index] =
            float4(
                stored_light_at(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front), hit.distance
            );
    // the cell's three points: light, 0/1 buried or not (+ 2: turned over), and their weights
    if (path_group == 0) {
        PointsAround points_near = points_around(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
        for (int corner_index = 0; corner_index < 3; ++corner_index)
            linear_picture[66 * probe_count + probe_index * 4u + uint(corner_index)] =
                float4(stored_light[points_near.points[corner_index]]);
        linear_picture[66 * probe_count + probe_index * 4u + 3u] =
            float4(points_near.weights[0], points_near.weights[1], points_near.weights[2], 0.0f);
        // ... their places, and the share of the view that is closed within the length their burial is judged by
        for (int corner_index = 0; corner_index < 3; ++corner_index) {
            uint4 point = points[points_near.points[corner_index]];
            float3 place, normal, face_normal;
            float spacing;
            place_of_point(
                objects[OBJECT_OF_POINT(point.x)], meshes[objects[OBJECT_OF_POINT(point.x)].mesh_index], point,
                positions,
                normals, indices, 0.25f, place, normal, face_normal, spacing
            );
            if (fmod(float(stored_light[points_near.points[corner_index]].w), 4.0f) >= 2.0f) {
                normal = -normal;
                face_normal = -face_normal;
            }
            linear_picture[70 * probe_count + probe_index * 6u + uint(corner_index)] = float4(place, spacing);
            float3 origin = place + face_normal * (2e-4f + 4e-6f * length(place));
            linear_picture[70 * probe_count + probe_index * 6u + 3u + uint(corner_index)] = float4(
                closed_share(structure, origin, normal, face_normal, reach_of_burying(spacing, 0.25f, point.w > 0xffu)),
                closed_share(structure, origin, normal, face_normal, 0.02f), shift_of_point(point.w)
            );
        }
    }
    float3 tangent =
        abs(surface.normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), surface.normal)) : float3(1, 0, 0);
    float3 bitangent = cross(surface.normal, tangent);
    uint random_state = (probe_index * 9781u + path_group * 6271u + 17u) * 0x9e3779b9u;
    float3 light_sum = float3(0.0f);
    const uint PATHS_PER_THREAD = 64; // 64 threads x 64 = 4096 paths
    for (uint path_index = 0; path_index < PATHS_PER_THREAD; ++path_index) {
        float random_a = next_random(random_state), random_b = next_random(random_state);
        float3 ray_direction = normalize(
            tangent * (sqrt(random_a) * cos(2.0f * PI * random_b)) +
            bitangent * (sqrt(random_a) * sin(2.0f * PI * random_b)) + surface.normal * sqrt(1.0f - random_a)
        );
        if (dot(ray_direction, surface.face_normal) <= 0.0f) continue;
        float3 ray_start = surface.place + surface.face_normal * (1e-4f + 2e-6f * length(surface.place));
        float3 path_throughput = float3(1.0f), path_light = float3(0.0f);
        for (uint bounce_index = 0; bounce_index < max(frame.ray_count, 1u); ++bounce_index) {
            Hit next_hit = trace_closest(
                structure, scene, ray_start, ray_direction, 0.0f, INFINITY, MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR,
                0.5f
            );
            if (!next_hit.found) {
                path_light += path_throughput * sky_of_other_rays(scene, sky_for_light, ray_direction);
                break;
            }
            Surface next_surface =
                surface_at(scene, next_hit, ray_direction, next_hit.distance + 1000.0f, RayView{0.0f, float4(0.0f)});
            if (next_surface.transmission > 0.5f) {
                ray_start = next_surface.place -
                    next_surface.face_normal * (1e-4f + 2e-6f * length(next_surface.place));
                path_throughput *= next_surface.transmission * next_surface.base_color;
                continue;
            }
            float3 bounce_reflectance = next_surface.surface_weight * reflectance_at_bounce(
                scene, next_surface, ray_direction
            );
            path_light += path_throughput * next_surface.emission;
            float ray_start_lift = 1e-4f + 2e-6f * length(next_surface.place);
            float3 arriving_light = float3(0.0f);
            if (flags_of(frame) & F_SUN) {
                float cos_sun = dot(next_surface.normal, frame.sun_direction.xyz);
                if (cos_sun > 0.0f && dot(next_surface.face_normal, frame.sun_direction.xyz) > 0.0f)
                    arriving_light += frame.sun_irradiance.rgb * cos_sun *
                        transmittance(
                                    structure, scene, next_surface.place + next_surface.face_normal * ray_start_lift,
                                    frame.sun_direction.xyz, INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                        );
            }
            for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index) {
                float3 to_lamp;
                float has_highlight;
                arriving_light += light_of_lamp(
                    structure, scene, lamps[lamp_index], next_surface.place, next_surface.normal,
                    next_surface.face_normal, ray_start_lift, float2(
                        next_random(random_state), next_random(random_state)
                    ), to_lamp, has_highlight
                );
            }
            path_light += path_throughput * bounce_reflectance / PI * arriving_light;
            path_throughput *= bounce_reflectance;
            if (max3(path_throughput.x, path_throughput.y, path_throughput.z) < 1e-3f) break;
            float3 next_tangent = abs(next_surface.normal.z) < 0.999f
                ? normalize(cross(float3(0, 0, 1), next_surface.normal))
                : float3(1, 0, 0);
            float3 next_bitangent = cross(next_surface.normal, next_tangent);
            float random_c = next_random(random_state), random_d = next_random(random_state);
            ray_direction = normalize(
                next_tangent * (sqrt(random_c) * cos(2.0f * PI * random_d)) +
                next_bitangent * (sqrt(random_c) * sin(2.0f * PI * random_d)) +
                next_surface.normal * sqrt(1.0f - random_c)
            );
            if (dot(ray_direction, next_surface.face_normal) <= 0.0f) break;
            ray_start = next_surface.place + next_surface.face_normal * ray_start_lift;
        }
        light_sum += path_light;
    }
    // the sum over the 64 threads of a pixel goes through device memory
    linear_picture[2 * probe_count + thread_index] = float4(light_sum, 0.0f);
    threadgroup_barrier(mem_flags::mem_device);
    if (path_group == 0) {
        float3 sum = float3(0.0f);
        for (uint path_group_index = 0; path_group_index < 64u; ++path_group_index)
            sum += linear_picture[2 * probe_count + probe_index * 64u + path_group_index].rgb;
        float3 stored_directly = float3(0.0f);
        for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index)
            if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f)
                stored_directly += light_of_area(surface.place, surface.normal, lamps[lamp_index]);
        linear_picture[probe_index] = float4(sum * (PI / float(64u * PATHS_PER_THREAD)) + stored_directly, 0.0f);
    }
}

#endif
// The raster: one pass per sample writes (object, triangle) of the closest covering surface at the pixel centre, with
// the sample's camera, shutter time and shift in the pixel (the geometry is moved by the shift the other way, so the
// raster's pixel centre sees what the ray at centre + shift sees). Depth as float, 1 near and 0 far; the greater one
// wins.
struct RasterVertex {
    float4 position [[position]];
    uint object [[flat]];
};

vertex RasterVertex raster_vertex(
    uint vertex_index [[vertex_id]], uint object_index [[instance_id]],
    device const packed_float3* positions [[buffer(1)]], device const InstanceRecord* objects [[buffer(7)]],
    constant FrameRecord& frame [[buffer(13)]], constant CameraSample& sample [[buffer(14)]]
) {
    InstanceRecord object = objects[object_index];
    float3 from_eye = place_to_world(object, float3(positions[vertex_index])) - sample.eye.xyz;
    float width = length(sample.picture_width_vector.xyz), height = length(sample.picture_height_vector.xyz);
    float3 right = sample.picture_width_vector.xyz / width, up = sample.picture_height_vector.xyz / height;
    float view_depth = dot(from_eye, sample.view_direction.xyz);
    float shift_right = dot(sample.to_picture_middle.xyz, right), shift_up = dot(sample.to_picture_middle.xyz, up);
    RasterVertex result;
    result.position = float4(
        2.0f * (dot(from_eye, right) - shift_right * view_depth) / width -
            2.0f * sample.pixel_offset_lamp_and_lobe_numbers.x * view_depth / float(frame.width),
        2.0f * (dot(from_eye, up) - shift_up * view_depth) / height +
            2.0f * sample.pixel_offset_lamp_and_lobe_numbers.y * view_depth / float(frame.height),
        frame.clip_start, view_depth
    );
    result.object = object_index;
    return result;
}

// For objects without alpha or culling. A fragment function that may discard keeps the chip from dropping hidden pixels
// before they are shaded.
fragment uint2 raster_solid(RasterVertex in [[stage_in]], uint triangle_index [[primitive_id]]) {
    return uint2(in.object, triangle_index);
}

fragment uint2 raster_with_alpha_test(
    RasterVertex in [[stage_in]], uint triangle_index [[primitive_id]], bool is_front_facing [[front_facing]],
    float3 bary [[barycentric_coord]], device const float2* uvs [[buffer(3)]], device const uint* indices [[buffer(4)]],
    device const ushort* material_slots [[buffer(5)]], device const MeshRecord* meshes [[buffer(6)]],
    device const InstanceRecord* objects [[buffer(7)]], device const uint* material_indices [[buffer(8)]],
    device const MaterialRecord* materials [[buffer(9)]], device const TexArg* textures [[buffer(10)]]
) {
    InstanceRecord object = objects[in.object];
    if (object.material_count_and_hit_bits & 0x80000000u) {
        MeshRecord mesh = meshes[object.mesh_index];
        uint material_slot = material_slots[mesh.first_triangle + triangle_index] & 0xfffu;
        MaterialRecord material =
            materials[material_indices[object.first_material + min(
                material_slot, (object.material_count_and_hit_bits & 0x1fffffffu) - 1
            )]];
        if ((material.flags & MF_CULLS_BACK) && !is_front_facing) discard_fragment();
        if (material.flags & MF_ALPHA) {
            float alpha = material.alpha;
            if (material.alpha_texture >= 0) {
                uint first_index = mesh.first_index + triangle_index * 3;
                float2 uv = bary.x * uvs[mesh.first_vertex + indices[first_index]] +
                    bary.y * uvs[mesh.first_vertex + indices[first_index + 1]] +
                    bary.z * uvs[mesh.first_vertex + indices[first_index + 2]];
                float4 texel = textures[material.alpha_texture].t.sample(
                    repeating_sampler, float2(uv.x, 1.0f - uv.y), level(0.0f)
                );
                alpha *= (material.flags & MF_ALPHA_FROM_BASE_COLOR) ? texel.a : texel.r;
            }
            // (a graph's alpha is 1 here: its transparency is evaluated at the hit, in the kernel)
            if (material.alpha_mode == 1 ? alpha < 0.5f : alpha <= 0.0f) discard_fragment();
        }
    }
    return uint2(in.object, triangle_index);
}

// The hit of the camera ray on the rasterized triangle: exact distance to its plane, the place in it clamped into the
// triangle (the raster and the ray may disagree by rounding at an edge). By Möller and Trumbore.
Hit hit_and_face_from_raster(
    thread const Scene& scene, uint2 object_and_triangle, float3 origin, float3 direction, thread float3& face_normal
) {
    Hit hit;
    hit.found = false;
    hit.distance = INFINITY;
    hit.coverage = 0.0f;
    if (object_and_triangle.x == 0xffffffffu) return hit;
    InstanceRecord object = scene.objects[object_and_triangle.x];
    MeshRecord mesh = scene.meshes[object.mesh_index];
    uint first_index = mesh.first_index + object_and_triangle.y * 3;
    float3 corner_a = place_to_world(object, float3(scene.positions[mesh.first_vertex + scene.indices[first_index]])),
           corner_b =
               place_to_world(object, float3(scene.positions[mesh.first_vertex + scene.indices[first_index + 1]])),
           corner_c =
               place_to_world(object, float3(scene.positions[mesh.first_vertex + scene.indices[first_index + 2]]));
    float3 edge_ab = corner_b - corner_a, edge_ac = corner_c - corner_a;
    float3 across_ac = cross(direction, edge_ac);
    float determinant = dot(edge_ab, across_ac);
    if (abs(determinant) < 1e-20f) return hit;
    float inverse_determinant = 1.0f / determinant;
    float3 from_corner = origin - corner_a;
    float bary_b = dot(from_corner, across_ac) * inverse_determinant;
    float3 across_ab = cross(from_corner, edge_ab);
    float bary_c = dot(direction, across_ab) * inverse_determinant;
    float distance = dot(edge_ac, across_ab) * inverse_determinant;
    bary_b = clamp(bary_b, 0.0f, 1.0f);
    bary_c = clamp(bary_c, 0.0f, 1.0f);
    float bary_sum = bary_b + bary_c;
    if (bary_sum > 1.0f) {
        bary_b /= bary_sum;
        bary_c /= bary_sum;
    }
    hit.found = distance > 0.0f;
    hit.distance = distance;
    hit.instance_index = object_and_triangle.x;
    hit.triangle_index = object_and_triangle.y;
    hit.bary = float2(bary_b, bary_c);
    float3 unscaled_normal = cross(edge_ab, edge_ac);
    hit.is_front = dot(direction, unscaled_normal) < 0.0f;
    face_normal = normalize(hit.is_front ? unscaled_normal : -unscaled_normal);
    return hit;
}

Hit hit_from_raster(thread const Scene& scene, uint2 object_and_triangle, float3 origin, float3 direction) {
    float3 face_normal;
    Hit hit = hit_and_face_from_raster(scene, object_and_triangle, origin, direction, face_normal);
    if (object_and_triangle.x != 0xffffffffu && hit.distance != INFINITY)
        hit.coverage = coverage_of_hit(scene, hit, direction, false);
    return hit;
}
