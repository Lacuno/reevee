// `tween_seen` notes for each pixel of a picture what stands in its middle: the thing behind the panes, its distance,
// what it mirrors, which of the moving things may throw a shadow on it. Runs after the raster of every picture of a
// --tween run. In: the visibility pictures. Out: the tables that `tween` compares.

#if ZN_PART != 2
kernel void tween_seen(
    uint2 pixel [[thread_position_in_grid]], SCENE_ARGUMENTS, device uint4* seen [[buffer(16)]],
    device uint4* mirror_hits [[buffer(17)]], constant uint& rule_bits [[buffer(18)]],
    constant float4* boxes [[buffer(19)]], constant uint* odd_objects [[buffer(24)]],
    device half4* mirror_shares [[buffer(27)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    MAKE_SCENE;
    uint pixel_count = frame.width * frame.height, pixel_index = pixel.y * frame.width + pixel.x, nearest_sample = 0u;
    float least_distance = 1e9f;
    device uint2* mirrored_table = reinterpret_cast<device uint2*>(seen + pixel_count);
    for (uint sample_index = 0; sample_index < frame.sample_count; ++sample_index) {
        float2 pixel_shift = camera_samples[sample_index].pixel_offset_lamp_and_lobe_numbers.xy;
        float from_middle = dot(pixel_shift, pixel_shift) + 0.02f * abs(
            camera_samples[sample_index].lamp_place_and_shutter_time.z
        );
        if (from_middle < least_distance) {
            least_distance = from_middle;
            nearest_sample = sample_index;
        }
    }
    if (rule_bits & 4u) mirror_shares[pixel_index] = 0.0h;
    constant CameraSample& sample = camera_samples[nearest_sample];
    mirrored_table[pixel_index] = uint2(0xfffffffeu, 0u);
    mirror_hits[pixel_index] = 0u;
    // (all four tables, before the way out for the sky: the buffer has served another picture)
    device uint4* answers_table =
        reinterpret_cast<device uint4*>(highlights_of(seen, pixel_count) + ((pixel_count + 3u) & ~3u));
    highlights_of(seen, pixel_count)[pixel_index] = 0.0f;
    if (all((pixel & 1u) == 0u)) answers_table[block_of_pixel(pixel, uint2(frame.width, frame.height))] = 0u;
    uint2 object_and_triangle = raster.read(pixel, nearest_sample).xy;
    seen[pixel_index] = uint4(0xffffffffu, 0u, as_type<uint>(1e9f), 0u);
    if (object_and_triangle.x == 0xffffffffu) return;
    float3 direction = camera_ray(frame, sample, pixel), origin = sample.eye.xyz;
    Hit hit = hit_from_raster(scene, object_and_triangle, origin, direction), first_hit = hit;
    uint seen_mark_bits = 0u;
    float along_view = dot(direction, sample.view_direction.xyz);
    // (glass that lets the view through is no solid thing here, whatever its cover: what one sees lies behind it,
    // straight on, as the shading goes)
    bool sees_through = false;
    {
        Hit hit_behind = hit;
        if (!hit_behind.found || hit_behind.coverage < 0.5f)
            hit_behind = trace_closest(
                structure, scene, origin, direction, frame.clip_start, INFINITY, MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR,
                0.5f
            );
        for (uint layer_index = 0; layer_index < 16u && hit_behind.found &&
            is_clear_here(scene, hit_behind, origin, direction); ++layer_index) {
            sees_through = true;
            hit_behind = trace_closest(
                structure, scene, origin, direction, hit_behind.distance * 1.00002f + 1e-5f, INFINITY,
                MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR, 0.5f
            );
        }
        if (sees_through || !hit.found || hit.coverage < 0.5f)
            hit = hit_behind;
        else if (hit.coverage < 0.97f && !(rule_bits & 64u))
            seen_mark_bits |= SEEN_VEIL;
    }
    if (!first_hit.found || first_hit.coverage < 0.5f || sees_through) {
        seen_mark_bits = SEEN_PANE;
        // what it looks through, every layer: they all move their own way
        // (in one go, whatever its order, not a ray a layer)
        LayersOnWay layers;
        layers.frame = &frame;
        layers.odd_objects = odd_objects;
        layers.marks = 0u;
        layers.hash_of_layers_sum = 0u;
        layers.count = 0u;
        visit_all_hits(
            structure, frame.intersection_arguments.through,
            ray(origin, direction, frame.clip_start, hit.found ? hit.distance * 0.99999f : INFINITY),
            MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR, layers
        );
        seen_mark_bits |= layers.marks;
        uint hash_of_layers = layers.hash_of_layers_sum, layer_count = layers.count;
        // Each pane mirrors a moving thing at a place of its own, with a window seen from the side 60 pixels and more
        // from the first one's image: these images are layers too.
        for (uint layer_index = 0; layer_index < layer_count && ((rule_bits >> 8) & 255u); ++layer_index) {
            InstanceRecord object = objects[layers.objects[layer_index]];
            MeshRecord mesh = meshes[object.mesh_index];
            uint first_index = mesh.first_index + layers.triangles[layer_index] * 3u;
            float3 corner = place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index]])),
                   normal = normalize(cross(
                       place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 1u]])) -
                           corner,
                       place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 2u]])) - corner
                   ));
            if (dot(normal, direction) > 0.0f) normal = -normal;
            float3 place = origin + direction * layers.distances[layer_index],
                mirrored_way = reflect(direction, normal);
            place += normal * (1e-4f + 2e-6f * length(place));
            if (!crosses_box(boxes, (rule_bits >> 8) & 255u, place, mirrored_way, INFINITY)) continue;
            Hit mirrored_hit = trace_closest(
                structure, scene, place, mirrored_way, 0.0f, INFINITY, MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR, 0.5f
            );
            if (!mirrored_hit.found ||
                (mirrored_hit.instance_index < 2048u &&
                 !((odd_objects[66u + (mirrored_hit.instance_index >> 5)] >> (mirrored_hit.instance_index & 31u)) & 1u)))
                continue;
            uint mixed_hash = (mirrored_hit.instance_index + 4097u) * 2654435761u;
            hash_of_layers += (mixed_hash ^ (mixed_hash >> 15)) * 2246822519u;
        }
        seen_mark_bits |= (((hash_of_layers * 2654435761u) >> 13) | 1u) << 13;
    }
#ifdef ZN_SOLID_GLASS
    // What solid glass shows moves in no way that is known here: drawn. So is what mirrors it or is seen through a pane
    // with it behind.
    if ((first_hit.found && bends_light(scene, first_hit.instance_index, first_hit.triangle_index)) ||
        (hit.found && bends_light(scene, hit.instance_index, hit.triangle_index)))
        seen_mark_bits |= SEEN_UNEVEN_CHANGE;
    {
        float mirror_strength;
        Hit next_hit = first_hit;
        float3 ray_start = origin, ray_direction = direction;
        for (uint mirror_index = 0; mirror_index < 4u && next_hit.found &&
            !(seen_mark_bits & SEEN_UNEVEN_CHANGE); ++mirror_index) {
            if (bends_light(scene, next_hit.instance_index, next_hit.triangle_index)) {
                seen_mark_bits |= SEEN_UNEVEN_CHANGE;
                break;
            }
            Surface surface = surface_at(
                scene, next_hit, ray_direction, next_hit.distance,
                RayView{next_hit.distance * frame.pixel_angle, float4(origin, 1.0f)}
            );
            if (surface.lobe == LOBE_DIFFUSE || !(surface.roughness < frame.roughest_mirror)) break;
            float3 mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, ray_direction);
            float f0_dielectric = (surface.ior - 1.0f) / (surface.ior + 1.0f);
            f0_dielectric *= f0_dielectric * 2.0f * surface.specular;
            float3 reflected_share = surface.lobe == LOBE_PRINCIPLED
                ? reflectance_with_f0(
                      mix(float3(f0_dielectric), surface.base_color, surface.metallic),
                      reflectance_of_lobe(scene, max(dot(mirror_normal, -ray_direction), 1e-4f), surface.roughness)
                  )
                : surface.base_color;
            mirror_strength = max3(reflected_share.x, reflected_share.y, reflected_share.z) * surface.surface_weight;
            if (mirror_strength < 0.02f && surface.transmission <= 0.05f) break;
            float3 mirrored_way = reflect(ray_direction, mirror_normal);
            if (dot(mirrored_way, surface.face_normal) <= 0.0f) mirrored_way =
                reflect(ray_direction, surface.face_normal);
            ray_start = surface.place + surface.face_normal * (1e-4f + 2e-6f * length(surface.place));
            ray_direction = mirrored_way;
            next_hit = trace_closest(
                structure, scene, ray_start, ray_direction, 0.0f, INFINITY, MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR,
                0.5f
            );
        }
    }
#endif
    float highlight_strength = 0.0f;
    if ((rule_bits & 1u) && first_hit.found) {
        Surface surface = surface_at(
            scene, first_hit, direction, first_hit.distance,
            RayView{first_hit.distance * frame.pixel_angle, float4(origin, 1.0f)}
        );
        float3 mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, direction);
        float f0_dielectric = (surface.ior - 1.0f) / (surface.ior + 1.0f);
        f0_dielectric *= f0_dielectric * 2.0f * surface.specular;
        float3 reflected_ahead = surface.lobe == LOBE_PRINCIPLED
            ? mix(float3(f0_dielectric), surface.base_color, surface.metallic)
            : surface.base_color;
        float3 reflected_share = reflectance_with_f0(
            reflected_ahead, reflectance_of_lobe(scene, max(dot(mirror_normal, -direction), 1e-4f), surface.roughness)
        );
        float mirror_strength = max3(reflected_share.x, reflected_share.y, reflected_share.z) * surface.surface_weight;
        highlight_strength = highlight_levels(
            scene, frame, structure, color_table, surface, first_hit, direction,
            sample.sun_direction_and_lobe_number.xyz
        );
        if (first_hit.coverage < 0.97f && surface.lobe != LOBE_GLOSSY && first_hit.coverage > 0.03f &&
            !(rule_bits & 64u))
            seen_mark_bits |= SEEN_VEIL;
        if (!(seen_mark_bits & (SEEN_PANE | SEEN_VEIL)) && surface.transmission <= 0.0f &&
            (surface.lobe == LOBE_GLOSSY ||
             (1.0f - surface.metallic) * max3(surface.base_color.x, surface.base_color.y, surface.base_color.z) <
                 0.03f))
            seen_mark_bits |= SEEN_PURE_MIRROR;
        if (!(rule_bits & 128u) &&
            mirror_strength > 0.2f *
                    (mirror_strength + (1.0f - surface.metallic) * dot(
                        surface.base_color, float3(0.2126f, 0.7152f, 0.0722f)
                    )))
            seen_mark_bits |= SEEN_STRONG_MIRROR;
        bool is_sharp = surface.lobe != LOBE_DIFFUSE &&
            (surface.roughness < frame.roughest_mirror || surface.transmission > 0.0f),
             is_flat = dot(surface.normal, surface.face_normal) > 0.9995f && is_flat_here(scene, first_hit);
#ifdef ZN_MIRRORS_SHOW_LAMPS
        // a lamp in the mirror image moves otherwise than what lies behind it
        if (is_sharp && mirror_strength > 0.004f) {
            float3 mirrored_way = reflect(direction, mirror_normal);
            if (dot(mirrored_way, surface.face_normal) <= 0.0f) mirrored_way = reflect(direction, surface.face_normal);
            float3 ray_start = surface.place + surface.face_normal * (1e-4f + 2e-6f * length(surface.place)),
                   lamp_light = light_of_seen_lamps(
                                    scene, ray_start, mirrored_way, INFINITY,
                                    0.5f * surface.roughness * surface.roughness + 0.002f, 0.0f, false
                                ) *
                reflected_share * surface.surface_weight;
            if (max3(lamp_light.x, lamp_light.y, lamp_light.z) > 0.002f) {
                Hit mirrored_hit = trace_closest(
                    structure, scene, ray_start, mirrored_way, 0.0f, INFINITY,
                    MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR,
                    0.5f
                );
                lamp_light = light_of_seen_lamps(
                    scene, ray_start, mirrored_way, mirrored_hit.found ? mirrored_hit.distance : INFINITY,
                    0.5f * surface.roughness * surface.roughness + 0.002f, 0.0f, false
                );
                if (max3(lamp_light.x, lamp_light.y, lamp_light.z) > 0.0f) seen_mark_bits |= SEEN_UNEVEN_CHANGE;
            }
        }
#endif
        // what moves, seen in a rough or a curved mirror: its image has soft edges or a motion nobody knows
        if (is_sharp && mirror_strength > 0.004f && (rule_bits >> 16) && !(rule_bits & 8u) &&
            !(is_flat && surface.roughness < 0.05f)) {
            float3 mirrored_way = reflect(direction, mirror_normal);
            if (meets_grown_box(
                    boxes + 2u * ((rule_bits >> 8) & 255u), rule_bits >> 16, surface.place, mirrored_way,
                    6.0f * surface.roughness * surface.roughness + 0.01f
                ))
                seen_mark_bits |= SEEN_UNEVEN_CHANGE;
        }
        if (is_sharp && !is_flat && mirror_strength > 0.02f && surface.roughness < 0.15f && !(rule_bits & 16u)) {
            seen_mark_bits |= SEEN_CURVED_MIRROR;
            float3 mirrored_way = reflect(direction, mirror_normal);
            if (dot(mirrored_way, surface.face_normal) <= 0.0f) mirrored_way = reflect(direction, surface.face_normal);
            Hit mirrored_hit = trace_closest(
                structure, scene, surface.place + surface.face_normal * (1e-4f + 2e-6f * length(surface.place)),
                mirrored_way, 0.0f, INFINITY, MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR, 0.5f
            );
            if (mirrored_hit.found && mirrored_hit.instance_index >= 0xffffu) seen_mark_bits |= SEEN_UNEVEN_CHANGE;
            mirrored_table[pixel_index] = uint2(
                mirrored_hit.found ? mirrored_hit.instance_index & 0xffffu : 0xffffu,
                as_type<uint>(mirrored_hit.found ? (first_hit.distance + mirrored_hit.distance) * along_view : 1e9f)
            );
        }
        if (surface.lobe != LOBE_DIFFUSE && surface.roughness < frame.roughest_mirror &&
            max3(
                reflected_share.x, reflected_share.y, reflected_share.z
            ) > (seen_mark_bits ? 0.004f : 0.02f) && is_flat) {
            float3 mirrored_way = reflect(direction, surface.face_normal);
            Hit mirrored_hit = trace_closest(
                structure, scene, surface.place + surface.face_normal * (1e-4f + 2e-6f * length(surface.place)),
                mirrored_way, 0.0f, INFINITY, MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR, 0.5f
            );
            // (the mirrored object, 0xffff none; << 16 a hash of what the mirror ray passes on its way, a half clear
            // ribbon)
            MirrorWay mirror_way = {&frame, odd_objects, rule_bits, 0u, 0u};
            visit_all_hits(
                structure, frame.intersection_arguments.via,
                ray(surface.place + surface.face_normal * (1e-4f + 2e-6f * length(surface.place)), mirrored_way, 0.0f,
                    mirrored_hit.found ? mirrored_hit.distance * 0.99999f : INFINITY),
                MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR, mirror_way
            );
            seen_mark_bits |= mirror_way.marks;
            uint hash_of_way = mirror_way.hash_of_layers_sum;
            // the shadow of something that moves, on what a strong mirror shows: nothing in the pictures beside this
            // one tells of it
            uint box_count_nearby = rule_bits >> 16;
            if (mirrored_hit.found && box_count_nearby && mirror_strength > 0.1f && !(rule_bits & 32u)) {
                constant float4* boxes_nearby = boxes + 2u * ((rule_bits >> 8) & 255u);
                float3 mirrored_place = surface.place + mirrored_way * mirrored_hit.distance, mirrored_normal;
                hit_and_face_from_raster(
                    scene, uint2(
                        mirrored_hit.instance_index, mirrored_hit.triangle_index
                    ), surface.place, mirrored_way, mirrored_normal
                );
                if (dot(mirrored_normal, mirrored_way) > 0.0f) mirrored_normal = -mirrored_normal;
                float3 ray_start = mirrored_place + mirrored_normal * (1e-4f + 2e-6f * length(mirrored_place));
                bool is_dark = false;
                if ((flags_of(frame) & F_SUN) &&
                    dot(mirrored_normal, sample.sun_direction_and_lobe_number.xyz) > 0.02f &&
                    crosses_box(
                        boxes_nearby, box_count_nearby, ray_start, sample.sun_direction_and_lobe_number.xyz, INFINITY
                    )) {
                    float3 passed_light = transmittance(
                        structure, scene, ray_start, sample.sun_direction_and_lobe_number.xyz, INFINITY,
                        MASK_SHADOW_OPAQUE,
                        MASK_SHADOW_CLEAR
                    );
                    is_dark = max3(passed_light.x, passed_light.y, passed_light.z) < 0.8f;
                }
                for (uint lamp_index = 0; lamp_index < min(frame.lamp_count, 31u) && !is_dark; ++lamp_index) {
                    if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f || lamps[lamp_index].side_u_and_shadow.w < 0.5f)
                        continue;
                    float3 to_lamp;
                    aim_at_lamp(lamps[lamp_index], mirrored_place, float2(0.5f), to_lamp);
                    to_lamp -= ray_start;
                    float distance = length(to_lamp);
                    if (dot(mirrored_normal, to_lamp) <= 0.0f ||
                        !crosses_box(boxes_nearby, box_count_nearby, ray_start, to_lamp, 1.0f))
                        continue;
                    float3 passed_light = transmittance(
                        structure, scene, ray_start, to_lamp / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE,
                        MASK_SHADOW_CLEAR
                    );
                    is_dark = max3(passed_light.x, passed_light.y, passed_light.z) < 0.8f;
                }
                if (is_dark) seen_mark_bits |= SEEN_UNEVEN_CHANGE;
            }
            // (the table has 16 bits for the object: a mirror that shows one beyond is drawn)
            mirrored_table[pixel_index] = uint2(
                (mirrored_hit.found ? mirrored_hit.instance_index & 0xffffu : 0xffffu) |
                    (hash_of_way ^ (hash_of_way << 16)) & 0xffff0000u,
                as_type<uint>(mirrored_hit.found ? (first_hit.distance + mirrored_hit.distance) * along_view : 1e9f)
            );
            seen_mark_bits |= SEEN_MIRROR |
                (mirrored_hit.found && (mirrored_hit.instance_index >= 0xffffu || mark_if_odd(
                    odd_objects, mirrored_hit.instance_index
                ))
                     ? SEEN_UNEVEN_CHANGE | SEEN_UNEVEN_CHANGE_IN_MIRROR
                     : 0u);
            mirror_hits[pixel_index] = uint4(
                mirrored_hit.found ? mirrored_hit.triangle_index : 0u,
                mirrored_hit.found ? pack_float_to_unorm2x16(mirrored_hit.bary) : 0u,
                first_hit.instance_index, first_hit.triangle_index
            );
        }
    }
    if ((rule_bits & 1u) && hit.found &&
        (hit.instance_index != first_hit.instance_index || hit.triangle_index != first_hit.triangle_index)) {
        Surface surface = surface_at(
            scene, hit, direction, hit.distance, RayView{hit.distance * frame.pixel_angle, float4(origin, 1.0f)}
        );
        highlight_strength +=
            highlight_levels(
                scene, frame, structure, color_table, surface, hit, direction, sample.sun_direction_and_lobe_number.xyz
            );
    }
    highlights_of(seen, pixel_count)[pixel_index] = highlight_strength;
    uint box_count = (rule_bits >> 8) & 255u;
    uint4 answers = 0u;
    if (hit.found && box_count && all((pixel & 1u) == 0u)) {
        float3 face_normal;
        Hit unused_hit =
            hit_and_face_from_raster(
                scene, uint2(hit.instance_index, hit.triangle_index), origin, direction, face_normal
            );
        (void)unused_hit;
        if (dot(face_normal, direction) > 0.0f) face_normal = -face_normal;
        float3 place = origin + direction * hit.distance,
            ray_start = place + face_normal * (1e-4f + 2e-6f * length(place));
        float3 to_sun = sample.penumbra_directions[((pixel.x >> 1) & 1u) + (pixel.y & 2u)].xyz;
        if ((flags_of(frame) & F_SUN) && dot(face_normal, to_sun) > 0.02f &&
            crosses_box(boxes, box_count, ray_start, to_sun, INFINITY)) {
            float3 passed_light =
                transmittance(structure, scene, ray_start, to_sun, INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR);
            seen_mark_bits |= SEEN_SUN_ASKED;
            note_answer(answers, 31u, passed_light);
        }
        // every lamp that gives it a twentieth of what the strongest gives, and whose way crosses such a box
        float light_of_lamps[31], strongest_light = 0.0f;
        uint lamp_count = min(frame.lamp_count, 31u);
        for (uint lamp_index = 0; lamp_index < lamp_count; ++lamp_index) {
            light_of_lamps[lamp_index] = 0.0f;
            if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f ||
                lamps[lamp_index].side_u_and_shadow.w < 0.5f) continue;
            float3 lamp_direction, visibility;
            float has_highlight;
            float3 light_here = light_of_lamp(
                structure, scene, lamps[lamp_index], place, face_normal, face_normal, 1e-4f, float2(0.5f),
                lamp_direction, has_highlight, float3(1.0f), visibility
            );
            light_of_lamps[lamp_index] = max3(light_here.x, light_here.y, light_here.z);
            strongest_light = max(strongest_light, light_of_lamps[lamp_index]);
        }
        for (uint lamp_index = 0; lamp_index < lamp_count; ++lamp_index) {
            if (light_of_lamps[lamp_index] <= 0.05f * strongest_light ||
                !crosses_box(boxes, box_count, ray_start, lamps[lamp_index].center_and_kind.xyz - ray_start, 1.05f))
                continue;
            float3 to_lamp;
            aim_at_lamp(lamps[lamp_index], place, float2(0.5f), to_lamp);
            to_lamp -= ray_start;
            float distance = length(to_lamp);
            float3 passed_light = transmittance(
                structure, scene, ray_start, to_lamp / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE,
                MASK_SHADOW_CLEAR
            );
            seen_mark_bits |= SEEN_LAMP_ASKED;
            note_answer(answers, lamp_index, passed_light);
        }
    }
    if (all((pixel & 1u) == 0u)) answers_table[block_of_pixel(pixel, uint2(frame.width, frame.height))] = answers;
    if (first_hit.found) seen_mark_bits |= mark_if_odd(odd_objects, first_hit.instance_index);
    if (hit.found) seen_mark_bits |= mark_if_odd(odd_objects, hit.instance_index);
    if (hit.found)
        seen[pixel_index] = uint4(
            hit.instance_index, hit.triangle_index, as_type<uint>(hit.distance * along_view), seen_mark_bits
        );
    else
        seen[pixel_index].w = seen_mark_bits;
}
#endif
