// `surface_at` turns a hit into a material ready for light: colour, roughness, metal, normal, glow, what shines through
// (record `Surface`), from the simple materials or from the scene's compiled Blender nodes. With solid glass in the
// scene (ZN_SOLID_GLASS) also how a ray is bent and dimmed in it. In: a hit and how wide the ray is there. Called after
// every hit that is shaded.

inline float2 sky_uv(float3 direction) {
    float u = -atan2(direction.y, direction.x) / (2.0f * PI) + 0.5f;
    float v = atan2(direction.z, length(direction.xy)) / PI + 0.5f;
    return float2(u, 1.0f - v);
}

struct Surface {
    float3 place, normal, face_normal;
    float2 uv;
    float3 base_color;
    float metallic, roughness, transmission, ior, specular, surface_weight;
    float3 emission;
    float footprint_level;
    bool gets_haze;
    int reflectance_slot, emission_slot;
    uint lobe;
    bool is_from_graph;
    float3 behind;
#ifdef ZN_SOLID_GLASS
    bool is_solid_glass;
    uint material_flags;
    float3 absorption;
#endif
};

// The normal of a bumped metal comes turned already (`surface_at`), so `share_outside_face` does not see it. This is
// its share, where a mirror ray is sent. Turned means: the view is mirrored to just above the face.
inline float share_of_turned_metal(thread const Surface& surface, float3 direction) {
    if (surface.metallic <= 0.5f) return 1.0f;
    float cos_turned = dot(surface.normal, surface.face_normal);
    return cos_turned < 0.9999f && dot(reflect(direction, surface.normal), surface.face_normal) < 0.0102f
        ? 1.0f - 0.3f * sqrt(saturate(1.0f - cos_turned * cos_turned))
        : 1.0f;
}

// How a ray sees the graphs: its width at the hit, and the eye. The eye's fourth number is 1 where the haze reads the
// distance to it (Blender's View Distance: from the camera, whatever the ray), and 0 where there is no haze (stored
// light: haze between a surface and the camera is no light in the scene).
struct RayView {
    float ray_width;
    float4 eye_and_haze;
};

Surface surface_at(thread const Scene& scene, Hit hit, float3 direction, float way_from_eye, RayView view) {
    InstanceRecord object = scene.objects[hit.instance_index];
    MeshRecord meshes = scene.meshes[object.mesh_index];
    uint first_index = meshes.first_index + hit.triangle_index * 3;
    uint vertex_0 = meshes.first_vertex + scene.indices[first_index],
         vertex_1 = meshes.first_vertex + scene.indices[first_index + 1],
         vertex_2 = meshes.first_vertex + scene.indices[first_index + 2];
    float weight_1 = hit.bary.x, weight_2 = hit.bary.y, weight_0 = 1.0f - weight_1 - weight_2;
    float3 place_0 = scene.positions[vertex_0], place_1 = scene.positions[vertex_1],
           place_2 = scene.positions[vertex_2];
    Surface surface;
    surface.place = place_to_world(object, weight_0 * place_0 + weight_1 * place_1 + weight_2 * place_2);
    float3 edge_1 = direction_to_world(object, place_1 - place_0),
           edge_2 = direction_to_world(object, place_2 - place_0);
    float3 normal_by_area = cross(edge_1, edge_2);
    float double_area = length(normal_by_area);
    surface.face_normal = double_area > 0.0f ? normal_by_area / double_area : float3(0, 0, 1);
    float3 smooth_normal = weight_0 * float3(scene.normals[vertex_0]) + weight_1 * float3(scene.normals[vertex_1]) +
        weight_2 * float3(scene.normals[vertex_2]);
    surface.normal = normalize(normal_to_world(object, smooth_normal));
    if (!all(isfinite(surface.normal))) surface.normal = surface.face_normal;
    // normals turned against the winding follow the winding
    if (dot(surface.normal, surface.face_normal) < 0.0f) surface.normal = -surface.normal;
    float2 uv_0 = scene.uvs[vertex_0], uv_1 = scene.uvs[vertex_1], uv_2 = scene.uvs[vertex_2];
    surface.uv = weight_0 * uv_0 + weight_1 * uv_1 + weight_2 * uv_2;
    float2 uv_edge_1 = uv_1 - uv_0, uv_edge_2 = uv_2 - uv_0;
    float uv_area = abs(uv_edge_1.x * uv_edge_2.y - uv_edge_1.y * uv_edge_2.x);
    float cos_view = max(abs(dot(direction, surface.face_normal)), 0.15f);
    float pixel_width = way_from_eye * scene.frame->pixel_angle / cos_view; // a pixel's size on the surface
    surface.footprint_level = log2(max(pixel_width * sqrt(uv_area / max(double_area, 1e-12f)), 1e-12f));
    if (!hit.is_front) {
        surface.face_normal = -surface.face_normal;
        surface.normal = -surface.normal;
    }

    MaterialRecord material = scene.materials[material_index(scene, object, meshes, hit.triangle_index)];
    surface.base_color = material.base_color.rgb;
    if (material.base_color_texture >= 0)
        surface.base_color *=
            sample_texture(scene, material.base_color_texture, surface.uv, surface.footprint_level).rgb;
    surface.metallic = material.metallic;
    if (material.metallic_texture >= 0)
        surface.metallic *= sample_texture(scene, material.metallic_texture, surface.uv, surface.footprint_level).b;
    surface.roughness = material.roughness;
    if (material.roughness_texture >= 0)
        surface.roughness *= sample_texture(scene, material.roughness_texture, surface.uv, surface.footprint_level).g;
    surface.transmission = material.transmission;
    surface.ior = material.ior;
    surface.specular = material.specular;
    surface.surface_weight = material.surface_weight;
    surface.lobe = LOBE_PRINCIPLED;
    surface.is_from_graph = false;
    surface.behind = float3(0.0f);
    surface.reflectance_slot = material.reflectance_slot;
    surface.emission_slot = material.emission_slot;
    surface.gets_haze = (material.flags & MF_HAZE) != 0;
    surface.emission = material.emission.rgb;
    if (material.flags & MF_GRAPH) {
        ZnPoint point = graph_point(
            scene, object, meshes, material, hit.triangle_index, hit.bary, hit.is_front, surface.place, surface.normal,
            surface.face_normal, direction, view.ray_width,
            view.eye_and_haze.w > 0.0f ? length(surface.place - view.eye_and_haze.xyz) : 0.0f
        );
        point.uses_bumps = view.eye_and_haze.w > 0.0f;
        ZnSurface graph;
        ask_graph(point, material.graph_function, scene.graph_parameters + material.first_parameter, graph);
        // the haze is part of the graph
        surface.is_from_graph = true;
        surface.gets_haze = false;
        surface.behind = saturate(graph.behind);
        surface.emission = graph.emission;
        surface.lobe = material.graph_lobe;
        surface.base_color = max(graph.base_color, 0.0f);
        surface.surface_weight = graph.principled_weight;
        surface.metallic = saturate(graph.metallic);
        surface.roughness = saturate(graph.roughness);
        surface.specular = max(graph.specular, 0.0f);
        surface.transmission = saturate(graph.transmission);
        surface.ior = max(graph.ior, 1.0f);
        if (material.graph_lobe == LOBE_DIFFUSE) {
            surface.base_color = max(graph.diffuse, 0.0f);
            surface.surface_weight = 1.0f;
            surface.metallic = 0.0f;
            surface.specular = 0.0f;
            surface.roughness = 1.0f;
            surface.transmission = 0.0f;
        } else if (material.graph_lobe == LOBE_GLOSSY) {
            surface.base_color = max(graph.glossy, 0.0f);
            surface.surface_weight = 1.0f;
            surface.metallic = 1.0f;
            surface.specular = 0.0f;
            surface.roughness = saturate(graph.glossy_roughness);
            surface.transmission = 0.0f;
        } else if (all(isfinite(graph.normal)))
            surface.normal = graph.normal;
#if defined(ZN_IMAGES) &&                                                                                              \
    !defined(ZN_KEEPS_BUMPED_NORMALS) // (not in scenes without pictures, whose results stay as they were)
        // A bumped normal must not mirror the view into the surface itself: it is turned towards the face until the
        // mirrored ray just clears it. Metal only: other surfaces need this normal for their diffuse light. (The
        // mirror's share: `share_of_turned_metal`)
        if (surface.metallic > 0.5f) surface.normal = normal_for_mirror(surface.normal, surface.face_normal, direction);
#endif
    }
    if (material.emission_texture >= 0)
        surface.emission *= sample_texture(scene, material.emission_texture, surface.uv, surface.footprint_level).rgb;
    if (material.normal_texture >= 0 && material.normal_strength > 0.0f) {
        float uv_area_signed = uv_edge_1.x * uv_edge_2.y - uv_edge_1.y * uv_edge_2.x;
        if (abs(uv_area_signed) > 1e-12f) {
            float3 tangent = (edge_1 * uv_edge_2.y - edge_2 * uv_edge_1.y) / uv_area_signed;
            float3 bitangent_by_uv = (edge_2 * uv_edge_1.x - edge_1 * uv_edge_2.x) / uv_area_signed;
            float3 old_normal = surface.normal;
            tangent = tangent - old_normal * dot(old_normal, tangent);
            float tangent_length = length(tangent);
            if (tangent_length > 1e-12f) {
                tangent /= tangent_length;
                float handedness = dot(cross(old_normal, tangent), bitangent_by_uv) < 0.0f ? -1.0f : 1.0f;
                float3 bitangent = cross(old_normal, tangent) * handedness;
                float3 mapped_normal_color =
                    sample_texture(scene, material.normal_texture, surface.uv, surface.footprint_level).rgb * 2.0f -
                    1.0f;
                float3 mapped_normal = normalize(
                    tangent * mapped_normal_color.x + bitangent * mapped_normal_color.y +
                        old_normal * mapped_normal_color.z
                );
                float3 mixed_normal = normalize(mix(old_normal, mapped_normal, material.normal_strength));
                if (all(isfinite(mixed_normal))) surface.normal = mixed_normal;
            }
        }
    }
    if (dot(surface.normal, surface.face_normal) < 0.0f)
        surface.normal =
            normalize(surface.normal - surface.face_normal * (dot(surface.normal, surface.face_normal) * 1.01f));
#ifdef ZN_SOLID_GLASS
    surface.is_solid_glass = surface.transmission > 0.0f && bends_light(scene, hit.instance_index, hit.triangle_index);
    surface.material_flags = uint(material.flags);
    surface.absorption = (material.flags & MF_ABSORB) ? material.base_color.rgb : float3(0.0f);
#endif
    return surface;
}
#ifdef ZN_SOLID_GLASS
// The mirrored and the bent ray, what each carries (all that comes in is 1), and half the width of the lobe that rough
// glass gives.
struct BentRays {
    float3 mirrored_direction, bent_direction, mirrored_share, bent_share;
    float half_width;
};

// `random`: two numbers for rough glass. `is_spread`: the ray is spread already; then the same two numbers serve again,
// turned round, so that both faces throw the ray the same way (and each a little less, 0.8): with 16 samples two
// numbers can be spread evenly, four cannot. So few samples would show as so many shifted images, so the pixels of a 4
// x 4 block take others.
inline BentRays
bend_ray(thread const Surface& surface, bool is_front, float3 direction, float2 random, bool is_spread, uint2 pixel) {
    BentRays bent_rays;
    float3 half_normal = surface.normal;
    if (dot(half_normal, direction) > -1e-4f) half_normal = surface.face_normal;
    float lobe_width = 0.8f * surface.roughness * surface.roughness;
    bent_rays.half_width = 0.5f * lobe_width;
    if (lobe_width > 1e-4f) {
        // (within a pixel the 16 numbers stay as evenly spread as they are: a pixel moves them by up to a quarter of
        // the way to the next one)
        uint2 place_in_block = uint2((0xd8u >> (2u * (pixel.x & 3u))) & 3u, (0xd8u >> (2u * (pixel.y & 3u))) & 3u);
        random = fract(random + (float2(place_in_block) + 0.5f) / 16.0f);
        float tilt_angle = atan(lobe_width * sqrt(random.x / max(1.0f - random.x, 1e-3f))),
              turn_angle = 2.0f * PI * random.y + (is_spread ? PI : 0.0f);
        float3 lobe_tangent =
            abs(half_normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), half_normal)) : float3(1, 0, 0);
        float3 half_vector = normalize(
            lobe_tangent * (sin(tilt_angle) * cos(turn_angle)) +
                cross(half_normal, lobe_tangent) * (sin(tilt_angle) * sin(turn_angle)) +
            half_normal * cos(tilt_angle)
        );
        if (dot(half_vector, direction) < -1e-3f) half_normal = half_vector;
    }
    float ior_ratio = is_front ? 1.0f / surface.ior : surface.ior; // of the side that it comes from over the other one
    float mirrored_share_of_light = fresnel_dielectric(dot(half_normal, direction), 1.0f / ior_ratio);
    bent_rays.mirrored_direction = reflect(direction, half_normal);
    if (dot(bent_rays.mirrored_direction, surface.face_normal) <= 0.0f)
        bent_rays.mirrored_direction = reflect(direction, surface.face_normal);
    bent_rays.bent_direction = refract(direction, half_normal, ior_ratio);
    if (dot(bent_rays.bent_direction, bent_rays.bent_direction) < 0.5f) {
        bent_rays.bent_direction = refract(direction, surface.face_normal, ior_ratio);
        mirrored_share_of_light = 1.0f;
    }
    if (dot(bent_rays.bent_direction, surface.face_normal) >= -1e-4f)
        bent_rays.bent_direction = dot(bent_rays.bent_direction, bent_rays.bent_direction) < 0.5f
            ? direction
            : normalize(
                  bent_rays.bent_direction - surface.face_normal * (dot(
                      bent_rays.bent_direction, surface.face_normal
                  ) + 1e-3f)
              );
    bool is_tinted = (surface.material_flags & (MF_TINTED | MF_NO_MIRROR)) != 0u;
    bent_rays.mirrored_share = (surface.material_flags & MF_NO_MIRROR)
        ? float3(0.0f)
        : mirrored_share_of_light * (is_tinted ? surface.base_color : float3(1.0f));
    bent_rays.bent_share = (surface.material_flags & MF_NO_MIRROR)
        ? (mirrored_share_of_light >= 1.0f ? float3(0.0f) : surface.base_color)
        : (1.0f - mirrored_share_of_light) * (is_tinted ? surface.base_color : sqrt(max(surface.base_color, 0.0f)));
    return bent_rays;
}

inline float2 numbers_of_sample(uint sample_index, uint sample_count) {
    return float2(radical_inverse(sample_index), float(sample_index) / float(sample_count));
}

inline float3 light_after_way(thread const Surface& surface, bool is_front, float way_length) {
    return is_front ? float3(1.0f) : exp(-surface.absorption * way_length);
}
#endif
#if defined(ZN_SOLID_GLASS) || defined(ZN_MIRRORS_SHOW_LAMPS)
// An area lamp that mirrors show (Blender's Ray Visibility > Glossy).
inline bool is_shown_in_mirrors(LampRecord lamp) {
    return kind_of_lamp(lamp) < 1.5f && lamp.direction_and_cone.w < -2.5f;
}

// What a ray sees of the lamps themselves, between two distances. `sees_all`: a ray that has been in glass; else a
// mirror ray (ZN_MIRRORS_SHOW_LAMPS), which sees only those that mirrors show. (On other ways lamps are not seen: their
// light is worked out at the surfaces.) `spread`: how wide rough glass has made the ray. The lamp gets soft edges to
// match; a few rays would hit or miss it by chance.
inline float part_inside(float offset_from_edge, float half_width, float blur) {
    return blur < 1e-3f * half_width
        ? float(abs(offset_from_edge) <= half_width)
        : saturate((offset_from_edge + half_width) / blur + 0.5f) - saturate(
            (offset_from_edge - half_width) / blur + 0.5f
        );
}

inline float3 light_of_seen_lamps(
    thread const Scene& scene, float3 origin, float3 direction, float to_distance, float cone_spread,
    float from_distance = 0.0f, bool sees_all = true
) {
    float3 light = float3(0.0f);
    for (uint lamp_index = 0; lamp_index < scene.frame->lamp_count; ++lamp_index) {
        LampRecord lamp = scene.lamps[lamp_index];
        if (kind_of_lamp(lamp) < 1.5f) {
            if (!sees_all && !is_shown_in_mirrors(lamp)) continue;
            float cos_lamp = dot(direction, lamp.direction_and_cone.xyz);
            if (cos_lamp >= -1e-5f) continue;
            float distance = dot(lamp.center_and_kind.xyz - origin, lamp.direction_and_cone.xyz) / cos_lamp;
            if (distance <= from_distance || distance >= to_distance) continue;
            float3 from_center = origin + direction * distance - lamp.center_and_kind.xyz;
            float part_u = dot(from_center, lamp.side_u_and_shadow.xyz) /
                max(dot(lamp.side_u_and_shadow.xyz, lamp.side_u_and_shadow.xyz), 1e-12f),
                  part_v = dot(from_center, lamp.side_v_and_radius.xyz) /
                max(dot(lamp.side_v_and_radius.xyz, lamp.side_v_and_radius.xyz), 1e-12f);
            float blur = 4.0f * cone_spread * distance, half_u = length(lamp.side_u_and_shadow.xyz),
                  half_v = length(lamp.side_v_and_radius.xyz);
            if (kind_of_lamp(lamp) > 0.5f) {
                float mean_radius = 0.5f * (half_u + half_v);
                light += lamp.radiance_and_blend.rgb *
                    saturate((1.0f - sqrt(
                        part_u * part_u + part_v * part_v
                    )) * mean_radius / max(blur, 1e-4f * mean_radius) +
                             0.5f) *
                    (mean_radius * mean_radius / (mean_radius * mean_radius + 0.25f * blur * blur));
            } else
                light += lamp.radiance_and_blend.rgb * part_inside(part_u * half_u, half_u, blur) *
                    part_inside(part_v * half_v, half_v, blur);
        } else if (sees_all && lamp.side_v_and_radius.w > 0.0f && kind_of_lamp(lamp) < 2.5f) {
            float3 from_center = lamp.center_and_kind.xyz - origin;
            float distance = dot(from_center, direction);
            if (distance <= 0.0f || distance >= to_distance) continue;
            float blur = 2.0f * cone_spread * distance,
                  radius_squared = lamp.side_v_and_radius.w * lamp.side_v_and_radius.w + blur * blur;
            if (dot(from_center, from_center) - distance * distance < radius_squared)
                light += lamp.radiance_and_blend.rgb / (PI * radius_squared);
        }
    }
    return light;
}
#endif

#ifdef ZN_SOLID_GLASS
// A lamp's light goes straight through solid glass, dimmed by what each face mirrors away and by the colour: the light
// arrives, but it is not gathered into a bright spot (no caustics).
float3 light_through_solid_glass(thread const Scene& scene, thread const Hit& hit, float3 direction) {
    Surface surface = surface_at(scene, hit, direction, hit.distance, RayView{0.0f, float4(0.0f)});
    float mirrored_share = (surface.material_flags & MF_NO_MIRROR)
        ? 0.0f
        : fresnel_dielectric(dot(surface.normal, direction), surface.ior);
    // (A face met at a slant throws the light aside. So a ball's shadow is light in the middle and dark at the rim,
    // half as dark as a solid one's on the whole, as Cycles has it.)
    float cos_normal = abs(dot(surface.normal, direction));
    mirrored_share = 1.0f - (1.0f - mirrored_share) * mix(1.0f, cos_normal, saturate(2.0f * (surface.ior - 1.0f)));
    return surface.behind +
        surface.surface_weight * surface.transmission * (1.0f - mirrored_share) *
        ((surface.material_flags & (MF_TINTED | MF_NO_MIRROR)) ? surface.base_color
                                                               : sqrt(max(surface.base_color, 0.0f)));
}
#endif
