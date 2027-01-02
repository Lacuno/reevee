// Light that comes straight from a source: the sky by direction, the sun's and the lamps' highlights (GGX), and
// `light_of_lamp`: what one lamp gives a place, with its shadow ray or, where the caller knows the shadow already,
// without. In: a place, its normal, a lamp. Out: light. Used by the pictures and by the stored light.

inline float3 sky_of_camera(thread const Scene& scene, texture2d<float> sky, float3 direction) {
    if (flags_of(*scene.frame) & F_SKY)
        return sky.sample(clamping_sampler, sky_uv(direction)).rgb * scene.frame->sky_strength;
    if (flags_of(*scene.frame) & F_AMBIENT) return scene.frame->ambient_light.rgb;
    return float3(0.0f);
}

// What all rays but the camera's see when they leave the scene.
inline float3 sky_of_other_rays(thread const Scene& scene, texture2d<float> sky_for_light, float3 direction) {
    if (flags_of(*scene.frame) & F_AMBIENT) return scene.frame->ambient_light.rgb;
    if (flags_of(*scene.frame) & F_SKY)
        return sky_for_light.sample(clamping_sampler, sky_uv(direction)).rgb * scene.frame->sky_strength;
    return float3(0.0f);
}

// How much light a rough mirror sends back in all, as f0 * x + y (Karis' split sum), from a table made at the start
// (src/records/reflectance_table.rs: 32 x 32 over the cosine of the view and the roughness, height-correlated Smith,
// the same D and V as below). A fitted curve fell to 0 for rough surfaces seen at a flat angle (roughness 0.95, cosine
// 0.3: 0.010, and the integral with the lost multiple scattering is 0.03), which made eaves a third too dark against
// Cycles.
#define REFLECTANCE_TABLE_SIDE 32

inline float2 reflectance_of_lobe(thread const Scene& scene, float cos_view, float roughness) {
    float column_at = saturate(cos_view) * float(REFLECTANCE_TABLE_SIDE) - 0.5f,
          row_at = saturate(roughness) * float(REFLECTANCE_TABLE_SIDE) - 0.5f;
    column_at = clamp(column_at, 0.0f, float(REFLECTANCE_TABLE_SIDE - 1));
    row_at = clamp(row_at, 0.0f, float(REFLECTANCE_TABLE_SIDE - 1));
    uint column = min(uint(column_at), uint(REFLECTANCE_TABLE_SIDE - 2)),
         row = min(uint(row_at), uint(REFLECTANCE_TABLE_SIDE - 2));
    float within_x = column_at - float(column), within_y = row_at - float(row);
    device const float2* table_entry = scene.reflectance_table + row * REFLECTANCE_TABLE_SIDE + column;
    return mix(
        mix(table_entry[0], table_entry[1], within_x),
        mix(table_entry[REFLECTANCE_TABLE_SIDE], table_entry[REFLECTANCE_TABLE_SIDE + 1], within_x), within_y
    );
}

// Light that bounces between the microfacets, which the single bounce loses, as a factor on it: 1 + f0 (1 - E) / E.
inline float3 gain_of_more_bounces(float3 f0, float2 reflectance) {
    return 1.0f + f0 * (1.0f / max(reflectance.x + reflectance.y, 0.05f) - 1.0f);
}

inline float3 reflectance_with_f0(float3 f0, float2 reflectance) {
    return (f0 * reflectance.x + reflectance.y) * gain_of_more_bounces(f0, reflectance);
}

// The mirror share of a rough surface, where the light around it stands in for a mirror ray. A bump or a normal map can
// turn the normal so far that the view would mirror into the surface: seen at such a flat angle the share grows many
// times too large (blue sky in a roof's grooves). As for metal in `surface_at`, the normal is turned back until the
// mirrored ray just clears the face, and what part of the lobe still points into the face is left out. A surface
// without a bump keeps its share exactly.
#ifndef LOST_SHARE_OF_TURNED_LOBE
#define LOST_SHARE_OF_TURNED_LOBE 0.3f
#endif
inline float3 mirrored_share_of_rough(
    thread const Scene& scene, thread const Surface& surface, float3 direction, float3 f0, float3 share
) {
    float cos_turned = dot(surface.normal, surface.face_normal);
#ifdef KEEP_SHARE_OF_TURNED_LOBE // (a test: the share as it was)
    return share;
#endif
    if (cos_turned > 0.9999f) return share;
    float3 mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, direction);
    cos_turned = dot(mirror_normal, surface.face_normal);
    if (surface.lobe == LOBE_PRINCIPLED)
        share =
            min(share,
                reflectance_with_f0(
                    f0, reflectance_of_lobe(scene, max(-dot(mirror_normal, direction), 1e-4f), surface.roughness)
                ));
    return share * (1.0f - LOST_SHARE_OF_TURNED_LOBE * sqrt(saturate(1.0f - cos_turned * cos_turned)));
}

// `f0`: what a surface mirrors when seen straight on, `f90`: at a grazing angle (the usual names).
inline float3 fresnel_schlick(float3 f0, float3 f90, float cos_angle) {
    float grazing_share = pow(1.0f - saturate(cos_angle), 5.0f);
    return f0 + (f90 - f0) * grazing_share;
}

inline float3
ggx_highlight(float3 normal, float3 to_eye, float3 to_light, float roughness, float3 f0, float3 f90 = float3(1.0f)) {
    float alpha = max(roughness * roughness, 0.01f);
    float3 half_way = normalize(to_eye + to_light);
    float NoH = saturate(dot(normal, half_way)), NoV = max(dot(normal, to_eye), 1e-4f),
          NoL = max(dot(normal, to_light), 1e-4f), VoH = saturate(dot(to_eye, half_way));
    float alpha_squared = alpha * alpha;
    float denominator = NoH * NoH * (alpha_squared - 1.0f) + 1.0f;
    float D = alpha_squared / (PI * denominator * denominator);
    float smith_view = NoL * sqrt(NoV * NoV * (1.0f - alpha_squared) + alpha_squared),
          smith_light = NoV * sqrt(NoL * NoL * (1.0f - alpha_squared) + alpha_squared);
    float Vis = 0.5f / max(smith_view + smith_light, 1e-6f); // height-correlated Smith, divided by 4 NoL NoV
    return D * Vis * fresnel_schlick(f0, f90, VoH);
}

inline float3 direction_around(float3 normal, float3 local_direction) {
    float3 tangent = abs(normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), normal)) : float3(1, 0, 0);
    float3 bitangent = cross(normal, tangent);
    return normalize(tangent * local_direction.x + bitangent * local_direction.y + normal * local_direction.z);
}

inline float2 point_on_disc(float2 random) {
    float x = 2.0f * random.x - 1.0f, y = 2.0f * random.y - 1.0f;
    if (x == 0.0f && y == 0.0f) return float2(0.0f);
    float radius, angle;
    if (abs(x) > abs(y)) {
        radius = x;
        angle = (PI / 4.0f) * (y / x);
    } else {
        radius = y;
        angle = PI / 2.0f - (PI / 4.0f) * (x / y);
    }
    return radius * float2(cos(angle), sin(angle));
}

// EEVEE's cutoff of weak light (--light-threshold): a lamp ends at a distance (0: never).
inline float window_of_lamp(LampRecord lamp, float3 place) {
    if (lamp.slot_area_and_cutoff.w <= 0.0f) return 1.0f;
    float distance_squared =
        length_squared(place - lamp.center_and_kind.xyz) / (lamp.slot_area_and_cutoff.w * lamp.slot_area_and_cutoff.w);
    float rest_of_range = saturate(1.0f - distance_squared * distance_squared);
    return rest_of_range * rest_of_range;
}

// The light at a place from a one-sided surface that shines evenly, without a shadow, exact: the polygon is cut at the
// place's horizon, then E = L / 2 * |sum of angle_i * (N . G_i)| over its sides (Lambert's formula). `other_light`:
// what is there without this lamp. A rectangle so far away or so faint that its middle taken as a point gives the same
// to 1/1000 of that light needs no corners (0: always the corners).
float3 light_of_area(float3 place, float3 normal, LampRecord lamp, float other_light = 0.0f) {
    float3 from_lamp = place - lamp.center_and_kind.xyz;
    if (dot(from_lamp, lamp.direction_and_cone.xyz) <= 0.0f) return float3(0.0f);
    float distance_window = window_of_lamp(lamp, place);
    if (distance_window <= 0.0f) return float3(0.0f);
    if (other_light > 0.0f && kind_of_lamp(lamp) < 0.5f) {
        float height = -dot(normal, from_lamp),
              half_extent = abs(dot(normal, lamp.side_u_and_shadow.xyz)) + abs(dot(normal, lamp.side_v_and_radius.xyz));
        if (height + half_extent <= 0.0f) return float3(0.0f);
        if (height > half_extent) { // (all of it above the surface's horizon)
            float side_u_squared = length_squared(lamp.side_u_and_shadow.xyz),
                  side_v_squared = length_squared(lamp.side_v_and_radius.xyz),
                      distance_squared = length_squared(from_lamp);
            float3 light = lamp.radiance_and_blend.rgb *
                (4.0f * sqrt(side_u_squared * side_v_squared) * height * dot(from_lamp, lamp.direction_and_cone.xyz) /
                 (distance_squared * distance_squared) * distance_window);
            if (max3(light.x, light.y, light.z) * (side_u_squared + side_v_squared) <
                0.001f * other_light * distance_squared)
                return light;
        }
    }
    float3 corners[8];
    int corner_count;
    if (kind_of_lamp(lamp) < 0.5f) {
        corner_count = 4;
        corners[0] = -from_lamp - lamp.side_u_and_shadow.xyz - lamp.side_v_and_radius.xyz;
        corners[1] = -from_lamp + lamp.side_u_and_shadow.xyz - lamp.side_v_and_radius.xyz;
        corners[2] = -from_lamp + lamp.side_u_and_shadow.xyz + lamp.side_v_and_radius.xyz;
        corners[3] = -from_lamp - lamp.side_u_and_shadow.xyz + lamp.side_v_and_radius.xyz;
    } else {
        // a disk or an ellipse as the regular octagon of the same area
        corner_count = 8;
        // sqrt(pi / (2 sqrt 2)): an octagon whose corners are this far out has the ellipse's area
        const float corner_distance = 1.0539150f;
        for (int corner_index = 0; corner_index < 8; ++corner_index) {
            float corner_angle = float(corner_index) * (PI / 4.0f);
            corners[corner_index] = -from_lamp +
                corner_distance * (cos(corner_angle) * lamp.side_u_and_shadow.xyz +
                    sin(corner_angle) * lamp.side_v_and_radius.xyz);
        }
    }
    float3 cut_corners[12];
    int cut_count = 0;
    // (each corner's dot product and unit vector are computed once)
    float first_height = dot(normal, corners[0]), height_here = first_height;
    for (int corner_index = 0; corner_index < corner_count; ++corner_index) {
        bool is_last = corner_index + 1 == corner_count;
        float3 corner_here = corners[corner_index], next_corner = corners[is_last ? 0 : corner_index + 1];
        float height_next = is_last ? first_height : dot(normal, next_corner);
        if (height_here >= 0.0f) cut_corners[cut_count++] = corner_here;
        if ((height_here >= 0.0f) != (height_next >= 0.0f))
            cut_corners[cut_count++] =
                corner_here + (next_corner - corner_here) * (height_here / (height_here - height_next));
        height_here = height_next;
    }
    if (cut_count < 3) return float3(0.0f);
    float sum = 0.0f;
    float3 first_corner_direction = normalize(cut_corners[0]), corner_here = first_corner_direction;
    for (int corner_index = 0; corner_index < cut_count; ++corner_index) {
        float3 next_corner = corner_index + 1 == cut_count
            ? first_corner_direction : normalize(cut_corners[corner_index + 1]);
        float3 normal_of_side = cross(corner_here, next_corner);
        float length_of_normal = length(normal_of_side);
        if (length_of_normal > 1e-7f)
            sum += acos(
                clamp(dot(corner_here, next_corner), -1.0f, 1.0f)
            ) * dot(normal, normal_of_side / length_of_normal);
        corner_here = next_corner;
    }
    return lamp.radiance_and_blend.rgb * (0.5f * abs(sum) * distance_window);
}

// A lamp's corners and its middle, just inside.
constant float2 LAMP_TEST_POINTS[5] = {
    float2(0.03f, 0.03f), float2(0.97f, 0.97f), float2(0.03f, 0.97f), float2(0.97f, 0.03f), float2(0.5f, 0.5f)
};

// The point of a lamp that a shadow ray aims at. `place` is where it starts, `random` two numbers.
inline void aim_at_lamp(LampRecord lamp, float3 place, float2 random, thread float3& target) {
    if (kind_of_lamp(lamp) < 1.5f) {
        float2 on_lamp = 2.0f * random - 1.0f;
        if (kind_of_lamp(lamp) > 0.5f) on_lamp = point_on_disc(random);
        target = lamp.center_and_kind.xyz + on_lamp.x * lamp.side_u_and_shadow.xyz +
            on_lamp.y * lamp.side_v_and_radius.xyz;
        return;
    }
    target = lamp.center_and_kind.xyz;
    if (lamp.side_v_and_radius.w > 0.0f) {
        float3 to_lamp = normalize(lamp.center_and_kind.xyz - place);
        float3 disc_tangent = abs(to_lamp.z) < 0.999f ? normalize(cross(float3(0, 0, 1), to_lamp)) : float3(1, 0, 0);
        float2 on_lamp = point_on_disc(random) * lamp.side_v_and_radius.w;
        target += disc_tangent * on_lamp.x + cross(to_lamp, disc_tangent) * on_lamp.y;
    }
}

// The light that a lamp gives a matt surface, with its shadow when the lamp casts one. `random`: this sample's two
// numbers, the same for every pixel. An area: the exact light without a shadow times the visibility of one point on the
// lamp (exact where nothing blocks it). A point or spot: I cos / r^2, with a shadow ray to a point of its sphere; then
// `to_lamp` and `has_highlight` serve the highlight.
float3 light_of_lamp(
    instance_acceleration_structure structure, thread const Scene& scene, LampRecord lamp, float3 place, float3 normal,
    float3 face_normal, float ray_start_lift, float2 random, thread float3& to_lamp, thread float& has_highlight,
    float3 known_visibility, thread float3& visibility, float other_light = 0.0f
) {
    visibility = float3(-1.0f); // (nothing traced)
    has_highlight = 0.0f;
    float lamp_kind = kind_of_lamp(lamp);
    float3 light;
    float3 target;
    if (lamp_kind < 1.5f) {
        light = light_of_area(place, normal, lamp, other_light);
        if (max3(light.x, light.y, light.z) <= 0.0f || lamp.side_u_and_shadow.w < 0.5f) return light;
    } else {
        float3 to_lamp_point = lamp.center_and_kind.xyz - place;
        float distance_squared = max(dot(to_lamp_point, to_lamp_point), 1e-8f);
        float3 direction = to_lamp_point * rsqrt(distance_squared);
        float cos_normal = dot(normal, direction);
        if (cos_normal <= 0.0f || dot(face_normal, direction) <= 0.0f) return float3(0.0f);
        float in_cone = 1.0f;
        if (lamp_kind > 2.5f) { // a spot: a cone with a soft edge
            float cos_cone = dot(-direction, lamp.direction_and_cone.xyz);
            // (stretched: an ellipse)
            if (any(lamp.side_u_and_shadow.xyz != 0.0f))
                cos_cone *= rsqrt(
                    max(cos_cone * cos_cone +
                            dot(direction, lamp.side_u_and_shadow.xyz) * dot(direction, lamp.side_u_and_shadow.xyz) +
                            dot(direction, lamp.side_v_and_radius.xyz) * dot(direction, lamp.side_v_and_radius.xyz),
                        1e-12f)
                );
            if (cos_cone <= lamp.direction_and_cone.w) return float3(0.0f);
            if (lamp.radiance_and_blend.w > 0.0f)
                in_cone = smoothstep(0.0f, 1.0f, (cos_cone - lamp.direction_and_cone.w) / lamp.radiance_and_blend.w);
        }
        light = lamp.radiance_and_blend.rgb * (in_cone * cos_normal / distance_squared * window_of_lamp(lamp, place));
        to_lamp = direction;
        has_highlight = 1.0f;
        if (lamp.side_u_and_shadow.w < 0.5f) return light;
    }
    if (known_visibility.x >= 0.0f) return light * known_visibility; // (its visibility is known: no ray)
    aim_at_lamp(lamp, place, random, target);
    float3 ray_start = place + face_normal * ray_start_lift;
    float3 shadow_way = target - ray_start;
    float distance = length(shadow_way);
    if (distance <= 1e-6f) return light;
    float3 passed_light = transmittance(
        structure, scene, ray_start, shadow_way / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
    );
    visibility = passed_light;
    return light * passed_light;
}

inline float3 light_of_lamp(
    instance_acceleration_structure structure, thread const Scene& scene, LampRecord lamp, float3 place, float3 normal,
    float3 face_normal, float ray_start_lift, float2 random, thread float3& to_lamp, thread float& has_highlight
) {
    float3 visibility;
    return light_of_lamp(
        structure, scene, lamp, place, normal, face_normal, ray_start_lift, random, to_lamp, has_highlight,
        float3(-1.0f),
        visibility
    );
}

#ifdef ZN_MIRRORS_SHOW_LAMPS
// The shine of lamps that mirrors show, on a surface too rough for a mirror ray: four points of the lamp, a shadow ray
// to one of them. (A lamp in the stored light is part of the light around and left out here. Smoother surfaces see the
// lamp with their mirror ray. So no light comes twice.)
float3 shine_of_lamps(
    instance_acceleration_structure structure, thread const Scene& scene, thread const Surface& surface, float3 to_eye,
    float ray_start_lift, float2 random, float3 f0, float3 f90
) {
    float3 light = 0.0f, ray_start = surface.place + surface.face_normal * ray_start_lift;
    for (uint lamp_index = 0; lamp_index < scene.frame->lamp_count; ++lamp_index) {
        LampRecord lamp = scene.lamps[lamp_index];
        if (!is_shown_in_mirrors(lamp) || lamp.slot_area_and_cutoff.z > 0.5f) continue;
        float3 shine_sum = 0.0f, target = 0.0f;
        for (uint quarter_index = 0; quarter_index < 4u; ++quarter_index) {
            float3 point;
            aim_at_lamp(
                lamp, surface.place, fract(random + float2(quarter_index & 1u, quarter_index >> 1) * 0.5f), point
            );
            if (quarter_index == 0u) target = point;
            float3 to_lamp_point = point - surface.place;
            float distance_squared = max(dot(to_lamp_point, to_lamp_point), 1e-8f);
            to_lamp_point *= rsqrt(distance_squared);
            float cos_normal = dot(surface.normal, to_lamp_point), cos_lamp = -dot(
                to_lamp_point, lamp.direction_and_cone.xyz
            );
            if (cos_normal > 0.0f && cos_lamp > 0.0f && dot(surface.face_normal, to_lamp_point) > 0.0f)
                shine_sum += ggx_highlight(surface.normal, to_eye, to_lamp_point, surface.roughness, f0, f90) *
                    (cos_normal * cos_lamp / distance_squared);
        }
        shine_sum *= 0.25f * lamp.slot_area_and_cutoff.y * lamp.radiance_and_blend.rgb;
        if (max3(shine_sum.x, shine_sum.y, shine_sum.z) < 1e-4f) continue;
        if (lamp.side_u_and_shadow.w > 0.5f) {
            float3 to_lamp_point = target - ray_start;
            float distance = max(length(to_lamp_point), 1e-6f);
            shine_sum *= transmittance(
                structure, scene, ray_start, to_lamp_point / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE,
                MASK_SHADOW_CLEAR
            );
        }
        light += shine_sum;
    }
    return light;
}
#endif
