// --tween draws one picture in 16 in full and takes the pixels of the others from finished pictures, moved along. This
// file reads those pictures at places between pixels, holds the marks of what a pixel shows (SEEN_*), and the tables of
// its highlights. Nothing runs here but the two small functions that a ray calls on its way through panes
// (`note_layer`, `note_mirror_way`).

// Pictures between two finished ones (--tween). A picture between two finished ones takes each pixel from both, moved
// along by the exact motion of the surface it shows. Where the two agree the pixel is their mean, weighted by time; the
// others are drawn as always. `tween` fetches the two colours, `tween_test` compares them, `tween_mask_x` and
// `tween_mask_y` widen the mask to what the drawing of a pixel reads around it.
#if ZN_PART != 2
// right, up: unit axes, .w: the picture's width and height at distance 1; place.w, forward.w: the shift along them
struct PictureCamera {
    float4 place, right, up, forward;
};

// way: how far between the group's two ends. compares_ends: 1 they are not the two pictures beside this one. rules,
// bits: 1 panes are kept as two layers, 2 something changes unevenly, 4 the picture before this one starts the group, 8
// the one after it ends it, 16 linear pictures too. In the order of `group_settings` (src/render/draw_between.rs).
struct GroupSettings {
    float time_share;
    uint compares_ends, rule_bits;
    float layers_limit;
};

struct BlendSettings {
    float time_share, pixel_limit, mean_limit, most_spread, detail_limit, test_view, sharpening, strict_limit,
        ends_limit, ends_sharpening, same_limit, causes_not_drawn;
};

inline float2 pixel_of_place(PictureCamera camera, float3 place, uint2 size, thread float& depth) {
    float3 from_camera = place - camera.place.xyz;
    depth = dot(from_camera, camera.forward.xyz);
    return float2(
               (dot(from_camera, camera.right.xyz) / depth - camera.place.w) / camera.right.w + 0.5f,
               0.5f - (dot(from_camera, camera.up.xyz) / depth - camera.forward.w) / camera.up.w
           ) *
        float2(size);
}

// The six weights of a Lanczos filter at once: every sine of the six is one of two angles turned by a fixed step.
inline void six_weights(float subpixel_shift, thread float* weights) {
    if (subpixel_shift < 2e-4f || subpixel_shift > 0.9998f) {
        for (int weight_index = 0; weight_index < 6; ++weight_index)
            weights[weight_index] = weight_index == (subpixel_shift < 0.5f ? 2 : 3) ? 1.0f : 0.0f;
        return;
    }
    float cos_whole, sin_whole = sincos(M_PI_F * subpixel_shift, cos_whole), cos_third,
                     sin_third = sincos(M_PI_F * subpixel_shift / 3.0f, cos_third);
    (void)cos_whole;
    // cos, sin of (number - 2) 60 degrees
    const float STEP_COS[6] = {-0.5f, 0.5f, 1.0f, 0.5f, -0.5f, -1.0f},
                STEP_SIN[6] = {-0.8660254f, -0.8660254f, 0.0f, 0.8660254f, 0.8660254f, 0.0f};
    for (int weight_index = 0; weight_index < 6; ++weight_index) {
        float lobe_angle = M_PI_F * (float(weight_index - 2) - subpixel_shift);
        weights[weight_index] = 3.0f * ((weight_index & 1) ? sin_whole : -sin_whole) *
            (STEP_SIN[weight_index] * cos_third - STEP_COS[weight_index] * sin_third) / (lobe_angle * lobe_angle);
    }
}

float3 read_picture(device const uchar4* picture, float2 place, uint2 size) {
    place -= 0.5f;
    float2 whole_place = floor(place), subpixel_shift = place - whole_place;
    int2 corner = int2(whole_place);
    if (all(min(subpixel_shift, 1.0f - subpixel_shift) < 0.004f)) {
        int2 nearest = clamp(int2(rint(place)), int2(0), int2(size) - 1);
        return float3(picture[nearest.y * int(size.x) + nearest.x].rgb);
    }
    float weights_x[6], weights_y[6], sum_x = 0.0f, sum_y = 0.0f;
    six_weights(subpixel_shift.x, weights_x);
    six_weights(subpixel_shift.y, weights_y);
    for (int weight_index = 0; weight_index < 6; ++weight_index) {
        sum_x += weights_x[weight_index];
        sum_y += weights_y[weight_index];
    }
    float3 sum = 0.0f;
    half3 lowest_color = 256.0h, highest_color = -1.0h;
    int pixel_columns[6];
    for (int x = 0; x < 6; ++x)
        pixel_columns[x] = clamp(corner.x + x - 2, 0, int(size.x) - 1);
    for (int y = 0; y < 6; ++y) {
        float3 row_sum = 0.0f;
        device const uchar4* row = picture + clamp(corner.y + y - 2, 0, int(size.y) - 1) * int(size.x);
        for (int x = 0; x < 6; ++x) {
            half3 color = half3(row[pixel_columns[x]].rgb);
            row_sum += float3(color) * weights_x[x];
            if (x >= 1 && x <= 4 && y >= 1 && y <= 4) {
                lowest_color = min(lowest_color, color);
                highest_color = max(highest_color, color);
            }
        }
        sum += row_sum * weights_y[y];
    }
    return clamp(sum / (sum_x * sum_y), float3(lowest_color), float3(highest_color));
}

// A finished picture's panes are kept as two layers in linear light, `layers`: 2 x half4 a pixel, what lies behind the
// pane (with all but the mirror images) and the mirror images; .w: 1 there is such a pair. They are kept as square
// roots: thin dark lines read between pixels so keep their weight as in the picture itself, not in linear light. This
// reads one layer as `read_picture` does, from the pixels that have one; the four nearest must.
float3 read_layer(device const half4* layers, uint layer_index, float2 place, uint2 size, thread bool& is_usable) {
    place -= 0.5f;
    float2 whole_place = floor(place), subpixel_shift = place - whole_place;
    int2 corner = int2(whole_place);
    float weights_x[6], weights_y[6];
    six_weights(subpixel_shift.x, weights_x);
    six_weights(subpixel_shift.y, weights_y);
    float3 sum = 0.0f, lowest_color = 1e9f, highest_color = -1e9f;
    float weight_sum = 0.0f;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x) {
            int2 pixel = clamp(corner + int2(x - 2, y - 2), int2(0), int2(size) - 1);
            half4 texel = layers[2u * (uint(pixel.y) * size.x + uint(pixel.x)) + layer_index];
            bool is_near = x >= 2 && x <= 3 && y >= 2 && y <= 3;
            float weight = weights_x[x] * weights_y[y];
            if (texel.w < 0.5h) {
                if (is_near && abs(weight) > 0.01f) is_usable = false;
                continue;
            }
            sum += weight * float3(texel.rgb);
            weight_sum += weight;
            if (x >= 1 && x <= 4 && y >= 1 && y <= 4) {
                lowest_color = min(lowest_color, float3(texel.rgb));
                highest_color = max(highest_color, float3(texel.rgb));
            }
        }
    if (weight_sum < 0.5f) {
        is_usable = false;
        return 0.0f;
    }
    sum = clamp(sum / weight_sum, lowest_color, highest_color);
    return sum * sum;
}

// both layers at `place`
void read_both_layers(
    device const half4* layers, float2 place, uint2 size, thread bool& is_usable, thread float3& color_behind,
    thread float3& mirrored_color
) {
    place -= 0.5f;
    float2 whole_place = floor(place), subpixel_shift = place - whole_place;
    int2 corner = int2(whole_place);
    float weights_x[6], weights_y[6];
    six_weights(subpixel_shift.x, weights_x);
    six_weights(subpixel_shift.y, weights_y);
    float weight_sum = 0.0f;
    color_behind = 0.0f;
    mirrored_color = 0.0f;
    float3 lowest_behind = 1e9f, highest_behind = -1e9f, lowest_mirrored = 1e9f, highest_mirrored = -1e9f;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x) {
            int2 pixel = clamp(corner + int2(x - 2, y - 2), int2(0), int2(size) - 1);
            uint texel_index = 2u * (uint(pixel.y) * size.x + uint(pixel.x));
            half4 texel = layers[texel_index];
            bool is_near = x >= 2 && x <= 3 && y >= 2 && y <= 3;
            float weight = weights_x[x] * weights_y[y];
            if (texel.w < 0.5h) {
                if (is_near && abs(weight) > 0.01f) is_usable = false;
                continue;
            }
            float3 behind_here = float3(texel.rgb), mirrored_here = float3(layers[texel_index + 1u].rgb);
            color_behind += weight * behind_here;
            mirrored_color += weight * mirrored_here;
            weight_sum += weight;
            if (x >= 1 && x <= 4 && y >= 1 && y <= 4) {
                lowest_behind = min(lowest_behind, behind_here);
                highest_behind = max(highest_behind, behind_here);
                lowest_mirrored = min(lowest_mirrored, mirrored_here);
                highest_mirrored = max(highest_mirrored, mirrored_here);
            }
        }
    if (weight_sum < 0.5f) {
        is_usable = false;
        return;
    }
    color_behind = clamp(color_behind / weight_sum, lowest_behind, highest_behind);
    mirrored_color = clamp(mirrored_color / weight_sum, lowest_mirrored, highest_mirrored);
    color_behind *= color_behind;
    mirrored_color *= mirrored_color;
}

// What the middle of a pixel shows, panes passed: object, triangle, depth, marks (SEEN_*). Behind the picture's pixels
// a second table, 8 bytes each: what a mirroring first surface shows there, its object and the depth of its mirror
// image. `mirror_hits` holds the rest of the mirrored place, for this picture alone: triangle, place in it, mirroring
// object and triangle.
#define SEEN_PANE 1u
// (asked of one pixel in 2 x 2: does it face the sun, does it see it; which lamps light it, and in a table of their own
// which of them it sees)
#define SEEN_SUN_ASKED 2u
#define SEEN_LAMP_ASKED 8u
// the first surface is half clear and has a colour of its own: two things at once, each with its own motion
#define SEEN_VEIL 256u
#define SEEN_STRONG_MIRROR 4u   // a fifth and more of its light is the mirror image
#define SEEN_PURE_MIRROR 1024u  // nothing but a mirror: no colour of its own, nothing behind it
#define SEEN_CURVED_MIRROR 512u // it mirrors, but is no flat face: no motion of its mirror image is known
#define SEEN_MIRROR 32u
#define SEEN_UNEVEN_CHANGE 64u // something seen, looked through or mirrored here changes its look unevenly: drawn
#define LAYERS_OF_MARKS(w) ((w) >> 13) // which layers it looks through to get there (0: none)
#define SEEN_UNEVEN_CHANGE_IN_MIRROR 128u        // it is the mirror image that does

// (a round thing shaded smooth is not flat, not even in the middle of its faces, where its normal is the face's)
inline bool is_flat_here(thread const Scene& scene, Hit hit) {
    MeshRecord mesh = scene.meshes[scene.objects[hit.instance_index].mesh_index];
    uint first_index = mesh.first_index + hit.triangle_index * 3u;
    float3 normal_a = normalize(float3(scene.normals[mesh.first_vertex + scene.indices[first_index]])),
           normal_b = normalize(float3(scene.normals[mesh.first_vertex + scene.indices[first_index + 1u]])),
           normal_c = normalize(float3(scene.normals[mesh.first_vertex + scene.indices[first_index + 2u]]));
    return min(dot(normal_a, normal_b), dot(normal_a, normal_c)) > 0.9999f;
}

inline bool is_clear_here(thread const Scene& scene, Hit hit, float3 origin, float3 direction) {
    InstanceRecord object = scene.objects[hit.instance_index];
    MaterialRecord material = scene.materials[material_index(
        scene, object, scene.meshes[object.mesh_index], hit.triangle_index
    )];
    return material.transmission > 0.05f ||
        ((material.flags & MF_LETS_VIEW_THROUGH) &&
         surface_at(
             scene, hit, direction, hit.distance, RayView{hit.distance * scene.frame->pixel_angle, float4(origin, 1.0f)}
         )
                 .transmission > 0.05f);
}

// (`odd_objects`: their number, then the first 32; from entry 33 on in the same way what moves: seen in a mirror it
// counts too, for the panes behind the first show it a little beside)
inline uint mark_if_odd(constant uint* odd_objects, uint object_index) {
    if (odd_objects[0] > 32u) return SEEN_UNEVEN_CHANGE;
    for (uint odd_index = 0; odd_index < odd_objects[0]; ++odd_index)
        if (odd_objects[1u + odd_index] == object_index) return SEEN_UNEVEN_CHANGE;
    return 0u;
}

// Does the way from `origin` along `direction` (up to `farthest`) cross one of the boxes in which something moves in
// this group of pictures? Only there a shadow can come and go.
inline bool crosses_box(constant float4* boxes, uint box_count, float3 origin, float3 direction, float farthest) {
    float3 inverse_direction = 1.0f / select(direction, float3(1e-9f), abs(direction) < 1e-9f);
    for (uint box_index = 0; box_index < box_count; ++box_index) {
        float3 to_low = (boxes[2u * box_index].xyz - origin) * inverse_direction,
               to_high = (boxes[2u * box_index + 1u].xyz - origin) * inverse_direction,
               enter_distances = min(to_low, to_high),
               leave_distances = max(to_low, to_high);
        if (max(max3(enter_distances.x, enter_distances.y, enter_distances.z),
            0.0f) <= min(min3(leave_distances.x, leave_distances.y, leave_distances.z), farthest))
            return true;
    }
    return false;
}

// Behind those two tables a third, a number a pixel: how many levels on the screen the lamps' and the sun's highlights
// add there (without their shadows); and a fourth, four words for each 2 x 2 pixels: what is asked for, a bit for each
// lamp and the last one for the sun, and how much of its light comes through, 0 to 7, in three more words of such bits
inline device float* highlights_of(device uint4* seen, uint pixel_count) {
    return reinterpret_cast<device float*>(seen + pixel_count) + 2u * pixel_count;
}

inline device const float* highlights_of(device const uint4* seen, uint pixel_count) {
    return reinterpret_cast<device const float*>(seen + pixel_count) + 2u * pixel_count;
}

inline float highlight_around(device const uint4* seen, int2 pixel, uint2 size) {
    device const float* highlight_of_pixel = highlights_of(seen, size.x * size.y);
    float sum = 0.0f;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            int2 neighbour = clamp(pixel + int2(x, y), int2(0), int2(size) - 1);
            sum += highlight_of_pixel[uint(neighbour.y) * size.x + uint(neighbour.x)];
        }
    return sum / 9.0f;
}

inline uint block_of_pixel(uint2 pixel, uint2 size) {
    return (pixel.y >> 1) * ((size.x + 1u) >> 1) + (pixel.x >> 1);
}

inline device const uint4* answers_of(device const uint4* seen, uint2 size) {
    uint pixel_count = size.x * size.y;
    return reinterpret_cast<device const uint4*>(highlights_of(seen, pixel_count) + ((pixel_count + 3u) & ~3u));
}

inline void note_answer(thread uint4& answers, uint answer_bit, float3 passed) {
    uint visibility_level = uint(rint(7.0f * saturate(max3(passed.x, passed.y, passed.z))));
    answers.x |= 1u << answer_bit;
    answers.y |= (visibility_level & 1u) << answer_bit;
    answers.z |= ((visibility_level >> 1) & 1u) << answer_bit;
    answers.w |= (visibility_level >> 2) << answer_bit;
}

float highlight_levels(
    thread const Scene& scene, constant FrameRecord& frame, instance_acceleration_structure structure,
    texture3d<float> color_table, thread const Surface& surface, Hit hit, float3 direction, float3 to_sun
) {
    if (surface.lobe == LOBE_DIFFUSE) return 0.0f;
    float f0_dielectric = (surface.ior - 1.0f) / (surface.ior + 1.0f);
    f0_dielectric *= f0_dielectric * 2.0f * surface.specular;
    float3 reflected_ahead = surface.lobe == LOBE_PRINCIPLED
        ? mix(float3(f0_dielectric), surface.base_color, surface.metallic)
        : surface.base_color,
           reflected_at_rim = surface.lobe == LOBE_PRINCIPLED ? float3(1.0f) : reflected_ahead, highlights = 0.0f,
           other_light = 0.0f;
    float roughness = max(surface.roughness, 0.08f);
    float3 diffuse_color = (1.0f - surface.transmission) * (1.0f - surface.metallic) * surface.base_color *
        (surface.lobe == LOBE_PRINCIPLED ? 1.0f : 0.0f);
    if (flags_of(frame) & F_SUN) {
        float cos_sun = dot(surface.normal, to_sun);
        if (cos_sun > 0.0f && dot(surface.face_normal, to_sun) > 0.0f) {
            highlights += frame.sun_irradiance.rgb * cos_sun *
                ggx_highlight(surface.normal, -direction, to_sun, roughness, reflected_ahead, reflected_at_rim);
            other_light += frame.sun_irradiance.rgb * cos_sun;
        }
    }
    // (first those that can glint, the wide lamps only where one does)
    float3 to_lamp, visibility;
    float has_highlight;
    uint lamp_count = min(frame.lamp_count, 31u);
    for (uint lamp_index = 0; lamp_index < lamp_count; ++lamp_index)
        if (scene.lamps[lamp_index].slot_area_and_cutoff.z <= 0.5f && kind_of_lamp(scene.lamps[lamp_index]) > 1.5f) {
            float3 light = light_of_lamp(
                structure, scene, scene.lamps[lamp_index], surface.place, surface.normal, surface.face_normal, 1e-4f,
                float2(0.5f), to_lamp, has_highlight, float3(1.0f), visibility
            );
            other_light += light;
            if (has_highlight > 0.0f)
                highlights += light *
                    ggx_highlight(surface.normal, -direction, to_lamp, roughness, reflected_ahead, reflected_at_rim);
        }
    highlights *= surface.surface_weight;
    if (max3(highlights.x, highlights.y, highlights.z) < 1e-4f) return 0.0f;
    for (uint lamp_index = 0; lamp_index < lamp_count; ++lamp_index)
        if (scene.lamps[lamp_index].slot_area_and_cutoff.z <= 0.5f && kind_of_lamp(scene.lamps[lamp_index]) < 1.5f)
            other_light += light_of_lamp(
                structure, scene, scene.lamps[lamp_index], surface.place, surface.normal, surface.face_normal, 1e-4f,
                float2(0.5f), to_lamp, has_highlight, float3(1.0f), visibility
            );
    if (flags_of(frame) & F_STORED_LIGHT)
        other_light += stored_light_at(scene, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front);
    other_light *= surface.surface_weight * diffuse_color / PI;
    float3 display_change =
        view_transform(frame, color_table, other_light + highlights) - view_transform(frame, color_table, other_light);
    return 255.0f * max3(display_change.x, display_change.y, display_change.z);
}

// (the boxes, each as much larger as a rough mirror's lobe has spread on its way to it)
inline bool meets_grown_box(
    constant float4* boxes, uint box_count, float3 origin, float3 direction, float cone_spread
) {
    float3 inverse_direction = 1.0f / select(direction, float3(1e-9f), abs(direction) < 1e-9f);
    for (uint box_index = 0; box_index < box_count; ++box_index) {
        float3 box_low = boxes[2u * box_index].xyz, box_high = boxes[2u * box_index + 1u].xyz,
               box_growth = cone_spread * (length(0.5f * (box_low + box_high) - origin));
        box_low -= box_growth;
        box_high += box_growth;
        float3 to_low = (box_low - origin) * inverse_direction, to_high = (box_high - origin) * inverse_direction,
            enter_distances = min(to_low, to_high),
               leave_distances = max(to_low, to_high);
        if (max(max3(enter_distances.x, enter_distances.y, enter_distances.z), 0.0f) <= min3(leave_distances.x,
            leave_distances.y, leave_distances.z)) return true;
    }
    return false;
}

// What lies along the way to the surface that shows (`note_layer`) or along its mirror ray (`note_mirror_way`). It asks
// with intersection functions, not with an intersection query: one query in a kernel slows all of its rays (10_records,
// `HitFunctions`). The sums do not depend on the order in which the triangles come.
inline uint hash_of_object(uint object_index) {
    uint mixed_hash = (object_index + 1u) * 2654435761u;
    return (mixed_hash ^ (mixed_hash >> 15)) * 2246822519u;
}

// (the first eight layers it meets: each mirrors what moves in its own place)
struct LayersOnWay {
    constant FrameRecord* frame;
    constant uint* odd_objects;
    uint marks, hash_of_layers_sum, count;
    uint objects[8], triangles[8];
    float distances[8];
};

[[intersection(triangle, triangle_data, instancing)]] bool
note_layer(HIT_ARGUMENTS, ray_data LayersOnWay& layers_on_way [[payload]]) {
    Scene scene = scene_of_frame(layers_on_way.frame);
    uint object_index = scene.object_of_geometry[scene.first_geometry[placed] + geometry];
    layers_on_way.marks = layers_on_way.marks | mark_if_odd(layers_on_way.odd_objects, object_index);
#ifdef ZN_SOLID_GLASS
    if (bends_light(scene, object_index, triangle_index)) layers_on_way.marks =
        layers_on_way.marks | SEEN_UNEVEN_CHANGE;
#endif
    layers_on_way.hash_of_layers_sum = layers_on_way.hash_of_layers_sum + hash_of_object(object_index);
    uint count = layers_on_way.count;
    if (count < 8u) {
        layers_on_way.objects[count] = object_index;
        layers_on_way.triangles[count] = triangle_index;
        layers_on_way.distances[count] = distance;
        layers_on_way.count = count + 1u;
    }
    return false;
}

struct MirrorWay {
    constant FrameRecord* frame;
    constant uint* odd_objects;
    uint rule_bits, marks, hash_of_layers_sum;
};

[[intersection(triangle, triangle_data, instancing)]] bool
note_mirror_way(HIT_ARGUMENTS, ray_data MirrorWay& mirror_way [[payload]]) {
    Scene scene = scene_of_frame(mirror_way.frame);
    uint object_index = scene.object_of_geometry[scene.first_geometry[placed] + geometry];
    if (mark_if_odd(mirror_way.odd_objects, object_index)) mirror_way.marks =
        mirror_way.marks | SEEN_UNEVEN_CHANGE | SEEN_UNEVEN_CHANGE_IN_MIRROR;
    if ((mirror_way.rule_bits & 4u) && mark_if_odd(mirror_way.odd_objects + 33, object_index))
        mirror_way.marks = mirror_way.marks | SEEN_UNEVEN_CHANGE_IN_MIRROR;
    mirror_way.hash_of_layers_sum = mirror_way.hash_of_layers_sum + hash_of_object(object_index);
    return false;
}
#endif
