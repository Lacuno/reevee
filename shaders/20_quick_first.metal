// The first pass over the picture. Most pixels show one even surface: `quick_shade` gives them four samples instead of
// 16 and notes what is still uncertain (a shadow's edge, a lamp seen by half of the samples). `render`, which shades
// every sample, stands here too. In: the raster pictures (50). Out: for each pixel a colour with its lamps kept apart
// (`QuickPixel`) and its state (PIXEL_*).

#if ZN_PART != 2
// What nearly every kernel of the pictures reads: the scene, the frame, its samples.
#define SCENE_ARGUMENTS                                                                                                \
    instance_acceleration_structure structure [[buffer(0)]], device const packed_float3 *positions [[buffer(1)]],      \
        device const packed_float3 *normals [[buffer(2)]], device const float2 *uvs [[buffer(3)]],                     \
        device const uint *indices [[buffer(4)]], device const ushort *material_slots [[buffer(5)]],                   \
        device const MeshRecord *meshes [[buffer(6)]], device const InstanceRecord *objects [[buffer(7)]],             \
        device const uint *material_indices [[buffer(8)]], device const MaterialRecord *materials [[buffer(9)]],       \
        device const TexArg *textures [[buffer(10)]], device const uint2 *triangle_grids [[buffer(11)]],               \
        device const half4 *stored_light [[buffer(12)]], constant FrameRecord &frame [[buffer(13)]],                   \
        constant CameraSample *camera_samples [[buffer(14)]], device const uint *first_geometry [[buffer(20)]],        \
        device const uint *object_of_geometry [[buffer(21)]], device const LampRecord *lamps [[buffer(22)]],           \
        device const float *attribute_values [[buffer(23)]], device const uint2 *attribute_table [[buffer(25)]],       \
        device const half4 *stored_sun [[buffer(26)]], device const float2 *reflectance_table [[buffer(28)]],          \
        constant float4 *graph_parameters [[buffer(30)]], texture2d<float> sky [[texture(0)]],                         \
        texture2d<float> sky_for_light [[texture(1)]], texture3d<float> color_table [[texture(2)]],                    \
        texture2d_array<uint> raster [[texture(3)]]
#define MAKE_SCENE                                                                                                     \
    Scene scene = {                                                                                                    \
        positions,                                                                                                     \
        normals,                                                                                                       \
        uvs,                                                                                                           \
        indices,                                                                                                       \
        material_slots,                                                                                                \
        meshes,                                                                                                        \
        objects,                                                                                                       \
        material_indices,                                                                                              \
        materials,                                                                                                     \
        textures,                                                                                                      \
        triangle_grids,                                                                                                \
        stored_light,                                                                                                  \
        &frame,                                                                                                        \
        first_geometry,                                                                                                \
        object_of_geometry,                                                                                            \
        lamps,                                                                                                         \
        reflectance_table,                                                                                             \
        stored_sun,                                                                                                    \
        attribute_values,                                                                                              \
        attribute_table,                                                                                               \
        graph_parameters,                                                                                              \
        frame.attribute_count                                                                                          \
    }

kernel void render(
    uint2 pixel [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    MAKE_SCENE;
    shade_full<16>(
        pixel, structure, scene, frame, camera_samples, lamps, picture, linear_picture, sky, sky_for_light,
        color_table, raster
    );
}

// Shade only what differs. `quick_shade`: a pixel whose 16 samples in the raster lie on one even, opaque surface (one
// object, one material) gets four samples spread over it. Light and shadow are kept apart: the sun by four rays to its
// rim, each lamp by two rays (each pixel of a 2 x 2 block takes other directions). `quick_decide` accepts it where the
// four colours agree and the 3 x 3 pixels round it on the same object saw the same light: 36 rays to the sun, 18 to
// each lamp. Otherwise:
//   the sun's edge only: `quick_sun`, the full path's own shadow rays (16, in a half shadow 64) on the stored colour;
//   a lamp's edge: `quick_shade` again, with the full path's 16 rays to each such lamp (`quick_lamps`);
//   colours that differ, edges, layers, glass: `render_list`, the full path itself, bit for bit.
struct QuickSamples {
    uint4 sample_indices;
    float4 lobe_points[4];
    float4 rim_points[16];
};

#define PIXEL_SHADED 1u
#define PIXEL_EVEN 2u     // the four colours agree
#define PIXEL_LAYERED 16u // seen through a pane or another layer: four full samples
#define PIXEL_SKY 32u     // the sky
// A rough mirror: its mirror image's light is kept apart (`QuickPixel.unused`, packed) and added by `quick_decide` as
// the mean of 8 x 8 pixels.
#define PIXEL_KEEPS_MIRROR 64u
#define PIXEL_ASKS_RAYS 128u      // ... and they do not help here: `mirror_more` sends 32 rays
#define PIXEL_MAY_ASK_RAYS 0x400u // ... (beside PIXEL_ASKS_RAYS) only if a pixel close by shows something else

// One of a pixel's four directions in its mirror lobe: 256 in all in every 8 x 8 pixels, any 4 x 4 of them spread over
// the whole lobe.
inline float2 mirror_random(uint2 pixel, uint direction_index) {
    uint2 in_block = pixel & 7u;
    uint differing_bits = in_block.x ^ in_block.y,
         pattern_index = (differing_bits & 1u) << 5 | (in_block.y & 1u) << 4 | (differing_bits & 2u) << 2 | (in_block.y & 2u) << 1 |
        (differing_bits & 4u) >> 1 | in_block.y >> 2;
    return float2(
        (float(64u * direction_index + pattern_index) + 0.5f) / 256.0f,
        radical_inverse(direction_index) + 0.25f * radical_inverse(pattern_index) + 0.002f
    );
}

// How strong the mirror is, in steps of 7 % (bits 10 to 15 of the state): only like ones share their light.
inline uint mirror_strength(float3 weight) {
    return (uint(int(rint(log2(max(dot(weight, float3(0.2126f, 0.7152f, 0.0722f)), 1e-4f)) * 10.0f)) + 1024) & 63u)
        << 10;
}

inline bool is_like_mirror(uint one_state_bits, uint other_state_bits) {
    uint strength_difference = ((one_state_bits >> 10) - (other_state_bits >> 10)) & 63u;
    return (one_state_bits >> 16) == (other_state_bits >> 16) &&
        (strength_difference <= 2u || strength_difference >= 62u);
}

// A colour in 32 bits: 9 bits each, one exponent.
inline uint pack_light(float3 light) {
    int exponent;
    frexp(max(max3(light.x, light.y, light.z), 1e-6f), exponent);
    uint3 mantissas = uint3(clamp(rint(ldexp(light, 9 - exponent)), 0.0f, 511.0f));
    return mantissas.x | mantissas.y << 9 | mantissas.z << 18 | uint(clamp(exponent + 20, 0, 31)) << 27;
}

inline float3 unpack_light(uint packed) {
    return ldexp(float3(packed & 511u, (packed >> 9) & 511u, (packed >> 18) & 511u), int(packed >> 27) - 29);
}

#define PIXEL_ONLY_READ 0x200u // (--tween) not drawn, only read by the pixels round it
// What --tween does with this picture, as in src/types.rs: it is taken from two others where it can be, or it is drawn
// and what panes show and mirror is kept apart for the pictures between. (Either way the mirror images are summed up
// apart.)
#define TWEEN_IS_BLENDED 1u
#define TWEEN_KEEPS_LAYERS 2u
#define IS_TWEEN (frame.tween_mode_or_later_rays == TWEEN_IS_BLENDED)
#define KEEPS_MIRROR_APART (frame.tween_mode_or_later_rays != 0u)
#define SUN_STATE_OF(state) (((state) >> 2) & 3u) // 0 turned away, 1 lit, 2 dark, 3 mixed

inline float3 camera_ray(constant FrameRecord& frame, constant CameraSample& sample, uint2 pixel) {
    float2 pixel_place = float2(pixel) + 0.5f + sample.pixel_offset_lamp_and_lobe_numbers.xy;
    return normalize(
        sample.to_picture_middle.xyz + (pixel_place.x / float(frame.width) - 0.5f) * sample.picture_width_vector.xyz +
        (0.5f - pixel_place.y / float(frame.height)) * sample.picture_height_vector.xyz
    );
}

// What the pixel's samples show. 1: one even surface of one material; 2: one that something shines through; 3: the sky
// in all; 0: anything else.
uint kind_of_pixel(
    thread const Scene& scene, constant FrameRecord& frame, constant CameraSample* camera_samples,
    texture2d_array<uint> raster, uint2 pixel, thread uint& object_index
) {
    uint2 first_id = raster.read(pixel, 0).xy;
    if (first_id.x == 0xffffffffu) {
        for (uint sample_index = 1; sample_index < frame.sample_count; ++sample_index)
            if (raster.read(pixel, sample_index).x != first_id.x) return 0u;
        return 3u;
    }
    InstanceRecord object = scene.objects[first_id.x];
    MeshRecord mesh = scene.meshes[object.mesh_index];
    object_index = first_id.x;
    uint first_material = material_index(scene, object, mesh, first_id.y);
    MaterialRecord material = scene.materials[first_material];
    bool has_layer = (material.flags & MF_ALPHA) || material.transmission > 0.0f ||
        ((material.flags & MF_GRAPH) && material.graph_lobe == LOBE_GLOSSY);
    uint last_triangle = first_id.y;
    bool is_first = true;
    float3 first_place = 0.0f, first_normal = 0.0f;
    for (uint sample_index = 1; sample_index < frame.sample_count; ++sample_index) {
        uint2 seen_id = raster.read(pixel, sample_index).xy;
        if (seen_id.x != first_id.x) return 0u;
        if (seen_id.y == first_id.y || seen_id.y == last_triangle) continue;
        if (is_first) {
            float3 direction = camera_ray(frame, camera_samples[0], pixel);
            Hit hit = hit_and_face_from_raster(scene, first_id, camera_samples[0].eye.xyz, direction, first_normal);
            if (!hit.found) return 0u;
            first_place = camera_samples[0].eye.xyz + direction * hit.distance;
            is_first = false;
        }
        if (material_index(scene, object, mesh, seen_id.y) != first_material) return 0u;
        float3 direction = camera_ray(frame, camera_samples[sample_index], pixel), N;
        Hit hit = hit_and_face_from_raster(scene, seen_id, camera_samples[sample_index].eye.xyz, direction, N);
        if (!hit.found ||
            !is_same_plane(
                camera_samples[sample_index].eye.xyz + direction * hit.distance, N, first_place, first_normal
            ))
            return 0u;
        last_triangle = seen_id.y;
    }
    return has_layer ? 2u : 1u;
}

// The lamp lies wholly behind the surface.
inline bool is_lamp_behind(LampRecord lamp, float3 place, float3 face_normal) {
    float lamp_half_extent = kind_of_lamp(lamp) < 1.5f
        ? abs(dot(lamp.side_u_and_shadow.xyz, face_normal)) + abs(dot(lamp.side_v_and_radius.xyz, face_normal))
        : lamp.side_v_and_radius.w;
    return dot(lamp.center_and_kind.xyz - place, face_normal) + lamp_half_extent <= 0.0f ||
        (kind_of_lamp(lamp) < 1.5f && dot(place - lamp.center_and_kind.xyz, lamp.direction_and_cone.xyz) <= 0.0f);
}

// A lamp's 16 rays, shared between neighbours: each pixel of a 2 x 2 block traces 4 of them itself (`quick_lamp_rays`).
// Ray j of the others is taken from the pixels round it where at least two on the same face traced it and all of them
// agree, else traced here. Ray j starts at sample j and ends at the lamp's point j in every pixel, so this is the full
// path's own sum wherever they are right.
inline float3 lamp_ray_of_sample(
    uint sample_index, uint2 pixel, LampRecord lamp, instance_acceleration_structure structure,
    thread const Scene& scene, constant FrameRecord& frame, constant CameraSample* camera_samples,
    texture2d_array<uint> raster
) {
    constant CameraSample& sample = camera_samples[sample_index];
    float3 direction = camera_ray(frame, sample, pixel), face_normal, target;
    Hit hit =
        hit_and_face_from_raster(scene, raster.read(pixel, sample_index).xy, sample.eye.xyz, direction, face_normal);
    float3 place = sample.eye.xyz + direction * hit.distance,
           ray_start = place + face_normal * (1e-4f + 2e-6f * length(place));
    aim_at_lamp(lamp, place, sample.lamp_place_and_shutter_time.xy, target);
    float3 to_target = target - ray_start;
    float distance = length(to_target);
    return distance > 1e-6f
        ? transmittance(
              structure, scene, ray_start, to_target / distance, distance * 0.9999f, MASK_SHADOW_OPAQUE,
              MASK_SHADOW_CLEAR
          )
        : float3(1.0f);
}
#ifdef ZN_SOFT_LAMP_COUNT
inline float3 start_of_soft_ray(float3 place, float3 face_normal) {
    return place + face_normal * (1e-4f + 2e-6f * length(place));
}

// all 16 rays known and of one mind
inline bool is_all_or_nothing(uint known_ray_bits, float3 sum) {
    return known_ray_bits == 0xffffu && (sum.y < 0.03f || sum.y > 15.97f);
}
#endif
// What a pixel's four rays to each lamp found, for up to three lamps. x: their numbers (5 bits each, 31: none) and the
// panes' tint. y, z, w: four rays, a byte each, the green that comes through. Panes of one glass dim red and blue by
// fixed powers of the green, however many there are: 8 bits for each power, in 1/64 (0: no pane met).
inline uint slot_of_lamp(uint packed, uint lamp_index) {
    return (packed & 31u) == lamp_index        ? 1u
        : ((packed >> 5) & 31u) == lamp_index  ? 2u
        : ((packed >> 10) & 31u) == lamp_index ? 3u
                                                : 0u;
}

inline float3 tint_of_ray(uint packed_tint, uint green_byte) {
    float green_share = float(green_byte) / 255.0f;
    return green_byte == 0u || green_byte == 255u
        ? float3(green_share)
        : float3(
              pow(green_share, float((packed_tint >> 15) & 255u) / 64.0f), green_share, pow(
                  green_share, float((packed_tint >> 23) & 255u) / 64.0f
              )
          );
}

inline uint id_of_face(float3 normal) {
    uint3 normal_steps = uint3(rint((normal + 1.0f) * 15.5f));
    return ((normal_steps.x * 1024u + normal_steps.y * 32u + normal_steps.z) & 0xffffu) << 16;
}

// Which of a lamp's 16 rays are known from the pixels round this one. `sum`: what they let through in all.
uint rays_of_neighbours(
    uint2 pixel, uint lamp_index, constant FrameRecord& frame, device const uint4* lamp_rays,
    device const uint4* pixel_states, thread float3& sum
) {
    uint pixel_index = pixel.y * frame.width + pixel.x, face_id = pixel_states[pixel_index].x >> 16,
        usable_neighbour_bits = 0u;
    uint rays_of[9], place_in_square = 0u, packed_tint = 0u; // the 3 x 3 pixels' four rays, a byte each
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x, ++place_in_square) {
            int2 other_pixel = int2(pixel) + int2(x, y);
            rays_of[place_in_square] = 0u;
            if (any(other_pixel < 0) || other_pixel.x >= int(frame.width) || other_pixel.y >= int(frame.height))
                continue;
            uint other_index = uint(other_pixel.y) * frame.width + uint(other_pixel.x);
            uint4 other_rays = lamp_rays[other_index];
            uint slot_index = slot_of_lamp(other_rays.x, lamp_index), other_tint = other_rays.x >> 15;
            // (a pixel that is sure: all four seen, or all blocked)
            if ((lean_bits_of(frame) & 1u) && slot_index == 0u && (pixel_states[other_index].x >> 16) == face_id &&
                (pixel_states[other_index].x & (PIXEL_SHADED | PIXEL_LAYERED | PIXEL_SKY)) == PIXEL_SHADED &&
                !((pixel_states[other_index].w >> lamp_index) & 1u) &&
                ((pixel_states[other_index].y ^ pixel_states[other_index].z) >> lamp_index & 1u)) {
                rays_of[place_in_square] = (pixel_states[other_index].y >> lamp_index) & 1u ? 0xffffffffu : 0u;
                usable_neighbour_bits |= 1u << place_in_square;
                continue;
            }
            if (slot_index == 0u || (pixel_states[other_index].x >> 16) != face_id) continue;
            if (other_tint) {
                if (packed_tint == 0u)
                    packed_tint = other_rays.x;
                else if (abs(int(other_tint & 255u) - int((packed_tint >> 15) & 255u)) > 4 ||
                         abs(int(other_tint >> 8) - int(packed_tint >> 23)) > 4)
                    continue;
            }
            rays_of[place_in_square] = other_rays[slot_index];
            usable_neighbour_bits |= 1u << place_in_square;
        }
    uint place_in_four = (pixel.x & 1u) + 2u * (pixel.y & 1u), known_ray_bits = 0u;
    sum = 0.0f;
    // (--lean) Where the shadow's edge is wider than the 3 x 3 pixels, their rays together are the 16, one pixel of
    // blur in the shadow alone.
    if ((lean_bits_of(frame) & 1u) && ((usable_neighbour_bits >> 4) & 1u)) {
        const uint weight_of[9] = {1u, 2u, 1u, 2u, 4u, 2u, 1u, 2u, 1u};
        float weight_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float3 light_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint lowest_green = 1020u, highest_green = 0u;
        for (uint neighbour_index = 0; neighbour_index < 9u; ++neighbour_index)
            if ((usable_neighbour_bits >> neighbour_index) & 1u) {
                uint ray_place =
                         (neighbour_index == 4u                        ? 0u
                              : (neighbour_index == 3u || neighbour_index == 5u) ? 1u
                              : (neighbour_index == 1u || neighbour_index == 7u) ? 2u
                                                             : 3u),
                     green_sum = 0u;
                float3 passed_light = 0.0f;
                for (uint ray = 0; ray < 4u; ++ray) {
                    uint byte = (rays_of[neighbour_index] >> (8u * ray)) & 255u;
                    green_sum += byte;
                    passed_light += tint_of_ray(packed_tint, byte);
                }
                lowest_green = min(lowest_green, green_sum);
                highest_green = max(highest_green, green_sum);
                weight_sum[ray_place] += float(weight_of[neighbour_index]);
                light_sum[ray_place] += float(weight_of[neighbour_index]) * passed_light;
            }
        if (highest_green - lowest_green <= 520u && weight_sum[0] > 0.0f && weight_sum[1] > 0.0f &&
            weight_sum[2] > 0.0f &&
            weight_sum[3] > 0.0f) {
            for (uint ray_place = 0; ray_place < 4u; ++ray_place)
                sum += light_sum[ray_place] / weight_sum[ray_place];
            return 0xffffu;
        }
    }
    // the pixels of the other three kinds: left and right, above and below, the corners
    const uint3 pair_of[4] = {
        uint3(4u, 4u, place_in_four), uint3(3u, 5u, place_in_four ^ 1u), uint3(1u, 7u, place_in_four ^ 2u),
        uint3(0u, 8u, place_in_four ^ 3u)
    };
    for (uint ray_place = 0; ray_place < 4u; ++ray_place) {
        uint place_a = pair_of[ray_place].x, place_b = pair_of[ray_place].y;
        if (!((usable_neighbour_bits >> place_a) & (usable_neighbour_bits >> place_b) & 1u)) continue;
        bool has_four = ray_place == 3u && ((usable_neighbour_bits >> 2) & (usable_neighbour_bits >> 6) & 1u);
        for (uint ray = 0; ray < 4u; ++ray) {
            int ray_a = int((rays_of[place_a] >> (8u * ray)) & 255u),
                ray_b = int((rays_of[place_b] >> (8u * ray)) & 255u);
            int lowest_green = min(ray_a, ray_b), highest_green = max(ray_a, ray_b);
            if (has_four) {
                int ray_c = int((rays_of[2] >> (8u * ray)) & 255u), ray_d = int((rays_of[6] >> (8u * ray)) & 255u);
                lowest_green = min3(lowest_green, ray_c, ray_d);
                highest_green = max3(highest_green, ray_c, ray_d);
            }
            if (highest_green - lowest_green > 2) continue;
            known_ray_bits |= 1u << (4u * ray + pair_of[ray_place].z);
            sum += tint_of_ray(packed_tint, uint(ray_a));
        }
    }
    return known_ray_bits;
}

// The lamps in `lamps_to_refine` with all 16 rays. The missing ones one after the other, whatever the lamp (so the
// GPU's threads stay together).
void refine_lamps(
    uint2 pixel, instance_acceleration_structure structure, thread const Scene& scene, constant FrameRecord& frame,
    constant CameraSample* camera_samples, device const LampRecord* lamps, texture2d_array<uint> raster,
    uint lamps_to_refine,
    device const uint4* lamp_rays, device const uint4* pixel_states, thread float3* passed_light
) {
    uint missing_ray_bits[32], lamps_left = lamps_to_refine, current_lamp = 32u;
    while (lamps_left) {
        uint lamp_index = ctz(lamps_left);
        lamps_left &= lamps_left - 1u;
        uint known_ray_bits = rays_of_neighbours(
            pixel, lamp_index, frame, lamp_rays, pixel_states, passed_light[lamp_index]
        );
        missing_ray_bits[lamp_index] = ~known_ray_bits & 0xffffu;
#ifdef ZN_SOFT_LAMP_COUNT
        if (!is_all_or_nothing(known_ray_bits, passed_light[lamp_index])) {
            missing_ray_bits[lamp_index] = 0xffffu;
            passed_light[lamp_index] = 0.0f;
        }
#endif
    }
    lamps_left = lamps_to_refine;
    while (true) {
        while (lamps_left && (current_lamp == 32u || missing_ray_bits[current_lamp] == 0u)) {
            current_lamp = ctz(lamps_left);
            lamps_left &= lamps_left - 1u;
        }
        if (current_lamp == 32u || missing_ray_bits[current_lamp] == 0u) break;
        uint sample_index = ctz(missing_ray_bits[current_lamp]);
        missing_ray_bits[current_lamp] &= missing_ray_bits[current_lamp] - 1u;
#ifdef ZN_SOFT_LAMP_COUNT
        float3 direction = camera_ray(frame, camera_samples[sample_index], pixel), face_normal;
        Hit hit = hit_and_face_from_raster(
            scene, raster.read(pixel, sample_index).xy, camera_samples[sample_index].eye.xyz, direction, face_normal
        );
        passed_light[current_lamp] += light_of_soft_lamp(
            sample_index, start_of_soft_ray(
                camera_samples[sample_index].eye.xyz + direction * hit.distance, face_normal
            ),
            lamps[current_lamp], structure, scene
        );
#else
        passed_light[current_lamp] +=
            lamp_ray_of_sample(
                sample_index, pixel, lamps[current_lamp], structure, scene, frame, camera_samples, raster
            );
#endif
    }
    lamps_left = lamps_to_refine;
    while (lamps_left) {
        uint lamp_index = ctz(lamps_left);
        lamps_left &= lamps_left - 1u;
        passed_light[lamp_index] /= float(frame.sample_count);
    }
}

// The ray that a pixel sends first. Five neighbours in a row and two rows ask different parts of the lamp, so a shadow
// line that only some parts throw is met. (Only the pixels of a chessboard send one, so along a row it counts every
// second one: with x itself half of the parts would never be asked.)
inline uint first_ray_of(uint2 pixel) {
    return (5u * (pixel.x >> 1) + 7u * pixel.y) & 15u;
}

// Shades a pixel with four samples. `lamps_to_refine`: bits of the lamps that get all 16 rays.
bool shade_four_samples(
    uint2 pixel, instance_acceleration_structure structure, thread const Scene& scene, constant FrameRecord& frame,
    constant CameraSample* camera_samples, constant QuickSamples& quick_samples, device const LampRecord* lamps,
    texture2d<float> sky, texture2d<float> sky_for_light, texture3d<float> color_table, texture2d_array<uint> raster,
    uint objects, uint lamps_to_refine, thread QuickPixel& result, thread uint4& state, uint2 sure_lamp_bits,
    uint2 own_ray_bits,
    device const uint4* lamp_rays = nullptr, device const uint4* pixel_states = nullptr
) {
    uint place_in_four = (pixel.x & 1u) + 2u * (pixel.y & 1u);
    uint lamp_count = frame.lamp_count;
    float3 directions[4], passed_of[32];
    Hit hits[4];
    float3 first_face_normal = 0.0f, first_place = 0.0f;
    for (uint sample_index = 0; sample_index < 4u; ++sample_index) {
        constant CameraSample& sample_record = camera_samples[quick_samples.sample_indices[sample_index]];
        directions[sample_index] = camera_ray(frame, sample_record, pixel);
        float3 face_normal;
        hits[sample_index] = hit_and_face_from_raster(
            scene, raster.read(pixel, quick_samples.sample_indices[sample_index]).xy, sample_record.eye.xyz,
            directions[sample_index], face_normal
        );
        if (!hits[sample_index].found) return false;
        hits[sample_index].coverage = 1.0f;
        float3 place = sample_record.eye.xyz + directions[sample_index] * hits[sample_index].distance;
        if (sample_index == 0u) {
            first_place = place;
            first_face_normal = face_normal;
        }
    }
    // The lamps: seen, blocked, or not the same everywhere. `hidden_lamp_bits`: not seen by any of the four, its light
    // kept all the same.
    uint lit_lamp_bits = 0u, dark_lamp_bits = 0u, mixed_lamp_bits = 0u, hidden_lamp_bits = 0u,
         own_ray = (first_ray_of(pixel) & 3u) == place_in_four ? first_ray_of(pixel) >> 2 : 9u;
    uint said_blocked_lamp_bits = blocked_lamp_bits_at(
        scene, face_with_light(structure, scene, hits[0], directions[0])
    );
    float3 refined_lamp_light[32];
    uchar ray_bits_of[32];
    uint sun_ray_count = 16u;
    if (lamps_to_refine)
        refine_lamps(
            pixel, structure, scene, frame, camera_samples, lamps, raster, lamps_to_refine, lamp_rays, pixel_states,
            refined_lamp_light
        );
    // `live_lamp_bits`: the lamps that may send light here. Only they are looked at from here on: most of a scene's 25
    // are known to be blocked.
    uint live_lamp_bits = 0u;
    dark_lamp_bits = sure_lamp_bits.y & ~sure_lamp_bits.x;
    float lamp_max[32];
    float3 lamp_sum[32];
    for (uint lamps_left = ((1u << lamp_count) - 1u) & ~dark_lamp_bits; lamps_left; lamps_left &= lamps_left - 1u) {
        uint lamp_index = ctz(lamps_left);
        LampRecord lamp = lamps[lamp_index];
        passed_of[lamp_index] = 1.0f;
        ray_bits_of[lamp_index] = 0;
        lamp_max[lamp_index] = 0.0f;
        lamp_sum[lamp_index] = 0.0f;
        live_lamp_bits |= 1u << lamp_index;
        if (lamp.slot_area_and_cutoff.z > 0.5f) continue;
        uint lamp_bit = 1u << lamp_index;
        // (without a shadow it is seen everywhere; marked neither seen nor blocked, the edge pixels round this one
        // would take it as dark)
        if (lamp.side_u_and_shadow.w < 0.5f) {
            lit_lamp_bits |= lamp_bit;
            ray_bits_of[lamp_index] = 31u;
            continue;
        }
        if (is_lamp_behind(lamp, first_place, first_face_normal)) {
            live_lamp_bits &= ~lamp_bit;
            continue;
        }
        if (lamps_to_refine & lamp_bit) {
            passed_of[lamp_index] = refined_lamp_light[lamp_index];
            if (max3(passed_of[lamp_index].x, passed_of[lamp_index].y, passed_of[lamp_index].z) <= 0.0f)
                live_lamp_bits &= ~lamp_bit;
            continue;
        }
        // (too faint for a ray)
        if ((sure_lamp_bits.x & sure_lamp_bits.y) >> lamp_index & 1u) {
            passed_of[lamp_index] = 0.5f;
            continue;
        }
        if ((sure_lamp_bits.x >> lamp_index) & 1u) {
            lit_lamp_bits |= lamp_bit;
            ray_bits_of[lamp_index] = 31u;
            continue;
        }
        bool is_said_blocked = lamp_index < 16u && ((said_blocked_lamp_bits >> lamp_index) & 1u);
        // four of the full path's 16 rays; the other three pixels of the block trace the others (thin bars before a
        // lamp show there)
        float3 first_passed = 0.0f, passed_sum = 0.0f;
        bool is_same = true;
        // (two where the stored light calls the lamp blocked)
        uint ray_count = is_said_blocked ? 2u : 4u, ray_bits = 16u;
        bool is_dimmed = false;
        for (uint ray_index = 0; ray_index < ray_count; ++ray_index) {
            float3 passed_light = ray_index == own_ray && (((own_ray_bits.x ^ own_ray_bits.y) >> lamp_index) & 1u)
                ? float3((own_ray_bits.x >> lamp_index) & 1u)
                : lamp_ray_of_sample(
                      4u * ray_index + place_in_four, pixel, lamp, structure, scene, frame, camera_samples, raster
                  );
            passed_sum += passed_light;
            // (`ray_bits`: these rays for `quick_lamp_rays`; 0: not kept)
            if (min3(passed_light.x, passed_light.y, passed_light.z) >= 0.998f)
                ray_bits |= 1u << ray_index;
            else if (max3(passed_light.x, passed_light.y, passed_light.z) > 1e-3f)
                ray_bits = 0u;
            if (ray_bits == 0u) is_dimmed = true;
            if (ray_index == 0u)
                first_passed = passed_light;
            else
                is_same = is_same && is_same_light(first_passed, passed_light);
        }
        passed_of[lamp_index] = passed_sum / float(ray_count);
        ray_bits_of[lamp_index] = ray_count == 4u && !is_dimmed ? uchar(ray_bits) : 0;
        if (!is_same)
            mixed_lamp_bits |= lamp_bit;
        else if (max3(first_passed.x, first_passed.y, first_passed.z) <= 1e-3f) {
            passed_of[lamp_index] = 0.0f;
            if (is_said_blocked || lamp_index >= 16u)
                dark_lamp_bits |= lamp_bit;
            else if (lean_bits_of(frame) & 32u) {
                dark_lamp_bits |= lamp_bit;
                hidden_lamp_bits |= lamp_bit;
            } else
                mixed_lamp_bits |= lamp_bit;
        } else if (min3(first_passed.x, first_passed.y, first_passed.z) >= 0.98f)
            lit_lamp_bits |= lamp_bit;
        // through a pane
        else {
            lit_lamp_bits |= lamp_bit;
            dark_lamp_bits |= lamp_bit;
        }
        if (max3(passed_of[lamp_index].x, passed_of[lamp_index].y, passed_of[lamp_index].z) <= 0.0f &&
            !((mixed_lamp_bits | hidden_lamp_bits) & lamp_bit))
            live_lamp_bits &= ~lamp_bit;
    }
    float3 color_sum = 0.0f, sum = 0.0f, sunlight_sum = 0.0f, lowest_light = 1e9f, highest_light = -1e9f;
    float3 first_sun_passed = 0.0f;
    uint sun_count = 0u, sun_state = 0u;
    bool is_same = true;
    // (the mirror images' share; the rest without it)
    float3 mirror_sum = 0.0f, lowest_rest = 1e9f, highest_rest = -1e9f;
    uint wide_count = 0u;
    bool keeps_mirror = false, asks_rays = false, may_ask = false;
    uint flat_count = 0u;
    float mirror_pixels = 0.0f;
    float3 mirror_weight_sum = 0.0f;
    for (uint sample_index = 0; sample_index < 4u; ++sample_index) {
        constant CameraSample& sample_record = camera_samples[quick_samples.sample_indices[sample_index]];
        Hit hit = hits[sample_index];
        float3 direction = directions[sample_index], to_eye = -direction,
            to_sun = sample_record.sun_direction_and_lobe_number.xyz,
               light = 0.0f, sunlight = 0.0f;
        Surface surface = surface_at(
            scene, hit, direction, hit.distance,
            RayView{hit.distance * frame.pixel_angle, float4(sample_record.eye.xyz, 1.0f)}
        );
        if (surface.transmission > 0.0f || surface.lobe == LOBE_GLOSSY ||
            (surface.is_from_graph && max3(surface.behind.x, surface.behind.y, surface.behind.z) > 0.0f))
            return false;
        float3 mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, direction);
        float cos_view = max(dot(mirror_normal, to_eye), 1e-4f);
        float f0_matt = (surface.ior - 1.0f) / (surface.ior + 1.0f);
        f0_matt *= f0_matt * 2.0f * surface.specular;
        float3 f0 = mix(float3(f0_matt), surface.base_color, surface.metallic), f90 = float3(1.0f);
        float2 reflectance = reflectance_of_lobe(scene, cos_view, surface.roughness);
        float3 mirrored_reflectance = reflectance_with_f0(f0, reflectance),
            bounce_gain = gain_of_more_bounces(f0, reflectance);
        float left_for_matt = 1.0f - reflectance_with_f0(float3(f0_matt), reflectance).x;
        if (surface.lobe != LOBE_PRINCIPLED) {
            f90 = f0;
            mirrored_reflectance = f0;
            bounce_gain = float3(1.0f / max(reflectance.x + reflectance.y, 0.05f));
            left_for_matt = 1.0f;
        }
        float3 matt_color = surface.base_color * (1.0f - surface.metallic) * left_for_matt;
        float ray_start_lift = 1e-4f + 2e-6f * length(surface.place),
            highlight_roughness = max(surface.roughness, 0.08f),
              body_weight = surface.surface_weight;
        light += surface.emission;
        if (flags_of(frame) & F_SUN) {
            float cos_sun = dot(surface.normal, to_sun);
            if (cos_sun > 0.0f && dot(surface.face_normal, to_sun) > 0.0f) {
                sunlight = body_weight * frame.sun_irradiance.rgb * cos_sun *
                    (matt_color / PI +
                     bounce_gain * ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, f0, f90));
                if (lamps_to_refine == 0u) {
                    // (four of the 64 parts of the sun's disc, others in each pixel of a 4 x 4 block, for `wide_sun`)
                    float3 sun_direction = (lean_bits_of(frame) & 8u)
                        ? camera_samples[4u * sample_index + place_in_four]
                              .wide_penumbra_directions
                                  [((pixel.x >> 1) & 1u) + 2u * ((pixel.y >> 1) & 1u) + 4u * ((pixel.x >> 2) & 1u) +
                                   8u * ((pixel.y >> 2) & 1u)]
                              .xyz
                        : quick_samples.rim_points[4u * sample_index + ((sample_index + place_in_four) & 3u)].xyz;
                    float3 sun_passed = ((sure_lamp_bits.x | sure_lamp_bits.y) >> 31)
                        ? float3(sure_lamp_bits.x >> 31)
                        : transmittance(
                              structure, scene, surface.place + surface.face_normal * ray_start_lift, sun_direction,
                              INFINITY,
                              MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                          );
                    if (min3(sun_passed.x, sun_passed.y, sun_passed.z) >= 0.998f)
                        sun_ray_count += sun_ray_count & 16u ? 1u : 0u;
                    else if (max3(sun_passed.x, sun_passed.y, sun_passed.z) > 1e-3f)
                        sun_ray_count = 0u;
                    if (sun_count == 0u)
                        first_sun_passed = sun_passed;
                    else if (any(abs(sun_passed - first_sun_passed) > 0.02f))
                        is_same = false;
                }
                sun_count++;
            }
        }
        Hit lit_hit = face_with_light(structure, scene, hit, directions[sample_index]);
        float3 arriving_light = (flags_of(frame) & F_STORED_LIGHT)
            ? stored_light_at(scene, lit_hit.instance_index, lit_hit.triangle_index, lit_hit.bary, lit_hit.is_front)
            : frame.ambient_light.rgb * PI;
        arriving_light *= share_of_stored_light(surface.normal, surface.face_normal);
        float3 most_shown = body_weight * max(matt_color, mirrored_reflectance), mirror_light = 0.0f;
        bool has_lamp_shine = false;
        bool is_body_shown = max3(most_shown.x, most_shown.y, most_shown.z) > 0.003f;
        for (uint lamps_left = is_body_shown ? live_lamp_bits : 0u; lamps_left; lamps_left &= lamps_left - 1u) {
            uint lamp_index = ctz(lamps_left);
            if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f) continue;
            float3 to_lamp, unused_visibility;
            float has_highlight;
            float3 unshadowed_light = light_of_lamp(
                structure, scene, lamps[lamp_index], surface.place, surface.normal, surface.face_normal, ray_start_lift,
                sample_record.lamp_place_and_shutter_time.xy, to_lamp, has_highlight, float3(1.0f), unused_visibility,
                max3(arriving_light.x, arriving_light.y, arriving_light.z)
            );
            float3 lamp_weight = body_weight * matt_color / PI;
            if (has_highlight > 0.0f)
                lamp_weight += body_weight * bounce_gain *
                    ggx_highlight(surface.normal, to_eye, to_lamp, highlight_roughness, f0, f90);
            float3 lamp_light = lamp_weight * unshadowed_light;
            lamp_max[lamp_index] = max(lamp_max[lamp_index], max3(lamp_light.x, lamp_light.y, lamp_light.z));
            lamp_sum[lamp_index] += lamp_light;
            light += lamp_light * passed_of[lamp_index];
        }
        light += body_weight * matt_color * arriving_light / PI;
        if (surface.lobe != LOBE_DIFFUSE) {
            float3 mirror_weight =
                       body_weight * mirrored_reflectance * share_outside_face(
                           mirror_normal, surface.normal, surface.face_normal
                       ),
                   light_around = arriving_light / PI;
            if (surface.roughness < frame.roughest_mirror && !(flags_of(frame) & F_NO_REFLECTIONS) &&
                max3(mirror_weight.x, mirror_weight.y, mirror_weight.z) > 0.004f) {
                mirror_weight *= share_of_turned_metal(surface, direction);
                mirror_light = mirror_weight;
                mirror_weight_sum += 0.25f * mirror_weight;
                float alpha = max(surface.roughness * surface.roughness, 1e-4f),
                      random_1 = quick_samples.lobe_points[sample_index].x,
                      random_2 = quick_samples.lobe_points[sample_index].y,
                      mirror_distance = 0.0f;
                bool is_flat = HAS_ROUGH_MIRRORS && alpha >= LEAST_ALPHA_FOR_MORE_RAYS &&
                    dot(surface.normal, surface.face_normal) > 0.9999f;
                if (is_flat) {
                    float2 random = mirror_random(pixel, sample_index);
                    random_1 = random.x;
                    random_2 = random.y;
                }
                float tilt_angle = atan(
                    alpha * sqrt(random_1 / max(1.0f - random_1, 1e-6f))
                ), turn_angle = 2.0f * PI * random_2;
                float3 mirrored_direction = reflect(
                    direction,
                    direction_around(
                        mirror_normal, float3(
                            sin(tilt_angle) * cos(turn_angle), sin(tilt_angle) * sin(turn_angle), cos(tilt_angle)
                        )
                    )
                );
                if (dot(mirrored_direction, surface.face_normal) <= 0.0f)
                    mirrored_direction = reflect(direction, mirror_normal);
                light_around = shade_simple(
                    structure, scene, sky, sky_for_light, surface.place + surface.face_normal * ray_start_lift,
                    mirrored_direction, hit.distance, to_sun, sample_record.lamp_place_and_shutter_time.xy,
                    sample_record.eye.xyz,
                    0.5f * alpha, &mirror_distance
                );
                // (the lobe is wider than what the pixels round it span)
                float mirror_pixels_here = HAS_ROUGH_MIRRORS && alpha >= LEAST_ALPHA_FOR_MORE_RAYS
                    ? 2.0f * alpha * mirror_distance / (frame.pixel_angle * (hit.distance + mirror_distance))
                    : 0.0f;
                wide_count += mirror_pixels_here > 4.0f ? 1u : 0u;
                flat_count += is_flat ? 1u : 0u;
                mirror_pixels = max(mirror_pixels, mirror_pixels_here);
            } else {
                mirror_weight = body_weight * mirrored_share_of_rough(
                    scene, surface, direction, f0, mirrored_reflectance
                );
#ifdef ZN_MIRRORS_SHOW_LAMPS
                bool is_flat = dot(surface.normal, surface.face_normal) > 0.9999f;
                mirror_light = body_weight * bounce_gain *
                    shine_of_lamps(
                             structure, scene, surface, to_eye, ray_start_lift,
                             is_flat ? mirror_random(pixel, sample_index)
                                 : sample_record.lamp_place_and_shutter_time.xy, f0, f90
                    );
                mirror_weight_sum += 0.25f * body_weight * mirrored_reflectance;
                flat_count += is_flat ? 1u : 0u;
                wide_count++;
                mirror_pixels = 99.0f;
                has_lamp_shine = true;
#endif
            }
            if (has_lamp_shine)
                light += mirror_weight * light_around + mirror_light;
            else {
                light += mirror_weight * light_around;
                mirror_light *= light_around;
            }
        }
        if ((flags_of(frame) & F_HAZE) && surface.gets_haze) {
            float haze_share = (1.0f - exp(-hit.distance / frame.haze_distance)) * frame.haze_color.w;
            light = mix(light, frame.haze_color.rgb, haze_share);
            sunlight *= 1.0f - haze_share;
            mirror_light *= 1.0f - haze_share;
        }
        if (!all(isfinite(light)) || !all(isfinite(sunlight))) return false;
        sum += light;
        sunlight_sum += sunlight;
        color_sum += body_weight * (matt_color + mirrored_reflectance) + surface.emission;
        lowest_light = min(lowest_light, light + sunlight);
        highest_light = max(highest_light, light + sunlight);
        if (HAS_ROUGH_MIRRORS) {
            mirror_sum += mirror_light;
            float3 rest_is_even = light + sunlight - mirror_light;
            lowest_rest = min(lowest_rest, rest_is_even);
            highest_rest = max(highest_rest, rest_is_even);
        }
    }
    if (sun_count > 0u)
        sun_state = sun_count < 4u || !is_same
            ? 3u
            : (min3(first_sun_passed.x, first_sun_passed.y, first_sun_passed.z) >= 0.98f
                   ? 1u
                   : (max3(first_sun_passed.x, first_sun_passed.y, first_sun_passed.z) <= 1e-3f ? 2u : 3u));
    color_sum *= 0.25f;
    // (.w: the surface's own colour, for a look at the neighbours)
    result.rest = float4(sum * 0.25f, color_sum.r + 0.5f * color_sum.g);
    result.sunlight = float4(sunlight_sum * 0.25f, color_sum.b + 0.5f * color_sum.g);
    // the four colours agree on the screen, with the sun and without it
    float3 display_difference = view_transform(
        frame, color_table, highest_light
    ) - view_transform(frame, color_table, lowest_light);
    bool is_even =
        max3(
            display_difference.x, display_difference.y, display_difference.z
        ) * 255.0f * 16.0f <= float(frame.tolerance_or_is_listed);
    // A rough mirror: four directions, the same in every pixel, draw four sharp images. A flat face's pixels take turns
    // with 64 directions, 8 x 8 of them have 256 (`mirror_mean`). On a curved or uneven one `mirror_more` sends 32 rays
    // where the four differ. The mirror image's light is kept apart. (Too narrow a lobe for the mean of 8 x 8 pixels:
    // the turns would show as dots.)
    bool is_narrow = flat_count == 4u && mirror_pixels < 12.0f;
    if (is_narrow) flat_count = 0u;
    if (HAS_ROUGH_MIRRORS && (flat_count == 4u || (wide_count == 4u && !is_even) || is_narrow)) {
        // (its four agree: `mirror_mean` asks the pixels round it)
        may_ask = is_narrow && max3(display_difference.x, display_difference.y, display_difference.z) * 255.0f <= 1.5f;
        display_difference = view_transform(frame, color_table, highest_rest + 0.25f * mirror_sum) -
            view_transform(frame, color_table, lowest_rest + 0.25f * mirror_sum);
        bool rest_is_even =
            max3(
                display_difference.x, display_difference.y, display_difference.z
            ) * 255.0f * 16.0f <= float(frame.tolerance_or_is_listed);
        keeps_mirror = flat_count == 4u || rest_is_even || is_narrow;
        asks_rays = flat_count != 4u;
        is_even = rest_is_even;
    }
    result.unused = HAS_ROUGH_MIRRORS ? pack_light(0.25f * mirror_sum) : 0u;
    if (keeps_mirror) result.rest.rgb -= 0.25f * mirror_sum;
    // a lamp that adds less than 1/400 of the pixel's light needs no exact edge
    float3 total_light = result.rest.rgb;
    float least_light = 0.0025f * max3(total_light.x, total_light.y, total_light.z);
    for (uint lamps_left = live_lamp_bits; lamps_left; lamps_left &= lamps_left - 1u) {
        uint lamp_index = ctz(lamps_left);
        if (lamp_max[lamp_index] <= least_light && !((dark_lamp_bits >> lamp_index) & 1u)) {
            lit_lamp_bits &= ~(1u << lamp_index);
            dark_lamp_bits &= ~(1u << lamp_index);
            mixed_lamp_bits &= ~(1u << lamp_index);
        } else if ((mixed_lamp_bits >> lamp_index) & 1u) {
            lit_lamp_bits &= ~(1u << lamp_index);
            dark_lamp_bits &= ~(1u << lamp_index);
        }
    }
    result.lamp_indices = 0xffffffffu;
    result.rays = 0u;
    result.sun_count = 0u;
    if (lamps_to_refine == 0u) {
        uint kept_count = 0u;
        // (the uncertain ones first)
        uint first_lamps = (mixed_lamp_bits | hidden_lamp_bits) & live_lamp_bits,
            other_lamps = (lit_lamp_bits | dark_lamp_bits) & ~(mixed_lamp_bits | hidden_lamp_bits) & live_lamp_bits;
        for (; (first_lamps | other_lamps) && kept_count < KEPT_LAMP_COUNT;) {
            uint lamp_index = ctz(first_lamps ? first_lamps : other_lamps);
            if (first_lamps)
                first_lamps &= first_lamps - 1u;
            else
                other_lamps &= other_lamps - 1u;
            if ((!((mixed_lamp_bits >> lamp_index) & 1u) &&
                 max3(passed_of[lamp_index].x, passed_of[lamp_index].y, passed_of[lamp_index].z) -
                         min3(passed_of[lamp_index].x, passed_of[lamp_index].y, passed_of[lamp_index].z) >
                     0.015f))
                continue;
            float3 kept_light = 0.25f * lamp_sum[lamp_index];
            // (blocked without a doubt: its light was not worked out)
            if (max3(kept_light.x, kept_light.y, kept_light.z) > 6e4f ||
                (lamp_max[lamp_index] <= 0.0f && ((dark_lamp_bits >> lamp_index) & 1u)))
                continue;
            result.lamps[kept_count] = half4(half3(kept_light), half(passed_of[lamp_index].y));
            result.lamp_indices =
                (result.lamp_indices & ~(31u << (5u * kept_count))) | (lamp_index << (5u * kept_count));
            if (lean_bits_of(frame) & 8u) result.rays |= uint(ray_bits_of[lamp_index]) << (5u * kept_count);
            result.rest.rgb -= float3(result.lamps[kept_count].rgb) * passed_of[lamp_index].y;
            kept_count++;
        }
    }
    // (1 + how many of the four see the sun; 0: not known)
    if ((lean_bits_of(frame) & 8u) && lamps_to_refine == 0u && sun_count == 4u && (sun_ray_count & 16u))
        result.sun_count = sun_ray_count + 1u - 16u;
    // (a mixed lamp has neither bit, but is counted: bits 8.. of the state)
    state = uint4(
        PIXEL_SHADED | (is_even ? PIXEL_EVEN : 0u) | (keeps_mirror ? PIXEL_KEEPS_MIRROR : 0u) |
            (asks_rays ? PIXEL_ASKS_RAYS : 0u) |
            (keeps_mirror ? (asks_rays ? (may_ask ? PIXEL_MAY_ASK_RAYS : 0u) : mirror_strength(mirror_weight_sum))
                          : 0u) |
            (sun_state << 2) | id_of_face(first_face_normal),
        lit_lamp_bits, dark_lamp_bits, mixed_lamp_bits
    );
    return true;
}

inline float3 light_of_kept_lamps(device const QuickPixel& quick_pixel) {
    float3 light = 0.0f;
    for (uint kept_index = 0;
         kept_index < KEPT_LAMP_COUNT && ((quick_pixel.lamp_indices >> (5u * kept_index)) & 31u) != 31u; ++kept_index)
        light += float3(quick_pixel.lamps[kept_index].rgb) * quick_pixel.lamps[kept_index].w;
    return light;
}

inline void write_pixel(
    uint pixel_index, float3 light, constant FrameRecord& frame, texture3d<float> color_table, device uchar4* picture,
    device float4* linear_picture
) {
    if (flags_of(frame) & F_EXR) linear_picture[pixel_index] = float4(light, 1.0f);
    picture[pixel_index] = uchar4(uchar3(rint(view_transform(frame, color_table, light) * 255.0f)), 255);
}

inline uint append_to_list(device atomic_uint* list_sizes, uint list_index) {
    uint entry_index = atomic_fetch_add_explicit(&list_sizes[list_index * 4u + 3u], 1u, memory_order_relaxed);
    // (the full list: 16 threads per pixel, the layers': two)
    if (entry_index % (list_index == 0u ? 2u : list_index == 3u ? 16u : list_index == 4u ? 1u : 32u) == 0u)
        atomic_fetch_add_explicit(&list_sizes[list_index * 4u], 1u, memory_order_relaxed);
    return entry_index;
}

// (--lean) Before anything is shaded, every second pixel sends one ray to each lamp and to the sun (`first_ray_of`).
// Where all pixels of a face within a small square say the same (x: seen, y: blocked, both: too faint to count),
// `quick_shade` sends no more; else its four. A shadow one pixel wide is met by the ray of the pixel that it lies on.
uint2 sure_lamps(uint2 pixel, constant FrameRecord& frame, device const uint4* first_rays, thread uint2& own_bits) {
    uint4 own_rays = first_rays[pixel.y * frame.width + pixel.x];
    own_bits = own_rays.zw;
    uint all_lit = 0xffffffffu, all_dark = 0xffffffffu, ray_count = 0u;
    if (own_rays.x == 0xffffffffu) {
        own_bits = 0u;
        return uint2(0u);
    }
#ifndef SURE_WINDOW_REACH
#define SURE_WINDOW_REACH 4
#define SURE_LEAST_PIXELS 20u
#endif
    for (int y = max(int(pixel.y) - SURE_WINDOW_REACH, 0); y <= min(int(pixel.y) + SURE_WINDOW_REACH,
        int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - SURE_WINDOW_REACH, 0), column = x + ((x ^ y) & 1);
             column <= min(int(pixel.x) + SURE_WINDOW_REACH, int(frame.width) - 1); column += 2) {
            uint4 other_rays = first_rays[uint(y) * frame.width + uint(column)];
            if (other_rays.x != own_rays.x || other_rays.y != own_rays.y >> 1 << 1) continue;
            all_lit &= other_rays.z;
            all_dark &= other_rays.w;
            ray_count++;
        }
    return ray_count >= SURE_LEAST_PIXELS ? uint2(all_lit, all_dark) : uint2(0u);
}

kernel void quick_shade(
    uint2 pixel [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device const uint4* first_rays [[buffer(16)]], device float4* light_sums [[buffer(24)]],
    device QuickPixel* quick_pixels [[buffer(17)]], device uint4* pixel_states [[buffer(18)]],
    device uint* first_objects [[buffer(19)]], device atomic_uint* list_sizes [[buffer(27)]],
    constant QuickSamples& quick_samples [[buffer(29)]]
) {
    if (pixel.x >= frame.width || pixel.y >= frame.height) return;
    device uint2* pixel_lists = (device uint2*)light_sums; // (the lists are bound there)
    uint pixel_index = pixel.y * frame.width + pixel.x;
    MAKE_SCENE;
    uint object_index = 0xffffffffu;
    QuickPixel quick_pixel;
    uint4 state;
    uint only_read = 0u;
    if (IS_TWEEN) {
        uint change_mark_bits = pixel_states[pixel_index].x;
        only_read = change_mark_bits & 1u ? 0u : PIXEL_ONLY_READ;
        if (!(change_mark_bits & 2u)) {
            pixel_states[pixel_index] = uint4(PIXEL_ONLY_READ, 0u, 0u, 0u);
            first_objects[pixel_index] = 0xffffffffu;
            return;
        }
    }
    quick_pixel.lamp_indices = 0xffffffffu;
    quick_pixel.rays = 0u;
    quick_pixel.sun_count = 0u;
    uint pixel_kind = kind_of_pixel(scene, frame, camera_samples, raster, pixel, object_index);
    if (pixel_kind == 3u) {
        quick_pixel.rest = 0.0f;
        quick_pixel.sunlight = 0.0f;
        for (uint sample_index = 0; sample_index < frame.sample_count; ++sample_index)
            quick_pixel.rest.rgb += sky_of_camera(scene, sky, camera_ray(frame, camera_samples[sample_index], pixel));
        quick_pixel.rest.rgb /= float(frame.sample_count);
        state = uint4(PIXEL_SHADED | PIXEL_EVEN | PIXEL_SKY, 0u, 0u, 0u);
    } else if (pixel_kind == 2u) {
        pixel_states[pixel_index] = uint4(only_read, 0u, 0u, 0u);
        first_objects[pixel_index] = object_index;
        pixel_lists[3u * frame.width * frame.height + append_to_list(list_sizes, 3u)] = uint2(pixel_index, 0u);
        return;
    }
    uint2 sure_lamp_bits = 0u, own_bits = 0u;
    if ((lean_bits_of(frame) & 32u) && pixel_kind == 1u) sure_lamp_bits =
        sure_lamps(pixel, frame, first_rays, own_bits);
    if (pixel_kind == 3u) {
    } else if (pixel_kind == 0u ||
               !shade_four_samples(
                   pixel, structure, scene, frame, camera_samples, quick_samples, lamps, sky, sky_for_light,
                   color_table, raster, object_index, 0u, quick_pixel, state, sure_lamp_bits, own_bits
               )) {
        pixel_states[pixel_index] = uint4(only_read, 0u, 0u, 0u);
        return;
    }
    state.x |= only_read;
    quick_pixels[pixel_index] = quick_pixel;
    pixel_states[pixel_index] = state;
    first_objects[pixel_index] = object_index;
}
#endif
