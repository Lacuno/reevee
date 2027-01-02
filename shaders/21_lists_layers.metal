// The lists for work put off. Small kernels trace rays much faster than big ones, so the big ones only write down which
// mirror images and shadow rays they need (LaterMirror, LaterSurface, LaterRay, LaterSun); the files 31 to 33 work the
// lists off. `quick_layers` shades pixels seen through a pane with four samples.

#if ZN_PART != 2
void lamps_known_around(
    uint2 pixel, constant FrameRecord& frame, uint object_index, uint face_id, device const uint4* pixel_states,
    device const uint* first_objects, thread uint& known_lit_lamp_bits, thread uint& known_dark_lamp_bits
);
#ifdef ZN_ONLY_RECTANGLE_LAMPS
constant bool TRACES_RAYS_LATER = true;
#else
// (point and spot lamps shine back as well: their rays are traced in place)
constant bool TRACES_RAYS_LATER = false;
#endif
// The shadow rays and the mirror images of these samples are not traced where they come up, inside the largest kernels
// there are (6 to 8 ns a ray, against about 1 in a small one). `lean_shade1` and `layers_shade` write down what is to
// be asked (WRITES_DOWN). `late_mirror` shades the mirror images, `late_ask` goes through the lamps of each surface and
// lists the rays that are needed, `late_trace` sends them, all threads busy, and `lean_sum` and `layers_sum` add up.
struct LaterSurface {
    packed_float3 place;
    uint asked_lamps;
    packed_float3 normal;
    uint seen_lamps;
    packed_float3 face_normal;
    float other_light;
    packed_float3 matt_weight;
    uint next;
    packed_float3 sunlight;
    uint owner;
};

// `asked_lamps`: a bit for each, bit 31 the sun (`sunlight`: its light). `seen_lamps`: known to be seen. `matt_weight`:
// what a lamp's light counts. `other_light`: what is there without them. `owner`: OWNER(). After `late_ask` `normal` is
// the light that needed no ray, `matt_weight` that of the asked lamps without their shadows, and `seen_lamps` the first
// of the rays.
struct LaterMirror {
    packed_float3 origin, direction;
    float way_before, spread;
    packed_half3 to_second_face;
    ushort sample_and_faces;
};

// A mirror image, and where it goes: `mirror_and_face` is the number of its LaterMirror x 2 + the face.
// `LaterMirror` above: `to_second_face` leads to a pane's second face (bit 8 of `sample_and_faces`: it has one);
// `late_mirror` puts the light of both faces over `origin` and `direction`.
struct MirrorUse {
    packed_float3 weight;
    uint mirror_and_face, next, owner;
};

// `light`: its light, then what came through of it.
struct LaterRay {
    uint surface;
    packed_half3 light;
    ushort lamp_index;
    uint next;
};

// The sun on what a mirror image shows, without its shadow. `mirror_and_faces`: the LaterMirror's number x 4 + which
// faces (1, 2 or both).
struct LaterSun {
    packed_float3 origin;
    uint mirror_and_faces;
    packed_half3 light;
    ushort sample_index;
};

// Which 16 of the 256 parts of the sun a 2 x 2 block of pixels looks at (`wide_penumbra_directions` of the sample;
// another in each of 4 x 4 blocks).
inline uint sun_part_of_block(uint2 pixel) {
    uint2 block_place = pixel >> 1;
    return (block_place.x & 1u) + 2u * (block_place.y & 1u) + 4u * ((block_place.x >> 1) & 1u) +
        8u * ((block_place.y >> 1) & 1u);
}

// A layer pixel whose own first surface is solid (a brick whose material could turn clear). Its state: .w bit 8; .z
// bits 16 and up: how far its four samples lie apart with their own shadows. Only in a wide half shadow may it take its
// neighbours' share of the sun and stop at four: a dark joint between lit bricks has the same light on both sides, but
// its samples differ.
#define HAS_SOLID_FIRST_SURFACE(t) (((t).w >> 8) & 1u)
// Which of the sums it belongs to; whether its lamps and sun stay apart from the rest (`sun_of_layer`); the sample
// number of its rays.
#define PACKED_OWNER(sum_index, is_apart, shadow_sample) ((sum_index) | (is_apart) << 2 | (shadow_sample) << 4)

// The lists, and the sample that fills them. `last`: the sample's latest surface and mirror use.
struct LaterLists {
    device atomic_uint* counts;
    device uint2* sample_heads;
    device LaterSurface* surfaces;
    device LaterMirror* mirrors;
    device MirrorUse* mirror_uses;
    device LaterRay* rays;
    device LaterSun* suns;
    uint list_capacities[4], head_count, sum_index;
    uint2 last;
};

// `counts` begins with the room of each list (LIST_*) and of the heads; then for each round (0, 1: `lean_shade1`, 2:
// `layers_shade`) four numbers a list: threadgroups, 1, 1, entries. `memory`: where the lists lie.
#define LIST_MIRRORS 0u
#define LIST_SURFACES 1u
#define LIST_USES 2u
#define LIST_RAYS 3u

inline LaterLists later_lists(device atomic_uint* all_counts, device uchar* memory, uint round) {
    LaterLists lists_for_later;
    lists_for_later.counts = all_counts + 8u + 16u * round;
    lists_for_later.sum_index = 0u;
    lists_for_later.last = 0xffffffffu;
    for (uint list_index = 0; list_index < 4u; ++list_index)
        lists_for_later.list_capacities[list_index] = atomic_load_explicit(
            &all_counts[list_index], memory_order_relaxed
        );
    lists_for_later.head_count = atomic_load_explicit(&all_counts[4], memory_order_relaxed);
    lists_for_later.sample_heads = reinterpret_cast<device uint2*>(memory);
    memory += ulong(lists_for_later.head_count) * sizeof(uint2);
    lists_for_later.mirrors = reinterpret_cast<device LaterMirror*>(memory);
    memory += ulong(lists_for_later.list_capacities[LIST_MIRRORS]) * sizeof(LaterMirror);
    lists_for_later.surfaces = reinterpret_cast<device LaterSurface*>(memory);
    memory += ulong(lists_for_later.list_capacities[LIST_SURFACES]) * sizeof(LaterSurface);
    lists_for_later.mirror_uses = reinterpret_cast<device MirrorUse*>(memory);
    memory += ulong(lists_for_later.list_capacities[LIST_USES]) * sizeof(MirrorUse);
    lists_for_later.rays = reinterpret_cast<device LaterRay*>(memory);
    memory += ulong(lists_for_later.list_capacities[LIST_RAYS]) * sizeof(LaterRay);
    // (as much room as for the mirror images; its numbers stand behind all the others)
    lists_for_later.suns = reinterpret_cast<device LaterSun*>(memory);
    return lists_for_later;
}

// `count` free entries of a list in one piece (one atomic for all threads of the group that ask). No room: 0xffffffff,
// and the program makes more and draws the picture again (src/late_rays.rs).
inline uint take_entries(device atomic_uint* list_counts, uint count, uint list_capacity) {
    uint sum = simd_sum(count), entries_before = simd_prefix_exclusive_sum(count), first_entry = 0u;
    if (simd_is_first()) {
        first_entry = atomic_fetch_add_explicit(&list_counts[3], sum, memory_order_relaxed);
        atomic_fetch_max_explicit(&list_counts[0], (first_entry + sum + 31u) / 32u, memory_order_relaxed);
    }
    first_entry = simd_broadcast_first(first_entry) + entries_before;
    return first_entry + count <= list_capacity ? first_entry : 0xffffffffu;
}

inline uint take_later(thread const LaterLists& lists_for_later, uint list_index) {
    return take_entries(lists_for_later.counts + 4u * list_index, 1u, lists_for_later.list_capacities[list_index]);
}

inline uint count_later(thread const LaterLists& lists_for_later, uint list_index) {
    return min(
        atomic_load_explicit(
            &lists_for_later.counts[4u * list_index + 3u], memory_order_relaxed
        ), lists_for_later.list_capacities[list_index]
    );
}

inline void use_mirror(thread LaterLists& lists_for_later, uint mirror_index, uint face_index, float3 weight) {
    uint use_index = take_later(lists_for_later, LIST_USES);
    if (use_index == 0xffffffffu || mirror_index == 0xffffffffu) return;
    device MirrorUse& mirror_use = lists_for_later.mirror_uses[use_index];
    mirror_use.weight = weight;
    mirror_use.mirror_and_face = mirror_index * 2u + face_index;
    mirror_use.next = lists_for_later.last.y;
    mirror_use.owner = lists_for_later.sum_index;
    lists_for_later.last.y = use_index;
}

template <bool WRITES_DOWN>
float3 lean_sample(
    uint2 pixel, uint sample_index, uint shadow_sample, thread uint& surfaces_hash, thread float3* kept_apart,
    thread float4* pane_mirrors, instance_acceleration_structure structure, thread const Scene& scene,
    constant FrameRecord& frame, constant CameraSample* camera_samples, device const LampRecord* lamps,
    texture2d<float> sky,
    texture2d<float> sky_for_light, texture2d_array<uint> raster, device const uint4* pixel_states,
    device const uint* first_objects, thread LaterLists& later, float sun_known = -1.0f
);

// What four samples behind a pane have found. The sun behind it is kept apart, without its shadow; the shadow is taken
// from the 3 x 3 pixels, which look at different parts of the sun (`sun_of_layer`).
void store_layer(
    uint pixel_index, constant FrameRecord& frame, texture3d<float> color_table, float3 sum, float3 sunlight,
    float3 sunlight_passed, float3 lamp_light, float3 lamp_light_passed, float3 lowest_light, float3 highest_light,
    uint surfaces_hash, bool is_even, device QuickPixel* quick_pixels, device uint4* pixel_states,
    bool is_solid_first = false, uint own_difference = 0u
) {
    float3 display_difference = view_transform(
        frame, color_table, highest_light
    ) - view_transform(frame, color_table, lowest_light);
    QuickPixel quick_pixel;
    quick_pixel.rest = float4(sum, 0.0f);
    quick_pixel.sunlight = float4(view_transform(frame, color_table, sum + sunlight + lamp_light), 0.0f);
    sunlight = min(sunlight, 6e4f);
    lamp_light = min(lamp_light, 6e4f);
    sunlight_passed = min(sunlight_passed, sunlight);
    lamp_light_passed = min(lamp_light_passed, lamp_light);
    quick_pixel.lamps[0] = half4(half3(sunlight), half(lamp_light_passed.r));
    quick_pixel.lamps[1] = half4(half3(sunlight_passed), half(lamp_light_passed.g));
    quick_pixel.lamps[2] = half4(half3(lamp_light), half(lamp_light_passed.b));
    quick_pixel.lamp_indices = 0xffffffffu;
    quick_pixel.rays = 0u;
    quick_pixel.sun_count = 0u;
    quick_pixels[pixel_index] = quick_pixel;
    uint level_difference = uint(max3(display_difference.x, display_difference.y, display_difference.z) * 255.0f);
    pixel_states[pixel_index] = uint4(
        PIXEL_SHADED | PIXEL_LAYERED |
            (is_even && level_difference * 16u <= frame.tolerance_or_is_listed ? PIXEL_EVEN : 0u) |
            (pixel_states[pixel_index].x & PIXEL_ONLY_READ),
        surfaces_hash, min(level_difference, 0xffffu) | own_difference << 16, 4u | (is_solid_first ? 256u : 0u)
    );
}

// What lies behind a pane: four samples of the full path (--lean: the shadows apart).
kernel void quick_layers(
    uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, device uchar4* picture [[buffer(15)]],
    device float4* linear_picture [[buffer(16)]],
    device QuickPixel* quick_pixels [[buffer(17)]], device uint4* pixel_states [[buffer(18)]],
    device const uint* list_sizes [[buffer(27)]], device const uint2* pixel_lists [[buffer(19)]],
    constant QuickSamples& quick_samples [[buffer(29)]]
) {
    if (entry_index >= list_sizes[15]) return;
    uint pixel_index = pixel_lists[3u * frame.width * frame.height + entry_index].x;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    MAKE_SCENE;
    uint sample_indices[4] = {
        quick_samples.sample_indices[0], quick_samples.sample_indices[1], quick_samples.sample_indices[2],
        quick_samples.sample_indices[3]
    };
    FourSamples four_samples;
    four_samples.sample_indices = sample_indices;
    four_samples.is_single = false;
    if (lean_bits_of(frame) & 4u) {
        uint place_in_four = (pixel.x & 1u) + 2u * (pixel.y & 1u), surfaces_hash;
        four_samples.sum = 0.0f;
        four_samples.lowest = 1e9f;
        four_samples.highest = -1e9f;
        four_samples.is_even = true;
        uint sample_count = 0u;
        float4 pane_mirrors[7];
        pane_mirrors[0] = 0.0f;
        float3 sunlight = 0.0f, sunlight_passed = 0.0f, lamp_light = 0.0f, lamp_light_passed = 0.0f;
        for (uint sample_turn = 0; sample_turn < 4u; ++sample_turn) {
            uint sample_index = (sample_turn * 2u + (sample_turn >> 1)) & 3u; // 0 2 1 3
            float3 kept_apart[4] = {float3(0.0f), float3(-1.0f), float3(0.0f), float3(0.0f)};
            // (a pane's weak mirror image is traced in the first and the third sample, the next one takes it over)
            if (!(sample_turn & 1u))
                for (uint face_index = 1; face_index < 7u; ++face_index)
                    pane_mirrors[face_index].w = -1.0f;
            pane_mirrors[0].w = float(sample_turn & 1u);
            LaterLists no_later_lists;
            float3 light = lean_sample<false>(
                pixel, sample_indices[sample_index], 4u * sample_index + place_in_four, surfaces_hash, kept_apart,
                pane_mirrors, structure,
                scene, frame, camera_samples, lamps, sky, sky_for_light, raster, pixel_states, nullptr, no_later_lists
            );
            if (sample_turn == 0u)
                four_samples.surface_hash = surfaces_hash;
            else if (four_samples.surface_hash != surfaces_hash)
                four_samples.is_even = false;
            sunlight += kept_apart[0];
            sunlight_passed += kept_apart[0] * max(kept_apart[1], 0.0f);
            lamp_light += kept_apart[2];
            lamp_light_passed += kept_apart[3];
            four_samples.sum += light;
            light += kept_apart[0] + kept_apart[2];
            four_samples.lowest = min(four_samples.lowest, light);
            four_samples.highest = max(four_samples.highest, light);
            sample_count++;
        }
        store_layer(
            pixel_index, frame, color_table, four_samples.sum / float(sample_count), sunlight / float(sample_count),
            sunlight_passed / float(sample_count), lamp_light / float(sample_count),
            lamp_light_passed / float(sample_count), four_samples.lowest,
            four_samples.highest, four_samples.surface_hash, four_samples.is_even, quick_pixels, pixel_states
        );
        return;
    } else
        shade_full<4>(
            pixel, structure, scene, frame, camera_samples, lamps, picture, linear_picture, sky,
            sky_for_light, color_table, raster, &four_samples
        );
    float3 lowest_shown = view_transform(frame, color_table, four_samples.lowest),
           highest_shown = view_transform(
               frame, color_table, four_samples.highest
           ), difference = highest_shown - lowest_shown;
    bool is_even = four_samples.is_even &&
        max3(difference.x, difference.y, difference.z) * 255.0f * 16.0f <= float(frame.tolerance_or_is_listed);
    QuickPixel quick_pixel;
    quick_pixel.rest = float4(four_samples.sum, 0.0f);
    quick_pixel.sunlight = float4(view_transform(frame, color_table, four_samples.sum), 0.0f);
    quick_pixel.lamp_indices = 0xffffffffu;
    quick_pixel.rays = 0u;
    quick_pixel.sun_count = 0u;
    quick_pixels[pixel_index] = quick_pixel;
    // (.z: read by `lean_look` alone)
    pixel_states[pixel_index] = uint4(
        PIXEL_SHADED | PIXEL_LAYERED | (is_even ? PIXEL_EVEN : 0u), four_samples.surface_hash,
        uint(max3(difference.x, difference.y, difference.z) * 255.0f), 0u
    );
}
#endif
