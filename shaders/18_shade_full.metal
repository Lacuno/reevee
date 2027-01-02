// `shade_full` is the reference: one pixel, each of its samples worked out completely, through all panes, with every
// shadow and mirror ray. The faster kernels below must look like it. Whole pictures take this way with another number
// of samples than 16, lens blur, more than 31 lamps or --shade-all; else only single pixels do, one sample a thread.
// In: a pixel. Out: its colour.

// MOST_SAMPLES: how many samples one call shades at most (16: `render`, `four` is null; 4: `quick_layers`; 1:
// `render_list`, one sample a thread). The compiler then knows `four` and `is_single`, leaves out what the caller never
// reaches, and the arrays are as long as needed.
template <int MOST_SAMPLES>
void shade_full(
    uint2 pixel, instance_acceleration_structure structure, thread const Scene& scene, constant FrameRecord& frame,
    constant CameraSample* camera_samples, device const LampRecord* lamps, device uchar4* picture,
    device float4* linear_picture, texture2d<float> sky, texture2d<float> sky_for_light,
    texture3d<float> color_table, texture2d_array<uint> raster, thread FourSamples* four_samples = nullptr
) {
    uint sample_count = frame.sample_count;
    uint pixel_index = pixel.y * frame.width + pixel.x;
    float3 sum = float3(0.0f);
    // The sun's soft shadow. The first hits' sunlight is kept aside without its shadow; then one test ray per sample
    // goes to the sun's rim, 16 points round it (a chord between two misses at most 0.2 % of the disc). All test rays
    // agree: fully lit or fully shaded, done. Else the pixel is in a half shadow (or on an edge): 4 more rays per
    // sample, 64 directions in all. The directions are the same for every pixel, so nothing crawls, and 64 steps are
    // below one 8-bit level each on a film's tiles.
    if (MOST_SAMPLES == 16) four_samples = nullptr;
    float3 sunlights[MOST_SAMPLES], sun_starts[MOST_SAMPLES], sun_rim_passed[MOST_SAMPLES];
    uint sun_samples[MOST_SAMPLES];
    uint sun_objects[MOST_SAMPLES];
    float3 sun_normals[MOST_SAMPLES];
    uint sun_count = 0;
    // The lamps' shadows at the first hits. A pixel whose samples lie on one even surface tests each lamp with five
    // rays, from samples spread over the pixel to the lamp's corners and middle. All free, or all blocked where the
    // stored light says so too: no more rays to that lamp. Else, and on every edge: one ray per sample. Surfaces behind
    // a layer or beside an edge learn the same from their first five samples (src/samples.rs puts those first whose
    // points lie nearest the lamps' corners and middle).
    LampsOfSurface lamps_of_surfaces[3];
    uint asked_lamp_bits[3] = {0u, 0u, 0u}, seen_count = 0u;
#ifdef ZN_SOFT_LAMP_COUNT
    // The first matt surface of each sample: its place, the lamps' light on it without shadow, what one ray to each
    // found, and which surface it is (its number in `lamps_of_surfaces`, 9: none). Small numbers: with 2.5 KB a thread
    // instead of 0.6 a room took a third longer. They hold 16 samples; with more the turns below empty them in between.
    packed_float3 soft_starts[MOST_SAMPLES];
    packed_half3 soft_lights[MOST_SAMPLES * SOFT_LAMP_COUNT];
    uint soft_passed[MOST_SAMPLES * SOFT_LAMP_COUNT];
    uchar soft_surface[MOST_SAMPLES];
    for (uint slot_index = 0; slot_index < uint(MOST_SAMPLES); ++slot_index)
        soft_surface[slot_index] = 9;
#endif
    uint lit_after_all_lamp_bits = 0u; // lamps that were seen although the stored light calls them blocked
    half3 lamp_passed[16];
    uint known_dark_lamp_bits = 0u, known_lit_lamp_bits = 0u, lamp_object = 0xffffffffu;
    float3 lamp_place = float3(0.0f), lamp_normal = float3(0.0f);
    if (!four_samples && (flags_of(frame) & F_HITS_FROM_RASTER) && frame.lamp_count > 0u && sample_count >= 8u &&
        !(flags_of(frame) & (F_ASK_ALL_LAMPS | F_ONLY_TRAVERSAL | F_ONLY_FIRST_HITS | F_SHOW_STORED_LIGHT))) {
        float3 test_places[5];
        bool is_even = true;
        uint said_blocked_lamp_bits = 0u;
        for (uint test_index = 0; test_index < 5u && is_even; ++test_index) {
            uint sample_index = test_index * (frame.sample_count - 1u) / 4u;
            constant CameraSample& sample = camera_samples[sample_index];
            float2 pixel_place = float2(pixel) + 0.5f + sample.pixel_offset_lamp_and_lobe_numbers.xy;
            float3 direction = normalize(
                       sample.to_picture_middle.xyz +
                           (pixel_place.x / float(frame.width) - 0.5f) * sample.picture_width_vector.xyz +
                       (0.5f - pixel_place.y / float(frame.height)) * sample.picture_height_vector.xyz
                   ),
                   face_normal = float3(0.0f);
            Hit hit = hit_and_face_from_raster(
                scene, raster.read(pixel, sample_index).xy, sample.eye.xyz, direction, face_normal
            );
            if (!hit.found) {
                is_even = false;
                break;
            }
            float3 place = sample.eye.xyz + direction * hit.distance;
            if (test_index == 0u) {
                lamp_object = hit.instance_index;
                lamp_place = place;
                lamp_normal = face_normal;
                said_blocked_lamp_bits = blocked_lamp_bits_at(scene, face_with_light(structure, scene, hit, direction));
            } else
                is_even = hit.instance_index == lamp_object && is_same_plane(
                    place, face_normal, lamp_place, lamp_normal
                );
            test_places[test_index] = place + face_normal * (1e-4f + 2e-6f * length(place));
        }
        if (!is_even)
            lamp_object = 0xffffffffu;
        else
            for (uint lamp_index = 0; lamp_index < min(frame.lamp_count, 16u); ++lamp_index) {
                LampRecord lamp = lamps[lamp_index];
                if (lamp.slot_area_and_cutoff.z > 0.5f || lamp.side_u_and_shadow.w < 0.5f ||
                    (kind_of_lamp(lamp) < 1.5f &&
                     dot(lamp_place - lamp.center_and_kind.xyz, lamp.direction_and_cone.xyz) <= 0.0f))
                    continue;
                bool is_said_blocked = lamp_index < 16u && ((said_blocked_lamp_bits >> lamp_index) & 1u);
                // (five blocked rays alone are no proof: a slit may show the lamp's middle)
                bool is_dark = is_said_blocked, is_lit = true;
                float3 first_passed = float3(0.0f);
                for (uint test_index = 0; test_index < 5u && (is_dark || is_lit); ++test_index) {
                    float3 origin = test_places[test_index], target;
                    aim_at_lamp(lamp, origin, LAMP_TEST_POINTS[test_index], target);
                    float3 way_to_lamp = target - origin;
                    float distance = length(way_to_lamp);
                    float3 passed_light = distance > 1e-6f ? transmittance(
                                                           structure, scene, origin, way_to_lamp / distance,
                                                           distance * 0.9999f, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                                                       )
                                                     : float3(1.0f);
                    is_dark = is_dark && max3(passed_light.x, passed_light.y, passed_light.z) <= 1e-3f;
                    if (test_index == 0u)
                        first_passed = passed_light;
                    else
                        is_lit = is_lit && is_same_light(passed_light, first_passed);
                }
                if (is_dark)
                    known_dark_lamp_bits |= 1u << lamp_index;
                else if (is_lit && !(flags_of(frame) & F_SHADE_ONCE) &&
                         max3(first_passed.x, first_passed.y, first_passed.z) > 1e-3f) {
                    known_lit_lamp_bits |= 1u << lamp_index;
                    lamp_passed[lamp_index] = half3(first_passed);
                }
            }
    }
    if (four_samples) {
        four_samples->lowest = 1e9f;
        four_samples->highest = -1e9f;
        four_samples->surface_hash = 0u;
        four_samples->is_even = true;
    }
    bool is_single = MOST_SAMPLES == 1;
    uint run_count = is_single ? 1u : four_samples ? 4u : sample_count;
    for (uint run_index = 0; run_index < run_count; ++run_index) {
        uint sample_index = four_samples ? four_samples->sample_indices[run_index] : run_index, surfaces_hash = 1u;
        constant CameraSample& sample = camera_samples[sample_index];
        uint sun_count_before = sun_count;
        // (four samples: the first asks the lamps that the stored light calls blocked, and the others where it sees
        // one)
        bool asks_blocked = sample_index % 6u == 0u;
        float2 pixel_place = float2(pixel) + 0.5f + sample.pixel_offset_lamp_and_lobe_numbers.xy;
        float picture_x = pixel_place.x / float(frame.width) - 0.5f,
              picture_y = 0.5f - pixel_place.y / float(frame.height);
        float3 direction = normalize(
            sample.to_picture_middle.xyz + picture_x * sample.picture_width_vector.xyz +
                picture_y * sample.picture_height_vector.xyz
        );
        float3 origin = sample.eye.xyz;
        // a thin lens: aim at the plane of focus through a point on the aperture
        if (sample.lens_offset_and_focus_distance.w > 0.0f) {
            float3 focus_point =
                origin + direction * (sample.lens_offset_and_focus_distance.w / max(
                    dot(direction, sample.view_direction.xyz), 1e-4f
                ));
            origin += sample.lens_offset_and_focus_distance.xyz;
            direction = normalize(focus_point - origin);
        }
        // (four samples only: each pixel of a 2 x 2 block looks at other parts of the sun and of the lamps, so that a
        // step shows)
        uint shadow_sample =
            four_samples && !is_single ? 4u * run_index + (pixel.x & 1u) + 2u * (pixel.y & 1u) : sample_index;
        float3 to_sun = camera_samples[shadow_sample].sun_direction_and_lobe_number.xyz;
        float3 light = float3(0.0f), weight = float3(1.0f);
        float nearest = frame.clip_start, way_before = 0.0f, first_distance = -1.0f;
        bool first_has_haze = false;
#ifdef ZN_SOLID_GLASS
        // (its way was bent; how wide rough glass has made it)
        bool is_bent = false;
        float cone_spread = 0.0f;
#endif
        uint entered_pane = 0xffffffffu;
        // the last pane's mirror image
        float3 pane_normal = 0.0f, pane_place = 0.0f, pane_light = 0.0f;
        float pane_roughness = -1.0f, pane_distance = 0.0f;
        if (flags_of(frame) & F_ONLY_TRAVERSAL) {
            Hit hit = (flags_of(frame) & F_HITS_FROM_RASTER)
                ? hit_from_raster(scene, raster.read(pixel, sample_index).xy, origin, direction)
                : trace_closest(
                      structure, scene, origin, direction, nearest, INFINITY, MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR,
                      0.0f
                  );
            sum += hit.found ? float3(fract(hit.distance)) : float3(0.0f);
            continue;
        }
        for (int depth = 0; depth < 16; ++depth) {
            Hit hit = (depth == 0 && (flags_of(frame) & F_HITS_FROM_RASTER))
                ? hit_from_raster(scene, raster.read(pixel, sample_index).xy, origin, direction)
                : trace_closest(
                      structure, scene, origin, direction, nearest, INFINITY, MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR,
                      0.0f
                  );
            if (four_samples)
                surfaces_hash =
                    surfaces_hash * 2654435761u + (hit.found ? hit.instance_index + 2u : 1u) * (hit.is_front ? 1u : 3u);
#ifdef ZN_SOLID_GLASS
            if (is_bent)
                light +=
                    weight * light_of_seen_lamps(
                        scene, origin, direction, hit.found ? hit.distance : INFINITY, cone_spread
                    );
#endif
            if (!hit.found) {
                light += weight * sky_of_camera(scene, sky, direction);
                break;
            }
            if ((flags_of(frame) & F_SHOW_IDS) && sample_index == 0u && depth == 0)
                linear_picture[pixel_index] = float4(
                    float(hit.instance_index), float(hit.triangle_index), hit.distance, 1.0f
                );
            float way_length = way_before + hit.distance;
#ifdef ZN_SOLID_GLASS
            way_length += hit.distance * cone_spread / frame.pixel_angle;
#endif
            Surface surface =
                surface_at(
                    scene, hit, direction, way_length,
                    RayView{way_length * frame.pixel_angle, float4(sample.eye.xyz, 1.0f)}
                );
#ifdef ZN_SOLID_GLASS
            if (surface.is_solid_glass) weight *= light_after_way(surface, hit.is_front, hit.distance);
#endif
            if (first_distance < 0.0f) {
                first_distance = way_length;
                first_has_haze = surface.gets_haze;
            }
            float coverage = hit.coverage;
            float3 to_eye = -direction;
            float3 mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, direction);
            float cos_view = max(dot(mirror_normal, to_eye), 1e-4f);
            float3 see_through_color =
                // what goes straight through, coloured
                surface.is_from_graph ? surface.behind : float3(1.0f - coverage);
            if (surface.is_from_graph) coverage = 1.0f; // a graph's closures carry their weights
            if (surface.lobe == LOBE_GLOSSY) {
                // Leaving a pane that was entered in front of it: the light mirrored between its two faces, summed
                // (parallel faces: 1 + r^2 + r^4 ..., r the mirroring inside).
                if (!hit.is_front && entered_pane == hit.instance_index) {
                    float mirrored_inside_share = max3(
                        surface.base_color.x, surface.base_color.y, surface.base_color.z
                    ),
                          more_bounces = 1.0f / max(1.0f - mirrored_inside_share * mirrored_inside_share, 0.05f);
                    // what is mirrored up leaves through the front face
                    see_through_color *= more_bounces;
                    surface.base_color *= see_through_color;
                    entered_pane = 0xffffffffu;
                } else
                    entered_pane = hit.is_front ? hit.instance_index : 0xffffffffu;
            }
            float3 layer_weight = weight * coverage; // this layer's share; what shows through it goes on behind it
            float f0_matt = (surface.ior - 1.0f) / (surface.ior + 1.0f);
            f0_matt *= f0_matt * 2.0f * surface.specular;
            float3 f0 = mix(float3(f0_matt), surface.base_color, surface.metallic), f90 = float3(1.0f);
            float2 reflectance = reflectance_of_lobe(scene, cos_view, surface.roughness);
            float3 mirrored_reflectance = reflectance_with_f0(f0, reflectance),
                bounce_gain = gain_of_more_bounces(f0, reflectance);
            float left_for_matt = 1.0f - reflectance_with_f0(float3(f0_matt), reflectance).x;
            // Glossy: the colour at every angle. Diffuse: no highlight at all.
            if (surface.lobe != LOBE_PRINCIPLED) {
                f90 = f0;
                mirrored_reflectance = f0;
                bounce_gain = float3(1.0f / max(reflectance.x + reflectance.y, 0.05f));
                left_for_matt = 1.0f;
            }
            float opaque_share = 1.0f - surface.transmission;
            float3 matt_color = surface.base_color * (1.0f - surface.metallic) * opaque_share * left_for_matt;
            float ray_start_lift = 1e-4f + 2e-6f * length(surface.place);
            light += layer_weight * surface.emission;
            float3 body_weight = layer_weight *
                surface.surface_weight; // the surface's share (glow and what shines through are the rest)
            if (flags_of(frame) & F_ONLY_FIRST_HITS) {
                light += weight * surface.base_color;
                break;
            }
            if (flags_of(frame) & F_SHOW_STORED_LIGHT) {
                Hit face_hit = face_with_light(structure, scene, hit, direction);
                light += weight *
                    ((flags_of(frame) & F_STORED_LIGHT)
                         ? stored_light_at(
                               scene, face_hit.instance_index, face_hit.triangle_index, face_hit.bary, face_hit.is_front
                           )
                         : 0.0f) /
                    PI;
                break;
            }
            if (flags_of(frame) & F_SUN) {
                float cos_sun = dot(surface.normal, to_sun);
                bool seen_sun = cos_sun > 0.0f && dot(surface.face_normal, to_sun) > 0.0f;
#ifdef ZN_SOLID_GLASS
                if (surface.is_solid_glass && !hit.is_front) seen_sun = false;
#endif
                // a pane glints only near the mirror direction: no ray for less than a tenth of a level
                if (seen_sun && (flags_of(frame) & F_SHADE_ONCE)) {
                    float highlight_roughness = max(surface.roughness, 0.08f);
                    float3 sun_highlight = body_weight * frame.sun_irradiance.rgb * cos_sun *
                        (matt_color / PI +
                         opaque_share * bounce_gain *
                             ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, f0, f90) +
                         surface.transmission *
                             ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, float3(f0_matt)));
                    seen_sun = max3(sun_highlight.x, sun_highlight.y, sun_highlight.z) > 1e-4f;
                }
                if (seen_sun) {
                    bool is_kept_apart = depth == 0 && !(flags_of(frame) & (F_NO_SUN_SHADOWS | F_SIXTEEN_SUNS));
                    float3 passed_to_sun = (flags_of(frame) & F_NO_SUN_SHADOWS)
                        ? float3(1.0f)
                        : (is_kept_apart ? float3(1.0f)
                                         : transmittance(
                                               structure, scene, surface.place + surface.face_normal * ray_start_lift,
                                               to_sun,
                                               INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                                           ));
                    if (is_kept_apart) {
                        float highlight_roughness = max(surface.roughness, 0.08f);
                        float3 brdf = matt_color / PI +
                            opaque_share * bounce_gain *
                                ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, f0, f90);
                        if (surface.transmission > 0.0f)
                            brdf += surface.transmission *
                                ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, float3(f0_matt));
                        sunlights[sun_count] = body_weight * frame.sun_irradiance.rgb * cos_sun * brdf;
                        sun_starts[sun_count] = surface.place + surface.face_normal * ray_start_lift;
                        sun_samples[sun_count] = sample_index;
                        sun_objects[sun_count] = hit.instance_index;
                        sun_normals[sun_count] = surface.face_normal;
                        sun_count++;
                        passed_to_sun = float3(0.0f);
                    }
                    if (max3(passed_to_sun.x, passed_to_sun.y, passed_to_sun.z) > 0.0f) {
                        float highlight_roughness = max(surface.roughness, 0.08f);
                        float3 brdf = matt_color / PI +
                            opaque_share * bounce_gain *
                                ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, f0, f90);
                        // the sun's glint on glass
                        if (surface.transmission > 0.0f)
                            brdf += surface.transmission *
                                ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, float3(f0_matt));
                        light += body_weight * frame.sun_irradiance.rgb * passed_to_sun * cos_sun * brdf;
                    }
                }
            }
            Hit lit_hit = face_with_light(structure, scene, hit, direction);
            float3 arriving_light = (flags_of(frame) & F_STORED_LIGHT)
                ? stored_light_at(scene, lit_hit.instance_index, lit_hit.triangle_index, lit_hit.bary, lit_hit.is_front)
                : frame.ambient_light.rgb * PI;
            arriving_light *= share_of_stored_light(surface.normal, surface.face_normal);
            float3 lamps_light = float3(0.0f);
            // What is known of the lamps holds for the samples on the tested surface. Behind a layer the lamps that the
            // stored light calls blocked are left out.
            bool is_known = depth == 0 && hit.instance_index == lamp_object &&
                is_same_plane(surface.place, surface.face_normal, lamp_place, lamp_normal);
            uint said_blocked_lamp_bits = 0u, dark_lamp_bits = known_dark_lamp_bits,
                lit_lamp_bits = is_known ? known_lit_lamp_bits : 0u,
                surface_index = 3u,
                 known_surface = 3u;
            if (!is_known && frame.lamp_count > 0u) {
                said_blocked_lamp_bits = blocked_lamp_bits_at(scene, lit_hit);
                dark_lamp_bits = asks_blocked ? 0u : said_blocked_lamp_bits & ~lit_after_all_lamp_bits;
                if (!(flags_of(frame) & F_ASK_ALL_LAMPS)) {
                    for (surface_index = 0u; surface_index < seen_count &&
                         !(lamps_of_surfaces[surface_index].instance_index == hit.instance_index &&
                           is_same_plane(
                               surface.place, surface.face_normal, lamps_of_surfaces[surface_index].place,
                               lamps_of_surfaces[surface_index].normal
                           ));
                         ++surface_index) {
                    }
                    if (surface_index == seen_count && seen_count < 3u)
                        lamps_of_surfaces[seen_count++] =
                            LampsOfSurface{hit.instance_index, surface.place, surface.face_normal, 0u, 0xffffffffu, 0u,
                                {}};
#ifdef ZN_SOFT_LAMP_COUNT
                    if (MOST_SAMPLES == 16 && soft_surface[sample_index & 15u] == 9u) {
                    } else
#endif
                        if (surface_index < 3u && lamps_of_surfaces[surface_index].sample_count >= 5u) {
                        lit_lamp_bits = (flags_of(frame) & F_SHADE_ONCE) ? 0u : lamps_of_surfaces[surface_index].lit;
                        dark_lamp_bits = lamps_of_surfaces[surface_index].dark & said_blocked_lamp_bits;
                        known_surface = surface_index;
                        surface_index = 3u;
                    }
                }
            }
            // (a layer that shows less than 1/300 of its colour, a ghost before it fades in, is not lit by the lamps)
            float3 most_shown = body_weight * max(matt_color, mirrored_reflectance);
#ifdef ZN_SOFT_LAMP_COUNT
            bool is_kept = MOST_SAMPLES == 16 && soft_surface[sample_index & 15u] == 9u &&
                max3(matt_color.x, matt_color.y, matt_color.z) > 0.0f;
            uint surface_group = surface_index;
            if (is_kept) {
                soft_surface[sample_index & 15u] = uchar(surface_group);
                soft_starts[sample_index & 15u] = surface.place + surface.face_normal * ray_start_lift;
                for (uint soft_lamp = 0; soft_lamp < SOFT_LAMP_COUNT; ++soft_lamp)
                    soft_passed[(sample_index & 15u) * SOFT_LAMP_COUNT + soft_lamp] = 0u;
            }
#endif
            uint neighbours_lit = is_single && depth == 0 ? four_samples->known_lit_lamp_bits : 0u,
                 neighbours_dark = is_single && depth == 0 ? four_samples->known_dark_lamp_bits : 0u;
            for (uint lamp_index = 0; lamp_index <
                 (max3(most_shown.x, most_shown.y, most_shown.z) > 0.003f || (flags_of(frame) & F_ASK_ALL_LAMPS)
                      ? frame.lamp_count
                      : 0u);
                 ++lamp_index) {
                // in the stored light, or no light from it here
                if (lamps[lamp_index].slot_area_and_cutoff.z > 0.5f ||
                    (lamp_index < 16u && ((dark_lamp_bits >> lamp_index) & 1u) &&
                        !((neighbours_lit >> lamp_index) & 1u)))
                    continue;
                // (only point lamps glint here; a mirror or a pane without a matt part gets nothing from the others)
                if ((flags_of(frame) & F_SHADE_ONCE) && kind_of_lamp(lamps[lamp_index]) < 1.5f &&
                    max3(matt_color.x, matt_color.y, matt_color.z) <= 0.0f)
                    continue;
                if ((neighbours_dark >> lamp_index) & 1u) continue;
                float3 to_lamp;
                float has_highlight;
                float3 visibility;
                bool is_from_neighbours = (neighbours_lit >> lamp_index) & 1u,
                     is_sure = is_from_neighbours || (lamp_index < 16u && ((lit_lamp_bits >> lamp_index) & 1u));
                float3 lamp_light = light_of_lamp(
                    structure, scene, lamps[lamp_index], surface.place, surface.normal, surface.face_normal,
                    ray_start_lift,
                    camera_samples[shadow_sample].lamp_place_and_shutter_time.xy, to_lamp, has_highlight,
                    is_from_neighbours ? float3(1.0f)
                        : is_sure
                        ? float3(
                              known_surface < 3u ? lamps_of_surfaces[known_surface].passed[lamp_index]
                                  : lamp_passed[lamp_index]
                          )
                        : float3(-1.0f),
                    visibility
                );
                if (surface_index < 3u && lamp_index < 16u && visibility.x >= 0.0f) {
                    uint lamp_bit = 1u << lamp_index;
                    bool lit_now = max3(visibility.x, visibility.y, visibility.z) > 1e-3f;
                    if (lit_now) lamps_of_surfaces[surface_index].dark &= ~lamp_bit;
                    if (!((asked_lamp_bits[surface_index] >> lamp_index) & 1u)) {
                        asked_lamp_bits[surface_index] |= lamp_bit;
                        lamps_of_surfaces[surface_index].passed[lamp_index] = half3(visibility);
                        if (lit_now) lamps_of_surfaces[surface_index].lit |= lamp_bit;
                    } else if (!is_same_light(visibility, float3(lamps_of_surfaces[surface_index].passed[lamp_index])))
                        lamps_of_surfaces[surface_index].lit &= ~lamp_bit;
                }
                if (lamp_index < 16u && ((said_blocked_lamp_bits >> lamp_index) & 1u) &&
                    max3(lamp_light.x, lamp_light.y, lamp_light.z) > 0.0f)
                    lit_after_all_lamp_bits |= 1u << lamp_index;
#ifdef ZN_SOFT_LAMP_COUNT
                if (is_kept && lamp_index < SOFT_LAMP_COUNT && visibility.x >= 0.0f) {
                    float3 unused_direction, unused_visibility;
                    float unused_highlight;
                    float3 unshadowed_light = min3(visibility.x, visibility.y, visibility.z) > 0.01f
                        ? lamp_light / visibility
                        : light_of_lamp(
                              structure, scene, lamps[lamp_index], surface.place, surface.normal, surface.face_normal,
                              ray_start_lift, float2(0.5f), unused_direction, unused_highlight, float3(1.0f),
                              unused_visibility
                          );
                    soft_passed[(sample_index & 15u) * SOFT_LAMP_COUNT + lamp_index] =
                        pack_float_to_unorm4x8(float4(visibility, 1.0f));
                    soft_lights[(sample_index & 15u) * SOFT_LAMP_COUNT + lamp_index] =
                        half3(min(unshadowed_light * body_weight * matt_color / PI, 6e4f));
                }
#endif
                // a lamp that the stored light calls blocked: only samples 0, 6, 12 look
                if (is_single && !is_from_neighbours && lamp_index < 16u &&
                    ((said_blocked_lamp_bits >> lamp_index) & 1u))
                    lamp_light *= 16.0f / 3.0f;
                lamps_light += lamp_light;
                if (has_highlight > 0.0f && opaque_share > 0.0f &&
                    max3(lamp_light.x, lamp_light.y, lamp_light.z) > 0.0f)
                    light += body_weight * opaque_share * bounce_gain * lamp_light *
                        ggx_highlight(surface.normal, to_eye, to_lamp, max(surface.roughness, 0.08f), f0, f90);
            }
            if (surface_index < 3u) lamps_of_surfaces[surface_index].sample_count++;
            light += body_weight * matt_color * (arriving_light + lamps_light) / PI;
            if (opaque_share > 0.0f && surface.lobe != LOBE_DIFFUSE) {
                float3 light_around;
                // A mirror image that counts less than 1/250 is not traced (the light around instead). One below 1/12
                // (paint, plastic, brick seen from the front) is traced in every second sample, for two.
                float3 mirror_weight = body_weight * opaque_share * mirrored_reflectance *
                    share_outside_face(mirror_normal, surface.normal, surface.face_normal);
                float most_mirrored = (flags_of(frame) & F_ASK_ALL_LAMPS)
                    ? 1.0f
                    : max3(mirror_weight.x, mirror_weight.y, mirror_weight.z),
                      sample_weight = 1.0f;
                if (surface.roughness < frame.roughest_mirror && most_mirrored < 0.08f && most_mirrored > 0.004f &&
                    sample_count >= 8u && (!four_samples || is_single))
                    sample_weight = (sample_index & 1u) ? 0.0f : 2.0f;
                if (sample_weight == 0.0f)
                    light_around = float3(0.0f);
                else if (surface.roughness < frame.roughest_mirror && !(flags_of(frame) & F_NO_REFLECTIONS) &&
                         most_mirrored > 0.004f) {
                    mirror_weight *= share_of_turned_metal(surface, direction);
                    // The faces of a window's panes mirror the same view: one ray for those a glass thickness apart,
                    // when it looks far (a gasket near by needs its own).
                    bool is_pane = surface.lobe == LOBE_GLOSSY && (flags_of(frame) & F_SHADE_ONCE);
                    if (is_pane && pane_roughness == surface.roughness && dot(pane_normal, surface.normal) > 0.99999f &&
                        length(surface.place - pane_place) < min(0.012f, 0.001f * pane_distance))
                        light_around = pane_light;
                    else {
                        float alpha = max(surface.roughness * surface.roughness, 1e-4f);
                        float random_1 = sample.pixel_offset_lamp_and_lobe_numbers.w,
                            random_2 = sample.sun_direction_and_lobe_number.w;
                        float tilt_angle = atan(alpha * sqrt(random_1 / max(1.0f - random_1, 1e-6f))),
                              turn_angle = 2.0f * PI * random_2;
                        float3 half_way = direction_around(
                            mirror_normal, float3(
                                sin(tilt_angle) * cos(turn_angle), sin(tilt_angle) * sin(turn_angle), cos(tilt_angle)
                            )
                        );
                        float3 mirrored_direction = reflect(direction, half_way);
                        if (dot(mirrored_direction, surface.face_normal) <= 0.0f)
                            mirrored_direction = reflect(direction, mirror_normal);
                        light_around = shade_simple(
                            structure, scene, sky, sky_for_light, surface.place + surface.face_normal * ray_start_lift,
                            mirrored_direction, way_length, to_sun, sample.lamp_place_and_shutter_time.xy,
                            sample.eye.xyz, 0.5f * alpha,
                            &pane_distance
                        );
                        if (is_pane) {
                            pane_normal = surface.normal;
                            pane_place = surface.place;
                            pane_roughness = surface.roughness;
                            pane_light = light_around;
                        }
                    }
                } else {
                    light_around = arriving_light / PI;
                    mirror_weight =
                        body_weight * opaque_share * mirrored_share_of_rough(
                            scene, surface, direction, f0, mirrored_reflectance
                        );
#ifdef ZN_MIRRORS_SHOW_LAMPS
                    light += body_weight * opaque_share * bounce_gain * sample_weight *
                        shine_of_lamps(
                                 structure, scene, surface, to_eye, ray_start_lift,
                                 camera_samples[shadow_sample].lamp_place_and_shutter_time.xy,
                                 f0, f90
                        );
#endif
                }
                light += mirror_weight * light_around * sample_weight;
            }
            float3 passed_on = weight * see_through_color;
            bool goes_through = max3(see_through_color.x, see_through_color.y, see_through_color.z) > 0.0f;
#ifdef ZN_SOLID_GLASS
            if (surface.is_solid_glass) {
                BentRays bent_rays = bend_ray(
                    surface, hit.is_front, direction, numbers_of_sample(sample_index, sample_count), cone_spread > 0.0f,
                    pixel
                );
                float3 bent_weight = body_weight * surface.transmission,
                       mirrored_weight = bent_weight * bent_rays.mirrored_share;
                if (max3(bent_rays.bent_share.x, bent_rays.bent_share.y, bent_rays.bent_share.z) > 0.0f ||
                    max3(see_through_color.x, see_through_color.y, see_through_color.z) > 0.0f) {
                    if (max3(mirrored_weight.x, mirrored_weight.y, mirrored_weight.z) > 1e-3f)
                        light += mirrored_weight *
                            shade_simple(
                                     structure, scene, sky, sky_for_light,
                                     surface.place + surface.face_normal * ray_start_lift,
                                     bent_rays.mirrored_direction, way_length, to_sun,
                                     sample.lamp_place_and_shutter_time.xy,
                                     sample.eye.xyz,
                                     cone_spread + bent_rays.half_width, nullptr, nullptr, true
                            );
                    bent_weight *= bent_rays.bent_share;
                    origin = surface.place - surface.face_normal * ray_start_lift;
                    // (a half clear one: some samples go straight on)
                    if (max3(see_through_color.x, see_through_color.y, see_through_color.z) > 0.0f) {
                        float bent_part = max3(bent_weight.x, bent_weight.y, bent_weight.z),
                              straight_part = max3(passed_on.x, passed_on.y, passed_on.z);
                        bent_part /= max(bent_part + straight_part, 1e-6f);
                        if (fract(float(sample_index) * 0.61803399f + 0.31f) < bent_part) {
                            direction = bent_rays.bent_direction;
                            passed_on = bent_weight / bent_part;
                        } else
                            passed_on /= 1.0f - bent_part;
                    } else {
                        direction = bent_rays.bent_direction;
                        passed_on = bent_weight;
                    }
                } else {
                    direction = bent_rays.mirrored_direction;
                    passed_on = mirrored_weight;
                    origin = surface.place + surface.face_normal * ray_start_lift;
                }
                if (max3(passed_on.x, passed_on.y, passed_on.z) < 1e-3f) break;
                // (shut in: what light there is round it)
                if (depth == 15) {
                    light += passed_on * arriving_light / PI;
                    break;
                }
                cone_spread += bent_rays.half_width;
                is_bent = true;
                weight = passed_on;
                nearest = 0.0f;
                way_before = way_length;
                continue;
            }
#endif
            if (surface.transmission > 0.0f) {
                float mirrored_part = fresnel_dielectric(cos_view, surface.ior);
                float3 mirrored_direction = reflect(direction, mirror_normal);
                if (dot(mirrored_direction, surface.face_normal) <= 0.0f)
                    mirrored_direction = reflect(direction, surface.face_normal);
                light += body_weight * surface.transmission * mirrored_part *
                    shade_simple(
                             structure, scene, sky, sky_for_light, surface.place + surface.face_normal * ray_start_lift,
                             mirrored_direction, way_length, to_sun, sample.lamp_place_and_shutter_time.xy,
                             sample.eye.xyz, 0.0f
                    );
                passed_on += body_weight * surface.transmission * (1.0f - mirrored_part) * surface.base_color;
                goes_through = true;
            }
            if (!goes_through || max3(passed_on.x, passed_on.y, passed_on.z) < 1e-3f) break;
            weight = passed_on;
            // thin layers: go on straight behind this one
            origin = surface.place - surface.face_normal * ray_start_lift;
            nearest = 0.0f;
            way_before = way_length;
        }
        if ((flags_of(frame) & F_HAZE) && first_distance > 0.0f && first_has_haze) {
            float haze_share = (1.0f - exp(-first_distance / frame.haze_distance)) * frame.haze_color.w;
            light = mix(light, frame.haze_color.rgb, haze_share);
            if (sun_count > sun_count_before) sunlights[sun_count_before] *= 1.0f - haze_share;
#ifdef ZN_SOFT_LAMP_COUNT
            if (MOST_SAMPLES == 16 && soft_surface[sample_index & 15u] != 9u)
                for (uint soft_lamp = 0; soft_lamp < SOFT_LAMP_COUNT; ++soft_lamp)
                    soft_lights[(sample_index & 15u) * SOFT_LAMP_COUNT + soft_lamp] =
                        half3(
                            soft_lights[(sample_index & 15u) * SOFT_LAMP_COUNT + soft_lamp]
                        ) * half(1.0f - haze_share);
#endif
        }
        if (!all(isfinite(light))) light = float3(0.0f);
        sum += light;
        if (four_samples) {
            if (run_index == 0u)
                four_samples->surface_hash = surfaces_hash;
            else if (four_samples->surface_hash != surfaces_hash)
                four_samples->is_even = false;
            four_samples->lowest = min(four_samples->lowest, light);
            four_samples->highest = max(four_samples->highest, light);
        }
        if (is_single) {
            four_samples->has_sun = sun_count > 0u;
            four_samples->sum = sum;
            if (sun_count > 0u) {
                four_samples->sun_light = sunlights[0];
                four_samples->sun_start = sun_starts[0];
                four_samples->normal = sun_normals[0];
                four_samples->instance_index = sun_objects[0];
            }
            return;
        }
        if (sun_count > 0 && ((run_index & 15u) == 15u || run_index + 1 == run_count)) {
            float3 lowest_sun_passed = float3(1e9f), highest_passed = float3(-1e9f);
            for (uint sun_hit = 0; sun_hit < sun_count; ++sun_hit) {
                sun_rim_passed[sun_hit] = transmittance(
                    structure, scene, sun_starts[sun_hit],
                    camera_samples[four_samples
                        ? 4u * sun_hit + (pixel.x & 1u) + 2u * (pixel.y & 1u) : sun_samples[sun_hit]]
                        .rim_direction.xyz,
                    INFINITY, MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                );
                lowest_sun_passed = min(lowest_sun_passed, sun_rim_passed[sun_hit]);
                highest_passed = max(highest_passed, sun_rim_passed[sun_hit]);
            }
            bool is_partly_lit = any(highest_passed - lowest_sun_passed > 0.02f) || (flags_of(frame) & F_ALL_SUNS);
            if (four_samples) {
                if (is_partly_lit) four_samples->is_even = false;
                is_partly_lit = false;
            }
            for (uint sun_hit = 0; sun_hit < sun_count; ++sun_hit) {
                float3 sun_passed = sun_rim_passed[sun_hit];
                if (is_partly_lit) {
                    sun_passed = float3(0.0f);
                    for (uint part_index = 0; part_index < 4; ++part_index)
                        sun_passed += transmittance(
                            structure, scene, sun_starts[sun_hit],
                            camera_samples[sun_samples[sun_hit]].penumbra_directions[part_index].xyz, INFINITY,
                            MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                        );
                    sun_passed *= 0.25f;
                }
                float3 sunlight = sunlights[sun_hit] * sun_passed;
                if (all(isfinite(sunlight))) {
                    sum += sunlight;
                }
            }
            sun_count = 0;
        }
#ifdef ZN_SOFT_LAMP_COUNT
        // A lamp that some samples of a surface see and others do not: four more rays from each of them instead of the
        // one.
        if (MOST_SAMPLES == 16 && ((run_index & 15u) == 15u || run_index + 1 == run_count)) {
            uint slot_count = (run_index & 15u) + 1u, first_sample = run_index + 1u - slot_count;
            for (uint lamp_index = 0; lamp_index < min(frame.lamp_count, SOFT_LAMP_COUNT); ++lamp_index) {
                float lowest_passed[4] = {9.0f, 9.0f, 9.0f, 9.0f}, highest_passed[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
                for (uint slot_index = 0; slot_index < slot_count; ++slot_index)
                    if (soft_surface[slot_index] < 4 && soft_passed[slot_index * SOFT_LAMP_COUNT + lamp_index]) {
                        float green_passed =
                            unpack_unorm4x8_to_float(soft_passed[slot_index * SOFT_LAMP_COUNT + lamp_index]).y;
                        lowest_passed[soft_surface[slot_index]] = min(
                            lowest_passed[soft_surface[slot_index]], green_passed
                        );
                        highest_passed[soft_surface[slot_index]] = max(
                            highest_passed[soft_surface[slot_index]], green_passed
                        );
                    }
                for (uint slot_index = 0; slot_index < slot_count; ++slot_index) {
                    if (soft_surface[slot_index] > 3 || !soft_passed[slot_index * SOFT_LAMP_COUNT + lamp_index] ||
                        highest_passed[soft_surface[slot_index]] - lowest_passed[soft_surface[slot_index]] < 0.02f)
                        continue;
                    float3 soft_light_correction = float3(
                        half3(soft_lights[slot_index * SOFT_LAMP_COUNT + lamp_index])
                    ) *
                        (light_of_soft_lamp(
                             first_sample + slot_index, float3(soft_starts[slot_index]), lamps[lamp_index], structure,
                             scene
                         ) -
                         unpack_unorm4x8_to_float(soft_passed[slot_index * SOFT_LAMP_COUNT + lamp_index]).rgb);
                    if (all(isfinite(soft_light_correction))) sum += soft_light_correction;
                }
            }
            for (uint slot_index = 0; slot_index < 16u; ++slot_index)
                soft_surface[slot_index] = 9;
        }
#endif
    }
    if (four_samples) {
        four_samples->sum = sum / 4.0f;
        return;
    }
    sum /= float(frame.sample_count);
    if ((flags_of(frame) & F_EXR) && !(flags_of(frame) & F_SHOW_IDS)) linear_picture[pixel_index] = float4(sum, 1.0f);
    picture[pixel_index] = uchar4(uchar3(rint(view_transform(frame, color_table, sum) * 255.0f)), 255);
}
