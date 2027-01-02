// Edge pixels: several surfaces in one pixel. `lean_plan` groups the pixel's 16 samples in the raster by surface and
// picks one to four of each group, `lean_shade1` shades those, `lean_shade2` the ones that a second look asks for. In:
// the list of such pixels. Out: a colour for each sample shaded; its shadow and mirror rays go to the lists of file 21.

#if ZN_PART != 2
// Shade each different surface of a pixel, not each sample (--lean), for the pixels that `render_list` shades 16 times.
// The raster's 16 samples say which surfaces a pixel shows and how much of each. `lean_plan` picks one to four samples
// a surface, `lean_shade1` shades those (one thread each), `lean_look` weighs each surface's mean with its share of the
// 16. Where a surface's samples differ by so much that it would show, it gets more of them, or all: `lean_shade2`, then
// `lean_join`. A pane is one surface; what differs behind it decides in the same way, and the four samples that
// `quick_layers` has taken count.
// The bits of `lean_bits_of` (--debug lean-N leaves one out): 1 a lamp's wide half shadow from the 3 x 3 pixels' own
// rays, 2 these kernels instead of `render_list`, 4 the light behind a pane apart from its shadows, 8 `quick_shade`'s
// rays kept for the lamps' and the sun's half shadow, 16 mirror rays pass panes without stopping, 32 one ray a lamp
// first (`lean_first_rays`).
// The plan of a pixel. `leading_samples`: each sample's first one of the same surface (4 bits each).
// `sample_bits_of_both_rounds`: those of the first round, << 16 of the second. `kind_bits`: bit 1 behind a pane with
// four samples known, 2 a pattern on one face, 4 its share of the sun is known too, 8 a hard line of the pattern close
// by. There is room for every pixel of the picture: the list's order is the threads', so with less room other pixels
// would be left out in every run.
struct PixelPlan {
    uint2 leading_samples;
    uint sample_bits_of_both_rounds, kind_bits;
};

// What the pixel's even neighbours know of the lamps, for a face that at least two of them show. (The sun is always
// asked: a contact shadow beside a post.)
void lamps_known_around(
    uint2 pixel, constant FrameRecord& frame, uint object_index, uint face_id, device const uint4* pixel_states,
    device const uint* first_objects, thread uint& known_lit_lamp_bits, thread uint& known_dark_lamp_bits
) {
    uint neighbour_count = 0u;
    known_lit_lamp_bits = 0xffffffffu;
    known_dark_lamp_bits = 0xffffffffu;
    for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x) {
            uint other_pixel_index = uint(y) * frame.width + uint(x);
            uint4 other_state = pixel_states[other_pixel_index];
            if (!(other_state.x & PIXEL_SHADED) || (other_state.x & (PIXEL_LAYERED | PIXEL_SKY)) ||
                first_objects[other_pixel_index] != object_index || (other_state.x >> 16) != (face_id >> 16))
                continue;
            neighbour_count++;
            known_lit_lamp_bits &= other_state.y & ~other_state.z & ~other_state.w;
            known_dark_lamp_bits &= ~other_state.y & ~other_state.w;
        }
    if (neighbour_count < 2u) {
        known_lit_lamp_bits = 0u;
        known_dark_lamp_bits = 0u;
    }
}

// One sample, all of it. WRITES_DOWN: its shadow rays and mirror images are left for later, in `later`.
template <bool WRITES_DOWN>
float3 lean_sample(
    uint2 pixel, uint sample_index, uint shadow_sample, thread uint& surfaces_hash, thread float3* kept_apart,
    thread float4* pane_mirrors, instance_acceleration_structure structure, thread const Scene& scene,
    constant FrameRecord& frame, constant CameraSample* camera_samples, device const LampRecord* lamps,
    texture2d<float> sky,
    texture2d<float> sky_for_light, texture2d_array<uint> raster, device const uint4* pixel_states,
    device const uint* first_objects, thread LaterLists& lists_for_later, float known_sun_share
) {
    // (the part of the sun and the lamps that it looks at)
    constant CameraSample& sample = camera_samples[sample_index];
    constant CameraSample& shadow_source = camera_samples[shadow_sample];
    surfaces_hash = 1u;
    float3 direction = camera_ray(frame, sample, pixel), origin = sample.eye.xyz,
           to_sun = shadow_source.sun_direction_and_lobe_number.xyz, light = 0.0f, weight = 1.0f;
    float way_before = 0.0f, first_distance = -1.0f;
    bool first_has_haze = false;
    uint entered_pane = 0xffffffffu;
#ifdef ZN_SOLID_GLASS
    // (as in `shade_full`)
    bool is_bent = false;
    float cone_spread = 0.0f;
#endif
    float3 pane_normal = 0.0f, pane_place = 0.0f, pane_light = 0.0f;
    float pane_roughness = -1.0f, pane_distance = 0.0f;
    // (what the haze leaves; the latest mirror image left for later)
    float left_by_haze = 1.0f;
    uint last_mirror = 0xffffffffu, last_face = 0u;
    // (its mirror image is known: `look_at_surfaces` adds it)
    const uint mirror_is_known = PIXEL_SHADED | PIXEL_KEEPS_MIRROR;
    bool has_known_mirror = HAS_ROUGH_MIRRORS && first_objects &&
        (pixel_states[pixel.y * frame.width + pixel.x].x & (mirror_is_known | PIXEL_LAYERED | PIXEL_ASKS_RAYS)) ==
            mirror_is_known;
    Hit hit = hit_from_raster(scene, raster.read(pixel, sample_index).xy, origin, direction);
    // (The next hit is looked for at the loop's end. With `depth == 0 ? the raster's : the ray's` at its start the
    // compiler lost the raster's object number in some scenes' kernels.)
    for (int depth = 0; depth < 16; ++depth,
             hit = trace_closest(
                 structure, scene, origin, direction, 0.0f, INFINITY, MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR, 0.0f
             )) {
        surfaces_hash = surfaces_hash * 2654435761u +
            (hit.found ? hit.instance_index + 2u : 1u) * (hit.is_front ? 1u : 3u);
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
        float way_length = way_before + hit.distance;
#ifdef ZN_SOLID_GLASS
        way_length += hit.distance * cone_spread / frame.pixel_angle;
#endif
        Surface surface =
            surface_at(
                scene, hit, direction, way_length, RayView{way_length * frame.pixel_angle, float4(sample.eye.xyz, 1.0f)}
            );
#ifdef ZN_SOLID_GLASS
        if (surface.is_solid_glass) weight *= light_after_way(surface, hit.is_front, hit.distance);
        if (is_bent) kept_apart = nullptr; // (its neighbours look somewhere else: they know nothing of its shadows)
#endif
        if (first_distance < 0.0f) {
            first_distance = way_length;
            first_has_haze = surface.gets_haze;
            if (WRITES_DOWN && (flags_of(frame) & F_HAZE) && surface.gets_haze)
                left_by_haze = 1.0f - (1.0f - exp(-way_length / frame.haze_distance)) * frame.haze_color.w;
        }
        float coverage = hit.coverage;
        float3 to_eye = -direction, mirror_normal = normal_for_mirror(surface.normal, surface.face_normal, direction);
        float cos_view = max(dot(mirror_normal, to_eye), 1e-4f);
        float3 see_through_color = surface.is_from_graph ? surface.behind : float3(1.0f - coverage);
        if (surface.is_from_graph) coverage = 1.0f;
        if (surface.lobe == LOBE_GLOSSY) { // (as in `shade_full`: the light mirrored between a pane's two faces)
            if (!hit.is_front && entered_pane == hit.instance_index) {
                float mirrored_inside_share = max3(surface.base_color.x, surface.base_color.y, surface.base_color.z),
                      more_bounces = 1.0f / max(1.0f - mirrored_inside_share * mirrored_inside_share, 0.05f);
                see_through_color *= more_bounces;
                surface.base_color *= see_through_color;
                entered_pane = 0xffffffffu;
            } else
                entered_pane = hit.is_front ? hit.instance_index : 0xffffffffu;
        }
        float3 layer_weight = weight * coverage;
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
        float opaque_share = 1.0f - surface.transmission, ray_start_lift = 1e-4f + 2e-6f * length(surface.place),
              highlight_roughness = max(surface.roughness, 0.08f);
        float3 matt_color = surface.base_color * (1.0f - surface.metallic) * opaque_share * left_for_matt,
               body_weight = layer_weight * surface.surface_weight;
        light += layer_weight * surface.emission;
        uint asked_lamp_bits = 0u;
        float3 asked_sunlight = 0.0f;
        uint known_lit_lamp_bits = 0u, known_dark_lamp_bits = 0u;
        if (depth == 0 && first_objects)
            lamps_known_around(
                pixel, frame, hit.instance_index, id_of_face(surface.face_normal), pixel_states, first_objects,
                known_lit_lamp_bits,
                known_dark_lamp_bits
            );
        float cos_sun = dot(surface.normal, to_sun);
        bool is_solid = max3(
            see_through_color.x, see_through_color.y, see_through_color.z
        ) <= 0.0f && surface.transmission <= 0.0f;
#ifdef ZN_SOLID_GLASS
        if (surface.is_solid_glass && !hit.is_front) cos_sun = -1.0f;
#endif
        if ((flags_of(frame) & F_SUN) && cos_sun > 0.0f && dot(surface.face_normal, to_sun) > 0.0f) {
            float3 sunlight = body_weight * frame.sun_irradiance.rgb * cos_sun *
                (matt_color / PI +
                 opaque_share * bounce_gain * ggx_highlight(
                     surface.normal, to_eye, to_sun, highlight_roughness, f0, f90
                 ) +
                 (surface.transmission > 0.0f ? surface.transmission *
                          ggx_highlight(surface.normal, to_eye, to_sun, highlight_roughness, float3(f0_matt))
                                              : float3(0.0f)));
            if (max3(sunlight.x, sunlight.y, sunlight.z) > 1e-4f && all(isfinite(sunlight))) {
                // (what of the sun is seen from here, by the pixels round it)
                if (known_sun_share >= 0.0f && (depth == 0 || is_solid)) {
                    light += sunlight * known_sun_share;
                    if (is_solid) known_sun_share = -1.0f;
                } else if (WRITES_DOWN) {
                    asked_lamp_bits = 1u << 31;
                    asked_sunlight = sunlight * left_by_haze;
                }
                // (kept apart: `sun_of_layer`)
                else if (kept_apart && depth > 0 && is_solid) {
                    kept_apart[0] = sunlight;
                    kept_apart[1] = transmittance(
                        structure, scene, surface.place + surface.face_normal * ray_start_lift,
                        shadow_source.wide_penumbra_directions[sun_part_of_block(pixel)].xyz, INFINITY,
                        MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                    );
                } else
                    light += sunlight *
                        transmittance(
                                 structure, scene, surface.place + surface.face_normal * ray_start_lift, to_sun,
                                 INFINITY,
                                 MASK_SHADOW_OPAQUE, MASK_SHADOW_CLEAR
                        );
            }
        }
        Hit lit_hit = face_with_light(structure, scene, hit, direction);
        float3 arriving_light = stored_light_at(
            scene, lit_hit.instance_index, lit_hit.triangle_index, lit_hit.bary, lit_hit.is_front
        ) *
            share_of_stored_light(surface.normal, surface.face_normal),
               lamps_light = 0.0f, most_shown = body_weight * max(matt_color, mirrored_reflectance);
        if (frame.lamp_count > 0u && max3(most_shown.x, most_shown.y, most_shown.z) > 0.003f) {
            bool is_matt = max3(matt_color.x, matt_color.y, matt_color.z) > 0.0f;
            uint said_blocked_lamp_bits = blocked_lamp_bits_at(scene, lit_hit);
            float stored_level = max3(arriving_light.x, arriving_light.y, arriving_light.z), faint_sum = 0.0f;
            // (at the first surface a lamp that the stored light calls blocked is asked all the same, unless the
            // neighbours say so too)
            if (depth == 0) said_blocked_lamp_bits &= known_dark_lamp_bits;
            if (WRITES_DOWN) {
                if (is_matt) asked_lamp_bits |= ((1u << frame.lamp_count) -
                    1u) & ~known_dark_lamp_bits & ~(said_blocked_lamp_bits & 0xffffu);
            } else
                for (uint lamp_index = 0; lamp_index < frame.lamp_count; ++lamp_index) {
                    LampRecord lamp = lamps[lamp_index];
                    bool is_known_lit = (known_lit_lamp_bits >> lamp_index) & 1u;
                    if (lamp.slot_area_and_cutoff.z > 0.5f || (kind_of_lamp(lamp) < 1.5f && !is_matt) ||
                        ((known_dark_lamp_bits >> lamp_index) & 1u) ||
                        (lamp_index < 16u && ((said_blocked_lamp_bits >> lamp_index) & 1u)))
                        continue;
                    float3 to_lamp, visibility;
                    float has_highlight;
                    // (a lamp under 1/500 of what is there needs no ray; all such together at most 1/100: half of it)
                    if ((lean_bits_of(frame) & 32u) && !is_known_lit) {
                        float3 lamp_light_unshadowed = light_of_lamp(
                            structure, scene, lamp, surface.place, surface.normal, surface.face_normal, ray_start_lift,
                            shadow_source.lamp_place_and_shutter_time.xy, to_lamp, has_highlight, float3(1.0f),
                            visibility, stored_level
                        );
                        float light_level = max3(
                            lamp_light_unshadowed.x, lamp_light_unshadowed.y, lamp_light_unshadowed.z
                        );
                        if (light_level <= 0.0f) continue;
                        if (has_highlight == 0.0f && light_level < 0.002f * stored_level &&
                            faint_sum + light_level < 0.01f * stored_level) {
                            faint_sum += light_level;
                            lamps_light += 0.5f * lamp_light_unshadowed;
                            continue;
                        }
                    }
                    float3 lamp_light = light_of_lamp(
                        structure, scene, lamp, surface.place, surface.normal, surface.face_normal, ray_start_lift,
                        shadow_source.lamp_place_and_shutter_time.xy, to_lamp, has_highlight,
                        float3(is_known_lit ? 1.0f : -1.0f),
                        visibility
                    );
                    // (the lamps too: without and with their shadows)
                    if (kept_apart && depth > 0 && is_solid && visibility.x >= 0.0f && has_highlight == 0.0f) {
                        float3 unshadowed_light =
                            light_of_lamp(
                                structure, scene, lamp, surface.place, surface.normal, surface.face_normal,
                                ray_start_lift,
                                shadow_source.lamp_place_and_shutter_time.xy, to_lamp, has_highlight, float3(1.0f),
                                visibility
                            ) *
                            body_weight * matt_color / PI;
                        kept_apart[2] += unshadowed_light;
                        kept_apart[3] += lamp_light * body_weight * matt_color / PI;
                        has_highlight = 0.0f;
                        continue;
                    }
                    lamps_light += lamp_light;
                    if (has_highlight > 0.0f && opaque_share > 0.0f &&
                        max3(lamp_light.x, lamp_light.y, lamp_light.z) > 0.0f)
                        light += body_weight * opaque_share * bounce_gain * lamp_light *
                            ggx_highlight(surface.normal, to_eye, to_lamp, highlight_roughness, f0, f90);
                }
        }
        light += body_weight * matt_color * (arriving_light + lamps_light) / PI;
        if (WRITES_DOWN && asked_lamp_bits) {
            uint ray_entry = take_later(lists_for_later, LIST_SURFACES);
            if (ray_entry != 0xffffffffu) {
                device LaterSurface& later_surface = lists_for_later.surfaces[ray_entry];
                later_surface.place = surface.place;
                later_surface.asked_lamps = asked_lamp_bits;
                later_surface.normal = surface.normal;
                later_surface.seen_lamps = known_lit_lamp_bits;
                later_surface.face_normal = surface.face_normal;
                later_surface.other_light = max3(arriving_light.x, arriving_light.y, arriving_light.z);
                later_surface.matt_weight = body_weight * matt_color / PI * left_by_haze;
                later_surface.next = lists_for_later.last.x;
                later_surface.sunlight = asked_sunlight;
                later_surface.owner = PACKED_OWNER(
                    lists_for_later.sum_index, kept_apart && is_solid ? 1u : 0u, shadow_sample
                ) |
                    (depth == 0 ? 8u : 0u) | sun_part_of_block(pixel) << 8;
                lists_for_later.last.x = ray_entry;
            }
        }
        if (opaque_share > 0.0f && surface.lobe != LOBE_DIFFUSE) {
            float3 mirror_weight = body_weight * opaque_share * mirrored_reflectance *
                share_outside_face(mirror_normal, surface.normal, surface.face_normal),
                   light_around = arriving_light / PI;
            if (surface.roughness < frame.roughest_mirror && !(flags_of(frame) & F_NO_REFLECTIONS) &&
                max3(mirror_weight.x, mirror_weight.y, mirror_weight.z) > 0.004f) {
                mirror_weight *= share_of_turned_metal(surface, direction);
                // (a plain pane seen straight on mirrors 0.04 a face; with a limit of 0.06 the edges in slanted panes
                // grew harder)
                bool is_pane = surface.lobe == LOBE_GLOSSY,
                     is_weak =
                         pane_mirrors && depth < 6 && max3(mirror_weight.x, mirror_weight.y, mirror_weight.z) < 0.045f;
                if (has_known_mirror && depth == 0)
                    light_around = 0.0f;
                else if (is_weak && pane_mirrors[0].w > 0.5f &&
                    pane_mirrors[1 + depth].w == float(hit.instance_index)) {
                    light_around = pane_mirrors[1 + depth].rgb;
                    if (WRITES_DOWN) {
                        last_mirror = uint(light_around.x) + (uint(light_around.y) << 16);
                        last_face = uint(light_around.z);
                        pane_roughness = -1.0f;
                        use_mirror(lists_for_later, last_mirror, last_face, mirror_weight * left_by_haze);
                        light_around = 0.0f;
                    }
                } else if (!WRITES_DOWN && is_pane && pane_roughness == surface.roughness &&
                           dot(pane_normal, surface.normal) > 0.99999f &&
                           length(surface.place - pane_place) < min(0.012f, 0.001f * pane_distance))
                    light_around = pane_light;
                else {
                    float alpha = max(
                        surface.roughness * surface.roughness, 1e-4f
                    ), random_1 = sample.pixel_offset_lamp_and_lobe_numbers.w,
                          random_2 = sample.sun_direction_and_lobe_number.w;
                    float tilt_angle = atan(alpha * sqrt(random_1 / max(1.0f - random_1, 1e-6f))),
                          turn_angle = 2.0f * PI * random_2;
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
                    if (WRITES_DOWN) {
                        // (a pane's second face, a few millimetres on, takes over the first one's image if that lies
                        // far enough away: `late_mirror` knows)
                        last_face = is_pane && last_face == 0u && last_mirror != 0xffffffffu &&
                                pane_roughness == surface.roughness && dot(pane_normal, surface.normal) > 0.99999f &&
                                length(surface.place - pane_place) < 0.012f
                            ? 1u
                            : 0u;
                        if (last_face) {
                            lists_for_later.mirrors[last_mirror].to_second_face = half3(
                                surface.place + surface.face_normal * ray_start_lift - float3(
                                    lists_for_later.mirrors[last_mirror].origin
                                )
                            );
                            lists_for_later.mirrors[last_mirror].sample_and_faces = ushort(sample_index | 0x100u);
                        } else {
                            last_mirror = take_later(lists_for_later, LIST_MIRRORS);
                            pane_normal = surface.normal;
                            pane_place = surface.place;
                            pane_roughness = is_pane ? surface.roughness : -1.0f;
                            if (last_mirror != 0xffffffffu) {
                                device LaterMirror& later_mirror = lists_for_later.mirrors[last_mirror];
                                later_mirror.origin = surface.place + surface.face_normal * ray_start_lift;
                                later_mirror.sample_and_faces = ushort(sample_index);
                                later_mirror.direction = mirrored_direction;
                                later_mirror.way_before = way_length;
                                later_mirror.spread = 0.5f * alpha;
                            }
                        }
                        use_mirror(lists_for_later, last_mirror, last_face, mirror_weight * left_by_haze);
                        light_around = 0.0f;
                    } else
                        light_around = shade_simple(
                            structure, scene, sky, sky_for_light, surface.place + surface.face_normal * ray_start_lift,
                            mirrored_direction, way_length, sample.sun_direction_and_lobe_number.xyz,
                            sample.lamp_place_and_shutter_time.xy,
                            sample.eye.xyz,
                            0.5f * alpha, &pane_distance
                        );
                    if (is_pane && !WRITES_DOWN) {
                        pane_normal = surface.normal;
                        pane_place = surface.place;
                        pane_roughness = surface.roughness;
                        pane_light = light_around;
                    }
                }
                if (is_weak)
                    pane_mirrors[1 + depth] = float4(
                        WRITES_DOWN ? float3(float(last_mirror & 0xffffu), float(last_mirror >> 16), float(last_face))
                                    : light_around,
                        float(hit.instance_index)
                    );
            } else {
                mirror_weight = body_weight * opaque_share * mirrored_share_of_rough(
                    scene, surface, direction, f0, mirrored_reflectance
                );
#ifdef ZN_MIRRORS_SHOW_LAMPS
                if (!(has_known_mirror && depth == 0))
                    light += body_weight * opaque_share * bounce_gain *
                        shine_of_lamps(
                            structure, scene, surface, to_eye, ray_start_lift,
                            shadow_source.lamp_place_and_shutter_time.xy, f0, f90
                        );
#endif
            }
            light += mirror_weight * light_around;
        }
        float3 passed_on = weight * see_through_color;
        bool goes_through = max3(see_through_color.x, see_through_color.y, see_through_color.z) > 0.0f;
#ifdef ZN_SOLID_GLASS
        if (surface.is_solid_glass) {
            BentRays bent_rays = bend_ray(
                surface, hit.is_front, direction, numbers_of_sample(
                    sample_index, frame.sample_count
                ), cone_spread > 0.0f,
                pixel
            );
            float3 bent_weight = body_weight * surface.transmission,
                   mirrored_weight = bent_weight * bent_rays.mirrored_share;
            if (max3(bent_rays.bent_share.x, bent_rays.bent_share.y, bent_rays.bent_share.z) > 0.0f ||
                max3(see_through_color.x, see_through_color.y, see_through_color.z) > 0.0f) {
                if (max3(mirrored_weight.x, mirrored_weight.y, mirrored_weight.z) > 1e-3f) {
                    if (WRITES_DOWN) {
                        uint ray_entry = take_later(lists_for_later, LIST_MIRRORS);
                        if (ray_entry != 0xffffffffu) {
                            device LaterMirror& later_mirror = lists_for_later.mirrors[ray_entry];
                            later_mirror.origin = surface.place + surface.face_normal * ray_start_lift;
                            later_mirror.sample_and_faces = ushort(sample_index | SEES_LAMPS_FROM_GLASS);
                            later_mirror.direction = bent_rays.mirrored_direction;
                            later_mirror.way_before = way_length;
                            later_mirror.spread = cone_spread + bent_rays.half_width;
                        }
                        use_mirror(lists_for_later, ray_entry, 0u, mirrored_weight * left_by_haze);
                    } else
                        light += mirrored_weight *
                            shade_simple(
                                     structure, scene, sky, sky_for_light,
                                     surface.place + surface.face_normal * ray_start_lift,
                                     bent_rays.mirrored_direction, way_length, sample.sun_direction_and_lobe_number.xyz,
                                     sample.lamp_place_and_shutter_time.xy,
                                     sample.eye.xyz, cone_spread + bent_rays.half_width, nullptr, nullptr, true
                            );
                }
                bent_weight *= bent_rays.bent_share;
                origin = surface.place - surface.face_normal * ray_start_lift;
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
            if (depth == 15) {
                light += passed_on * arriving_light / PI;
                break;
            }
            cone_spread += bent_rays.half_width;
            is_bent = true;
            weight = passed_on;
            way_before = way_length;
            last_mirror = 0xffffffffu;
            pane_roughness = -1.0f;
            continue;
        }
#endif
        if (surface.transmission > 0.0f) {
            float mirrored_part = fresnel_dielectric(cos_view, surface.ior);
            float3 mirrored_direction = reflect(direction, mirror_normal);
            if (dot(mirrored_direction, surface.face_normal) <= 0.0f)
                mirrored_direction = reflect(direction, surface.face_normal);
            if (WRITES_DOWN) {
                uint ray_entry = take_later(lists_for_later, LIST_MIRRORS);
                if (ray_entry != 0xffffffffu) {
                    device LaterMirror& later_mirror = lists_for_later.mirrors[ray_entry];
                    later_mirror.origin = surface.place + surface.face_normal * ray_start_lift;
                    later_mirror.sample_and_faces = ushort(sample_index);
                    later_mirror.direction = mirrored_direction;
                    later_mirror.way_before = way_length;
                    later_mirror.spread = 0.0f;
                }
                use_mirror(
                    lists_for_later, ray_entry, 0u, body_weight * surface.transmission * mirrored_part * left_by_haze
                );
            } else
                light +=
                    body_weight * surface.transmission * mirrored_part *
                    shade_simple(
                        structure, scene, sky, sky_for_light, surface.place + surface.face_normal * ray_start_lift,
                        mirrored_direction, way_length, sample.sun_direction_and_lobe_number.xyz,
                        sample.lamp_place_and_shutter_time.xy, sample.eye.xyz,
                        0.0f
                    );
            passed_on += body_weight * surface.transmission * (1.0f - mirrored_part) * surface.base_color;
            goes_through = true;
        }
        if (!goes_through || max3(passed_on.x, passed_on.y, passed_on.z) < 1e-3f) break;
        weight = passed_on;
        origin = surface.place - surface.face_normal * ray_start_lift;
        way_before = way_length;
    }
    if ((flags_of(frame) & F_HAZE) && first_distance > 0.0f && first_has_haze) {
        float haze_share = (1.0f - exp(-first_distance / frame.haze_distance)) * frame.haze_color.w;
        light = mix(light, frame.haze_color.rgb, haze_share);
        if (kept_apart) {
            kept_apart[0] *= 1.0f - haze_share;
            kept_apart[2] *= 1.0f - haze_share;
            kept_apart[3] *= 1.0f - haze_share;
        }
    }
    return all(isfinite(light)) ? light : float3(0.0f);
}

// `count` evenly spread members of a set of samples; `turn_angle`: where to begin.
inline uint pick_samples(uint sample_set, uint count, uint pattern_turn) {
    uint set_size = popcount(sample_set), picked_bits = 0u;
    if (count >= set_size) return sample_set;
    for (uint picked_index = 0; picked_index < count; ++picked_index)
        picked_bits |= 1u << number_of_set_bit(
            sample_set, (picked_index * set_size + pattern_turn % set_size) / count % set_size
        );
    return picked_bits;
}

inline uint append_shade_entry(device atomic_uint* list_sizes, uint round) {
    uint entry_index = atomic_fetch_add_explicit(&list_sizes[round * 4u + 3u], 1u, memory_order_relaxed);
    if (entry_index % 32u == 0u) atomic_fetch_add_explicit(&list_sizes[round * 4u], 1u, memory_order_relaxed);
    return entry_index;
}

// Whether the pixels round this one agree on every lamp, seen or not. At the edge of a lamp's shadow the first four
// samples see other parts of it in each pixel of a 2 x 2 block (dots).
bool is_settled(uint2 pixel, constant FrameRecord& frame, device const uint4* pixel_states) {
    uint4 own_state = pixel_states[pixel.y * frame.width + pixel.x];
    uint known_here = own_state.y | own_state.z | own_state.w, unsettled_bits = own_state.w;
    for (int y = max(int(pixel.y) - 3, 0); y <= min(int(pixel.y) + 3, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - 3, 0); x <= min(int(pixel.x) + 3, int(frame.width) - 1); ++x) {
            uint4 other_state = pixel_states[uint(y) * frame.width + uint(x)];
            if ((other_state.x & (PIXEL_SHADED | PIXEL_LAYERED | PIXEL_SKY)) != PIXEL_SHADED ||
                (other_state.x >> 16) != (own_state.x >> 16))
                continue;
            unsettled_bits |= known_here & (other_state.y | other_state.z | other_state.w) & ((own_state.y ^ other_state.y) | (own_state.z ^ other_state.z) | other_state.w);
        }
    return unsettled_bits == 0u;
}

// A hard step in the surface's own colour in the 3 x 3 pixels (`rest.w` and `sunlight.w`: `quick_shade`'s mean of
// four). It is one face, one normal, one depth: only the colour tells.
bool has_color_line(
    uint2 pixel, constant FrameRecord& frame, device const QuickPixel* quick_pixels, device const uint4* pixel_states
) {
    uint face_id = pixel_states[pixel.y * frame.width + pixel.x].x >> 16;
    float2 lowest = 1e9f, highest = 0.0f;
    for (int y = max(int(pixel.y) - 1, 0); y <= min(int(pixel.y) + 1, int(frame.height) - 1); ++y)
        for (int x = max(int(pixel.x) - 1, 0); x <= min(int(pixel.x) + 1, int(frame.width) - 1); ++x) {
            uint other_pixel_index = uint(y) * frame.width + uint(x);
            if ((pixel_states[other_pixel_index].x & (PIXEL_SHADED | PIXEL_LAYERED | PIXEL_SKY)) != PIXEL_SHADED ||
                (pixel_states[other_pixel_index].x >> 16) != face_id)
                continue;
            float2 color = float2(quick_pixels[other_pixel_index].rest.w, quick_pixels[other_pixel_index].sunlight.w);
            lowest = min(lowest, color);
            highest = max(highest, color);
        }
    return any(highest - lowest > 0.35f * highest + 0.01f);
}

kernel void lean_plan(
    uint entry_index [[thread_position_in_grid]], device const packed_float3* positions [[buffer(1)]],
    device const packed_float3* normals [[buffer(2)]], device const float2* uvs [[buffer(3)]],
    device const uint* indices [[buffer(4)]], device const ushort* material_slots [[buffer(5)]],
    device const MeshRecord* meshes [[buffer(6)]], device const InstanceRecord* objects [[buffer(7)]],
    device const uint* material_indices [[buffer(8)]], device const MaterialRecord* materials [[buffer(9)]],
    device const TexArg* textures [[buffer(10)]], device const uint2* triangle_grids [[buffer(11)]],
    device const half4* stored_light [[buffer(12)]], constant FrameRecord& frame [[buffer(13)]],
    constant CameraSample* camera_samples [[buffer(14)]], device const QuickPixel* quick_pixels [[buffer(15)]],
    device const uint* first_geometry [[buffer(20)]], device const uint* object_of_geometry [[buffer(21)]],
    device const LampRecord* lamps [[buffer(22)]], device const float2* reflectance_table [[buffer(28)]],
    device const float* attribute_values [[buffer(23)]], device const uint2* attribute_table [[buffer(25)]],
    constant float4* graph_parameters [[buffer(30)]], device const half4* stored_sun [[buffer(26)]],
    texture2d<float> sky [[texture(0)]], texture2d<float> sky_for_light [[texture(1)]],
    texture3d<float> color_table [[texture(2)]], texture2d_array<uint> raster [[texture(3)]],
    device const uint4* pixel_states [[buffer(18)]], device const uint* list_sizes [[buffer(27)]],
    device uint2* pixel_lists [[buffer(19)]], device PixelPlan* plans [[buffer(17)]],
    device atomic_uint* shade_counts [[buffer(24)]], device uint* shade_entries [[buffer(29)]],
    constant QuickSamples& quick_samples [[buffer(0)]]
) {
    if (entry_index >= list_sizes[3]) return;
    uint pixel_index = pixel_lists[entry_index].x;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    MAKE_SCENE;
    PixelPlan pixel_plan;
    pixel_plan.leading_samples = 0u;
    pixel_plan.sample_bits_of_both_rounds = 0u;
    pixel_plan.kind_bits = 0u;
    uint first_four_bits = (1u << quick_samples.sample_indices[0]) | (1u << quick_samples.sample_indices[1]) |
        (1u << quick_samples.sample_indices[2]) | (1u << quick_samples.sample_indices[3]);
    uint surface_of[16];
    bool is_one_surface = true;
    for (uint sample_index = 0; sample_index < 16u; ++sample_index) {
        uint2 seen_id = raster.read(pixel, sample_index).xy;
        if (seen_id.x == 0xffffffffu)
            surface_of[sample_index] = seen_id.x;
        else {
            InstanceRecord object = objects[seen_id.x];
            float3 face_normal;
            hit_and_face_from_raster(
                scene, seen_id, camera_samples[sample_index].eye.xyz, camera_ray(
                    frame, camera_samples[sample_index], pixel
                ),
                face_normal
            );
            uint material = material_index(scene, object, meshes[object.mesh_index], seen_id.y);
            uint3 normal_steps = uint3(
                rint((face_normal + 1.0f) * 3.5f + 0.25f)
            ); // (0.25: a level or upright face, 3.5, would fall to either side and count as several)
            // 17 bits of the object's number and 6 of the material's fit; the others are mixed in.
            surface_of[sample_index] = ((seen_id.x >> 17) * 2654435761u) ^ ((material >> 6) * 2246822519u) ^
                ((seen_id.x * 64u + (material & 63u)) * 512u + normal_steps.x * 64u + normal_steps.y * 8u +
                 normal_steps
                     .z); /* (17 bits of the object's number and 6 of the material's fit; the others are mixed in) */
        }
        is_one_surface = is_one_surface && surface_of[sample_index] == surface_of[0];
    }
    // What the pixels round it saw of the sun holds for the face that they show. A pixel at the edge of a sunlit frame
    // whose first four samples all lie on the frame gave the frame's sun also to the samples that go past it, onto a
    // dark wall behind a pane: a red line along the frame. So: only where all 16 samples see one face, and never for
    // what lies behind a pane.
    if (pixel_states[pixel_index].x & PIXEL_LAYERED) {
        pixel_plan.kind_bits = 1u;
        plans[entry_index] = pixel_plan;
        float3 wide_share;
        pixel_lists[entry_index].y = is_one_surface && HAS_SOLID_FIRST_SURFACE(pixel_states[pixel_index]) &&
                is_wide_in_layer(pixel, frame, quick_pixels, pixel_states, wide_share)
            ? 1u + uint(saturate(wide_share.y) * 65535.0f + 0.5f)
            : 0u;
        return;
    }
    // one even face whose colour changes here: a pattern
    if (pixel_states[pixel_index].x & PIXEL_SHADED) pixel_plan.kind_bits = 2u;
    // Such a pixel sent a ray to the sun from each of 4 to 16 samples, the same 16 directions in every pixel: lines in
    // a wide half shadow. What the 9 x 9 pixels round it saw of 256 parts of the sun is known already (`pixel_lists`.y:
    // 1 + 65535 times the share).
    float sun_share;
    if (is_one_surface && (pixel_states[pixel_index].x & PIXEL_SHADED) &&
        wide_sun(pixel, frame, quick_pixels, pixel_states, sun_share))
        pixel_lists[entry_index].y = 1u + uint(sun_share * 65535.0f + 0.5f);
    else
        pixel_lists[entry_index].y = 0u;
    uint grouped_sample_bits = 0u;
    for (uint sample_index = 0; sample_index < 16u; ++sample_index) {
        if ((grouped_sample_bits >> sample_index) & 1u) continue;
        uint sample_bits_of_group = 0u;
        for (uint other_sample_index = sample_index; other_sample_index < 16u; ++other_sample_index)
            if (surface_of[other_sample_index] == surface_of[sample_index]) {
                sample_bits_of_group |= 1u << other_sample_index;
                pixel_plan.leading_samples[other_sample_index / 8u] |= sample_index << (4u * (other_sample_index % 8u));
            }
        grouped_sample_bits |= sample_bits_of_group;
        uint group_size = popcount(sample_bits_of_group);
        // A pattern (brick, plaster) on one face with a known share of the sun: `quick_shade`'s four samples count,
        // four others beside them. With a hard line of the pattern close by, a web between a brick's black holes, all
        // others: four or eight alike may all have missed it.
        bool has_line = pixel_plan.kind_bits == 2u && group_size == 16u && has_color_line(
            pixel, frame, quick_pixels, pixel_states
        );
        if (pixel_plan.kind_bits == 2u && group_size == 16u && pixel_lists[entry_index].y &&
            !(pixel_states[pixel_index].x & (PIXEL_KEEPS_MIRROR | PIXEL_ASKS_RAYS)) &&
            is_settled(pixel, frame, pixel_states)) {
            pixel_plan.kind_bits |= 4u;
            pixel_plan.sample_bits_of_both_rounds |= has_line ? sample_bits_of_group & ~first_four_bits : pick_samples(
                sample_bits_of_group & ~first_four_bits, 4u, 0u
            );
        } else if (has_line) {
            pixel_plan.kind_bits |= 8u;
            pixel_plan.sample_bits_of_both_rounds |= sample_bits_of_group;
        } else
            pixel_plan.sample_bits_of_both_rounds |= pixel_plan.kind_bits ? pick_samples(
                sample_bits_of_group, (group_size + 1u) / 2u, 0u
            )
                : group_size == 16u         ? first_four_bits
                                      : pick_samples(
                                    sample_bits_of_group,
                                    surface_of[sample_index] == 0xffffffffu ? 1u
                                                : group_size >= 12u                 ? 4u
                                                : group_size >= 6u                  ? 3u
                                                : group_size >= 3u                  ? 2u
                                                                              : 1u,
                                    0u
                                );
    }
    for (uint left_sample_bits =
        pixel_plan.sample_bits_of_both_rounds; left_sample_bits; left_sample_bits &= left_sample_bits - 1u)
        shade_entries[append_shade_entry(shade_counts, 0u)] = entry_index << 4 | ctz(left_sample_bits);
    plans[entry_index] = pixel_plan;
}

// The picked samples. `shade_entries` holds (place in the pixel list, sample), the second round behind the first;
// `sample_colors` 16 colours a pixel.
void shade_entry(
    uint entry_index, uint round, instance_acceleration_structure structure, thread const Scene& scene,
    constant FrameRecord& frame,
    constant CameraSample* camera_samples, device const LampRecord* lamps, texture2d<float> sky,
    texture2d<float> sky_for_light, texture2d_array<uint> raster, device const uint4* pixel_states,
    device const uint* first_objects, device const uint2* pixel_lists, device const uint* shade_counts,
    device const uint* shade_entries, device half4* sample_colors, device atomic_uint* later_counts,
    device uchar* later_memory
) {
    if (entry_index >= shade_counts[round * 4u + 3u]) return;
    uint entry_index_and_sample = shade_entries[(round ? shade_counts[3] : 0u) + entry_index],
        pixel_index = pixel_lists[entry_index_and_sample >> 4].x;
    uint2 pixel = uint2(pixel_index % frame.width, pixel_index / frame.width);
    uint surfaces_hash;
    LaterLists lists_for_later = later_lists(later_counts, later_memory, round);
    uint sun_entry = pixel_lists[entry_index_and_sample >> 4].y;
    float known_sun_share = sun_entry ? float(sun_entry - 1u) / 65535.0f : -1.0f;
    // (.w: how bright its mirror images are, `lean_sum`)
    sample_colors[entry_index_and_sample] = half4(
        half3(min(
            lean_sample<TRACES_RAYS_LATER>(
                pixel, entry_index_and_sample & 15u, entry_index_and_sample & 15u, surfaces_hash, nullptr, nullptr,
                structure, scene,
                frame,
                camera_samples, lamps, sky, sky_for_light, raster, pixel_states, first_objects, lists_for_later,
                known_sun_share
            ),
            6e4f
        )),
        0.0h
    );
    if (TRACES_RAYS_LATER && entry_index < lists_for_later.head_count) lists_for_later.sample_heads[entry_index] =
        lists_for_later.last;
}

#define LATER_ARGUMENTS                                                                                                \
    device atomic_uint *later_counts [[buffer(15)]], device uchar *later_memory [[buffer(16)]],                        \
        constant uint &round [[buffer(17)]]
#define LEAN_SHADE_ARGUMENTS                                                                                           \
    device const uint *first_objects [[buffer(17)]], device const uint4 *pixel_states [[buffer(18)]],                  \
        device const uint2 *pixel_lists [[buffer(19)]], device const uint *shade_counts [[buffer(24)]],                \
        device const uint *shade_entries [[buffer(29)]], device half4 *sample_colors [[buffer(27)]],                   \
        device atomic_uint *later_counts [[buffer(15)]], device uchar *later_memory [[buffer(16)]]

kernel void lean_shade1(uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, LEAN_SHADE_ARGUMENTS) {
    MAKE_SCENE;
    shade_entry(
        entry_index, 0u, structure, scene, frame, camera_samples, lamps, sky, sky_for_light, raster, pixel_states,
        first_objects,
        pixel_lists, shade_counts, shade_entries, sample_colors, later_counts, later_memory
    );
}

kernel void lean_shade2(uint entry_index [[thread_position_in_grid]], SCENE_ARGUMENTS, LEAN_SHADE_ARGUMENTS) {
    MAKE_SCENE;
    shade_entry(
        entry_index, 1u, structure, scene, frame, camera_samples, lamps, sky, sky_for_light, raster, pixel_states,
        first_objects,
        pixel_lists, shade_counts, shade_entries, sample_colors, later_counts, later_memory
    );
}
#endif
