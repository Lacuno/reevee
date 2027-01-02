// The rays. `trace_closest` finds what a ray meets first, the same in every run even where two faces lie at one
// distance. `transmittance` follows a shadow ray and gives the share of light that comes through panes and half clear
// things. In: a ray and which kinds of objects it sees (its mask). Used by all kernels that look at the scene.

// The closest hit along a ray, the same in every run. How the hardware's tree is built differs from run to run, and
// with it which of two triangles at exactly the same distance is reported (a fence on the ground, boards in one plane,
// a shared edge): 0.6 % of a scene's light points. A second query over a hair's breadth around the hit lists every
// triangle there, and the nearest wins. At equal distances: a hit is "clear" when it lies off its triangle's rim, on an
// unmarked triangle of an object that never changes. src/coincident_faces.rs marks one of every two still triangles
// whose insides touch or cross, near the other one; so of the triangles at one distance at most one is clear. It wins,
// and over the whole breadth of the query: "the nearest to the last bit" drew speckles where two faces coincide, and
// the hardware sometimes reports the one that is a rounding farther. Without a clear one the lowest object and triangle
// wins. So a clear hit needs no query: every run ends at it, from whichever triangle its tree reported.
inline bool is_clear_of_coincident_faces(
    thread const Scene& scene, uint instance_index, uint triangle_index, float2 bary
) {
    device const InstanceRecord& object = scene.objects[instance_index];
    if (object.material_count_and_hit_bits & 0x40000000u) return false;
    uint triangle_in_all = scene.meshes[object.mesh_index].first_triangle + triangle_index,
         slot_and_marks = scene.material_slots[triangle_in_all];
    // (src/coincident_faces.rs: the rim)
    if (min3(bary.x, bary.y, 1.0f - bary.x - bary.y) < 1.0f / float(64u << (2u * ((slot_and_marks >> 12) & 7u))))
        return false;
    if (!(slot_and_marks & 0x8000u)) return true;
    // marked: only near the other triangle (src/coincident_faces.rs: the cells)
    device const uint* cell_words = reinterpret_cast<device const uint*>(scene.material_slots);
    uint cells_entry = cell_words[scene.frame->coincident_cells_start + triangle_in_all], size_bits = cells_entry & 7u;
    if (size_bits == 0u) return false;
    uint2 cell = min(uint2(bary * float(1u << size_bits)), (1u << size_bits) - 1u);
    uint cell_index = cell.y << size_bits | cell.x;
    uint first_word = scene.frame->coincident_bits_start + (cells_entry >> 3);
    return !(cell_words[first_word + (cell_index >> 5)] >> (cell_index & 31u) & 1u);
}

// (No bool in a ray's payload: with two of them, kernels that ask nothing else of a ray than its closest hit lost
// values of their own; whole samples went black.)
struct NearestCoincidentHit {
    constant FrameRecord* frame;
    float distance;
    uint instance_index, triangle_index;
    packed_float2 bary;
    uint is_front, is_clear;
};

[[intersection(triangle, triangle_data, instancing)]] bool
find_nearest_coincident(HIT_ARGUMENTS, ray_data NearestCoincidentHit& nearest_hit [[payload]]) {
    Scene scene = scene_of_frame(nearest_hit.frame);
    uint instance_index = scene.object_of_geometry[scene.first_geometry[placed] + geometry];
    bool is_clear = is_clear_of_coincident_faces(
        scene, instance_index, triangle_index, bary
    ), best_is_clear = nearest_hit.is_clear;
    if ((is_clear && !best_is_clear) ||
        (is_clear == best_is_clear &&
         (distance < nearest_hit.distance ||
          (distance == nearest_hit.distance &&
           (instance_index < nearest_hit.instance_index ||
               (instance_index == nearest_hit.instance_index && triangle_index < nearest_hit.triangle_index)))))) {
        nearest_hit.distance = distance;
        nearest_hit.instance_index = instance_index;
        nearest_hit.triangle_index = triangle_index;
        nearest_hit.is_clear = is_clear;
        nearest_hit.bary = bary;
        nearest_hit.is_front = is_front;
    }
    return false;
}

inline void settle_coincident_hit(
    instance_acceleration_structure structure, thread const Scene& scene, float3 origin, float3 direction,
    float nearest, float farthest, uint ray_mask, bool is_clear, thread Hit& hit
) {
    COUNT_RAYS(7);
    float search_breadth =
        1e-6f * (hit.distance + abs(origin.x) + abs(origin.y) + abs(origin.z)); // the rounding of a hit point
    NearestCoincidentHit nearest_hit = {
        scene.frame, hit.distance, hit.instance_index, hit.triangle_index, hit.bary, hit.is_front, is_clear,
    };
    visit_all_hits(
        structure, scene.frame->intersection_arguments.coincident,
        ray(
            origin, direction, max(nearest, hit.distance - search_breadth), min(farthest, hit.distance + search_breadth)
        ), ray_mask, nearest_hit
    );
    hit.distance = nearest_hit.distance;
    hit.instance_index = nearest_hit.instance_index;
    hit.triangle_index = nearest_hit.triangle_index;
    hit.bary = nearest_hit.bary;
    hit.is_front = nearest_hit.is_front;
}

// Does a hit this close lie in its triangle's plane? On slivers (37.5 m x 9 mm) the hardware sometimes reports a hit
// that is not there, 4 mm off the plane, and only in some runs, as its tree falls out.
#define FALSE_HIT_DISTANCE_M 1e-2f

inline bool is_false_hit(thread const Scene& scene, float3 origin, float3 direction, thread const Hit& hit) {
    InstanceRecord object = scene.objects[hit.instance_index];
    MeshRecord meshes = scene.meshes[object.mesh_index];
    uint first_index = meshes.first_index + hit.triangle_index * 3;
    float3 corner_a = place_to_world(object, scene.positions[meshes.first_vertex + scene.indices[first_index]]),
           corner_b = place_to_world(object, scene.positions[meshes.first_vertex + scene.indices[first_index + 1]]),
           corner_c = place_to_world(object, scene.positions[meshes.first_vertex + scene.indices[first_index + 2]]);
    float3 normal = normalize(cross(corner_b - corner_a, corner_c - corner_a));
    return abs(dot(origin + direction * hit.distance - corner_a, normal)) >
        1e-3f; // (a real one is off by roundings, 1e-5 m)
}

// A mirror ray goes straight through panes. It asks here whether a triangle of an object with panes is solid, within
// the one walk (and not with a new ray behind every face of a pane). `trace_closest` asks again about the hit that is
// found.
struct SolidPayload {
    constant FrameRecord* frame;
    packed_float3 direction;
};

[[intersection(triangle, triangle_data, instancing)]] bool
accept_solid(HIT_ARGUMENTS, ray_data SolidPayload& question [[payload]]) {
    Scene scene = scene_of_frame(question.frame);
    Hit hit;
    hit.found = true;
    hit.coverage = 1.0f;
    hit.instance_index = scene.object_of_geometry[scene.first_geometry[placed] + geometry];
    hit.triangle_index = triangle_index;
    hit.bary = bary;
    hit.is_front = is_front;
    hit.distance = distance;
    return coverage_of_hit(scene, hit, question.direction, true) > 0.5f;
}

inline Tracer::result_type walk_to_closest(
    thread const Tracer& tracer, instance_acceleration_structure structure, thread const Scene& scene, ray tested_ray,
    uint ray_mask, bool only_solid
) {
    if (!only_solid) return tracer.intersect(tested_ray, structure, ray_mask);
    Tracer asking_tracer;
    asking_tracer.assume_geometry_type(geometry_type::triangle);
    asking_tracer.force_opacity(forced_opacity::none);
    asking_tracer.accept_any_intersection(false);
    SolidPayload question = {scene.frame, tested_ray.direction};
    return asking_tracer.intersect(
        tested_ray, structure, ray_mask, scene.frame->intersection_arguments.solids, question
    );
}

inline bool find_closest(
    thread const Tracer& tracer, instance_acceleration_structure structure, thread const Scene& scene, float3 origin,
    float3 direction, float nearest, float farthest, uint ray_mask, thread Hit& hit, bool only_solid = false
) {
    COUNT_RAYS(
        (ray_mask & (MASK_CAMERA_OPAQUE | MASK_CAMERA_CLEAR))           ? 3
            : (ray_mask & (MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR)) ? 4
                                                                    : 6
    );
    auto result =
        walk_to_closest(tracer, structure, scene, ray(origin, direction, nearest, farthest), ray_mask, only_solid);
    if (result.type == intersection_type::none) return false;
    hit.distance = result.distance;
    hit.instance_index = scene.object_of_geometry[scene.first_geometry[result.instance_id] + result.geometry_id];
    hit.triangle_index = result.primitive_id;
    hit.bary = result.triangle_barycentric_coord;
    hit.is_front = result.triangle_front_facing;
    for (int attempt_index = 0;
         attempt_index < 4 && hit.distance < FALSE_HIT_DISTANCE_M &&
             is_false_hit(scene, origin, direction, hit); ++attempt_index) {
        result = walk_to_closest(
            tracer, structure, scene, ray(origin, direction, hit.distance + 1e-6f, farthest), ray_mask, only_solid
        );
        if (result.type == intersection_type::none) return false;
        hit.distance = result.distance;
        hit.instance_index = scene.object_of_geometry[scene.first_geometry[result.instance_id] + result.geometry_id];
        hit.triangle_index = result.primitive_id;
        hit.bary = result.triangle_barycentric_coord;
        hit.is_front = result.triangle_front_facing;
    }
    if (flags_of(*scene.frame) & F_NO_TIEBREAK) return true;
    bool is_clear = is_clear_of_coincident_faces(scene, hit.instance_index, hit.triangle_index, hit.bary);
#ifdef ZN_COUNTER_ADDRESS
    if (scene.objects[hit.instance_index].material_count_and_hit_bits & 0x40000000u)
        COUNT_RAYS(5);
    else if (scene.material_slots[scene.meshes[scene.objects[hit.instance_index].mesh_index].first_triangle +
        hit.triangle_index] &
             0x8000u)
        COUNT_RAYS(9);
#endif
    if (!is_clear || (flags_of(*scene.frame) & F_ALWAYS_CHECK_COINCIDENCE))
        settle_coincident_hit(structure, scene, origin, direction, nearest, farthest, ray_mask, is_clear, hit);
    return true;
}

// The closest hit that covers more than `least_coverage` (0: any visible layer, its coverage in the hit; above 0: taken
// as solid). Up to 64 other layers are passed.
Hit trace_closest(
    instance_acceleration_structure structure, thread const Scene& scene, float3 origin, float3 direction,
    float nearest, float farthest, uint ray_mask, float least_coverage
) {
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(false);
    Hit hit;
    hit.found = false;
    hit.distance = farthest;
    hit.coverage = 0.0f;
    COLD_TEST(nearest)
    for (int layer_index = 0; layer_index < 64; ++layer_index) {
        if (!find_closest(
                tracer, structure, scene, origin, direction, nearest, farthest, ray_mask, hit, least_coverage == 0.5f
            ))
            return hit;
        float coverage = coverage_of_hit(scene, hit, direction, least_coverage > 0.0f);
        if (coverage > least_coverage) {
            hit.found = true;
            hit.coverage = least_coverage > 0.0f ? 1.0f : coverage;
            return hit;
        }
        nearest = hit.distance * 1.00002f + 1e-5f;
    }
    hit.found = false;
    return hit;
}

#ifdef ZN_SOLID_GLASS
float3 light_through_solid_glass(thread const Scene& scene, thread const Hit& hit, float3 direction);
#endif
// What one layer lets through of a shadow ray, or of another ray.
inline float3
light_through_layer(thread const Scene& scene, thread const Hit& hit, float3 direction, bool is_shadow_ray) {
    InstanceRecord object = scene.objects[hit.instance_index];
    MeshRecord meshes = scene.meshes[object.mesh_index];
    MaterialRecord material = scene.materials[material_index(scene, object, meshes, hit.triangle_index)];
#ifdef ZN_SOLID_GLASS
    if (is_shadow_ray && bends_light(scene, hit.instance_index, hit.triangle_index))
        return light_through_solid_glass(scene, hit, direction);
#endif
    float alpha = 1.0f;
    if (material.flags & MF_GRAPH)
        return (material.flags & (is_shadow_ray ? MF_SHADOW_ALPHA : MF_ALPHA))
            ? light_through_graph(scene, object, meshes, material, hit, direction)
            : float3(0.0f);
    if (is_shadow_ray ? (material.flags & MF_SHADOW_ALPHA) != 0 : (material.flags & MF_ALPHA) != 0) {
        alpha = is_shadow_ray ? material.shadow_alpha : material.alpha;
        if (material.alpha_texture >= 0) {
            float4 texel =
                sample_texture(
                    scene, material.alpha_texture, hit_uv(scene, meshes, hit.triangle_index, hit.bary), -6.0f
                );
            alpha *= (material.flags & MF_ALPHA_FROM_BASE_COLOR) ? texel.a : texel.r;
        }
        if (material.alpha_mode == 1) alpha = alpha >= 0.5f ? 1.0f : 0.0f;
    }
    float mirrored_root = (material.ior - 1.0f) / (material.ior + 1.0f);
    mirrored_root *= mirrored_root;
    return (1.0f - alpha) + alpha * (material.transmission * (1.0f - mirrored_root) * material.base_color.rgb);
}

struct PanePayload {
    constant FrameRecord* frame;
    packed_float3 direction;
    packed_int3 log_sum;
    uint is_dark;
};

[[intersection(triangle, triangle_data, instancing)]] bool
pass_pane(HIT_ARGUMENTS, ray_data PanePayload& question [[payload]]) {
    Scene scene = scene_of_frame(question.frame);
    Hit hit;
    hit.found = true;
    hit.coverage = 1.0f;
    hit.instance_index = scene.object_of_geometry[scene.first_geometry[placed] + geometry];
    hit.triangle_index = triangle_index;
    hit.bary = bary;
    hit.is_front = is_front;
    hit.distance = distance;
    float3 passed_light = light_through_layer(scene, hit, question.direction, true);
    if (max3(passed_light.x, passed_light.y, passed_light.z) < 1e-4f) {
        question.is_dark = 1u;
        return true;
    }
    question.log_sum = question.log_sum + int3(rint(log2(max(passed_light, 1e-6f)) * 65536.0f));
    return false;
}

// The light that comes along a ray: first a walk that stops at anything opaque, then the clear layers (alpha, glass)
// one by one. With F_ONE_SHADOW_WALK (the pictures, not the light) one walk over both.
#define F_ONE_SHADOW_WALK 262144u

float3 transmittance(
    instance_acceleration_structure structure, thread const Scene& scene, float3 origin, float3 direction,
    float farthest, uint opaque_mask, uint clear_mask
) {
    COLD_TEST(farthest)
    COUNT_RAYS(opaque_mask != MASK_SHADOW_OPAQUE ? 2 : farthest == INFINITY ? 0 : 1);
    if ((flags_of(*scene.frame) & F_SHADE_ONCE) && (flags_of(*scene.frame) & F_ONE_SHADOW_WALK) &&
        opaque_mask == MASK_SHADOW_OPAQUE) {
        // One walk for both: only panes are marked as not opaque, so the hardware stops at any wall by itself and calls
        // `pass_pane` for a pane, in any order. The product is summed up as whole numbers of 1/65536 of an octave, so
        // that the order, which differs between runs, does not show in the last bit.
        intersector<triangle_data, instancing> hit_lister;
        hit_lister.assume_geometry_type(geometry_type::triangle);
        hit_lister.force_opacity(forced_opacity::none);
        hit_lister.accept_any_intersection(true);
        PanePayload question = {scene.frame, direction, int3(0), 0u};
        if (hit_lister.intersect(
                   ray(origin, direction, 0.0f, farthest), structure, opaque_mask | clear_mask,
                   scene.frame->intersection_arguments.panes,
                   question
            )
                .type != intersection_type::none)
            return float3(0.0f);
        float3 passed_light = exp2(float3(int3(question.log_sum)) / 65536.0f);
        return max3(passed_light.x, passed_light.y, passed_light.z) < 1e-4f ? float3(0.0f) : passed_light;
    }
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    bool in_one_walk = (flags_of(*scene.frame) & F_ONE_SHADOW_WALK) != 0;
    if (!in_one_walk) {
        tracer.accept_any_intersection(true);
        ray tested_ray(origin, direction, 0.0f, farthest);
        if (tracer.intersect(tested_ray, structure, opaque_mask).type != intersection_type::none) return float3(0.0f);
    } else {
        // first a walk over both masks that stops at any hit: nothing hit is lit, an opaque hit is shadow; only when it
        // stops at a clear layer does the walk below run
        tracer.accept_any_intersection(true);
        ray tested_ray(origin, direction, 0.0f, farthest);
        auto result = tracer.intersect(tested_ray, structure, opaque_mask | clear_mask);
        if (result.type == intersection_type::none) return float3(1.0f);
        uint instance_index = scene.object_of_geometry[scene.first_geometry[result.instance_id] + result.geometry_id];
        InstanceRecord first_object = scene.objects[instance_index];
        MeshRecord first_mesh = scene.meshes[first_object.mesh_index];
        MaterialRecord first_material =
            scene.materials[material_index(scene, first_object, first_mesh, result.primitive_id)];
        bool is_shadow = (opaque_mask == MASK_SHADOW_OPAQUE);
#ifdef ZN_SOLID_GLASS
        bool is_clear = bends_light(scene, instance_index, result.primitive_id) || first_material.transmission > 0.0f ||
            (is_shadow ? (first_material.flags & MF_SHADOW_ALPHA) != 0 : (first_material.flags & MF_ALPHA) != 0);
#else
        bool is_clear = first_material.transmission > 0.0f ||
            (is_shadow ? (first_material.flags & MF_SHADOW_ALPHA) != 0 : (first_material.flags & MF_ALPHA) != 0);
#endif
        if (!is_clear) return float3(0.0f);
        COUNT_RAYS(5);
        // (which of the two it stops at may differ between runs, so the test for opaque things is made in full)
        if (tracer.intersect(tested_ray, structure, opaque_mask).type != intersection_type::none) return float3(0.0f);
    }
    if ((flags_of(*scene.frame) & F_SHADE_ONCE) && opaque_mask == MASK_SHADOW_OPAQUE) {
        // every pane in one walk, in any order; the product as whole numbers, as above
        COUNT_RAYS(6);
        PanePayload question = {scene.frame, direction, int3(0), 0u};
        visit_all_hits(
            structure, scene.frame->intersection_arguments.panes, ray(
                origin, direction, 0.0f, farthest
            ), clear_mask, question
        );
        if (question.is_dark) return float3(0.0f);
        float3 passed_light = exp2(float3(int3(question.log_sum)) / 65536.0f);
        return max3(passed_light.x, passed_light.y, passed_light.z) < 1e-4f ? float3(0.0f) : passed_light;
    }
    tracer.accept_any_intersection(false);
    float3 passed_light = float3(1.0f);
    float nearest = 0.0f;
    bool is_shadow_ray = (opaque_mask == MASK_SHADOW_OPAQUE);
    for (int layer_index = 0; layer_index < 32; ++layer_index) {
        Hit hit;
        if (!find_closest(tracer, structure, scene, origin, direction, nearest, farthest, clear_mask, hit))
            return passed_light;
        InstanceRecord object = scene.objects[hit.instance_index];
        MeshRecord meshes = scene.meshes[object.mesh_index];
        MaterialRecord material = scene.materials[material_index(scene, object, meshes, hit.triangle_index)];
        float alpha = 1.0f;
#ifdef ZN_SOLID_GLASS
        if (is_shadow_ray && bends_light(scene, hit.instance_index, hit.triangle_index)) {
            passed_light *= light_through_solid_glass(scene, hit, direction);
            if (max3(passed_light.x, passed_light.y, passed_light.z) < 1e-4f) return float3(0.0f);
            nearest = hit.distance * 1.00002f + 1e-5f;
            continue;
        }
#endif
        if (material.flags & MF_GRAPH) {
            if (!(material.flags & (is_shadow_ray ? MF_SHADOW_ALPHA : MF_ALPHA))) return float3(0.0f);
            passed_light *= light_through_graph(scene, object, meshes, material, hit, direction);
            if (max3(passed_light.x, passed_light.y, passed_light.z) < 1e-4f) return float3(0.0f);
            nearest = hit.distance * 1.00002f + 1e-5f;
            continue;
        }
        if (is_shadow_ray ? (material.flags & MF_SHADOW_ALPHA) != 0 : (material.flags & MF_ALPHA) != 0) {
            alpha = is_shadow_ray ? material.shadow_alpha : material.alpha;
            if (material.alpha_texture >= 0) {
                float4 texel =
                    sample_texture(
                        scene, material.alpha_texture, hit_uv(scene, meshes, hit.triangle_index, hit.bary), -6.0f
                    );
                alpha *= (material.flags & MF_ALPHA_FROM_BASE_COLOR) ? texel.a : texel.r;
            }
            if (material.alpha_mode == 1) alpha = alpha >= 0.5f ? 1.0f : 0.0f;
        }
        // thin glass: what Fresnel leaves at normal incidence, tinted by the base colour
        float mirrored_root = (material.ior - 1.0f) / (material.ior + 1.0f);
        mirrored_root *= mirrored_root;
        float3 pass_glass = material.transmission * (1.0f - mirrored_root) * material.base_color.rgb;
        passed_light *= (1.0f - alpha) + alpha * pass_glass;
        if (max3(passed_light.x, passed_light.y, passed_light.z) < 1e-4f) return float3(0.0f);
        nearest = hit.distance * 1.00002f + 1e-5f;
    }
    return passed_light;
}
