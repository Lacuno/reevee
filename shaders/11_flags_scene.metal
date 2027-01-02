// The switches of a run (F_*: what a scene has and what a test turns off), the record of a hit, and `Scene`: one handle
// for all the scene's buffers, passed to every function. Where the scene is known when the shaders are compiled,
// `flags_of` and `lean_bits_of` turn a switch into a constant, so the compiler drops what is never used. Nothing runs
// here.

#define F_HAZE 1u
#define F_AMBIENT 2u
#define F_SKY 4u
#define F_COLOR_TABLE 8u
#define F_EXR 16u
#define F_STORED_LIGHT 32u
#define F_SUN 64u
#define F_SHOW_STORED_LIGHT 128u
#define F_GLOSSY_SKY 2048u      // glossy rays see the sky's picture, else the same one colour as the diffuse rays
#define F_SHOW_IDS 8192u        // the linear picture gets object, triangle and distance of what the first sample hits
#define F_ONLY_FIRST_HITS 256u  // a test of the time: first rays and materials only
#define F_NO_SUN_SHADOWS 512u   // a test of the time
#define F_NO_REFLECTIONS 1024u  // a test of the time: no traced mirror images
#define F_ONLY_TRAVERSAL 16384u // a test of the time: first rays only
// a test: the light passes send a ray to the sun from every place that a ray hits, else it is looked up
#define F_TRACE_SUN_AT_BOUNCES 524288u

// a test: one of 16 shared directions to the sun for each sample, and no test for a half shadow
#define F_SIXTEEN_SUNS 2097152u
#define F_ALL_SUNS 8388608u // a test: all 64 directions for every pixel
// a test: every lamp's shadow ray in every sample
#define F_ASK_ALL_LAMPS 16777216u
#define F_SHADE_ONCE 4194304u  // shade in full only what differs (not with --shade-all)
#define F_NO_TIEBREAK 1048576u // a test: of triangles in one place the first one that the hardware reports
// a big cell's light is the mean over the cell, not that at its middle
#define F_LIGHT_IS_CELL_MEAN 67108864u
// a test: look for other triangles in the same place after every hit (the same choice, so the same picture)
#define F_ALWAYS_CHECK_COINCIDENCE 33554432u

#define MF_CULLS_BACK 1
#define MF_ALPHA 2
#define MF_ALPHA_FROM_BASE_COLOR 4
#define MF_HAZE 8
#define MF_SHADOW_ALPHA 16
#define MF_LETS_VIEW_THROUGH 64 // a graph's surface that may let the view through, like glass
// a Glass node: its colour is on the mirror image too, and whole at each face (with Principled: its root)
#define MF_TINTED 128
#define MF_NO_MIRROR 256 // a Refraction node
#define MF_ABSORB 512    // base_color holds what a metre of the glass takes away (Beer's law), 1/m
#define MF_GRAPH 32      // the surface comes from the material's graph, not from this record
#define LOBE_PRINCIPLED 0u
#define LOBE_DIFFUSE 1u
#define LOBE_GLOSSY 2u // a glossy closure: no Fresnel of its own, its weight is in the colour

// A ray sees the objects that have one of its bits. CLEAR: what may let the ray through.
#define MASK_CAMERA_OPAQUE 1u
#define MASK_CAMERA_CLEAR 2u
#define MASK_SHADOW_OPAQUE 4u
#define MASK_SHADOW_CLEAR 8u
#define MASK_INDIRECT_OPAQUE 16u
#define MASK_INDIRECT_CLEAR 32u
#define MASK_MIRROR_CLEAR 128u // with --lean: as the one before, without the objects that are panes only

// The program compiles the code for the scene at hand and says which flags cannot change in it (the bits ZN_FLAG_MASK
// have the value ZN_FLAG_VALUES), so that the tests' branches and the ways that a scene does not need are gone from the
// kernels. ZN_PART: 1 the kernels of the pictures, 2 those of the light (two libraries, made side by side), 0 both.
#ifndef ZN_FLAG_MASK
#define ZN_FLAG_MASK 0u
#define ZN_FLAG_VALUES 0u
#endif
#ifndef ZN_PART
#define ZN_PART 0
#endif
inline uint flags_of(constant FrameRecord& frame) {
    return (frame.flags & ~ZN_FLAG_MASK) | ZN_FLAG_VALUES;
}
#ifdef ZN_LEAN_BITS
inline uint lean_bits_of(constant FrameRecord&) {
    return ZN_LEAN_BITS;
}
#else
inline uint lean_bits_of(constant FrameRecord& frame) {
    return frame.lean_bits;
}
#endif

#define LAMP_SLOT_LIMIT 12

constant float PI = 3.14159265358979f;

typedef intersector<triangle_data, instancing> Tracer;

// Ray counters, only in a run with --profile-counts (ZN_COUNTER_ADDRESS: the counters' address on the GPU; their names
// are in src/profiler.rs).
#ifdef ZN_COUNTER_ADDRESS
#define COUNT_RAYS(counter)                                                                                            \
    atomic_fetch_add_explicit(                                                                                         \
        reinterpret_cast<device atomic_uint*>(ZN_COUNTER_ADDRESS) + (counter), 1u, memory_order_relaxed                \
    )
#else
#define COUNT_RAYS(counter)
#endif

// REEVEE_COLD, a test: code that macOS has never compiled, with the same result (the field never holds that number).
#ifdef ZN_COLD_NUMBER
#define COLD_TEST(number)                                                                                              \
    if (scene.frame->tween_mode_or_later_rays == ZN_COLD_NUMBER) number += 1.0f;
#else
#define COLD_TEST(number)
#endif

struct Hit {
    bool found;
    float distance;
    uint instance_index;
    uint triangle_index;
    float2 bary;
    bool is_front;
    float coverage;
};

struct Scene {
    device const packed_float3* positions;
    device const packed_float3* normals;
    device const float2* uvs;
    device const uint* indices;
    device const ushort* material_slots;
    device const MeshRecord* meshes;
    device const InstanceRecord* objects;
    device const uint* material_indices;
    device const MaterialRecord* materials;
    device const TexArg* textures;
    device const uint2* triangle_grids;
    device const half4* stored_light;
    constant FrameRecord* frame;
    device const uint* first_geometry;     // by placed structure: where its part of `object_of_geometry` begins
    device const uint* object_of_geometry; // by placed structure and geometry: the object
    device const LampRecord* lamps;
    device const float2* reflectance_table; // how much light a rough mirror sends back, by view angle and roughness
                                            // (`reflectance_of_lobe`)
    // light passes after the first: the sun's light at every point, else null
    device const half4* stored_sun;
    device const float* attribute_values;
    // by mesh and column: the first number in `attribute_values` and how many a vertex has; 0: the mesh has no such
    // attribute; 9: it is the UV map
    device const uint2* attribute_table;
    constant float4* graph_parameters; // of this frame
    uint attribute_count;
};

template <typename T> inline T buffer_in_slot(constant FrameRecord& frame, uint slot_index) {
    return reinterpret_cast<T>(frame.intersection_arguments.address_of_slot[slot_index]);
}

// The scene as the kernels bind it, for an intersection function.
inline Scene scene_of_frame(constant FrameRecord* frame) {
    Scene scene = {};
    scene.positions = buffer_in_slot<device const packed_float3*>(*frame, 1);
    scene.normals = buffer_in_slot<device const packed_float3*>(*frame, 2);
    scene.uvs = buffer_in_slot<device const float2*>(*frame, 3);
    scene.indices = buffer_in_slot<device const uint*>(*frame, 4);
    scene.material_slots = buffer_in_slot<device const ushort*>(*frame, 5);
    scene.meshes = buffer_in_slot<device const MeshRecord*>(*frame, 6);
    scene.objects = buffer_in_slot<device const InstanceRecord*>(*frame, 7);
    scene.material_indices = buffer_in_slot<device const uint*>(*frame, 8);
    scene.materials = buffer_in_slot<device const MaterialRecord*>(*frame, 9);
    scene.textures = buffer_in_slot<device const TexArg*>(*frame, 10);
    scene.triangle_grids = buffer_in_slot<device const uint2*>(*frame, 11);
    scene.frame = frame;
    scene.first_geometry = buffer_in_slot<device const uint*>(*frame, 20);
    scene.object_of_geometry = buffer_in_slot<device const uint*>(*frame, 21);
    scene.attribute_values = buffer_in_slot<device const float*>(*frame, 23);
    scene.attribute_table = buffer_in_slot<device const uint2*>(*frame, 25);
    scene.graph_parameters = buffer_in_slot<constant float4*>(*frame, 30);
    scene.attribute_count = frame->attribute_count;
    return scene;
}

// Gives every triangle that a ray meets to the function in `functions`.
template <typename P>
inline void visit_all_hits(
    instance_acceleration_structure structure, HitFunctions functions, ray tested_ray, uint ray_mask, thread P& payload
) {
    intersector<triangle_data, instancing> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::non_opaque);
    it.accept_any_intersection(false);
    it.intersect(tested_ray, structure, ray_mask, functions, payload);
}

#define HIT_ARGUMENTS                                                                                                  \
    float distance [[distance]], uint placed [[instance_id]], uint geometry [[geometry_id]],                           \
        uint triangle_index [[primitive_id]], float2 bary [[barycentric_coord]], bool is_front [[front_facing]]

constexpr sampler repeating_sampler(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
constexpr sampler clamping_sampler(coord::normalized, address::clamp_to_edge, filter::linear);
