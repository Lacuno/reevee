// The switches of a run (F_*: what a scene has and what a test turns off), the record of a hit, and `Scn`: one handle for all the scene's buffers, passed to every function.
// Where the scene is known when the shaders are compiled, `fl` and `lean` turn a switch into a constant, so the compiler drops what is never used.
// Nothing runs here.

#define F_HAZE 1u
#define F_AMBIENT 2u
#define F_SKY 4u
#define F_LUT 8u
#define F_EXR 16u
#define F_CACHE 32u
#define F_SUN 64u
#define F_SHOW_CACHE 128u
#define F_GLOSSY_SKY 2048u   // glossy rays see sky.exr (else the diffuse rays' world)
#define F_DBG_ID 8192u       // outf = (object, primitive, distance) of sample 0's first hit
#define F_DBG_PRIMARY 256u   // timing split: primary rays + surface fetch only
#define F_DBG_NOSHADOW 512u  // timing split: sun without shadow rays
#define F_DBG_NOREFL 1024u   // timing split: no traced reflections
#define F_DBG_TRAVERSAL 16384u // timing split: primary traversal only (no surface fetch)
#define F_ACCUM 32768u
#define F_CACHE_SUNRAY 524288u   // test: cache bounce passes trace the sun at each bounce hit (else looked up)       // add this dispatch's samples to outf (sample passes), no output
#define F_RESOLVE 65536u     // outf / nsamples -> view -> out8

#define F_SUN16 2097152u      // test: simpler sun shadows (one of 16 shared directions per sample, no penumbra test)
#define F_SUNREF 8388608u     // test: all 64 directions for every pixel
#define F_LAMPS_ALL 16777216u     // test: every lamp's shadow ray in every sample, no classes and no blocked lamps
#define F_ONCE 4194304u          // Shade only what differs (off: --shade-all)
#define F_NO_TIEBREAK 1048576u // test: the first of coincident triangles the BVH reports
#define F_CELL_MEAN 67108864u  // A big cell's light is the mean over the cell (REEVEE_CELL_MEAN=0: at its point)
#define F_TIE_ALL 33554432u    // test: the second query after every hit (the same choice, so the same picture)

#define MF_CULL 1
#define MF_ALPHA 2
#define MF_ALPHA_FROM_A 4
#define MF_HAZE 8
#define MF_SH_ALPHA 16
#define MF_CLEAR 64         // (a graph's: its surface may let the view through, like glass)
#define MF_TINTED 128       // A Glass node: its colour is on the mirror image too, and whole at each face (Principled: its root)
#define MF_NO_MIRROR 256    // A Refraction node
#define MF_ABSORB 512       // base_color holds what a metre of the glass takes away (Beer), 1/m
#define MF_GRAPH 32         // the surface comes from the material's graph, not from this record
#define LOBE_PRINCIPLED 0u
#define LOBE_DIFFUSE 1u
#define LOBE_GLOSSY 2u      // a glossy closure: no Fresnel of its own, its weight is in the colour

// instance mask bits
#define M_CAM_OPAQUE 1u
#define M_CAM_TRANSP 2u
#define M_SH_OPAQUE 4u
#define M_SH_TRANSP 8u
#define M_IND_OPAQUE 16u
#define M_IND_TRANSP 32u
#define M_MIR_TRANSP 128u    // --lean: M_IND_TRANSP without the objects that are panes only

// render.rs compiles the code for the scene at hand and says which flags cannot change in it (ZN_FL_MASK: these bits have the value ZN_FL_VAL), so that
// the tests' branches and the ways a scene does not need are gone from the kernels. ZN_PART: 1 the pictures' kernels, 2 the light's (two libraries, made side by side).
#ifndef ZN_FL_MASK
#define ZN_FL_MASK 0u
#define ZN_FL_VAL 0u
#endif
#ifndef ZN_PART
#define ZN_PART 0
#endif
inline uint fl(constant Frame& F) { return (F.flags & ~ZN_FL_MASK) | ZN_FL_VAL; }
#ifdef ZN_LEAN
inline uint lean(constant Frame&) { return ZN_LEAN; }
#else
inline uint lean(constant Frame& F) { return F.leanbits; }
#endif

#define MAX_SLOTS 12

constant float PI = 3.14159265358979f;

typedef intersector<triangle_data, instancing> Isect;

// Ray counters, only in a --profile-counts run (ZN_COUNT = the counters' GPU address)
#ifdef ZN_COUNT
#define COUNT(k) atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(ZN_COUNT) + (k), 1u, memory_order_relaxed)
#else
#define COUNT(k)
#endif

// REEVEE_COLD (a test): code macOS has never compiled, with the same result (pad6 is 0)
#ifdef ZN_COLD
#define COLD_TEST(x) if (S.F->pad6 == ZN_COLD) x += 1.0f;
#else
#define COLD_TEST(x)
#endif

struct Hit { bool ok; float t; uint inst; uint prim; float2 bary; bool front; float cov; };

struct Scn {
    device const packed_float3* pos;
    device const packed_float3* nrm;
    device const float2* uv;
    device const uint* idx;
    device const ushort* tmat;
    device const GMesh* mesh;
    device const GInst* inst;
    device const uint* imat;
    device const GMat* mat;
    device const TexArg* tex;
    device const uint2* ctri;
    device const half4* cache;
    constant Frame* F;
    device const uint* tbase;   // per TLAS instance: offset into gobj
    device const uint* gobj;    // (TLAS instance, geometry) -> object (GInst index)
    device const GLight* lights;
    device const float2* dfg;   // the specular albedo table (env_brdf)
    device const half4* esun;  // cache passes >= 1: the points' direct sun irradiance (for bounce lookups), else null
    device const float* adat;  // mesh attributes, one value of 1-4 floats per vertex
    device const uint2* atab;  // [mesh x columns + column]: (first float, floats per vertex); 0 floats: absent, 9: the uv0
    constant float4* par;      // the graphs' parameters of this frame
    uint acols;
};

template <typename T> inline T slot(constant Frame& F, uint i) { return reinterpret_cast<T>(F.rays.at[i]); }
// the scene as the kernels bind it, for an intersection function
inline Scn scene_of(constant Frame* F) {
    Scn S = {};
    S.pos = slot<device const packed_float3*>(*F, 1); S.nrm = slot<device const packed_float3*>(*F, 2); S.uv = slot<device const float2*>(*F, 3);
    S.idx = slot<device const uint*>(*F, 4); S.tmat = slot<device const ushort*>(*F, 5); S.mesh = slot<device const GMesh*>(*F, 6); S.inst = slot<device const GInst*>(*F, 7);
    S.imat = slot<device const uint*>(*F, 8); S.mat = slot<device const GMat*>(*F, 9); S.tex = slot<device const TexArg*>(*F, 10); S.ctri = slot<device const uint2*>(*F, 11);
    S.F = F; S.tbase = slot<device const uint*>(*F, 20); S.gobj = slot<device const uint*>(*F, 21);
    S.adat = slot<device const float*>(*F, 23); S.atab = slot<device const uint2*>(*F, 25); S.par = slot<constant float4*>(*F, 30); S.acols = F->acols;
    return S;
}
// every triangle that a ray meets, given to the function in `fns`
template <typename P> inline void each_hit(instance_acceleration_structure as, Fns fns, ray r, uint mask, thread P& p) {
    intersector<triangle_data, instancing> it;
    it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::non_opaque); it.accept_any_intersection(false);
    it.intersect(r, as, mask, fns, p);
}
#define FN_ARGS float t [[distance]], uint iid [[instance_id]], uint gid [[geometry_id]], uint pr [[primitive_id]], float2 b [[barycentric_coord]], bool front [[front_facing]]

constexpr sampler smp(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
constexpr sampler smp_clamp(coord::normalized, address::clamp_to_edge, filter::linear);
