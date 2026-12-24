// Reevee's kernels. build.rs puts the numbered parts together as one text; it is compiled at build time, or at startup with the scene's material graphs.
//   1_scene   records, rays, surfaces, lamps, sky, the light cache's lookup, one pixel in full
//   2_quick   four samples a pixel, and which pixels need more
//   3_edges   pixels that show several surfaces; rays and mirror images left for later (late_*)
//   4_light   the light cache: points, passes, local updates
//   5_raster  reference probe, visibility raster
// ZN_PART: 1 = the pictures' library, 2 = the light's (compiled side by side), not set: both.
// World space: Blender's (metres, Z up). Ray-traced primaries; sky light + one diffuse bounce from a world-space
// cache that is a pure function of the stage (so it cannot crawl); sun and lights traced per pixel; GGX; thin glass;
// alpha composited layer by layer; LUT view.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

// The scene's material graphs. render.rs puts nodes.metal and the generated code (graph.rs) in front of this text and
// defines ZN_GRAPHS; the build-time library has neither and renders scenes without graphs only.
#ifndef ZN_GRAPHS
struct ZnCtx { float3 P_obj, P, N, Ng, I; float view_dist, fp, fp_obj, back; bool bump; float3x3 to_obj; float4 attr[4]; };
struct ZnSurface { float3 base; float bsdf, metallic, rough, ior, spec, transmission; float3 N, diffuse, glossy; float glossy_rough; float3 emission, behind, Nd; };
static ZnSurface zn_material(uint, thread const ZnCtx& c, constant float4*) { ZnSurface s; s.base = 0; s.bsdf = 0; s.metallic = 0; s.rough = 1; s.ior = 1.5f; s.spec = 0; s.transmission = 0; s.N = c.N; s.diffuse = 0; s.glossy = 0; s.glossy_rough = 1; s.emission = 0; s.behind = 0; s.Nd = c.N; return s; }
static float3 zn_behind(uint, thread const ZnCtx&, constant float4*) { return float3(0.0f); }
#endif

struct GMesh { uint vtx_off, idx_off, tri_off, tri_count, vtx_count, cache_vertex_mode, cache_two_sided, cache_half; };
struct GInst { float4 m0, m1, m2; float4 n0, n1, n2; uint mesh, mat_off, mat_count, cache_base; };
struct GMat {
    float4 base_color; float4 emission;
    float metallic, roughness, ior, transmission;
    float specular; int slot_rho; int slot_em; float pad_s2;
    float alpha, normal_strength, sh_alpha, bsdf;
    int tex_base, tex_metal, tex_rough, tex_normal;
    int tex_alpha, tex_emission, alpha_mode, flags;
    uint zfunc, zpar, zlobe, zpad;   // MF_GRAPH: the function, its first parameter, the lit closure (LOBE_*)
    int4 zattr;    // MF_GRAPH: the attributes it reads (columns of the attribute table), -1 none
};
#ifndef ZN_IMAGES
struct TexArg { texture2d<float> t; };
#endif
// What the intersection functions need (gpu.rs fills it in for every pass): the bound buffers' addresses by slot, a table for each function.
// These functions look at every triangle along a stretch of a ray. An intersection query can do that too, but a kernel that contains one is slower
// in all its rays, also in those that never use it (measured, a test shot's pictures: 21 %).
typedef intersection_function_table<triangle_data, instancing> Fns;
struct Rays { ulong at[32]; Fns tie, pane, skin, lift, solid, thru, via; };
struct Frame {
    uint width, height, nsamples, flags;
    float4 sun_irr; float4 sun_dir; float4 ambient; float4 haze; float4 shaper;
    float4 box_lo, box_hi;      // (cache_pass: the box of the changed triangles)
    float haze_dist, sky_strength, pixel_angle, lut_n;
    float sun_tan, clip_start, spec_rough_trace, near_max;
    uint ntex, npoints, nrays, pass;
    uint nlights, nslots, sample0, pad3;
    uint acols, tie_cells, tie_bits, pad6;
    uint pad9, pad10, pad11, leanbits;     // leanbits: see `lean`
    uint coarse, last, split, hot;      // Coarse = rays of the points no camera sees, a byte per pass (nrays >> it); last = the last pass; split = cache_pass: threads per point, bit 8 = add their sums up
    Rays rays;
};
// sunt: a direction of the penumbra test (on the sun's rim); sun4: 4 directions of the 64 (16
// samples) that estimate a penumbra
struct SampleP { float4 cam_pos, cam_fwd, cam_x, cam_y, jit, sun, lsmp, lens, cam_z, sunt, sun4[4]; };
// a light: c.w = type (0 rectangle, 1 disk, 2 point, 3 spot), u.w = shadow, v.w = radius (point, spot),
// nl = emitting direction (area normal, spot axis), nl.w = cos of the spot's half angle, rad = radiance (area) or
// intensity (point, spot), rad.w = the spot's blend width in cos units, p.x = linear slot (-1: none), p.y = area
struct GLight { float4 c, u, v, nl, rad, p; };
#ifdef ZN_RECTS      // (all lamps of the scene are rectangles)
inline float lamp_type(GLight) { return 0.0f; }
#else
inline float lamp_type(GLight l) { return l.c.w; }
#endif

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

inline float3 xf_point(GInst I, float3 p) { return float3(dot(I.m0.xyz, p) + I.m0.w, dot(I.m1.xyz, p) + I.m1.w, dot(I.m2.xyz, p) + I.m2.w); }
inline float3 xf_dir(GInst I, float3 v) { return float3(dot(I.m0.xyz, v), dot(I.m1.xyz, v), dot(I.m2.xyz, v)); }
inline float3 xf_nrm(GInst I, float3 n) { return float3(dot(I.n0.xyz, n), dot(I.n1.xyz, n), dot(I.n2.xyz, n)); }

inline float radical_inverse(uint b) { return float(reverse_bits(b)) * 2.3283064365386963e-10f; }

inline uint mat_index(thread const Scn& S, GInst I, GMesh M, uint prim) {
    uint slot = S.tmat[M.tri_off + prim] & 0xfffu;       // (bits 12-15: tie.rs)
    return S.imat[I.mat_off + min(slot, (I.mat_count & 0x1fffffffu) - 1)];
}

inline float4 tex_s(thread const Scn& S, int i, float2 uv, float lod_uv) {
    texture2d<float> t = S.tex[i].t;
    float lod = lod_uv + log2(float(max(t.get_width(), t.get_height())));
    return t.sample(smp, float2(uv.x, 1.0f - uv.y), level(max(lod, 0.0f)));
}

inline float2 hit_uv(thread const Scn& S, GMesh M, uint prim, float2 bary) {
    uint ib = M.idx_off + prim * 3;
    return (1.0f - bary.x - bary.y) * S.uv[M.vtx_off + S.idx[ib]] + bary.x * S.uv[M.vtx_off + S.idx[ib + 1]] + bary.y * S.uv[M.vtx_off + S.idx[ib + 2]];
}


#ifdef ZN_BEND
// Solid glass bends light. render.rs sets ZN_BEND only for a scene that has such glass, so every other scene's code is what it was. Which triangles: src/bend.rs (bit 29 of ctri.y;
// bit 29 of mat_count: not on this object). Snell and Fresnel at each face, from the side the ray meets: a face met from the front is entered, one met from behind is left, as Blender takes it,
// so glass in glass, a camera in the glass and a sheet without a second side need no special case.
#define BEND_LAMPS 0x200u     // (LMir.si: this ray comes from glass and sees the lamps)
inline bool bends(thread const Scn& S, uint inst, uint prim) { device const GInst& I = S.inst[inst]; return (S.ctri[S.mesh[I.mesh].tri_off + prim].y & 0x20000000u) != 0u && !(I.mat_count & 0x20000000u); }
#endif
// Unpolarised Fresnel reflectance of a dielectric interface (Cook and Torrance 1982; general knowledge, not opened),
// c = cos of the incidence angle, eta = relative IOR.
inline float fresnel_dielectric(float c, float eta) {
    c = abs(c);
    float g = eta * eta - 1.0f + c * c;
    if (g <= 0.0f) return 1.0f;
    g = sqrt(g);
    float A = (g - c) / (g + c), B = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
    return 0.5f * A * A * (1.0f + B * B);
}
// one attribute of a mesh at a hit, as Blender's Attribute node gives it: a scalar x as (x, x, x, 1), a UV as (u, v, 0, 1)
inline float4 attr_at(thread const Scn& S, uint mesh, int col, uint3 v, float3 b) {
    if (col < 0) return float4(0.0f);
    uint2 e = S.atab[mesh * S.acols + uint(col)];
    if (e.y == 0u) return float4(0.0f, 0.0f, 0.0f, 1.0f);           // the mesh does not have it
    if (e.y == 9u) {
        uint o = S.mesh[mesh].vtx_off;
        return float4(b.x * S.uv[o + v.x] + b.y * S.uv[o + v.y] + b.z * S.uv[o + v.z], 0.0f, 1.0f);
    }
    float4 r = float4(0.0f, 0.0f, 0.0f, 1.0f);
    for (uint c = 0; c < e.y; ++c) r[c] = b.x * S.adat[e.x + v.x * e.y + c] + b.y * S.adat[e.x + v.y * e.y + c] + b.z * S.adat[e.x + v.z * e.y + c];
    return e.y == 1u ? float4(r.xxx, 1.0f) : r;
}

#ifdef ZN_IMAGES
// the footprint of a ray of width w on the surface: an ellipse, longer along the view direction the flatter the view
inline void graph_foot(thread ZnCtx& c, float w) {
    float cosv = abs(dot(c.I, c.Ng));
    float3 t = c.I - c.Ng * dot(c.I, c.Ng);
    float l = length(t);
    t = l > 1e-4f ? t / l : normalize(cross(abs(c.Ng.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0), c.Ng));
    c.w1 = t * (w / max(cosv, 0.05f)); c.w2 = cross(c.Ng, t) * w;
}
#endif
// the shading point of a graph material. N, Ng: world, on the viewer's side. fp: the ray's width at the hit across the ray
// (not divided by the view angle: the nodes average over a square of this width), vd: the distance from the camera
inline ZnCtx graph_ctx(thread const Scn& S, GInst I, GMesh M, GMat m, uint prim, float2 bary, bool front, float3 P, float3 N, float3 Ng, float3 d, float fp, float vd) {
    uint ib = M.idx_off + prim * 3;
    uint3 v = uint3(S.idx[ib], S.idx[ib + 1], S.idx[ib + 2]);
    float3 b = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
    ZnCtx c;
    c.P_obj = b.x * float3(S.pos[M.vtx_off + v.x]) + b.y * float3(S.pos[M.vtx_off + v.y]) + b.z * float3(S.pos[M.vtx_off + v.z]);
    c.P = P; c.N = N; c.Ng = Ng; c.I = -d;
    c.view_dist = vd; c.back = front ? 0.0f : 1.0f; c.bump = false;
    c.to_obj = float3x3(I.n0.xyz, I.n1.xyz, I.n2.xyz);             // n holds the inverse's transpose
    // object units per metre: the mean over the three axes (they agree unless the object is scaled unevenly)
    c.fp = fp; c.fp_obj = fp * pow(abs(determinant(c.to_obj)), 1.0f / 3.0f);
    for (int k = 0; k < 4; ++k) c.attr[k] = attr_at(S, I.mesh, m.zattr[k], v, b);
#ifdef ZN_IMAGES
    c.tex = S.tex;
    c.to_world = transpose(float3x3(I.m0.xyz, I.m1.xyz, I.m2.xyz));
    float3 e1 = xf_dir(I, float3(S.pos[M.vtx_off + v.y]) - float3(S.pos[M.vtx_off + v.x])), e2 = xf_dir(I, float3(S.pos[M.vtx_off + v.z]) - float3(S.pos[M.vtx_off + v.x]));
    float3 gn = cross(e1, e2);
    float g2 = dot(gn, gn);
    c.g1 = g2 > 0.0f ? cross(e2, gn) / g2 : float3(0.0f); c.g2 = g2 > 0.0f ? cross(gn, e1) / g2 : float3(0.0f);
    for (int k = 0; k < 4; ++k) {
        bool on = m.zattr[k] >= 0;
        float4 a0 = on ? attr_at(S, I.mesh, m.zattr[k], v, float3(1, 0, 0)) : float4(0.0f);
        c.d1[k] = on ? attr_at(S, I.mesh, m.zattr[k], v, float3(0, 1, 0)) - a0 : float4(0.0f);
        c.d2[k] = on ? attr_at(S, I.mesh, m.zattr[k], v, float3(0, 0, 1)) - a0 : float4(0.0f);
    }
    graph_foot(c, fp);
#endif
    return c;
}
// The generated code stays out of line: it is called from many places in the kernels (inlined it was no faster: one frame's shading
// 403 and 681 ms against 700 and 719 ms, measured beside another job).
__attribute__((noinline)) void graph_surface(thread const ZnCtx& c, uint func, constant float4* P, thread ZnSurface& z) { z = zn_material(func, c, P); }
__attribute__((noinline)) float3 graph_behind(thread const ZnCtx& c, uint func, constant float4* P) { return saturate(zn_behind(func, c, P)); }

// what comes through a graph material at a hit of the ray d (straight on, coloured): 1 = nothing there, 0 = solid
inline float3 layer_behind(thread const Scn& S, GInst I, GMesh M, GMat m, Hit h, float3 d) {
    uint ib = M.idx_off + h.prim * 3;
    uint i0 = M.vtx_off + S.idx[ib], i1 = M.vtx_off + S.idx[ib + 1], i2 = M.vtx_off + S.idx[ib + 2];
    float b1 = h.bary.x, b2 = h.bary.y, b0 = 1.0f - b1 - b2;
    float3 p0 = S.pos[i0], p1 = S.pos[i1], p2 = S.pos[i2];
    float3 ng = normalize(cross(xf_dir(I, p1 - p0), xf_dir(I, p2 - p0)));
    float3 n = normalize(xf_nrm(I, b0 * float3(S.nrm[i0]) + b1 * float3(S.nrm[i1]) + b2 * float3(S.nrm[i2])));
    if (!all(isfinite(n))) n = ng;
    if (dot(n, ng) < 0.0f) n = -n;
    if (!h.front) { n = -n; ng = -ng; }
    ZnCtx c = graph_ctx(S, I, M, m, h.prim, h.bary, h.front, xf_point(I, b0 * p0 + b1 * p1 + b2 * p2), n, ng, d, 0.0f, 0.0f);
#ifdef ZN_IMAGES
    graph_foot(c, h.t * S.F->pixel_angle);      // (a leaf's outline comes from a picture: it needs the ray's width here, too)
#endif
    return graph_behind(c, m.zfunc, S.par + m.zpar);
}

// how much of a hit covers what is behind it, 0..1: back-face culling, alpha (CLIP: 0 or 1; else the real alpha)
// (pass_glass: a reflection ray, which goes straight through panes: the mirroring inside a pane is summed in `render`)
inline float coverage(thread const Scn& S, Hit h, float3 d, bool pass_glass) {
    GInst I = S.inst[h.inst];
    if (!(I.mat_count & 0x80000000u)) return 1.0f;       // no alpha, no culling on this object: skip the lookups
    GMesh M = S.mesh[I.mesh];
    GMat m = S.mat[mat_index(S, I, M, h.prim)];
#ifdef ZN_BEND
    if ((m.flags & MF_CULL) && !h.front && !bends(S, h.inst, h.prim)) return 0.0f;      // (what was entered must be left)
#else
    if ((m.flags & MF_CULL) && !h.front) return 0.0f;
#endif
    if (!(m.flags & MF_ALPHA)) return 1.0f;
    if (m.flags & MF_GRAPH) { if (pass_glass && m.zlobe == LOBE_GLOSSY) return 0.0f; float3 b = layer_behind(S, I, M, m, h, d); return 1.0f - max3(b.x, b.y, b.z); }
    float a = m.alpha;
    if (m.tex_alpha >= 0) {
        float4 tv = tex_s(S, m.tex_alpha, hit_uv(S, M, h.prim, h.bary), -6.0f);
        a *= (m.flags & MF_ALPHA_FROM_A) ? tv.a : tv.r;
    }
    if (m.alpha_mode == 1) return a >= 0.5f ? 1.0f : 0.0f;   // CLIP
    return saturate(a);
}

// The closest hit along a ray, the same in every process. The BVH build differs from process to process, and with
// it which of two triangles at exactly the same distance is reported (the fence on the ground, coplanar boards, a
// shared edge): 0.6 % of one scene's cache points. A second query over a hair's breadth around t lists every triangle there; the nearest wins.
// Equal distances: a hit is "clear" when it lies off its triangle's rim, on an unmarked triangle of an object that never changes.
// tie.rs marks one of every two static triangles whose insides touch or cross, near the other one, so of the triangles at one distance at most one is
// clear. It wins, and over the whole breadth of the query: "the nearest to the last bit" drew speckles where two faces coincide (a window's
// frames), and the BVH sometimes reports the one that is a rounding farther (the light differed from process to process); without one, the lowest (object, triangle). So a clear hit needs no query: every process ends at it, from
// whichever triangle its BVH reported.
inline bool tie_clear(thread const Scn& S, uint inst, uint prim, float2 b) {
    device const GInst& I = S.inst[inst];
    if (I.mat_count & 0x40000000u) return false;
    uint tri = S.mesh[I.mesh].tri_off + prim, t = S.tmat[tri];
    if (min3(b.x, b.y, 1.0f - b.x - b.y) < 1.0f / float(64u << (2u * ((t >> 12) & 7u)))) return false;      // (tie.rs: rim)
    if (!(t & 0x8000u)) return true;
    // marked: only near the other triangle (tie.rs: cells)
    device const uint* W = reinterpret_cast<device const uint*>(S.tmat);
    uint c = W[S.F->tie_cells + tri], k = c & 7u;
    if (k == 0u) return false;
    uint2 q = min(uint2(b * float(1u << k)), (1u << k) - 1u);
    uint i = q.y << k | q.x;
    return !(W[S.F->tie_bits + (c >> 3) + (i >> 5)] >> (i & 31u) & 1u);
}
// (no bool in a ray's payload: with two of them, kernels that ask nothing else of a ray than its closest hit lost values of their own, whole samples went black)
struct TieP { constant Frame* F; float t; uint inst, prim; packed_float2 b; uint front, clear; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_tie(FN_ARGS, ray_data TieP& p [[payload]]) {
    Scn S = scene_of(p.F);
    uint gi = S.gobj[S.tbase[iid] + gid];
    bool c = tie_clear(S, gi, pr, b), clear = p.clear;
    if ((c && !clear) || (c == clear && (t < p.t || (t == p.t && (gi < p.inst || (gi == p.inst && pr < p.prim)))))) { p.t = t; p.inst = gi; p.prim = pr; p.clear = c; p.b = b; p.front = front; }
    return false;
}
inline void tiebreak(instance_acceleration_structure as, thread const Scn& S, float3 o, float3 d, float tmin, float tmax, uint mask, bool clear, thread Hit& h) {
    COUNT(7);
    float dt = 1e-6f * (h.t + abs(o.x) + abs(o.y) + abs(o.z));   // the rounding of a hit point
    TieP p = { S.F, h.t, h.inst, h.prim, h.bary, h.front, clear };
    each_hit(as, S.F->rays.tie, ray(o, d, max(tmin, h.t - dt), min(tmax, h.t + dt)), mask, p);
    h.t = p.t; h.inst = p.inst; h.prim = p.prim; h.bary = p.b; h.front = p.front;
}
// Does a hit this close lie in its triangle's plane? On slivers (37.5 m x 9 mm, the street's top) the hardware sometimes reports a hit
// that is not there, 4 mm off the plane, and only in some processes, as the BVH falls out: one scene's light had two values.
#define FALSE_NEAR 1e-2f
inline bool false_hit(thread const Scn& S, float3 o, float3 d, thread const Hit& h) {
    GInst I = S.inst[h.inst]; GMesh M = S.mesh[I.mesh];
    uint ib = M.idx_off + h.prim * 3;
    float3 a = xf_point(I, S.pos[M.vtx_off + S.idx[ib]]), b = xf_point(I, S.pos[M.vtx_off + S.idx[ib + 1]]), c = xf_point(I, S.pos[M.vtx_off + S.idx[ib + 2]]);
    float3 n = normalize(cross(b - a, c - a));
    return abs(dot(o + d * h.t - a, n)) > 1e-3f;       // (a real one is off by roundings, 1e-5 m)
}
// A mirror ray goes straight through panes. It asks here whether a triangle of an object with panes is solid, within the one walk (before: a new ray behind every face of a
// pane, four a mirror image in some test shots). d: the ray; `trace_closest` asks again of the hit that is found
struct SolidP { constant Frame* F; packed_float3 d; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_solid(FN_ARGS, ray_data SolidP& p [[payload]]) {
    Scn S = scene_of(p.F);
    Hit h; h.ok = true; h.cov = 1.0f; h.inst = S.gobj[S.tbase[iid] + gid]; h.prim = pr; h.bary = b; h.front = front; h.t = t;
    return coverage(S, h, p.d, true) > 0.5f;
}
inline Isect::result_type closest_ray(thread const Isect& it, instance_acceleration_structure as, thread const Scn& S, ray r, uint mask, bool solid) {
    if (!solid) return it.intersect(r, as, mask);
    Isect s; s.assume_geometry_type(geometry_type::triangle); s.force_opacity(forced_opacity::none); s.accept_any_intersection(false);
    SolidP p = { S.F, r.direction };
    return s.intersect(r, as, mask, S.F->rays.solid, p);
}
inline bool closest(thread const Isect& it, instance_acceleration_structure as, thread const Scn& S, float3 o, float3 d, float tmin, float tmax, uint mask, thread Hit& h, bool solid = false) {
    COUNT((mask & (M_CAM_OPAQUE | M_CAM_TRANSP)) ? 3 : (mask & (M_IND_OPAQUE | M_IND_TRANSP)) ? 4 : 6);
    auto res = closest_ray(it, as, S, ray(o, d, tmin, tmax), mask, solid);
    if (res.type == intersection_type::none) return false;
    h.t = res.distance; h.inst = S.gobj[S.tbase[res.instance_id] + res.geometry_id]; h.prim = res.primitive_id;
    h.bary = res.triangle_barycentric_coord; h.front = res.triangle_front_facing;
    for (int k = 0; k < 4 && h.t < FALSE_NEAR && false_hit(S, o, d, h); ++k) {
        res = closest_ray(it, as, S, ray(o, d, h.t + 1e-6f, tmax), mask, solid);
        if (res.type == intersection_type::none) return false;
        h.t = res.distance; h.inst = S.gobj[S.tbase[res.instance_id] + res.geometry_id]; h.prim = res.primitive_id;
        h.bary = res.triangle_barycentric_coord; h.front = res.triangle_front_facing;
    }
    if (fl(*S.F) & F_NO_TIEBREAK) return true;
    bool clear = tie_clear(S, h.inst, h.prim, h.bary);
#ifdef ZN_COUNT
    if (S.inst[h.inst].mat_count & 0x40000000u) COUNT(5); else if (S.tmat[S.mesh[S.inst[h.inst].mesh].tri_off + h.prim] & 0x8000u) COUNT(9);
#endif
    if (!clear || (fl(*S.F) & F_TIE_ALL)) tiebreak(as, S, o, d, tmin, tmax, mask, clear, h);
    return true;
}

// the closest hit whose coverage is above thr (thr 0: any visible layer, its coverage in h.cov; thr > 0: treated
// as solid, h.cov = 1). Up to 64 rejected layers are walked.
Hit trace_closest(instance_acceleration_structure as, thread const Scn& S, float3 o, float3 d, float tmin, float tmax, uint mask, float thr) {
    Isect it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    it.accept_any_intersection(false);
    Hit h; h.ok = false; h.t = tmax; h.cov = 0.0f;
    COLD_TEST(tmin)
    for (int k = 0; k < 64; ++k) {
        if (!closest(it, as, S, o, d, tmin, tmax, mask, h, thr == 0.5f)) return h;
        float c = coverage(S, h, d, thr > 0.0f);
        if (c > thr) { h.ok = true; h.cov = thr > 0.0f ? 1.0f : c; return h; }
        tmin = h.t * 1.00002f + 1e-5f;
    }
    h.ok = false;
    return h;
}

#ifdef ZN_BEND
float3 bend_shadow(thread const Scn& S, thread const Hit& h, float3 d);
#endif
// what one layer lets through of a shadow ray (or, m_opaque else, of another ray)
inline float3 shadow_layer(thread const Scn& S, thread const Hit& h, float3 d, bool shadow_ray) {
    GInst I = S.inst[h.inst]; GMesh M = S.mesh[I.mesh];
    GMat m = S.mat[mat_index(S, I, M, h.prim)];
#ifdef ZN_BEND
    if (shadow_ray && bends(S, h.inst, h.prim)) return bend_shadow(S, h, d);
#endif
    float a = 1.0f;
    if (m.flags & MF_GRAPH) return (m.flags & (shadow_ray ? MF_SH_ALPHA : MF_ALPHA)) ? layer_behind(S, I, M, m, h, d) : float3(0.0f);
    if (shadow_ray ? (m.flags & MF_SH_ALPHA) != 0 : (m.flags & MF_ALPHA) != 0) {
        a = shadow_ray ? m.sh_alpha : m.alpha;
        if (m.tex_alpha >= 0) {
            float4 tv = tex_s(S, m.tex_alpha, hit_uv(S, M, h.prim, h.bary), -6.0f);
            a *= (m.flags & MF_ALPHA_FROM_A) ? tv.a : tv.r;
        }
        if (m.alpha_mode == 1) a = a >= 0.5f ? 1.0f : 0.0f;
    }
    float f0 = (m.ior - 1.0f) / (m.ior + 1.0f); f0 *= f0;
    return (1.0f - a) + a * (m.transmission * (1.0f - f0) * m.base_color.rgb);
}
struct PaneP { constant Frame* F; packed_float3 d; packed_int3 sum; uint dark; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_pane(FN_ARGS, ray_data PaneP& p [[payload]]) {
    Scn S = scene_of(p.F);
    Hit h; h.ok = true; h.cov = 1.0f; h.inst = S.gobj[S.tbase[iid] + gid]; h.prim = pr; h.bary = b; h.front = front; h.t = t;
    float3 T = shadow_layer(S, h, p.d, true);
    if (max3(T.x, T.y, T.z) < 1e-4f) { p.dark = 1u; return true; }
    p.sum = p.sum + int3(rint(log2(max(T, 1e-6f)) * 65536.0f));
    return false;
}
// light transmitted along a ray: opaque any-hit first, then the transparent layers (alpha, glass) one by one.
// F_SH_ONEWALK (the pictures, not the light): one closest-hit walk over both masks instead (stops at the first opaque hit).
#define F_SH_ONEWALK 262144u
float3 transmittance(instance_acceleration_structure as, thread const Scn& S, float3 o, float3 d, float tmax, uint m_opaque, uint m_transp) {
    COLD_TEST(tmax)
    COUNT(m_opaque != M_SH_OPAQUE ? 2 : tmax == INFINITY ? 0 : 1);
    if ((fl(*S.F) & F_ONCE) && (fl(*S.F) & F_SH_ONEWALK) && m_opaque == M_SH_OPAQUE) {
        // One walk for both. Only panes are marked as not opaque (render.rs), so the hardware stops at any wall by itself and calls `fn_pane` for a pane, in any order.
        // (One walk, not three where a pane is met: to anything at all, to a wall, and through the panes.) The product is summed as whole numbers of 1/65536 of an octave, so
        // the order, which differs between processes, does not show in the last bit
        intersector<triangle_data, instancing> all;
        all.assume_geometry_type(geometry_type::triangle); all.force_opacity(forced_opacity::none); all.accept_any_intersection(true);
        PaneP p = { S.F, d, int3(0), 0u };
        if (all.intersect(ray(o, d, 0.0f, tmax), as, m_opaque | m_transp, S.F->rays.pane, p).type != intersection_type::none) return float3(0.0f);
        float3 T = exp2(float3(int3(p.sum)) / 65536.0f);
        return max3(T.x, T.y, T.z) < 1e-4f ? float3(0.0f) : T;
    }
    Isect it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    bool one = (fl(*S.F) & F_SH_ONEWALK) != 0;
    if (!one) {
        it.accept_any_intersection(true);
        ray r(o, d, 0.0f, tmax);
        if (it.intersect(r, as, m_opaque).type != intersection_type::none) return float3(0.0f);
    } else {
        // one any-hit over both masks first: nothing hit = lit (one traversal), an opaque hit = shadow; only when it
        // stops at a transparent layer does the closest-hit walk below run
        it.accept_any_intersection(true);
        ray r(o, d, 0.0f, tmax);
        auto res = it.intersect(r, as, m_opaque | m_transp);
        if (res.type == intersection_type::none) return float3(1.0f);
        uint gi = S.gobj[S.tbase[res.instance_id] + res.geometry_id];
        GInst I0 = S.inst[gi]; GMesh M0 = S.mesh[I0.mesh];
        GMat m0 = S.mat[mat_index(S, I0, M0, res.primitive_id)];
        bool sh = (m_opaque == M_SH_OPAQUE);
#ifdef ZN_BEND
        bool transp = bends(S, gi, res.primitive_id) || m0.transmission > 0.0f || (sh ? (m0.flags & MF_SH_ALPHA) != 0 : (m0.flags & MF_ALPHA) != 0);
#else
        bool transp = m0.transmission > 0.0f || (sh ? (m0.flags & MF_SH_ALPHA) != 0 : (m0.flags & MF_ALPHA) != 0);
#endif
        if (!transp) return float3(0.0f);
        COUNT(5);
        // (which of the two an any-hit stops at may differ between processes, so the opaque test is made in full)
        if (it.intersect(r, as, m_opaque).type != intersection_type::none) return float3(0.0f);
    }
    if ((fl(*S.F) & F_ONCE) && m_opaque == M_SH_OPAQUE) {
        // Every pane in one walk, in any order (before: a new ray and a tiebreak per pane). The product is summed as whole
        // numbers of 1/65536 of an octave, so the order, which differs between processes, does not show in the last bit
        COUNT(6);
        PaneP p = { S.F, d, int3(0), 0u };
        each_hit(as, S.F->rays.pane, ray(o, d, 0.0f, tmax), m_transp, p);
        if (p.dark) return float3(0.0f);
        float3 T = exp2(float3(int3(p.sum)) / 65536.0f);
        return max3(T.x, T.y, T.z) < 1e-4f ? float3(0.0f) : T;
    }
    it.accept_any_intersection(false);
    float3 T = float3(1.0f);
    float tmin = 0.0f;
    bool shadow_ray = (m_opaque == M_SH_OPAQUE);
    for (int k = 0; k < 32; ++k) {
        Hit h;
        if (!closest(it, as, S, o, d, tmin, tmax, m_transp, h)) return T;
        GInst I = S.inst[h.inst]; GMesh M = S.mesh[I.mesh];
        GMat m = S.mat[mat_index(S, I, M, h.prim)];
        float a = 1.0f;
#ifdef ZN_BEND
        if (shadow_ray && bends(S, h.inst, h.prim)) { T *= bend_shadow(S, h, d); if (max3(T.x, T.y, T.z) < 1e-4f) return float3(0.0f); tmin = h.t * 1.00002f + 1e-5f; continue; }
#endif
        if (m.flags & MF_GRAPH) {
            if (!(m.flags & (shadow_ray ? MF_SH_ALPHA : MF_ALPHA))) return float3(0.0f);
            T *= layer_behind(S, I, M, m, h, d);
            if (max3(T.x, T.y, T.z) < 1e-4f) return float3(0.0f);
            tmin = h.t * 1.00002f + 1e-5f;
            continue;
        }
        if (shadow_ray ? (m.flags & MF_SH_ALPHA) != 0 : (m.flags & MF_ALPHA) != 0) {
            a = shadow_ray ? m.sh_alpha : m.alpha;
            if (m.tex_alpha >= 0) {
                float4 tv = tex_s(S, m.tex_alpha, hit_uv(S, M, h.prim, h.bary), -6.0f);
                a *= (m.flags & MF_ALPHA_FROM_A) ? tv.a : tv.r;
            }
            if (m.alpha_mode == 1) a = a >= 0.5f ? 1.0f : 0.0f;
        }
        // thin glass: (1 - F) at normal incidence, tinted by the base colour
        float f0 = (m.ior - 1.0f) / (m.ior + 1.0f); f0 *= f0;
        float3 pass_glass = m.transmission * (1.0f - f0) * m.base_color.rgb;
        T *= (1.0f - a) + a * pass_glass;
        if (max3(T.x, T.y, T.z) < 1e-4f) return float3(0.0f);
        tmin = h.t * 1.00002f + 1e-5f;
    }
    return T;
}

inline float2 equirect_uv(float3 d) {
    float u = -atan2(d.y, d.x) / (2.0f * PI) + 0.5f;
    float v = atan2(d.z, length(d.xy)) / PI + 0.5f;
    return float2(u, 1.0f - v);
}

struct Surf { float3 P, N, Ng; float2 uv; float3 base; float metallic, rough, transmission, ior, spec, bsdf; float3 emission; float lod_uv; bool haze; int slot_rho, slot_em; uint lobe; bool graph; float3 behind;
#ifdef ZN_BEND
    bool bend; uint gflags; float3 sigma;
#endif
};

// how a ray sees the graphs: fp = the ray's width at the hit; eye.w = 1: the haze reads the distance to eye.xyz (Blender's View
// Distance: from the camera, whatever the ray), 0: no haze (the light cache: haze between a surface and the camera is no
// light in the scene).
struct Look { float fp; float4 eye; };
Surf surface(thread const Scn& S, Hit h, float3 d, float cone_len, Look look) {
    GInst I = S.inst[h.inst]; GMesh M = S.mesh[I.mesh];
    uint ib = M.idx_off + h.prim * 3;
    uint i0 = M.vtx_off + S.idx[ib], i1 = M.vtx_off + S.idx[ib + 1], i2 = M.vtx_off + S.idx[ib + 2];
    float b1 = h.bary.x, b2 = h.bary.y, b0 = 1.0f - b1 - b2;
    float3 p0 = S.pos[i0], p1 = S.pos[i1], p2 = S.pos[i2];
    Surf s;
    s.P = xf_point(I, b0 * p0 + b1 * p1 + b2 * p2);
    float3 e1 = xf_dir(I, p1 - p0), e2 = xf_dir(I, p2 - p0);
    float3 ng = cross(e1, e2);
    float wa = length(ng);
    s.Ng = wa > 0.0f ? ng / wa : float3(0, 0, 1);
    float3 n = b0 * float3(S.nrm[i0]) + b1 * float3(S.nrm[i1]) + b2 * float3(S.nrm[i2]);
    s.N = normalize(xf_nrm(I, n));
    if (!all(isfinite(s.N))) s.N = s.Ng;
    if (dot(s.N, s.Ng) < 0.0f) s.N = -s.N;              // normals flipped against the winding: follow the winding
    float2 t0 = S.uv[i0], t1 = S.uv[i1], t2 = S.uv[i2];
    s.uv = b0 * t0 + b1 * t1 + b2 * t2;
    float2 du1 = t1 - t0, du2 = t2 - t0;
    float ua = abs(du1.x * du2.y - du1.y * du2.x);
    float cosv = max(abs(dot(d, s.Ng)), 0.15f);
    float fp = cone_len * S.F->pixel_angle / cosv;          // world footprint of a pixel at the hit
    s.lod_uv = log2(max(fp * sqrt(ua / max(wa, 1e-12f)), 1e-12f));
    if (!h.front) { s.Ng = -s.Ng; s.N = -s.N; }

    GMat m = S.mat[mat_index(S, I, M, h.prim)];
    s.base = m.base_color.rgb;
    if (m.tex_base >= 0) s.base *= tex_s(S, m.tex_base, s.uv, s.lod_uv).rgb;
    s.metallic = m.metallic;
    if (m.tex_metal >= 0) s.metallic *= tex_s(S, m.tex_metal, s.uv, s.lod_uv).b;
    s.rough = m.roughness;
    if (m.tex_rough >= 0) s.rough *= tex_s(S, m.tex_rough, s.uv, s.lod_uv).g;
    s.transmission = m.transmission; s.ior = m.ior; s.spec = m.specular; s.bsdf = m.bsdf;
    s.lobe = LOBE_PRINCIPLED; s.graph = false; s.behind = float3(0.0f);
    s.slot_rho = m.slot_rho; s.slot_em = m.slot_em;
    s.haze = (m.flags & MF_HAZE) != 0;
    s.emission = m.emission.rgb;
    if (m.flags & MF_GRAPH) {
        ZnCtx c = graph_ctx(S, I, M, m, h.prim, h.bary, h.front, s.P, s.N, s.Ng, d, look.fp, look.eye.w > 0.0f ? length(s.P - look.eye.xyz) : 0.0f);
        c.bump = look.eye.w > 0.0f;
        ZnSurface z;
        graph_surface(c, m.zfunc, S.par + m.zpar, z);
        s.graph = true; s.haze = false;        // the haze is part of the graph
        s.behind = saturate(z.behind); s.emission = z.emission;
        s.lobe = m.zlobe;
        s.base = max(z.base, 0.0f); s.bsdf = z.bsdf; s.metallic = saturate(z.metallic); s.rough = saturate(z.rough);
        s.spec = max(z.spec, 0.0f); s.transmission = saturate(z.transmission); s.ior = max(z.ior, 1.0f);
        if (m.zlobe == LOBE_DIFFUSE) { s.base = max(z.diffuse, 0.0f); s.bsdf = 1.0f; s.metallic = 0.0f; s.spec = 0.0f; s.rough = 1.0f; s.transmission = 0.0f; }
        else if (m.zlobe == LOBE_GLOSSY) { s.base = max(z.glossy, 0.0f); s.bsdf = 1.0f; s.metallic = 1.0f; s.spec = 0.0f; s.rough = saturate(z.glossy_rough); s.transmission = 0.0f; }
        else if (all(isfinite(z.N))) s.N = z.N;
#if defined(ZN_IMAGES) && !defined(ZN_NO_BEND) // (not in scenes without pictures, whose results stay as they were)
        // a bumped normal must not mirror the view into the surface itself: it is turned towards the face until the mirrored ray just clears it
        float3 mr = reflect(d, s.N); float up = dot(mr, s.Ng);
        if (s.metallic > 0.5f && up < 0.02f) s.N = normalize(normalize(mr + s.Ng * (0.02f - up)) - d);   // metal only: other surfaces need this normal for their diffuse light
#endif
    }
    if (m.tex_emission >= 0) s.emission *= tex_s(S, m.tex_emission, s.uv, s.lod_uv).rgb;
    if (m.tex_normal >= 0 && m.normal_strength > 0.0f) {
        float r = du1.x * du2.y - du1.y * du2.x;
        if (abs(r) > 1e-12f) {
            float3 T = (e1 * du2.y - e2 * du1.y) / r;
            float3 B = (e2 * du1.x - e1 * du2.x) / r;
            float3 N = s.N;
            T = T - N * dot(N, T);
            float tl = length(T);
            if (tl > 1e-12f) {
                T /= tl;
                float sgn = dot(cross(N, T), B) < 0.0f ? -1.0f : 1.0f;
                float3 Bv = cross(N, T) * sgn;
                float3 tn = tex_s(S, m.tex_normal, s.uv, s.lod_uv).rgb * 2.0f - 1.0f;
                float3 nm = normalize(T * tn.x + Bv * tn.y + N * tn.z);
                float3 nn = normalize(mix(N, nm, m.normal_strength));
                if (all(isfinite(nn))) s.N = nn;
            }
        }
    }
    if (dot(s.N, s.Ng) < 0.0f) s.N = normalize(s.N - s.Ng * (dot(s.N, s.Ng) * 1.01f));
#ifdef ZN_BEND
    s.bend = s.transmission > 0.0f && bends(S, h.inst, h.prim); s.gflags = uint(m.flags); s.sigma = (m.flags & MF_ABSORB) ? m.base_color.rgb : float3(0.0f);
#endif
    return s;
}
#ifdef ZN_BEND
struct Bent { float3 R, D, r, t; float half_w; };       // the mirrored and the bent ray, what each carries (all that comes in: 1), and the half width of the lobe rough glass gives
// u: two numbers for rough glass; wide: the ray is spread already. Then the same two numbers serve again, turned round, so that both faces throw the ray the same way (and each a
// little less, 0.8): with 16 samples two numbers can be spread evenly, four cannot. gid: so few samples would show as so many shifted images, so the pixels of a 4 x 4 block take others
inline Bent bend_at(thread const Surf& s, bool front, float3 d, float2 u, bool wide, uint2 gid) {
    Bent b; float3 N = s.N; if (dot(N, d) > -1e-4f) N = s.Ng;
    float a = 0.8f * s.rough * s.rough; b.half_w = 0.5f * a;
    if (a > 1e-4f) {
        // (within a pixel the 16 numbers stay as evenly spread as they are: a pixel moves them by up to a quarter of the way to the next one)
        uint2 g = uint2((0xd8u >> (2u * (gid.x & 3u))) & 3u, (0xd8u >> (2u * (gid.y & 3u))) & 3u);
        u = fract(u + (float2(g) + 0.5f) / 16.0f);
        float th = atan(a * sqrt(u.x / max(1.0f - u.x, 1e-3f))), ph = 2.0f * PI * u.y + (wide ? PI : 0.0f);
        float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
        float3 H = normalize(t * (sin(th) * cos(ph)) + cross(N, t) * (sin(th) * sin(ph)) + N * cos(th));
        if (dot(H, d) < -1e-3f) N = H;
    }
    float eta = front ? 1.0f / s.ior : s.ior;      // the side it comes from over the other one
    float F = fresnel_dielectric(dot(N, d), 1.0f / eta);
    b.R = reflect(d, N); if (dot(b.R, s.Ng) <= 0.0f) b.R = reflect(d, s.Ng);
    b.D = refract(d, N, eta); if (dot(b.D, b.D) < 0.5f) { b.D = refract(d, s.Ng, eta); F = 1.0f; }
    if (dot(b.D, s.Ng) >= -1e-4f) b.D = dot(b.D, b.D) < 0.5f ? d : normalize(b.D - s.Ng * (dot(b.D, s.Ng) + 1e-3f));
    bool tinted = (s.gflags & (MF_TINTED | MF_NO_MIRROR)) != 0u;
    b.r = (s.gflags & MF_NO_MIRROR) ? float3(0.0f) : F * (tinted ? s.base : float3(1.0f));
    b.t = (s.gflags & MF_NO_MIRROR) ? (F >= 1.0f ? float3(0.0f) : s.base) : (1.0f - F) * (tinted ? s.base : sqrt(max(s.base, 0.0f)));
    return b;
}
inline float2 bend_u(uint si, uint n) { return float2(radical_inverse(si), float(si) / float(n)); }
inline float3 beer(thread const Surf& s, bool front, float t) { return front ? float3(1.0f) : exp(-s.sigma * t); }
// what a ray that has been in glass sees of the lamps themselves, up to tmax (other rays do not see them: their light is worked out at the surfaces)
// (fat: how wide rough glass has made the ray. The lamp gets soft edges to match: a few rays would hit or miss it by chance)
inline float soft_in(float x, float half_w, float blur) { return blur < 1e-3f * half_w ? float(abs(x) <= half_w) : saturate((x + half_w) / blur + 0.5f) - saturate((x - half_w) / blur + 0.5f); }
inline float3 lamps_seen(thread const Scn& S, float3 o, float3 d, float tmax, float fat) {
    float3 L = float3(0.0f);
    for (uint i = 0; i < S.F->nlights; ++i) {
        GLight l = S.lights[i];
        if (lamp_type(l) < 1.5f) {
            float c = dot(d, l.nl.xyz); if (c >= -1e-5f) continue;
            float t = dot(l.c.xyz - o, l.nl.xyz) / c; if (t <= 0.0f || t >= tmax) continue;
            float3 q = o + d * t - l.c.xyz; float x = dot(q, l.u.xyz) / max(dot(l.u.xyz, l.u.xyz), 1e-12f), y = dot(q, l.v.xyz) / max(dot(l.v.xyz, l.v.xyz), 1e-12f);
            float w = 4.0f * fat * t, lu = length(l.u.xyz), lv = length(l.v.xyz);
            if (lamp_type(l) > 0.5f) { float ra = 0.5f * (lu + lv); L += l.rad.rgb * saturate((1.0f - sqrt(x * x + y * y)) * ra / max(w, 1e-4f * ra) + 0.5f) * (ra * ra / (ra * ra + 0.25f * w * w)); }
            else L += l.rad.rgb * soft_in(x * lu, lu, w) * soft_in(y * lv, lv, w);
        } else if (l.v.w > 0.0f && lamp_type(l) < 2.5f) {
            float3 q = l.c.xyz - o; float t = dot(q, d); if (t <= 0.0f || t >= tmax) continue;
            float w = 2.0f * fat * t, r2 = l.v.w * l.v.w + w * w;
            if (dot(q, q) - t * t < r2) L += l.rad.rgb / (PI * r2);
        }
    }
    return L;
}
#endif

#ifdef ZN_BEND
// a lamp's light goes straight through solid glass, dimmed by what each face mirrors away and by the colour: the light arrives, but it is not gathered into a bright spot (no caustics)
float3 bend_shadow(thread const Scn& S, thread const Hit& h, float3 d) {
    Surf s = surface(S, h, d, h.t, Look{ 0.0f, float4(0.0f) });
    float F = (s.gflags & MF_NO_MIRROR) ? 0.0f : fresnel_dielectric(dot(s.N, d), s.ior);
    // (a face met at a slant throws the light aside: a ball's shadow is light in the middle and dark at the rim, half as dark as a solid one's on the whole, as Cycles has it)
    float c = abs(dot(s.N, d)); F = 1.0f - (1.0f - F) * mix(1.0f, c, saturate(2.0f * (s.ior - 1.0f)));
    return s.behind + s.bsdf * s.transmission * (1.0f - F) * ((s.gflags & (MF_TINTED | MF_NO_MIRROR)) ? s.base : sqrt(max(s.base, 0.0f)));
}
#endif
// The cached irradiance (sky + one bounce) at a hit, interpolated over the triangle's grid or its vertices. Each
// point carries a validity in .w (0: buried, e.g. under the lap of the tile above or inside another solid); the
// interpolation uses only valid corners when there are any, so buried darkness never bleeds into what is seen.
// One-sided (closed) meshes store the outside only, whichever face the ray hits; open meshes store both sides.
struct Corners { uint k[3]; float w[3]; };
inline Corners cache_corners(thread const Scn& S, uint inst, uint prim, float2 bary, bool front) {
    GInst I = S.inst[inst]; GMesh M = S.mesh[I.mesh];
    float b1 = bary.x, b2 = bary.y, b0 = 1.0f - b1 - b2;
    uint cb = I.cache_base + ((M.cache_two_sided && !front) ? M.cache_half : 0u);
    uint k0, k1, k2; float w0, w1, w2;
    if (M.cache_vertex_mode) {
        uint ib = M.idx_off + prim * 3;
        k0 = cb + S.idx[ib]; k1 = cb + S.idx[ib + 1]; k2 = cb + S.idx[ib + 2];
        w0 = b0; w1 = b1; w2 = b2;
    } else {
        uint2 tr = S.ctri[M.tri_off + prim];
        int r = int(tr.y & 0xffffu);      // (the high bits: what cache_place needs)
        uint base = cb + tr.x;
        float x = clamp(b1, 0.0f, 1.0f) * float(r), y = clamp(b2, 0.0f, 1.0f) * float(r);
        int i0 = max(min(int(floor(x)), r - 1), 0), j0 = max(min(int(floor(y)), r - 1), 0);
        if (i0 + j0 > r - 1) { if (i0 > j0) i0 = r - 1 - j0; else j0 = r - 1 - i0; }
        float fx = x - float(i0), fy = y - float(j0);
        #define GIDX(i, j) (base + uint((i) * (r + 1) - ((i) * ((i) - 1)) / 2 + (j)))
        if (fx + fy <= 1.0f || i0 + j0 + 2 > r) {
            k0 = GIDX(i0, j0); k1 = GIDX(i0 + 1, j0); k2 = GIDX(i0, j0 + 1);
            w0 = 1.0f - fx - fy; w1 = fx; w2 = fy;
        } else {
            k0 = GIDX(i0 + 1, j0 + 1); k1 = GIDX(i0 + 1, j0); k2 = GIDX(i0, j0 + 1);
            w0 = clamp(fx + fy - 1.0f, 0.0f, 1.0f); w1 = 1.0f - fy; w2 = 1.0f - fx;
        }
        #undef GIDX
    }
    return Corners{ { k0, k1, k2 }, { max(w0, 0.0f), max(w1, 0.0f), max(w2, 0.0f) } };
}
float3 cache_at(thread const Scn& S, uint inst, uint prim, float2 bary, bool front, bool with_sun = false) {
    Corners q = cache_corners(S, inst, prim, bary, front);
    uint k0 = q.k[0], k1 = q.k[1], k2 = q.k[2]; float w0 = q.w[0], w1 = q.w[1], w2 = q.w[2];
    float4 c0 = float4(S.cache[k0]), c1 = float4(S.cache[k1]), c2 = float4(S.cache[k2]);
    if (with_sun) { c0.rgb += float3(S.esun[k0].rgb); c1.rgb += float3(S.esun[k1].rgb); c2.rgb += float3(S.esun[k2].rgb); }
    float v0 = w0 * fmod(c0.w, 2.0f), v1 = w1 * fmod(c1.w, 2.0f), v2 = w2 * fmod(c2.w, 2.0f);
    float sv = v0 + v1 + v2;
    if (sv > 1e-7f) return (v0 * c0.rgb + v1 * c1.rgb + v2 * c2.rgb) / sv;
    return (w0 * c0.rgb + w1 * c1.rgb + w2 * c2.rgb) / max(w0 + w1 + w2, 1e-7f);
}

// A closed shell whose two skins cross. Blue tape 2 mm thick, folded into a corner: each skin splits its twisted quads along the other diagonal, so
// the back skin comes out some mm in front of the front one, and a camera sees it from inside. The cache of a closed shell knows only its outside,
// there the dark side towards the wall: dark quads in a test shot. Two mends:
// - lit_face: what is seen from inside takes its light from the shell's outer face right behind it (within SKIN);
// - skin_lift: a grid point of that outer face lies under the other skin, in a pocket as thin as paper. Its rays start above the pocket.
#define SKIN 1e-2f     // (5.4 mm measured in the Short's UP04)
inline bool shell_of(thread const Scn& S, uint gi, uint prim, thread bool& turned) {
    uint f = S.ctri[S.mesh[S.inst[gi].mesh].tri_off + prim].y;
    turned = (f & 0x40000000u) != 0u;
    return (f & 0x80000000u) != 0u;
}
struct SkinP { constant Frame* F; float best; uint inst, own, prim; packed_float2 b; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_skin(FN_ARGS, ray_data SkinP& p [[payload]]) {
    Scn S = scene_of(p.F);
    bool turned;
    if (S.gobj[S.tbase[iid] + gid] != p.inst || pr == p.own || !front || !shell_of(S, p.inst, pr, turned) || turned) return false;
    if (t > p.best || (t == p.best && pr > p.prim)) return false;
    p.best = t; p.prim = pr; p.b = b;
    return false;
}
Hit skin_behind(instance_acceleration_structure as, thread const Scn& S, Hit h, float3 d) {
    GInst I = S.inst[h.inst]; GMesh M = S.mesh[I.mesh];
    uint ib = M.idx_off + h.prim * 3;
    float3 p0 = S.pos[M.vtx_off + S.idx[ib]], p1 = S.pos[M.vtx_off + S.idx[ib + 1]], p2 = S.pos[M.vtx_off + S.idx[ib + 2]];
    float3 n = normalize(cross(xf_dir(I, p1 - p0), xf_dir(I, p2 - p0)));
    if (!all(isfinite(n))) return h;
    if (dot(n, d) < 0.0f) n = -n;       // away from the eye
    float3 P = xf_point(I, (1.0f - h.bary.x - h.bary.y) * p0 + h.bary.x * p1 + h.bary.y * p2);
    // (from a little before: where the skins cross they are as good as in one plane, and the tie break may name the back one)
    SkinP p = { S.F, 1e20f, h.inst, h.prim, h.prim, float2(0.0f) };
    each_hit(as, S.F->rays.skin, ray(P - n * 5e-4f, n, 0.0f, SKIN), M_CAM_OPAQUE | M_IND_OPAQUE, p);
    if (p.best > 1e19f) return h;
    Hit r = h; r.prim = p.prim; r.bary = p.b; r.front = true;
    return r;
}
inline Hit lit_face(instance_acceleration_structure as, thread const Scn& S, Hit h, float3 d) {
    if (h.front || !(fl(*S.F) & F_CACHE) || S.mesh[S.inst[h.inst].mesh].cache_two_sided) return h;
    bool turned;
    if (!shell_of(S, h.inst, h.prim, turned) || turned) return h;
    return skin_behind(as, S, h, d);
}
struct LiftP { constant Frame* F; uint inst; int c; float in0; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_lift(FN_ARGS, ray_data LiftP& p [[payload]]) {
    Scn S = scene_of(p.F);
    bool turned;
    if (S.gobj[S.tbase[iid] + gid] != p.inst || !shell_of(S, p.inst, pr, turned)) return false;
    bool in = front != turned;
    p.c += in ? 1 : -1;
    if (in) p.in0 = min(p.in0, t);
    return false;
}
// how far above its face a point's rays start (eps where it lies in no pocket)
inline float skin_lift(instance_acceleration_structure as, thread const Scn& S, uint gi, uint4 pt, float3 P, float3 Ng, float eps) {
    bool turned;
    if ((pt.w & 0xffu) == 0u || (pt.z & 0x40000000u) || S.mesh[S.inst[gi].mesh].cache_two_sided || !shell_of(S, gi, pt.y, turned) || turned) return eps;
    float3 o = P + Ng * eps;
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(true);
    if (it.intersect(ray(o, Ng, 0.0f, SKIN), as, M_IND_OPAQUE).type == intersection_type::none) return eps;
    // ways into the shell less ways out of it, all along a ray: one more way in = the point lies where the shell is inside out. Asked along the normal, against it
    // and aslant: a shell with a wall left out (render.rs: `covered`; a test shot's frame chambers) looks so from one side only, and its points went into the plastic.
    float3 side = abs(Ng.z) < 0.9f ? normalize(cross(float3(0, 0, 1), Ng)) : float3(1, 0, 0);
    float in0 = 1e20f;
    for (int k = 0; k < 4; ++k) {
        float3 d = k == 0 ? Ng : k == 1 ? -Ng : normalize(Ng * (k == 2 ? 1.0f : -1.0f) + side * 0.37f + cross(Ng, side) * 0.23f);
        LiftP p = { S.F, gi, 0, 1e20f };
        each_hit(as, S.F->rays.lift, ray(o, d, 0.0f, INFINITY), M_IND_OPAQUE, p);
        if (k == 0) in0 = p.in0;
        if (p.c != 1 || in0 >= SKIN) return eps;
    }
    return 2.0f * eps + in0;
}

// Which of the first 16 lamps no light reaches here from: a bit per lamp, kept in .w of the lamps' buffer (cache_lamps; the render kernel's esun), set where
// every valid corner of the cache's grid says so
inline uint lamps_blocked(thread const Scn& S, Hit h) {      // (h: what lit_face gives)
    if (!(fl(*S.F) & F_CACHE) || (fl(*S.F) & F_LAMPS_ALL) || S.F->nlights == 0u) return 0u;
    Corners q = cache_corners(S, h.inst, h.prim, h.bary, h.front);
    uint m = 0xffffu; bool any = false;
    for (int c = 0; c < 3; ++c) if (fmod(float(S.cache[q.k[c]].w), 2.0f) > 0.5f) { m &= uint(((device const ushort4*)S.esun)[q.k[c]].w); any = true; }
    return any ? m : 0u;
}

inline float3 sky_cam(thread const Scn& S, texture2d<float> sky, float3 d) {
    if (fl(*S.F) & F_SKY) return sky.sample(smp_clamp, equirect_uv(d)).rgb * S.F->sky_strength;
    if (fl(*S.F) & F_AMBIENT) return S.F->ambient.rgb;
    return float3(0.0f);
}
// what non-camera rays see when they leave the scene
inline float3 sky_light(thread const Scn& S, texture2d<float> skyl, float3 d) {
    if (fl(*S.F) & F_AMBIENT) return S.F->ambient.rgb;
    if (fl(*S.F) & F_SKY) return skyl.sample(smp_clamp, equirect_uv(d)).rgb * S.F->sky_strength;
    return float3(0.0f);
}

// The GGX lobe's directional albedo, split over f0: Es = f0 x + y (Karis' split sum), from a table integrated at startup
// (render.rs, dfg_table: 32 x 32 over NoV and roughness, height-correlated Smith, the shader's own D and Vis). the
// curve fit used before fell to 0 for rough surfaces seen at a flat angle (roughness 0.95, NoV 0.3: 0.010 where the
// integral with the lost multiple scattering is 0.03), which made the eave a third too dark against Cycles.
#define DFG_N 32
inline float2 env_brdf(thread const Scn& S, float NoV, float rough) {
    float x = saturate(NoV) * float(DFG_N) - 0.5f, y = saturate(rough) * float(DFG_N) - 0.5f;
    x = clamp(x, 0.0f, float(DFG_N - 1)); y = clamp(y, 0.0f, float(DFG_N - 1));
    uint i = min(uint(x), uint(DFG_N - 2)), j = min(uint(y), uint(DFG_N - 2));
    float fx = x - float(i), fy = y - float(j);
    device const float2* t = S.dfg + j * DFG_N + i;
    return mix(mix(t[0], t[1], fx), mix(t[DFG_N], t[DFG_N + 1], fx), fy);
}
// light that bounces between the microfacets (lost in the single-scattering lobe), as a factor on it: 1 + f0 (1 - E) / E
inline float3 ms_gain(float3 f0, float2 eb) { return 1.0f + f0 * (1.0f / max(eb.x + eb.y, 0.05f) - 1.0f); }
inline float3 spec_albedo(float3 f0, float2 eb) { return (f0 * eb.x + eb.y) * ms_gain(f0, eb); }
// The mirror share of a rough surface, where the light around it stands in for a mirror ray. A bump or normal map can turn the normal so far that the view
// would mirror into the surface: seen at such a flat angle the share grows many times too large (blue sky in a roof's grooves). As for metal in `surface`, the normal is turned
// back until the mirrored ray just clears the face, and what part of the lobe still points into the face is left out. A surface without a bump keeps its share exactly.
#ifndef ROUGH_CUT
#define ROUGH_CUT 0.3f
#endif
inline float3 rough_albedo(thread const Scn& S, thread const Surf& s, float3 d, float3 f0, float3 Es) {
    float c = dot(s.N, s.Ng);
#ifdef ROUGH_OFF     // (a test: the share as it was)
    return Es;
#endif
    if (c > 0.9999f) return Es;
    float3 mr = reflect(d, s.N), N = s.N; float up = dot(mr, s.Ng);
    if (up < 0.02f) { N = normalize(normalize(mr + s.Ng * (0.02f - up)) - d); c = dot(N, s.Ng); }
    if (s.lobe == LOBE_PRINCIPLED) Es = min(Es, spec_albedo(f0, env_brdf(S, max(-dot(N, d), 1e-4f), s.rough)));
    return Es * (1.0f - ROUGH_CUT * sqrt(saturate(1.0f - c * c)));
}
inline float3 fresnel_schlick(float3 f0, float3 f90, float c) { float k = pow(1.0f - saturate(c), 5.0f); return f0 + (f90 - f0) * k; }
inline float3 ggx_spec(float3 N, float3 V, float3 L, float rough, float3 f0, float3 f90 = float3(1.0f)) {
    float a = max(rough * rough, 0.01f);
    float3 H = normalize(V + L);
    float NoH = saturate(dot(N, H)), NoV = max(dot(N, V), 1e-4f), NoL = max(dot(N, L), 1e-4f), VoH = saturate(dot(V, H));
    float a2 = a * a;
    float dd = NoH * NoH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (PI * dd * dd);
    float gv = NoL * sqrt(NoV * NoV * (1.0f - a2) + a2), gl = NoV * sqrt(NoL * NoL * (1.0f - a2) + a2);
    float Vis = 0.5f / max(gv + gl, 1e-6f);    // height-correlated Smith / (4 NoL NoV)
    return D * Vis * fresnel_schlick(f0, f90, VoH);
}
inline float3 tangent_dir(float3 N, float3 l) {
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
    float3 b = cross(N, t);
    return normalize(t * l.x + b * l.y + N * l.z);
}
inline float2 concentric(float2 u) {
    float a = 2.0f * u.x - 1.0f, b = 2.0f * u.y - 1.0f;
    if (a == 0.0f && b == 0.0f) return float2(0.0f);
    float r, ph;
    if (abs(a) > abs(b)) { r = a; ph = (PI / 4.0f) * (b / a); } else { r = b; ph = PI / 2.0f - (PI / 4.0f) * (a / b); }
    return r * float2(cos(ph), sin(ph));
}

// irradiance at P (normal N) from a one-sided Lambertian polygon (no shadow), exact: the polygon's form factor
// after clipping it to the point's horizon, E = L / 2 * |sum_i theta_i (N . G_i)| (Lambert's polygon formula)
// EEVEE's light threshold reproduced (--light-threshold): l.p.w = influence radius R (0: none, physical)
inline float light_window(GLight l, float3 P) {
    if (l.p.w <= 0.0f) return 1.0f;
    float x = length_squared(P - l.c.xyz) / (l.p.w * l.p.w);
    float t = saturate(1.0f - x * x);
    return t * t;
}
// base: the light that is there without this lamp. a rectangle so far away or so faint that the sum over its corners and its middle taken as a point are the same
// to 1/1000 of that light needs no corners (0: always the corners)
float3 polygon_irradiance(float3 P, float3 N, GLight l, float base = 0.0f) {
    float3 dc = P - l.c.xyz;
    if (dot(dc, l.nl.xyz) <= 0.0f) return float3(0.0f);
    float win = light_window(l, P);
    if (win <= 0.0f) return float3(0.0f);
    if (base > 0.0f && lamp_type(l) < 0.5f) {
        float up = -dot(N, dc), rim = abs(dot(N, l.u.xyz)) + abs(dot(N, l.v.xyz));
        if (up + rim <= 0.0f) return float3(0.0f);
        if (up > rim) {       // (all of it above the surface's horizon)
            float uu = length_squared(l.u.xyz), vv = length_squared(l.v.xyz), d2 = length_squared(dc);
            float3 e = l.rad.rgb * (4.0f * sqrt(uu * vv) * up * dot(dc, l.nl.xyz) / (d2 * d2) * win);
            if (max3(e.x, e.y, e.z) * (uu + vv) < 0.001f * base * d2) return e;
        }
    }
    float3 q[8];
    int nq;
    if (lamp_type(l) < 0.5f) {
        nq = 4;
        q[0] = -dc - l.u.xyz - l.v.xyz; q[1] = -dc + l.u.xyz - l.v.xyz; q[2] = -dc + l.u.xyz + l.v.xyz; q[3] = -dc - l.u.xyz + l.v.xyz;
    } else {
        // a disk (or ellipse) as the regular octagon of the same area
        nq = 8;
        const float k = 1.0539150f;   // sqrt(pi / (2 sqrt 2)): an octagon of circumradius k has the ellipse's area
        for (int i = 0; i < 8; ++i) {
            float a = float(i) * (PI / 4.0f);
            q[i] = -dc + k * (cos(a) * l.u.xyz + sin(a) * l.v.xyz);
        }
    }
    float3 r[12];
    int n = 0;
    // The same sums with each corner's dot product and unit vector computed once, and no whole-number division
    float d0 = dot(N, q[0]), da = d0;
    for (int i = 0; i < nq; ++i) {
        bool last = i + 1 == nq;
        float3 a = q[i], b = q[last ? 0 : i + 1];
        float db = last ? d0 : dot(N, b);
        if (da >= 0.0f) r[n++] = a;
        if ((da >= 0.0f) != (db >= 0.0f)) r[n++] = a + (b - a) * (da / (da - db));
        da = db;
    }
    if (n < 3) return float3(0.0f);
    float sum = 0.0f;
    float3 a0 = normalize(r[0]), a = a0;
    for (int i = 0; i < n; ++i) {
        float3 b = i + 1 == n ? a0 : normalize(r[i + 1]);
        float3 g = cross(a, b);
        float gl = length(g);
        if (gl > 1e-7f) sum += acos(clamp(dot(a, b), -1.0f, 1.0f)) * dot(N, g / gl);
        a = b;
    }
    return l.rad.rgb * (0.5f * abs(sum) * win);
}

// a lamp's corners and its middle, just inside
constant float2 LAMP_PTS[5] = { float2(0.03f, 0.03f), float2(0.97f, 0.97f), float2(0.03f, 0.97f), float2(0.97f, 0.03f), float2(0.5f, 0.5f) };
// the point of light l that a shadow ray from P aims at, for the 2D point u
inline void light_target(GLight l, float3 P, float2 u, thread float3& target) {
    if (lamp_type(l) < 1.5f) {
        float2 c = 2.0f * u - 1.0f;
        if (lamp_type(l) > 0.5f) c = concentric(u);
        target = l.c.xyz + c.x * l.u.xyz + c.y * l.v.xyz;
        return;
    }
    target = l.c.xyz;
    if (l.v.w > 0.0f) {
        float3 L = normalize(l.c.xyz - P);
        float3 t = abs(L.z) < 0.999f ? normalize(cross(float3(0, 0, 1), L)) : float3(1, 0, 0);
        float2 c = concentric(u) * l.v.w;
        target += t * c.x + cross(L, t) * c.y;
    }
}

// Direct irradiance at P from light l (diffuse), with its shadow when the light casts one. u = this sample's 2D
// point (the same for every pixel). Area: the exact unshadowed form factor times the visibility of one point on the
// light (the ratio estimator: exact where nothing blocks it). Point/spot: I cos / r^2, shadow ray to a point of the
// sphere. Ldir/Lint return the direction and the radiometric factor for the specular term (point and spot only).
float3 light_irr(instance_acceleration_structure as, thread const Scn& S, GLight l, float3 P, float3 N, float3 Ng, float eps, float2 u, thread float3& Ldir, thread float& spec_ok, float3 known, thread float3& vis, float base = 0.0f) {
    vis = float3(-1.0f);    // (nothing traced)
    spec_ok = 0.0f;
    float type = lamp_type(l);
    float3 E;
    float3 target;
    if (type < 1.5f) {
        E = polygon_irradiance(P, N, l, base);
        if (max3(E.x, E.y, E.z) <= 0.0f || l.u.w < 0.5f) return E;
    } else {
        float3 dl = l.c.xyz - P;
        float r2 = max(dot(dl, dl), 1e-8f);
        float3 L = dl * rsqrt(r2);
        float cosN = dot(N, L);
        if (cosN <= 0.0f || dot(Ng, L) <= 0.0f) return float3(0.0f);
        float m = 1.0f;
        if (type > 2.5f) {   // spot: cone with a smooth edge (blend)
            float ca = dot(-L, l.nl.xyz);
            if (any(l.u.xyz != 0.0f)) ca *= rsqrt(max(ca * ca + dot(L, l.u.xyz) * dot(L, l.u.xyz) + dot(L, l.v.xyz) * dot(L, l.v.xyz), 1e-12f));   // (stretched: an ellipse)
            if (ca <= l.nl.w) return float3(0.0f);
            if (l.rad.w > 0.0f) m = smoothstep(0.0f, 1.0f, (ca - l.nl.w) / l.rad.w);
        }
        E = l.rad.rgb * (m * cosN / r2 * light_window(l, P));
        Ldir = L; spec_ok = 1.0f;
        if (l.u.w < 0.5f) return E;
    }
    if (known.x >= 0.0f) return E * known;      // (its visibility is known: no ray)
    light_target(l, P, u, target);
    float3 o = P + Ng * eps;
    float3 dv = target - o;
    float dist = length(dv);
    if (dist <= 1e-6f) return E;
    float3 T = transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP);
    vis = T;
    return E * T;
}
inline float3 light_irr(instance_acceleration_structure as, thread const Scn& S, GLight l, float3 P, float3 N, float3 Ng, float eps, float2 u, thread float3& Ldir, thread float& spec_ok) {
    float3 vis;
    return light_irr(as, S, l, P, N, Ng, eps, u, Ldir, spec_ok, float3(-1.0f), vis);
}

// What a surface sends back at a bounce, as a diffuse reflectance: the diffuse part plus the specular albedo (left
// out before, which cost dark materials a third of their bounce: the eave 27-47 % under Cycles).
inline float3 bounce_albedo(thread const Scn& S, Surf s, float3 d) {
    if (s.lobe != LOBE_PRINCIPLED) return s.base;      // a Diffuse or Glossy closure: its colour (and weight)
    float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec;
    float2 eb = env_brdf(S, abs(dot(s.N, d)), s.rough);
    float3 f0 = mix(float3(f0d), s.base, s.metallic);
    return (1.0f - s.transmission) * (s.base * (1.0f - s.metallic) * (1.0f - spec_albedo(float3(f0d), eb).x) + spec_albedo(f0, eb));
}

// simple shading for reflection hits: emission + diffuse with the cached irradiance, the sun and the lights
// (sun: the light of the sun there is put in it, for a ray sent later, instead of being added)
struct SunAsk { float3 o, c; bool on; };
float3 shade_simple(instance_acceleration_structure as, thread const Scn& S, texture2d<float> sky, texture2d<float> skyl, float3 o, float3 d, float cone0, float3 sun_dir, float2 lu, float3 eye, float spread, thread float* far = nullptr, thread SunAsk* sun = nullptr
#ifdef ZN_BEND
                    , bool lamps = false
#endif
                    ) {
    // through thin glass (up to 8 faces: a pane's inner face reflects what lies beyond its outer face)
    float3 Tg = float3(1.0f);
    Hit h;
    Surf s;
    float tmin = 0.0f;
#ifdef ZN_BEND
    float3 Lb = float3(0.0f);
    #define DONE(x) (Lb + (x))
#else
    #define DONE(x) (x)
#endif
    for (int g = 0; ; ++g) {
        h = trace_closest(as, S, o, d, tmin, INFINITY, M_IND_OPAQUE | ((lean(*S.F) & 16u) ? M_MIR_TRANSP : M_IND_TRANSP), 0.5f);
        if (far) *far = h.ok ? h.t : 1e9f;
#ifdef ZN_BEND
        if (lamps) Lb += Tg * lamps_seen(S, o, d, h.ok ? h.t : INFINITY, spread);
#endif
        if (!h.ok) return DONE(Tg * ((fl(*S.F) & F_GLOSSY_SKY) ? sky_cam(S, sky, d) : sky_light(S, skyl, d)));
        s = surface(S, h, d, cone0 + h.t, Look{ (cone0 + h.t) * S.F->pixel_angle + h.t * spread, float4(eye, 1.0f) });
#ifdef ZN_BEND
        if (s.bend && s.transmission >= 0.5f) {
            // (one way on, the one that carries more, for both)
            Tg *= beer(s, h.front, h.t);
            if (g >= 11 || max3(Tg.x, Tg.y, Tg.z) < 1e-3f) return DONE(Tg * ((fl(*S.F) & F_CACHE) ? cache_at(S, h.inst, h.prim, h.bary, h.front) / PI : sky_light(S, skyl, d)));
            Bent b = bend_at(s, h.front, d, float2(0.0f), true, uint2(0u)); bool up = max3(b.r.x, b.r.y, b.r.z) > max3(b.t.x, b.t.y, b.t.z);
            float3 c = up ? b.r : b.t; Tg *= (s.gflags & MF_NO_MIRROR) ? c : c / max(up ? fresnel_dielectric(dot(s.N, d), h.front ? s.ior : 1.0f / s.ior) : 1.0f - fresnel_dielectric(dot(s.N, d), h.front ? s.ior : 1.0f / s.ior), 0.4f);
            float e = 1e-4f + 2e-6f * length(s.P); cone0 += h.t; lamps = lamps || spread < 0.002f; spread += b.half_w;      // (a rough mirror's 16 rays would show a lamp in the glass 16 times)
            d = up ? b.R : b.D; o = up ? s.P + s.Ng * e : s.P - s.Ng * e; tmin = 0.0f;
            continue;
        }
#endif
        if (s.transmission < 0.5f || g >= 7) break;
        float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0;
        Tg *= s.transmission * (1.0f - f0) * s.base;
        tmin = h.t * 1.00002f + 1e-5f;
    }
    if (s.graph) Tg /= max(1.0f - max3(s.behind.x, s.behind.y, s.behind.z), 0.5f);   // taken as solid (coverage above 0.5): undo its weight
    float3 diff = s.bsdf * bounce_albedo(S, s, d) / PI;
    h = lit_face(as, S, h, d);
    float3 E = (fl(*S.F) & F_CACHE) ? cache_at(S, h.inst, h.prim, h.bary, h.front) : S.F->ambient.rgb * PI;
    float eps = 1e-4f + 2e-6f * length(s.P);
    // The lamps' light in a reflection comes from the cache (one lookup; before, a shadow ray to every lamp)
    if (S.F->nlights > 0u) {
        if ((fl(*S.F) & F_CACHE) && !(fl(*S.F) & F_LAMPS_ALL)) {
            Corners q = cache_corners(S, h.inst, h.prim, h.bary, h.front);
            float3 e = float3(0.0f), e1 = float3(0.0f); float sv = 0.0f, sw = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float3 v = float3(S.esun[q.k[c]].rgb);
                float vw = q.w[c] * fmod(float(S.cache[q.k[c]].w), 2.0f);
                e += vw * v; sv += vw; e1 += q.w[c] * v; sw += q.w[c];
            }
            E += sv > 1e-7f ? e / sv : e1 / max(sw, 1e-7f);
        } else for (uint li = 0; li < S.F->nlights; ++li) if (S.lights[li].p.z < 0.5f) { float3 Ld; float so; E += light_irr(as, S, S.lights[li], s.P, s.N, s.Ng, eps, lu, Ld, so); }
    }
    float3 L = s.emission + diff * E;
    if (fl(*S.F) & F_SUN) {
        float NoL = dot(s.N, sun_dir);
        if (NoL > 0.0f && dot(s.Ng, sun_dir) > 0.0f) {
            float3 c = diff * S.F->sun_irr.rgb * NoL, from = s.P + s.Ng * eps;
            if (sun) { sun->o = from; sun->c = Tg * c; sun->on = true; }
            else L += c * transmittance(as, S, from, sun_dir, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
        }
    }
    return DONE(Tg * L);
    #undef DONE
}

inline float3 view_transform(constant Frame& F, texture3d<float> lut, float3 acc) {
    float3 c = max(acc, 0.0f);
    float3 sh;
    if (F.shaper.x == 1.0f) sh = (log2(max(c, 1e-10f) / F.shaper.w) - F.shaper.y) / (F.shaper.z - F.shaper.y);
    else if (F.shaper.x == 0.0f) sh = (c - F.shaper.y) / (F.shaper.z - F.shaper.y);
    else { c = saturate(c); sh = select(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f); }
    sh = saturate(sh);
    float3 disp = sh;
    if (fl(F) & F_LUT) disp = lut.sample(smp_clamp, (sh * (F.lut_n - 1.0f) + 0.5f) / F.lut_n).rgb;
    return saturate(disp);
}

Hit vis_hit(thread const Scn& S, uint2 id, float3 o, float3 d);
Hit vis_geom(thread const Scn& S, uint2 id, float3 o, float3 d, thread float3& Ng);
#define F_VIS 131072u        // depth 0 comes from the rasterized visibility buffer (texture 3)

#ifdef ZN_SOFT      // (its number: the scene's lamps)
#define SOFT_N uint(ZN_SOFT)
// Where a lamp is seen in part, 64 points of it, four for each sample, instead of 16: 16 give a large lamp's shadow 16 steps. The same 64 in every pixel and picture
// (an R2 sequence), so what is left of the steps stays where it is on the wall and nothing crawls
inline float2 soft_point(uint k) { return fract((float(k) + 0.5f) * float2(0.7548776662f, 0.5698402910f)); }
inline float3 soft_rays(uint si, float3 o, GLight l, instance_acceleration_structure as, thread const Scn& S) {
    float3 sum = 0.0f, tg;
    for (uint j = 0; j < 4u; ++j) {
        light_target(l, o, soft_point(si + 16u * j), tg);
        float3 dv = tg - o; float dist = length(dv);
        sum += dist > 1e-6f ? transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP) : float3(1.0f);
    }
    return 0.25f * sum;
}
#endif
// lamps seen from one surface of a pixel in the n samples so far: on = the same visibility T every time (1, or a pane's), off =
// blocked every time
struct LampSeen { uint inst; float3 P, N; uint on, off, n; half3 T[16]; };
inline bool same_T(float3 a, float3 b) { float3 d = abs(a - b); return max3(d.x, d.y, d.z) <= 0.01f; }
inline bool same_plane(float3 P, float3 N, float3 P0, float3 N0) { return dot(N, N0) > 0.98f && abs(dot(P - P0, N0)) <= 0.1f * length(P - P0) + 1e-4f; }

// one pixel, every sample shaded in full (`render` and, for the pixels the quick pass gives back, `render_list`)
// a: everything but the sun and the lamps kept beside it; b: the sun's light without its shadow (layers: the colour on the screen);
// c: up to six lamps' light without its shadow (.w: what is known of the shadow), ids: their numbers, 5 bits each (31: none)
#define Q_KEPT 6u      // lamps whose light a pixel keeps apart from the rest, by whose shadows it may yet change
struct QPix { float4 a, b; half4 c[Q_KEPT]; uint ids, rays, sun, pad; };       // ids: the lamps, 5 bits each (31: none); rays: what `quick_shade` knows of their rays, 5 bits each; sun: 1 + how many of the four see it (0: not known)
struct Four { thread const uint* si; float3 sum, lo, hi; uint hash; bool even; bool one, sun; float3 sc, o, N; uint inst, lon, loff; };   // (lon, loff: lamps known to be seen, or not to count, at its first hit; one: a single sample; its sun light is left to the caller)     // four samples only, and how they agree
inline uint nth_bit(uint m, uint k) { for (; k > 0u; --k) m &= m - 1u; return ctz(m); }
// NS = how many samples one call shades at most (16: `render`, four null; 4: `quick_layers`; 1: `render_list`, one
// sample a thread). The compiler then knows `four` and `one`, leaves out what the caller never reaches, and the per-sample arrays are as long as needed.
template <int NS>
void shade_full(uint2 gid, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, device const GLight* lights,
                device uchar4* out8, device float4* outf, device float4* accum, texture2d<float> sky, texture2d<float> skyl, texture3d<float> lut, texture2d_array<uint> vis, thread Four* four = nullptr) {
    uint many = F.nsamples;
    uint pi = gid.y * F.width + gid.x;
    float3 acc = float3(0.0f);
    // The sun's penumbra: the first hits' sun light is kept aside (unshadowed), then one test ray per sample goes
    // to the sun's rim, 16 points round it (a chord between two misses at most 0.2 % of the disc). All test rays agree: fully lit or fully shaded, done. Else the pixel is in a
    // penumbra (or on an edge): 4 more rays per sample, 64 directions in all. The directions are the same for every
    // pixel, so nothing crawls, and 64 steps are below one 8-bit level each on roof tiles.
    if (NS == 16) four = nullptr;
    float3 sc[NS], so3[NS], stT[NS]; uint sidx[NS]; uint sI[NS]; float3 sN[NS]; uint sn = 0;
    // The lamps' shadows at the first hits: a pixel whose samples lie on one even surface tests each lamp with five rays,
    // from samples spread over the pixel to the lamp's corners and middle.
    // All free, or all blocked where the light cache says so too: no more rays to that lamp. Else, and on every edge: one ray per sample, as before.
    // Surfaces behind a layer or beside an edge learn the same from their first five samples (render.rs puts those first whose
    // points lie nearest the lamps' corners and middle).
    LampSeen seen[3]; uint met[3] = { 0u, 0u, 0u }, nseen = 0u;
#ifdef ZN_SOFT
    // the first matt surface of each sample: its place, the lamps' light on it without shadow and what one ray to each found, by surface (LampSeen's number)
    // (small numbers: with 2.5 KB a thread instead of 0.6 the room took a third longer)
    packed_float3 fo[NS]; packed_half3 fW[NS * SOFT_N]; uint fT[NS * SOFT_N]; uchar fg[NS];
    for (uint k = 0; k < uint(NS); ++k) fg[k] = 9;
#endif
    uint lit = 0u;       // lamps seen although the cache calls them blocked
    half3 lamp_T[16];
    uint lamp_off = 0u, lamp_on = 0u, lamp_inst = 0xffffffffu;
    float3 lamp_P = float3(0.0f), lamp_N = float3(0.0f);
    if (!four && (fl(F) & F_VIS) && F.nlights > 0u && many >= 8u && !(fl(F) & (F_LAMPS_ALL | F_DBG_TRAVERSAL | F_DBG_PRIMARY | F_SHOW_CACHE))) {
        float3 tp[5]; bool even = true; uint bl = 0u;
        for (uint k = 0; k < 5u && even; ++k) {
            uint si = k * (F.nsamples - 1u) / 4u;
            constant SampleP& sp = SP[si];
            float2 px = float2(gid) + 0.5f + sp.jit.xy;
            float3 d = normalize(sp.cam_fwd.xyz + (px.x / float(F.width) - 0.5f) * sp.cam_x.xyz + (0.5f - px.y / float(F.height)) * sp.cam_y.xyz), Ng = float3(0.0f);
            Hit h = vis_geom(S, vis.read(gid, si).xy, sp.cam_pos.xyz, d, Ng);
            if (!h.ok) { even = false; break; }
            float3 P = sp.cam_pos.xyz + d * h.t;
            if (k == 0u) { lamp_inst = h.inst; lamp_P = P; lamp_N = Ng; bl = lamps_blocked(S, lit_face(as, S, h, d)); }
            else even = h.inst == lamp_inst && same_plane(P, Ng, lamp_P, lamp_N);
            tp[k] = P + Ng * (1e-4f + 2e-6f * length(P));
        }
        if (!even) lamp_inst = 0xffffffffu;
        else for (uint li = 0; li < min(F.nlights, 16u); ++li) {
            GLight l = lights[li];
            if (l.p.z > 0.5f || l.u.w < 0.5f || (lamp_type(l) < 1.5f && dot(lamp_P - l.c.xyz, l.nl.xyz) <= 0.0f)) continue;
            bool hint = li < 16u && ((bl >> li) & 1u);
            bool off = hint, on = true; float3 T0 = float3(0.0f);    // (five blocked rays alone are no proof: a slit may show the lamp's middle)
            for (uint k = 0; k < 5u && (off || on); ++k) {
                float3 o = tp[k], target;
                light_target(l, o, LAMP_PTS[k], target);
                float3 dv = target - o; float dist = length(dv);
                float3 T = dist > 1e-6f ? transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP) : float3(1.0f);
                off = off && max3(T.x, T.y, T.z) <= 1e-3f; if (k == 0u) T0 = T; else on = on && same_T(T, T0);
            }
            if (off) lamp_off |= 1u << li; else if (on && !(fl(F) & F_ONCE) && max3(T0.x, T0.y, T0.z) > 1e-3f) { lamp_on |= 1u << li; lamp_T[li] = half3(T0); }
        }
    }
    if (four) { four->lo = 1e9f; four->hi = -1e9f; four->hash = 0u; four->even = true; }
    bool one = NS == 1;
    uint nrun = one ? 1u : four ? 4u : many;
    for (uint run = 0; run < nrun; ++run) {
        uint si = four ? four->si[run] : run, trail = 1u;
        constant SampleP& sp = SP[si];
        uint sn0 = sn;
        bool check = si % 6u == 0u;      // (four samples: the first asks the lamps the light cache calls blocked, and the others where it sees one)
        float2 px = float2(gid) + 0.5f + sp.jit.xy;
        float sx = px.x / float(F.width) - 0.5f, sy = 0.5f - px.y / float(F.height);
        float3 d = normalize(sp.cam_fwd.xyz + sx * sp.cam_x.xyz + sy * sp.cam_y.xyz);
        float3 o = sp.cam_pos.xyz;
        if (sp.lens.w > 0.0f) {      // thin lens: aim at the focus plane through a point on the aperture
            float3 fp = o + d * (sp.lens.w / max(dot(d, sp.cam_z.xyz), 1e-4f));
            o += sp.lens.xyz;
            d = normalize(fp - o);
        }
        // (four samples only: each pixel of a 2 x 2 block looks at other parts of the sun and of the lamps, so that a step shows)
        uint sh = four && !one ? 4u * run + (gid.x & 1u) + 2u * (gid.y & 1u) : si;
        float3 sun_dir = SP[sh].sun.xyz;
        float3 L = float3(0.0f), T = float3(1.0f);
        float tmin = F.clip_start, cone0 = 0.0f, first_t = -1.0f;
        bool first_haze = false;
#ifdef ZN_BEND
        bool bent = false; float fat = 0.0f;      // (its way was bent; how wide rough glass has made it)
#endif
        uint in_pane = 0xffffffffu;
        float3 mN = 0.0f, mP = 0.0f, mL = 0.0f; float mr = -1.0f, mfar = 0.0f;      // The last pane's mirror image
        if (fl(F) & F_DBG_TRAVERSAL) {
            Hit h = (fl(F) & F_VIS) ? vis_hit(S, vis.read(gid, si).xy, o, d) : trace_closest(as, S, o, d, tmin, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.0f);
            acc += h.ok ? float3(fract(h.t)) : float3(0.0f);
            continue;
        }
        for (int depth = 0; depth < 16; ++depth) {
            Hit h = (depth == 0 && (fl(F) & F_VIS)) ? vis_hit(S, vis.read(gid, si).xy, o, d) : trace_closest(as, S, o, d, tmin, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.0f);
            if (four) trail = trail * 2654435761u + (h.ok ? h.inst + 2u : 1u) * (h.front ? 1u : 3u);
#ifdef ZN_BEND
            if (bent) L += T * lamps_seen(S, o, d, h.ok ? h.t : INFINITY, fat);
#endif
            if (!h.ok) { L += T * sky_cam(S, sky, d); break; }
            if ((fl(F) & F_DBG_ID) && si == 0u && depth == 0) outf[pi] = float4(float(h.inst), float(h.prim), h.t, 1.0f);
            float cone = cone0 + h.t;
#ifdef ZN_BEND
            cone += h.t * fat / F.pixel_angle;
#endif
            Surf s = surface(S, h, d, cone, Look{ cone * F.pixel_angle, float4(sp.cam_pos.xyz, 1.0f) });
#ifdef ZN_BEND
            if (s.bend) T *= beer(s, h.front, h.t);
#endif
            if (first_t < 0.0f) { first_t = cone; first_haze = s.haze; }
            float a = h.cov;
            float3 V = -d;
            float NoV = max(dot(s.N, V), 1e-4f);
            float3 behind = s.graph ? s.behind : float3(1.0f - a);     // what goes straight through, coloured
            if (s.graph) a = 1.0f;             // a graph's closures carry their weights
            if (s.lobe == LOBE_GLOSSY) {
                // leaving a pane that was entered in front of it: the light mirrored between its two faces, summed
                // (parallel faces: 1 + r^2 + r^4 ..., r the glossy reflection inside)
                if (!h.front && in_pane == h.inst) {
                    float r = max3(s.base.x, s.base.y, s.base.z), k = 1.0f / max(1.0f - r * r, 0.05f);
                    behind *= k; s.base *= behind;    // what is mirrored up leaves through the front face
                    in_pane = 0xffffffffu;
                } else in_pane = h.front ? h.inst : 0xffffffffu;
            }
            float3 Ts = T * a;                 // this layer's share; `behind` of T goes on behind it
            float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec;
            float3 f0 = mix(float3(f0d), s.base, s.metallic), f90 = float3(1.0f);
            float2 eb = env_brdf(S, NoV, s.rough);
            float3 Es = spec_albedo(f0, eb), msg = ms_gain(f0, eb);
            float dspec = 1.0f - spec_albedo(float3(f0d), eb).x;
            if (s.lobe != LOBE_PRINCIPLED) {   // Glossy: the colour at every angle; Diffuse: no highlight at all
                f90 = f0; Es = f0; msg = float3(1.0f / max(eb.x + eb.y, 0.05f)); dspec = 1.0f;
            }
            float opaque = 1.0f - s.transmission;
            float3 diffw = s.base * (1.0f - s.metallic) * opaque * dspec;
            float eps = 1e-4f + 2e-6f * length(s.P);
            L += Ts * s.emission;
            float3 Tb = Ts * s.bsdf;           // the BSDF's share (emission and transparency are the rest)
            if (fl(F) & F_DBG_PRIMARY) { L += T * s.base; break; }
            if (fl(F) & F_SHOW_CACHE) { Hit c = lit_face(as, S, h, d); L += T * ((fl(F) & F_CACHE) ? cache_at(S, c.inst, c.prim, c.bary, c.front) : 0.0f) / PI; break; }
            if (fl(F) & F_SUN) {
                float NoL = dot(s.N, sun_dir);
                bool seen_sun = NoL > 0.0f && dot(s.Ng, sun_dir) > 0.0f;
#ifdef ZN_BEND
                if (s.bend && !h.front) seen_sun = false;
#endif
                if (seen_sun && (fl(F) & F_ONCE)) {        // A pane glints only near the mirror direction: no ray for less than a tenth of a level
                    float rs = max(s.rough, 0.08f);
                    float3 c = Tb * F.sun_irr.rgb * NoL * (diffw / PI + opaque * msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90) + s.transmission * ggx_spec(s.N, V, sun_dir, rs, float3(f0d)));
                    seen_sun = max3(c.x, c.y, c.z) > 1e-4f;
                }
                if (seen_sun) {
                    bool pen = depth == 0 && !(fl(F) & (F_DBG_NOSHADOW | F_SUN16));
                    float3 Tsh = (fl(F) & F_DBG_NOSHADOW) ? float3(1.0f) : (pen ? float3(1.0f) : transmittance(as, S, s.P + s.Ng * eps, sun_dir, INFINITY, M_SH_OPAQUE, M_SH_TRANSP));
                    if (pen) {
                        float rs = max(s.rough, 0.08f);
                        float3 brdf = diffw / PI + opaque * msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90);
                        if (s.transmission > 0.0f) brdf += s.transmission * ggx_spec(s.N, V, sun_dir, rs, float3(f0d));
                        sc[sn] = Tb * F.sun_irr.rgb * NoL * brdf; so3[sn] = s.P + s.Ng * eps; sidx[sn] = si; sI[sn] = h.inst; sN[sn] = s.Ng; sn++;
                        Tsh = float3(0.0f);
                    }
                    if (max3(Tsh.x, Tsh.y, Tsh.z) > 0.0f) {
                        float rs = max(s.rough, 0.08f);
                        float3 brdf = diffw / PI + opaque * msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90);
                        if (s.transmission > 0.0f) brdf += s.transmission * ggx_spec(s.N, V, sun_dir, rs, float3(f0d));   // the sun's glint on glass
                        L += Tb * F.sun_irr.rgb * Tsh * NoL * brdf;
                    }
                }
            }
            Hit hc = lit_face(as, S, h, d);
            float3 E = (fl(F) & F_CACHE) ? cache_at(S, hc.inst, hc.prim, hc.bary, hc.front) : F.ambient.rgb * PI;
            float3 El = float3(0.0f);
            // the lamps' classes hold for the samples on the tested surface; behind a layer, the cache's blocked lamps are left out
            bool known = depth == 0 && h.inst == lamp_inst && same_plane(s.P, s.Ng, lamp_P, lamp_N);
            uint bl = 0u, off = lamp_off, on = known ? lamp_on : 0u, m = 3u, ms = 3u;
            if (!known && F.nlights > 0u) {
                bl = lamps_blocked(S, hc);
                off = check ? 0u : bl & ~lit;
                if (!(fl(F) & F_LAMPS_ALL)) {
                    for (m = 0u; m < nseen && !(seen[m].inst == h.inst && same_plane(s.P, s.Ng, seen[m].P, seen[m].N)); ++m) {}
                    if (m == nseen && nseen < 3u) seen[nseen++] = LampSeen{ h.inst, s.P, s.Ng, 0u, 0xffffffffu, 0u, {} };
#ifdef ZN_SOFT
                    if (NS == 16 && fg[si] == 9u) {} else
#endif
                    if (m < 3u && seen[m].n >= 5u) { on = (fl(F) & F_ONCE) ? 0u : seen[m].on; off = seen[m].off & bl; ms = m; m = 3u; }
                }
            }
            // (a layer that shows less than 1/300 of its colour, a ghost before it fades in, is not lit by the lamps)
            float3 wd = Tb * max(diffw, Es);
#ifdef ZN_SOFT
            bool keep = NS == 16 && fg[si] == 9u && max3(diffw.x, diffw.y, diffw.z) > 0.0f; uint grp = m;
            if (keep) { fg[si] = uchar(grp); fo[si] = s.P + s.Ng * eps; for (uint k = 0; k < SOFT_N; ++k) fT[si * SOFT_N + k] = 0u; }
#endif
            uint n_on = one && depth == 0 ? four->lon : 0u, n_off = one && depth == 0 ? four->loff : 0u;
            for (uint li = 0; li < (max3(wd.x, wd.y, wd.z) > 0.003f || (fl(F) & F_LAMPS_ALL) ? F.nlights : 0u); ++li) {
                if (lights[li].p.z > 0.5f || (li < 16u && ((off >> li) & 1u) && !((n_on >> li) & 1u))) continue;   // in the cache, or no light from it here
                // (only point lamps glint; a mirror or a pane without a diffuse part gets nothing from the others)
                if ((fl(F) & F_ONCE) && lamp_type(lights[li]) < 1.5f && max3(diffw.x, diffw.y, diffw.z) <= 0.0f) continue;
                if ((n_off >> li) & 1u) continue;
                float3 Ld; float so; float3 vis;
                bool nb = (n_on >> li) & 1u, have = nb || (li < 16u && ((on >> li) & 1u));
                float3 e = light_irr(as, S, lights[li], s.P, s.N, s.Ng, eps, SP[sh].lsmp.xy, Ld, so, nb ? float3(1.0f) : have ? float3(ms < 3u ? seen[ms].T[li] : lamp_T[li]) : float3(-1.0f), vis);
                if (m < 3u && li < 16u && vis.x >= 0.0f) {
                    uint bit = 1u << li; bool lit_now = max3(vis.x, vis.y, vis.z) > 1e-3f;
                    if (lit_now) seen[m].off &= ~bit;
                    if (!((met[m] >> li) & 1u)) { met[m] |= bit; seen[m].T[li] = half3(vis); if (lit_now) seen[m].on |= bit; }
                    else if (!same_T(vis, float3(seen[m].T[li]))) seen[m].on &= ~bit;
                }
                if (li < 16u && ((bl >> li) & 1u) && max3(e.x, e.y, e.z) > 0.0f) lit |= 1u << li;
#ifdef ZN_SOFT
                if (keep && li < SOFT_N && vis.x >= 0.0f) {
                    float3 Lq, vq; float sq; float3 u = min3(vis.x, vis.y, vis.z) > 0.01f ? e / vis : light_irr(as, S, lights[li], s.P, s.N, s.Ng, eps, float2(0.5f), Lq, sq, float3(1.0f), vq);
                    fT[si * SOFT_N + li] = pack_float_to_unorm4x8(float4(vis, 1.0f)); fW[si * SOFT_N + li] = half3(min(u * Tb * diffw / PI, 6e4f));
                }
#endif
                if (one && !nb && li < 16u && ((bl >> li) & 1u)) e *= 16.0f / 3.0f;      // a lamp the cache calls blocked: only samples 0, 6, 12 look
                El += e;
                if (so > 0.0f && opaque > 0.0f && max3(e.x, e.y, e.z) > 0.0f) L += Tb * opaque * msg * e * ggx_spec(s.N, V, Ld, max(s.rough, 0.08f), f0, f90);
            }
            if (m < 3u) seen[m].n++;
            L += Tb * diffw * (E + El) / PI;
            if (opaque > 0.0f && s.lobe != LOBE_DIFFUSE) {
                float3 Lenv;
                // A mirror image that counts less than 1/250 is not traced (the light around instead); one below 1/12 (paint,
                // plastic, brick seen from the front) in every second sample, for two
                float3 wr = Tb * opaque * Es; float wm = (fl(F) & F_LAMPS_ALL) ? 1.0f : max3(wr.x, wr.y, wr.z), two = 1.0f;
                if (s.rough < F.spec_rough_trace && wm < 0.08f && wm > 0.004f && many >= 8u && (!four || one)) two = (si & 1u) ? 0.0f : 2.0f;
                if (two == 0.0f) Lenv = float3(0.0f);
                else if (s.rough < F.spec_rough_trace && !(fl(F) & F_DBG_NOREFL) && wm > 0.004f) {
                    // The faces of a window's panes mirror the same view: one ray for those a glass thickness apart, when it looks far (a gasket near by needs its own)
                    bool pane = s.lobe == LOBE_GLOSSY && (fl(F) & F_ONCE);
                    if (pane && mr == s.rough && dot(mN, s.N) > 0.99999f && length(s.P - mP) < min(0.012f, 0.001f * mfar)) Lenv = mL;
                    else {
                    float ar = max(s.rough * s.rough, 1e-4f);
                    float u1 = sp.jit.w, u2 = sp.sun.w;
                    float th = atan(ar * sqrt(u1 / max(1.0f - u1, 1e-6f))), ph = 2.0f * PI * u2;
                    float3 Hh = tangent_dir(s.N, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th)));
                    float3 R = reflect(d, Hh);
                    if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.N);
                    Lenv = shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, cone, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, 0.5f * ar, &mfar);
                    if (pane) { mN = s.N; mP = s.P; mr = s.rough; mL = Lenv; }
                    }
                } else {
                    Lenv = E / PI; wr = Tb * opaque * rough_albedo(S, s, d, f0, Es);
                }
                L += wr * Lenv * two;
            }
            float3 Tn = T * behind;
            bool through = max3(behind.x, behind.y, behind.z) > 0.0f;
#ifdef ZN_BEND
            if (s.bend) {
                Bent b = bend_at(s, h.front, d, bend_u(si, many), fat > 0.0f, gid); float3 w = Tb * s.transmission, side = w * b.r;
                if (max3(b.t.x, b.t.y, b.t.z) > 0.0f || max3(behind.x, behind.y, behind.z) > 0.0f) {
                    if (max3(side.x, side.y, side.z) > 1e-3f) L += side * shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, b.R, cone, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, fat + b.half_w, nullptr, nullptr, true);
                    w *= b.t; o = s.P - s.Ng * eps;
                    if (max3(behind.x, behind.y, behind.z) > 0.0f) {      // (a half clear one: some samples go straight on)
                        float p = max3(w.x, w.y, w.z), q = max3(Tn.x, Tn.y, Tn.z); p /= max(p + q, 1e-6f);
                        if (fract(float(si) * 0.61803399f + 0.31f) < p) { d = b.D; Tn = w / p; } else Tn /= 1.0f - p;
                    } else { d = b.D; Tn = w; }
                } else { d = b.R; Tn = side; o = s.P + s.Ng * eps; }
                if (max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
                if (depth == 15) { L += Tn * E / PI; break; }      // (shut in: what light there is round it)
                fat += b.half_w; bent = true; T = Tn; tmin = 0.0f; cone0 = cone;
                continue;
            }
#endif
            if (s.transmission > 0.0f) {
                float Fr = fresnel_dielectric(NoV, s.ior);
                float3 R = reflect(d, s.N);
                if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.Ng);
                L += Tb * s.transmission * Fr * shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, cone, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, 0.0f);
                Tn += Tb * s.transmission * (1.0f - Fr) * s.base;
                through = true;
            }
            if (!through || max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
            T = Tn;
            // thin layers: go on straight behind this one
            o = s.P - s.Ng * eps; tmin = 0.0f; cone0 = cone;
        }
        if ((fl(F) & F_HAZE) && first_t > 0.0f && first_haze) {
            float fac = (1.0f - exp(-first_t / F.haze_dist)) * F.haze.w;
            L = mix(L, F.haze.rgb, fac);
            if (sn > sn0) sc[sn0] *= 1.0f - fac;
#ifdef ZN_SOFT
            if (NS == 16 && fg[si] != 9u) for (uint k = 0; k < SOFT_N; ++k) fW[si * SOFT_N + k] = half3(fW[si * SOFT_N + k]) * half(1.0f - fac);
#endif
        }
        if (!all(isfinite(L))) L = float3(0.0f);
        acc += L;
        if (four) {
            if (run == 0u) four->hash = trail; else if (four->hash != trail) four->even = false;
            four->lo = min(four->lo, L); four->hi = max(four->hi, L);
        }
        if (one) {
            four->sun = sn > 0u; four->sum = acc;
            if (sn > 0u) { four->sc = sc[0]; four->o = so3[0]; four->N = sN[0]; four->inst = sI[0]; }
            return;
        }
        if (sn > 0 && ((run & 15u) == 15u || run + 1 == nrun)) {
            float3 lo = float3(1e9f), hi = float3(-1e9f);
            for (uint k = 0; k < sn; ++k) {
                stT[k] = transmittance(as, S, so3[k], SP[four ? 4u * k + (gid.x & 1u) + 2u * (gid.y & 1u) : sidx[k]].sunt.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                lo = min(lo, stT[k]); hi = max(hi, stT[k]);
            }
            bool mixed = any(hi - lo > 0.02f) || (fl(F) & F_SUNREF);
            if (four) { if (mixed) four->even = false; mixed = false; }
            for (uint k = 0; k < sn; ++k) {
                float3 T = stT[k];
                if (mixed) {
                    T = float3(0.0f);
                    for (uint j = 0; j < 4; ++j) T += transmittance(as, S, so3[k], SP[sidx[k]].sun4[j].xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                    T *= 0.25f;
                }
                float3 c = sc[k] * T;
                if (all(isfinite(c))) { acc += c; }
            }
            sn = 0;
        }
    }
    if (four) { four->sum = acc / 4.0f; return; }
#ifdef ZN_SOFT
    // a lamp that some samples of a surface see and others do not: four more rays from each of them instead of the one
    if (NS == 16) for (uint li = 0; li < min(F.nlights, SOFT_N); ++li) {
        float lo[4] = { 9.0f, 9.0f, 9.0f, 9.0f }, hi[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
        for (uint k = 0; k < nrun; ++k) if (fg[k] < 4 && fT[k * SOFT_N + li]) { float t = unpack_unorm4x8_to_float(fT[k * SOFT_N + li]).y; lo[fg[k]] = min(lo[fg[k]], t); hi[fg[k]] = max(hi[fg[k]], t); }
        for (uint k = 0; k < nrun; ++k) {
            if (fg[k] > 3 || !fT[k * SOFT_N + li] || hi[fg[k]] - lo[fg[k]] < 0.02f) continue;
            float3 c = float3(half3(fW[k * SOFT_N + li])) * (soft_rays(k, float3(fo[k]), lights[li], as, S) - unpack_unorm4x8_to_float(fT[k * SOFT_N + li]).rgb);
            if (all(isfinite(c))) acc += c;
        }
    }
#endif
    if (fl(F) & F_ACCUM) { accum[pi] += float4(acc, 0.0f); return; }
    acc /= float(F.nsamples);
    if ((fl(F) & F_EXR) && !(fl(F) & F_DBG_ID)) outf[pi] = float4(acc, 1.0f);
    out8[pi] = uchar4(uchar3(rint(view_transform(F, lut, acc) * 255.0f)), 255);
}

