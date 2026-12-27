// Reevee's kernels begin here. The numbered files are one text for the compiler, in the order of their numbers (README.md in this folder tells the way of a picture through them).
// This one holds the records the Rust side fills in (types.rs, scene.rs: the same bytes in the same order): the frame, a sample, a mesh, an object, a material, a lamp.
// Nothing runs here.
// ZN_PART: 1 = the pictures' library, 2 = the light's (compiled side by side), not set: both. World space: Blender's (metres, Z up).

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
struct SampleP { float4 cam_pos, cam_fwd, cam_x, cam_y, jit, sun, lsmp, lens, cam_z, sunt, sun4[4], sun16[16]; };
// a light: c.w = type (0 rectangle, 1 disk, 2 point, 3 spot), u.w = shadow, v.w = radius (point, spot),
// nl = emitting direction (area normal, spot axis), nl.w = cos of the spot's half angle, rad = radiance (area) or
// intensity (point, spot), rad.w = the spot's blend width in cos units, p.x = linear slot (-1: none), p.y = area
struct GLight { float4 c, u, v, nl, rad, p; };
#ifdef ZN_RECTS      // (all lamps of the scene are rectangles)
inline float lamp_type(GLight) { return 0.0f; }
#else
inline float lamp_type(GLight l) { return l.c.w; }
#endif
