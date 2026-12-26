// What is read from the scene's buffers at a hit: places and directions from an object's space to the world's, the material's number, pictures, vertex attributes, and how much
// of the surface covers what lies behind it. In: the scene and a hit. Out: the values `surface` (14) builds a material from. Called at every hit of every ray.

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
// The normal a mirror image uses. A normal map, a bump or the smooth shading of a coarse mesh can turn the normal so far that the view would mirror into the surface: the share then
// grows towards a full mirror. It is turned back towards the face, in the plane of the two, until the mirrored ray leaves the face at a height of 0.01. That is what Cycles draws (asked as a
// black box: 9 view heights, 336 normals each, at most 0.01 degrees off). The diffuse light keeps the bent normal. Where nothing is turned N comes back bit for bit.
inline float3 shine_normal(float3 N, float3 Ng, float3 d) {
    float vz = -dot(d, Ng), h = min(0.01f, vz);
    if (dot(reflect(d, N), Ng) >= h - 1e-4f || vz <= 0.0f) return N;     // (a hair less: a normal that was turned already stays, rounding must not turn it once more in some samples)
    float3 X = N - Ng * dot(N, Ng); float l = length(X); if (l < 1e-5f) return N;
    // half way between the look back (vx, vz) and the mirrored ray (sqrt(..), h), both of one length: their sum points there, no angles needed
    X /= l; float vx = -dot(d, X);
    return normalize(X * (vx + sqrt(max(vx * vx + vz * vz - h * h, 0.0f))) + Ng * (vz + h));
}
// what of a turned mirror's lobe still points into the face is left out
inline float shine_cut(float3 Nm, float3 N, float3 Ng) { return all(Nm == N) ? 1.0f : 1.0f - 0.3f * sqrt(saturate(1.0f - dot(Nm, Ng) * dot(Nm, Ng))); }
// what of the stored light of the face reaches a bent normal: a part of the half sky it looks at lies below the face
inline float sky_share(float3 N, float3 Ng) { return 0.5f + 0.5f * saturate(dot(N, Ng)); }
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
