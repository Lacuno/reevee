// The rays. `trace_closest` finds what a ray meets first, the same in every run even where two faces lie at one distance. `transmittance` follows a shadow ray and gives the share of
// light that comes through panes and half clear things. In: a ray and which kinds of objects it sees (its mask). Used by all kernels that look at the scene.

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
