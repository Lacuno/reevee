// When things move, most points keep their light. `cache_touch` finds the others: it sends each point's own rays against the changed objects alone, before and after the change.
// In: the points and both states. Out: a byte a point, which passes must run again for it. Runs once for each stage of light that differs from the shot's key stage.

// Does a change reach a cache point? The point's own fixed directions (cache_dir, the very rays its passes trace) are
// traced against the changed objects alone, in the key stage (as_old) and in this frame (as_new); as_rest = everything
// that did not change. Result bits: 1 = its sky light or validity changes (pass 0), 2 = its bounce rays meet a change
// (pass 1), 4 = the direct sun or a lamp on it changes (esun). Not a bound but a test: a ray that meets the same
// surface in both states, or whose changed hit lies behind an unchanged opaque surface, changes nothing.
#define M_CHANGED 64u       // instance mask bit: the object's materials changed (set beside its indirect bits)
struct TouchP { float4 lo, hi;     // the box of the changed triangles; lo.w = how far along a bounce ray they are looked for; hi.w = the part of a point's rays that must meet them (0: one ray is enough)
    uint k0, k1, any_tr, any_mat; };
inline bool apart(float a, float b) { return abs(a - b) > 1e-4f * (1.0f + min(a, b)); }
#if ZN_PART != 1
kernel void cache_touch(uint gid [[thread_position_in_grid]],
                        instance_acceleration_structure as_rest [[buffer(0)]],
                        device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]],
                        device const uint* idx [[buffer(4)]], device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]],
                        constant Frame& F [[buffer(13)]], constant TouchP& T [[buffer(14)]],
                        instance_acceleration_structure as_old [[buffer(15)]], instance_acceleration_structure as_new [[buffer(16)]],
                        instance_acceleration_structure as_both [[buffer(3)]],
                        device const uint4* pts [[buffer(17)]], constant uint2& range [[buffer(19)]],
                        device const uint2* ctri [[buffer(11)]], device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],      // (as_rest's)
                        device const GLight* lights [[buffer(22)]], device const half4* key0 [[buffer(12)]], device uchar* out [[buffer(18)]], device const uint* sel [[buffer(27)]]) {
    gid += range.x;
    if (gid >= range.y) return;
    gid = sel[gid];      // (the points something looks up, cache_need; out is 0 for the others)
    uint4 pt = pts[gid];
    if (pt.x == 0xffffffffu) return;
    // A copy follows its point (render.rs adds it to the lists)
    if (F.coarse != 0u && !(pt.x & PT_SEEN) && (pt.x & PT_COPY) && fmod(float(key0[copy_of(gid, pt)].w), 2.0f) > 0.5f) return;
    GInst I = inst[PT_INST(pt.x)]; GMesh M = mesh[I.mesh];
    float3 P, N, Ng; float spacing;
    cache_point(I, M, pt, pos, nrm, idx, F.near_max, P, N, Ng, spacing);
    if (!all(isfinite(N))) return;
    if (!all(isfinite(Ng))) Ng = N;
    Scn S = { pos, nrm, nullptr, idx, nullptr, mesh, inst, nullptr, nullptr, nullptr, ctri, nullptr, &F, tbase, gobj, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u };
    float eps = skin_lift(as_rest, S, PT_INST(pt.x), pt, P, Ng, 2e-4f + 4e-6f * length(P));     // (a changed object's own points: render.rs)
    float3 lo = T.lo.xyz, hi = T.hi.xyz;
    uint bits = 0;
    // the validity rays (32 a side, 0.5 m), both sides: the point may turn over
    float3 gap = max(max(lo - P, P - hi), 0.0f);
    if (dot(gap, gap) < 0.26f) {
        for (int side = 0; side < 2 && !bits; ++side) {
            float3 n = side ? -N : N, ng = side ? -Ng : Ng;
            float3 t = abs(n.z) < 0.999f ? normalize(cross(float3(0, 0, 1), n)) : float3(1, 0, 0), b = cross(n, t);
            float3 o = P + ng * eps;
            for (uint k = 0; k < 32u; ++k) {
                float3 d = cache_dir(k, 32, t, b, n);
                if (dot(d, ng) <= 0.0f || !ray_box(o, d, lo, hi, 0.5f) || hit_t(as_both, o, d, 0.5f, M_IND_OPAQUE, true) == FAR) continue;
                if (apart(hit_t(as_old, o, d, 0.5f, M_IND_OPAQUE, false), hit_t(as_new, o, d, 0.5f, M_IND_OPAQUE, false))) { bits = 1u; break; }
            }
        }
    }
    if (float(key0[gid].w) >= 2.0f) { N = -N; Ng = -Ng; }
    float3 o = P + Ng * eps;
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0), b = cross(N, t);
    cache_turn(gid, pt, F, t, b);
    // (the rays of a big cell start all over it. A change that close may open or close one of those spots: then all is computed anew)
    CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, Ng, eps, spacing);
    float R = cs.on ? 0.5f * (length(cs.A) + length(cs.B)) + eps : 0.0f;
    if (cs.on) {
        if (dot(gap, gap) < (R + cs.up) * (R + cs.up)) for (uint k = 0; k < SPOTS && (bits & 3u) != 3u; ++k) {
            float3 v = cell_off(cs, k);
            if (spot_open(as_old, cs, v) != spot_open(as_new, cs, v)) bits |= 3u;
        }
    }
    // the box wholly behind the surface: no ray of the half space can meet it
    if (dot(select(lo, hi, Ng > 0.0f) - P, Ng) > 0.0f) {
        for (int set = 0; set < 2; ++set) {
            uint K = cache_nrays(set ? T.k1 : T.k0, uint(set), pt, F), bit = set ? 2u : 1u;
            if (bits & bit) continue;
            // (also for what no camera sees. Without it the dark end of a brace beside a glowing part kept the key stage's
            // light: the unseen wood round it did, and one sample in four groups of 128 points missed it)
            // (sky seen through a new gap matters at any distance: in a dark room one ray is much of the light)
            float reach = set ? T.lo.w : FAR;
            // (a bounce that one ray in 128 sees is under 1 %. a point close to the camera has four times the rays for a smooth picture; whether
            // anything changed for it a quarter of them tells as well as at any other point)
            uint step = set ? (F.coarse != 0u ? 2u : 1u) : (pt.z & 0x80000000u) ? CLOSE_RAYS(0u) : 1u;
            uint least = uint(T.hi.w * float(K / step)), met = 0u;
            for (uint k = 0; k < K; k += step) {
                float3 d = cache_dir(k, K, t, b, N);
                if (dot(d, Ng) <= 0.0f || (cs.on && !ray_box(P, d, lo - R, hi + R, reach))) continue;      // (first the cheap test: from anywhere in the cell)
                if (cs.on) o = cell_spot(as_rest, cs, k) + Ng * eps;
                if (!ray_box(o, d, lo, hi, reach)) continue;
                // most rays end here: they meet no changed triangle, or an unchanged opaque one first (for the sky light: any)
                float t0 = hit_t(as_both, o, d, reach, M_IND_OPAQUE | M_IND_TRANSP, set == 0);
                if (t0 == FAR || hit_t(as_rest, o, d, set == 0 ? FAR : t0, M_IND_OPAQUE, true) < FAR) continue;
                float a = hit_t(as_old, o, d, FAR, M_IND_OPAQUE, false), c = hit_t(as_new, o, d, FAR, M_IND_OPAQUE, false);
                float m = min(a, c), ta = FAR, tc = FAR, tm = FAR;
                bool mat = false, tr = false;
                if (T.any_tr) {
                    ta = hit_t(as_old, o, d, m, M_IND_TRANSP, false); tc = hit_t(as_new, o, d, m, M_IND_TRANSP, false);
                    tr = apart(ta, tc) || (T.any_mat && min(ta, tc) < FAR);
                }
                if (T.any_mat && set) {
                    tm = min(hit_t(as_old, o, d, FAR, M_CHANGED, false), hit_t(as_new, o, d, FAR, M_CHANGED, false));
                    mat = tm < FAR && tm <= m * 1.0001f + 1e-4f;
                }
                if (set == 0) {
                    if ((tr || (a < FAR) != (c < FAR)) && ++met > least) { bits |= bit; break; }
                } else if (apart(a, c) || tr || mat) {
                    if (hit_t(as_rest, o, d, min(m, min3(ta, tc, tm)), M_IND_OPAQUE, true) == FAR && ++met > least) { bits |= bit; break; }
                }
            }
        }
    }
    o = P + Ng * eps;
    // (the rays to small bright surfaces, every fourth)
    uint met = 0u, least = uint(T.hi.w * float((F.hot & 0xffffu) / 4u));
    if (pt.x & PT_SEEN) for (uint q = gid & 3u; q < (F.hot & 0xffffu) && !(bits & 2u); q += 4u) {
        GLight l = lights[(F.hot >> 16) + q];
        float3 dv = l.c.xyz - o; float dist = length(dv) * 0.9999f - 2e-4f; float3 d = normalize(dv);
        if (dist <= 0.0f || dot(N, d) <= 0.0f || dot(Ng, d) <= 0.0f || !ray_box(o, d, lo, hi, dist)) continue;
        uint m = M_IND_OPAQUE | M_IND_TRANSP;
        if (hit_t(as_both, o, d, dist, m, true) == FAR) continue;
        bool a = hit_t(as_old, o, d, dist, m, true) < FAR, c = hit_t(as_new, o, d, dist, m, true) < FAR;
        if ((a != c || (T.any_tr && a)) && hit_t(as_rest, o, d, dist, M_IND_OPAQUE, true) == FAR && ++met > least) bits |= 2u;
    }
    // the direct sun and the lamps the bounce passes look up
    if (fl(F) & F_SUN) {
        float3 d = F.sun_dir.xyz;
        if (dot(N, d) > 0.0f && dot(Ng, d) > 0.0f && ray_box(o, d, lo, hi, FAR)) {
            uint m = M_SH_OPAQUE | M_SH_TRANSP;
            float a = hit_t(as_old, o, d, FAR, m, false), c = hit_t(as_new, o, d, FAR, m, false);
            if (((a < FAR) != (c < FAR) || (T.any_tr && (a < FAR))) && hit_t(as_rest, o, d, FAR, M_SH_OPAQUE, true) == FAR) bits |= 4u;
        }
    }
    uint hsh = gid * 0x9E3779B9u; hsh ^= hsh >> 16; hsh *= 0x85EBCA6Bu; hsh ^= hsh >> 13;
    float2 sh = float2(float(hsh & 0xffffu), float(hsh >> 16)) * (1.0f / 65536.0f);
    for (uint li = 0; li < F.nlights && !(bits & 4u); ++li) {
        GLight l = lights[li];
        if (l.p.z > 0.5f || l.u.w < 0.5f) continue;
        float3 lc = l.c.xyz - o; float ld = length(lc);
        float lr = lamp_type(l) < 1.5f ? length(l.u.xyz) + length(l.v.xyz) : l.v.w;
        if (dot(Ng, lc) < -lr || !ray_box(o, lc / max(ld, 1e-6f), lo - lr, hi + lr, ld + lr)) continue;
        for (uint q = 0; q < 2u; ++q) {
            // the same two points on the lamp as cache_pass
            float3 target;
            light_target(l, P, fract(sh + float2(0.7548776662f, 0.5698402910f) * float(q)), target);
            float3 dv = target - o; float dist = length(dv) * 0.9999f; float3 d = normalize(dv);
            uint m = M_SH_OPAQUE | M_SH_TRANSP;
            if (hit_t(as_both, o, d, dist, m, true) == FAR) continue;
            float a = hit_t(as_old, o, d, dist, m, false), c = hit_t(as_new, o, d, dist, m, false);
            if (((a < FAR) != (c < FAR) || (T.any_tr && (a < FAR))) && hit_t(as_rest, o, d, dist, M_SH_OPAQUE, true) == FAR) { bits |= 4u; break; }
        }
    }
    // (16 = something near by changed: nothing of the key stage's pass 0 may be kept)
    float close_by = max(0.51f, R + cs.up);
    if (bits != 0u && dot(gap, gap) < close_by * close_by) bits |= 16u;
    out[gid] = uchar(bits);
}
#endif
