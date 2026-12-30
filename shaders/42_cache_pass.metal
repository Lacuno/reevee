// Computes the light at the points, the heaviest kernel of a run. Pass 0 collects the sky, the sun and the lamps; each further pass one more bounce, read from the pass before. The directions
// are the same in every run, so the result is too. In: a list of points. Out: light a point (half4) and which lamps are blocked there. Runs at the start of a shot and wherever something changes.

#if ZN_PART != 1
#define FAR 1e20f
#define HOT_MAX 4096u      // (types.rs)
#ifndef HOT_LATER
#define HOT_LATER 4u
#endif
// how densely the places lie at a hit on a small bright surface, per m2 (by the cell of the triangle's grid; the table: render.rs, find_hot); 0: none
inline float hot_density(thread const Scn& S, device const uint* hot, thread const Hit& h) {
    uint a = hot[h.inst];
    if (a == 0xffffffffu || (a = hot[a + h.prim]) == 0u) return 0.0f;
    GMesh M = S.mesh[S.inst[h.inst].mesh];
    int r = M.cache_vertex_mode ? 1 : int(S.ctri[M.tri_off + h.prim].y & 0xffffu);
    float x = saturate(h.bary.x) * float(r), y = saturate(h.bary.y) * float(r);
    int i = min(int(x), r - 1), j = min(int(y), r - 1);
    if (i + j > r - 1) { if (i > j) i = r - 1 - j; else j = r - 1 - i; }
    int up = i + j + 2 <= r && x - float(i) + y - float(j) > 1.0f ? 1 : 0;
    return as_type<float>(hot[a + uint(j * (2 * r - j) + 2 * i + up)]);
}
inline bool ray_box(float3 o, float3 d, float3 lo, float3 hi, float tmax) {
    float3 iv = 1.0f / select(d, float3(1e-12f), abs(d) < 1e-12f);
    float3 a = (lo - o) * iv, b = (hi - o) * iv;
    float t0 = max(max3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)), 0.0f), t1 = min(min3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)), tmax);
    return t0 <= t1;
}
inline float hit_t(instance_acceleration_structure as, float3 o, float3 d, float tmax, uint mask, bool any) {
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(any);
    COUNT(9);
    auto r = it.intersect(ray(o, d, 0.0f, tmax), as, mask);
    return r.type == intersection_type::none ? FAR : r.distance;
}
// Pass 0 of a local update takes what it can from the key stage's value, which stands in cout. A point's number in the list says how:
// KEEP_FACE: nothing near by changed, so its validity and side stay. KEEP_SKY: nor does a sky ray meet the change, so only the sun and the lamps are computed.
#define KEEP_FACE 0x40000000u
#define KEEP_SKY 0x80000000u
// The light of a lamp whose strength alone changes, at strength 1: pass 1's comes first in its buffer, then what the later passes add, in turns (cache_add puts it to the first)
#define SL_AT(pass) (((pass) < 2u ? 0u : 1u + ((pass) & 1u)) * F.nslots * F.npoints)
// (OWN: a pipeline of its own for shots with such lamps. The other's code stays as it was to the letter, or the last digits move)
// GLOW (a pipeline of its own too): where glowing things are what lights a scene, each seen point sent a ray to all 1024 places on them, nine tenths of all rays, most of them to places too far
// or too flat to matter. There a point weighs all places first, by what each would give if nothing stood between (no ray), and sends F.split >> 16 rays, spread evenly over that sum.
template <bool NEW, bool OWN, bool GLOW> kernel void cache_pass(uint gid [[thread_position_in_grid]],
                       instance_acceleration_structure as [[buffer(0)]],
                       device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]],
                       device const float2* uv [[buffer(3)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                       device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* imat [[buffer(8)]],
                       device const GMat* mat [[buffer(9)]], device const TexArg* tex [[buffer(10)]], device const uint2* ctri [[buffer(11)]],
                       device const half4* cache0 [[buffer(12)]], constant Frame& F [[buffer(13)]],
                       device const uint4* pts [[buffer(17)]], device half4* cout [[buffer(18)]],
                       constant uint2& range [[buffer(19)]],
                       device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],
                       device const GLight* lights [[buffer(22)]], device const float2* dfg [[buffer(28)]], device half4* cslot [[buffer(24)]],
                       device half4* esun [[buffer(26)]], device const uint* sel [[buffer(27)]], device const half4* cache_pp [[buffer(29)]], device half4* eslot [[buffer(14)]],
                       device const float* adat [[buffer(23)]], device const uint2* atab [[buffer(25)]], constant float4* par [[buffer(30)]],
                       device float4* psum [[buffer(15)]], instance_acceleration_structure as_both [[buffer(16)]],
                       texture2d<float> skyl [[texture(1)]]) {
    // A short list of points with many rays each leaves most of the GPU idle until its slowest thread is done: there `parts`
    // threads share a point's rays, and a second run (gather) adds their sums up and finishes the point
    uint parts = NEW ? max(F.split & 0xffu, 1u) : 1u, part = 0u; bool gather = NEW && (F.split & 0x100u) != 0u, share = parts > 1u && !gather;
    if (share) { part = gid % parts; gid /= parts; }
    uint pb = gid * parts;
    gid += range.x;
    if (gid >= range.y) return;
    // A local update runs over a list of points (F.pad3 = 1); gid is then the point's index in the cache
    bool keep = false, face = false;
    if (F.pad3 & 1u) { gid = sel[gid]; keep = NEW && (gid & KEEP_SKY); face = NEW && (gid & KEEP_FACE); gid &= ~(KEEP_SKY | KEEP_FACE); }
    Scn S = { pos, nrm, uv, idx, tmat, mesh, inst, imat, mat, tex, ctri, cache0, &F, tbase, gobj, lights, dfg, esun, adat, atab, par, F.acols };
    uint4 pt = pts[gid];
    if (pt.x == 0xffffffffu) {      // an unused point of a slot (the slot holds the largest of the object's meshes)
        cout[gid] = half4(0.0h);
        if (F.pass == 0u) { esun[gid] = half4(0.0h); for (uint s = 0; s <= F.nslots; ++s) eslot[s * F.npoints + gid] = half4(0.0h); }
        for (uint s = 0; s < F.nslots; ++s) { if (OWN) cslot[SL_AT(F.pass) + s * F.npoints + gid] = half4(0.0h); else cslot[s * F.npoints + gid] = half4(0.0h); }
        return;
    }
    GInst I = inst[PT_INST(pt.x)]; GMesh M = mesh[I.mesh];
    float3 P, N, Ng;
    float spacing;
    cache_point(I, M, pt, pos, nrm, idx, F.near_max, P, N, Ng, spacing);
    if (!all(isfinite(N))) { cout[gid] = half4(0.0h); if (F.pass == 0u) esun[gid] = half4(0.0h); return; }
    if (!all(isfinite(Ng))) Ng = N;
    float eps = 2e-4f + 4e-6f * length(P);
    bool seen = !NEW || (pt.x & PT_SEEN);
    // a copy: its block's point (the computed points of the list ran before); where that one is buried and this one is not, its own light
    uint cq = gid; bool copy = !seen && (pt.x & PT_COPY);
    #define TAKE_COPY { cout[gid] = cout[cq]; \
        if (F.pass == 0u) { esun[gid] = esun[cq]; for (uint s = 0; s <= F.nslots; ++s) eslot[s * F.npoints + gid] = eslot[s * F.npoints + cq]; } \
        else for (uint s = 0; s < F.nslots; ++s) { if (OWN) cslot[SL_AT(F.pass) + s * F.npoints + gid] = cslot[SL_AT(F.pass) + s * F.npoints + cq]; else cslot[s * F.npoints + gid] = cslot[s * F.npoints + cq]; } \
        return; }
    if (copy) {
        cq = copy_of(gid, pt);
        if (fmod(float(F.pass == 0u ? cout[cq].w : cache0[cq].w), 2.0f) > 0.5f || (F.pass > 0u && fmod(float(cache0[gid].w), 2.0f) < 0.5f)) TAKE_COPY
    }
    if (!seen && F.pass > 1u && F.pass == F.last) { cout[gid] = cache0[gid]; if (OWN) for (uint s = 0; s < F.nslots; ++s) cslot[SL_AT(F.pass) + s * F.npoints + gid] = half4(0.0h); return; }
    if (NEW) eps = skin_lift(as, S, PT_INST(pt.x), pt, P, Ng, eps);
    uint K = NEW ? cache_nrays(F.nrays, F.pass, pt, F) : F.nrays * ((pt.z & 0x80000000u) ? CLOSE_RAYS(F.pass) : 1u);
    // Lights cached directly: static, unshadowed area lights (exact form factor, smooth)
    float flip = 0.0f;
    if (F.pass == 0u && face) {
        flip = cout[gid].w >= 2.0h ? 2.0f : 0.0f;
        if (flip > 0.0f) { N = -N; Ng = -Ng; }
    }
    if (F.pass == 0u) {
        // One-sided meshes: a point whose side is closed all round within 0.5 m while the other side is open faces
        // into its solid (a skin turned inside out, even where the mesh is not a clean closed shell): use the other
        // side. Then the validity: a point whose near surroundings (within the grid spacing) are mostly closed is
        // buried (under a lap, inside another solid) and never bleeds into its neighbours.
        if (!face && !M.cache_two_sided && enclosure(as, P + Ng * eps, N, Ng, 0.5f) >= 0.95f && enclosure(as, P - Ng * eps, -N, -Ng, 0.5f) <= 0.5f) {
            N = -N; Ng = -Ng; flip = 2.0f;
        }
        float3 o = P + Ng * eps;
        // (a moved point stands in the open right beside a wall: in a room's corner three sides close 3/4 of its view. It is
        // looked at over 10 cm at least, or the 6 mm between a sheet and the wool behind it would count as open)
        bool moved = pt.w > 0xffu;
        float valid = face ? fmod(float(cout[gid].w), 2.0f) : enclosure(as, o, N, Ng, bury_len(spacing, F.near_max, moved)) <= (moved ? 0.85f : 0.7f) ? 1.0f : 0.0f;
        if (copy && valid == 0.0f) TAKE_COPY
        float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
        float3 b = cross(N, t);
        if (NEW) cache_turn(gid, pt, F, t, b);
        float3 sum = float3(0.0f);
        CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, Ng, eps, spacing);
        for (uint n = part, end = (K + SPOTS - 1u) & ~(SPOTS - 1u); n < (gather || keep ? 0u : end); n += parts) {
            uint k = ray_of(n);
            if (k >= K) continue;
            float3 d = cache_dir(k, K, t, b, N);
            if (dot(d, Ng) <= 0.0f) continue;
            float3 T = transmittance(as, S, cs.on ? cell_spot(as, cs, k) + Ng * eps : o, d, INFINITY, M_IND_OPAQUE, M_IND_TRANSP);
            if (max3(T.x, T.y, T.z) > 0.0f) sum += T * sky_light(S, skyl, d);
        }
        if (share) { psum[pb + part] = float4(sum, 0.0f); return; }
        if (gather) for (uint q = 0; q < parts; ++q) sum += psum[pb + q].rgb;
        float3 Ed = float3(0.0f);
        for (uint li = 0; li < F.nlights; ++li) if (lights[li].p.z > 0.5f) Ed += polygon_irradiance(P, N, lights[li]);
        if (!keep) cout[gid] = half4(float4(sum * (PI / float(K)) + Ed, valid + flip));
        // the direct sun here, for the bounce passes' lookups (they then need no shadow ray per bounce ray)
        float3 Es = float3(0.0f);
        if (fl(F) & F_SUN) {
            float NoL = dot(N, F.sun_dir.xyz);
            if (NoL > 0.0f && dot(Ng, F.sun_dir.xyz) > 0.0f)
                Es = F.sun_irr.rgb * NoL * transmittance(as, S, o, F.sun_dir.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
        }
        // And the direct light of the traced lights (shadowed or animated area lights, point and spot lights;
        // not the linear-slot ones), two light points per light and point (a fixed R2 pair, shifted per point), for
        // the bounce passes' lookups: before, every bounce ray traced every light (31 s in a scene with 25 lights)
        // The slot after the last one keeps the lamps' own sum and which of them are blocked
        uint blocked = 0u;
        float3 Elamp = float3(0.0f), Eown = float3(0.0f);     // (several lamps in one slot: added up in full precision, rounded once)
        if (!(fl(F) & F_CACHE_SUNRAY)) {
            uint hsh = gid * 0x9E3779B9u; hsh ^= hsh >> 16; hsh *= 0x85EBCA6Bu; hsh ^= hsh >> 13;
            float2 sh = float2(float(hsh & 0xffffu), float(hsh >> 16)) * (1.0f / 65536.0f);
            uint2 spots_known = 0u, spots_free = 0u;
            for (uint li = 0; li < F.nlights; ++li) {
                GLight l = lights[li];
                if (l.p.z > 0.5f) continue;
                float3 e = float3(0.0f);
                for (uint q = 0; q < 2u; ++q) {
                    float2 u = fract(sh + float2(0.7548776662f, 0.5698402910f) * float(q));
                    float3 Ld; float so;
                    e += 0.5f * light_irr(as, S, l, P, N, Ng, eps, u, Ld, so);
                }
                // blocked: neither these two points nor the lamp's four corners send anything here
                if (seen && li < 16u && l.u.w > 0.5f && max3(e.x, e.y, e.z) <= 0.0f) {
                    bool bl = true;
                    // (where nothing near by changed, a lamp that was blocked at the key stage still is along every ray that meets no change.
                    // And no ray to where the lamp does not shine from or the face does not look to)
                    bool was = face && (uint(((device const ushort4*)eslot)[F.nslots * F.npoints + gid].w) & (1u << li));
                    bool one_side = lamp_type(l) < 1.5f;
                    #define NO_LIGHT(from, dv, dist) (dot(dv, Ng) <= 0.0f || (one_side && dot(dv, l.nl.xyz) >= 0.0f) || (was && (!ray_box(from, dv / dist, F.box_lo.xyz, F.box_hi.xyz, dist) || hit_t(as_both, from, dv / dist, dist * 0.9999f, M_SH_OPAQUE | M_SH_TRANSP, true) == FAR)))
                    for (uint q = 0; q < 4u && bl; ++q) {
                        float3 target; light_target(l, P, LAMP_PTS[q], target);
                        float3 dv = target - o; float dist = length(dv);
                        if (dist > 1e-6f && !NO_LIGHT(o, dv, dist)) { float3 T = transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP); bl = max3(T.x, T.y, T.z) <= 1e-3f; }
                    }
                    // Nor from anywhere in the cells round it. Beside the tape on a window reveal a lamp came through a slit between the
                    // points: its light was missing in whole cells, and half the pixels, whose first ray had met it, had it (a screen of dots)
                    if (cs.on) for (uint q = 0; q < 48u && bl; ++q) {
                        float3 v = 2.0f * cell_off(cs, q);
                        float3 target; light_target(l, P, fract(float2(0.5f) + float2(0.8191725134f, 0.6710436067f) * float(q)), target);
                        float3 dv = target - (o + v); float dist = length(dv);
                        if (dist <= 1e-6f || NO_LIGHT(o + v, dv, dist)) continue;
                        // (each place tested once for all lamps)
                        uint2 bit = q < 32u ? uint2(1u << q, 0u) : uint2(0u, 1u << (q - 32u));
                        if (!any((spots_known & bit) != 0u)) { spots_known |= bit; if (spot_open(as, cs, v)) spots_free |= bit; }
                        if (any((spots_free & bit) != 0u)) { float3 T = transmittance(as, S, o + v, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP); bl = max3(T.x, T.y, T.z) <= 1e-3f; }
                    }
                    #undef NO_LIGHT
                    if (bl) blocked |= 1u << li;
                }
                // A slot lamp's direct light goes to its own buffer (before: every bounce ray traced every slot lamp)
                if (l.p.x >= 0.0f) { if (OWN && F.nslots == 1u) Eown += e; else eslot[uint(l.p.x) * F.npoints + gid] = half4(float4(e, 0.0f)); } else { Es += e; Elamp += e; }
            }
        }
        if (OWN && F.nslots == 1u) eslot[gid] = half4(float4(Eown, 0.0f));
        esun[gid] = half4(float4(Es, 0.0f));
        ((device ushort4*)eslot)[F.nslots * F.npoints + gid] = ushort4(as_type<ushort3>(half3(Elamp)), ushort(blocked));
        return;
    }
    float w = cache0[gid].w;
    // A buried point (0 or 2: a bar in the concrete, the lap under a tile) counts only where all three corners of a cell are
    // buried: half the rays. No bounces at all there showed (up to 65 levels in a window frame's chambers).
    if (fmod(w, 2.0f) < 0.5f && seen) K = max(K / 2u, 8u);
    if (w >= 2.0f) { N = -N; Ng = -Ng; }
    float3 o = P + Ng * eps;
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
    float3 b = cross(N, t);
    if (NEW) cache_turn(gid, pt, F, t, b);
    // pass 1: walk through glass and alpha layers to the bounce surfaces
    float3 sum = float3(0.0f);
    float3 slot[MAX_SLOTS];
    for (uint s = 0; s < MAX_SLOTS; ++s) slot[s] = float3(0.0f);
    // Passes 2 and up: the light of one more bounce comes only from what the previous pass added (E of pass n-1
    // minus pass n-2) at the surfaces a ray meets, so this pass adds that difference to the previous result. It is a
    // tenth of the light, so a quarter of the rays carry it (before: the whole integral again with all rays).
    bool delta = F.pass >= 2u;
    Scn S2 = S; S2.cache = cache_pp;
    CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, Ng, eps, spacing);
    // After the rays spread over the half space, one to each place on a small bright surface (`find_hot` in render.rs). It counts only where it meets that surface. What either way
    // may meet counts by how densely each samples that direction (the balance heuristic): near by the spread rays find it, far away its places do
    // (in the later bounces too, every HOT_LATER-th of them, as they have fewer other rays: a shade's inside passes light on to itself, and that was found by chance again)
    uint later = delta ? (GLOW ? 4u : 1u) * HOT_LATER : 1u, nhot = NEW && seen ? (F.hot & 0xffffu) / later : 0u;
    if (delta && nhot > 0u) K *= F.pad6 ? F.pad6 : GLOW ? 4u : 8u;       // (what is bright by then is not only what was at first; such scenes are small, and it costs a tenth of their light. In a room with daylight outside it is two thirds; pad6: --later-rays)
    device const uint* hot = (device const uint*)(lights + (F.hot >> 16) + HOT_MAX);
    // (GLOW: the places' sum, how many give anything; then the one it stands at, what those before it gave, and what it gives. Threads that share a point all walk the same way and take
    // turns, so a point gets the same rays whether it is computed among millions or among a few: a local update compares the two)
    const float3 o_mid = o;    // (`o` moves on through the cell from ray to ray)
    uint mine = 0u, at_k = 0u, turn = 0u; float all_w = 0.0f, upto = 0.0f, now_w = 0.0f, step_w = 0.0f;
    #define PLACE_W(k, out) { GLight l_ = lights[(F.hot >> 16) + (k) * later]; float3 d_ = l_.c.xyz - o_mid; float dd = max(dot(d_, d_), 1e-6f), id = rsqrt(dd); \
        float nd_ = dot(d_, N) * id, c_ = abs(dot(d_, l_.u.xyz)) * id; \
        float nr_ = float(K) * nd_ / PI, q_ = l_.c.w / float(later); \
        out = nd_ > 0.0f && c_ >= 1e-4f && dot(d_, Ng) > 0.0f ? q_ * nr_ / (nr_ + q_ * dd / c_) : 0.0f; }
    bool pick = false; uint naim = nhot;
    if (GLOW && nhot > 0u && !gather) {
        uint m = max((F.split >> 16) / (delta ? HOT_LATER : 1u), 16u);
        for (uint k = 0u; k < nhot; ++k) { float w_; PLACE_W(k, w_) all_w += w_; mine += w_ > 0.0f ? 1u : 0u; }
        if (mine > m) { pick = true; naim = m * parts; step_w = all_w / float(m); PLACE_W(at_k, now_w) }
        else if (mine == 0u) naim = 0u;
    }
    for (uint n = part, end = (K + SPOTS - 1u) & ~(SPOTS - 1u); n < (gather ? 0u : end + naim); n += parts) {
        bool aim = n >= end;
        uint k = aim ? n - end : ray_of(n);
        float times = 1.0f;
        if (GLOW && aim && pick) {
            float t_ = (float((n - end) / parts) + 0.5f) * step_w;
            while (upto + now_w <= t_ && at_k + 1u < nhot) { upto += now_w; ++at_k; PLACE_W(at_k, now_w) }
            if (now_w <= 0.0f) continue;
            k = at_k; times = 0.0f;
            for (; n < end + naim && (float((n - end) / parts) + 0.5f) * step_w < upto + now_w; n += parts) times += 1.0f;   // (those that fall on the same place: one ray)
            n -= times > 0.0f ? parts : 0u;
            times = max(times, 1.0f) * step_w / now_w;
            if (turn++ % parts != part) continue;
        }
        if (!aim && k >= K) continue;
        if (cs.on) o = cell_spot(as, cs, k) + Ng * eps;
        float3 d; float to = 0.0f, wa = 1.0f;
        if (aim) {
            GLight l = lights[(F.hot >> 16) + k * later]; l.c.w /= float(later);
            d = l.c.xyz - o; to = length(d); d /= max(to, 1e-6f);
            float NoD = dot(d, N), c = abs(dot(d, l.u.xyz));
            if (NoD <= 0.0f || c < 1e-4f || to < 1e-3f) continue;
            float nr = float(K) * NoD / PI;
            wa = nr / (nr + l.c.w * to * to / c) * (GLOW ? times : 1.0f);
        } else d = cache_dir(k, K, t, b, N);
        if (dot(d, Ng) <= 0.0f) continue;
        float2 lu = float2(fract(float(k) * 0.6180339887f + 0.31f), radical_inverse(k + 7u));
        float3 T = float3(1.0f);
        float tmin = 0.0f;
        for (int g = 0; g < 8; ++g) {
            Hit h = trace_closest(as, S, o, d, tmin, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.0f);
            if (!h.ok) { if (!delta && !aim) sum += T * sky_light(S, skyl, d); break; }
            // a graph is averaged over what one of the K rays stands for (its share of the half space at this distance)
            Surf s = surface(S, h, d, h.t + 1000.0f, Look{ h.t * sqrt(PI / float(K)), float4(0.0f) });
            float a = s.graph ? 1.0f : h.cov;
            if (s.lobe == LOBE_GLOSSY) {     // glass: straight on (the mirrored light is not followed here)
                T *= s.behind;
                if (max3(T.x, T.y, T.z) < 1e-3f) break;
                tmin = h.t * 1.00002f + 1e-5f;
                continue;
            }
            float3 Ta = T * a * wa;
            if (nhot > 0u) {
                if (aim) { if (abs(h.t - to) > 1e-3f * to + 2e-4f) { if (h.t > to) break; Ta = float3(0.0f); } }
                else if (float q = hot_density(S, hot, h) / float(later); q > 0.0f) {
                    float nr = float(K) * max(dot(d, N), 0.0f) / PI;
                    Ta *= nr / max(nr + q * h.t * h.t / max(abs(dot(s.Ng, d)), 1e-4f), 1e-9f);
                }
            }
            float3 refl = s.bsdf * bounce_albedo(S, s, d);
            // the irradiance at the bounce surface: the previous pass's cache plus the direct sun, both looked up
            // (F_CACHE_SUNRAY, a test: trace the sun from the hit instead)
            float e2 = 2e-4f + 4e-6f * length(s.P);
            float3 E0 = cache_at(S, h.inst, h.prim, h.bary, h.front, !delta && !(fl(F) & F_CACHE_SUNRAY));
            if (delta) E0 -= cache_at(S2, h.inst, h.prim, h.bary, h.front);
            else if ((fl(F) & F_SUN) && (fl(F) & F_CACHE_SUNRAY)) {
                float NoL = dot(s.N, F.sun_dir.xyz);
                if (NoL > 0.0f && dot(s.Ng, F.sun_dir.xyz) > 0.0f) {
                    float3 Ts = transmittance(as, S, s.P + s.Ng * e2, F.sun_dir.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                    E0 += F.sun_irr.rgb * Ts * NoL;
                }
            }
            Corners cq; bool have_c = false;
            // (the later bounces of a lamp with a buffer of its own: what the pass before added to it)
            if (OWN && delta) {
                cq = cache_corners(S, h.inst, h.prim, h.bary, h.front);
                float3 vw; for (int c = 0; c < 3; ++c) vw[c] = cq.w[c] * fmod(float(S.cache[cq.k[c]].w), 2.0f);
                float sv = vw.x + vw.y + vw.z;
                if (sv > 1e-7f) vw /= sv; else { vw = float3(cq.w[0], cq.w[1], cq.w[2]); vw /= max(vw.x + vw.y + vw.z, 1e-7f); }
                uint at = SL_AT(F.pass - 1u);
                for (uint l = 0; l < F.nslots; ++l, at += F.npoints) slot[l] += Ta * refl / PI * (vw.x * float3(cslot[at + cq.k[0]].rgb) + vw.y * float3(cslot[at + cq.k[1]].rgb) + vw.z * float3(cslot[at + cq.k[2]].rgb));
            }
            for (uint li = 0; li < (delta ? 0u : F.nlights); ++li) {
                if (lights[li].p.z > 0.5f) continue;   // cached directly: already in E0
                // looked up with the sun (esun, pass 0), unless a linear slot or the F_CACHE_SUNRAY test
                int ls = int(lights[li].p.x);
                if (!(fl(F) & F_CACHE_SUNRAY)) {
                    if (ls < 0 || (OWN && F.nslots == 1u && have_c)) continue;     // (one slot: read once for all its lamps)
                    if (!have_c) { cq = cache_corners(S, h.inst, h.prim, h.bary, h.front); have_c = true; }
                    float3 e = float3(0.0f), e1 = float3(0.0f); float sv = 0.0f, sw = 0.0f;
                    for (int c = 0; c < 3; ++c) {
                        float3 v = float3(eslot[uint(ls) * F.npoints + cq.k[c]].rgb);
                        float vw = cq.w[c] * fmod(float(S.cache[cq.k[c]].w), 2.0f);
                        e += vw * v; sv += vw; e1 += cq.w[c] * v; sw += cq.w[c];
                    }
                    slot[ls] += Ta * refl / PI * (sv > 1e-7f ? e / sv : e1 / max(sw, 1e-7f));
                    continue;
                }
                float3 Ld; float so;
                float3 e = light_irr(as, S, lights[li], s.P, s.N, s.Ng, e2, lu, Ld, so);
                if (ls >= 0) slot[ls] += Ta * refl / PI * e;
                else E0 += e;
            }
            // the surface's reflectance (bsdf weight x base x (1 - metallic)) and emission: a slot if animated
            // (a slot material has no base or metallic texture: its reflectance is the per-frame coefficient)
            if (s.slot_rho >= 0) slot[s.slot_rho] += Ta * (1.0f - s.transmission) / PI * E0;
            else sum += Ta * refl / PI * E0;
            if (!delta) { if (s.slot_em >= 0) slot[s.slot_em] += Ta; else sum += Ta * s.emission; }
            float3 Tn = s.graph ? T * s.behind : T * (1.0f - a);
            if (s.transmission > 0.0f) {
                float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0;
                Tn += T * a * s.bsdf * s.transmission * (1.0f - f0) * s.base;
            }
            if (max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
            T = Tn;
            tmin = h.t * 1.00002f + 1e-5f;
        }
    }
    pb *= 1u + F.nslots;
    if (share) {
        uint q = pb + part * (1u + F.nslots);
        psum[q] = float4(sum, 0.0f);
        for (uint s = 0; s < F.nslots; ++s) psum[q + 1u + s] = float4(slot[s], 0.0f);
        return;
    }
    if (gather) for (uint q = 0; q < parts; ++q) {
        uint a = pb + q * (1u + F.nslots);
        sum += psum[a].rgb;
        for (uint s = 0; s < F.nslots; ++s) slot[s] += psum[a + 1u + s].rgb;
    }
    float3 Ed = float3(0.0f);
    if (delta) Ed = float3(cache0[gid].rgb);
    else for (uint li = 0; li < F.nlights; ++li) if (lights[li].p.z > 0.5f) Ed += polygon_irradiance(P, N, lights[li]);
    cout[gid] = half4(float4(max(sum * (PI / float(K)) + Ed, 0.0f), w));
    for (uint s = 0; s < F.nslots; ++s) {
        if (OWN) { cslot[SL_AT(F.pass) + s * F.npoints + gid] = half4(half3(slot[s] * (PI / float(K))), 0.0h); continue; }
        uint q = s * F.npoints + gid;
        cslot[q] = half4(half3(slot[s] * (PI / float(K))) + (delta ? cslot[q].rgb : half3(0.0h)), 0.0h);
    }
}
// cache_pass_old (--debug no-coarse): without the code for coarse points, which alone moves the last digits (0.07 % of the pixels, by up to 5 levels)
template [[host_name("cache_pass")]] kernel decltype(cache_pass<true, false, false>) cache_pass<true, false, false>;
template [[host_name("cache_pass_own")]] kernel decltype(cache_pass<true, true, false>) cache_pass<true, true, false>;
template [[host_name("cache_pass_old")]] kernel decltype(cache_pass<false, false, false>) cache_pass<false, false, false>;
template [[host_name("cache_pass_glow")]] kernel decltype(cache_pass<true, false, true>) cache_pass<true, false, true>;

#endif
