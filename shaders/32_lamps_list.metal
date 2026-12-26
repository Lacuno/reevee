// Shadow edges of lamps and of the sun on even surfaces, with the rays in a list: `lamps_ask` writes down the rays a pixel still misses, `lamps_trace` sends them, `lamps_sum` adds up and writes
// the pixel, or asks for a second round where the sun's edge is soft. In: the pixels `quick_decide` (22) put on its lamp list.

#if ZN_PART != 2
// `quick_lamps` with its rays in a list. A pixel of the lamps' list: what is known of it, then its rays; a penumbra of the sun narrower than 5 x 5 pixels gets
// 16 rays to the sun and, where they differ, 64 in a second round
struct LPix { packed_float3 c; uint pi, at, lamps, sun, pad; };       // c: the light but for the rays missing; at: the first ray; how many go to lamps (0xffffffff: written), then to the sun
struct LPixRay { uint pi, what; half4 c; };                   // what: lamp (31: the sun), sample << 5, part of the sun << 9 (4: the 16 rays' own); c: a lamp's light, then what came through of it
#define LAMP_RAYS(round) (56u + 4u * (round))                       // the two rounds' numbers in `ln`; the room is ln[5]. The rays lie behind the pixels' records, which `args2` counts as its list 2
kernel void lamps_ask(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], texture3d<float> lut [[texture(2)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const QPix* qp [[buffer(17)]],
                      device const uint4* qs [[buffer(18)]], device const uint2* ql [[buffer(19)]], device atomic_uint* ln [[buffer(20)]], device uchar* ld [[buffer(21)]], device const uint4* qv [[buffer(24)]], device const uint* args [[buffer(27)]],
                      device uint2* ql2 [[buffer(28)]], device atomic_uint* args2 [[buffer(29)]]) {
    if (i >= args[7]) return;
    device LPix* px = reinterpret_cast<device LPix*>(ld); device LPixRay* rays = reinterpret_cast<device LPixRay*>(px + F.width * F.height);
    uint2 e = ql[F.width * F.height + i]; uint pi = e.x & 0x7fffffffu; uint2 gid = uint2(pi % F.width, pi / F.width); QPix q = qp[pi];
    uint kept = 0u, miss[Q_KEPT] = {}, nl = 0u, ns = 0u; float3 c = q.a.rgb;
    for (uint n = 0; n < Q_KEPT; ++n) { uint li = (q.ids >> (5u * n)) & 31u; if (li != 31u) kept |= 1u << li; }
    if (e.y & ~kept) { ql2[F.width * F.height + q_append(args2, 1u)] = e; return; }       // (it must be shaded again: `quick_lamps`)
    for (uint n = 0; n < Q_KEPT; ++n) {
        uint li = (q.ids >> (5u * n)) & 31u; if (li == 31u) continue;
        float3 t = float3(q.c[n].w);
        if ((e.y >> li) & 1u) { miss[n] = ~q_shared(gid, li, F, qv, qs, t) & 0xffffu;
#ifdef ZN_SOFT
            if (!soft_whole(~miss[n] & 0xffffu, t)) { miss[n] = 0xfu; t = 0.0f; }       // (four entries of four samples with four rays each)
#endif
            t /= 16.0f; nl += popcount(miss[n]); }
        c += float3(q.c[n].rgb) * t;
    }
    float T = Q_SUN(qs[pi].x) == 1u ? 1.0f : 0.0f;
    if ((e.x & 0x80000000u) && !q_sun_wide(gid, F, qp, qs, T)) { ns = 16u; T = 0.0f; }
    c += q.b.rgb * T;
    if (nl + ns == 0u) { q_write(pi, c, F, lut, out8, outf); return; }
    uint at = list_take(ln + LAMP_RAYS(0u), nl + ns, atomic_load_explicit(&ln[5], memory_order_relaxed));
    device LPix& p = px[q_append(args2, 2u)]; p.c = c; p.pi = pi; p.at = at; p.lamps = nl; p.sun = ns;
    if (at == 0xffffffffu) return;
    for (uint n = 0; n < Q_KEPT; ++n) for (uint m = miss[n]; m; m &= m - 1u) { device LPixRay& r = rays[at++]; r.pi = pi; r.what = ((q.ids >> (5u * n)) & 31u) | ctz(m) << 5;
#ifdef ZN_SOFT
        r.c = half4(q.c[n].rgb / 4.0h, 1.0h);
#else
        r.c = half4(q.c[n].rgb / 16.0h, 1.0h);
#endif
     }
    for (uint si = 0; si < ns; ++si) { device LPixRay& r = rays[at++]; r.pi = pi; r.what = 31u | si << 5 | 4u << 9; r.c = 1.0h; }
}
kernel void lamps_trace(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    uint from = round ? atomic_load_explicit(&ln[LAMP_RAYS(0u) + 3u], memory_order_relaxed) : 0u, n = atomic_load_explicit(&ln[LAMP_RAYS(round) + 3u], memory_order_relaxed);
    if (i >= n || from + i >= atomic_load_explicit(&ln[5], memory_order_relaxed)) return;
    SCENE;
    device LPixRay& r = reinterpret_cast<device LPixRay*>(ld + F.width * F.height * sizeof(LPix))[from + i];
    uint what = r.what, li = what & 31u, si = (what >> 5) & 15u, j = what >> 9; uint2 gid = uint2(r.pi % F.width, r.pi / F.width); constant SampleP& sp = SP[si];
#ifdef ZN_SOFT
    if (li < 31u) {
        float3 T = 0.0f;
        for (uint k = si; k < 16u; k += 4u) {
            float3 d = q_ray(F, SP[k], gid), Ng; Hit h = vis_geom(S, vis.read(gid, k).xy, SP[k].cam_pos.xyz, d, Ng);
            T += soft_rays(k, soft_from(SP[k].cam_pos.xyz + d * h.t, Ng), lights[li], as, S);
        }
        r.c.rgb = half3(float3(r.c.rgb) * T * 0.25f);
        return;
    }
#endif
    float3 d = q_ray(F, sp, gid), Ng; Hit h = vis_geom(S, vis.read(gid, si).xy, sp.cam_pos.xyz, d, Ng);
    float3 P = sp.cam_pos.xyz + d * h.t, o = P + Ng * (1e-4f + 2e-6f * length(P)), to = j < 4u ? sp.sun4[j & 3u].xyz : sp.sunt.xyz; float dist = INFINITY;
    if (li < 31u) { light_target(lights[li], P, sp.lsmp.xy, to); to -= o; dist = max(length(to), 1e-6f); to /= dist; dist *= 0.9999f; }
    r.c.rgb = half3(float3(r.c.rgb) * transmittance(as, S, o, to, dist, M_SH_OPAQUE, M_SH_TRANSP));
}
kernel void lamps_sum(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], texture3d<float> lut [[texture(2)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const QPix* qp [[buffer(17)]],
                      constant uint& round [[buffer(18)]], device atomic_uint* ln [[buffer(20)]], device uchar* ld [[buffer(21)]], device const uint* args2 [[buffer(29)]]) {
    if (i >= args2[11]) return;
    device LPix* px = reinterpret_cast<device LPix*>(ld); device LPixRay* rays = reinterpret_cast<device LPixRay*>(px + F.width * F.height);
    LPix p = px[i]; uint pi = p.pi, more = 0u; float3 c = p.c;
    if (p.lamps == 0xffffffffu || p.at == 0xffffffffu) return;
    for (uint n = 0; n < p.lamps; ++n) c += float3(rays[p.at + n].c.rgb);
    if (p.sun) {
        float3 lo = 1e9f, hi = -1e9f, t = 0.0f;
        for (uint n = 0; n < p.sun; ++n) { float3 v = float3(rays[p.at + p.lamps + n].c.rgb); lo = min(lo, v); hi = max(hi, v); t += v; }
        if (round == 0u && any(hi - lo > 0.02f)) more = 64u; else c += qp[pi].b.rgb * t / float(p.sun);
    }
    if (round == 0u) {
        uint first = atomic_load_explicit(&ln[LAMP_RAYS(0u) + 3u], memory_order_relaxed), room = atomic_load_explicit(&ln[5], memory_order_relaxed);
        uint at = list_take(ln + LAMP_RAYS(1u), more, room - min(room, first));
        if (more) {      // (written in the next round)
            px[i].c = c; px[i].lamps = 0u; px[i].sun = 64u; px[i].at = at == 0xffffffffu ? at : first + at;
            if (at != 0xffffffffu) for (uint n = 0; n < 64u; ++n) { device LPixRay& r = rays[first + at + n]; r.pi = pi; r.what = 31u | (n >> 2) << 5 | (n & 3u) << 9; r.c = 1.0h; }
            return;
        }
        px[i].lamps = 0xffffffffu;
    }
    q_write(pi, c, F, lut, out8, outf);
}
#endif
