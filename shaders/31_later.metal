// Works off the rays that were put off. `late_mirror` shades the mirror images, `mirror_sun` sends the sun rays of what they show, `late_ask` finds out which lamps really need a shadow ray,
// `late_trace` sends them. In and out: the lists of file 21. Runs after `lean_shade1`, `lean_shade2` and `layers_shade`, once for each.

#if ZN_PART != 2
#define MIRROR_SUNS(round) (64u + 4u * (round))      // (where their numbers stand in `ln`)
// a mirror image each
kernel void late_mirror(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= later_count(q, LATE_MIR)) return;
    SCENE;
    LMir m = q.mir[i]; constant SampleP& sp = SP[m.si & 0xffu]; float far; float3 off = float3(m.off);
    SunAsk sun[2]; sun[0].on = sun[1].on = false;
    float3 L = shade_simple(as, S, sky, skyl, m.o, m.d, m.cone, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, m.spread, &far, sun
#ifdef ZN_BEND
                            , (m.si & BEND_LAMPS) != 0
#endif
                            );
    q.mir[i].o = L;
    bool two = (m.si & 0x100u) && length(off) >= 0.001f * far;
    if (two) L = shade_simple(as, S, sky, skyl, float3(m.o) + off, m.d, m.cone, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, m.spread, &far, sun + 1);
    q.mir[i].d = L;
    uint n = uint(sun[0].on) + uint(sun[1].on), at = list_take(ln + MIRROR_SUNS(round), n, q.cap[LATE_MIR]); if (at == 0xffffffffu) return;
    for (uint f = 0; f < 2u; ++f) if (sun[f].on) {
        device LSun& s = q.sun[at++]; s.o = sun[f].o; s.at = i * 4u + (two ? 1u + f : 3u); s.c = half3(min(sun[f].c, 6e4f)); s.si = m.si & 0xffu;
    }
}
// the sun's shadow in a mirror image, a ray each (in `late_mirror` itself these rays took up to half of its time)
kernel void mirror_sun(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= min(atomic_load_explicit(&ln[MIRROR_SUNS(round) + 3u], memory_order_relaxed), q.cap[LATE_MIR])) return;
    SCENE;
    LSun s = q.sun[i]; float3 L = float3(s.c) * transmittance(as, S, s.o, SP[s.si].sun.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
    device LMir& m = q.mir[s.at >> 2];
    if (s.at & 1u) m.o = float3(m.o) + L;
    if (s.at & 2u) m.d = float3(m.d) + L;
}
// a surface each: lamp by lamp, all threads the same one, as neighbours mostly ask the same lamps
kernel void late_ask(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device const GLight* lights [[buffer(22)]], LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= later_count(q, LATE_SURF)) return;
    LSurf s = q.surf[i]; float3 P = s.P, N = s.N, kd = s.kd, known = 0.0f, asked = 0.0f; float faint = 0.0f; uint last = 0xffffffffu;
    for (uint li = 0; li < 32u; ++li) {
        if (!((s.ask >> li) & 1u)) continue;
        float3 c = s.sun;
        if (li < 31u) {
            GLight l = lights[li]; if (l.p.z > 0.5f) continue;
            float3 u = polygon_irradiance(P, N, l, s.base); float v = max3(u.x, u.y, u.z); c = kd * u;
            if (v <= 0.0f) continue;
            if (l.u.w < 0.5f || ((s.seen >> li) & 1u)) { known += c; continue; }
            // (a lamp under 1/500 of what is there needs no ray; all such together at most 1/100: half of it)
            if (v < 0.002f * s.base && faint + v < 0.01f * s.base) { faint += v; known += 0.5f * c; continue; }
            asked += c;
        }
        uint at = later_take(q, LATE_RAY); if (at == 0xffffffffu) continue;
        device LRay& r = q.ray[at]; r.surf = i; r.c = half3(min(c, 6e4f)); r.li = ushort(li); r.next = last; last = at;
    }
    q.surf[i].N = known; q.surf[i].kd = asked; q.surf[i].seen = last;
}
// a shadow ray each
kernel void late_trace(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= later_count(q, LATE_RAY)) return;
    SCENE;
    uint li = q.ray[i].li; device const LSurf& s = q.surf[q.ray[i].surf]; constant SampleP& sp = SP[(s.who >> 4) & 15u];
    float3 P = s.P, o = P + float3(s.Ng) * (1e-4f + 2e-6f * length(P)), to = (s.who >> 2) & 1u ? sp.sun16[s.who >> 8].xyz : sp.sun.xyz; float dist = INFINITY;
    if (li < 31u) { light_target(lights[li], P, sp.lsmp.xy, to); to -= o; dist = max(length(to), 1e-6f); to /= dist; dist *= 0.9999f; }
    float3 T = transmittance(as, S, o, to, dist, M_SH_OPAQUE, M_SH_TRANSP);
    q.ray[i].c = half3(float3(q.ray[i].c) * T);
}
inline bool finite(float3 L) { return all((as_type<uint3>(L) & 0x7f800000u) != 0x7f800000u); }
#endif
