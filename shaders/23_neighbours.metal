// What the finished pixels round an edge pixel know of the lamps (`q_neighbours`), so it need not ask again, and `render_list`: the edge pixels with all 16 samples, one thread a sample.
// `render_list` has work only with --no-lean; the usual way for edge pixels is in 30 to 33.

#if ZN_PART != 2
// every sample of a pixel in full, a thread for each: so the 32 threads that run together see two pixels, not 32 unlike ones
// (against a loop over the samples: 834 against 904 ms in one shot, 412 against 357 in another: no clear gain). The sun's shadow surface by surface: an edge between a lit wall and a dark reveal is no
// penumbra. 16 rays to the sun's rim from the samples of one surface, and only where those differ their part of the 64 directions.
// what the even pixels round an edge pixel know of the lamps, for a sample on the same face as at least two of them (each knows 4 of the 16
// rays): seen by all, or blocked, behind the face or too faint in all
void q_neighbours(uint2 gid, constant Frame& F, uint inst, uint key, device const uint4* qs, device const uint* qi, thread uint& lon, thread uint& loff) {
    uint n = 0u; lon = 0xffffffffu; loff = 0xffffffffu;
    for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x); uint4 t = qs[k];
        if (!(t.x & Q_VALID) || (t.x & (Q_LAYER | Q_DONE)) || qi[k] != inst || (t.x >> 16) != (key >> 16)) continue;
        n++; lon &= t.y & ~t.z & ~t.w; loff &= ~t.y & ~t.w;
    }
    if (n < 2u) { lon = 0u; loff = 0u; }
}
struct EdgeS { float3 sc, o, N, lo, hi, acc; uint inst, sun, rep; };
kernel void render_list(uint tl [[thread_position_in_threadgroup]], threadgroup EdgeS* tg [[threadgroup(0)]], uint i [[thread_position_in_grid]], SCENE_ARGS,
        device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device float4* accum [[buffer(24)]], device const uint* qi [[buffer(17)]],
        device const uint4* qs [[buffer(18)]], device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]]) {
    uint px = i / 16u, si = i % 16u, base = tl & ~15u;
    bool on = px < args[3] && !(lean(F) & 2u);      // (--lean: nothing is left for this one)
    uint pi = on ? ql[px].x : 0u; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    threadgroup EdgeS& me = tg[tl];
    me.sun = 0u; me.acc = 0.0f;
    if (on) {
        uint one[1] = { si };
        Four f; f.si = one; f.one = true; f.lon = 0u; f.loff = 0u;
        uint2 id = vis.read(gid, si).xy;
        if (id.x != 0xffffffffu) {
            float3 Ng; Hit h = vis_geom(S, id, SP[si].cam_pos.xyz, q_ray(F, SP[si], gid), Ng);
            if (h.ok) q_neighbours(gid, F, id.x, q_key(Ng), qs, qi, f.lon, f.loff);
        }
        shade_full<1>(gid, as, S, F, SP, lights, out8, outf, accum, sky, skyl, lut, vis, &f);
        me.acc = f.sum;
        if (f.sun) { me.sun = 1u; me.sc = f.sc; me.o = f.o; me.N = f.N; me.inst = f.inst; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rep = 16u;
    if (me.sun) for (rep = 0u; rep < si; ++rep) { threadgroup EdgeS& e = tg[base + rep]; if (e.sun && e.inst == me.inst && same_plane(me.o, me.N, e.o, e.N)) break; }
    me.rep = rep;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me.sun) {
        uint n = 0u, m = 0u;
        for (uint k = 0; k < 16u; ++k) if (tg[base + k].rep == rep) { m += k < si ? 1u : 0u; n++; }
        float3 lo = 1e9f, hi = -1e9f;
        for (uint dir = m; dir < 16u; dir += n) { float3 t = transmittance(as, S, me.o, SP[dir].sunt.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); lo = min(lo, t); hi = max(hi, t); }
        me.lo = lo; me.hi = hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me.sun) {
        float3 lo = 1e9f, hi = -1e9f;
        for (uint k = 0; k < 16u; ++k) if (tg[base + k].rep == rep) { lo = min(lo, tg[base + k].lo); hi = max(hi, tg[base + k].hi); }
        float3 t = 0.5f * (lo + hi);
        if (any(hi - lo > 0.02f)) { t = 0.0f; for (uint j = 0; j < 4u; ++j) t += 0.25f * transmittance(as, S, me.o, SP[si].sun4[j].xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); }
        float3 c = me.sc * t;
        if (all(isfinite(c))) me.acc += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (on && si == 0u) {
        float3 sum = 0.0f;
        for (uint k = 0; k < 16u; ++k) sum += tg[base + k].acc;
        q_write(pi, sum / 16.0f, F, lut, out8, outf);
    }
}
#endif
