// `quick_decide` looks at each pixel's marks and its neighbours: finished, or onto one of four lists (all samples, lamps, sun, layers). The kernels after it settle the sun's and the lamps' shadow
// edges with more rays. `lean_pre` runs before all of them: one ray to each lamp and the sun from every second pixel, so that even areas need no more.

#if ZN_PART != 2
// Does this pixel fit the mean T of the pixels round it? A joint one or two pixels wide belongs to the same brick and hardly moves that mean, but lies in shadow: neither the pixel itself (four parts
// of the sun) nor the row of 2 R + 1 pixels through it, in each of the four directions, may stand far from it. What a pixel sees of the sun: `l_part` behind a pane, `q_part` else; < 0: another thing
struct LPart { device const QPix* qp; device const uint4* qs; uint w, h, pi; float at(int2 p) const { if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) return -1.0f; uint k = uint(p.y) * w + uint(p.x);
    return (qs[k].x & Q_LAYER) && qs[k].y == qs[pi].y && qp[k].c[0].g > 0.0h ? float(qp[k].c[1].g) / float(qp[k].c[0].g) : -1.0f; } };
struct QPart { device const QPix* qp; device const uint4* qs; uint w, h, pi; float at(int2 p) const { if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) return -1.0f; uint k = uint(p.y) * w + uint(p.x);
    return (qs[k].x & (Q_VALID | Q_LAYER | Q_DONE)) == Q_VALID && (qs[k].x >> 16) == (qs[pi].x >> 16) && qp[k].sun ? 0.25f * float(qp[k].sun - 1u) : -1.0f; } };
template <int R, class P> bool fits(P part, float T, float far) {
    int2 g = int2(part.pi % part.w, part.pi / part.w); float own = part.at(g); if (own < 0.0f) return true;
    if (abs(own - T) > 0.6f) return false;
    const int2 to[4] = { int2(1, 0), int2(0, 1), int2(1, 1), int2(1, -1) };
    for (uint i = 0; i < 4u; ++i) {
        float s = own, n = 1.0f;
        for (int k = 1; k <= R; ++k) for (int e = -1; e <= 1; e += 2) { float t = part.at(g + e * k * to[i]); if (t >= 0.0f) { s += t; n++; } }
        float m = s / n; if (n > float(2 * R) && (abs(m - T) > far || (R > 1 && T - m > 0.12f && m < 0.35f * T) || (R > 1 && m - T > 0.15f && T < 0.35f * m))) return false;      // (nearly dark all along: a joint; a row in a penumbra is not. and the other way round, a thin lit strip in the shade)
    }
    return true;
}
// In a wide penumbra 3 x 3 pixels see 16 to 64 parts of the sun, whose single edges show as lines: there the 9 x 9 pixels, all 256. Wide: the 2 x 2 blocks (16 parts each) hardly differ
bool l_wide(uint2 gid, constant Frame& F, device const QPix* qp, device const uint4* qs, thread float3& T) {
    uint pi = gid.y * F.width + gid.x;
    if (!(lean(F) & 4u) || F.width < 16u || F.height < 16u) return false;
    gid = clamp(gid, uint2(6u), uint2(F.width, F.height) - 7u);      // (at the picture's border the window beside it)
    int2 at = (int2(gid) - 4) & ~1; float lo = 1.0f, hi = 0.0f; float3 ws = 0.0f, wt = 0.0f; uint full = 0u;
    for (int by = 0; by < 5; ++by) for (int bx = 0; bx < 5; ++bx) {
        float bs = 0.0f, bt = 0.0f; uint n = 0u;
        for (uint q = 0u; q < 4u; ++q) {
            int2 p = at + 2 * int2(bx, by) + int2(q & 1u, q >> 1); uint k = uint(p.y) * F.width + uint(p.x); if (!(qs[k].x & Q_LAYER) || qs[k].y != qs[pi].y) continue;
            device const half4* c = qp[k].c; int2 d = abs(p - int2(gid)); bs += c[0].g; bt += c[1].g; n++;
            if (d.x > 4 || d.y > 4) continue;
            float v = (d.x == 4 ? 1.0f : 2.0f) * (d.y == 4 ? 1.0f : 2.0f); ws += v * float3(c[0].rgb); wt += v * float3(c[1].rgb);
        }
        if (n == 4u && bs > 0.0f) { float t = bt / bs; lo = min(lo, t); hi = max(hi, t); full++; }
    }
    T = wt / max(ws, 1e-9f);
    if (full < 13u || hi - lo >= 0.4f) return false;
    LPart part = { qp, qs, F.width, F.height, pi }; return fits<2>(part, T.y, 0.35f);
}
// A first surface whose samples do not fit even the 3 x 3 pixels round it: only its own shadows count
bool l_alone(uint2 gid, constant Frame& F, device const QPix* qp, device const uint4* qs) {
    LPart part = { qp, qs, F.width, F.height, gid.y * F.width + gid.x }; float s = 0.0f, n = 0.0f;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) { float t = part.at(int2(gid) + int2(x, y)), v = (x ? 1.0f : 2.0f) * (y ? 1.0f : 2.0f); if (t >= 0.0f) { s += v * t; n += v; } }
    return n > 0.0f && !fits<1>(part, s / n, 0.3f);
}
// A pixel behind a pane with the sun's shadow of the pixels round it that show the same things
float3 l_sun(uint2 gid, constant Frame& F, device const QPix* qp, device const uint4* qs) {
    uint pi = gid.y * F.width + gid.x; float3 a = qp[pi].a.rgb;
    if (!(lean(F) & 4u)) return a;
    float3 s = 0.0f, st = 0.0f, l = 0.0f, lt = 0.0f;
    for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x); if (!(qs[k].x & Q_LAYER) || qs[k].y != qs[pi].y) continue;
        float v = (x == int(gid.x) ? 2.0f : 1.0f) * (y == int(gid.y) ? 2.0f : 1.0f); device const half4* c = qp[k].c;
        s += v * float3(c[0].rgb); st += v * float3(c[1].rgb); l += v * float3(c[2].rgb); lt += v * float3(c[0].w, c[1].w, c[2].w);
    }
    float3 T = st / max(s, 1e-9f);
    float3 W; bool part = T.y > 0.004f && T.y < 0.996f;
    if (part && l_wide(gid, F, qp, qs, W)) T = W;
    else if (part && Q_FIRST(qs[pi]) && l_alone(gid, F, qp, qs)) { device const half4* m = qp[pi].c; return a + float3(m[1].rgb) + float3(m[0].w, m[1].w, m[2].w); }      //
    return a + float3(qp[pi].c[0].rgb) * T + float3(qp[pi].c[2].rgb) * (lt / max(l, 1e-9f));
}
// A sharp shadow edge behind a pane, which the 3 x 3 pixels of `l_sun` would smear: along x or y two pixels on either side of it agree with each other and not with those across
// (means of three rows; in a wide penumbra the light goes on changing). It runs through this pixel or beside it: all samples. own: the first four with their own shadow
bool l_sharp(uint2 gid, constant Frame& F, texture3d<float> lut, device const QPix* qp, device const uint4* qs, thread float3& own) {
    uint pi = gid.y * F.width + gid.x; device const half4* m = qp[pi].c; own = qp[pi].a.rgb;
    if (!(lean(F) & 4u) || gid.x < 3u || gid.y < 3u || gid.x + 3u >= F.width || gid.y + 3u >= F.height) return false;
    float3 su = float3(m[0].rgb), lu = float3(m[2].rgb), a = own; own += float3(m[1].rgb) + float3(m[0].w, m[1].w, m[2].w);
    if (su.y + lu.y <= 0.0f) return false;
    for (uint ax = 0; ax < 2u; ++ax) {
        float2 v[7]; bool ok[7];
        for (int i = 0; i < 7; ++i) {
            float2 s = 0.0f, l = 0.0f; ok[i] = true;
            for (int j = -1; j <= 1; ++j) {
                int2 g = int2(gid) + (ax == 0u ? int2(i - 3, j) : int2(j, i - 3)); uint k = uint(g.y) * F.width + uint(g.x);
                if (!(qs[k].x & Q_LAYER) || qs[k].y != qs[pi].y) { if (j == 0) ok[i] = false; continue; }
                device const half4* c = qp[k].c; s += float2(c[1].g, c[1].w); l += float2(c[0].g, c[2].g);
            }
            v[i] = float2(l.x > 0.0f ? s.x / l.x : 0.0f, l.y > 0.0f ? s.y / l.y : 0.0f);
        }
        if (!(ok[1] && ok[2] && ok[4] && ok[5])) {      // (beside another thing behind the pane too few pixels tell: any step of the shadow counts)
            float2 lo = v[3], hi = v[3]; if (ok[2]) { lo = min(lo, v[2]); hi = max(hi, v[2]); } if (ok[4]) { lo = min(lo, v[4]); hi = max(hi, v[4]); }
            float3 d = view_transform(F, lut, a + su * hi.x + lu * hi.y) - view_transform(F, lut, a + su * lo.x + lu * lo.y);
            if (255.0f * max3(d.x, d.y, d.z) > 20.0f) return true;
        }
        for (int c = 0; c < 3; ++c) {        // the edge through this pixel, the one before, the one after
            int q = c == 0 ? 3 : c == 1 ? 2 : 4; if (!(ok[q - 2] && ok[q - 1] && ok[q + 1] && ok[q + 2])) continue;
            float2 w = float2(su.y, lu.y); float A = dot(w, v[q - 2]), B = dot(w, v[q - 1]), C = dot(w, v[q + 1]), D = dot(w, v[q + 2]), step = 0.5f * abs(A + B - C - D);
            if (max(abs(A - B), abs(C - D)) > 0.3f * step) continue;
            float3 d = view_transform(F, lut, a + su * v[q - 1].x + lu * v[q - 1].y) - view_transform(F, lut, a + su * v[q + 1].x + lu * v[q + 1].y);
            if (255.0f * max3(abs(d.x), abs(d.y), abs(d.z)) > 10.0f) return true;
        }
    }
    return false;
}
// args: indirect dispatches (threadgroups of 32) and their counts: [0..3] full, [4..7] lamps, [8..11] sun, [12..15] layers; the lists follow one another in ql
// the light of rough mirror images over 4 x 4 pixels of one face (mean: their sum, .w how many)
kernel void mirror_mean(uint2 gid [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device const QPix* qp [[buffer(17)]], device const uint4* qs [[buffer(18)]], device half4* mean [[buffer(20)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x, s = qs[pi].x; const uint is = Q_VALID | Q_MORE;
    if ((s & (is | Q_LAYER)) != is) return;
    bool ask = s & Q_ASK; if (ask && !(s & Q_MAYBE)) return;
    float3 own = unpack_light(qp[pi].pad), all = qp[pi].a.rgb + q_lamps(qp[pi]) + own; float room = 0.012f * max3(all.x, all.y, all.z) + 1e-4f;
    float4 M = 0.0f;
    for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 2, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 2, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x), t = qs[k].x;
        if (ask) { if ((t & (is | Q_LAYER)) == is && (t >> 16) == (s >> 16)) { float3 d = abs(unpack_light(qp[k].pad) - own); if (max3(d.x, d.y, d.z) > room) M.w = 1.0f; } continue; }
        if ((t & (is | Q_LAYER | Q_ASK)) != is || !more_like(s, t)) continue;
        M += float4(unpack_light(qp[k].pad), 1.0f);
    }
    mean[pi] = half4(min(M, 6e4f));
}
// four of them side by side: 8 x 8 pixels. false: too few of one face
bool q_mirror(uint2 gid, constant Frame& F, device const uint4* qs, device const half4* mean, thread float3& M) {
    uint s = qs[gid.y * F.width + gid.x].x; const uint is = Q_VALID | Q_MORE; float4 m = 0.0f;
    for (int y = -2; y <= 2; y += 4) for (int x = -2; x <= 2; x += 4) {
        int2 q = int2(gid) + int2(x, y); if (q.x < 0 || q.y < 0 || q.x >= int(F.width) || q.y >= int(F.height)) continue;
        uint k = uint(q.y) * F.width + uint(q.x), t = qs[k].x; if ((t & (is | Q_LAYER | Q_ASK)) != is || !more_like(s, t)) continue;
        m += float4(mean[k]);
    }
    M = m.rgb / max(m.w, 1.0f); return m.w >= 24.0f;
}
kernel void quick_decide(uint2 gid [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]],
                         device QPix* qp [[buffer(17)]], device uint4* qs [[buffer(18)]], device const uint* qi [[buffer(19)]], device atomic_uint* args [[buffer(27)]], device uint2* ql [[buffer(24)]], device uint4* qv [[buffer(29)]],
                         texture3d<float> lut [[texture(2)]], device const half4* mean [[buffer(20)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x, n = F.width * F.height;
    uint4 s = qs[pi];
    qv[pi] = uint4(0x7fffu, 0u, 0u, 0u);
    if (TWEEN && (s.x & Q_SKIP)) { if (MORE_ON && (s.x & (Q_VALID | Q_MORE)) == (Q_VALID | Q_MORE)) qp[pi].a.rgb += unpack_light(qp[pi].pad); return; }
    uint list = 3u, bits = 0u;
    if ((s.x & (Q_VALID | Q_EVEN)) != (Q_VALID | Q_EVEN)) list = 0u;
    else if (s.x & Q_LAYER) {
        bool step = false;
        // the same things behind the pane in all pixels round it, their samples even too, and no step from one to the next
        for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
            uint k = uint(y) * F.width + uint(x);
            uint4 t = qs[k];
            if (!(t.x & Q_LAYER)) { if (!(t.x & Q_VALID)) list = 0u; continue; }       // (beside an edge)
            float3 dl = abs(qp[k].b.rgb - qp[pi].b.rgb);
            if (Q_FIRST(s)) { float4 u = float4(qp[pi].c[0].g, qp[pi].c[1].g, qp[k].c[0].g, qp[k].c[1].g); step = step || (u.x > 0.0f && u.z > 0.0f && abs(u.y / u.x - u.w / u.z) > 0.02f); }
            if (!(t.x & Q_EVEN) || t.y != s.y || max3(dl.x, dl.y, dl.z) * 255.0f * 16.0f > float(F.pad3)) list = 0u;
        }
        if (list == 3u && Q_FIRST(s) && (step || (s.z >> 16) * 16u > F.pad3)) { float3 W; if (!l_wide(gid, F, qp, qs, W) && (!step || l_alone(gid, F, qp, qs))) list = 0u; }      // (a shadow in it or beside it, and no wide one)
        float3 own; if (list == 3u) { if (l_sharp(gid, F, lut, qp, qs, own)) list = 0u; }
    } else if (!(s.x & Q_DONE)) {
        uint sun = Q_SUN(s.x); bool edge = sun == 3u;
        bits = s.w;
        for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
            uint k = uint(y) * F.width + uint(x);
            uint4 t = qs[k];
            if (!(t.x & Q_VALID) && sun != 0u) edge = true;       // beside an edge fewer pixels vouch for the sun: its 16 rays
            if (!(t.x & Q_VALID) || (t.x & (Q_LAYER | Q_DONE)) || qi[k] != qi[pi]) continue;
            float2 c0 = float2(qp[pi].a.w, qp[pi].b.w), c1 = float2(qp[k].a.w, qp[k].b.w);
            if (!(t.x & Q_EVEN) || any(abs(c0 - c1) > 0.05f * max(c0, c1) + 0.002f)) list = 0u;      // the surface's colour changes here
            uint ts = Q_SUN(t.x);
            if (sun != 0u && ts != 0u && ts != sun) edge = true;
            // (a lamp left out over there, as too faint or behind, says nothing)
            uint known = t.y | t.z | t.w, mine = s.y | s.z | s.w;
            bits |= mine & known & ((s.y ^ t.y) | (s.z ^ t.z) | t.w);
        }
        if (list == 3u) { if (bits) list = 1u; else if (edge) list = 2u; }
        s.x = (s.x & 0xfcffu) | (edge ? 0x100u : 0u);
    }
    if (F.nrays == 1u) { out8[pi] = list == 3u ? uchar4(0, 90, 0, 255) : list == 2u ? uchar4(255, 220, 0, 255) : list == 1u ? uchar4(uchar(ctz(bits) * 8u), uchar(popcount(bits) * 16u), s.w ? 255 : 120, 255) : (s.x & Q_LAYER) ? uchar4(0, 220, 220, 255) : (s.x & Q_VALID) ? uchar4(255, 0, 255, 255) : uchar4(230, 40, 30, 255); return; }   // (--debug shade-map)
    // the mirror image of a rough surface
    if (MORE_ON && (s.x & (Q_VALID | Q_MORE)) == (Q_VALID | Q_MORE)) {
        float3 M = 0.0f; bool ask;
        if (s.x & Q_ASK) { ask = !(s.x & Q_MAYBE) || mean[pi].w > 0.0h; M = unpack_light(qp[pi].pad); } else ask = !q_mirror(gid, F, qs, mean, M);
        if (ask && list == 0u) { M = unpack_light(qp[pi].pad); ask = false; }      // (few rays: a pixel at an edge)
        if (!ask) qp[pi].pad = pack_light(M);      // (for those who shade it again: `lean_look`, `quick_lamps`)
        if (ask) ql[4u * n + q_append(args, 4u)] = uint2(pi, list == 3u ? 1u : 0u); else qp[pi].a.rgb += M;
        if (ask && list == 3u) return;
    }
    if (list == 3u) {
        q_write(pi, ((s.x & Q_LAYER) ? l_sun(gid, F, qp, qs) : qp[pi].a.rgb) + q_lamps(qp[pi]) + (Q_SUN(s.x) == 1u ? qp[pi].b.rgb : float3(0.0f)), F, lut, out8, outf);
        return;
    }
    ql[list * n + q_append(args, list)] = uint2(pi | (list == 1u && (s.x & 0x100u) ? 0x80000000u : 0u), bits);
}

// the mirror image of a rough surface where four rays do not settle it (Q_ASK): MORE_RAYS in its lobe, 32 threads; a threadgroup is one pixel
kernel void mirror_more(uint tl [[thread_position_in_grid]], uint t [[thread_position_in_threadgroup]], SCENE_ARGS, device QPix* qp [[buffer(17)]], device const uint4* qs [[buffer(18)]], device const uint2* ql [[buffer(19)]],
        device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const uint* args [[buffer(27)]], constant QuickP& Q [[buffer(29)]]) {
    threadgroup float3 part[32];
    uint i = tl / 32u; part[t] = 0.0f; bool on = i < args[19]; uint pi = on ? ql[4u * F.width * F.height + i].x : 0u;
    if (on) {
        uint2 gid = uint2(pi % F.width, pi / F.width); uint k = t & 3u; constant SampleP& sp = SP[Q.si[k]];
        SCENE;
        float3 d = q_ray(F, sp, gid), Ng; Hit h = vis_geom(S, vis.read(gid, Q.si[k]).xy, sp.cam_pos.xyz, d, Ng); h.cov = 1.0f;
        Surf s = surface(S, h, d, h.t, Look{ h.t * F.pixel_angle, float4(sp.cam_pos.xyz, 1.0f) });
        float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec;
        float3 Nm = shine_normal(s.N, s.Ng, d), wr = s.bsdf * shine_cut(Nm, s.N, s.Ng) * (s.lobe != LOBE_PRINCIPLED ? mix(float3(f0d), s.base, s.metallic) : spec_albedo(mix(float3(f0d), s.base, s.metallic), env_brdf(S, max(dot(Nm, -d), 1e-4f), s.rough)));
        if ((fl(F) & F_HAZE) && s.haze) wr *= 1.0f - (1.0f - exp(-h.t / F.haze_dist)) * F.haze.w;
#ifdef ZN_LAMPSEE
        if (s.rough >= F.spec_rough_trace) wr = (fl(F) & F_HAZE) && s.haze ? s.bsdf * (1.0f - (1.0f - exp(-h.t / F.haze_dist)) * F.haze.w) : s.bsdf;
#endif
        if (s.rough < F.spec_rough_trace) wr *= metal_cut(s, d);
        float ar = max(s.rough * s.rough, 1e-4f), eps = 1e-4f + 2e-6f * length(s.P); float3 L = 0.0f;
        for (uint j = t; j < MORE_RAYS; j += 32u) {
            uint n = (j * 37u) & (MORE_RAYS - 1u); float u1 = (float(n) + 0.5f) / float(MORE_RAYS);
            float th = atan(ar * sqrt(u1 / (1.0f - u1))), ph = 2.0f * PI * (radical_inverse(n) + 0.0078125f);
#ifdef ZN_LAMPSEE
            if (s.rough >= F.spec_rough_trace) {
                float3 f0 = mix(float3(f0d), s.base, s.metallic); float2 eb = env_brdf(S, max(dot(Nm, -d), 1e-4f), s.rough); bool pr = s.lobe == LOBE_PRINCIPLED;
                L += (pr ? ms_gain(f0, eb) : float3(1.0f / max(eb.x + eb.y, 0.05f))) * lamps_shine(as, S, s, -d, eps, float2(u1, fract(ph / (2.0f * PI))), f0, pr ? float3(1.0f) : f0); continue;
            }
#endif
            float3 R = reflect(d, tangent_dir(Nm, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))));
            if (dot(R, s.Ng) <= 0.0f) R = reflect(d, Nm);
            L += shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, h.t, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, 0.5f * ar);
        }
        L *= wr / float(MORE_RAYS); part[t] = all(isfinite(L)) ? L : float3(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (on && t == 0u) { float3 L = 0.0f; for (uint k = 0; k < 32u; ++k) L += part[k]; qp[pi].a.rgb += L; qp[pi].pad = pack_light(L); if (ql[4u * F.width * F.height + i].y) q_write(pi, qp[pi].a.rgb + q_lamps(qp[pi]) + (Q_SUN(qs[pi].x) == 1u ? qp[pi].b.rgb : float3(0.0f)), F, lut, out8, outf); }
}
// the sun's visibility by the full path's own rays
// A penumbra wider than 5 x 5 pixels: the four rays of each, all 64 parts of the disc with the same weight.
// A wider one (the sun at 3 degrees) shows the edges of 64 fixed directions as lines, so there the four rays of 9 x 9 pixels, 256 directions. Whether it is that wide is asked of the
// 2 x 2 blocks (16 rays spread over the disc each): four rays alone differ by more than the shadow does.
bool q_sun_wide(uint2 gid, constant Frame& F, device const QPix* qp, device const uint4* qs, thread float& T) {
    if (!(lean(F) & 8u) || F.width < 16u || F.height < 16u) return false;
    uint key = qs[gid.y * F.width + gid.x].x >> 16; float sum = 0.0f, all = 0.0f;
    int2 me = int2(gid);
    gid = clamp(gid, uint2(6u), uint2(F.width, F.height) - 7u);
    int2 at = (int2(gid) - 4) & ~1; uint lo = 16u, hi = 0u, full = 0u;
    for (int by = 0; by < 5; ++by) for (int bx = 0; bx < 5; ++bx) {
        uint s = 0u, n = 0u;
        for (uint q = 0u; q < 4u; ++q) {
            int2 p = at + 2 * int2(bx, by) + int2(q & 1u, q >> 1); uint k = uint(p.y) * F.width + uint(p.x); uint4 t = qs[k];
            uint c = (t.x & (Q_VALID | Q_LAYER | Q_DONE)) == Q_VALID && (t.x >> 16) == key ? qp[k].sun : 0u;
            if (c == 0u) continue;
            int2 d = abs(p - int2(gid)); s += c - 1u; n++;
            if (d.x > 4 || d.y > 4) continue;
            float v = (d.x == 4 ? 1.0f : 2.0f) * (d.y == 4 ? 1.0f : 2.0f); sum += v * float(c - 1u); all += 4.0f * v;
        }
        if (n == 4u) { lo = min(lo, s); hi = max(hi, s); full++; }
    }
    if (full < 15u || hi - lo > 6u) return false;
    T = sum / all;
    QPart part = { qp, qs, F.width, F.height, uint(me.y) * F.width + uint(me.x) }; return part.at(me) >= 0.0f && fits<2>(part, T, 0.35f);
}
float3 q_sun(uint2 gid, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, texture2d_array<uint> vis, device const QPix* qp, device const uint4* qs) {
    // (beside an edge, where all round it is dark or lit, the wide window says nothing of a lit strip narrower than a pixel that runs along the edge: there its own 16 rays, as ever)
    float wide; if (q_sun_wide(gid, F, qp, qs, wide)) {
        bool edge = false;
        if (wide < 0.15f || wide > 0.85f) for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) edge = edge || !(qs[uint(y) * F.width + uint(x)].x & Q_VALID);
        if (!edge) return float3(wide);
    }
    float3 o[16], lo = 1e9f, hi = -1e9f, sum = 0.0f;
    uint n = min(F.nsamples, 16u);
    for (uint si = 0; si < n; ++si) {
        float3 d = q_ray(F, SP[si], gid), Ng; Hit h = vis_geom(S, vis.read(gid, si).xy, SP[si].cam_pos.xyz, d, Ng);
        float3 P = SP[si].cam_pos.xyz + d * h.t;
        o[si] = P + Ng * (1e-4f + 2e-6f * length(P));
        float3 t = transmittance(as, S, o[si], SP[si].sunt.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
        lo = min(lo, t); hi = max(hi, t); sum += t;
    }
    if (!any(hi - lo > 0.02f)) return sum / float(n);
    sum = 0.0f;
    for (uint si = 0; si < n; ++si) for (uint j = 0; j < 4u; ++j) sum += transmittance(as, S, o[si], SP[si].sun4[j].xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
    return sum / float(4u * n);
}
kernel void quick_sun(uint i [[thread_position_in_grid]], SCENE_ARGS, device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device float4* accum [[buffer(24)]],
        device const QPix* qp [[buffer(17)]], device const uint4* qs [[buffer(18)]], device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]]) {
    if (i >= args[11]) return;
    uint pi = ql[2u * F.width * F.height + i].x; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    q_write(pi, qp[pi].a.rgb + q_lamps(qp[pi]) + qp[pi].b.rgb * q_sun(gid, as, S, F, SP, vis, qp, qs), F, lut, out8, outf);
}
kernel void quick_lampbits(uint i [[thread_position_in_grid]], SCENE_ARGS, device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const QPix* qp [[buffer(17)]],
        device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]], device uint4* qv [[buffer(24)]], constant QuickP& Q [[buffer(29)]]) {
    if (i >= args[7]) return;
    uint2 e = ql[F.width * F.height + i]; uint pi = e.x & 0x7fffffffu; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    uint ph = (gid.x & 1u) + 2u * (gid.y & 1u), n = 0u; uint4 v = uint4(0x7fffu, 0u, 0u, 0u); float2 pw = 0.0f;
    for (uint li = 0; li < F.nlights && n < 3u; ++li) {
        if (!((e.y >> li) & 1u)) continue;
        uint w = 0u; bool fit = true;
        if (lean(F) & 8u) {       // (`quick_shade` has traced these four)
            uint kn = 0u; for (uint k = 0; k < Q_KEPT; ++k) if (((qp[pi].ids >> (5u * k)) & 31u) == li) kn = (qp[pi].rays >> (5u * k)) & 31u;
            if (kn) { for (uint j = 0; j < 4u; ++j) if ((kn >> j) & 1u) w |= 255u << (8u * j); v.x = (v.x & ~(31u << (5u * n))) | (li << (5u * n)); v[1u + n++] = w; continue; }
        }
        for (uint j = 0; j < 4u; ++j) {
            float3 t = q_lamp_ray(4u * j + ph, gid, lights[li], as, S, F, SP, vis);
            if (t.y > 1e-3f && t.y < 0.998f) {
                float2 e = min(log(max(t.xz, 1e-4f)) / log(t.y), 3.9f);
                if (pw.x == 0.0f) pw = e;
                fit = fit && abs(pow(t.y, pw.x) - t.x) < 0.01f && abs(pow(t.y, pw.y) - t.z) < 0.01f;       // (another glass: not shared)
            }
            w |= uint(rint(saturate(t.y) * 255.0f)) << (8u * j);
        }
        if (fit) { v.x = (v.x & ~(31u << (5u * n))) | (li << (5u * n)); v[1u + n++] = w; }
    }
    v.x |= (uint(rint(pw.x * 64.0f)) << 15) | (uint(rint(pw.y * 64.0f)) << 23);
    qv[pi] = v;
}
// (see `q_sure`; pre: object, face, seen, blocked; bit 31 the sun. only every second pixel, as on a chessboard, sends rays; a thread takes such a pixel and the one beside it,
// which has bit 0 of its face set)
kernel void lean_pre(uint2 gid [[thread_position_in_grid]], SCENE_ARGS, device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device float4* accum [[buffer(24)]],
        device uint4* pre [[buffer(17)]], device const uint4* qs [[buffer(18)]]) {
    if (gid.y >= F.height) return;
    SCENE;
    uint2 rest = uint2(2u * gid.x + (~gid.y & 1u), gid.y); gid.x = 2u * gid.x + (gid.y & 1u);
    if (rest.x < F.width) {
        uint si = q_first(rest); uint2 id = vis.read(rest, si).xy; uint4 r = uint4(0xffffffffu, 0u, 0u, 0u);
        if (id.x != 0xffffffffu) { float3 Ng; Hit h = vis_geom(S, id, SP[si].cam_pos.xyz, q_ray(F, SP[si], rest), Ng); if (h.ok) r = uint4(id.x, q_key(Ng) | 1u, 0u, 0u); }
        pre[rest.y * F.width + rest.x] = r;
    }
    if (gid.x >= F.width) return;
    uint pi = gid.y * F.width + gid.x, si = q_first(gid);
    pre[pi] = uint4(0xffffffffu, 0u, 0u, 0u);
    if (TWEEN && !(qs[pi].x & 4u)) return;
    uint2 id = vis.read(gid, si).xy; if (id.x == 0xffffffffu) return;
    GInst I = inst[id.x]; GMat m = mat[mat_index(S, I, mesh[I.mesh], id.y)];
    if ((m.flags & MF_ALPHA) || m.transmission > 0.0f || ((m.flags & MF_GRAPH) && m.zlobe == LOBE_GLOSSY)) return;
    float3 d = q_ray(F, SP[si], gid), Ng; Hit h = vis_geom(S, id, SP[si].cam_pos.xyz, d, Ng); if (!h.ok) return;
    float3 P = SP[si].cam_pos.xyz + d * h.t; uint a = 0u, b = 0u;
    h = lit_face(as, S, h, d);
    float3 E = cache_at(S, h.inst, h.prim, h.bary, h.front); float base = max3(E.x, E.y, E.z), faint = 0.0f;
    for (uint li = 0; li < F.nlights; ++li) {
        GLight l = lights[li]; if (l.p.z > 0.5f || l.u.w < 0.5f || q_behind(l, P, Ng)) continue;
        float3 u, v; float so; u = light_irr(as, S, l, P, Ng, Ng, 1e-4f, SP[si].lsmp.xy, v, so, float3(1.0f), v, base); float c = max3(u.x, u.y, u.z);
        if (so == 0.0f && c < 0.001f * base && faint + c < 0.005f * base) { faint += c; a |= 1u << li; b |= 1u << li; continue; }
        float3 t = q_lamp_ray(si, gid, l, as, S, F, SP, vis);
        if (min3(t.x, t.y, t.z) >= 0.998f) a |= 1u << li; else if (max3(t.x, t.y, t.z) <= 1e-3f) b |= 1u << li;
    }
    if ((fl(F) & F_SUN) && dot(Ng, SP[si].sun.xyz) > 0.0f) {
        float3 t = transmittance(as, S, P + Ng * (1e-4f + 2e-6f * length(P)), SP[si].sunt.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
        if (min3(t.x, t.y, t.z) >= 0.998f) a |= 1u << 31; else if (max3(t.x, t.y, t.z) <= 1e-3f) b |= 1u << 31;
    }
    pre[pi] = uint4(id.x, q_key(Ng), a, b);
}
// The pixels of the lamps' list whose rays all stand in their neighbours: no ray, no scene; the rest goes on to `quick_lamps` (ql2, args2)
kernel void lean_lamps(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const QPix* qp [[buffer(17)]], device const uint4* qs [[buffer(18)]],
                       device const uint2* ql [[buffer(19)]], device const uint4* qv [[buffer(24)]], device const uint* args [[buffer(27)]], device uint2* ql2 [[buffer(20)]], device atomic_uint* args2 [[buffer(21)]], texture3d<float> lut [[texture(2)]]) {
    if (i >= args[7]) return;
    uint2 e = ql[F.width * F.height + i]; uint pi = e.x & 0x7fffffffu; uint2 gid = uint2(pi % F.width, pi / F.width);
    uint sun = Q_SUN(qs[pi].x), m = e.y; bool all = true;
    float T = sun == 1u ? 1.0f : 0.0f; float3 c = qp[pi].a.rgb;
    if (e.x & 0x80000000u) all = q_sun_wide(gid, F, qp, qs, T);
    for (uint n = 0; n < Q_KEPT && all; ++n) {
        uint li = (qp[pi].ids >> (5u * n)) & 31u; if (li == 31u) continue;
        float3 t = float3(qp[pi].c[n].w);
        if ((e.y >> li) & 1u) {
            uint kn = q_shared(gid, li, F, qv, qs, t); all = kn == 0xffffu;
#ifdef ZN_SOFT
            all = soft_whole(kn, t);
#endif
            t /= 16.0f; m &= ~(1u << li);
        }
        c += float3(qp[pi].c[n].rgb) * t;
    }
    if (all && m == 0u) q_write(pi, c + qp[pi].b.rgb * T, F, lut, out8, outf);
    else ql2[F.width * F.height + q_append(args2, 1u)] = e;
}
kernel void quick_lamps(uint i [[thread_position_in_grid]], SCENE_ARGS, device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const QPix* qp [[buffer(17)]],
        device const uint4* qs [[buffer(18)]], device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]], device const uint4* qv [[buffer(24)]],
        constant QuickP& Q [[buffer(29)]]) {
    if (i >= args[7]) return;
    uint2 e = ql[F.width * F.height + i]; uint pi = e.x & 0x7fffffffu; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    uint sun = Q_SUN(qs[pi].x), kept = 0u;
    for (uint n = 0; n < Q_KEPT; ++n) { uint li = (qp[pi].ids >> (5u * n)) & 31u; if (li != 31u) kept |= 1u << li; }
    float3 cc, cs;
    if ((e.y & ~kept) == 0u) {       // every lamp in question is kept apart: only its rays are missing (with `lamps_ask` there are no such pixels here)
        float3 Tr[32];
        q_refine(gid, as, S, F, SP, lights, vis, e.y, qv, qs, Tr);
        cc = qp[pi].a.rgb; cs = qp[pi].b.rgb;
        for (uint n = 0; n < Q_KEPT; ++n) { uint li = (qp[pi].ids >> (5u * n)) & 31u; if (li != 31u) cc += float3(qp[pi].c[n].rgb) * (((e.y >> li) & 1u) ? Tr[li] : float3(qp[pi].c[n].w)); }
    } else {
        QPix q; uint4 st;
        if (!q_shade(gid, as, S, F, SP, Q, lights, sky, skyl, lut, vis, 0u, e.y, q, st, uint2(0u), uint2(0u), qv, qs)) return;
        cc = q.a.rgb; cs = q.b.rgb; if (MORE_ON && (st.x & Q_MORE)) cc += unpack_light(qp[pi].pad);
    }
    float3 T = (e.x & 0x80000000u) ? q_sun(gid, as, S, F, SP, vis, qp, qs) : float3(sun == 1u ? 1.0f : 0.0f);
    if (F.nrays == 2u) { uint c = 0u; for (uint li = 0; li < F.nlights; ++li) if ((e.y >> li) & 1u) { float3 u; c += 16u - popcount(q_shared(gid, li, F, qv, qs, u)); } out8[pi] = uchar4(c * 2u, popcount(e.y) * 20u, (e.y & ~kept) ? 255 : 0, 255); return; }
    q_write(pi, cc + cs * T, F, lut, out8, outf);
}
#endif
