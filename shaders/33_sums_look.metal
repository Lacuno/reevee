// Puts the parts of edge and glass pixels together. `lean_sum` and `layers_sum` add the lists' light to the samples; `lean_look` weighs each surface with its share of the pixel, writes the pixel, or
// asks for more samples where they differ too much; `lean_join` does the same after that second round. Out: finished pixels.

#if ZN_PART != 2
// a sample of `lean_shade`
kernel void lean_sum(uint i [[thread_position_in_grid]], device const uint* la [[buffer(24)]], device const uint* le [[buffer(29)]], device half4* lr [[buffer(27)]], LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= min(la[round * 4u + 3u], q.heads)) return;
    uint2 at = q.head[i]; if (all(at == 0xffffffffu)) return;
    uint e = le[(round ? la[3] : 0u) + i]; float3 L = float3(lr[e].rgb), im = 0.0f;
    for (uint u = at.y; u != 0xffffffffu; u = q.use[u].next) { device const LMir& m = q.mir[q.use[u].at >> 1]; float3 v = float3(q.use[u].w) * ((q.use[u].at & 1u) ? float3(m.d) : float3(m.o)); L += v; im += v; }
    float Y = dot(im, float3(1.0f / 3.0f));
    for (uint k = at.x; k != 0xffffffffu; k = q.surf[k].next) {
        L += float3(q.surf[k].N);
        for (uint r = q.surf[k].seen; r != 0xffffffffu; r = q.ray[r].next) L += float3(q.ray[r].c);
    }
    if (finite(L)) lr[e] = half4(half3(min(L, 6e4f)), half(finite(Y) ? clamp(Y, 0.0f, 6e4f) : 0.0f));
}
// `quick_layers` with its rays left for later: two threads a pixel, two samples each (lr: 16 bytes a sample, its light and `trail`)
kernel void layers_shade(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS, device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]], device uint4* lr [[buffer(18)]], constant QuickP& Q [[buffer(29)]]) {
    if (i >= 2u * args[15]) return;
    uint pi = ql[3u * F.width * F.height + (i >> 1)].x; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    Later q = later_of(ln, ld, round); float4 mir[7]; float3 apart[4]; uint tr, ph = (gid.x & 1u) + 2u * (gid.y & 1u);
    for (uint m = 0; m < 7u; ++m) mir[m] = float4(-1.0f);
    for (uint k = 2u * (i & 1u), e = k + 2u; k < e; ++k) {
        uint j = (k * 2u + (k >> 1)) & 3u;       // 0 2 1 3
        mir[0].w = float(k & 1u); q.k = k;      // (a pane's weak mirror image is traced in the first and the third sample, the next one takes it over)
        float3 c = lean_sample<true>(gid, Q.si[j], 4u * j + ph, tr, apart, mir, as, S, F, SP, lights, sky, skyl, vis, nullptr, nullptr, q);
        lr[2u * i + (k & 1u)] = uint4(as_type<uint3>(c), tr);
    }
    if (i < q.heads) q.head[i] = q.last;
}
kernel void layers_sum(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], texture3d<float> lut [[texture(2)]], LATER_ARGS, device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]],
                       device const uint4* lr [[buffer(18)]], device QPix* qp [[buffer(20)]], device uint4* qs [[buffer(21)]], device half4* mirs [[buffer(22)]]) {
    if (i >= args[15]) return;
    Later q = later_of(ln, ld, round); if (2u * i + 1u >= q.heads) return;
    bool first = false; float3 own4[4]; float3 L[4], un[4], su = 0.0f, st = 0.0f, lu = 0.0f, lt = 0.0f; bool even = true;
    for (uint k = 0; k < 4u; ++k) { uint4 v = lr[4u * i + k]; L[k] = as_type<float3>(v.xyz); un[k] = own4[k] = 0.0f; even = even && v.w == lr[4u * i].w; }
    float3 all4 = 0.0f;      // (--tween: what of it is mirror images)
    for (uint h = 0; h < 2u; ++h) {
        uint2 at = q.head[2u * i + h];
        for (uint u = at.y; u != 0xffffffffu; u = q.use[u].next) { device const LMir& m = q.mir[q.use[u].at >> 1]; float3 im = float3(q.use[u].w) * ((q.use[u].at & 1u) ? float3(m.d) : float3(m.o)); L[q.use[u].who] += im; if (F.pad6) all4 += im; }
        for (uint n = at.x; n != 0xffffffffu; n = q.surf[n].next) {
            device const LSurf& s = q.surf[n]; uint k = s.who & 3u; bool apart = (s.who >> 2) & 1u; first = first || (apart && ((s.who >> 3) & 1u)); float3 sun = 0.0f, lamps = 0.0f;
            for (uint r = s.seen; r != 0xffffffffu; r = q.ray[r].next) if (q.ray[r].li == 31u) sun += float3(q.ray[r].c); else lamps += float3(q.ray[r].c);
            L[k] += float3(s.N);
            if (apart) { if (s.ask >> 31) { su += float3(s.sun); st += sun; un[k] += float3(s.sun); } lu += float3(s.kd); lt += lamps; un[k] += float3(s.kd); own4[k] += sun + lamps; } else L[k] += sun + lamps;
        }
    }
    float3 sum = 0.0f, lo = 1e9f, hi = -1e9f;
    for (uint k = 0; k < 4u; ++k) { if (!finite(L[k])) L[k] = 0.0f; sum += L[k]; lo = min(lo, L[k] + un[k]); hi = max(hi, L[k] + un[k]); }
    uint r_own = 0u;
    if (first) { float3 a = 1e9f, b = -1e9f; for (uint k = 0; k < 4u; ++k) { a = min(a, L[k] + own4[k]); b = max(b, L[k] + own4[k]); } a = view_transform(F, lut, b) - view_transform(F, lut, a); r_own = uint(255.0f * max3(a.x, a.y, a.z)); }
    if (F.pad6) mirs[ql[3u * F.width * F.height + i].x] = half4(half3(finite(all4) ? min(all4 * 0.25f, 6e4f) : float3(0.0f)), 1.0h);
    layer_store(ql[3u * F.width * F.height + i].x, F, lut, sum * 0.25f, su * 0.25f, st * 0.25f, lu * 0.25f, lt * 0.25f, lo, hi, lr[4u * i].w, even, qp, qs, first, r_own);
}
// What the even pixels round an edge pixel show of the same face, from the darkest to the brightest: two to four picked samples that all lie in a shadow agree and say
// nothing of the lit ones beside them. inst = ~0: of any face (no pixel shows this one: a speck darker or brighter than all round it is suspect). 0: no such pixel, 2: a pane.
uint l_face(uint2 gid, constant Frame& F, uint inst, uint key, device const QPix* qp, device const uint4* qs, device const uint* qi, thread float3& lo, thread float3& hi, int R) {
    uint any = 0u; lo = 1e9f; hi = 0.0f;
    for (int y = max(int(gid.y) - R, 0); y <= min(int(gid.y) + R, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - R, 0); x <= min(int(gid.x) + R, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x); uint4 t = qs[k];
        if ((t.x & Q_LAYER) && (lean(F) & 4u) && qi[k] == inst) {      // (a pane: what its four samples show)
            device const half4* m = qp[k].c; float3 c = qp[k].a.rgb + float3(m[1].rgb) + float3(m[0].w, m[1].w, m[2].w); lo = min(lo, c); hi = max(hi, c); any = 2u; continue;
        }
        if (!(t.x & Q_VALID) || (t.x & (Q_LAYER | Q_DONE)) || (inst != 0xffffffffu && (qi[k] != inst || (t.x >> 16) != (key >> 16)))) continue;
        float3 c = qp[k].a.rgb + q_lamps(qp[k]), b = qp[k].b.rgb; uint sun = Q_SUN(t.x), kn = qp[k].sun;
        lo = min(lo, c + (sun == 1u ? b : sun == 3u && kn ? b * (float(kn - 1u) * 0.25f) : float3(0.0f)));
        hi = max(hi, c + (sun == 1u ? b : sun == 3u ? b * (kn ? float(kn - 1u) * 0.25f : 1.0f) : float3(0.0f)));
        any = max(any, 1u);
    }
    return any;
}
// the two looks: how far a surface's samples lie apart on the screen; and the sum
template <bool LAST>
void l_look(uint i, constant Frame& F, device uchar4* out8, device float4* outf, texture3d<float> lut, device const QPix* qp, device const uint4* qs, device const uint2* ql, device const uint* args,
            device LPlan* lp, device atomic_uint* la, device uint* le, device const half4* lr, constant QuickP& Q, constant uint4& W, constant SampleP* SP, thread const Scn& S, texture2d_array<uint> vis, device const uint* qi, device half4* mirs) {
    if (i >= args[3]) return;
    uint pi = ql[i].x; LPlan p = lp[i];
    if (LAST && !(p.mask >> 16)) return;       // (done by the first look)
    uint2 gid = uint2(pi % F.width, pi / F.width);
    uint four = (1u << Q.si[0]) | (1u << Q.si[1]) | (1u << Q.si[2]) | (1u << Q.si[3]), more = 0u, have = (p.mask | p.mask >> 16) & 0xffffu;
    float3 acc = 0.0f; float Y = 0.0f;      // (how bright the mirror images in it are, for --tween's two layers)
    const uint own = Q_VALID | Q_MORE; float3 M = MORE_ON && (qs[pi].x & (own | Q_LAYER | Q_ASK)) == own ? unpack_light(qp[pi].pad) : float3(0.0f); float yM = dot(M, float3(1.0f / 3.0f));      // (a rough mirror's image, from the pixels round it)
    float some = float(W.x), all16 = float(W.y);      // levels (weighted by the surface's share): from here on more samples, from here on all
    if (p.info & 1u) {
        float3 own; bool sharp = l_sharp(gid, F, lut, qp, qs, own); acc = sharp ? own : l_sun(gid, F, qp, qs);
        if (LAST) { // (all 16 anew at a sharp shadow edge: the first four look at other parts of the lamps in each pixel of a 2 x 2 block, which would show as dots)
            uint n = have == 0xffffu ? 0u : (lean(F) & 4u) ? qs[pi].w & 255u : 4u; float3 s = float(n) * acc; if (F.pad6) Y = float(n) * dot(float3(mirs[pi].rgb), float3(1.0f / 3.0f)); for (uint m = have; m; m &= m - 1u) { half4 v = lr[i * 16u + ctz(m)]; s += float3(v.rgb); Y += float(v.w); n++; } acc = s / float(n); Y /= float(n); }
        else {
            bool alone = Q_FIRST(qs[pi]) && !ql[i].y && l_alone(gid, F, qp, qs);      // (its own shadows count, its neighbours' do not)
            float r = float(alone ? max(qs[pi].z & 0xffffu, qs[pi].z >> 16) : qs[pi].z & 0xffffu); float3 vown = view_transform(F, lut, own);        // its four samples' own range; and the steps to the pixels round it (an edge between the four samples)
            for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
                uint k = uint(y) * F.width + uint(x); if (!(qs[k].x & Q_LAYER)) continue;
                float3 dl = abs(qp[k].b.rgb - qp[pi].b.rgb); if ((alone || qs[k].y != qs[pi].y) && (lean(F) & 4u)) { device const half4* c = qp[k].c; dl = abs(view_transform(F, lut, qp[k].a.rgb + float3(c[1].rgb) + float3(c[0].w, c[1].w, c[2].w)) - vown); }      // (another thing: with the shadows it has)
                r = max(r, (qs[k].y == qs[pi].y ? 0.5f : 1.0f) * 255.0f * max3(dl.x, dl.y, dl.z));
            }
            if (sharp) more = 0xffffu; else if (r > float(W.w)) more = 0xffffu & ~four; else if (r > float(W.z)) more = l_pick(0xffffu & ~four, 4u, 0u);
        }
    } else for (uint l = 0; l < 16u; ++l) {
        uint m = 0u; for (uint k = l; k < 16u; ++k) if (((p.lead[k / 8u] >> (4u * (k % 8u))) & 15u) == l) m |= 1u << k;
        if (!(m & (1u << l))) continue;
        uint got = m & have, n = popcount(m), g = popcount(got);
        float3 lo = 1e9f, hi = 0.0f, s = 0.0f; float ys = 0.0f;
        for (uint q = got; q; q &= q - 1u) { half4 v = lr[i * 16u + ctz(q)]; ys += float(v.w) + yM; float3 c = float3(v.rgb) + M; lo = min(lo, c); hi = max(hi, c); s += c; }
        bool known = p.info & 4u;
        if (known) { float3 c = qp[pi].a.rgb + q_lamps(qp[pi]) + qp[pi].b.rgb * (float(ql[i].y - 1u) / 65535.0f); lo = min(lo, c); hi = max(hi, c); s += 4.0f * c; g += 4u; ys *= float(g) / float(g - 4u); }
        acc += s * (float(n) / float(g)); Y += ys * (float(n) / float(g));
        if (LAST || g == n) continue;
        float3 dl = view_transform(F, lut, hi) - view_transform(F, lut, lo);
        float r = 255.0f * max3(dl.x, dl.y, dl.z) * float(n) / 16.0f;
        uint2 id = vis.read(gid, l).xy;
        if (known) { if (r > 12.0f) more |= m & ~got & ~four; continue; }
        if (r <= all16 && id.x != 0xffffffffu) {      // the mean against the pixels beside it (a pattern too: four picks that all hit a thin line gave the whole pixel its colour, cut bricks sparkled)
            float3 a, b, Ng; vis_geom(S, id, SP[l].cam_pos.xyz, q_ray(F, SP[l], gid), Ng); s /= float(g);
            uint f = l_face(gid, F, id.x, q_key(Ng), qp, qs, qi, a, b, 2);      // (5 x 5 at once: the one dark pixel of a fence slat vouched for dark picks beside the shadow's edge)
            
            if (f) { dl = view_transform(F, lut, b) - view_transform(F, lut, a); if (255.0f * max3(dl.x, dl.y, dl.z) * float(n) / 16.0f > (f == 2u ? all16 : some)) r = 1e9f; }      // (an edge behind the pane close by; or a shadow's edge on the face: between dark and bright every wrong mean would pass)
            if (f) { dl = abs(view_transform(F, lut, s) - view_transform(F, lut, clamp(s, a, b))); if (255.0f * max3(dl.x, dl.y, dl.z) * float(n) / 16.0f > some * 0.5f) r = 1e9f; }
            else if (n < 16u) r = 1e9f;      // (a face that fills the pixel is no edge: a floor whose pixels are all shaded here has nobody to ask. slivers under 4 samples too, they were compared with any face round them: dark specks on a fence, a wire in dashes)
        }
        if (r > ((p.info & 2u) ? 6.0f : all16)) more |= m & ~got; else if (r > some) more |= l_pick(m & ~got, 4u, 0u);
    }
    if (!LAST && more) {
        for (uint m = more; m; m &= m - 1u) le[atomic_load_explicit(&la[3], memory_order_relaxed) + l_append(la, 1u)] = i << 4 | ctz(m);
        lp[i].mask = p.mask | more << 16;
        return;
    }
    if (!(p.info & 1u)) { acc /= 16.0f; Y /= 16.0f; }
    if (F.pad6 && (LAST || !(p.info & 1u))) { float3 c = float3(mirs[pi].rgb); float y = dot(c, float3(1.0f / 3.0f)); mirs[pi] = half4(half3(y > 1e-6f ? min(c * (Y / y), 6e4f) : float3(Y)), 1.0h); }
    if (F.nrays == 3u) { uint n = popcount(have) + ((p.info & 1u) ? 4u : 0u); out8[pi] = uchar4((p.info & 1u) ? 255 : 0, uchar(n * 15u), LAST ? 255 : 0, 255); return; }      // (--debug lean-map)
    q_write(pi, acc, F, lut, out8, outf);
}
#define LLOOK_ARGS uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], texture3d<float> lut [[texture(2)]], device const QPix* qp [[buffer(17)]], \
    device const uint4* qs [[buffer(18)]], device const uint2* ql [[buffer(19)]], device const uint* args [[buffer(27)]], device LPlan* lp [[buffer(20)]], device atomic_uint* la [[buffer(24)]], device uint* le [[buffer(29)]], \
    device const half4* lr [[buffer(21)]], constant QuickP& Q [[buffer(22)]], constant uint4& W [[buffer(23)]], \
    device const packed_float3* pos [[buffer(1)]], device const uint* idx [[buffer(4)]], device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* qi [[buffer(8)]], device half4* mirs [[buffer(28)]], constant SampleP* SP [[buffer(14)]], texture2d_array<uint> vis [[texture(3)]]
kernel void lean_look(LLOOK_ARGS) { Scn S = {}; S.pos = pos; S.idx = idx; S.mesh = mesh; S.inst = inst; S.F = &F; l_look<false>(i, F, out8, outf, lut, qp, qs, ql, args, lp, la, le, lr, Q, W, SP, S, vis, qi, mirs); }
kernel void lean_join(LLOOK_ARGS) { Scn S = {}; S.pos = pos; S.idx = idx; S.mesh = mesh; S.inst = inst; S.F = &F; l_look<true>(i, F, out8, outf, lut, qp, qs, ql, args, lp, la, le, lr, Q, W, SP, S, vis, qi, mirs); }
#endif
