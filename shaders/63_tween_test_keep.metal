// `tween_test` compares the two colours: where they agree the pixel is done, the others are drawn as always. `tween_mask_x` and `tween_mask_y` widen the drawn areas to what their shading reads
// round about. `tween_keep` stores a drawn picture's glass as two layers for the next pictures; `tween_lin` and `tween_half` do the same work for EXR files.

#if ZN_PART != 2
// two of the pictures read at a pixel (`first`: 0 its neighbours, 2 the same after the mirror image, 4 the group's ends): their mean, by time; how far they are from agreeing, 1 = the limit
struct TwSum { float3 c, mean; float off; uint first; };
TwSum tw_sum(device const half4* ab, uint2 gid, constant Frame& F, constant TwP& T, uint first, float wt, bool plain = false) {
    uint pi = gid.y * F.width + gid.x; float3 a = float3(ab[6u * pi + first].rgb), b = float3(ab[6u * pi + first + 1u].rgb), s = 0.0f, s2 = 0.0f; float n = 0.0f, dev = 0.0f, n9 = 0.0f; float3 ma = 0.0f, mb = 0.0f;
    for (int y = max(int(gid.y) - 2, 0); y <= min(int(gid.y) + 2, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 2, 0); x <= min(int(gid.x) + 2, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x); if (first && ab[6u * k + first].w > 5.0h) continue;
        float3 ka = float3(ab[6u * k + first].rgb), kb = float3(ab[6u * k + first + 1u].rgb), d = ka - kb; s += d; s2 += mix(ka, kb, wt);
        if (abs(x - int(gid.x)) <= 1 && abs(y - int(gid.y)) <= 1) { ma += ka; mb += kb; n9 += 1.0f; } n += 1.0f; dev += max3(abs(d.x), abs(d.y), abs(d.z)); }
    // the fine detail from the one read nearer to its pixels' middles, the slow changes by time; what the reading lost is given back in part (T.sharp)
    float La = saturate((first == 4u ? 1.0f : 2.5f) * ab[6u * pi + first].w), Lb = saturate(fmod(float(ab[6u * pi + first + 1u].w), 2.0f)), wa = (1.0f - wt) / (0.15f + La), wb = wt / (0.15f + Lb), wp = wb / (wa + wb);
    float g = plain ? 0.0f : first == 4u ? T.sharp1 : T.sharp; TwSum r; r.first = first; r.mean = s2 / n; r.c = mix(a + g * La * (a - ma / n9), b + g * Lb * (b - mb / n9), wp) + (wp - wt) * (s / n);
    s = abs(s / n); float3 d = abs(a - b); r.off = max(max3(s.x, s.y, s.z) / T.lo, max(max3(d.x, d.y, d.z) / T.hi, dev / n / T.lo2)); return r;
}
kernel void tween_test(uint2 gid [[thread_position_in_grid]], constant TwP& T [[buffer(10)]], constant Frame& F [[buffer(13)]], device uchar4* out8 [[buffer(15)]], device const half4* ab [[buffer(16)]],
        device uint* m [[buffer(17)]], device atomic_uint* count [[buffer(11)]], device const uint4* seen [[buffer(12)]], constant TwE& E [[buffer(24)]], device float4* outf [[buffer(18)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x; bool pane = seen[pi].w & TS_PANE, mirrors = ab[6u * pi + 2u].w < 5.0h; uint w = seen[pi].w; TwSum r = tw_sum(ab, gid, F, T, 0u, ab[6u * pi + 1u].w > 15.5h ? 0.0f : T.wb), v = r;
    float strict = pane || fmod(float(ab[6u * pi + 1u].w), 8.0f) > 3.5f ? T.pane : 1.0f;
    // a mirroring surface: whichever of the two motions explains the two pictures better; where one does so clearly it alone is what one sees there, and the usual limits hold
    bool lost = ab[6u * pi].w > 0.5h;
    bool two = !lost && fmod(float(ab[6u * pi + 1u].w), 16.0f) > 7.5f; float3 im = 0.0f;      // (two layers, each read by its own motion: both must agree)
    if (two) { strict = fmod(float(ab[6u * pi + 1u].w), 8.0f) < 3.5f ? 1.0f : E.pane2; TwSum q = tw_sum(ab, gid, F, T, 2u, T.wb, true); im = q.c - mix(float3(ab[6u * pi + 2u].rgb), float3(ab[6u * pi + 3u].rgb), T.wb); v.off = max(r.off, q.off); }
    else if (!lost && (w & TS_MIR)) {
        // two motions, one picture: that both neighbours agree along one of them proves nothing about what moves along the other (a shadow behind the pane, a trunk in it).
        // Taken is the usual motion where it fits well; the mirror's where the usual one is clearly wrong; else only what comes out the same either way
        bool keeps = fmod(float(ab[6u * pi + 1u].w), 4.0f) > 1.5f;      // (the usual motion finds the same mirrored object there)
        float well = strict; if (fmod(float(ab[6u * pi + 1u].w), 8.0f) < 3.5f) strict = 1.0f;
        // (a strong image that moves otherwise than what mirrors it: that the usual motion fits proves nothing, both must)
        if (!(keeps && r.off <= well) || (!pane && (w & TS_STRONG) && fmod(float(ab[6u * pi + 1u].w), 8.0f) > 3.5f)) {
            if (!mirrors) lost = true;
            else {
                TwSum q = tw_sum(ab, gid, F, T, 2u, T.wb); float3 e = abs(q.c - r.c);
                // (only what is nothing but a mirror: else two places of the pattern on it, or behind it, may agree by chance)
                if (r.off > 2.0f && (w & TS_PURE)) { v = q; v.first = 2u; }
                else if (max3(e.x, e.y, e.z) <= T.same) { v.c = 0.5f * (r.c + q.c); v.off = max(r.off, q.off); v.first = 2u; }
                else lost = true;
            }
        }
    }
    // (a shadow only this picture has, asked of one pixel in 2 x 2 and one place on the sun: its soft edge is drawn with it, 4 pixels round)
    for (int y = -4; y <= 4 && !lost; y += 2) for (int x = -4; x <= 4; x += 2) { int2 q = int2(gid) + int2(x, y); if (all(q >= 0) && q.x < int(F.width) && q.y < int(F.height) && (ab[6u * (uint(q.y) * F.width + uint(q.x))].w == 5.0h || (ab[6u * (uint(q.y) * F.width + uint(q.x))].w == 4.5h && max(abs(x), abs(y)) <= 2))) lost = true; }
    bool bad = lost || v.off > strict; float3 c = v.c;
    // the fine detail from the group's ends, where they agree with what the neighbours say
    if (!bad && v.first == 0u && ab[6u * pi + 4u].w < 5.0h) { TwSum e = tw_sum(ab, gid, F, T, 4u, E.we); if (e.off < 1.0f) { float3 ce = e.c + v.mean - e.mean, d = abs(ce - c); c = mix(c, ce, saturate(2.0f - max3(d.x, d.y, d.z) / T.ends)); } }
    c += im;
    // (counted by cause: behind a pane 8 more; 0 two motions, 1 to 6 as in `tween`, 7 the colours differ. REEVEE_TW_BOUND, a test: 1 << cause is not drawn)
    if (bad) { uint cause = (pane ? 8u : 0u) + (lost ? min(uint(ab[6u * pi].w), 6u) : 7u); atomic_fetch_add_explicit(&count[4u + cause], 1u, memory_order_relaxed); if ((uint(T.bound) >> cause) & 1u) bad = false; }
    out8[pi] = uchar4(uchar3(rint(clamp(c, 0.0f, 255.0f))), 255); m[pi] = bad ? 1u : 0u; if (E.two & 16u) outf[pi] = float4(clamp(c, 0.0f, 255.0f) / 255.0f, 1.0f);      // (made linear by `tween_lin`)
    if (T.taps == 4.0f) { out8[pi] = uchar4(ab[6u * pi + 2u].w > 5.0h ? uchar(ab[6u * pi + 3u].x * 50.0h) : 0, two ? 255 : 0, bad ? 255 : 0, 255); return; }
    if (T.taps == 3.0f) { out8[pi] = uchar4(seen[pi].x & 255u, reinterpret_cast<device const uint2*>(seen + F.width * F.height)[pi].x & 255u, (seen[pi].w & 63u) | (v.first ? 64u : 0u) | (bad ? 128u : 0u), 255); return; }      // (REEVEE_TW_ONLY=4: what it has seen, for looking into a fault)
    if (T.taps > 0.0f && bad) out8[pi] = lost ? uchar4(uchar(ab[6u * pi].w * 50.0h), 0, 0, 255) : v.first ? uchar4(0, 0, 255, 255) : pane ? uchar4(0, 255, 0, 255) : uchar4(255, 255, 0, 255);
    if (bad) atomic_fetch_add_explicit(&count[0], 1u, memory_order_relaxed);
}
// a drawn pixel's two layers: the linear picture less the mirror images its four samples have found (`layers_sum`)
kernel void tween_keep(uint2 gid [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device const float4* lin [[buffer(16)]], device const uint* m [[buffer(17)]], device const half4* mirs [[buffer(27)]], device half4* keep [[buffer(29)]], constant uint& all [[buffer(18)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x; if (!all && !m[pi]) return;
    float3 L = lin[pi].rgb, M = min(float3(mirs[pi].rgb), L); half has = mirs[pi].w; keep[2u * pi] = half4(half3(sqrt(max(L - M, 0.0f))), has); keep[2u * pi + 1u] = half4(half3(sqrt(max(M, 0.0f))), has);
}
// (--tween with --exr) The linear picture of the pixels taken from the neighbours. It begins with the neighbours' linear pictures at the two places (what the display clips is known there alone)
// and is then moved until the view transform shows the colour that `tween_test` found
inline float3 tw_lin(device const half4* s, float2 p, uint2 size) {
    p -= 0.5f; float2 f0 = floor(p), f = p - f0; int2 b = int2(f0), m = int2(size) - 1; float3 r[4];
    for (int i = 0; i < 4; ++i) { int2 q = clamp(b + int2(i & 1, i >> 1), int2(0), m); r[i] = float3(s[q.y * int(size.x) + q.x].rgb); }
    return mix(mix(r[0], r[1], f.x), mix(r[2], r[3], f.x), f.y);
}
kernel void tween_lin(uint2 gid [[thread_position_in_grid]], constant TwP& T [[buffer(10)]], constant Frame& F [[buffer(13)]], device float4* outf [[buffer(18)]], device const uint* m [[buffer(17)]], device const float4* places [[buffer(16)]],
        device const half4* la [[buffer(19)]], device const half4* lb [[buffer(20)]], texture3d<float> lut [[texture(2)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x; if (m[pi]) return;
    uint2 size = uint2(F.width, F.height); float4 p = places[pi]; float3 want = outf[pi].rgb;
    float wt = p.x < -5.0f ? 1.0f : p.z < -5.0f ? 0.0f : T.wb; float3 x = 0.0f;
    if (wt < 1.0f) x += (1.0f - wt) * tw_lin(la, p.xy, size); if (wt > 0.0f) x += wt * tw_lin(lb, p.zw, size);
    x = max(x, 1e-5f);
    for (int i = 0; i < 8; ++i) {
        float3 d = view_transform(F, lut, x), e = want - d; if (max3(abs(e.x), abs(e.y), abs(e.z)) < 0.0005f) break;
        float3 g = (view_transform(F, lut, x * 1.0905077f) - d) * 8.0f;      // (a stop's worth, from an eighth of one)
        x *= exp2(select(float3(0.0f), clamp(e / max(g, 1e-4f), -1.0f, 1.0f), g > 0.002f));
    }
    outf[pi] = float4(x, 1.0f);
}
kernel void tween_half(uint2 gid [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device const float4* lin [[buffer(16)]], device half4* o [[buffer(17)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x; o[pi] = half4(min(lin[pi], 65000.0f));
}
// the mask: bit 0 draw it, 1 its four samples are read by a pixel that is drawn (3 px), 2 its first rays are (7 px)
kernel void tween_mask_x(uint2 gid [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device const uint* m [[buffer(17)]], device uint* o [[buffer(16)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint r = 0u, row = gid.y * F.width; for (int x = max(int(gid.x) - 7, 0); x <= min(int(gid.x) + 7, int(F.width) - 1); ++x) if (m[row + uint(x)]) { int d = abs(x - int(gid.x)); r |= d == 0 ? 15u : d <= 1 ? 14u : d <= 3 ? 6u : 4u; }
    o[row + gid.x] = r;
}
kernel void tween_mask_y(uint2 gid [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device const uint* m [[buffer(16)]], device uint4* qs [[buffer(18)]], device atomic_uint* count [[buffer(11)]], device const uint4* seen [[buffer(12)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    // (what `l_sun` and `l_sharp` read behind a pane is a cross, 3 pixels wide: its corners need no samples there)
    bool pane = seen[gid.y * F.width + gid.x].w & TS_PANE;
    uint r = 0u; for (int y = max(int(gid.y) - 7, 0); y <= min(int(gid.y) + 7, int(F.height) - 1); ++y) { int d = abs(y - int(gid.y)); uint k = m[uint(y) * F.width + gid.x]; r |= k & (d == 0 ? 7u : d <= 1 || (d <= 3 && (!pane || (k & 8u))) ? 6u : 4u); }
    qs[gid.y * F.width + gid.x] = uint4(r, 0u, 0u, 0u);
    if (r & 2u) atomic_fetch_add_explicit(&count[1], 1u, memory_order_relaxed); if (r & 4u) atomic_fetch_add_explicit(&count[2], 1u, memory_order_relaxed);
}
#endif
