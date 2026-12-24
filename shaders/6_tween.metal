// ------------------------------------------------------------------------------------- pictures between two finished ones (--tween)
// A frame between two finished ones (A before it, B after it) takes each pixel from both, moved along by the exact motion of the surface it shows. Where the two agree the
// pixel is their mean, weighted by time; the others are drawn as always. `tween` fetches the two colours, `tween_test` compares them, `tween_mask_x/_y` widen the mask to
// what the drawing of a pixel reads around it.
#if ZN_PART != 2
struct TwCam { float4 pos, x, y, z; };      // x, y: unit axis, w: the picture's width and height at distance 1; pos.w, z.w: the shift along them
struct TwE { float we; uint ends, two; float pane2; };      // we: how far between the group's two ends; ends: 1 they are not the two pictures beside this one
struct TwP { float wb, hi, lo, spread, lo2, taps, sharp, pane, ends, sharp1, same, bound; };
inline float2 tw_px(TwCam c, float3 P, uint2 size, thread float& depth) {
    float3 v = P - c.pos.xyz; depth = dot(v, c.z.xyz);
    return float2((dot(v, c.x.xyz) / depth - c.pos.w) / c.x.w + 0.5f, 0.5f - (dot(v, c.y.xyz) / depth - c.z.w) / c.y.w) * float2(size);
}
inline float tw_w(float x) { x = abs(x); if (x < 1e-4f) return 1.0f; if (x >= 3.0f) return 0.0f; float a = M_PI_F * x; return 3.0f * sin(a) * sin(a / 3.0f) / (a * a); }
// the picture at `p` (pixels, centres at .5): Lanczos over 6 x 6, held within what the four nearest show, a little room given
// the six weights at once: every sine of the six is one of two angles turned by a fixed step
inline void tw_six(float f, thread float* w) {
    if (f < 2e-4f || f > 0.9998f) { for (int i = 0; i < 6; ++i) w[i] = i == (f < 0.5f ? 2 : 3) ? 1.0f : 0.0f; return; }
    float c1, s1 = sincos(M_PI_F * f, c1), c3, s3 = sincos(M_PI_F * f / 3.0f, c3); (void)c1;
    const float C[6] = {-0.5f, 0.5f, 1.0f, 0.5f, -0.5f, -1.0f}, S[6] = {-0.8660254f, -0.8660254f, 0.0f, 0.8660254f, 0.8660254f, 0.0f};      // cos, sin of (i - 2) 60 degrees
    for (int i = 0; i < 6; ++i) { float x = M_PI_F * (float(i - 2) - f); w[i] = 3.0f * ((i & 1) ? s1 : -s1) * (S[i] * c3 - C[i] * s3) / (x * x); }
}
float3 tw_fetch(device const uchar4* src, float2 p, uint2 size) {
    p -= 0.5f; float2 f0 = floor(p), f = p - f0; int2 b = int2(f0);
    if (all(min(f, 1.0f - f) < 0.004f)) { int2 q = clamp(int2(rint(p)), int2(0), int2(size) - 1); return float3(src[q.y * int(size.x) + q.x].rgb); }
    float wx[6], wy[6], sx = 0.0f, sy = 0.0f; tw_six(f.x, wx); tw_six(f.y, wy); for (int i = 0; i < 6; ++i) { sx += wx[i]; sy += wy[i]; }
    float3 s = 0.0f; half3 lo = 256.0h, hi = -1.0h; int xs[6]; for (int x = 0; x < 6; ++x) xs[x] = clamp(b.x + x - 2, 0, int(size.x) - 1);
    for (int y = 0; y < 6; ++y) { float3 r = 0.0f; device const uchar4* row = src + clamp(b.y + y - 2, 0, int(size.y) - 1) * int(size.x); for (int x = 0; x < 6; ++x) {
        half3 c = half3(row[xs[x]].rgb); r += float3(c) * wx[x];
        if (x >= 1 && x <= 4 && y >= 1 && y <= 4) { lo = min(lo, c); hi = max(hi, c); } } s += r * wy[y]; }
    return clamp(s / (sx * sy), float3(lo), float3(hi));
}
// a finished picture's panes as two layers in linear light, `keep`: 2 x half4 a pixel, what lies behind the pane (with all but the mirror images) and the mirror images; w: 1 there is
// such a pair. Kept as square roots, for thin dark lines read between pixels keep their weight as in the picture itself, not in linear light. Read as `tw_fetch` does, from the pixels that have one; the four nearest must
float3 tw_layer(device const half4* keep, uint which, float2 p, uint2 size, thread bool& ok) {
    p -= 0.5f; float2 f0 = floor(p), f = p - f0; int2 b = int2(f0); float wx[6], wy[6]; tw_six(f.x, wx); tw_six(f.y, wy);
    float3 s = 0.0f, lo = 1e9f, hi = -1e9f; float n = 0.0f;
    for (int y = 0; y < 6; ++y) for (int x = 0; x < 6; ++x) {
        int2 q = clamp(b + int2(x - 2, y - 2), int2(0), int2(size) - 1); half4 c = keep[2u * (uint(q.y) * size.x + uint(q.x)) + which]; bool near = x >= 2 && x <= 3 && y >= 2 && y <= 3; float w = wx[x] * wy[y];
        if (c.w < 0.5h) { if (near && abs(w) > 0.01f) ok = false; continue; }
        s += w * float3(c.rgb); n += w; if (x >= 1 && x <= 4 && y >= 1 && y <= 4) { lo = min(lo, float3(c.rgb)); hi = max(hi, float3(c.rgb)); } }
    if (n < 0.5f) { ok = false; return 0.0f; }
    s = clamp(s / n, lo, hi); return s * s;
}
// both layers at p
void tw_pair(device const half4* keep, float2 p, uint2 size, thread bool& ok, thread float3& B, thread float3& M) {
    p -= 0.5f; float2 f0 = floor(p), f = p - f0; int2 b = int2(f0); float wx[6], wy[6]; tw_six(f.x, wx); tw_six(f.y, wy); float n = 0.0f; B = 0.0f; M = 0.0f; float3 lb = 1e9f, hb = -1e9f, lm = 1e9f, hm = -1e9f;
    for (int y = 0; y < 6; ++y) for (int x = 0; x < 6; ++x) {
        int2 q = clamp(b + int2(x - 2, y - 2), int2(0), int2(size) - 1); uint k = 2u * (uint(q.y) * size.x + uint(q.x)); half4 c = keep[k]; bool near = x >= 2 && x <= 3 && y >= 2 && y <= 3; float w = wx[x] * wy[y];
        if (c.w < 0.5h) { if (near && abs(w) > 0.01f) ok = false; continue; }
        float3 c0 = float3(c.rgb), c1 = float3(keep[k + 1u].rgb); B += w * c0; M += w * c1; n += w; if (x >= 1 && x <= 4 && y >= 1 && y <= 4) { lb = min(lb, c0); hb = max(hb, c0); lm = min(lm, c1); hm = max(hm, c1); } }
    if (n < 0.5f) { ok = false; return; }
    B = clamp(B / n, lb, hb); M = clamp(M / n, lm, hm); B *= B; M *= M;
}
// what the middle of a pixel shows, panes passed: object, triangle, depth, marks (TS_*). Behind the picture's pixels a second table, 8 bytes each: what a mirroring first
// surface shows there, its object and the depth of its mirror image. `mir`: the rest of the mirrored place, for this picture alone: triangle, place in it, mirroring object and triangle
#define TS_PANE 1u
#define TS_SUNASK 2u       // (asked of one pixel in 2 x 2: does it face the sun, does it see it; which lamps light it, and in a table of their own which of them it sees)
#define TS_LAMPASK 8u
#define TS_VEIL 256u      // the first surface is half clear and has a colour of its own: two things at once, each with its own motion
#define TS_STRONG 4u      // a fifth and more of its light is the mirror image
#define TS_PURE 1024u     // nothing but a mirror: no colour of its own, nothing behind it
#define TS_CURVE 512u     // it mirrors, but is no flat face: no motion of its mirror image is known
#define TS_MIR 32u
#define TS_ODD 64u        // something seen, looked through or mirrored here changes its look unevenly: drawn
#define TS_THROUGH(w) ((w) >> 13)      // which layers it looks through to get there (0: none)
#define TS_ODDMIR 128u    // it is the mirror image that does
// (a round thing shaded smooth is not flat, not even in the middle of its faces, where its normal is the face's)
inline bool tw_flat(thread const Scn& S, Hit h) { GMesh M = S.mesh[S.inst[h.inst].mesh]; uint k = M.idx_off + h.prim * 3u; float3 a = normalize(float3(S.nrm[M.vtx_off + S.idx[k]])), b = normalize(float3(S.nrm[M.vtx_off + S.idx[k + 1u]])), c = normalize(float3(S.nrm[M.vtx_off + S.idx[k + 2u]])); return min(dot(a, b), dot(a, c)) > 0.9999f; }
inline bool tw_clear(thread const Scn& S, Hit h, float3 o, float3 d) { GInst I = S.inst[h.inst]; GMat m = S.mat[mat_index(S, I, S.mesh[I.mesh], h.prim)]; return m.transmission > 0.05f || ((m.flags & MF_CLEAR) && surface(S, h, d, h.t, Look{ h.t * S.F->pixel_angle, float4(o, 1.0f) }).transmission > 0.05f); }
inline uint tw_odd(constant uint* odd, uint inst) { if (odd[0] > 32u) return TS_ODD; for (uint i = 0; i < odd[0]; ++i) if (odd[1u + i] == inst) return TS_ODD; return 0u; }      // (their number, then the first 32; from odd + 33 in the same way what moves: seen in a mirror it counts too, for the panes behind the first show it a little beside)
// does the way from o along d (to tmax) cross one of the boxes in which something moves in this group of pictures? Only there a shadow can come and go
inline bool tw_crosses(constant float4* box, uint n, float3 o, float3 d, float tmax) {
    float3 r = 1.0f / select(d, float3(1e-9f), abs(d) < 1e-9f);
    for (uint i = 0; i < n; ++i) { float3 a = (box[2u * i].xyz - o) * r, b = (box[2u * i + 1u].xyz - o) * r, lo = min(a, b), hi = max(a, b); if (max(max3(lo.x, lo.y, lo.z), 0.0f) <= min(min3(hi.x, hi.y, hi.z), tmax)) return true; }
    return false;
}
// Behind those two tables a third, a number a pixel: how many levels on the screen the lamps' and the sun's highlights add there (without their shadows); and a fourth, four
// words for each 2 x 2 pixels: what is asked for, a bit for each lamp and the last one for the sun, and how much of its light comes through, 0 to 7, in three more words of such bits
inline device float* tw_glint(device uint4* s, uint n) { return reinterpret_cast<device float*>(s + n) + 2u * n; }
inline device const float* tw_glint(device const uint4* s, uint n) { return reinterpret_cast<device const float*>(s + n) + 2u * n; }
inline float tw_glint9(device const uint4* s, int2 p, uint2 size) { device const float* g = tw_glint(s, size.x * size.y); float v = 0.0f; for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) { int2 q = clamp(p + int2(x, y), int2(0), int2(size) - 1); v += g[uint(q.y) * size.x + uint(q.x)]; } return v / 9.0f; }
inline uint tw_cell(uint2 p, uint2 size) { return (p.y >> 1) * ((size.x + 1u) >> 1) + (p.x >> 1); }
inline device const uint4* tw_lamps(device const uint4* s, uint2 size) { uint n = size.x * size.y; return reinterpret_cast<device const uint4*>(tw_glint(s, n) + ((n + 3u) & ~3u)); }
inline void tw_note(thread uint4& t, uint k, float3 v) { uint l = uint(rint(7.0f * saturate(max3(v.x, v.y, v.z)))); t.x |= 1u << k; t.y |= (l & 1u) << k; t.z |= ((l >> 1) & 1u) << k; t.w |= (l >> 2) << k; }
float tw_shine(thread const Scn& S, constant Frame& F, instance_acceleration_structure as, texture3d<float> lut, thread const Surf& s, Hit h, float3 d, float3 sun) {
    if (s.lobe == LOBE_DIFFUSE) return 0.0f;
    float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec; float3 f0 = s.lobe == LOBE_PRINCIPLED ? mix(float3(f0d), s.base, s.metallic) : s.base, f90 = s.lobe == LOBE_PRINCIPLED ? float3(1.0f) : f0, H = 0.0f, D = 0.0f;
    float rs = max(s.rough, 0.08f); float3 diffw = (1.0f - s.transmission) * (1.0f - s.metallic) * s.base * (s.lobe == LOBE_PRINCIPLED ? 1.0f : 0.0f);
    if (fl(F) & F_SUN) { float c = dot(s.N, sun); if (c > 0.0f && dot(s.Ng, sun) > 0.0f) { H += F.sun_irr.rgb * c * ggx_spec(s.N, -d, sun, rs, f0, f90); D += F.sun_irr.rgb * c; } }
    float3 L, vis; float so; uint nl = min(F.nlights, 31u);      // (first those that can glint, the wide lamps only where one does)
    for (uint k = 0; k < nl; ++k) if (S.lights[k].p.z <= 0.5f && lamp_type(S.lights[k]) > 1.5f) { float3 e = light_irr(as, S, S.lights[k], s.P, s.N, s.Ng, 1e-4f, float2(0.5f), L, so, float3(1.0f), vis); D += e; if (so > 0.0f) H += e * ggx_spec(s.N, -d, L, rs, f0, f90); }
    H *= s.bsdf; if (max3(H.x, H.y, H.z) < 1e-4f) return 0.0f;
    for (uint k = 0; k < nl; ++k) if (S.lights[k].p.z <= 0.5f && lamp_type(S.lights[k]) < 1.5f) D += light_irr(as, S, S.lights[k], s.P, s.N, s.Ng, 1e-4f, float2(0.5f), L, so, float3(1.0f), vis);
    if (fl(F) & F_CACHE) D += cache_at(S, h.inst, h.prim, h.bary, h.front);
    D *= s.bsdf * diffw / PI; float3 v = view_transform(F, lut, D + H) - view_transform(F, lut, D); return 255.0f * max3(v.x, v.y, v.z);
}
// (the boxes, each as much larger as a rough mirror's lobe has spread on its way to it)
inline bool tw_meets(constant float4* box, uint n, float3 o, float3 d, float spread) {
    float3 r = 1.0f / select(d, float3(1e-9f), abs(d) < 1e-9f);
    for (uint i = 0; i < n; ++i) { float3 l = box[2u * i].xyz, h = box[2u * i + 1u].xyz, g = spread * (length(0.5f * (l + h) - o)); l -= g; h += g; float3 a = (l - o) * r, b = (h - o) * r, lo = min(a, b), hi = max(a, b); if (max(max3(lo.x, lo.y, lo.z), 0.0f) <= min3(hi.x, hi.y, hi.z)) return true; }
    return false;
}
// What lies along the way to the surface that shows (`thru`) or along its mirror ray (`via`). It asks with intersection functions, not with an intersection query: one query in a kernel slows all of its rays (1_scene, `Fns`).
// The sums do not depend on the order in which the triangles come
inline uint tw_hash(uint i) { uint k = (i + 1u) * 2654435761u; return (k ^ (k >> 15)) * 2246822519u; }
struct ThruP { constant Frame* F; constant uint* odd; uint mark, sum, n; uint inst[8], prim[8]; float t[8]; };      // (the first eight layers it meets: each mirrors what moves in its own place)
[[intersection(triangle, triangle_data, instancing)]] bool fn_thru(FN_ARGS, ray_data ThruP& p [[payload]]) {
    Scn S = scene_of(p.F); uint i = S.gobj[S.tbase[iid] + gid]; p.mark = p.mark | tw_odd(p.odd, i);
#ifdef ZN_BEND
    if (bends(S, i, pr)) p.mark = p.mark | TS_ODD;
#endif
    p.sum = p.sum + tw_hash(i);
    uint n = p.n; if (n < 8u) { p.inst[n] = i; p.prim[n] = pr; p.t[n] = t; p.n = n + 1u; }
    return false;
}
struct ViaP { constant Frame* F; constant uint* odd; uint ask, mark, sum; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_via(FN_ARGS, ray_data ViaP& p [[payload]]) {
    Scn S = scene_of(p.F); uint i = S.gobj[S.tbase[iid] + gid];
    if (tw_odd(p.odd, i)) p.mark = p.mark | TS_ODD | TS_ODDMIR;
    if ((p.ask & 4u) && tw_odd(p.odd + 33, i)) p.mark = p.mark | TS_ODDMIR;
    p.sum = p.sum + tw_hash(i);
    return false;
}
kernel void tween_seen(uint2 gid [[thread_position_in_grid]], SCENE_ARGS, device uint4* seen [[buffer(16)]], device uint4* mir [[buffer(17)]], constant uint& ask [[buffer(18)]], constant float4* box [[buffer(19)]], constant uint* odd [[buffer(24)]], device half4* mirs [[buffer(27)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    SCENE; uint n = F.width * F.height, pi = gid.y * F.width + gid.x, si = 0u; float best = 1e9f; device uint2* sm = reinterpret_cast<device uint2*>(seen + n);
    for (uint k = 0; k < F.nsamples; ++k) { float2 j = SP[k].jit.xy; float d2 = dot(j, j) + 0.02f * abs(SP[k].lsmp.z); if (d2 < best) { best = d2; si = k; } }
    if (ask & 4u) mirs[pi] = 0.0h;
    constant SampleP& sp = SP[si]; sm[pi] = uint2(0xfffffffeu, 0u); mir[pi] = 0u;
    // (all four tables, before the way out for the sky: the buffer has served another picture)
    device uint4* cells = reinterpret_cast<device uint4*>(tw_glint(seen, n) + ((n + 3u) & ~3u)); tw_glint(seen, n)[pi] = 0.0f; if (all((gid & 1u) == 0u)) cells[tw_cell(gid, uint2(F.width, F.height))] = 0u;
    uint2 id = vis.read(gid, si).xy; seen[pi] = uint4(0xffffffffu, 0u, as_type<uint>(1e9f), 0u); if (id.x == 0xffffffffu) return;
    float3 d = q_ray(F, sp, gid), o = sp.cam_pos.xyz; Hit h = vis_hit(S, id, o, d), h0 = h; uint mark = 0u; float along = dot(d, sp.cam_z.xyz);
    // (glass that lets the view through is no solid thing here, whatever its cover: what one sees lies behind it, straight on, as the shading goes)
    bool clear = false; { Hit g = h; if (!g.ok || g.cov < 0.5f) g = trace_closest(as, S, o, d, F.clip_start, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.5f);
        for (uint k = 0; k < 16u && g.ok && tw_clear(S, g, o, d); ++k) { clear = true; g = trace_closest(as, S, o, d, g.t * 1.00002f + 1e-5f, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.5f); }
        if (clear || !h.ok || h.cov < 0.5f) h = g; else if (h.cov < 0.97f && !(ask & 64u)) mark |= TS_VEIL; }
    if (!h0.ok || h0.cov < 0.5f || clear) { mark = TS_PANE;
        // what it looks through, every layer: they all move their own way
        // (in one go, whatever its order, not a ray a layer)
        ThruP all; all.F = &F; all.odd = odd; all.mark = 0u; all.sum = 0u; all.n = 0u;
        each_hit(as, F.rays.thru, ray(o, d, F.clip_start, h.ok ? h.t * 0.99999f : INFINITY), M_CAM_OPAQUE | M_CAM_TRANSP, all);
        mark |= all.mark; uint thru = all.sum, np = all.n;
        // Each pane mirrors a moving thing at a place of its own, with a window seen from the side 60 pixels and more from the first one's image: these images are layers too
        for (uint k = 0; k < np && ((ask >> 8) & 255u); ++k) {
            GInst I = inst[all.inst[k]]; GMesh M = mesh[I.mesh]; uint e = M.idx_off + all.prim[k] * 3u; float3 p0 = xf_point(I, float3(pos[M.vtx_off + idx[e]])), N = normalize(cross(xf_point(I, float3(pos[M.vtx_off + idx[e + 1u]])) - p0, xf_point(I, float3(pos[M.vtx_off + idx[e + 2u]])) - p0));
            if (dot(N, d) > 0.0f) N = -N; float3 P = o + d * all.t[k], R = reflect(d, N); P += N * (1e-4f + 2e-6f * length(P)); if (!tw_crosses(box, (ask >> 8) & 255u, P, R, INFINITY)) continue;
            Hit m = trace_closest(as, S, P, R, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f); if (!m.ok || (m.inst < 2048u && !((odd[66u + (m.inst >> 5)] >> (m.inst & 31u)) & 1u))) continue;
            uint q = (m.inst + 4097u) * 2654435761u; thru += (q ^ (q >> 15)) * 2246822519u; }
        mark |= (((thru * 2654435761u) >> 13) | 1u) << 13; }
#ifdef ZN_BEND
    // What solid glass shows moves in no way that is known here: drawn. So is what mirrors it or is seen through a pane with it behind
    if ((h0.ok && bends(S, h0.inst, h0.prim)) || (h.ok && bends(S, h.inst, h.prim))) mark |= TS_ODD;
    { float w; Hit g = h0; float3 go = o, gd = d; for (uint k = 0; k < 4u && g.ok && !(mark & TS_ODD); ++k) {
        if (bends(S, g.inst, g.prim)) { mark |= TS_ODD; break; }
        Surf s = surface(S, g, gd, g.t, Look{ g.t * F.pixel_angle, float4(o, 1.0f) }); if (s.lobe == LOBE_DIFFUSE || !(s.rough < F.spec_rough_trace)) break;
        float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0 * 2.0f * s.spec; float3 e = s.lobe == LOBE_PRINCIPLED ? spec_albedo(mix(float3(f0), s.base, s.metallic), env_brdf(S, max(dot(s.N, -gd), 1e-4f), s.rough)) : s.base; w = max3(e.x, e.y, e.z) * s.bsdf;
        if (w < 0.02f && s.transmission <= 0.05f) break;
        float3 R = reflect(gd, s.N); if (dot(R, s.Ng) <= 0.0f) R = reflect(gd, s.Ng); go = s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)); gd = R;
        g = trace_closest(as, S, go, gd, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f);
    } }
#endif
    float shine = 0.0f;
    if ((ask & 1u) && h0.ok) {
        Surf s = surface(S, h0, d, h0.t, Look{ h0.t * F.pixel_angle, float4(o, 1.0f) });
        float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec; float3 f0 = s.lobe == LOBE_PRINCIPLED ? mix(float3(f0d), s.base, s.metallic) : s.base;
        float3 w = spec_albedo(f0, env_brdf(S, max(dot(s.N, -d), 1e-4f), s.rough)); float wm = max3(w.x, w.y, w.z) * s.bsdf;
        shine = tw_shine(S, F, as, lut, s, h0, d, sp.sun.xyz); if (h0.cov < 0.97f && s.lobe != LOBE_GLOSSY && h0.cov > 0.03f && !(ask & 64u)) mark |= TS_VEIL;
        if (!(mark & (TS_PANE | TS_VEIL)) && s.transmission <= 0.0f && (s.lobe == LOBE_GLOSSY || (1.0f - s.metallic) * max3(s.base.x, s.base.y, s.base.z) < 0.03f)) mark |= TS_PURE;
        if (!(ask & 128u) && wm > 0.2f * (wm + (1.0f - s.metallic) * dot(s.base, float3(0.2126f, 0.7152f, 0.0722f)))) mark |= TS_STRONG;
        bool sharp = s.lobe != LOBE_DIFFUSE && (s.rough < F.spec_rough_trace || s.transmission > 0.0f), flat = dot(s.N, s.Ng) > 0.9995f && tw_flat(S, h0);
        // what moves, seen in a rough or a curved mirror: its image has soft edges or a motion nobody knows
        if (sharp && wm > 0.004f && (ask >> 16) && !(ask & 8u) && !(flat && s.rough < 0.05f)) { float3 R = reflect(d, s.N); if (tw_meets(box + 2u * ((ask >> 8) & 255u), ask >> 16, s.P, R, 6.0f * s.rough * s.rough + 0.01f)) mark |= TS_ODD; }
        if (sharp && !flat && wm > 0.02f && s.rough < 0.15f && !(ask & 16u)) { mark |= TS_CURVE; float3 R = reflect(d, s.N); if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.Ng); Hit m = trace_closest(as, S, s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)), R, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f); sm[pi] = uint2(m.ok ? m.inst & 0xffffu : 0xffffu, as_type<uint>(m.ok ? (h0.t + m.t) * along : 1e9f)); }
        if (s.lobe != LOBE_DIFFUSE && s.rough < F.spec_rough_trace && max3(w.x, w.y, w.z) > (mark ? 0.004f : 0.02f) && flat) {
            float3 R = reflect(d, s.Ng); Hit m = trace_closest(as, S, s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)), R, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f);
            // (the mirrored object, 0xffff none; << 16 a hash of what the mirror ray passes on its way, a half clear ribbon)
            ViaP way = { &F, odd, ask, 0u, 0u };
            each_hit(as, F.rays.via, ray(s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)), R, 0.0f, m.ok ? m.t * 0.99999f : INFINITY), M_IND_OPAQUE | M_IND_TRANSP, way);
            mark |= way.mark; uint via = way.sum;
            // the shadow of something that moves, on what a strong mirror shows: nothing in the pictures beside this one tells of it
            uint nc = ask >> 16; if (m.ok && nc && wm > 0.1f && !(ask & 32u)) { constant float4* bc = box + 2u * ((ask >> 8) & 255u); float3 Q = s.P + R * m.t, Nm; vis_geom(S, uint2(m.inst, m.prim), s.P, R, Nm); if (dot(Nm, R) > 0.0f) Nm = -Nm; float3 from = Q + Nm * (1e-4f + 2e-6f * length(Q)); bool dark = false;
                if ((fl(F) & F_SUN) && dot(Nm, sp.sun.xyz) > 0.02f && tw_crosses(bc, nc, from, sp.sun.xyz, INFINITY)) { float3 v = transmittance(as, S, from, sp.sun.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); dark = max3(v.x, v.y, v.z) < 0.8f; }
                for (uint k = 0; k < min(F.nlights, 31u) && !dark; ++k) { if (lights[k].p.z > 0.5f || lights[k].u.w < 0.5f) continue; float3 to; light_target(lights[k], Q, float2(0.5f), to); to -= from; float l = length(to); if (dot(Nm, to) <= 0.0f || !tw_crosses(bc, nc, from, to, 1.0f)) continue; float3 v = transmittance(as, S, from, to / l, l * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP); dark = max3(v.x, v.y, v.z) < 0.8f; }
                if (dark) mark |= TS_ODD; }
            sm[pi] = uint2((m.ok ? m.inst & 0xffffu : 0xffffu) | (via ^ (via << 16)) & 0xffff0000u, as_type<uint>(m.ok ? (h0.t + m.t) * along : 1e9f)); mark |= TS_MIR | (m.ok && tw_odd(odd, m.inst) ? TS_ODD | TS_ODDMIR : 0u);
            mir[pi] = uint4(m.ok ? m.prim : 0u, m.ok ? pack_float_to_unorm2x16(m.bary) : 0u, h0.inst, h0.prim);
        }
    }
    if ((ask & 1u) && h.ok && (h.inst != h0.inst || h.prim != h0.prim)) { Surf s = surface(S, h, d, h.t, Look{ h.t * F.pixel_angle, float4(o, 1.0f) }); shine += tw_shine(S, F, as, lut, s, h, d, sp.sun.xyz); }
    tw_glint(seen, n)[pi] = shine;
    uint boxes = (ask >> 8) & 255u; uint4 lamp = 0u; if (h.ok && boxes && all((gid & 1u) == 0u)) {
        float3 Ng; Hit g = vis_geom(S, uint2(h.inst, h.prim), o, d, Ng); (void)g; if (dot(Ng, d) > 0.0f) Ng = -Ng; float3 P = o + d * h.t, from = P + Ng * (1e-4f + 2e-6f * length(P));
        float3 sun = sp.sun4[((gid.x >> 1) & 1u) + (gid.y & 2u)].xyz;
        if ((fl(F) & F_SUN) && dot(Ng, sun) > 0.02f && tw_crosses(box, boxes, from, sun, INFINITY)) { float3 v = transmittance(as, S, from, sun, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); mark |= TS_SUNASK; tw_note(lamp, 31u, v); }
        // every lamp that gives it a twentieth of what the strongest gives, and whose way crosses such a box
        float light[31], most = 0.0f; uint nl = min(F.nlights, 31u); for (uint k = 0; k < nl; ++k) { light[k] = 0.0f; if (lights[k].p.z > 0.5f || lights[k].u.w < 0.5f) continue; float3 L, vis; float so; float3 e = light_irr(as, S, lights[k], P, Ng, Ng, 1e-4f, float2(0.5f), L, so, float3(1.0f), vis); light[k] = max3(e.x, e.y, e.z); most = max(most, light[k]); }
        for (uint k = 0; k < nl; ++k) { if (light[k] <= 0.05f * most || !tw_crosses(box, boxes, from, lights[k].c.xyz - from, 1.05f)) continue;
            float3 to; light_target(lights[k], P, float2(0.5f), to); to -= from; float l = length(to); float3 v = transmittance(as, S, from, to / l, l * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP);
            mark |= TS_LAMPASK; tw_note(lamp, k, v); }
    }
    if (all((gid & 1u) == 0u)) cells[tw_cell(gid, uint2(F.width, F.height))] = lamp;
    if (h0.ok) mark |= tw_odd(odd, h0.inst); if (h.ok) mark |= tw_odd(odd, h.inst);
    if (h.ok) seen[pi] = uint4(h.inst, h.prim, as_type<uint>(h.t * along), mark); else seen[pi].w = mark;
}
// the mirror images at p show the same thing at the same depth
bool tw_same_mir(device const uint4* s, float2 p, uint2 size, uint inst, float z) {
    device const uint2* sm = reinterpret_cast<device const uint2*>(s + size.x * size.y);
    int2 b = int2(floor(p)); for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) { int2 q = clamp(b + int2(x, y), int2(0), int2(size) - 1); uint2 t = sm[q.y * int(size.x) + q.x];
        if (t.x == inst && ((inst & 0xffffu) == 0xffffu || abs(as_type<float>(t.y) - z) < 0.02f * z + 0.02f)) return true; }
    return false;
}
// exactly at p: the same object behind the pane / in the mirror image
inline bool tw_at(device const uint4* s, float2 p, uint2 size, uint4 me) { int2 q = clamp(int2(floor(p)), int2(0), int2(size) - 1); uint4 t = s[q.y * int(size.x) + q.x]; float z = as_type<float>(me.z); return t.x == me.x && TS_THROUGH(t.w) == TS_THROUGH(me.w) && (me.x == 0xffffffffu || abs(as_type<float>(t.z) - z) < 0.1f * z); }
inline bool tw_at_mir(device const uint4* s, float2 p, uint2 size, uint what) { int2 q = clamp(int2(floor(p)), int2(0), int2(size) - 1); return reinterpret_cast<device const uint2*>(s + size.x * size.y)[q.y * int(size.x) + q.x].x == what; }
// a shadow or a light that only this picture has: near p at most one in `part` + 1 of the asked pixels of that picture answer as `w` does (a bit each, as in the table: how much comes through differs by more than a seventh). (Not none at all: a
// shadow's edge 3 pixels away would be enough to take the light on this side of it in both neighbours for this picture's shadow)
inline uint tw_level(uint4 t, uint k) { return ((t.y >> k) & 1u) | ((t.z >> k) & 1u) << 1 | ((t.w >> k) & 1u) << 2; }
uint tw_alone(device const uint4* s, float2 p, uint2 size, uint4 lamp, int part) {
    uint found = 0u, c = 0u; int2 b = int2(floor(p)) & ~1; device const uint4* L = tw_lamps(s, size); uint4 t[9];
    for (int y = -2; y <= 2; y += 2) for (int x = -2; x <= 2; x += 2) { int2 q = b + int2(x, y); if (all(q >= 0) && all(q < int2(size))) t[c++] = L[tw_cell(uint2(q), size)]; }
    for (uint m = lamp.x; m; m &= m - 1u) { uint k = ctz(m), v = tw_level(lamp, k); int2 n = 0; for (uint i = 0; i < c; ++i) if ((t[i].x >> k) & 1u) { if (absdiff(v, tw_level(t[i], k)) > 1u) n.x++; else n.y++; } if (n.x && n.y * part <= n.x) found |= 1u << k; }
    return found;
}
// exactly at p something else stands in the way there, or a layer lies over it that is not here. One such neighbour gives itself away by its colour; two may show the same wrong
// thing and agree (a ribbon each, two laths of a fence): then the pixel is drawn
inline bool tw_hides(device const uint4* s, float2 p, uint2 size, uint4 me, float z) { int2 q = clamp(int2(floor(p)), int2(0), int2(size) - 1); uint4 t = s[q.y * int(size.x) + q.x]; return t.x != me.x || TS_THROUGH(t.w) != TS_THROUGH(me.w) || (me.x != 0xffffffffu && abs(as_type<float>(t.z) - z) > 0.03f * z); }
bool tw_same(device const uint4* s, float2 p, uint2 size, uint inst, float z) {
    int2 b = int2(floor(p)); for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) { int2 q = clamp(b + int2(x, y), int2(0), int2(size) - 1); uint4 t = s[q.y * int(size.x) + q.x];
        if (t.x == inst && (inst == 0xffffffffu || abs(as_type<float>(t.z) - z) < 0.01f * z + 0.01f)) return true; }
    return false;
}
// the place (q: in the object, b: in its triangle) in the other picture; a mesh of its own there counts only if it has the same points and faces
float3 tw_there(GInst J, uint now, uint prim, float2 b, float3 q, device const packed_float3* pos, device const uint* idx, device const GMesh* mesh, thread bool& bad, thread bool& doubt) {
    if (J.mesh & 0x80000000u) { bad = true; return 0.0f; }
    if (J.mesh != now) {
        GMesh A = mesh[now], B = mesh[J.mesh]; uint k = A.idx_off + prim * 3u, l = B.idx_off + prim * 3u;
        // (as many points and faces: the same ones, moved. Another number, a thing that grows: the face of the same number if it stands where this one does, else the place itself, in doubt)
        bool same = A.vtx_count == B.vtx_count && A.tri_count == B.tri_count && idx[k] == idx[l] && idx[k + 1u] == idx[l + 1u] && idx[k + 2u] == idx[l + 2u];
        if (same) { float3 q0 = float3(pos[B.vtx_off + idx[l]]); q = q0 + (float3(pos[B.vtx_off + idx[l + 1u]]) - q0) * b.x + (float3(pos[B.vtx_off + idx[l + 2u]]) - q0) * b.y; }
        else if (prim >= B.tri_count || distance(float3(pos[A.vtx_off + idx[k]]), float3(pos[B.vtx_off + idx[l]])) + distance(float3(pos[A.vtx_off + idx[k + 1u]]), float3(pos[B.vtx_off + idx[l + 1u]])) + distance(float3(pos[A.vtx_off + idx[k + 2u]]), float3(pos[B.vtx_off + idx[l + 2u]])) > 1e-3f) doubt = true;
    }
    return xf_point(J, q);
}
// how much of the finest detail is lost when a picture is read there: 0 on a pixel's middle, 1 between four
inline float tw_loss(float2 p) { float2 f = fract(p - 0.5f); f *= 1.0f - f; return 2.0f * (f.x + f.y); }
kernel void tween(uint2 gid [[thread_position_in_grid]], device const packed_float3* pos [[buffer(1)]], device const uint* idx [[buffer(4)]], device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]],
        device const GInst* ia [[buffer(2)]], device const GInst* ib [[buffer(3)]], device const uchar4* sa [[buffer(5)]], device const uchar4* sb [[buffer(8)]], constant TwCam* cam [[buffer(9)]],
        constant TwP& T [[buffer(10)]], constant Frame& F [[buffer(13)]], constant SampleP* SP [[buffer(14)]], device half4* ab [[buffer(16)]], device const uint4* seen [[buffer(11)]], device const uint4* na [[buffer(12)]], device const uint4* nb [[buffer(15)]],
        device const uint4* mir [[buffer(17)]], device const GInst* ie0 [[buffer(18)]], device const GInst* ie1 [[buffer(19)]], device const uchar4* s0 [[buffer(20)]], device const uchar4* s1 [[buffer(21)]], device const uint4* n0 [[buffer(22)]], device const uint4* n1 [[buffer(23)]], constant TwE& E [[buffer(24)]],
        device const half4* ka [[buffer(25)]], device const half4* kb [[buffer(26)]], device const half4* k0s [[buffer(27)]], device const half4* k1s [[buffer(28)]], device half4* keep [[buffer(29)]], device float4* places [[buffer(30)]], texture3d<float> lut [[texture(2)]],
        texture2d_array<uint> vis [[texture(3)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x; uint2 size = uint2(F.width, F.height); float2 at = float2(gid) + 0.5f;
    // the surfaces of the pixel, each by its sample nearest the middle; the one nearest the middle of all leads
    float2 ma = 0.0f, mb = 0.0f, la = 1e9f, ha = -1e9f; float bestd = 1e9f; uint2 done = 0xfffffffeu; bool bad = false; float why = 1.0f;
    uint4 me = seen[pi]; float zma = 1e9f, zmb = 1e9f; float3 Pe0 = 0.0f, Pe1 = 0.0f; float2 home = 0.0f; bool noend = false, doubt = false, edge = false;
    // (n = nsamples: what `tween_seen` found; behind a pane it alone counts)
    uint sm = 0u; { float bb = 1e9f; for (uint k = 0; k < F.nsamples; ++k) { float2 j = SP[k].jit.xy; float d2 = dot(j, j) + 0.02f * abs(SP[k].lsmp.z); if (d2 < bb) { bb = d2; sm = k; } } }
    // behind a pane: what the 3 x 3 pixels show there stands for the samples (k0 above nsamples)
    for (uint k0 = 0; k0 <= F.nsamples + ((me.w & TS_PANE) ? 9u : 0u); ++k0) {
        bool lead = k0 == F.nsamples, near = k0 > F.nsamples; if (k0 < F.nsamples && (me.w & TS_PANE)) continue;
        int2 off = near ? int2(int(k0 - F.nsamples - 1u) % 3, int(k0 - F.nsamples - 1u) / 3) - 1 : int2(0); int2 g = int2(gid) + off; if (any(g < 0) || g.x >= int(size.x) || g.y >= int(size.y)) continue;
        uint4 its = near ? seen[uint(g.y) * size.x + uint(g.x)] : me; if (near && TS_THROUGH(its.w) != TS_THROUGH(me.w)) { bad = edge = true; break; }      // (the edge of something looked through, a ribbon that is half clear: it moves its own way)
        if (near && its.x == me.x && its.y == me.y) continue;
        uint si = k0 < F.nsamples ? k0 : sm; float2 at2 = at + float2(off);
        uint2 id = lead || near ? its.xy : vis.read(gid, si).xy; if (!lead && all(id == done)) continue; done = id;
        float2 j = SP[si].jit.xy; float d2 = lead ? -1.0f : near ? 1e8f : dot(j, j);
        float sx = (at2.x + j.x) / float(F.width) - 0.5f, sy = 0.5f - (at2.y + j.y) / float(F.height);
        float3 o = SP[si].cam_pos.xyz, d = SP[si].cam_fwd.xyz + sx * SP[si].cam_x.xyz + sy * SP[si].cam_y.xyz;
        float3 Pn, Pa, Pb, Q0 = 0.0f, Q1 = 0.0f;
        if (id.x == 0xffffffffu) { d = normalize(d) * 1e5f; Pn = cam[0].pos.xyz + d; Pa = cam[1].pos.xyz + d; Pb = cam[2].pos.xyz + d; Q0 = cam[3].pos.xyz + d; Q1 = cam[4].pos.xyz + d; }
        else {
            GInst I = inst[id.x]; GMesh M = mesh[I.mesh]; uint k = M.idx_off + id.y * 3u;
            float3 q0 = float3(pos[M.vtx_off + idx[k]]), q1 = float3(pos[M.vtx_off + idx[k + 1u]]), q2 = float3(pos[M.vtx_off + idx[k + 2u]]);
            float3 p0 = xf_point(I, q0), e1 = xf_point(I, q1) - p0, e2 = xf_point(I, q2) - p0, pv = cross(d, e2), tv = o - p0, qv = cross(tv, e1); float det = dot(e1, pv);
            if (abs(det) < 1e-20f) { bad = true; continue; }
            float b1 = clamp(dot(tv, pv) / det, 0.0f, 1.0f), b2 = clamp(dot(d, qv) / det, 0.0f, 1.0f); float s = b1 + b2; if (s > 1.0f) { b1 /= s; b2 /= s; }
            float3 q = q0 + (q1 - q0) * b1 + (q2 - q0) * b2; Pn = xf_point(I, q);
            bool grows = false; Pa = tw_there(ia[id.x], I.mesh, id.y, float2(b1, b2), q, pos, idx, mesh, bad, grows); Pb = tw_there(ib[id.x], I.mesh, id.y, float2(b1, b2), q, pos, idx, mesh, bad, grows); doubt = doubt || grows;
            // (something that grows stands beside the thing seen here: its edge may not have been there in either neighbour, and nothing of the background tells)
            if (grows && id.x != me.x) { bad = true; continue; }
            if (E.ends) { bool none = false; Q0 = tw_there(ie0[id.x], I.mesh, id.y, float2(b1, b2), q, pos, idx, mesh, none, none); Q1 = tw_there(ie1[id.x], I.mesh, id.y, float2(b1, b2), q, pos, idx, mesh, none, none); noend = noend || none; }
        }
        float zn, za, zb; float2 n = tw_px(cam[0], Pn, size, zn), a = tw_px(cam[1], Pa, size, za) - n, b = tw_px(cam[2], Pb, size, zb) - n;
        if (min(zn, min(za, zb)) <= F.clip_start) { bad = true; continue; }
        la = min(la, a); ha = max(ha, a);
        if (d2 < bestd) { bestd = d2; ma = a; mb = b; zma = za; zmb = zb; Pe0 = Q0; Pe1 = Q1; home = at - n; }
    }
    float2 pa = at + ma, pb = at + mb, sz = float2(size); float2 sp = ha - la;
    // what one of the two neighbours no longer or not yet has in the picture: the other one and the group's end beyond it, which must agree in the same way
    bool outa = any(pa < 0.0f) || any(pa > sz), outb = any(pb < 0.0f) || any(pb > sz);
    if (!bad && E.ends && !noend && outa != outb && !(E.two & (outa ? 8u : 4u)) && max(sp.x, sp.y) <= T.spread && !(me.w & (TS_PANE | TS_MIR | TS_ODD | TS_VEIL | TS_CURVE)) && tw_glint(seen, size.x * size.y)[pi] < 4.0f
        && !(seen[(gid.y & ~1u) * size.x + (gid.x & ~1u)].w & (TS_SUNASK | TS_LAMPASK))) {
        float ze; float2 pe = tw_px(outa ? cam[4] : cam[3], outa ? Pe1 : Pe0, size, ze) + home, px = outa ? pb : pa;
        if (ze > F.clip_start && all(pe >= 0.0f) && all(pe <= sz) && (outa ? tw_same(nb, px, size, me.x, zmb) && tw_same(n1, pe, size, me.x, ze) : tw_same(na, px, size, me.x, zma) && tw_same(n0, pe, size, me.x, ze))
            && !(tw_hides(outa ? nb : na, px, size, me, outa ? zmb : zma) && tw_hides(outa ? n1 : n0, pe, size, me, ze))) {
            ab[6u * pi] = half4(half3(tw_fetch(outa ? sb : sa, px, size)), half(0.4f * tw_loss(px))); ab[6u * pi + 1u] = half4(half3(tw_fetch(outa ? s1 : s0, pe, size)), half(tw_loss(pe) + (doubt ? 4.0f : 0.0f) + 16.0f));
            ab[6u * pi + 2u] = half4(0.0h, 0.0h, 0.0h, 9.0h); ab[6u * pi + 3u] = half4(0.0h); ab[6u * pi + 4u] = half4(0.0h, 0.0h, 0.0h, 9.0h); ab[6u * pi + 5u] = half4(0.0h); keep[2u * pi] = 0.0h; keep[2u * pi + 1u] = 0.0h; if (E.two & 16u) places[pi] = float4(outa ? float2(-9.0f) : pa, outb ? float2(-9.0f) : pb); return;
        }
    }
    bad = bad || any(pa < 0.0f) || any(pa > sz) || any(pb < 0.0f) || any(pb > sz) || max(sp.x, sp.y) > T.spread; if (bad) why = max(sp.x, sp.y) > T.spread ? 2.0f : 1.0f;
    if (!bad && !(tw_same(na, pa, size, me.x, zma) && tw_same(nb, pb, size, me.x, zmb))) { bad = true; why = 4.0f; }
    // (something thinner than 4 pixels, the grass between two laths: one that hides it is enough, its colour may not tell)
    if (!bad) { bool one = tw_hides(na, pa, size, me, zma), other = tw_hides(nb, pb, size, me, zmb); float z = as_type<float>(me.z);
        if (one != other) { float2 x = float2(2.0f, 0.0f); one = other = (tw_hides(seen, at - x, size, me, z) && tw_hides(seen, at + x, size, me, z)) || (tw_hides(seen, at - x.yx, size, me, z) && tw_hides(seen, at + x.yx, size, me, z)); }
        if (one && other) { bad = true; why = 4.0f; } }
    // a shadow, a light that neither neighbour has there: the pixel asked in this 2 x 2 answers for all four
    if (!bad) { uint w = seen[(gid.y & ~1u) * size.x + (gid.x & ~1u)].w; if (w & (TS_SUNASK | TS_LAMPASK)) { uint4 lamp = tw_lamps(seen, size)[tw_cell(gid, size)]; if (tw_alone(na, pa, size, lamp, 2) & tw_alone(nb, pb, size, lamp, 2)) { bad = true; why = (tw_alone(na, pa, size, lamp, 64) & tw_alone(nb, pb, size, lamp, 64)) ? 5.0f : 4.5f; } } }      // (round it is drawn too, for its soft edge: 4 pixels where none has it, else 2)
    if (edge) why = 3.0f;
    // a highlight slides over what it shines on: drawn where the two neighbours' do not give this picture's, by more than 4 levels
    if (!bad) { uint n = size.x * size.y; int2 qa = clamp(int2(floor(pa)), int2(0), int2(size) - 1), qb = clamp(int2(floor(pb)), int2(0), int2(size) - 1); float v = tw_glint(seen, n)[pi], x = tw_glint(na, n)[uint(qa.y) * size.x + uint(qa.x)], y = tw_glint(nb, n)[uint(qb.y) * size.x + uint(qb.x)];
        // (up to 16 levels the mean of 3 x 3 pixels decides: on a rough surface single points of its relief sparkle in one picture and not in the next)
        float off = abs(v - mix(x, y, T.wb)); if (off > 4.0f && off <= 16.0f) off = abs(tw_glint9(seen, int2(gid), size) - mix(tw_glint9(na, qa, size), tw_glint9(nb, qb, size), T.wb));
        if (off > 4.0f) { bad = true; why = 6.0f; } }
    // a curved mirror: the same thing must be mirrored there in both
    if (!bad && (me.w & TS_CURVE)) { uint what = reinterpret_cast<device const uint2*>(seen + size.x * size.y)[pi].x; if (!(tw_at_mir(na, pa, size, what) && tw_at_mir(nb, pb, size, what))) { bad = true; why = 6.0f; } }
    if (!bad && (me.w & TS_ODD)) { bad = true; why = 3.0f; }
    // (the panes behind the first one mirror the same thing a little beside it: up to 18 pixels round something that changes unevenly the glass is drawn too)
    if (!bad && (E.two & 2u) && (me.w & TS_PANE)) for (int y = -18; y <= 18 && !bad; y += 6) for (int x = -18; x <= 18; x += 6) { int2 q = int2(gid) + int2(x, y); if (all(q >= 0) && all(q < int2(size)) && (seen[uint(q.y) * size.x + uint(q.x)].w & (TS_ODD | TS_ODDMIR))) { bad = true; why = 3.0f; } }
    if (!bad && (me.w & TS_PANE)) {
        int2 qa = clamp(int2(floor(pa)), int2(0), int2(size) - 1), qb = clamp(int2(floor(pb)), int2(0), int2(size) - 1); uint f = vis.read(gid, sm).x;
        if (TS_THROUGH(na[uint(qa.y) * size.x + uint(qa.x)].w) != TS_THROUGH(me.w) || TS_THROUGH(nb[uint(qb.y) * size.x + uint(qb.x)].w) != TS_THROUGH(me.w) || (f != 0xffffffffu && ((ia[f].mesh | ib[f].mesh) >> 31))) { bad = true; why = 3.0f; }
    }
    // half clear and with a colour of its own: both things must move alike
    if (!bad && (me.w & TS_VEIL)) { uint2 f = vis.read(gid, sm).xy; if (f.x != 0xffffffffu) {
        GInst I = inst[f.x]; GMesh M = mesh[I.mesh]; uint k = M.idx_off + f.y * 3u; float3 q = float3(pos[M.vtx_off + idx[k]]), P0 = xf_point(I, q); float z; bool none = false;
        float3 d = SP[sm].cam_fwd.xyz + ((at.x + SP[sm].jit.x) / float(F.width) - 0.5f) * SP[sm].cam_x.xyz + (0.5f - (at.y + SP[sm].jit.y) / float(F.height)) * SP[sm].cam_y.xyz, o = SP[sm].cam_pos.xyz;
        // (its plane seen from the two cameras: the point under this pixel, moved with the thing)
        float3 q1 = float3(pos[M.vtx_off + idx[k + 1u]]), q2 = float3(pos[M.vtx_off + idx[k + 2u]]), e1 = xf_point(I, q1) - P0, e2 = xf_point(I, q2) - P0, pv = cross(d, e2), tv = o - P0, qv = cross(tv, e1); float det = dot(e1, pv);
        float2 b = abs(det) < 1e-20f ? float2(0.0f) : float2(dot(tv, pv), dot(d, qv)) / det; float3 w = q + (q1 - q) * b.x + (q2 - q) * b.y;
        float2 n = tw_px(cam[0], xf_point(I, w), size, z), a = at + tw_px(cam[1], tw_there(ia[f.x], I.mesh, f.y, b, w, pos, idx, mesh, none, none), size, z) - n, c = at + tw_px(cam[2], tw_there(ib[f.x], I.mesh, f.y, b, w, pos, idx, mesh, none, none), size, z) - n;
        if (none || max(max(abs(a.x - pa.x), abs(a.y - pa.y)), max(abs(c.x - pb.x), abs(c.y - pb.y))) > 0.5f) { bad = true; why = 3.0f; } } }
    if (E.two & 16u) places[pi] = float4(pa, pb);
    ab[6u * pi + 1u].w = half(tw_loss(pb) + (doubt ? 4.0f : 0.0f));
    keep[2u * pi] = 0.0h; keep[2u * pi + 1u] = 0.0h; bool two = false; float3 Mm = 0.0f;
    // the mirror image moves its own way: the mirrored place, itself moved, seen in the plane of the mirroring surface at the other picture's time (w: 9 there is none to follow)
    ab[6u * pi + 2u] = half4(0.0h, 0.0h, 0.0h, 9.0h); ab[6u * pi + 3u] = half4(0.0h);
    if ((me.w & TS_MIR) && why < 4.25f) {
        uint2 what = reinterpret_cast<device const uint2*>(seen + size.x * size.y)[pi]; uint wi = what.x & 0xffffu; uint4 mm = mir[pi]; float2 pm[2]; float zm[2]; bool ok = true;
        float sx = (at.x + SP[sm].jit.x) / float(F.width) - 0.5f, sy = 0.5f - (at.y + SP[sm].jit.y) / float(F.height);
        float3 d = normalize(SP[sm].cam_fwd.xyz + sx * SP[sm].cam_x.xyz + sy * SP[sm].cam_y.xyz), V[3];
        GInst I = inst[mm.z]; GMesh M = mesh[I.mesh]; uint k = M.idx_off + mm.w * 3u; float3 t0 = float3(pos[M.vtx_off + idx[k]]), t1 = float3(pos[M.vtx_off + idx[k + 1u]]), t2 = float3(pos[M.vtx_off + idx[k + 2u]]), q = 0.0f;
        if (wi != 0xffffu) { GInst H = inst[wi]; GMesh W = mesh[H.mesh]; uint e = W.idx_off + mm.x * 3u; float2 b = unpack_unorm2x16_to_float(mm.y); float3 q0 = float3(pos[W.vtx_off + idx[e]]); q = q0 + (float3(pos[W.vtx_off + idx[e + 1u]]) - q0) * b.x + (float3(pos[W.vtx_off + idx[e + 2u]]) - q0) * b.y; }
        // (another mesh of the same faces, as `tw_there` follows it)
        float2 at2 = wi != 0xffffu ? unpack_unorm2x16_to_float(mm.y) : float2(0.0f); bool lose = false, unsure = false;
        float3 far = 0.0f; for (uint i = 0; i < 3u; ++i) {
            GInst J = i == 0u ? inst[mm.z] : i == 1u ? ia[mm.z] : ib[mm.z];
            float3 p0 = tw_there(J, I.mesh, mm.w, float2(0.0f), t0, pos, idx, mesh, lose, unsure), N = normalize(cross(tw_there(J, I.mesh, mm.w, float2(1.0f, 0.0f), t1, pos, idx, mesh, lose, unsure) - p0, tw_there(J, I.mesh, mm.w, float2(0.0f, 1.0f), t2, pos, idx, mesh, lose, unsure) - p0));
            if (wi == 0xffffu) { if (i == 0u) far = reflect(d, N); V[i] = cam[i].pos.xyz + reflect(far, N) * 1e5f; }
            else { float3 Q = tw_there(i == 0u ? inst[wi] : i == 1u ? ia[wi] : ib[wi], inst[wi].mesh, mm.x, at2, q, pos, idx, mesh, lose, unsure); V[i] = Q - 2.0f * dot(Q - p0, N) * N; }
        }
        ok = ok && !lose; doubt = doubt || unsure;
        float zn; float2 n = tw_px(cam[0], V[0], size, zn); for (uint i = 0; i < 2u; ++i) { pm[i] = at + tw_px(cam[i + 1u], V[i + 1u], size, zm[i]) - n; ok = ok && zm[i] > F.clip_start && all(pm[i] >= 0.0f) && all(pm[i] <= sz); }
        // (the image moves more than a pixel otherwise than what mirrors it: that the two pictures agree at one place proves less, the stricter limits hold)
        if (!(me.w & TS_PANE) && !doubt && (!ok || max(max(abs(pm[0].x - pa.x), abs(pm[0].y - pa.y)), max(abs(pm[1].x - pb.x), abs(pm[1].y - pb.y))) > 1.0f)) ab[6u * pi + 1u].w += 4.0h;
        // (the edge of something half clear in the mirror image: it moves in its own way, as `edge`)
        if (!bad) for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) { int2 q = clamp(int2(gid) + int2(x, y), int2(0), int2(size) - 1); uint k = uint(q.y) * size.x + uint(q.x); if ((seen[k].w & TS_MIR) && ((reinterpret_cast<device const uint2*>(seen + size.x * size.y)[k].x ^ what.x) >> 16)) { bad = true; why = 3.0f; } }
        // the panes behind the first one show each mirrored thing again, a little beside it, where the first pane mirrors something else: up to 30 pixels round a thing that would move
        // more than a pixel otherwise than this one (its distance tells) the glass is drawn
        if (!bad && ok && (me.w & TS_PANE)) {
            float3 way = V[0] - cam[0].pos.xyz; way /= dot(way, cam[0].z.xyz);
            for (int y = -30; y <= 30 && !bad; y += 6) for (int x = -30; x <= 30; x += 6) {
                int2 q = int2(gid) + int2(x, y); if (any(q < 0) || any(q >= int2(size))) continue; uint k = uint(q.y) * size.x + uint(q.x); if (!(seen[k].w & TS_MIR)) continue;
                uint2 o2 = reinterpret_cast<device const uint2*>(seen + size.x * size.y)[k]; if (o2.x == what.x) continue;
                float3 W = cam[0].pos.xyz + way * min(as_type<float>(o2.y), 1e5f); float zq; float2 ua = at + tw_px(cam[1], W, size, zq) - n - pm[0], ub = at + tw_px(cam[2], W, size, zq) - n - pm[1];
                if (max(max(abs(ua.x), abs(ua.y)), max(abs(ub.x), abs(ub.y))) > 1.0f) { bad = true; why = 3.0f; break; }
            }
        }
        // (each motion only where the other layer still shows the same object at that place: a bar behind the pane, a trunk in the mirror image is never read past)
        if (!bad && tw_at_mir(na, pa, size, what.x) && tw_at_mir(nb, pb, size, what.x)) ab[6u * pi + 1u].w += 2.0h;
        // the two layers of the finished pictures, each at its own place: then neither has to know of the other. Written as the pixel's colour with the one layer from A or B and the other their mean
        if ((E.two & 1u) && ok && !bad && (me.w & TS_PANE) && zn > F.clip_start && tw_same_mir(na, pm[0], size, what.x, zm[0]) && tw_same_mir(nb, pm[1], size, what.x, zm[1])) {
            // (the finest detail comes from the finished picture itself, read as it was seen; the layers only say how that colour changes when another mirror image lies over it)
            two = true; float3 Ba, Bb, M0, M1; tw_pair(ka, pa, size, two, Ba, M0); tw_pair(kb, pb, size, two, Bb, M1); float3 Ma = tw_layer(ka, 1u, pm[0], size, two), Mb = tw_layer(kb, 1u, pm[1], size, two);
            if (two) {
                float3 Bm = mix(Ba, Bb, T.wb), Da = tw_fetch(sa, pa, size), Db = tw_fetch(sb, pb, size); Mm = mix(Ma, Mb, T.wb);
                ab[6u * pi] = half4(half3(Da + (view_transform(F, lut, Ba + Mm) - view_transform(F, lut, Ba + M0)) * 255.0f), half(0.4f * tw_loss(pa)));
                ab[6u * pi + 1u] = half4(half3(Db + (view_transform(F, lut, Bb + Mm) - view_transform(F, lut, Bb + M1)) * 255.0f), half(tw_loss(pb) + (doubt ? 4.0f : 0.0f) + 8.0f));
                ab[6u * pi + 2u] = half4(half3(view_transform(F, lut, Bm + Ma) * 255.0f), half(0.4f * tw_loss(pm[0]))); ab[6u * pi + 3u] = half4(half3(view_transform(F, lut, Bm + Mb) * 255.0f), half(tw_loss(pm[1])));
                // (for the pictures between this one and its neighbours: each layer more from the one read nearer to its pixels' middles)
                float2 l = float2(tw_loss(pa), tw_loss(pb)), k = float2(tw_loss(pm[0]), tw_loss(pm[1])), g = float2(1.0f - T.wb, T.wb); l = g / (0.15f + l); k = g / (0.15f + k);
                keep[2u * pi] = half4(half3((sqrt(Ba) * l.x + sqrt(Bb) * l.y) / (l.x + l.y)), 1.0h); keep[2u * pi + 1u] = half4(half3((sqrt(Ma) * k.x + sqrt(Mb) * k.y) / (k.x + k.y)), 1.0h);
            }
        }
        if (!two && (me.w & TS_PANE)) ab[6u * pi + 3u].x = !ok ? 1.0h : bad ? 2.0h : !tw_same_mir(na, pm[0], size, what.x, zm[0]) ? 3.0h : !tw_same_mir(nb, pm[1], size, what.x, zm[1]) ? 4.0h : 5.0h;      // (for REEVEE_TW_ONLY=5)
        // (nor may a highlight lie there that is not here, or one here that is not there)
        bool glints = false; if (!two && ok && !bad) { uint n = size.x * size.y; int2 qa = clamp(int2(floor(pm[0])), int2(0), int2(size) - 1), qb = clamp(int2(floor(pm[1])), int2(0), int2(size) - 1); glints = abs(tw_glint(seen, n)[pi] - mix(tw_glint(na, n)[uint(qa.y) * size.x + uint(qa.x)], tw_glint(nb, n)[uint(qb.y) * size.x + uint(qb.x)], T.wb)) > 4.0f; }
        if (!two && ok && !bad && !glints && zn > F.clip_start && tw_at(na, pm[0], size, me) && tw_at(nb, pm[1], size, me) && tw_same_mir(na, pm[0], size, what.x, zm[0]) && tw_same_mir(nb, pm[1], size, what.x, zm[1])) {
            ab[6u * pi + 2u] = half4(half3(tw_fetch(sa, pm[0], size)), half(0.4f * tw_loss(pm[0]))); ab[6u * pi + 3u] = half4(half3(tw_fetch(sb, pm[1], size)), half(tw_loss(pm[1]))); }
    }
    if (!two) { ab[6u * pi] = half4(half3(tw_fetch(sa, pa, size)), bad ? half(why) : half(0.4f * tw_loss(pa))); ab[6u * pi + 1u].rgb = half3(tw_fetch(sb, pb, size)); }
    // the group's own ends, read once and not by way of pictures already read (w: 9 not to be had)
    ab[6u * pi + 4u] = half4(0.0h, 0.0h, 0.0h, 9.0h); ab[6u * pi + 5u] = half4(0.0h);
    if (E.ends && !bad && !noend) {
        float z0, z1; float2 p0 = tw_px(cam[3], Pe0, size, z0) + home, p1 = tw_px(cam[4], Pe1, size, z1) + home;
        if (z0 > F.clip_start && z1 > F.clip_start && all(p0 >= 0.0f) && all(p0 <= sz) && all(p1 >= 0.0f) && all(p1 <= sz) && tw_same(n0, p0, size, me.x, z0) && tw_same(n1, p1, size, me.x, z1)) {
            if (two) { bool there = true; float3 e0, e1, m0, m1; tw_pair(k0s, p0, size, there, e0, m0); tw_pair(k1s, p1, size, there, e1, m1); if (there) { ab[6u * pi + 4u] = half4(half3(tw_fetch(s0, p0, size) + (view_transform(F, lut, e0 + Mm) - view_transform(F, lut, e0 + m0)) * 255.0f), half(tw_loss(p0))); ab[6u * pi + 5u] = half4(half3(tw_fetch(s1, p1, size) + (view_transform(F, lut, e1 + Mm) - view_transform(F, lut, e1 + m1)) * 255.0f), half(tw_loss(p1))); } }
            else { ab[6u * pi + 4u] = half4(half3(tw_fetch(s0, p0, size)), half(tw_loss(p0))); ab[6u * pi + 5u] = half4(half3(tw_fetch(s1, p1, size)), half(tw_loss(p1))); } }
    }
}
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
