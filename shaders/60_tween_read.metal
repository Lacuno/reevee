// --tween draws one picture in 16 in full and takes the pixels of the others from finished pictures, moved along. This file reads those pictures at places between pixels, holds the marks of
// what a pixel shows (TS_*), and the tables of its highlights. Nothing runs here but the two small functions a ray calls on its way through panes (`fn_thru`, `fn_via`).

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
#endif
