// First pass over the picture. Most pixels show one even surface: `quick_shade` gives them four samples instead of 16 and notes what is still uncertain (a shadow's edge, a lamp seen by half
// of the samples). `render`, which shades every sample, stands here too. In: the visibility pictures (50). Out: for each pixel a colour with its lamps kept apart (QPix) and marks (qs).

#if ZN_PART != 2
// what nearly every kernel of the pictures reads: the scene, the frame, its samples
#define SCENE_ARGS instance_acceleration_structure as [[buffer(0)]], \
    device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]], device const float2* uv [[buffer(3)]], device const uint* idx [[buffer(4)]], \
    device const ushort* tmat [[buffer(5)]], device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* imat [[buffer(8)]], \
    device const GMat* mat [[buffer(9)]], device const TexArg* tex [[buffer(10)]], device const uint2* ctri [[buffer(11)]], device const half4* cache [[buffer(12)]], \
    constant Frame& F [[buffer(13)]], constant SampleP* SP [[buffer(14)]], device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]], \
    device const GLight* lights [[buffer(22)]], device const float* adat [[buffer(23)]], device const uint2* atab [[buffer(25)]], device const half4* esun [[buffer(26)]], \
    device const float2* dfg [[buffer(28)]], constant float4* par [[buffer(30)]], \
    texture2d<float> sky [[texture(0)]], texture2d<float> skyl [[texture(1)]], texture3d<float> lut [[texture(2)]], texture2d_array<uint> vis [[texture(3)]]
#define SCENE Scn S = { pos, nrm, uv, idx, tmat, mesh, inst, imat, mat, tex, ctri, cache, &F, tbase, gobj, lights, dfg, esun, adat, atab, par, F.acols }
kernel void render(uint2 gid [[thread_position_in_grid]], SCENE_ARGS, device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device float4* accum [[buffer(24)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x;
    if (fl(F) & F_RESOLVE) {
        float3 acc = accum[pi].rgb / float(F.nsamples);
        if ((fl(F) & F_EXR) && !(fl(F) & F_DBG_ID)) outf[pi] = float4(acc, 1.0f);
        out8[pi] = uchar4(uchar3(rint(view_transform(F, lut, acc) * 255.0f)), 255);
        return;
    }
    SCENE;
    shade_full<16>(gid, as, S, F, SP, lights, out8, outf, accum, sky, skyl, lut, vis);
}

// ------------------------------------------------------------------------------------- shade only what differs
// `quick_shade`: a pixel whose 16 visibility samples lie on one even, opaque surface (one object, one material) gets four samples
// spread over it. Light and shadow are kept apart: the sun by four rays to its rim, each lamp by two rays (each pixel of a 2 x 2
// block takes other directions). `quick_decide` accepts it where the four colours agree and the 3 x 3 pixels round it on the same
// object saw the same light: 36 rays to the sun, 18 to each lamp. Otherwise
//   the sun's edge only:  `quick_sun`, the full path's own shadow rays (16, in a penumbra 64) on the stored colour,
//   a lamp's edge:        `quick_shade` again, with the full path's 16 rays to each such lamp (`quick_lamps`),
//   colours differ, edges, layers, glass:  `render_list`, the full path itself, bit for bit.
struct QuickP { uint4 si; float4 u[4]; float4 rim[16]; };
#define Q_VALID 1u
#define Q_EVEN 2u        // the four colours agree
#define Q_LAYER 16u      // seen through a pane or another layer: four full samples
#define Q_DONE 32u       // the sky
#define Q_MORE 64u       // a rough mirror: its mirror image's light is kept apart (QPix.pad, packed) and added by `quick_decide`: the mean of 8 x 8 pixels
#define Q_ASK 128u       // ... and they do not help here: `mirror_more` sends 32 rays
#define Q_MAYBE 0x400u    // ... (beside Q_ASK) only if a pixel close by shows something else
// direction k of 4 in a pixel's mirror lobe: 256 in all in every 8 x 8 pixels, any 4 x 4 of them spread over the whole lobe
inline float2 more_dir(uint2 g, uint k) { uint2 q = g & 7u; uint a = q.x ^ q.y, p = (a & 1u) << 5 | (q.y & 1u) << 4 | (a & 2u) << 2 | (q.y & 2u) << 1 | (a & 4u) >> 1 | q.y >> 2; return float2((float(64u * k + p) + 0.5f) / 256.0f, radical_inverse(k) + 0.25f * radical_inverse(p) + 0.002f); }
// (qs.x, bits 10 to 15) how strong the mirror is, in steps of 7 %: only like ones share their light
inline uint more_code(float3 w) { return (uint(int(rint(log2(max(dot(w, float3(0.2126f, 0.7152f, 0.0722f)), 1e-4f)) * 10.0f)) + 1024) & 63u) << 10; }
inline bool more_like(uint a, uint b) { uint d = ((a >> 10) - (b >> 10)) & 63u; return (a >> 16) == (b >> 16) && (d <= 2u || d >= 62u); }
// a colour in 32 bits: 9 bits each, one exponent
inline uint pack_light(float3 c) { int e; frexp(max(max3(c.x, c.y, c.z), 1e-6f), e); uint3 q = uint3(clamp(rint(ldexp(c, 9 - e)), 0.0f, 511.0f)); return q.x | q.y << 9 | q.z << 18 | uint(clamp(e + 20, 0, 31)) << 27; }
inline float3 unpack_light(uint p) { return ldexp(float3(p & 511u, (p >> 9) & 511u, (p >> 18) & 511u), int(p >> 27) - 29); }
#define Q_SKIP 0x200u     // --tween: not drawn, only read by the pixels round it
#define TWEEN (F.pad6 == 1u)
#define Q_SUN(x) (((x) >> 2) & 3u)      // 0 turned away, 1 lit, 2 dark, 3 mixed

inline float3 q_ray(constant Frame& F, constant SampleP& sp, uint2 gid) {
    float2 px = float2(gid) + 0.5f + sp.jit.xy;
    return normalize(sp.cam_fwd.xyz + (px.x / float(F.width) - 0.5f) * sp.cam_x.xyz + (0.5f - px.y / float(F.height)) * sp.cam_y.xyz);
}
// all samples on one even surface of one material: 1; 2: one that something shines through; 3: all in the sky; else 0
uint q_uniform(thread const Scn& S, constant Frame& F, constant SampleP* SP, texture2d_array<uint> vis, uint2 gid, thread uint& inst) {
    uint2 id0 = vis.read(gid, 0).xy;
    if (id0.x == 0xffffffffu) { for (uint si = 1; si < F.nsamples; ++si) if (vis.read(gid, si).x != id0.x) return 0u; return 3u; }
    GInst I = S.inst[id0.x]; GMesh M = S.mesh[I.mesh];
    inst = id0.x;
    uint m0 = mat_index(S, I, M, id0.y);
    GMat m = S.mat[m0];
    bool layer = (m.flags & MF_ALPHA) || m.transmission > 0.0f || ((m.flags & MF_GRAPH) && m.zlobe == LOBE_GLOSSY);
    uint last = id0.y; bool first = true; float3 P0 = 0.0f, N0 = 0.0f;
    for (uint si = 1; si < F.nsamples; ++si) {
        uint2 id = vis.read(gid, si).xy;
        if (id.x != id0.x) return 0u;
        if (id.y == id0.y || id.y == last) continue;
        if (first) { float3 d = q_ray(F, SP[0], gid); Hit h = vis_geom(S, id0, SP[0].cam_pos.xyz, d, N0); if (!h.ok) return 0u; P0 = SP[0].cam_pos.xyz + d * h.t; first = false; }
        if (mat_index(S, I, M, id.y) != m0) return 0u;
        float3 d = q_ray(F, SP[si], gid), N; Hit h = vis_geom(S, id, SP[si].cam_pos.xyz, d, N);
        if (!h.ok || !same_plane(SP[si].cam_pos.xyz + d * h.t, N, P0, N0)) return 0u;
        last = id.y;
    }
    return layer ? 2u : 1u;
}
// the lamp lies wholly behind the surface
inline bool q_behind(GLight l, float3 P, float3 Ng) {
    float r = lamp_type(l) < 1.5f ? abs(dot(l.u.xyz, Ng)) + abs(dot(l.v.xyz, Ng)) : l.v.w;
    return dot(l.c.xyz - P, Ng) + r <= 0.0f || (lamp_type(l) < 1.5f && dot(P - l.c.xyz, l.nl.xyz) <= 0.0f);
}

// A lamp's 16 rays, shared between neighbours: each pixel of a 2 x 2 block traces 4 of them itself (`quick_lampbits`); ray j of the
// others is taken from the pixels round it where at least two on the same face traced it and all of them agree, else traced here.
// Ray j starts at sample j and ends at the lamp's point j in every pixel, so this is the full path's own sum wherever they are right.
inline float3 q_lamp_ray(uint si, uint2 gid, GLight l, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, texture2d_array<uint> vis) {
    constant SampleP& sp = SP[si];
    float3 d = q_ray(F, sp, gid), Ng, tg; Hit h = vis_geom(S, vis.read(gid, si).xy, sp.cam_pos.xyz, d, Ng);
    float3 P = sp.cam_pos.xyz + d * h.t, o = P + Ng * (1e-4f + 2e-6f * length(P));
    light_target(l, P, sp.lsmp.xy, tg);
    float3 dv = tg - o; float dist = length(dv);
    return dist > 1e-6f ? transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP) : float3(1.0f);
}
#ifdef ZN_SOFT
inline float3 soft_from(float3 P, float3 Ng) { return P + Ng * (1e-4f + 2e-6f * length(P)); }
// all 16 rays known and of one mind
inline bool soft_whole(uint known, float3 sum) { return known == 0xffffu && (sum.y < 0.03f || sum.y > 15.97f); }
#endif
// what a pixel's four rays per lamp found, up to three lamps: x = their numbers (5 bits each, 31: none) and the panes' tint; y, z, w: four rays, a
// byte each, the green that comes through. Panes of one glass dim red and blue by fixed powers of the green, however many
// there are: 8 bits for each power, in 1/64 (0: no pane met)
inline uint q_slot(uint x, uint li) { return (x & 31u) == li ? 1u : ((x >> 5) & 31u) == li ? 2u : ((x >> 10) & 31u) == li ? 3u : 0u; }
inline float3 q_tint(uint x, uint v) { float g = float(v) / 255.0f; return v == 0u || v == 255u ? float3(g) : float3(pow(g, float((x >> 15) & 255u) / 64.0f), g, pow(g, float((x >> 23) & 255u) / 64.0f)); }
inline uint q_key(float3 N) { uint3 n = uint3(rint((N + 1.0f) * 15.5f)); return ((n.x * 1024u + n.y * 32u + n.z) & 0xffffu) << 16; }
// the known rays; sum: what they let through in all (0..1 each, in 1/255)
uint q_shared(uint2 gid, uint li, constant Frame& F, device const uint4* qv, device const uint4* qs, thread float3& sum) {
    uint pi = gid.y * F.width + gid.x, key = qs[pi].x >> 16, ok = 0u;
    uint val[9], pix = 0u, tint = 0u;      // the 3 x 3 pixels' four rays, a byte each
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x, ++pix) {
        int2 g = int2(gid) + int2(x, y);
        val[pix] = 0u;
        if (any(g < 0) || g.x >= int(F.width) || g.y >= int(F.height)) continue;
        uint k = uint(g.y) * F.width + uint(g.x); uint4 v = qv[k];
        uint slot = q_slot(v.x, li), tn = v.x >> 15;
        if ((lean(F) & 1u) && slot == 0u && (qs[k].x >> 16) == key && (qs[k].x & (Q_VALID | Q_LAYER | Q_DONE)) == Q_VALID && !((qs[k].w >> li) & 1u) && ((qs[k].y ^ qs[k].z) >> li & 1u)) {     // (a pixel that is sure: all four seen, or all blocked)
            val[pix] = (qs[k].y >> li) & 1u ? 0xffffffffu : 0u; ok |= 1u << pix; continue;
        }
        if (slot == 0u || (qs[k].x >> 16) != key) continue;
        if (tn) { if (tint == 0u) tint = v.x; else if (abs(int(tn & 255u) - int((tint >> 15) & 255u)) > 4 || abs(int(tn >> 8) - int(tint >> 23)) > 4) continue; }
        val[pix] = v[slot]; ok |= 1u << pix;
    }
    uint ph = (gid.x & 1u) + 2u * (gid.y & 1u), known = 0u;
    sum = 0.0f;
    // --lean: where the shadow's edge is wider than the 3 x 3 pixels, their rays together are the 16, one pixel of blur in the shadow alone
    if ((lean(F) & 1u) && ((ok >> 4) & 1u)) {
        const uint wt[9] = { 1u, 2u, 1u, 2u, 4u, 2u, 1u, 2u, 1u };
        float w[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; float3 s4[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; uint lo = 1020u, hi = 0u;
        for (uint p = 0; p < 9u; ++p) if ((ok >> p) & 1u) {
            uint c = (p == 4u ? 0u : (p == 3u || p == 5u) ? 1u : (p == 1u || p == 7u) ? 2u : 3u), n = 0u; float3 a = 0.0f;
            for (uint j = 0; j < 4u; ++j) { uint b = (val[p] >> (8u * j)) & 255u; n += b; a += q_tint(tint, b); }
            lo = min(lo, n); hi = max(hi, n); w[c] += float(wt[p]); s4[c] += float(wt[p]) * a;
        }
        if (hi - lo <= 520u && w[0] > 0.0f && w[1] > 0.0f && w[2] > 0.0f && w[3] > 0.0f) {
            for (uint c = 0; c < 4u; ++c) sum += s4[c] / w[c];
            return 0xffffu;
        }
    }
    // the pixels of the other three kinds: left and right, above and below, the corners
    const uint3 pair[4] = { uint3(4u, 4u, ph), uint3(3u, 5u, ph ^ 1u), uint3(1u, 7u, ph ^ 2u), uint3(0u, 8u, ph ^ 3u) };
    for (uint c = 0; c < 4u; ++c) {
        uint a = pair[c].x, b = pair[c].y;
        if (!((ok >> a) & (ok >> b) & 1u)) continue;
        bool four = c == 3u && ((ok >> 2) & (ok >> 6) & 1u);
        for (uint j = 0; j < 4u; ++j) {
            int p = int((val[a] >> (8u * j)) & 255u), q = int((val[b] >> (8u * j)) & 255u);
            int lo = min(p, q), hi = max(p, q);
            if (four) { int u = int((val[2] >> (8u * j)) & 255u), v = int((val[6] >> (8u * j)) & 255u); lo = min3(lo, u, v); hi = max3(hi, u, v); }
            if (hi - lo > 2) continue;
            known |= 1u << (4u * j + pair[c].z); sum += q_tint(tint, uint(p));
        }
    }
    return known;
}

// the lamps in `refine` with all 16 rays; the missing ones one after the other, whatever the lamp (the GPU's threads stay together)
void q_refine(uint2 gid, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, device const GLight* lights, texture2d_array<uint> vis,
              uint refine, device const uint4* qv, device const uint4* qs, thread float3* T) {
    uint miss[32], m = refine, cur = 32u;
    while (m) {
        uint li = ctz(m); m &= m - 1u;
        uint kn = q_shared(gid, li, F, qv, qs, T[li]); miss[li] = ~kn & 0xffffu;
#ifdef ZN_SOFT
        if (!soft_whole(kn, T[li])) { miss[li] = 0xffffu; T[li] = 0.0f; }
#endif
    }
    m = refine;
    while (true) {
        while (m && (cur == 32u || miss[cur] == 0u)) { cur = ctz(m); m &= m - 1u; }
        if (cur == 32u || miss[cur] == 0u) break;
        uint si = ctz(miss[cur]); miss[cur] &= miss[cur] - 1u;
#ifdef ZN_SOFT
        float3 d = q_ray(F, SP[si], gid), Ng; Hit h = vis_geom(S, vis.read(gid, si).xy, SP[si].cam_pos.xyz, d, Ng);
        T[cur] += soft_rays(si, soft_from(SP[si].cam_pos.xyz + d * h.t, Ng), lights[cur], as, S);
#else
        T[cur] += q_lamp_ray(si, gid, lights[cur], as, S, F, SP, vis);
#endif
    }
    m = refine;
    while (m) { uint li = ctz(m); m &= m - 1u; T[li] /= float(F.nsamples); }
}

// the ray a pixel sends first: five neighbours in a row and two rows ask different parts of the lamp, so a shadow line that only some parts throw is met
// (only the pixels of a chessboard send one, so along a row it counts every second one: with x itself half of the parts would never be asked)
inline uint q_first(uint2 g) { return (5u * (g.x >> 1) + 7u * g.y) & 15u; }
// refine: bits of the lamps that get all 16 rays
bool q_shade(uint2 gid, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, constant QuickP& Q, device const GLight* lights,
             texture2d<float> sky, texture2d<float> skyl, texture3d<float> lut, texture2d_array<uint> vis, uint inst, uint refine, thread QPix& out, thread uint4& st, uint2 sure, uint2 own, device const uint4* qv = nullptr, device const uint4* qs = nullptr) {
    uint phase = (gid.x & 1u) + 2u * (gid.y & 1u);
    uint nl = F.nlights;
    float3 ray[4], T[32]; Hit hit[4]; float3 Ng0 = 0.0f, P0 = 0.0f;
    for (uint k = 0; k < 4u; ++k) {
        constant SampleP& sp = SP[Q.si[k]];
        ray[k] = q_ray(F, sp, gid);
        float3 Ng; hit[k] = vis_geom(S, vis.read(gid, Q.si[k]).xy, sp.cam_pos.xyz, ray[k], Ng);
        if (!hit[k].ok) return false;
        hit[k].cov = 1.0f;
        float3 P = sp.cam_pos.xyz + ray[k] * hit[k].t;
        if (k == 0u) { P0 = P; Ng0 = Ng; }
    }
    // the lamps: seen, blocked, or not the same everywhere
    uint on = 0u, off = 0u, mixed = 0u, dark = 0u, kown = (q_first(gid) & 3u) == phase ? q_first(gid) >> 2 : 9u;      // (dark: not seen by any of the four, its light kept all the same)
    uint bl = lamps_blocked(S, lit_face(as, S, hit[0], ray[0]));
    float3 Tr[32]; uchar rays[32]; uint srays = 16u;
    if (refine) q_refine(gid, as, S, F, SP, lights, vis, refine, qv, qs, Tr);
    // `live`: the lamps that may send light here. Only they are looked at from here on: most of a scene's 25 are known to be blocked
    uint live = 0u; off = sure.y & ~sure.x;
    float lamp_max[32]; float3 lamp_sum[32];
    for (uint m = ((1u << nl) - 1u) & ~off; m; m &= m - 1u) {
        uint li = ctz(m);
        GLight l = lights[li];
        T[li] = 1.0f; rays[li] = 0; lamp_max[li] = 0.0f; lamp_sum[li] = 0.0f; live |= 1u << li;
        if (l.p.z > 0.5f) continue;
        uint bit = 1u << li;
        if (l.u.w < 0.5f) { on |= bit; rays[li] = 31u; continue; }       // (without a shadow it is seen everywhere. It was marked neither seen nor blocked, so the edge pixels round this one took it as dark)
        if (q_behind(l, P0, Ng0)) { live &= ~bit; continue; }
        if (refine & bit) {
            T[li] = Tr[li]; if (max3(T[li].x, T[li].y, T[li].z) <= 0.0f) live &= ~bit;
            continue;
        }
        if ((sure.x & sure.y) >> li & 1u) { T[li] = 0.5f; continue; }       // (too faint for a ray)
        if ((sure.x >> li) & 1u) { on |= bit; rays[li] = 31u; continue; }
        bool hint = li < 16u && ((bl >> li) & 1u);
        // four of the full path's 16 rays; the other three pixels of the block trace the others (thin bars before a lamp show there)
        float3 a = 0.0f, sumT = 0.0f; bool same = true;
        uint nr = hint ? 2u : 4u, rb = 16u; bool dim = false;       // (two where the cache calls the lamp blocked)
        for (uint k = 0; k < nr; ++k) {
            float3 t = k == kown && (((own.x ^ own.y) >> li) & 1u) ? float3((own.x >> li) & 1u) : q_lamp_ray(4u * k + phase, gid, l, as, S, F, SP, vis);
            sumT += t;
            if (min3(t.x, t.y, t.z) >= 0.998f) rb |= 1u << k; else if (max3(t.x, t.y, t.z) > 1e-3f) rb = 0u;      // (rb: these rays for `quick_lampbits`; 0: not kept)
            if (rb == 0u) dim = true;
            if (k == 0u) a = t; else same = same && same_T(a, t);
        }
        T[li] = sumT / float(nr);
        rays[li] = nr == 4u && !dim ? uchar(rb) : 0;
        if (!same) mixed |= bit;
        else if (max3(a.x, a.y, a.z) <= 1e-3f) { T[li] = 0.0f; if (hint || li >= 16u) off |= bit; else if (lean(F) & 32u) { off |= bit; dark |= bit; } else mixed |= bit; }
        else if (min3(a.x, a.y, a.z) >= 0.98f) on |= bit;
        else { on |= bit; off |= bit; }      // through a pane
        if (max3(T[li].x, T[li].y, T[li].z) <= 0.0f && !((mixed | dark) & bit)) live &= ~bit;
    }
    float3 dsum = 0.0f, sum = 0.0f, sunsum = 0.0f, lo = 1e9f, hi = -1e9f;
    float3 t0 = 0.0f; uint nsun = 0u, sun = 0u; bool same = true;
    float3 msum = 0.0f, lo0 = 1e9f, hi0 = -1e9f; uint wide = 0u; bool more = false, ask = false, maybe = false; uint flat = 0u; float blur = 0.0f; float3 wsum = 0.0f;      // (the mirror images' share; the rest without it)
    for (uint k = 0; k < 4u; ++k) {
        constant SampleP& sp = SP[Q.si[k]];
        Hit h = hit[k];
        float3 d = ray[k], V = -d, sun_dir = sp.sun.xyz, L = 0.0f, Ls = 0.0f;
        Surf s = surface(S, h, d, h.t, Look{ h.t * F.pixel_angle, float4(sp.cam_pos.xyz, 1.0f) });
        if (s.transmission > 0.0f || s.lobe == LOBE_GLOSSY || (s.graph && max3(s.behind.x, s.behind.y, s.behind.z) > 0.0f)) return false;
        float3 Nm = shine_normal(s.N, s.Ng, d); float NoV = max(dot(Nm, V), 1e-4f);
        float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec;
        float3 f0 = mix(float3(f0d), s.base, s.metallic), f90 = float3(1.0f);
        float2 eb = env_brdf(S, NoV, s.rough);
        float3 Es = spec_albedo(f0, eb), msg = ms_gain(f0, eb);
        float dspec = 1.0f - spec_albedo(float3(f0d), eb).x;
        if (s.lobe != LOBE_PRINCIPLED) { f90 = f0; Es = f0; msg = float3(1.0f / max(eb.x + eb.y, 0.05f)); dspec = 1.0f; }
        float3 diffw = s.base * (1.0f - s.metallic) * dspec;
        float eps = 1e-4f + 2e-6f * length(s.P), rs = max(s.rough, 0.08f), Tb = s.bsdf;
        L += s.emission;
        if (fl(F) & F_SUN) {
            float NoL = dot(s.N, sun_dir);
            if (NoL > 0.0f && dot(s.Ng, sun_dir) > 0.0f) {
                Ls = Tb * F.sun_irr.rgb * NoL * (diffw / PI + msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90));
                if (refine == 0u) {
                    // (four of the 64 parts of the sun's disc, others in each pixel of a 4 x 4 block, for `q_sun`)
                    float3 sd = (lean(F) & 8u) ? SP[4u * k + phase].sun16[((gid.x >> 1) & 1u) + 2u * ((gid.y >> 1) & 1u) + 4u * ((gid.x >> 2) & 1u) + 8u * ((gid.y >> 2) & 1u)].xyz : Q.rim[4u * k + ((k + phase) & 3u)].xyz;
                    float3 t = ((sure.x | sure.y) >> 31) ? float3(sure.x >> 31) : transmittance(as, S, s.P + s.Ng * eps, sd, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                    if (min3(t.x, t.y, t.z) >= 0.998f) srays += srays & 16u ? 1u : 0u; else if (max3(t.x, t.y, t.z) > 1e-3f) srays = 0u;
                    if (nsun == 0u) t0 = t; else if (any(abs(t - t0) > 0.02f)) same = false;
                }
                nsun++;
            }
        }
        Hit hc = lit_face(as, S, h, ray[k]);
        float3 E = (fl(F) & F_CACHE) ? cache_at(S, hc.inst, hc.prim, hc.bary, hc.front) : F.ambient.rgb * PI;
        E *= sky_share(s.N, s.Ng);
        float3 wd = Tb * max(diffw, Es), mirror = 0.0f; bool shine = false;
        for (uint m = max3(wd.x, wd.y, wd.z) > 0.003f ? live : 0u; m; m &= m - 1u) {
            uint li = ctz(m); if (lights[li].p.z > 0.5f) continue;
            float3 Ld, v; float so;
            float3 e = light_irr(as, S, lights[li], s.P, s.N, s.Ng, eps, sp.lsmp.xy, Ld, so, float3(1.0f), v, max3(E.x, E.y, E.z));
            float3 w = Tb * diffw / PI;
            if (so > 0.0f) w += Tb * msg * ggx_spec(s.N, V, Ld, rs, f0, f90);
            float3 c = w * e;
            lamp_max[li] = max(lamp_max[li], max3(c.x, c.y, c.z)); lamp_sum[li] += c;
            L += c * T[li];
        }
        L += Tb * diffw * E / PI;
        if (s.lobe != LOBE_DIFFUSE) {
            float3 wr = Tb * Es * shine_cut(Nm, s.N, s.Ng), Lenv = E / PI;
            if (s.rough < F.spec_rough_trace && !(fl(F) & F_DBG_NOREFL) && max3(wr.x, wr.y, wr.z) > 0.004f) {
                wr *= metal_cut(s, d); mirror = wr; wsum += 0.25f * wr;
                float ar = max(s.rough * s.rough, 1e-4f), u1 = Q.u[k].x, u2 = Q.u[k].y, far = 0.0f;
                bool lies = MORE_ON && ar >= MORE_AR && dot(s.N, s.Ng) > 0.9999f; if (lies) { float2 u = more_dir(gid, k); u1 = u.x; u2 = u.y; }
                float th = atan(ar * sqrt(u1 / max(1.0f - u1, 1e-6f))), ph = 2.0f * PI * u2;
                float3 R = reflect(d, tangent_dir(Nm, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))));
                if (dot(R, s.Ng) <= 0.0f) R = reflect(d, Nm);
                Lenv = shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, h.t, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, 0.5f * ar, &far);
                // (the lobe is wider than what the pixels round it span)
                float px = MORE_ON && ar >= MORE_AR ? 2.0f * ar * far / (F.pixel_angle * (h.t + far)) : 0.0f; wide += px > 4.0f ? 1u : 0u; flat += lies ? 1u : 0u; blur = max(blur, px);
            } else {
                wr = Tb * rough_albedo(S, s, d, f0, Es);
#ifdef ZN_LAMPSEE
                bool lies = dot(s.N, s.Ng) > 0.9999f; mirror = Tb * msg * lamps_shine(as, S, s, V, eps, lies ? more_dir(gid, k) : sp.lsmp.xy, f0, f90); wsum += 0.25f * Tb * Es; flat += lies ? 1u : 0u; wide++; blur = 99.0f; shine = true;
#endif
            }
            if (shine) L += wr * Lenv + mirror; else { L += wr * Lenv; mirror *= Lenv; }
        }
        if ((fl(F) & F_HAZE) && s.haze) { float fac = (1.0f - exp(-h.t / F.haze_dist)) * F.haze.w; L = mix(L, F.haze.rgb, fac); Ls *= 1.0f - fac; mirror *= 1.0f - fac; }
        if (!all(isfinite(L)) || !all(isfinite(Ls))) return false;
        sum += L; sunsum += Ls; dsum += Tb * (diffw + Es) + s.emission;
        lo = min(lo, L + Ls); hi = max(hi, L + Ls);
        if (MORE_ON) { msum += mirror; float3 rest = L + Ls - mirror; lo0 = min(lo0, rest); hi0 = max(hi0, rest); }
    }
    if (nsun > 0u) sun = nsun < 4u || !same ? 3u : (min3(t0.x, t0.y, t0.z) >= 0.98f ? 1u : (max3(t0.x, t0.y, t0.z) <= 1e-3f ? 2u : 3u));
    dsum *= 0.25f;
    out.a = float4(sum * 0.25f, dsum.r + 0.5f * dsum.g); out.b = float4(sunsum * 0.25f, dsum.b + 0.5f * dsum.g);   // (.w: the surface's own colour, for a look at the neighbours)
    // the four colours agree on the screen, with the sun and without it
    float3 dl = view_transform(F, lut, hi) - view_transform(F, lut, lo);
    bool even = max3(dl.x, dl.y, dl.z) * 255.0f * 16.0f <= float(F.pad3);
    // A rough mirror: four directions, the same in every pixel, draw four sharp images. A flat face's pixels take turns with 64 directions, 8 x 8 of them have 256 (`mirror_mean`);
    // on a curved or uneven one `mirror_more` sends 32 rays where the four differ. The mirror image's light is kept apart
    // (too narrow a lobe for the mean of 8 x 8 pixels: the turns would show as dots)
    bool narrow = flat == 4u && blur < 12.0f; if (narrow) flat = 0u;
    if (MORE_ON && (flat == 4u || (wide == 4u && !even) || narrow)) {
        maybe = narrow && max3(dl.x, dl.y, dl.z) * 255.0f <= 1.5f;      // (its four agree: `mirror_mean` asks the pixels round it)
        dl = view_transform(F, lut, hi0 + 0.25f * msum) - view_transform(F, lut, lo0 + 0.25f * msum);
        bool rest = max3(dl.x, dl.y, dl.z) * 255.0f * 16.0f <= float(F.pad3); more = flat == 4u || rest || narrow; ask = flat != 4u; even = rest;
    }
    out.pad = MORE_ON ? pack_light(0.25f * msum) : 0u; if (more) out.a.rgb -= 0.25f * msum;
    // a lamp that adds less than 1/400 of the pixel's light needs no exact edge
    float3 tot = out.a.rgb;
    float floor_l = 0.0025f * max3(tot.x, tot.y, tot.z);
    for (uint m = live; m; m &= m - 1u) { uint li = ctz(m); if (lamp_max[li] <= floor_l && !((off >> li) & 1u)) { on &= ~(1u << li); off &= ~(1u << li); mixed &= ~(1u << li); } else if ((mixed >> li) & 1u) { on &= ~(1u << li); off &= ~(1u << li); } }
    out.ids = 0xffffffffu; out.rays = 0u; out.sun = 0u;
    if (refine == 0u) {
        uint n = 0u;
        uint first = (mixed | dark) & live, second = (on | off) & ~(mixed | dark) & live;       // (the uncertain ones first)
        for (; (first | second) && n < Q_KEPT; ) {
            uint li = ctz(first ? first : second); if (first) first &= first - 1u; else second &= second - 1u;
            if ((!((mixed >> li) & 1u) && max3(T[li].x, T[li].y, T[li].z) - min3(T[li].x, T[li].y, T[li].z) > 0.015f)) continue;
            float3 c = 0.25f * lamp_sum[li];
            if (max3(c.x, c.y, c.z) > 6e4f || (lamp_max[li] <= 0.0f && ((off >> li) & 1u))) continue;       // (blocked without a doubt: its light was not worked out)
            out.c[n] = half4(half3(c), half(T[li].y));
            out.ids = (out.ids & ~(31u << (5u * n))) | (li << (5u * n));
            if (lean(F) & 8u) out.rays |= uint(rays[li]) << (5u * n);
            out.a.rgb -= float3(out.c[n].rgb) * T[li].y; n++;
        }
    }
    if ((lean(F) & 8u) && refine == 0u && nsun == 4u && (srays & 16u)) out.sun = srays + 1u - 16u;       // (1 + how many of the four see the sun; 0: not known)
    // (a mixed lamp has neither bit, but is counted: the state's bits 8..)
    st = uint4(Q_VALID | (even ? Q_EVEN : 0u) | (more ? Q_MORE : 0u) | (ask ? Q_ASK : 0u) | (more ? (ask ? (maybe ? Q_MAYBE : 0u) : more_code(wsum)) : 0u) | (sun << 2) | q_key(Ng0), on, off, mixed);
    return true;
}

inline float3 q_lamps(device const QPix& q) {
    float3 c = 0.0f;
    for (uint n = 0; n < Q_KEPT && ((q.ids >> (5u * n)) & 31u) != 31u; ++n) c += float3(q.c[n].rgb) * q.c[n].w;
    return c;
}
inline void q_write(uint pi, float3 acc, constant Frame& F, texture3d<float> lut, device uchar4* out8, device float4* outf) {
    if (fl(F) & F_EXR) outf[pi] = float4(acc, 1.0f);
    out8[pi] = uchar4(uchar3(rint(view_transform(F, lut, acc) * 255.0f)), 255);
}

inline uint q_append(device atomic_uint* args, uint list) {
    uint at = atomic_fetch_add_explicit(&args[list * 4u + 3u], 1u, memory_order_relaxed);
    if (at % (list == 0u ? 2u : list == 3u ? 16u : list == 4u ? 1u : 32u) == 0u)       // (the full list: 16 threads per pixel, the layers': two)
        atomic_fetch_add_explicit(&args[list * 4u], 1u, memory_order_relaxed);
    return at;
}
// --lean: before anything is shaded, one ray from every pixel to each lamp and to the sun (`q_first`). Where all pixels of a face within
// 7 x 7 say the same (x: seen, y: blocked, both: too faint to count), `quick_shade` sends no more; else its four. A shadow one pixel wide is met by the ray of the pixel it lies on.
uint2 q_sure(uint2 gid, constant Frame& F, device const uint4* pre, thread uint2& own) {
    uint4 me = pre[gid.y * F.width + gid.x]; own = me.zw; uint a = 0xffffffffu, b = 0xffffffffu, n = 0u;
    if (me.x == 0xffffffffu) { own = 0u; return uint2(0u); }
#ifndef T_WIN
#define T_WIN 4
#define T_MIN 20u
#endif
    for (int y = max(int(gid.y) - T_WIN, 0); y <= min(int(gid.y) + T_WIN, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - T_WIN, 0), e = x + ((x ^ y) & 1); e <= min(int(gid.x) + T_WIN, int(F.width) - 1); e += 2) {
        uint4 t = pre[uint(y) * F.width + uint(e)]; if (t.x != me.x || t.y != me.y >> 1 << 1) continue;
        a &= t.z; b &= t.w; n++;
    }
    return n >= T_MIN ? uint2(a, b) : uint2(0u);
}
kernel void quick_shade(uint2 gid [[thread_position_in_grid]], SCENE_ARGS, device uchar4* out8 [[buffer(15)]], device const uint4* pre [[buffer(16)]], device float4* accum [[buffer(24)]],
        device QPix* qp [[buffer(17)]], device uint4* qs [[buffer(18)]], device uint* qi [[buffer(19)]], device atomic_uint* args [[buffer(27)]],
        constant QuickP& Q [[buffer(29)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    device uint2* ql = (device uint2*)accum;       // (the lists are bound there)
    uint pi = gid.y * F.width + gid.x;
    SCENE;
    uint inst0 = 0xffffffffu; QPix q; uint4 st; uint skip = 0u;
    if (TWEEN) { uint m = qs[pi].x; skip = m & 1u ? 0u : Q_SKIP; if (!(m & 2u)) { qs[pi] = uint4(Q_SKIP, 0u, 0u, 0u); qi[pi] = 0xffffffffu; return; } }
    q.ids = 0xffffffffu; q.rays = 0u; q.sun = 0u;
    uint kind = q_uniform(S, F, SP, vis, gid, inst0);
    if (kind == 3u) {
        q.a = 0.0f; q.b = 0.0f;
        for (uint si = 0; si < F.nsamples; ++si) q.a.rgb += sky_cam(S, sky, q_ray(F, SP[si], gid));
        q.a.rgb /= float(F.nsamples); st = uint4(Q_VALID | Q_EVEN | Q_DONE, 0u, 0u, 0u);
    } else if (kind == 2u) {
        qs[pi] = uint4(skip, 0u, 0u, 0u); qi[pi] = inst0;
        ql[3u * F.width * F.height + q_append(args, 3u)] = uint2(pi, 0u);
        return;
    }
    uint2 sure = 0u, own = 0u; if ((lean(F) & 32u) && kind == 1u) sure = q_sure(gid, F, pre, own);
    if (kind == 3u) {} else if (kind == 0u || !q_shade(gid, as, S, F, SP, Q, lights, sky, skyl, lut, vis, inst0, 0u, q, st, sure, own)) { qs[pi] = uint4(skip, 0u, 0u, 0u); return; }
    st.x |= skip; qp[pi] = q; qs[pi] = st; qi[pi] = inst0;
}
#endif
