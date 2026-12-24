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
        if (l.p.z > 0.5f || l.u.w < 0.5f) continue;
        uint bit = 1u << li;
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
    for (uint k = 0; k < 4u; ++k) {
        constant SampleP& sp = SP[Q.si[k]];
        Hit h = hit[k];
        float3 d = ray[k], V = -d, sun_dir = sp.sun.xyz, L = 0.0f, Ls = 0.0f;
        Surf s = surface(S, h, d, h.t, Look{ h.t * F.pixel_angle, float4(sp.cam_pos.xyz, 1.0f) });
        if (s.transmission > 0.0f || s.lobe == LOBE_GLOSSY || (s.graph && max3(s.behind.x, s.behind.y, s.behind.z) > 0.0f)) return false;
        float NoV = max(dot(s.N, V), 1e-4f);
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
                    float3 sd = (lean(F) & 8u) ? SP[4u * k + phase].sun4[((gid.x >> 1) & 1u) + 2u * ((gid.y >> 1) & 1u)].xyz : Q.rim[4u * k + ((k + phase) & 3u)].xyz;
                    float3 t = ((sure.x | sure.y) >> 31) ? float3(sure.x >> 31) : transmittance(as, S, s.P + s.Ng * eps, sd, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                    if (min3(t.x, t.y, t.z) >= 0.998f) srays += srays & 16u ? 1u : 0u; else if (max3(t.x, t.y, t.z) > 1e-3f) srays = 0u;
                    if (nsun == 0u) t0 = t; else if (any(abs(t - t0) > 0.02f)) same = false;
                }
                nsun++;
            }
        }
        Hit hc = lit_face(as, S, h, ray[k]);
        float3 E = (fl(F) & F_CACHE) ? cache_at(S, hc.inst, hc.prim, hc.bary, hc.front) : F.ambient.rgb * PI;
        float3 wd = Tb * max(diffw, Es);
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
            float3 wr = Tb * Es, Lenv = E / PI;
            if (s.rough < F.spec_rough_trace && !(fl(F) & F_DBG_NOREFL) && max3(wr.x, wr.y, wr.z) > 0.004f) {
                float ar = max(s.rough * s.rough, 1e-4f), u1 = Q.u[k].x;
                float th = atan(ar * sqrt(u1 / max(1.0f - u1, 1e-6f))), ph = 2.0f * PI * Q.u[k].y;
                float3 R = reflect(d, tangent_dir(s.N, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))));
                if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.N);
                Lenv = shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, h.t, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, 0.5f * ar);
            } else wr = Tb * rough_albedo(S, s, d, f0, Es);
            L += wr * Lenv;
        }
        if ((fl(F) & F_HAZE) && s.haze) { float fac = (1.0f - exp(-h.t / F.haze_dist)) * F.haze.w; L = mix(L, F.haze.rgb, fac); Ls *= 1.0f - fac; }
        if (!all(isfinite(L)) || !all(isfinite(Ls))) return false;
        sum += L; sunsum += Ls; dsum += Tb * (diffw + Es) + s.emission;
        lo = min(lo, L + Ls); hi = max(hi, L + Ls);
    }
    if (nsun > 0u) sun = nsun < 4u || !same ? 3u : (min3(t0.x, t0.y, t0.z) >= 0.98f ? 1u : (max3(t0.x, t0.y, t0.z) <= 1e-3f ? 2u : 3u));
    dsum *= 0.25f;
    out.a = float4(sum * 0.25f, dsum.r + 0.5f * dsum.g); out.b = float4(sunsum * 0.25f, dsum.b + 0.5f * dsum.g);   // (.w: the surface's own colour, for a look at the neighbours)
    // the four colours agree on the screen, with the sun and without it
    float3 dl = view_transform(F, lut, hi) - view_transform(F, lut, lo);
    bool even = max3(dl.x, dl.y, dl.z) * 255.0f * 16.0f <= float(F.pad3);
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
    st = uint4(Q_VALID | (even ? Q_EVEN : 0u) | (sun << 2) | q_key(Ng0), on, off, mixed);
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
    if (at % (list == 0u ? 2u : list == 3u ? 16u : 32u) == 0u)       // (the full list: 16 threads per pixel, the layers': two)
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
void l_neighbours(uint2 gid, constant Frame& F, uint inst, uint key, device const uint4* qs, device const uint* qi, thread uint& lon, thread uint& loff);
#ifdef ZN_RECTS
constant bool RAYS_LATER = true;
#else
constant bool RAYS_LATER = false;      // (point and spot lamps shine back as well: their rays are traced in place)
#endif
// The shadow rays and the mirror images of these samples are not traced where they come up, inside the largest kernels there are (6 to 8 ns a ray, against about 1 in a
// small one). `lean_shade` and `layers_shade` write down what is to be asked (LATE); `late_mirror` shades the mirror images, `late_ask` goes through the lamps of each surface
// and lists the rays that are needed, `late_trace` sends them, all threads busy, and `lean_sum` and `layers_sum` add up.
struct LSurf { packed_float3 P; uint ask; packed_float3 N; uint seen; packed_float3 Ng; float base; packed_float3 kd; uint next; packed_float3 sun; uint who; };
// ask: lamps, bit 31 the sun (sun: its light); seen: lamps known to be seen; kd: what a lamp's irradiance counts; base: the light that is there without them; who: LATE_WHO.
// After `late_ask` N is the light that needed no ray, kd that of the lamps asked, without their shadows, and seen the first of the rays
struct LMir { packed_float3 o, d; float cone, spread; packed_half3 off; ushort si; };       // off: to a pane's second face (si & 0x100: it has one). `late_mirror` puts the light of both faces over o and d
struct LUse { packed_float3 w; uint at, next, who; };        // a mirror image (at: LMir's number x 2 + the face) in a sample, with its weight
struct LRay { uint surf; packed_half3 c; ushort li; uint next; };       // c: its light, then what came through of it
struct LSun { packed_float3 o; uint at; packed_half3 c; ushort si; };       // the sun on what a mirror image shows, without its shadow; at: LMir's number x 4 + which faces (1, 2 or both)
#define LATE_WHO(k, apart, sh) ((k) | (apart) << 2 | (sh) << 4)       // which of the sums it belongs to; its lamps and sun apart from the rest (`l_sun`); the sample number of its rays
struct Later { device atomic_uint* n; device uint2* head; device LSurf* surf; device LMir* mir; device LUse* use; device LRay* ray; device LSun* sun; uint cap[4], heads, k; uint2 last; };      // last: the sample's latest surface and use
// n: the room of each list (LATE_*) and of the heads; then for each round (0, 1: `lean_shade`, 2: `layers_shade`) four numbers a list: threadgroups, 1, 1, entries. at: the lists' memory
#define LATE_MIR 0u
#define LATE_SURF 1u
#define LATE_USE 2u
#define LATE_RAY 3u
inline Later later_of(device atomic_uint* n, device uchar* at, uint round) {
    Later q; q.n = n + 8u + 16u * round; q.k = 0u; q.last = 0xffffffffu;
    for (uint l = 0; l < 4u; ++l) q.cap[l] = atomic_load_explicit(&n[l], memory_order_relaxed);
    q.heads = atomic_load_explicit(&n[4], memory_order_relaxed);
    q.head = reinterpret_cast<device uint2*>(at); at += ulong(q.heads) * sizeof(uint2);
    q.mir = reinterpret_cast<device LMir*>(at); at += ulong(q.cap[LATE_MIR]) * sizeof(LMir);
    q.surf = reinterpret_cast<device LSurf*>(at); at += ulong(q.cap[LATE_SURF]) * sizeof(LSurf);
    q.use = reinterpret_cast<device LUse*>(at); at += ulong(q.cap[LATE_USE]) * sizeof(LUse);
    q.ray = reinterpret_cast<device LRay*>(at); at += ulong(q.cap[LATE_RAY]) * sizeof(LRay);
    q.sun = reinterpret_cast<device LSun*>(at);      // (as much room as for the mirror images; its numbers stand behind all the others)
    return q;
}
// `count` free entries of a list in one piece (one atomic for all threads of the group that ask). No room: 0xffffffff, and render.rs makes more and draws the picture again
inline uint list_take(device atomic_uint* n, uint count, uint room) {
    uint sum = simd_sum(count), off = simd_prefix_exclusive_sum(count), at = 0u;
    if (simd_is_first()) { at = atomic_fetch_add_explicit(&n[3], sum, memory_order_relaxed); atomic_fetch_max_explicit(&n[0], (at + sum + 31u) / 32u, memory_order_relaxed); }
    at = simd_broadcast_first(at) + off;
    return at + count <= room ? at : 0xffffffffu;
}
inline uint later_take(thread const Later& q, uint list) { return list_take(q.n + 4u * list, 1u, q.cap[list]); }
inline uint later_count(thread const Later& q, uint list) { return min(atomic_load_explicit(&q.n[4u * list + 3u], memory_order_relaxed), q.cap[list]); }
inline void later_use(thread Later& q, uint mir, uint face, float3 w) {
    uint u = later_take(q, LATE_USE); if (u == 0xffffffffu || mir == 0xffffffffu) return;
    device LUse& l = q.use[u]; l.w = w; l.at = mir * 2u + face; l.next = q.last.y; l.who = q.k; q.last.y = u;
}
template <bool LATE> float3 lean_sample(uint2 gid, uint si, uint sh, thread uint& trail, thread float3* sunp, thread float4* mir, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, device const GLight* lights, texture2d<float> sky, texture2d<float> skyl,
                   texture2d_array<uint> vis, device const uint4* qs, device const uint* qi, thread Later& q);
// what four samples behind a pane have found. The sun behind it is kept apart, without its shadow; the shadow is taken from the 3 x 3 pixels, which look at different parts of the sun (l_sun)
void layer_store(uint pi, constant Frame& F, texture3d<float> lut, float3 sum, float3 su, float3 st, float3 lu, float3 lt, float3 lo, float3 hi, uint hash, bool even, device QPix* qp, device uint4* qs) {
    float3 dl = view_transform(F, lut, hi) - view_transform(F, lut, lo);
    QPix q; q.a = float4(sum, 0.0f); q.b = float4(view_transform(F, lut, sum + su + lu), 0.0f); su = min(su, 6e4f); lu = min(lu, 6e4f); st = min(st, su); lt = min(lt, lu);
    q.c[0] = half4(half3(su), half(lt.r)); q.c[1] = half4(half3(st), half(lt.g)); q.c[2] = half4(half3(lu), half(lt.b)); q.ids = 0xffffffffu; q.rays = 0u; q.sun = 0u;
    qp[pi] = q;
    uint r = uint(max3(dl.x, dl.y, dl.z) * 255.0f);
    qs[pi] = uint4(Q_VALID | Q_LAYER | (even && r * 16u <= F.pad3 ? Q_EVEN : 0u) | (qs[pi].x & Q_SKIP), hash, r, 4u);
}
// what lies behind a pane: four samples of the full path (--lean: the shadows apart)
kernel void quick_layers(uint i [[thread_position_in_grid]], SCENE_ARGS, device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device float4* accum [[buffer(24)]],
        device QPix* qp [[buffer(17)]], device uint4* qs [[buffer(18)]], device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]],
        constant QuickP& Q [[buffer(29)]]) {
    if (i >= args[15]) return;
    uint pi = ql[3u * F.width * F.height + i].x; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    uint si[4] = { Q.si[0], Q.si[1], Q.si[2], Q.si[3] };
    Four f; f.si = si; f.one = false;
    if (lean(F) & 4u) {
        uint ph = (gid.x & 1u) + 2u * (gid.y & 1u), tr; f.sum = 0.0f; f.lo = 1e9f; f.hi = -1e9f; f.even = true; uint n = 0u; float4 mir[7]; mir[0] = 0.0f; float3 su = 0.0f, st = 0.0f, lu = 0.0f, lt = 0.0f;
        for (uint k = 0; k < 4u; ++k) {
            uint j = (k * 2u + (k >> 1)) & 3u;       // 0 2 1 3
            float3 sp[4] = { float3(0.0f), float3(-1.0f), float3(0.0f), float3(0.0f) };
            // (a pane's weak mirror image is traced in the first and the third sample, the next one takes it over)
            if (!(k & 1u)) for (uint q = 1; q < 7u; ++q) mir[q].w = -1.0f;
            mir[0].w = float(k & 1u);
            Later none; float3 c = lean_sample<false>(gid, si[j], 4u * j + ph, tr, sp, mir, as, S, F, SP, lights, sky, skyl, vis, qs, nullptr, none);
            if (k == 0u) f.hash = tr; else if (f.hash != tr) f.even = false;
            su += sp[0]; st += sp[0] * max(sp[1], 0.0f);
            lu += sp[2]; lt += sp[3]; f.sum += c; c += sp[0] + sp[2]; f.lo = min(f.lo, c); f.hi = max(f.hi, c); n++;
        }
        layer_store(pi, F, lut, f.sum / float(n), su / float(n), st / float(n), lu / float(n), lt / float(n), f.lo, f.hi, f.hash, f.even, qp, qs);
        return;
    } else shade_full<4>(gid, as, S, F, SP, lights, out8, outf, accum, sky, skyl, lut, vis, &f);
    float3 a = view_transform(F, lut, f.lo), b = view_transform(F, lut, f.hi), dl = b - a;
    bool even = f.even && max3(dl.x, dl.y, dl.z) * 255.0f * 16.0f <= float(F.pad3);
    QPix q; q.a = float4(f.sum, 0.0f); q.b = float4(view_transform(F, lut, f.sum), 0.0f); q.ids = 0xffffffffu; q.rays = 0u; q.sun = 0u;
    qp[pi] = q;
    qs[pi] = uint4(Q_VALID | Q_LAYER | (even ? Q_EVEN : 0u), f.hash, uint(max3(dl.x, dl.y, dl.z) * 255.0f), 0u);      // (.z: read by lean_look alone)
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
    return a + float3(qp[pi].c[0].rgb) * (st / max(s, 1e-9f)) + float3(qp[pi].c[2].rgb) * (lt / max(l, 1e-9f));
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
kernel void quick_decide(uint2 gid [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]],
                         device const QPix* qp [[buffer(17)]], device uint4* qs [[buffer(18)]], device const uint* qi [[buffer(19)]], device atomic_uint* args [[buffer(27)]], device uint2* ql [[buffer(24)]], device uint4* qv [[buffer(29)]],
                         texture3d<float> lut [[texture(2)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    uint pi = gid.y * F.width + gid.x, n = F.width * F.height;
    uint4 s = qs[pi];
    qv[pi] = uint4(0x7fffu, 0u, 0u, 0u);
    if (TWEEN && (s.x & Q_SKIP)) return;
    uint list = 3u, bits = 0u;
    if ((s.x & (Q_VALID | Q_EVEN)) != (Q_VALID | Q_EVEN)) list = 0u;
    else if (s.x & Q_LAYER) {
        // the same things behind the pane in all pixels round it, their samples even too, and no step from one to the next
        for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
            uint k = uint(y) * F.width + uint(x);
            uint4 t = qs[k];
            if (!(t.x & Q_LAYER)) { if (!(t.x & Q_VALID)) list = 0u; continue; }       // (beside an edge)
            float3 dl = abs(qp[k].b.rgb - qp[pi].b.rgb);
            if (!(t.x & Q_EVEN) || t.y != s.y || max3(dl.x, dl.y, dl.z) * 255.0f * 16.0f > float(F.pad3)) list = 0u;
        }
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
        s.x = (s.x & 0xffu) | (edge ? 0x100u : 0u);
    }
    if (F.nrays == 1u) { out8[pi] = list == 3u ? uchar4(0, 90, 0, 255) : list == 2u ? uchar4(255, 220, 0, 255) : list == 1u ? uchar4(uchar(ctz(bits) * 8u), uchar(popcount(bits) * 16u), s.w ? 255 : 120, 255) : (s.x & Q_LAYER) ? uchar4(0, 220, 220, 255) : (s.x & Q_VALID) ? uchar4(255, 0, 255, 255) : uchar4(230, 40, 30, 255); return; }   // (--debug shade-map)
    if (list == 3u) {
        q_write(pi, ((s.x & Q_LAYER) ? l_sun(gid, F, qp, qs) : qp[pi].a.rgb) + q_lamps(qp[pi]) + (Q_SUN(s.x) == 1u ? qp[pi].b.rgb : float3(0.0f)), F, lut, out8, outf);
        return;
    }
    ql[list * n + q_append(args, list)] = uint2(pi | (list == 1u && (s.x & 0x100u) ? 0x80000000u : 0u), bits);
}

// the sun's visibility by the full path's own rays
// A penumbra wider than 5 x 5 pixels: the four rays of each, all 64 parts of the disc with the same weight
bool q_sun_wide(uint2 gid, constant Frame& F, device const QPix* qp, device const uint4* qs, thread float& T) {
    if (!(lean(F) & 8u) || gid.x < 2u || gid.y < 2u || gid.x + 2u >= F.width || gid.y + 2u >= F.height) return false;
    uint key = qs[gid.y * F.width + gid.x].x >> 16, lo = 4u, hi = 0u, sum = 0u;
    for (int y = -2; y <= 2; ++y) for (int x = -2; x <= 2; ++x) {
        uint k = uint(int(gid.y) + y) * F.width + uint(int(gid.x) + x); uint4 t = qs[k];
        uint c = (t.x & (Q_VALID | Q_LAYER | Q_DONE)) == Q_VALID && (t.x >> 16) == key ? qp[k].sun : 0u;
        if (c == 0u) return false;
        c--; lo = min(lo, c); hi = max(hi, c); sum += c * (abs(x) == 2 ? 1u : 2u) * (abs(y) == 2 ? 1u : 2u);
    }
    T = float(sum) / 256.0f;
    return hi - lo <= 2u;
}
float3 q_sun(uint2 gid, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, texture2d_array<uint> vis, device const QPix* qp, device const uint4* qs) {
    float wide; if (q_sun_wide(gid, F, qp, qs, wide)) return float3(wide);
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
        cc = q.a.rgb; cs = q.b.rgb;
    }
    float3 T = (e.x & 0x80000000u) ? q_sun(gid, as, S, F, SP, vis, qp, qs) : float3(sun == 1u ? 1.0f : 0.0f);
    if (F.nrays == 2u) { uint c = 0u; for (uint li = 0; li < F.nlights; ++li) if ((e.y >> li) & 1u) { float3 u; c += 16u - popcount(q_shared(gid, li, F, qv, qs, u)); } out8[pi] = uchar4(c * 2u, popcount(e.y) * 20u, (e.y & ~kept) ? 255 : 0, 255); return; }
    q_write(pi, cc + cs * T, F, lut, out8, outf);
}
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
