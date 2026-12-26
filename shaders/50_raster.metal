// What each pixel shows: the chip's rasterizer draws the scene once for each of the 16 samples and stores object and triangle, much cheaper than a camera ray (`vis_vs`, `vis_fs`). `vis_geom` turns such
// an entry back into a hit. First step of every picture. Above it `ref_probe`, a slow exact reference for the light cache, for tests only.

// ------------------------------------------------------------------------------------------- reference probe
// Brute-force reference for the cache (tests only): at the first hit of each listed pixel's centre ray, the
// irradiance from 4096 cosine-weighted paths of up to `nrays` diffuse bounces (sun and lights by next-event
// estimation, sky at misses), against the cache's value at the same hit. out[i] = (E_ref, -), out[n+i] = (E_cache, t).
inline uint pcg(thread uint& s) { s = s * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
inline float rnd(thread uint& s) { return float(pcg(s) >> 8) * (1.0f / 16777216.0f); }

#if ZN_PART != 2
kernel void ref_probe(uint gid [[thread_position_in_grid]], SCENE_ARGS, device float4* outf [[buffer(16)]], device const uint2* pix [[buffer(17)]], device const uint4* pts [[buffer(18)]]) {
    uint n = F.npoints;     // number of probe pixels
    uint pi = gid / 64u, lane = gid % 64u;
    if (pi >= n) return;
    Scn S = { pos, nrm, uv, idx, tmat, mesh, inst, imat, mat, tex, ctri, cache, &F, tbase, gobj, lights, dfg, nullptr, adat, atab, par, F.acols };
    SampleP sp = SP[0];
    float2 px = float2(pix[pi]) + 0.5f;
    float sx = px.x / float(F.width) - 0.5f, sy = 0.5f - px.y / float(F.height);
    float3 d = normalize(sp.cam_fwd.xyz + sx * sp.cam_x.xyz + sy * sp.cam_y.xyz);
    Hit h = trace_closest(as, S, sp.cam_pos.xyz, d, F.clip_start, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.5f);
    if (!h.ok) { if (lane == 0) { outf[pi] = float4(-1.0f); outf[n + pi] = float4(-1.0f); } return; }
    Surf s0 = surface(S, h, d, h.t, Look{ h.t * F.pixel_angle, float4(sp.cam_pos.xyz, 1.0f) });
    h = lit_face(as, S, h, d);
    if (lane == 0) outf[n + pi] = float4(cache_at(S, h.inst, h.prim, h.bary, h.front), h.t);
    if (lane == 0) {     // The cell's three points: light, 0/1 buried or not (+ 2: turned over), and their weights
        Corners q = cache_corners(S, h.inst, h.prim, h.bary, h.front);
        for (int c = 0; c < 3; ++c) outf[66 * n + pi * 4u + uint(c)] = float4(cache[q.k[c]]);
        outf[66 * n + pi * 4u + 3u] = float4(q.w[0], q.w[1], q.w[2], 0.0f);
        // ... their places, and the share of the view that is closed within the length their burial is judged by
        for (int c = 0; c < 3; ++c) {
            uint4 pt = pts[q.k[c]]; float3 P, N, Ng; float sp1;
            cache_point(inst[PT_INST(pt.x)], mesh[inst[PT_INST(pt.x)].mesh], pt, pos, nrm, idx, 0.25f, P, N, Ng, sp1);
            if (fmod(float(cache[q.k[c]].w), 4.0f) >= 2.0f) { N = -N; Ng = -Ng; }
            outf[70 * n + pi * 6u + uint(c)] = float4(P, sp1);
            float3 op = P + Ng * (2e-4f + 4e-6f * length(P));
            outf[70 * n + pi * 6u + 3u + uint(c)] = float4(enclosure(as, op, N, Ng, bury_len(sp1, 0.25f, pt.w > 0xffu)), enclosure(as, op, N, Ng, 0.02f), place_off(pt.w));
        }
    }
    float3 t0 = abs(s0.N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), s0.N)) : float3(1, 0, 0);
    float3 b0 = cross(s0.N, t0);
    uint seed = (pi * 9781u + lane * 6271u + 17u) * 0x9e3779b9u;
    float3 acc = float3(0.0f);
    const uint NP = 64;    // paths per lane: 64 lanes x 64 = 4096
    for (uint k = 0; k < NP; ++k) {
        float u1 = rnd(seed), u2 = rnd(seed);
        float3 dd = normalize(t0 * (sqrt(u1) * cos(2.0f * PI * u2)) + b0 * (sqrt(u1) * sin(2.0f * PI * u2)) + s0.N * sqrt(1.0f - u1));
        if (dot(dd, s0.Ng) <= 0.0f) continue;
        float3 o = s0.P + s0.Ng * (1e-4f + 2e-6f * length(s0.P));
        float3 thr = float3(1.0f), Lp = float3(0.0f);
        for (uint bnc = 0; bnc < max(F.nrays, 1u); ++bnc) {
            Hit hh = trace_closest(as, S, o, dd, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f);
            if (!hh.ok) { Lp += thr * sky_light(S, skyl, dd); break; }
            Surf s = surface(S, hh, dd, hh.t + 1000.0f, Look{ 0.0f, float4(0.0f) });
            if (s.transmission > 0.5f) { o = s.P - s.Ng * (1e-4f + 2e-6f * length(s.P)); thr *= s.transmission * s.base; continue; }
            float3 alb = s.bsdf * bounce_albedo(S, s, dd);
            Lp += thr * s.emission;
            float eps = 1e-4f + 2e-6f * length(s.P);
            float3 E = float3(0.0f);
            if (fl(F) & F_SUN) {
                float NoL = dot(s.N, F.sun_dir.xyz);
                if (NoL > 0.0f && dot(s.Ng, F.sun_dir.xyz) > 0.0f)
                    E += F.sun_irr.rgb * NoL * transmittance(as, S, s.P + s.Ng * eps, F.sun_dir.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
            }
            for (uint li = 0; li < F.nlights; ++li) { float3 Ld; float so; E += light_irr(as, S, lights[li], s.P, s.N, s.Ng, eps, float2(rnd(seed), rnd(seed)), Ld, so); }
            Lp += thr * alb / PI * E;
            thr *= alb;
            if (max3(thr.x, thr.y, thr.z) < 1e-3f) break;
            float3 tt = abs(s.N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), s.N)) : float3(1, 0, 0);
            float3 bb = cross(s.N, tt);
            float v1 = rnd(seed), v2 = rnd(seed);
            dd = normalize(tt * (sqrt(v1) * cos(2.0f * PI * v2)) + bb * (sqrt(v1) * sin(2.0f * PI * v2)) + s.N * sqrt(1.0f - v1));
            if (dot(dd, s.Ng) <= 0.0f) break;
            o = s.P + s.Ng * eps;
        }
        acc += Lp;
    }
    // reduce over the 64 lanes through device memory (one probe pixel per 64 threads)
    outf[2 * n + gid] = float4(acc, 0.0f);
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0) {
        float3 sum = float3(0.0f);
        for (uint l = 0; l < 64u; ++l) sum += outf[2 * n + pi * 64u + l].rgb;
        float3 Ed = float3(0.0f);
        for (uint li = 0; li < F.nlights; ++li) if (lights[li].p.z > 0.5f) Ed += polygon_irradiance(s0.P, s0.N, lights[li]);
        outf[pi] = float4(sum * (PI / float(64u * NP)) + Ed, 0.0f);
    }
}

#endif
// ------------------------------------------------------------------------------------- rasterized visibility
// One raster pass per sample writes (object, triangle) of the closest covering surface at the pixel centre,
// with the sample's camera, shutter time and sub-pixel jitter (the geometry is moved by -jitter, so the raster's
// pixel centre sees what the ray at centre + jitter sees). Reversed-Z float depth, compare greater.
struct VisV { float4 pos [[position]]; uint k [[flat]]; };

vertex VisV vis_vs(uint vid [[vertex_id]], uint iid [[instance_id]],
                   device const packed_float3* pos [[buffer(1)]], device const GInst* inst [[buffer(7)]],
                   constant Frame& F [[buffer(13)]], constant SampleP& sp [[buffer(14)]]) {
    GInst I = inst[iid];
    float3 v = xf_point(I, float3(pos[vid])) - sp.cam_pos.xyz;
    float ew = length(sp.cam_x.xyz), eh = length(sp.cam_y.xyz);
    float3 cxu = sp.cam_x.xyz / ew, cyu = sp.cam_y.xyz / eh;
    float c = dot(v, sp.cam_z.xyz);
    float sxo = dot(sp.cam_fwd.xyz, cxu), syo = dot(sp.cam_fwd.xyz, cyu);
    VisV o;
    o.pos = float4(2.0f * (dot(v, cxu) - sxo * c) / ew - 2.0f * sp.jit.x * c / float(F.width),
                   2.0f * (dot(v, cyu) - syo * c) / eh + 2.0f * sp.jit.y * c / float(F.height),
                   F.clip_start, c);
    o.k = iid;
    return o;
}

// For objects without alpha or culling. A fragment function that may discard keeps the chip from dropping hidden pixels before they are shaded
fragment uint2 vis_fs_solid(VisV in [[stage_in]], uint prim [[primitive_id]]) { return uint2(in.k, prim); }

fragment uint2 vis_fs(VisV in [[stage_in]], uint prim [[primitive_id]], bool ff [[front_facing]], float3 bc [[barycentric_coord]],
                      device const float2* uv [[buffer(3)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                      device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* imat [[buffer(8)]],
                      device const GMat* mat [[buffer(9)]], device const TexArg* tex [[buffer(10)]]) {
    GInst I = inst[in.k];
    if (I.mat_count & 0x80000000u) {
        GMesh M = mesh[I.mesh];
        uint slot = tmat[M.tri_off + prim] & 0xfffu;
        GMat m = mat[imat[I.mat_off + min(slot, (I.mat_count & 0x1fffffffu) - 1)]];
        if ((m.flags & MF_CULL) && !ff) discard_fragment();
        if (m.flags & MF_ALPHA) {
            float a = m.alpha;
            if (m.tex_alpha >= 0) {
                uint ib = M.idx_off + prim * 3;
                float2 t = bc.x * uv[M.vtx_off + idx[ib]] + bc.y * uv[M.vtx_off + idx[ib + 1]] + bc.z * uv[M.vtx_off + idx[ib + 2]];
                float4 tv = tex[m.tex_alpha].t.sample(smp, float2(t.x, 1.0f - t.y), level(0.0f));
                a *= (m.flags & MF_ALPHA_FROM_A) ? tv.a : tv.r;
            }
            // (a graph's alpha is 1 here: its transparency is evaluated at the hit, in the kernel)
            if (m.alpha_mode == 1 ? a < 0.5f : a <= 0.0f) discard_fragment();
        }
    }
    return uint2(in.k, prim);
}

// the hit of the camera ray (o, d) on the rasterized triangle (object k, triangle prim): exact ray-plane distance,
// barycentrics clamped into the triangle (the raster and the ray may disagree by rounding at an edge)
Hit vis_geom(thread const Scn& S, uint2 id, float3 o, float3 d, thread float3& Ng) {
    Hit h; h.ok = false; h.t = INFINITY; h.cov = 0.0f;
    if (id.x == 0xffffffffu) return h;
    GInst I = S.inst[id.x]; GMesh M = S.mesh[I.mesh];
    uint ib = M.idx_off + id.y * 3;
    float3 p0 = xf_point(I, float3(S.pos[M.vtx_off + S.idx[ib]])), p1 = xf_point(I, float3(S.pos[M.vtx_off + S.idx[ib + 1]])), p2 = xf_point(I, float3(S.pos[M.vtx_off + S.idx[ib + 2]]));
    float3 e1 = p1 - p0, e2 = p2 - p0;
    float3 pv = cross(d, e2);
    float det = dot(e1, pv);
    if (abs(det) < 1e-20f) return h;
    float inv = 1.0f / det;
    float3 tv = o - p0;
    float b1 = dot(tv, pv) * inv;
    float3 qv = cross(tv, e1);
    float b2 = dot(d, qv) * inv;
    float t = dot(e2, qv) * inv;
    b1 = clamp(b1, 0.0f, 1.0f); b2 = clamp(b2, 0.0f, 1.0f);
    float sb = b1 + b2;
    if (sb > 1.0f) { b1 /= sb; b2 /= sb; }
    h.ok = t > 0.0f; h.t = t; h.inst = id.x; h.prim = id.y; h.bary = float2(b1, b2);
    float3 ng = cross(e1, e2);
    h.front = dot(d, ng) < 0.0f;
    Ng = normalize(h.front ? ng : -ng);
    return h;
}
Hit vis_hit(thread const Scn& S, uint2 id, float3 o, float3 d) {
    float3 Ng;
    Hit h = vis_geom(S, id, o, d, Ng);
    if (id.x != 0xffffffffu && h.t != INFINITY) h.cov = coverage(S, h, d, false);
    return h;
}
