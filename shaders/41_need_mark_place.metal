// Before light is computed: which points are worth it. `cache_mark` sends rays from the shot's cameras and marks the points a picture will read, `cache_need` those that they read in turn,
// `cache_reach` the ones close behind. `cache_place` moves points out of walls and other solids. In: the points. Out: marks and shifts, a number a point.

#if ZN_PART != 1
kernel void cache_reach(uint gid [[thread_position_in_grid]],
                       instance_acceleration_structure as [[buffer(0)]],
                       device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                       device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint2* ctri [[buffer(11)]],
                       constant Frame& F [[buffer(13)]], device const uint4* pts [[buffer(17)]], device uchar* seen [[buffer(18)]], constant uint2& range [[buffer(19)]],
                       device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]], device const uint* sel [[buffer(27)]]) {
    gid += range.x;
    if (gid >= range.y) return;
    gid = sel[gid];
    Scn S = { pos, nrm, nullptr, idx, tmat, mesh, inst, nullptr, nullptr, nullptr, ctri, nullptr, &F, tbase, gobj, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u };     // (tmat: tie.rs's marks)
    uint4 pt = pts[gid];
    GInst I = inst[PT_INST(pt.x)]; GMesh M = mesh[I.mesh];
    float3 P, N, Ng; float spacing;
    cache_point(I, M, pt, pos, nrm, idx, 0.25f, P, N, Ng, spacing);
    if (!all(isfinite(N))) return;
    if (!all(isfinite(Ng))) Ng = N;
    float eps = skin_lift(as, S, PT_INST(pt.x), pt, P, Ng, 2e-4f + 4e-6f * length(P));
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(false);
    for (int side = 0; side < 2; ++side) {      // (which side a point looks to is known only after pass 0)
        float3 n = side ? -N : N, ng = side ? -Ng : Ng, o = P + ng * eps;
        if (side && M.cache_two_sided) break;
        float3 t = abs(n.z) < 0.999f ? normalize(cross(float3(0, 0, 1), n)) : float3(1, 0, 0), b = cross(n, t);
        CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, ng, eps, spacing);
        for (uint k = (gid + F.sample0) % F.split; k < F.nrays; k += F.split) {      // (others for each point and stage)
            float3 d = cache_dir(k, F.nrays, t, b, n);
            if (dot(d, ng) <= 0.0f) continue;
            if (cs.on) o = cell_spot(as, cs, k) + ng * eps;
            Hit h;      // (with the tiebreak: which of two faces in one plane is met must not differ between processes)
            if (!closest(it, as, S, o, d, 0.0f, F.near_max, M_IND_OPAQUE | M_IND_TRANSP, h)) continue;
            Corners q = cache_corners(S, h.inst, h.prim, h.bary, h.front);
            for (int c = 0; c < 3; ++c) if (!seen[q.k[c]]) seen[q.k[c]] = 2;
        }
    }
}
// Which points the rays of pass F.pass from the listed points look up (the very rays of cache_pass): need = at least F.pass, i.e. their light
// is needed up to the pass before. What a copy takes its light from is needed too. render.rs goes from the last pass to the first; a point that
// ends with need 0 is looked up by nothing a camera sees, and no local update computes it. F.pass 0 comes before all that: the points that stand in the open
// before a camera though none of `cache_mark`'s rays met their cells (an edge thinner than its pixels).
kernel void cache_need(uint gid [[thread_position_in_grid]],
                       instance_acceleration_structure as [[buffer(0)]],
                       device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                       device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint2* ctri [[buffer(11)]],
                       constant Frame& F [[buffer(13)]], device const uint4* pts [[buffer(17)]], device uchar* need [[buffer(18)]], constant uint2& range [[buffer(19)]],
                       device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]], device const uint* sel [[buffer(27)]], device const half4* key0 [[buffer(12)]], device const PlaceCam* cams [[buffer(22)]]) {
    gid += range.x;
    if (gid >= range.y) return;
    gid = sel[gid];
    uint4 pt = pts[gid];
    if (pt.x == 0xffffffffu) return;
    if (F.pass == 0u) {     // is the point itself, or a place up to its block's size away, in the open before one of F.nrays cameras?
        GInst I = inst[PT_INST(pt.x)];
        float3 P, N, Ng; float spacing;
        cache_point(I, mesh[I.mesh], pt, pos, nrm, idx, 0.25f, P, N, Ng, spacing);
        if (!all(isfinite(P)) || !all(isfinite(N))) return;
        float m = max(4.0f * spacing, F.near_max);
        Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(true);
        for (uint c = 0; c < F.nrays; ++c) {
            PlaceCam C = cams[c * F.split];
            float3 v = P - C.eye.xyz; float d = length(v);
            if (d < 1e-3f || !cam_shows(C, v, m) || (mesh[I.mesh].cache_two_sided && dot(v, Ng) > 0.1f * d)) continue;
            if (it.intersect(ray(C.eye.xyz, v / d, F.clip_start, d - min(m, 0.5f * d)), as, M_CAM_OPAQUE).type == intersection_type::none) { need[gid] = 1; return; }
        }
        return;
    }
    bool seen = pt.x & PT_SEEN;
    if (!seen && F.pass == F.last) return;
    Scn S = { pos, nrm, nullptr, idx, tmat, mesh, inst, nullptr, nullptr, nullptr, ctri, nullptr, &F, tbase, gobj, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u };
    GInst I = inst[PT_INST(pt.x)]; GMesh M = mesh[I.mesh];
    float3 P, N, Ng; float spacing;
    cache_point(I, M, pt, pos, nrm, idx, 0.25f, P, N, Ng, spacing);
    if (!all(isfinite(N))) return;
    if (!all(isfinite(Ng))) Ng = N;
    float eps = skin_lift(as, S, PT_INST(pt.x), pt, P, Ng, 2e-4f + 4e-6f * length(P));
    uint K = cache_nrays(F.nrays, F.pass, pt, F);
    float w = key0[gid].w;
    if (!seen && (pt.x & PT_COPY) && (fmod(float(key0[copy_of(gid, pt)].w), 2.0f) > 0.5f || fmod(w, 2.0f) < 0.5f)) return;      // (it copies: no rays of its own)
    if (fmod(w, 2.0f) < 0.5f && seen) K = max(K / 2u, 8u);
    if (w >= 2.0f) { N = -N; Ng = -Ng; }
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0), b = cross(N, t), o = P + Ng * eps;
    cache_turn(gid, pt, F, t, b);
    CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, Ng, eps, spacing);
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(false);
    uchar L = uchar(F.pass);
    #define NEED(h) { Corners q = cache_corners(S, (h).inst, (h).prim, (h).bary, (h).front); for (int c = 0; c < 3; ++c) { uint a = q.k[c]; if (need[a] < L) need[a] = L; \
        uint4 pa = pts[a]; if ((pa.x & PT_COPY) && pa.x != 0xffffffffu) { a = copy_of(a, pa); if (need[a] < L) need[a] = L; } } }
    // (every F.split-th ray of a seen point, others for each point and each stage, F.sample0: its neighbours' rays meet the same cells. The few rays of an
    // unseen one: every fourth)
    uint step = seen ? F.split : min(F.split, 4u);
    for (uint k = (gid + F.sample0 * 5u) % step; k < K; k += step) {
        float3 d = cache_dir(k, K, t, b, N);
        if (dot(d, Ng) <= 0.0f) continue;
        if (cs.on) o = cell_spot(as, cs, k) + Ng * eps;
        Hit h; float end = INFINITY, from = 0.0f;
        if (closest(it, as, S, o, d, 0.0f, INFINITY, M_IND_OPAQUE, h)) { end = h.t; NEED(h) }
        for (int g = 0; g < 8 && closest(it, as, S, o, d, from, end, M_IND_TRANSP, h); ++g) { NEED(h) from = h.t * 1.00002f + 1e-5f; }
    }
    #undef NEED
}
struct MarkP { uint w, h, ncams, pad; };
kernel void cache_mark(uint gid [[thread_position_in_grid]],
                       instance_acceleration_structure as [[buffer(0)]],
                       device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]],
                       device const float2* uv [[buffer(3)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                       device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* imat [[buffer(8)]],
                       device const GMat* mat [[buffer(9)]], device const TexArg* tex [[buffer(10)]], device const uint2* ctri [[buffer(11)]],
                       constant Frame& F [[buffer(13)]], constant MarkP& M [[buffer(14)]], device uchar* seen [[buffer(18)]], constant uint2& range [[buffer(19)]],
                       device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],
                       device const float2* dfg [[buffer(28)]], device const PlaceCam* cams [[buffer(17)]],
                       device const float* adat [[buffer(23)]], device const uint2* atab [[buffer(25)]], constant float4* par [[buffer(30)]]) {
    gid += range.x;
    if (gid >= range.y) return;
    Scn S = { pos, nrm, uv, idx, tmat, mesh, inst, imat, mat, tex, ctri, nullptr, &F, tbase, gobj, nullptr, dfg, nullptr, adat, atab, par, F.acols };
    uint c = gid / (M.w * M.h), p = gid - c * (M.w * M.h);
    PlaceCam C = cams[c];
    float2 j = fract(float2(0.5f) + float2(0.7548776662f, 0.5698402910f) * float(c));      // another place in the pixel for each camera
    float2 q = (float2(p % M.w, p / M.w) + j) / float2(M.w, M.h) * 2.0f - 1.0f;
    float3 o = C.eye.xyz, d = cam_ray(C, q, 1.01f);
    float tmin = F.clip_start; float T = 1.0f;
    // (seen + npoints: ... in cells over SMALL_PX wide, `far` metres of ray away; px = pixels per radian of the picture)
    float px = C.eye.w;
    #define MARK(met, dir, far) { Hit hm = lit_face(as, S, met, dir); Corners k = cache_corners(S, hm.inst, hm.prim, hm.bary, hm.front); for (int c = 0; c < 3; ++c) seen[k.k[c]] = 1; \
        GInst I = inst[hm.inst]; GMesh m = mesh[I.mesh]; uint ib = m.idx_off + hm.prim * 3; float3 v0 = pos[m.vtx_off + idx[ib]]; \
        float3 cr = cross(xf_dir(I, float3(pos[m.vtx_off + idx[ib + 1]]) - v0), xf_dir(I, float3(pos[m.vtx_off + idx[ib + 2]]) - v0)); \
        float cell = sqrt(length(cr)) / (m.cache_vertex_mode ? 1.0f : float(ctri[m.tri_off + hm.prim].y & 0xffffu)); \
        if (cell * px > SMALL_PX * (far)) for (int c = 0; c < 3; ++c) seen[F.npoints + k.k[c]] = 1; }
    // (seen + 2 npoints, F.split = 1: ... and also what only a faint or a rough mirror image shows. Such points keep their few rays, but none may be left out)
    #define USED(met, dir) { Hit hm = lit_face(as, S, met, dir); Corners k = cache_corners(S, hm.inst, hm.prim, hm.bary, hm.front); for (int c = 0; c < 3; ++c) seen[2u * F.npoints + k.k[c]] = 1; }
    float2 u = fract(float2(0.5f) + float2(0.7548776662f, 0.5698402910f) * float(gid & 0xffffu));
    for (int depth = 0; depth < 12; ++depth) {
        Hit h = trace_closest(as, S, o, d, tmin, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.0f);
        if (!h.ok) break;
        Surf s = surface(S, h, d, h.t, Look{ h.t * F.pixel_angle, float4(0.0f) });
        float3 behind = s.graph ? s.behind : float3(1.0f - h.cov);
        if (s.lobe != LOBE_GLOSSY) MARK(h, d, h.t)
        USED(h, d)
        float3 Nm = shine_normal(s.N, s.Ng, d);
        float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0 * 2.0f * s.spec;
        float3 Es = spec_albedo(mix(float3(f0), s.base, s.metallic), env_brdf(S, max(-dot(Nm, d), 1e-4f), s.rough));
        if (s.lobe == LOBE_GLOSSY) Es = s.base;
        float wr = T * s.bsdf * max3(Es.x, Es.y, Es.z);
        bool image = s.rough < F.spec_rough_trace && s.lobe != LOBE_DIFFUSE && wr > 0.003f, strong = (image && wr > 0.03f) || s.transmission > 0.0f;
#ifdef ZN_BEND
        Bent bt; if (s.bend) bt = bend_at(s, h.front, d, u, false, uint2(p % M.w, p / M.w));
#endif
        // (the plain mirror direction, and one of those the picture's rays take on a rough surface)
        for (int way = strong ? 0 : 1; way < (image && F.split ? 2 : 1); ++way) {
            float ar = max(s.rough * s.rough, 1e-4f), th = way ? atan(ar * sqrt(u.x / max(1.0f - u.x, 1e-6f))) : 0.0f, ph = 2.0f * PI * u.y;
            float3 R = reflect(d, way ? tangent_dir(Nm, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))) : Nm); if (dot(R, s.Ng) <= 0.0f) R = reflect(d, way ? Nm : s.Ng);
            float t0 = 0.0f; float3 ro = s.P + s.Ng * (1e-4f + 2e-6f * length(s.P));
#ifdef ZN_BEND
            if (s.bend && !way) R = bt.R;
#endif
            for (int g = 0; g < 8; ++g) {      // (as many panes as a mirror ray of the picture passes)
                Hit r = trace_closest(as, S, ro, R, t0, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f);
                if (!r.ok) break;
                Surf rs = surface(S, r, R, r.t, Look{ r.t * F.pixel_angle, float4(0.0f) });
                if (rs.transmission <= 0.5f) USED(r, R)
                if (rs.lobe != LOBE_GLOSSY && rs.transmission <= 0.5f) { if (way == 0) MARK(r, R, h.t + r.t) break; }
#ifdef ZN_BEND
                if (rs.bend) {
                    Bent b = bend_at(rs, r.front, R, u, false, uint2(0u)); bool up = max3(b.r.x, b.r.y, b.r.z) > max3(b.t.x, b.t.y, b.t.z); float e = 1e-4f + 2e-6f * length(rs.P);
                    R = up ? b.R : b.D; ro = up ? rs.P + rs.Ng * e : rs.P - rs.Ng * e; t0 = 0.0f; continue;
                }
#endif
                t0 = r.t * 1.00002f + 1e-5f;
            }
        }
#ifdef ZN_BEND
        if (s.bend) {
            float e = 1e-4f + 2e-6f * length(s.P); bool up = max3(bt.t.x, bt.t.y, bt.t.z) <= 0.0f;
            d = up ? bt.R : bt.D; o = up ? s.P + s.Ng * e : s.P - s.Ng * e; tmin = 0.0f;
            continue;
        }
#endif
        T *= max3(behind.x, behind.y, behind.z) + s.transmission;
        if (!(T > 3e-3f)) break;
        tmin = h.t * 1.00002f + 1e-5f;
    }
    #undef MARK
    #undef USED
}
// does what a picture shows have light points of its own? A ray through every step-th pixel, with the very camera the picture is drawn with (not with the list of the shot's cameras,
// from which `cache_mark` chose the points: a fault there would hide itself). Out: the three points of the cell it meets and their weights, 10 bits each; render.rs knows what was computed for them.
// 0xffffffff: it meets nothing, or something first that may let the view through (glass, leaves). No material is asked: with the scene's materials in it this kernel took a second and more to compile.
kernel void cache_unlit(uint2 gid [[thread_position_in_grid]],
                        instance_acceleration_structure as [[buffer(0)]],
                        device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                        device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint2* ctri [[buffer(11)]],
                        constant SampleP& sp [[buffer(12)]], constant Frame& F [[buffer(13)]], constant uint2& M [[buffer(14)]], device uint4* out [[buffer(18)]],
                        device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]]) {
    Scn S = { pos, nrm, nullptr, idx, tmat, mesh, inst, nullptr, nullptr, nullptr, ctri, nullptr, &F, tbase, gobj, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u };
    device uint4& to = out[gid.y * M.x + gid.x]; to = uint4(0xffffffffu);
    float2 px = float2(gid * M.y) + 0.5f * float(M.y);
    float3 o = sp.cam_pos.xyz, d = normalize(sp.cam_fwd.xyz + (px.x / float(F.width) - 0.5f) * sp.cam_x.xyz + (0.5f - px.y / float(F.height)) * sp.cam_y.xyz);
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(false);
    Hit h, g;
    if (!closest(it, as, S, o, d, F.clip_start, INFINITY, M_CAM_OPAQUE, h) || closest(it, as, S, o, d, F.clip_start, h.t, M_CAM_TRANSP, g)) return;
    h = lit_face(as, S, h, d);
    Corners q = cache_corners(S, h.inst, h.prim, h.bary, h.front);
    uint3 w = uint3(float3(q.w[0], q.w[1], q.w[2]) * 1000.0f + 0.5f);
    to = uint4(q.k[0], q.k[1], q.k[2], w.x | w.y << 10 | w.z << 20);
}
// where a grid point stands. The grid of a big face runs on into what stands on it (the ceiling's edge lies 15 mm
// behind the wall's plaster, on the bricks), and such a point saw the dark or bright inside of the wall and
// spread it over the visible cell beside it. So: from every point, short rays along the face to its neighbours in the grid.
// A solid that is left and was not entered holds the point; it moves to where the ray comes out (at most one cell, in up
// to three steps for a corner of three walls). Solids are the closed shells (ctri.y bit 31; bit 30 = wound inside out);
// joints under 5 mm count as part of them. Of an open mesh (the yard with its pit) only a face met from behind within 2 cm counts.
// The shift goes into the point's record, so every pass and cache_touch
// see the same place. A vertex point does the same along its largest flat triangle (a lawn whose edge touches the step of the yard).
kernel void cache_place(uint gid [[thread_position_in_grid]],
                        instance_acceleration_structure as [[buffer(0)]],
                        device const packed_float3* pos [[buffer(1)]], device const uint* idx [[buffer(4)]],
                        device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint2* ctri [[buffer(11)]],
                        device uint4* pts [[buffer(17)]], constant uint2& range [[buffer(19)]],
                        device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],
                        constant PlaceCam* cams [[buffer(12)]], constant uint& ncams [[buffer(14)]]) {
    gid += range.x;
    if (gid >= range.y) return;
    uint4 pt = pts[gid];
    if (pt.x == 0xffffffffu) return;
    // A cell that covers many pixels of the shot gets more rays (CLOSE_RAYS): on a plain wall seen from two metres the few
    // directions, the same for every point, draw soft blotches of 1 to 2 levels. Seen from one of up to 16 of the shot's cameras.
    // Not on what changes in the shot (bit 31 from the start): its light is computed again and again.
    bool still = !(pt.z & 0x80000000u);
    pt.z &= 0x7fffffffu;
    if (still && cell_close(as, inst[PT_INST(pt.x)], mesh[inst[PT_INST(pt.x)].mesh], pt, pos, idx, cams, ncams)) pt.z |= 0x80000000u;
    pts[gid].z = pt.z;
    GInst I = inst[PT_INST(pt.x)]; GMesh M = mesh[I.mesh];
    int r = int(pt.w & 0xffu), i = int(pt.z & 0xffffu), j = int((pt.z >> 16) & 0x3fffu);
    float3 p0, A, B;
    if (r > 0) {
        uint ib = M.idx_off + pt.y * 3;
        p0 = xf_point(I, float3(pos[M.vtx_off + idx[ib]]));
        A = (xf_point(I, float3(pos[M.vtx_off + idx[ib + 1]])) - p0) / float(r);
        B = (xf_point(I, float3(pos[M.vtx_off + idx[ib + 2]])) - p0) / float(r);
    } else {
        // a vertex: along its largest flat triangle, whose two edges are the cell
        if (!vertex_cell(I, M, pt, pos, idx, A, B)) return;
        p0 = xf_point(I, float3(pos[M.vtx_off + pt.y]));
        i = 0; j = 0;
    }
    float3 Ng = normalize(cross(A, B));
    if (!all(isfinite(Ng))) return;
    if (pt.z & 0x40000000u) Ng = -Ng;
    const int2 DIR[6] = { int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1), int2(1, -1), int2(-1, 1) };
    const float TOL = 1e-3f, GAP = 5e-3f, NEAR = 2e-2f;
    float2 at = float2(0.0f);
    intersection_params ip;
    ip.assume_geometry_type(geometry_type::triangle);
    ip.force_opacity(forced_opacity::non_opaque);
    for (int step = 0; step < 3; ++step) {
        float3 P = p0 + A * (float(i) + at.x) + B * (float(j) + at.y);
        float3 o = P + Ng * (5e-4f + 4e-6f * length(P));
        float best = 1e20f; float2 to = float2(0.0f);
        for (int k = 0; k < 6; ++k) {
            int2 n = int2(i, j) + DIR[k];
            if (n.x < 0 || n.y < 0 || n.x + n.y > max(r, 1)) continue;
            float3 v = A * float(DIR[k].x) + B * float(DIR[k].y);
            float L = length(v);
            if (!(L > 2.0f * TOL)) continue;
            // every solid's surface along the way: (distance, +1 out / -1 in); on a tie "in" comes first
            // A way in within GAP is a joint only if a solid's way out comes before it (looked for from GAP behind the point); then a
            // way out before the joint's far side leads nowhere. Before, the parquet 1 mm under a point just lifted out of it counted as
            // a joint too: the point went down again, out below the plank, in the dark (a comb at a pillar's foot), and
            // the crack between two planks was taken for the open.
            float T[16]; float S[16]; int nh = 0; float out0 = 1e20f, in0 = 1e20f, in1 = -1e20f;
            intersection_query<triangle_data, instancing> q;
            q.reset(ray(o - v / L * GAP, v / L, 0.0f, L + GAP), as, M_IND_OPAQUE, ip);
            while (q.next()) {
                uint gi = gobj[tbase[q.get_candidate_instance_id()] + q.get_candidate_geometry_id()];
                uint f = ctri[mesh[inst[gi].mesh].tri_off + q.get_candidate_primitive_id()].y;
                bool open = !(f & 0x80000000u);
                bool in = q.is_candidate_triangle_front_facing() != ((f & 0x40000000u) != 0u);
                float t = q.get_candidate_triangle_distance() - GAP;
                if (!open && !in) out0 = min(out0, t);
                if (t < -TOL) continue;
                if (open && (in || t > NEAR)) continue;
                if (in) { if (t <= GAP) { if (t > 1e-4f) { in0 = min(in0, t); in1 = max(in1, t); } continue; } t -= GAP; }
                float s = in ? -1.0f : 1.0f;
                if (nh == 16) { if (t >= T[15]) continue; --nh; }
                int a = nh++;
                while (a > 0 && (T[a - 1] > t || (T[a - 1] == t && S[a - 1] > s))) { T[a] = T[a - 1]; S[a] = S[a - 1]; --a; }
                T[a] = t; S[a] = s;
            }
            bool joint = out0 <= in0;
            float c = in0 < 1e19f && !joint ? -1.0f : 0.0f, m = 0.0f, out = -1.0f;
            for (int h = 0; h < nh; ++h) { c += S[h]; if (c > m) { m = c; out = T[h]; } }
            if (m <= 0.0f || (joint && in1 >= out)) continue;
            float d = max(out, 0.0f) + max(TOL, L * PLACE_STEP * 2.0f);
            if (d <= L && d < best) { best = d; to = float2(DIR[k]) * (d / L); }
        }
        if (best > 1e19f) break;
        at += to;
    }
    if (all(at == 0.0f)) return;
    int2 qz = clamp(int2(round(at / PLACE_STEP)), int2(-2047), int2(2047));
    if (all(qz == 0)) return;
    pts[gid].w = uint(r) | ((uint(qz.x) & 0xfffu) << 8) | ((uint(qz.y) & 0xfffu) << 20);
}
#endif
