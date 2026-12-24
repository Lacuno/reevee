// ------------------------------------------------------------------------------------------------- the cache
// One thread per cache point. Pass 0: sky light with visibility, and the point's validity (32 short probe rays: a
// point whose near surroundings are mostly closed, under a lap or inside another solid, is "buried", w = 0).
// Pass n >= 1: sky + one more diffuse bounce (at the bounce hit: the sun, the lights, emission and pass 0's sky light).
// Directions: one fixed Hammersley set, cosine-weighted, the same for every point, so the result is a pure function
// of the stage. Contributions of animated materials and lights go to linear slots (cslot), combined per frame.
inline float3 cache_dir(uint k, uint K, float3 t, float3 b, float3 N) {
    float u1 = (float(k) + 0.5f) / float(K), u2 = fract(radical_inverse(k) + 0.5f / float(K));
    float rr = sqrt(u1), ph = 2.0f * PI * u2;
    return normalize(t * (rr * cos(ph)) + b * (rr * sin(ph)) + N * sqrt(max(0.0f, 1.0f - u1)));
}

// share of 32 cosine-weighted probe rays (opaque any-hit, length len) that hit something
inline float enclosure(instance_acceleration_structure as, float3 o, float3 N, float3 Ng, float len) {
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
    float3 b = cross(N, t);
    Isect it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    it.accept_any_intersection(true);
    uint hit = 0, np = 0;
    for (uint k = 0; k < 32; ++k) {
        float3 d = cache_dir(k, 32, t, b, N);
        if (dot(d, Ng) <= 0.0f) continue;
        np++;
        COUNT(8);
        ray r(o, d, 0.0f, len);
        if (it.intersect(r, as, M_IND_OPAQUE).type != intersection_type::none) hit++;
    }
    return np > 0 ? float(hit) / float(np) : 1.0f;
}

// How far around a point is looked to tell whether it is buried: half its cell. (Before: a whole one, a cell being as long as its
// LONGEST edge. In a window frame's chamber, 3 cm wide and a metre long, points 2 to 5 cm in then counted as buried though a camera
// looks at them, and the cells between them and the open ones took the open ones' light alone: bright rectangles with a hard edge.)
inline float bury_len(float spacing, float near_max, bool moved) { float d = clamp(spacing, 0.01f, near_max); return moved ? max(d, 0.1f) : max(0.5f * d, 0.01f); }

#define PLACE_STEP (1.0f / 1024.0f)     // a moved point's shift, in cells of its grid
inline float2 place_off(uint w) { return float2(int2(int(w << 12) >> 20, int(w) >> 20)) * PLACE_STEP; }
// a vertex point's flat triangle (pt.z, bits 0-29: its number + 1) as two edges from the vertex; false: none
inline bool vertex_cell(GInst I, GMesh M, uint4 pt, device const packed_float3* pos, device const uint* idx, thread float3& A, thread float3& B) {
    uint t = pt.z & 0x3fffffffu;
    if (t == 0u) return false;
    uint ib = M.idx_off + (t - 1u) * 3;
    uint c = idx[ib] == pt.y ? 0u : idx[ib + 1] == pt.y ? 1u : 2u;
    float3 v = float3(pos[M.vtx_off + pt.y]);
    A = xf_dir(I, float3(pos[M.vtx_off + idx[ib + (c + 1u) % 3u]]) - v);
    B = xf_dir(I, float3(pos[M.vtx_off + idx[ib + (c + 2u) % 3u]]) - v);
    return true;
}
// a cache point's place, normals (N smooth, Ng the winding's side) and grid spacing
inline void cache_point(GInst I, GMesh M, uint4 pt, device const packed_float3* pos, device const packed_float3* nrm, device const uint* idx, float near_max, thread float3& P, thread float3& N, thread float3& Ng, thread float& spacing) {
    if ((pt.w & 0xffu) == 0u) {
        uint v = M.vtx_off + pt.y;
        P = xf_point(I, float3(pos[v]));
        float3 A, B;
        if (pt.w != 0u && vertex_cell(I, M, pt, pos, idx, A, B)) { float2 f = place_off(pt.w); P += A * f.x + B * f.y; }
        N = normalize(xf_nrm(I, float3(nrm[v])));
        Ng = N;
        spacing = 0.2f * near_max;
    } else {
        uint ib = M.idx_off + pt.y * 3;
        uint i0 = M.vtx_off + idx[ib], i1 = M.vtx_off + idx[ib + 1], i2 = M.vtx_off + idx[ib + 2];
        float r = float(pt.w & 0xffu);
        float2 off = place_off(pt.w);      // moved out of a solid (cache_place)
        float b1 = (float(pt.z & 0xffffu) + off.x) / r, b2 = (float((pt.z >> 16) & 0x3fffu) + off.y) / r, b0 = 1.0f - b1 - b2;
        float3 p0 = pos[i0], p1 = pos[i1], p2 = pos[i2];
        P = xf_point(I, b0 * p0 + b1 * p1 + b2 * p2);
        float3 e1 = xf_dir(I, p1 - p0), e2 = xf_dir(I, p2 - p0), e3 = e2 - e1;
        Ng = normalize(cross(e1, e2));      // the winding's side, as the renderer's front/back test
        N = normalize(xf_nrm(I, b0 * float3(nrm[i0]) + b1 * float3(nrm[i1]) + b2 * float3(nrm[i2])));
        if (dot(N, Ng) < 0.0f) N = -N;
        spacing = sqrt(max(max(dot(e1, e1), dot(e2, e2)), dot(e3, e3))) / r;
    }
    if (pt.z & 0x40000000u) { N = -N; Ng = -Ng; }   // the other side (back copy, or a closed shell turned inside out)
}

#define PT_SEEN 0x40000000u      // (pts.x: a camera of the shot sees its cell, cache_mark)
// A cell's point, where a camera sees it, stands for the whole cell, not for the one spot it lies on. Its rays start all over the cell (half a cell to each
// side), where the face is open. Before, all started at the point: one that lay beside a pipe, under a frame's foot or where a bar comes out had the
// light of that spot and spread it a cell far, its neighbour, a few cm further on, had none of it: dark dabs along pipes, a comb where
// strips of triangles run under a bar (a coat of plaster, a tarp). Spots inside something, over the face's edge or with something close over them (bury_len) take the
// opposite one, else the point itself.
struct CellSpots { float3 P, Ng, A, B; float eps, up; bool on; uint known, plus, minus; };
inline CellSpots cell_spots(GInst I, GMesh M, uint4 pt, device const packed_float3* pos, device const uint* idx, constant Frame& F, float3 P, float3 Ng, float eps, float spacing) {
    CellSpots c = { P, Ng, 0.0f, 0.0f, eps, 0.0f, false, 0u, 0u, 0u };
    uint r = pt.w & 0xffu;
    if (!(fl(F) & F_CELL_MEAN) || r == 0u || !(pt.x & PT_SEEN)) return c;
    uint ib = M.idx_off + pt.y * 3;
    float3 p0 = pos[M.vtx_off + idx[ib]];
    c.A = xf_dir(I, float3(pos[M.vtx_off + idx[ib + 1]]) - p0) / float(r); c.B = xf_dir(I, float3(pos[M.vtx_off + idx[ib + 2]]) - p0) / float(r);
    c.up = bury_len(spacing, F.near_max, pt.w > 0xffu); c.on = true;
    return c;
}
inline bool spot_open(instance_acceleration_structure as, thread const CellSpots& c, float3 v) {
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(true);
    float3 o = c.P + c.Ng * c.eps; float L = length(v);
    if (L > 1e-6f && it.intersect(ray(o, v / L, 0.0f, L), as, M_IND_OPAQUE).type != intersection_type::none) return false;
    if (it.intersect(ray(o + v, c.Ng, 0.0f, c.up), as, M_IND_OPAQUE).type != intersection_type::none) return false;
    // over the face's edge there is nothing under it: out of the mouth of a window frame's chamber the light is ten times brighter
    return it.intersect(ray(o + v, -c.Ng, 0.0f, 2e-3f + 0.1f * L), as, M_IND_OPAQUE | M_IND_TRANSP).type != intersection_type::none;
}
inline float3 cell_off(thread const CellSpots& c, uint k) { return c.A * (fract(0.5f + 0.7548776662f * float(k)) - 0.5f) + c.B * (fract(0.5f + 0.5698402910f * float(k)) - 0.5f); }
// SPOTS places in the cell for all rays of a point, each tested once (before: a new place for every ray, three rays to test it). Ray k starts
// at spot_of(k): each run of SPOTS rays takes every place once, shifted from run to run, so a place's rays look into all directions.
#define SPOTS 32u
// Which place a ray takes must not hang together with where it goes. cache_dir's compass direction is k's bits read backwards, its height k / K; places in their plain
// order gave the four rays of one height and eighth of the compass four places in one narrow strip of the cell: the shade of a window reveal was lost (a test shot, 2 to 3 levels).
// Now the places are a Hammersley set, and each bit of k switches bits of the place's number. The rule comes from a search for the least error at 4,000 random
// edges seen through random windows, for 64 to 1,024 rays; within a run of 32 rays every place comes once.
inline uint bits_to(uint x, thread const uint* m, uint n) { uint i = 0u; for (uint b = 0; b < n; ++b) i ^= (x >> b & 1u) ? m[b] : 0u; return i; }
inline uint spot_turn(uint k) { const uint m[5] = { 29u, 1u, 10u, 7u, 28u }; return bits_to(k / SPOTS, m, 5u); }
inline uint spot_of(uint k) { const uint m[5] = { 9u, 12u, 19u, 25u, 7u }; return bits_to(k, m, 5u) ^ spot_turn(k); }
// the n-th ray to trace, so that threads n = part, part + parts, ... that share a point's rays have few places each (parts divides SPOTS): the ray of n's run that starts at place n % SPOTS
inline uint ray_of(uint n) { const uint m[5] = { 30u, 19u, 29u, 31u, 9u }; return (n & ~(SPOTS - 1u)) | bits_to((n ^ spot_turn(n)) & (SPOTS - 1u), m, 5u); }
inline float3 spot_off(thread const CellSpots& c, uint i) { return c.A * ((float(i) + 0.5f) / float(SPOTS) - 0.5f) + c.B * (radical_inverse(i) + 0.5f / float(SPOTS) - 0.5f); }
// where ray k starts (without the lift off the face)
inline float3 cell_spot(instance_acceleration_structure as, thread CellSpots& c, uint k) {
    if (!c.on) return c.P;
    uint s = spot_of(k); uint bit = 1u << s;
    float3 v = spot_off(c, s);
    if ((c.known & bit) == 0u) {
        c.known |= bit;
        if (spot_open(as, c, v)) c.plus |= bit; else if (spot_open(as, c, -v)) c.minus |= bit;
    }
    return (c.plus & bit) != 0u ? c.P + v : (c.minus & bit) != 0u ? c.P - v : c.P;
}

struct PlaceCam { float4 eye, x, y, z; };   // the camera's place and axes; eye.w = pixels per radian, x.w and y.w = the half picture's tangents
#define CLOSE_PX 16.0f
#define CLOSE_RAYS(pass) ((pass) == 0u ? 4u : (pass) == 1u ? 2u : 1u)      // (four in pass 1: +9 % time in one shot; more in the later bounces showed nothing)
inline bool cell_close(instance_acceleration_structure as, GInst I, GMesh M, uint4 pt, device const packed_float3* pos, device const uint* idx, constant PlaceCam* cams, uint ncams) {
    float3 p0, A, B;
    uint r = pt.w & 0xffu;
    if (r > 0u) {
        uint ib = M.idx_off + pt.y * 3;
        p0 = xf_point(I, float3(pos[M.vtx_off + idx[ib]]));
        A = (xf_point(I, float3(pos[M.vtx_off + idx[ib + 1]])) - p0) / float(r);
        B = (xf_point(I, float3(pos[M.vtx_off + idx[ib + 2]])) - p0) / float(r);
        p0 += A * float(pt.z & 0xffffu) + B * float((pt.z >> 16) & 0x3fffu);
    } else {
        if (!vertex_cell(I, M, pt, pos, idx, A, B)) return false;
        p0 = xf_point(I, float3(pos[M.vtx_off + pt.y]));
    }
    float3 n = cross(A, B);
    float cell = sqrt(length(n));
    n = normalize(n);
    if (!all(isfinite(n))) return false;
    for (uint c = 0; c < ncams; ++c) {
        float3 v = p0 - cams[c].eye.xyz;
        float z = dot(v, cams[c].z.xyz), d = length(v);
        if (d > cell * cams[c].eye.w / CLOSE_PX || d < 1e-3f) continue;
        float m = 2.0f * cell;            // a cell reaches into the picture from outside
        if (z < -m || abs(dot(v, cams[c].x.xyz)) > max(z, 0.0f) * cams[c].x.w + m || abs(dot(v, cams[c].y.xyz)) > max(z, 0.0f) * cams[c].y.w + m) continue;
        // seen from there, or one of its neighbours is (the point itself may stand in a wall): the ray may end one cell early
        float3 dir = v / d;
        Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(true);
        float end = d - min(cell / max(abs(dot(dir, n)), 0.2f), 0.5f * d);
        if (it.intersect(ray(cams[c].eye.xyz, dir, 0.0f, end), as, M_IND_OPAQUE).type == intersection_type::none) return true;
    }
    return false;
}
// ---- Points no camera of the shot sees (directly, through a pane or in a mirror image) only feed the bounces, where a
// hundred of them are averaged. They get fewer rays, turned by a random angle per point so that their errors average out,
// and no last bounce. And only one point in a block of 4 x 4 of a triangle's grid (near its middle: a triangle's corners stand in the corners of rooms, where it is darker) is
// computed; the others copy it, unless it is buried. pts.x bit 30 = seen (cache_mark), bit 29 = copies; bits 0-27 = the instance.
#define PT_COPY 0x20000000u
#define PT_SMALL 0x10000000u        // seen, but its cells never cover more than SMALL_PX pixels: half the rays, turned (a pixel averages several)
#define SMALL_PX 0.0f        // (off: 2.5 made a test grainier, 1 % of pixels over 4 levels)
// (bit 31, render.rs only: not seen, but close to a point that is)
#define PT_INST(x) ((x) & 0x0fffffffu)
#define COARSE_BLOCK 3u
inline uint copy_of(uint gid, uint4 pt) {
    uint r = pt.w & 0xffu, i = pt.z & 0xffffu, j = (pt.z >> 16) & 0x3fffu, a = i & ~COARSE_BLOCK, b = j & ~COARSE_BLOCK;
    if (a + b + 2u <= r) { a++; b++; }
    #define OFF(i, j) ((i) * (r + 1u) - ((i) * ((i) - 1u)) / 2u + (j))
    return gid - OFF(i, j) + OFF(a, b);
    #undef OFF
}
inline uint cache_nrays(uint nrays, uint pass, uint4 pt, constant Frame& F) {
    if (pt.x & PT_SMALL) return nrays >> 1;
    if ((pt.x & PT_SEEN) || F.coarse == 0u) return nrays * ((pt.z & 0x80000000u) ? CLOSE_RAYS(pass) : 1u);
    return max(nrays >> ((F.coarse >> (8u * min(pass, 3u))) & 0xffu), 4u);
}
inline void cache_turn(uint gid, uint4 pt, constant Frame& F, thread float3& t, thread float3& b) {
    if ((pt.x & (PT_SEEN | PT_SMALL)) == PT_SEEN || F.coarse == 0u) return;
    uint h = gid * 0x9E3779B9u; h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    float a = float(h) * (2.0f * PI / 4294967296.0f), c = cos(a), s = sin(a);
    float3 t1 = t * c + b * s; b = b * c - t * s; t = t1;
}
// the points a seen point's bounce rays look up near by (F.near_max metres): a few of them make much of its light, so they are computed
// themselves and copy nothing. seen = 2.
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
            float3 v = P - C.eye.xyz; float z = dot(v, C.z.xyz), d = length(v);
            if (z < -m || d < 1e-3f || abs(dot(v, C.x.xyz)) > max(z, 0.0f) * C.x.w + m || abs(dot(v, C.y.xyz)) > max(z, 0.0f) * C.y.w + m || (mesh[I.mesh].cache_two_sided && dot(v, Ng) > 0.1f * d)) continue;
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
    float3 o = C.eye.xyz, d = normalize(C.z.xyz + C.x.xyz * (q.x * C.x.w * 1.01f) - C.y.xyz * (q.y * C.y.w * 1.01f));
    float tmin = F.clip_start; float T = 1.0f;
    // (seen + npoints: ... in cells over SMALL_PX wide, `far` metres of ray away; px = pixels per radian of the picture)
    float px = float(M.pad) * 0.5f / C.x.w;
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
        float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0 * 2.0f * s.spec;
        float3 Es = spec_albedo(mix(float3(f0), s.base, s.metallic), env_brdf(S, max(-dot(s.N, d), 1e-4f), s.rough));
        if (s.lobe == LOBE_GLOSSY) Es = s.base;
        float wr = T * s.bsdf * max3(Es.x, Es.y, Es.z);
        bool image = s.rough < F.spec_rough_trace && s.lobe != LOBE_DIFFUSE && wr > 0.003f, strong = (image && wr > 0.03f) || s.transmission > 0.0f;
#ifdef ZN_BEND
        Bent bt; if (s.bend) bt = bend_at(s, h.front, d, u, false, uint2(p % M.w, p / M.w));
#endif
        // (the plain mirror direction, and one of those the picture's rays take on a rough surface)
        for (int way = strong ? 0 : 1; way < (image && F.split ? 2 : 1); ++way) {
            float ar = max(s.rough * s.rough, 1e-4f), th = way ? atan(ar * sqrt(u.x / max(1.0f - u.x, 1e-6f))) : 0.0f, ph = 2.0f * PI * u.y;
            float3 R = reflect(d, way ? tangent_dir(s.N, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))) : s.N); if (dot(R, s.Ng) <= 0.0f) R = reflect(d, way ? s.N : s.Ng);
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
// Where a grid point stands. The grid of a big face runs on into what stands on it (the ceiling's edge lies 15 mm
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

#define FAR 1e20f
#define HOT_MAX 4096u      // (types.rs)
#ifndef HOT_LATER
#define HOT_LATER 4u
#endif
// how densely the places lie at a hit on a small bright surface, per m2 (by the cell of the triangle's grid; the table: render.rs, find_hot); 0: none
inline float hot_density(thread const Scn& S, device const uint* hot, thread const Hit& h) {
    uint a = hot[h.inst];
    if (a == 0xffffffffu || (a = hot[a + h.prim]) == 0u) return 0.0f;
    GMesh M = S.mesh[S.inst[h.inst].mesh];
    int r = M.cache_vertex_mode ? 1 : int(S.ctri[M.tri_off + h.prim].y & 0xffffu);
    float x = saturate(h.bary.x) * float(r), y = saturate(h.bary.y) * float(r);
    int i = min(int(x), r - 1), j = min(int(y), r - 1);
    if (i + j > r - 1) { if (i > j) i = r - 1 - j; else j = r - 1 - i; }
    int up = i + j + 2 <= r && x - float(i) + y - float(j) > 1.0f ? 1 : 0;
    return as_type<float>(hot[a + uint(j * (2 * r - j) + 2 * i + up)]);
}
inline bool ray_box(float3 o, float3 d, float3 lo, float3 hi, float tmax) {
    float3 iv = 1.0f / select(d, float3(1e-12f), abs(d) < 1e-12f);
    float3 a = (lo - o) * iv, b = (hi - o) * iv;
    float t0 = max(max3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)), 0.0f), t1 = min(min3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)), tmax);
    return t0 <= t1;
}
inline float hit_t(instance_acceleration_structure as, float3 o, float3 d, float tmax, uint mask, bool any) {
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(any);
    COUNT(9);
    auto r = it.intersect(ray(o, d, 0.0f, tmax), as, mask);
    return r.type == intersection_type::none ? FAR : r.distance;
}
// Pass 0 of a local update takes what it can from the key stage's value, which stands in cout. A point's number in the list says how:
// KEEP_FACE: nothing near by changed, so its validity and side stay. KEEP_SKY: nor does a sky ray meet the change, so only the sun and the lamps are computed.
#define KEEP_FACE 0x40000000u
#define KEEP_SKY 0x80000000u
// The light of a lamp whose strength alone changes, at strength 1: pass 1's comes first in its buffer, then what the later passes add, in turns (cache_add puts it to the first)
#define SL_AT(pass) (((pass) < 2u ? 0u : 1u + ((pass) & 1u)) * F.nslots * F.npoints)
// (OWN: a pipeline of its own for shots with such lamps. The other's code stays as it was to the letter, or the last digits move)
template <bool NEW, bool OWN> kernel void cache_pass(uint gid [[thread_position_in_grid]],
                       instance_acceleration_structure as [[buffer(0)]],
                       device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]],
                       device const float2* uv [[buffer(3)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                       device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* imat [[buffer(8)]],
                       device const GMat* mat [[buffer(9)]], device const TexArg* tex [[buffer(10)]], device const uint2* ctri [[buffer(11)]],
                       device const half4* cache0 [[buffer(12)]], constant Frame& F [[buffer(13)]],
                       device const uint4* pts [[buffer(17)]], device half4* cout [[buffer(18)]],
                       constant uint2& range [[buffer(19)]],
                       device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],
                       device const GLight* lights [[buffer(22)]], device const float2* dfg [[buffer(28)]], device half4* cslot [[buffer(24)]],
                       device half4* esun [[buffer(26)]], device const uint* sel [[buffer(27)]], device const half4* cache_pp [[buffer(29)]], device half4* eslot [[buffer(14)]],
                       device const float* adat [[buffer(23)]], device const uint2* atab [[buffer(25)]], constant float4* par [[buffer(30)]],
                       device float4* psum [[buffer(15)]], instance_acceleration_structure as_both [[buffer(16)]],
                       texture2d<float> skyl [[texture(1)]]) {
    // A short list of points with many rays each leaves most of the GPU idle until its slowest thread is done: there `parts`
    // threads share a point's rays, and a second run (gather) adds their sums up and finishes the point
    uint parts = NEW ? max(F.split & 0xffu, 1u) : 1u, part = 0u; bool gather = NEW && (F.split & 0x100u) != 0u, share = parts > 1u && !gather;
    if (share) { part = gid % parts; gid /= parts; }
    uint pb = gid * parts;
    gid += range.x;
    if (gid >= range.y) return;
    // A local update runs over a list of points (F.pad3 = 1); gid is then the point's index in the cache
    bool keep = false, face = false;
    if (F.pad3 & 1u) { gid = sel[gid]; keep = NEW && (gid & KEEP_SKY); face = NEW && (gid & KEEP_FACE); gid &= ~(KEEP_SKY | KEEP_FACE); }
    Scn S = { pos, nrm, uv, idx, tmat, mesh, inst, imat, mat, tex, ctri, cache0, &F, tbase, gobj, lights, dfg, esun, adat, atab, par, F.acols };
    uint4 pt = pts[gid];
    if (pt.x == 0xffffffffu) {      // an unused point of a slot (the slot holds the largest of the object's meshes)
        cout[gid] = half4(0.0h);
        if (F.pass == 0u) { esun[gid] = half4(0.0h); for (uint s = 0; s <= F.nslots; ++s) eslot[s * F.npoints + gid] = half4(0.0h); }
        for (uint s = 0; s < F.nslots; ++s) { if (OWN) cslot[SL_AT(F.pass) + s * F.npoints + gid] = half4(0.0h); else cslot[s * F.npoints + gid] = half4(0.0h); }
        return;
    }
    GInst I = inst[PT_INST(pt.x)]; GMesh M = mesh[I.mesh];
    float3 P, N, Ng;
    float spacing;
    cache_point(I, M, pt, pos, nrm, idx, F.near_max, P, N, Ng, spacing);
    if (!all(isfinite(N))) { cout[gid] = half4(0.0h); if (F.pass == 0u) esun[gid] = half4(0.0h); return; }
    if (!all(isfinite(Ng))) Ng = N;
    float eps = 2e-4f + 4e-6f * length(P);
    bool seen = !NEW || (pt.x & PT_SEEN);
    // a copy: its block's point (the computed points of the list ran before); where that one is buried and this one is not, its own light
    uint cq = gid; bool copy = !seen && (pt.x & PT_COPY);
    #define TAKE_COPY { cout[gid] = cout[cq]; \
        if (F.pass == 0u) { esun[gid] = esun[cq]; for (uint s = 0; s <= F.nslots; ++s) eslot[s * F.npoints + gid] = eslot[s * F.npoints + cq]; } \
        else for (uint s = 0; s < F.nslots; ++s) { if (OWN) cslot[SL_AT(F.pass) + s * F.npoints + gid] = cslot[SL_AT(F.pass) + s * F.npoints + cq]; else cslot[s * F.npoints + gid] = cslot[s * F.npoints + cq]; } \
        return; }
    if (copy) {
        cq = copy_of(gid, pt);
        if (fmod(float(F.pass == 0u ? cout[cq].w : cache0[cq].w), 2.0f) > 0.5f || (F.pass > 0u && fmod(float(cache0[gid].w), 2.0f) < 0.5f)) TAKE_COPY
    }
    if (!seen && F.pass > 1u && F.pass == F.last) { cout[gid] = cache0[gid]; if (OWN) for (uint s = 0; s < F.nslots; ++s) cslot[SL_AT(F.pass) + s * F.npoints + gid] = half4(0.0h); return; }
    if (NEW) eps = skin_lift(as, S, PT_INST(pt.x), pt, P, Ng, eps);
    uint K = NEW ? cache_nrays(F.nrays, F.pass, pt, F) : F.nrays * ((pt.z & 0x80000000u) ? CLOSE_RAYS(F.pass) : 1u);
    // Lights cached directly: static, unshadowed area lights (exact form factor, smooth)
    float flip = 0.0f;
    if (F.pass == 0u && face) {
        flip = cout[gid].w >= 2.0h ? 2.0f : 0.0f;
        if (flip > 0.0f) { N = -N; Ng = -Ng; }
    }
    if (F.pass == 0u) {
        // One-sided meshes: a point whose side is closed all round within 0.5 m while the other side is open faces
        // into its solid (a skin turned inside out, even where the mesh is not a clean closed shell): use the other
        // side. Then the validity: a point whose near surroundings (within the grid spacing) are mostly closed is
        // buried (under a lap, inside another solid) and never bleeds into its neighbours.
        if (!face && !M.cache_two_sided && enclosure(as, P + Ng * eps, N, Ng, 0.5f) >= 0.95f && enclosure(as, P - Ng * eps, -N, -Ng, 0.5f) <= 0.5f) {
            N = -N; Ng = -Ng; flip = 2.0f;
        }
        float3 o = P + Ng * eps;
        // (a moved point stands in the open right beside a wall: in a room's corner three sides close 3/4 of its view. It is
        // looked at over 10 cm at least, or the 6 mm between a sheet and the wool behind it would count as open)
        bool moved = pt.w > 0xffu;
        float valid = face ? fmod(float(cout[gid].w), 2.0f) : enclosure(as, o, N, Ng, bury_len(spacing, F.near_max, moved)) <= (moved ? 0.85f : 0.7f) ? 1.0f : 0.0f;
        if (copy && valid == 0.0f) TAKE_COPY
        float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
        float3 b = cross(N, t);
        if (NEW) cache_turn(gid, pt, F, t, b);
        float3 sum = float3(0.0f);
        CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, Ng, eps, spacing);
        for (uint n = part, end = (K + SPOTS - 1u) & ~(SPOTS - 1u); n < (gather || keep ? 0u : end); n += parts) {
            uint k = ray_of(n);
            if (k >= K) continue;
            float3 d = cache_dir(k, K, t, b, N);
            if (dot(d, Ng) <= 0.0f) continue;
            float3 T = transmittance(as, S, cs.on ? cell_spot(as, cs, k) + Ng * eps : o, d, INFINITY, M_IND_OPAQUE, M_IND_TRANSP);
            if (max3(T.x, T.y, T.z) > 0.0f) sum += T * sky_light(S, skyl, d);
        }
        if (share) { psum[pb + part] = float4(sum, 0.0f); return; }
        if (gather) for (uint q = 0; q < parts; ++q) sum += psum[pb + q].rgb;
        float3 Ed = float3(0.0f);
        for (uint li = 0; li < F.nlights; ++li) if (lights[li].p.z > 0.5f) Ed += polygon_irradiance(P, N, lights[li]);
        if (!keep) cout[gid] = half4(float4(sum * (PI / float(K)) + Ed, valid + flip));
        // the direct sun here, for the bounce passes' lookups (they then need no shadow ray per bounce ray)
        float3 Es = float3(0.0f);
        if (fl(F) & F_SUN) {
            float NoL = dot(N, F.sun_dir.xyz);
            if (NoL > 0.0f && dot(Ng, F.sun_dir.xyz) > 0.0f)
                Es = F.sun_irr.rgb * NoL * transmittance(as, S, o, F.sun_dir.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
        }
        // And the direct light of the traced lights (shadowed or animated area lights, point and spot lights;
        // not the linear-slot ones), two light points per light and point (a fixed R2 pair, shifted per point), for
        // the bounce passes' lookups: before, every bounce ray traced every light (31 s in a scene with 25 lights)
        // The slot after the last one keeps the lamps' own sum and which of them are blocked
        uint blocked = 0u;
        float3 Elamp = float3(0.0f);
        if (!(fl(F) & F_CACHE_SUNRAY)) {
            uint hsh = gid * 0x9E3779B9u; hsh ^= hsh >> 16; hsh *= 0x85EBCA6Bu; hsh ^= hsh >> 13;
            float2 sh = float2(float(hsh & 0xffffu), float(hsh >> 16)) * (1.0f / 65536.0f);
            uint2 spots_known = 0u, spots_free = 0u;
            for (uint li = 0; li < F.nlights; ++li) {
                GLight l = lights[li];
                if (l.p.z > 0.5f) continue;
                float3 e = float3(0.0f);
                for (uint q = 0; q < 2u; ++q) {
                    float2 u = fract(sh + float2(0.7548776662f, 0.5698402910f) * float(q));
                    float3 Ld; float so;
                    e += 0.5f * light_irr(as, S, l, P, N, Ng, eps, u, Ld, so);
                }
                // blocked: neither these two points nor the lamp's four corners send anything here
                if (seen && li < 16u && l.u.w > 0.5f && max3(e.x, e.y, e.z) <= 0.0f) {
                    bool bl = true;
                    // (where nothing near by changed, a lamp that was blocked at the key stage still is along every ray that meets no change.
                    // And no ray to where the lamp does not shine from or the face does not look to)
                    bool was = face && (uint(((device const ushort4*)eslot)[F.nslots * F.npoints + gid].w) & (1u << li));
                    bool one_side = lamp_type(l) < 1.5f;
                    #define NO_LIGHT(from, dv, dist) (dot(dv, Ng) <= 0.0f || (one_side && dot(dv, l.nl.xyz) >= 0.0f) || (was && (!ray_box(from, dv / dist, F.box_lo.xyz, F.box_hi.xyz, dist) || hit_t(as_both, from, dv / dist, dist * 0.9999f, M_SH_OPAQUE | M_SH_TRANSP, true) == FAR)))
                    for (uint q = 0; q < 4u && bl; ++q) {
                        float3 target; light_target(l, P, LAMP_PTS[q], target);
                        float3 dv = target - o; float dist = length(dv);
                        if (dist > 1e-6f && !NO_LIGHT(o, dv, dist)) { float3 T = transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP); bl = max3(T.x, T.y, T.z) <= 1e-3f; }
                    }
                    // Nor from anywhere in the cells round it. Beside the tape on a window reveal a lamp came through a slit between the
                    // points: its light was missing in whole cells, and half the pixels, whose first ray had met it, had it (a screen of dots)
                    if (cs.on) for (uint q = 0; q < 48u && bl; ++q) {
                        float3 v = 2.0f * cell_off(cs, q);
                        float3 target; light_target(l, P, fract(float2(0.5f) + float2(0.8191725134f, 0.6710436067f) * float(q)), target);
                        float3 dv = target - (o + v); float dist = length(dv);
                        if (dist <= 1e-6f || NO_LIGHT(o + v, dv, dist)) continue;
                        // (each place tested once for all lamps)
                        uint2 bit = q < 32u ? uint2(1u << q, 0u) : uint2(0u, 1u << (q - 32u));
                        if (!any((spots_known & bit) != 0u)) { spots_known |= bit; if (spot_open(as, cs, v)) spots_free |= bit; }
                        if (any((spots_free & bit) != 0u)) { float3 T = transmittance(as, S, o + v, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP); bl = max3(T.x, T.y, T.z) <= 1e-3f; }
                    }
                    #undef NO_LIGHT
                    if (bl) blocked |= 1u << li;
                }
                // A slot lamp's direct light goes to its own buffer (before: every bounce ray traced every slot lamp)
                if (l.p.x >= 0.0f) eslot[uint(l.p.x) * F.npoints + gid] = half4(float4(e, 0.0f)); else { Es += e; Elamp += e; }
            }
        }
        esun[gid] = half4(float4(Es, 0.0f));
        ((device ushort4*)eslot)[F.nslots * F.npoints + gid] = ushort4(as_type<ushort3>(half3(Elamp)), ushort(blocked));
        return;
    }
    float w = cache0[gid].w;
    // A buried point (0 or 2: a bar in the concrete, the lap under a tile) counts only where all three corners of a cell are
    // buried: half the rays. No bounces at all there showed (up to 65 levels in a window frame's chambers).
    if (fmod(w, 2.0f) < 0.5f && seen) K = max(K / 2u, 8u);
    if (w >= 2.0f) { N = -N; Ng = -Ng; }
    float3 o = P + Ng * eps;
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
    float3 b = cross(N, t);
    if (NEW) cache_turn(gid, pt, F, t, b);
    // pass 1: walk through glass and alpha layers to the bounce surfaces
    float3 sum = float3(0.0f);
    float3 slot[MAX_SLOTS];
    for (uint s = 0; s < MAX_SLOTS; ++s) slot[s] = float3(0.0f);
    // Passes 2 and up: the light of one more bounce comes only from what the previous pass added (E of pass n-1
    // minus pass n-2) at the surfaces a ray meets, so this pass adds that difference to the previous result. It is a
    // tenth of the light, so a quarter of the rays carry it (before: the whole integral again with all rays).
    bool delta = F.pass >= 2u;
    Scn S2 = S; S2.cache = cache_pp;
    CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, Ng, eps, spacing);
    // After the rays spread over the half space, one to each place on a small bright surface (`find_hot` in render.rs). It counts only where it meets that surface. What either way
    // may meet counts by how densely each samples that direction (the balance heuristic): near by the spread rays find it, far away its places do
    // (in the later bounces too, every HOT_LATER-th of them, as they have fewer other rays: a shade's inside passes light on to itself, and that was found by chance again)
    uint later = delta ? HOT_LATER : 1u, nhot = NEW && seen ? (F.hot & 0xffffu) / later : 0u;
    if (delta && nhot > 0u) K *= 8u;       // (what is bright by then is not only what was at first; such scenes are small, and it costs a tenth of their light)
    device const uint* hot = (device const uint*)(lights + (F.hot >> 16) + HOT_MAX);
    for (uint n = part, end = (K + SPOTS - 1u) & ~(SPOTS - 1u); n < (gather ? 0u : end + nhot); n += parts) {
        bool aim = n >= end;
        uint k = aim ? n - end : ray_of(n);
        if (!aim && k >= K) continue;
        if (cs.on) o = cell_spot(as, cs, k) + Ng * eps;
        float3 d; float to = 0.0f, wa = 1.0f;
        if (aim) {
            GLight l = lights[(F.hot >> 16) + k * later]; l.c.w /= float(later);
            d = l.c.xyz - o; to = length(d); d /= max(to, 1e-6f);
            float NoD = dot(d, N), c = abs(dot(d, l.u.xyz));
            if (NoD <= 0.0f || c < 1e-4f || to < 1e-3f) continue;
            float nr = float(K) * NoD / PI;
            wa = nr / (nr + l.c.w * to * to / c);
        } else d = cache_dir(k, K, t, b, N);
        if (dot(d, Ng) <= 0.0f) continue;
        float2 lu = float2(fract(float(k) * 0.6180339887f + 0.31f), radical_inverse(k + 7u));
        float3 T = float3(1.0f);
        float tmin = 0.0f;
        for (int g = 0; g < 8; ++g) {
            Hit h = trace_closest(as, S, o, d, tmin, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.0f);
            if (!h.ok) { if (!delta && !aim) sum += T * sky_light(S, skyl, d); break; }
            // a graph is averaged over what one of the K rays stands for (its share of the half space at this distance)
            Surf s = surface(S, h, d, h.t + 1000.0f, Look{ h.t * sqrt(PI / float(K)), float4(0.0f) });
            float a = s.graph ? 1.0f : h.cov;
            if (s.lobe == LOBE_GLOSSY) {     // glass: straight on (the mirrored light is not followed here)
                T *= s.behind;
                if (max3(T.x, T.y, T.z) < 1e-3f) break;
                tmin = h.t * 1.00002f + 1e-5f;
                continue;
            }
            float3 Ta = T * a * wa;
            if (nhot > 0u) {
                if (aim) { if (abs(h.t - to) > 1e-3f * to + 2e-4f) { if (h.t > to) break; Ta = float3(0.0f); } }
                else if (float q = hot_density(S, hot, h) / float(later); q > 0.0f) {
                    float nr = float(K) * max(dot(d, N), 0.0f) / PI;
                    Ta *= nr / max(nr + q * h.t * h.t / max(abs(dot(s.Ng, d)), 1e-4f), 1e-9f);
                }
            }
            float3 refl = s.bsdf * bounce_albedo(S, s, d);
            // the irradiance at the bounce surface: the previous pass's cache plus the direct sun, both looked up
            // (F_CACHE_SUNRAY, a test: trace the sun from the hit instead)
            float e2 = 2e-4f + 4e-6f * length(s.P);
            float3 E0 = cache_at(S, h.inst, h.prim, h.bary, h.front, !delta && !(fl(F) & F_CACHE_SUNRAY));
            if (delta) E0 -= cache_at(S2, h.inst, h.prim, h.bary, h.front);
            else if ((fl(F) & F_SUN) && (fl(F) & F_CACHE_SUNRAY)) {
                float NoL = dot(s.N, F.sun_dir.xyz);
                if (NoL > 0.0f && dot(s.Ng, F.sun_dir.xyz) > 0.0f) {
                    float3 Ts = transmittance(as, S, s.P + s.Ng * e2, F.sun_dir.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                    E0 += F.sun_irr.rgb * Ts * NoL;
                }
            }
            Corners cq; bool have_c = false;
            // (the later bounces of a lamp with a buffer of its own: what the pass before added to it)
            if (OWN && delta) {
                cq = cache_corners(S, h.inst, h.prim, h.bary, h.front);
                float3 vw; for (int c = 0; c < 3; ++c) vw[c] = cq.w[c] * fmod(float(S.cache[cq.k[c]].w), 2.0f);
                float sv = vw.x + vw.y + vw.z;
                if (sv > 1e-7f) vw /= sv; else { vw = float3(cq.w[0], cq.w[1], cq.w[2]); vw /= max(vw.x + vw.y + vw.z, 1e-7f); }
                uint at = SL_AT(F.pass - 1u);
                for (uint l = 0; l < F.nslots; ++l, at += F.npoints) slot[l] += Ta * refl / PI * (vw.x * float3(cslot[at + cq.k[0]].rgb) + vw.y * float3(cslot[at + cq.k[1]].rgb) + vw.z * float3(cslot[at + cq.k[2]].rgb));
            }
            for (uint li = 0; li < (delta ? 0u : F.nlights); ++li) {
                if (lights[li].p.z > 0.5f) continue;   // cached directly: already in E0
                // looked up with the sun (esun, pass 0), unless a linear slot or the F_CACHE_SUNRAY test
                int ls = int(lights[li].p.x);
                if (!(fl(F) & F_CACHE_SUNRAY)) {
                    if (ls < 0) continue;
                    if (!have_c) { cq = cache_corners(S, h.inst, h.prim, h.bary, h.front); have_c = true; }
                    float3 e = float3(0.0f), e1 = float3(0.0f); float sv = 0.0f, sw = 0.0f;
                    for (int c = 0; c < 3; ++c) {
                        float3 v = float3(eslot[uint(ls) * F.npoints + cq.k[c]].rgb);
                        float vw = cq.w[c] * fmod(float(S.cache[cq.k[c]].w), 2.0f);
                        e += vw * v; sv += vw; e1 += cq.w[c] * v; sw += cq.w[c];
                    }
                    slot[ls] += Ta * refl / PI * (sv > 1e-7f ? e / sv : e1 / max(sw, 1e-7f));
                    continue;
                }
                float3 Ld; float so;
                float3 e = light_irr(as, S, lights[li], s.P, s.N, s.Ng, e2, lu, Ld, so);
                if (ls >= 0) slot[ls] += Ta * refl / PI * e;
                else E0 += e;
            }
            // the surface's reflectance (bsdf weight x base x (1 - metallic)) and emission: a slot if animated
            // (a slot material has no base or metallic texture: its reflectance is the per-frame coefficient)
            if (s.slot_rho >= 0) slot[s.slot_rho] += Ta * (1.0f - s.transmission) / PI * E0;
            else sum += Ta * refl / PI * E0;
            if (!delta) { if (s.slot_em >= 0) slot[s.slot_em] += Ta; else sum += Ta * s.emission; }
            float3 Tn = s.graph ? T * s.behind : T * (1.0f - a);
            if (s.transmission > 0.0f) {
                float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0;
                Tn += T * a * s.bsdf * s.transmission * (1.0f - f0) * s.base;
            }
            if (max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
            T = Tn;
            tmin = h.t * 1.00002f + 1e-5f;
        }
    }
    pb *= 1u + F.nslots;
    if (share) {
        uint q = pb + part * (1u + F.nslots);
        psum[q] = float4(sum, 0.0f);
        for (uint s = 0; s < F.nslots; ++s) psum[q + 1u + s] = float4(slot[s], 0.0f);
        return;
    }
    if (gather) for (uint q = 0; q < parts; ++q) {
        uint a = pb + q * (1u + F.nslots);
        sum += psum[a].rgb;
        for (uint s = 0; s < F.nslots; ++s) slot[s] += psum[a + 1u + s].rgb;
    }
    float3 Ed = float3(0.0f);
    if (delta) Ed = float3(cache0[gid].rgb);
    else for (uint li = 0; li < F.nlights; ++li) if (lights[li].p.z > 0.5f) Ed += polygon_irradiance(P, N, lights[li]);
    cout[gid] = half4(float4(max(sum * (PI / float(K)) + Ed, 0.0f), w));
    for (uint s = 0; s < F.nslots; ++s) {
        if (OWN) { cslot[SL_AT(F.pass) + s * F.npoints + gid] = half4(half3(slot[s] * (PI / float(K))), 0.0h); continue; }
        uint q = s * F.npoints + gid;
        cslot[q] = half4(half3(slot[s] * (PI / float(K))) + (delta ? cslot[q].rgb : half3(0.0h)), 0.0h);
    }
}
// cache_pass_old (--debug no-coarse): without the code for coarse points, which alone moves the last digits (0.07 % of the pixels, by up to 5 levels)
template [[host_name("cache_pass")]] kernel decltype(cache_pass<true, false>) cache_pass<true, false>;
template [[host_name("cache_pass_own")]] kernel decltype(cache_pass<true, true>) cache_pass<true, true>;
template [[host_name("cache_pass_old")]] kernel decltype(cache_pass<false, false>) cache_pass<false, false>;

#endif
// Does a change reach a cache point? The point's own fixed directions (cache_dir, the very rays its passes trace) are
// traced against the changed objects alone, in the key stage (as_old) and in this frame (as_new); as_rest = everything
// that did not change. Result bits: 1 = its sky light or validity changes (pass 0), 2 = its bounce rays meet a change
// (pass 1), 4 = the direct sun or a lamp on it changes (esun). Not a bound but a test: a ray that meets the same
// surface in both states, or whose changed hit lies behind an unchanged opaque surface, changes nothing.
#define M_CHANGED 64u       // instance mask bit: the object's materials changed (set beside its indirect bits)
struct TouchP { float4 lo, hi;     // the box of the changed triangles; lo.w = how far along a bounce ray they are looked for
    uint k0, k1, any_tr, any_mat; };
inline bool apart(float a, float b) { return abs(a - b) > 1e-4f * (1.0f + min(a, b)); }
#if ZN_PART != 1
kernel void cache_touch(uint gid [[thread_position_in_grid]],
                        instance_acceleration_structure as_rest [[buffer(0)]],
                        device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]],
                        device const uint* idx [[buffer(4)]], device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]],
                        constant Frame& F [[buffer(13)]], constant TouchP& T [[buffer(14)]],
                        instance_acceleration_structure as_old [[buffer(15)]], instance_acceleration_structure as_new [[buffer(16)]],
                        instance_acceleration_structure as_both [[buffer(3)]],
                        device const uint4* pts [[buffer(17)]], constant uint2& range [[buffer(19)]],
                        device const uint2* ctri [[buffer(11)]], device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],      // (as_rest's)
                        device const GLight* lights [[buffer(22)]], device const half4* key0 [[buffer(12)]], device uchar* out [[buffer(18)]], device const uint* sel [[buffer(27)]]) {
    gid += range.x;
    if (gid >= range.y) return;
    gid = sel[gid];      // (the points something looks up, cache_need; out is 0 for the others)
    uint4 pt = pts[gid];
    if (pt.x == 0xffffffffu) return;
    // A copy follows its point (render.rs adds it to the lists)
    if (F.coarse != 0u && !(pt.x & PT_SEEN) && (pt.x & PT_COPY) && fmod(float(key0[copy_of(gid, pt)].w), 2.0f) > 0.5f) return;
    GInst I = inst[PT_INST(pt.x)]; GMesh M = mesh[I.mesh];
    float3 P, N, Ng; float spacing;
    cache_point(I, M, pt, pos, nrm, idx, F.near_max, P, N, Ng, spacing);
    if (!all(isfinite(N))) return;
    if (!all(isfinite(Ng))) Ng = N;
    Scn S = { pos, nrm, nullptr, idx, nullptr, mesh, inst, nullptr, nullptr, nullptr, ctri, nullptr, &F, tbase, gobj, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u };
    float eps = skin_lift(as_rest, S, PT_INST(pt.x), pt, P, Ng, 2e-4f + 4e-6f * length(P));     // (a changed object's own points: render.rs)
    float3 lo = T.lo.xyz, hi = T.hi.xyz;
    uint bits = 0;
    // the validity rays (32 a side, 0.5 m), both sides: the point may turn over
    float3 gap = max(max(lo - P, P - hi), 0.0f);
    if (dot(gap, gap) < 0.26f) {
        for (int side = 0; side < 2 && !bits; ++side) {
            float3 n = side ? -N : N, ng = side ? -Ng : Ng;
            float3 t = abs(n.z) < 0.999f ? normalize(cross(float3(0, 0, 1), n)) : float3(1, 0, 0), b = cross(n, t);
            float3 o = P + ng * eps;
            for (uint k = 0; k < 32u; ++k) {
                float3 d = cache_dir(k, 32, t, b, n);
                if (dot(d, ng) <= 0.0f || !ray_box(o, d, lo, hi, 0.5f) || hit_t(as_both, o, d, 0.5f, M_IND_OPAQUE, true) == FAR) continue;
                if (apart(hit_t(as_old, o, d, 0.5f, M_IND_OPAQUE, false), hit_t(as_new, o, d, 0.5f, M_IND_OPAQUE, false))) { bits = 1u; break; }
            }
        }
    }
    if (float(key0[gid].w) >= 2.0f) { N = -N; Ng = -Ng; }
    float3 o = P + Ng * eps;
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0), b = cross(N, t);
    cache_turn(gid, pt, F, t, b);
    // (the rays of a big cell start all over it. A change that close may open or close one of those spots: then all is computed anew)
    CellSpots cs = cell_spots(I, M, pt, pos, idx, F, P, Ng, eps, spacing);
    float R = cs.on ? 0.5f * (length(cs.A) + length(cs.B)) + eps : 0.0f;
    if (cs.on) {
        if (dot(gap, gap) < (R + cs.up) * (R + cs.up)) for (uint k = 0; k < SPOTS && (bits & 3u) != 3u; ++k) {
            float3 v = cell_off(cs, k);
            if (spot_open(as_old, cs, v) != spot_open(as_new, cs, v)) bits |= 3u;
        }
    }
    // the box wholly behind the surface: no ray of the half space can meet it
    if (dot(select(lo, hi, Ng > 0.0f) - P, Ng) > 0.0f) {
        for (int set = 0; set < 2; ++set) {
            uint K = cache_nrays(set ? T.k1 : T.k0, uint(set), pt, F), bit = set ? 2u : 1u;
            if (bits & bit) continue;
            // (also for what no camera sees. Without it the dark end of a brace beside a glowing part kept the key stage's
            // light: the unseen wood round it did, and one sample in four groups of 128 points missed it)
            // (sky seen through a new gap matters at any distance: in a dark room one ray is much of the light)
            float reach = set ? T.lo.w : FAR;
            // (a bounce that one ray in 128 sees is under 1 %. a point close to the camera has four times the rays for a smooth picture; whether
            // anything changed for it a quarter of them tells as well as at any other point)
            uint step = set ? (F.coarse != 0u ? 2u : 1u) : (pt.z & 0x80000000u) ? CLOSE_RAYS(0u) : 1u;
            for (uint k = 0; k < K; k += step) {
                float3 d = cache_dir(k, K, t, b, N);
                if (dot(d, Ng) <= 0.0f || (cs.on && !ray_box(P, d, lo - R, hi + R, reach))) continue;      // (first the cheap test: from anywhere in the cell)
                if (cs.on) o = cell_spot(as_rest, cs, k) + Ng * eps;
                if (!ray_box(o, d, lo, hi, reach)) continue;
                // most rays end here: they meet no changed triangle, or an unchanged opaque one first (for the sky light: any)
                float t0 = hit_t(as_both, o, d, reach, M_IND_OPAQUE | M_IND_TRANSP, set == 0);
                if (t0 == FAR || hit_t(as_rest, o, d, set == 0 ? FAR : t0, M_IND_OPAQUE, true) < FAR) continue;
                float a = hit_t(as_old, o, d, FAR, M_IND_OPAQUE, false), c = hit_t(as_new, o, d, FAR, M_IND_OPAQUE, false);
                float m = min(a, c), ta = FAR, tc = FAR, tm = FAR;
                bool mat = false, tr = false;
                if (T.any_tr) {
                    ta = hit_t(as_old, o, d, m, M_IND_TRANSP, false); tc = hit_t(as_new, o, d, m, M_IND_TRANSP, false);
                    tr = apart(ta, tc) || (T.any_mat && min(ta, tc) < FAR);
                }
                if (T.any_mat && set) {
                    tm = min(hit_t(as_old, o, d, FAR, M_CHANGED, false), hit_t(as_new, o, d, FAR, M_CHANGED, false));
                    mat = tm < FAR && tm <= m * 1.0001f + 1e-4f;
                }
                if (set == 0) {
                    if (tr || (a < FAR) != (c < FAR)) { bits |= bit; break; }
                } else if (apart(a, c) || tr || mat) {
                    if (hit_t(as_rest, o, d, min(m, min3(ta, tc, tm)), M_IND_OPAQUE, true) == FAR) { bits |= bit; break; }
                }
            }
        }
    }
    o = P + Ng * eps;
    // (the rays to small bright surfaces, every fourth)
    if (pt.x & PT_SEEN) for (uint q = gid & 3u; q < (F.hot & 0xffffu) && !(bits & 2u); q += 4u) {
        GLight l = lights[(F.hot >> 16) + q];
        float3 dv = l.c.xyz - o; float dist = length(dv) * 0.9999f - 2e-4f; float3 d = normalize(dv);
        if (dist <= 0.0f || dot(N, d) <= 0.0f || dot(Ng, d) <= 0.0f || !ray_box(o, d, lo, hi, dist)) continue;
        uint m = M_IND_OPAQUE | M_IND_TRANSP;
        if (hit_t(as_both, o, d, dist, m, true) == FAR) continue;
        bool a = hit_t(as_old, o, d, dist, m, true) < FAR, c = hit_t(as_new, o, d, dist, m, true) < FAR;
        if ((a != c || (T.any_tr && a)) && hit_t(as_rest, o, d, dist, M_IND_OPAQUE, true) == FAR) bits |= 2u;
    }
    // the direct sun and the lamps the bounce passes look up
    if (fl(F) & F_SUN) {
        float3 d = F.sun_dir.xyz;
        if (dot(N, d) > 0.0f && dot(Ng, d) > 0.0f && ray_box(o, d, lo, hi, FAR)) {
            uint m = M_SH_OPAQUE | M_SH_TRANSP;
            float a = hit_t(as_old, o, d, FAR, m, false), c = hit_t(as_new, o, d, FAR, m, false);
            if (((a < FAR) != (c < FAR) || (T.any_tr && (a < FAR))) && hit_t(as_rest, o, d, FAR, M_SH_OPAQUE, true) == FAR) bits |= 4u;
        }
    }
    uint hsh = gid * 0x9E3779B9u; hsh ^= hsh >> 16; hsh *= 0x85EBCA6Bu; hsh ^= hsh >> 13;
    float2 sh = float2(float(hsh & 0xffffu), float(hsh >> 16)) * (1.0f / 65536.0f);
    for (uint li = 0; li < F.nlights && !(bits & 4u); ++li) {
        GLight l = lights[li];
        if (l.p.z > 0.5f || l.u.w < 0.5f) continue;
        float3 lc = l.c.xyz - o; float ld = length(lc);
        float lr = lamp_type(l) < 1.5f ? length(l.u.xyz) + length(l.v.xyz) : l.v.w;
        if (dot(Ng, lc) < -lr || !ray_box(o, lc / max(ld, 1e-6f), lo - lr, hi + lr, ld + lr)) continue;
        for (uint q = 0; q < 2u; ++q) {
            // the same two points on the lamp as cache_pass
            float3 target;
            light_target(l, P, fract(sh + float2(0.7548776662f, 0.5698402910f) * float(q)), target);
            float3 dv = target - o; float dist = length(dv) * 0.9999f; float3 d = normalize(dv);
            uint m = M_SH_OPAQUE | M_SH_TRANSP;
            if (hit_t(as_both, o, d, dist, m, true) == FAR) continue;
            float a = hit_t(as_old, o, d, dist, m, false), c = hit_t(as_new, o, d, dist, m, false);
            if (((a < FAR) != (c < FAR) || (T.any_tr && (a < FAR))) && hit_t(as_rest, o, d, dist, M_SH_OPAQUE, true) == FAR) { bits |= 4u; break; }
        }
    }
    // (16 = something near by changed: nothing of the key stage's pass 0 may be kept)
    float close_by = max(0.51f, R + cs.up);
    if (bits != 0u && dot(gap, gap) < close_by * close_by) bits |= 16u;
    out[gid] = uchar(bits);
}

// final cache = base + sum over the linear slots of (this frame's coefficient x the slot's unit response)
kernel void cache_combine(uint gid [[thread_position_in_grid]],
                          device const half4* c1 [[buffer(12)]], constant Frame& F [[buffer(13)]],
                          device half4* cout [[buffer(18)]], device const half4* cslot [[buffer(24)]],
                          constant float4* coef [[buffer(25)]]) {
    if (gid >= F.npoints) return;
    float4 c = float4(c1[gid]);
    float3 r = c.rgb;
    for (uint s = 0; s < F.nslots; ++s) r += coef[s].rgb * float3(cslot[s * F.npoints + gid].rgb);
    cout[gid] = half4(float4(r, c.w));
}

// P = (first value to add to, first value to add, how many)
kernel void cache_add(uint gid [[thread_position_in_grid]], device half4* v [[buffer(24)]], constant uint4& P [[buffer(14)]]) {
    if (gid < P.z) v[P.x + gid] += v[P.y + gid];
}

// Points whose light is not needed take another one's (render.rs, `fill`). P = (first value, how many)
kernel void cache_fill(uint gid [[thread_position_in_grid]], device const uint* from [[buffer(1)]], device uint2* v [[buffer(2)]], constant uint2& P [[buffer(14)]]) {
    if (gid < P.y && from[gid] != 0xffffffffu) v[P.x + gid] = v[P.x + from[gid]];
}

// The light between two anchor stages a and b, W of the way from a to b. A point that is buried in one of them
// takes the other's light; one that looks to the other side takes the nearer stage's.
kernel void cache_mix(uint gid [[thread_position_in_grid]], device const half4* ca [[buffer(12)]], device const half4* cb [[buffer(11)]],
                      constant Frame& F [[buffer(13)]], constant float& W [[buffer(14)]], device half4* cout [[buffer(18)]],
                      device const half4* sa [[buffer(24)]], device const half4* sb [[buffer(26)]], device half4* sout [[buffer(27)]]) {
    if (gid >= F.npoints) return;
    float4 a = float4(ca[gid]), b = float4(cb[gid]);
    float va = fmod(a.w, 2.0f), vb = fmod(b.w, 2.0f), w = W;
    if (va != vb) w = va > vb ? 0.0f : 1.0f;
    else if (a.w != b.w) w = W < 0.5f ? 0.0f : 1.0f;
    cout[gid] = half4(float4(a.rgb + (b.rgb - a.rgb) * w, w < 0.5f ? a.w : b.w));
    for (uint s = 0; s < F.nslots; ++s) {
        uint q = s * F.npoints + gid;
        float3 x = float3(sa[q].rgb), y = float3(sb[q].rgb);
        sout[q] = half4(float4(x + (y - x) * w, 0.0f));
    }
}

// The lamps' direct light at every point for this frame (linear slots times their coefficients, between two anchors),
// and in .w the lamps that are blocked (in both). R = first point, points.
kernel void cache_lamps(uint gid [[thread_position_in_grid]], device const half4* ea [[buffer(12)]], device const half4* eb [[buffer(11)]],
                        constant Frame& F [[buffer(13)]], constant float& W [[buffer(14)]], device ushort4* out [[buffer(18)]],
                        constant float4* coef [[buffer(25)]], constant uint2& R [[buffer(19)]]) {
    if (gid >= R.y) return;
    gid += R.x;
    uint l = F.nslots * F.npoints + gid;
    float3 e = mix(float3(ea[l].rgb), float3(eb[l].rgb), W);
    for (uint s = 0; s < F.nslots; ++s) { uint q = s * F.npoints + gid; e += coef[s].rgb * mix(float3(ea[q].rgb), float3(eb[q].rgb), W); }
    out[gid] = ushort4(as_type<ushort3>(half3(e)), ((device const ushort4*)ea)[l].w & ((device const ushort4*)eb)[l].w);
}

// Save (gather, P.y = 0) or restore (scatter, P.y = 1) a cache buffer at a list of points; P = (n, mode,
// nslots, npoints); with nslots > 0 the linear slots (half4, slot-major) go along
kernel void cache_copy(uint gid [[thread_position_in_grid]],
                       device const uint* sel [[buffer(1)]], device uint2* full [[buffer(2)]], device uint2* packed [[buffer(3)]],
                       device uint2* sfull [[buffer(4)]], device uint2* spacked [[buffer(5)]], constant uint4& P [[buffer(6)]]) {
    if (gid >= P.x) return;
    uint p = sel[gid];
    if (P.y == 0u) packed[gid] = full[p]; else full[p] = packed[gid];
    for (uint s = 0; s < P.z; ++s) {
        if (P.y == 0u) spacked[s * P.x + gid] = sfull[s * P.w + p]; else sfull[s * P.w + p] = spacked[s * P.x + gid];
    }
}

#endif
