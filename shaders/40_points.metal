// The light cache. Light from the sky and from other surfaces changes slowly over a wall, so it is worked out at points on the surfaces and read from there by all pictures (15).
// This file says where such a point lies: its cell on the triangle, its normal, how far it is lifted off the surface, several places in a big cell. Used by the kernels of 41 to 43.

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

// one of the shot's cameras (`Window::place_cam` in src/geometry.rs, the one place that reads lens and shift). Ask it only through the two functions below.
struct PlaceCam { float4 eye, x, y, z, win; };   // its place and axes; eye.w = pixels per radian, x.w and y.w = the half picture's tangents; win: the shifted middle's tangents, and how much a margin grows by them
// the ray through q (-1 .. 1, y down) of its picture; `more`: of a picture so many times as large
inline float3 cam_ray(PlaceCam C, float2 q, float more) {
    float3 mid = C.z.xyz + C.x.xyz * C.win.x + C.y.xyz * C.win.y;
    return normalize(mid + C.x.xyz * (q.x * C.x.w * more) - C.y.xyz * (q.y * C.y.w * more));
}
// does the picture show the place v (from the eye), or anything up to m beside it?
inline bool cam_shows(PlaceCam C, float3 v, float m) {
    float z = dot(v, C.z.xyz); float3 x = C.x.xyz - C.z.xyz * C.win.x, y = C.y.xyz - C.z.xyz * C.win.y;
    return !(z < -m || abs(dot(v, x)) > max(z, 0.0f) * C.x.w + m * C.win.z || abs(dot(v, y)) > max(z, 0.0f) * C.y.w + m * C.win.w);
}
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
        float d = length(v);
        if (d > cell * cams[c].eye.w / CLOSE_PX || d < 1e-3f) continue;
        float m = 2.0f * cell;            // a cell reaches into the picture from outside
        if (!cam_shows(cams[c], v, m)) continue;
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
