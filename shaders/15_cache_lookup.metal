// Reads the light cache: the light that comes from the sky and from other surfaces, stored at points on every surface (made by the files 40 to 44). `cache_at` gives it at any place
// between those points; the file also tells which lamps the cache knows to be blocked there. In: a hit. Out: light, no ray but for the odd face that lies on another.

// The cached irradiance (sky + one bounce) at a hit, interpolated over the triangle's grid or its vertices. Each
// point carries a validity in .w (0: buried, e.g. under the lap of the tile above or inside another solid); the
// interpolation uses only valid corners when there are any, so buried darkness never bleeds into what is seen.
// One-sided (closed) meshes store the outside only, whichever face the ray hits; open meshes store both sides.
struct Corners { uint k[3]; float w[3]; };
inline Corners cache_corners(thread const Scn& S, uint inst, uint prim, float2 bary, bool front) {
    GInst I = S.inst[inst]; GMesh M = S.mesh[I.mesh];
    float b1 = bary.x, b2 = bary.y, b0 = 1.0f - b1 - b2;
    uint cb = I.cache_base + ((M.cache_two_sided && !front) ? M.cache_half : 0u);
    uint k0, k1, k2; float w0, w1, w2;
    if (M.cache_vertex_mode) {
        uint ib = M.idx_off + prim * 3;
        k0 = cb + S.idx[ib]; k1 = cb + S.idx[ib + 1]; k2 = cb + S.idx[ib + 2];
        w0 = b0; w1 = b1; w2 = b2;
    } else {
        uint2 tr = S.ctri[M.tri_off + prim];
        int r = int(tr.y & 0xffffu);      // (the high bits: what cache_place needs)
        uint base = cb + tr.x;
        float x = clamp(b1, 0.0f, 1.0f) * float(r), y = clamp(b2, 0.0f, 1.0f) * float(r);
        int i0 = max(min(int(floor(x)), r - 1), 0), j0 = max(min(int(floor(y)), r - 1), 0);
        if (i0 + j0 > r - 1) { if (i0 > j0) i0 = r - 1 - j0; else j0 = r - 1 - i0; }
        float fx = x - float(i0), fy = y - float(j0);
        #define GIDX(i, j) (base + uint((i) * (r + 1) - ((i) * ((i) - 1)) / 2 + (j)))
        if (fx + fy <= 1.0f || i0 + j0 + 2 > r) {
            k0 = GIDX(i0, j0); k1 = GIDX(i0 + 1, j0); k2 = GIDX(i0, j0 + 1);
            w0 = 1.0f - fx - fy; w1 = fx; w2 = fy;
        } else {
            k0 = GIDX(i0 + 1, j0 + 1); k1 = GIDX(i0 + 1, j0); k2 = GIDX(i0, j0 + 1);
            w0 = clamp(fx + fy - 1.0f, 0.0f, 1.0f); w1 = 1.0f - fy; w2 = 1.0f - fx;
        }
        #undef GIDX
    }
    return Corners{ { k0, k1, k2 }, { max(w0, 0.0f), max(w1, 0.0f), max(w2, 0.0f) } };
}
float3 cache_at(thread const Scn& S, uint inst, uint prim, float2 bary, bool front, bool with_sun = false) {
    Corners q = cache_corners(S, inst, prim, bary, front);
    uint k0 = q.k[0], k1 = q.k[1], k2 = q.k[2]; float w0 = q.w[0], w1 = q.w[1], w2 = q.w[2];
    float4 c0 = float4(S.cache[k0]), c1 = float4(S.cache[k1]), c2 = float4(S.cache[k2]);
    if (with_sun) { c0.rgb += float3(S.esun[k0].rgb); c1.rgb += float3(S.esun[k1].rgb); c2.rgb += float3(S.esun[k2].rgb); }
    float v0 = w0 * fmod(c0.w, 2.0f), v1 = w1 * fmod(c1.w, 2.0f), v2 = w2 * fmod(c2.w, 2.0f);
    float sv = v0 + v1 + v2;
    if (sv > 1e-7f) return (v0 * c0.rgb + v1 * c1.rgb + v2 * c2.rgb) / sv;
    return (w0 * c0.rgb + w1 * c1.rgb + w2 * c2.rgb) / max(w0 + w1 + w2, 1e-7f);
}

// A closed shell whose two skins cross. Blue tape 2 mm thick, folded into a corner: each skin splits its twisted quads along the other diagonal, so
// the back skin comes out some mm in front of the front one, and a camera sees it from inside. The cache of a closed shell knows only its outside,
// there the dark side towards the wall: dark quads in a test shot. Two mends:
// - lit_face: what is seen from inside takes its light from the shell's outer face right behind it (within SKIN);
// - skin_lift: a grid point of that outer face lies under the other skin, in a pocket as thin as paper. Its rays start above the pocket.
#define SKIN 1e-2f     // (5.4 mm measured in the Short's UP04)
inline bool shell_of(thread const Scn& S, uint gi, uint prim, thread bool& turned) {
    uint f = S.ctri[S.mesh[S.inst[gi].mesh].tri_off + prim].y;
    turned = (f & 0x40000000u) != 0u;
    return (f & 0x80000000u) != 0u;
}
struct SkinP { constant Frame* F; float best; uint inst, own, prim; packed_float2 b; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_skin(FN_ARGS, ray_data SkinP& p [[payload]]) {
    Scn S = scene_of(p.F);
    bool turned;
    if (S.gobj[S.tbase[iid] + gid] != p.inst || pr == p.own || !front || !shell_of(S, p.inst, pr, turned) || turned) return false;
    if (t > p.best || (t == p.best && pr > p.prim)) return false;
    p.best = t; p.prim = pr; p.b = b;
    return false;
}
Hit skin_behind(instance_acceleration_structure as, thread const Scn& S, Hit h, float3 d) {
    GInst I = S.inst[h.inst]; GMesh M = S.mesh[I.mesh];
    uint ib = M.idx_off + h.prim * 3;
    float3 p0 = S.pos[M.vtx_off + S.idx[ib]], p1 = S.pos[M.vtx_off + S.idx[ib + 1]], p2 = S.pos[M.vtx_off + S.idx[ib + 2]];
    float3 n = normalize(cross(xf_dir(I, p1 - p0), xf_dir(I, p2 - p0)));
    if (!all(isfinite(n))) return h;
    if (dot(n, d) < 0.0f) n = -n;       // away from the eye
    float3 P = xf_point(I, (1.0f - h.bary.x - h.bary.y) * p0 + h.bary.x * p1 + h.bary.y * p2);
    // (from a little before: where the skins cross they are as good as in one plane, and the tie break may name the back one)
    SkinP p = { S.F, 1e20f, h.inst, h.prim, h.prim, float2(0.0f) };
    each_hit(as, S.F->rays.skin, ray(P - n * 5e-4f, n, 0.0f, SKIN), M_CAM_OPAQUE | M_IND_OPAQUE, p);
    if (p.best > 1e19f) return h;
    Hit r = h; r.prim = p.prim; r.bary = p.b; r.front = true;
    return r;
}
inline Hit lit_face(instance_acceleration_structure as, thread const Scn& S, Hit h, float3 d) {
    if (h.front || !(fl(*S.F) & F_CACHE) || S.mesh[S.inst[h.inst].mesh].cache_two_sided) return h;
    bool turned;
    if (!shell_of(S, h.inst, h.prim, turned) || turned) return h;
    return skin_behind(as, S, h, d);
}
struct LiftP { constant Frame* F; uint inst; int c; float in0; };
[[intersection(triangle, triangle_data, instancing)]] bool fn_lift(FN_ARGS, ray_data LiftP& p [[payload]]) {
    Scn S = scene_of(p.F);
    bool turned;
    if (S.gobj[S.tbase[iid] + gid] != p.inst || !shell_of(S, p.inst, pr, turned)) return false;
    bool in = front != turned;
    p.c += in ? 1 : -1;
    if (in) p.in0 = min(p.in0, t);
    return false;
}
// how far above its face a point's rays start (eps where it lies in no pocket)
inline float skin_lift(instance_acceleration_structure as, thread const Scn& S, uint gi, uint4 pt, float3 P, float3 Ng, float eps) {
    bool turned;
    if ((pt.w & 0xffu) == 0u || (pt.z & 0x40000000u) || S.mesh[S.inst[gi].mesh].cache_two_sided || !shell_of(S, gi, pt.y, turned) || turned) return eps;
    float3 o = P + Ng * eps;
    Isect it; it.assume_geometry_type(geometry_type::triangle); it.force_opacity(forced_opacity::opaque); it.accept_any_intersection(true);
    if (it.intersect(ray(o, Ng, 0.0f, SKIN), as, M_IND_OPAQUE).type == intersection_type::none) return eps;
    // ways into the shell less ways out of it, all along a ray: one more way in = the point lies where the shell is inside out. Asked along the normal, against it
    // and aslant: a shell with a wall left out (render.rs: `covered`; a test shot's frame chambers) looks so from one side only, and its points went into the plastic.
    float3 side = abs(Ng.z) < 0.9f ? normalize(cross(float3(0, 0, 1), Ng)) : float3(1, 0, 0);
    float in0 = 1e20f;
    for (int k = 0; k < 4; ++k) {
        float3 d = k == 0 ? Ng : k == 1 ? -Ng : normalize(Ng * (k == 2 ? 1.0f : -1.0f) + side * 0.37f + cross(Ng, side) * 0.23f);
        LiftP p = { S.F, gi, 0, 1e20f };
        each_hit(as, S.F->rays.lift, ray(o, d, 0.0f, INFINITY), M_IND_OPAQUE, p);
        if (k == 0) in0 = p.in0;
        if (p.c != 1 || in0 >= SKIN) return eps;
    }
    return 2.0f * eps + in0;
}

// Which of the first 16 lamps no light reaches here from: a bit per lamp, kept in .w of the lamps' buffer (cache_lamps; the render kernel's esun), set where
// every valid corner of the cache's grid says so
inline uint lamps_blocked(thread const Scn& S, Hit h) {      // (h: what lit_face gives)
    if (!(fl(*S.F) & F_CACHE) || (fl(*S.F) & F_LAMPS_ALL) || S.F->nlights == 0u) return 0u;
    Corners q = cache_corners(S, h.inst, h.prim, h.bary, h.front);
    uint m = 0xffffu; bool any = false;
    for (int c = 0; c < 3; ++c) if (fmod(float(S.cache[q.k[c]].w), 2.0f) > 0.5f) { m &= uint(((device const ushort4*)S.esun)[q.k[c]].w); any = true; }
    return any ? m : 0u;
}
