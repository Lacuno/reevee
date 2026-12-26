// `tween` follows each pixel's surface, and what it mirrors, to the finished pictures before and after, and fetches both colours. Where the surface was hidden there, or moves in a way
// nobody knows, the pixel is marked to be drawn. In: both pictures and their tables (61). Out: two colours a pixel and the marks.

#if ZN_PART != 2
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
#endif
