// The lists for work put off. Small kernels trace rays much faster than big ones, so the big ones only write down which mirror images and shadow rays they need (LMir, LSurf, LRay, LSun);
// the files 31 to 33 work the lists off. `quick_layers` shades pixels seen through a pane with four samples.

#if ZN_PART != 2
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
// Which 16 of the 256 parts of the sun a 2 x 2 block of pixels looks at (`SampleP.sun16`; another in each of 4 x 4 blocks)
inline uint sun_part(uint2 gid) { uint2 b = gid >> 1; return (b.x & 1u) + 2u * (b.y & 1u) + 4u * ((b.x >> 1) & 1u) + 8u * ((b.y >> 1) & 1u); }
// A layer pixel whose own first surface is solid (a brick whose material could turn clear). Its state: .w bit 8; .z bits 16..: how far its four samples lie apart WITH their own shadows.
// Only in a wide penumbra may it take its neighbours' share of the sun and stop at four: a dark joint between lit bricks has the same light on both sides, but its samples differ
#define Q_FIRST(t) (((t).w >> 8) & 1u)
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
                   texture2d_array<uint> vis, device const uint4* qs, device const uint* qi, thread Later& q, float sun_known = -1.0f);
// what four samples behind a pane have found. The sun behind it is kept apart, without its shadow; the shadow is taken from the 3 x 3 pixels, which look at different parts of the sun (l_sun)
void layer_store(uint pi, constant Frame& F, texture3d<float> lut, float3 sum, float3 su, float3 st, float3 lu, float3 lt, float3 lo, float3 hi, uint hash, bool even, device QPix* qp, device uint4* qs, bool first = false, uint r_own = 0u) {
    float3 dl = view_transform(F, lut, hi) - view_transform(F, lut, lo);
    QPix q; q.a = float4(sum, 0.0f); q.b = float4(view_transform(F, lut, sum + su + lu), 0.0f); su = min(su, 6e4f); lu = min(lu, 6e4f); st = min(st, su); lt = min(lt, lu);
    q.c[0] = half4(half3(su), half(lt.r)); q.c[1] = half4(half3(st), half(lt.g)); q.c[2] = half4(half3(lu), half(lt.b)); q.ids = 0xffffffffu; q.rays = 0u; q.sun = 0u;
    qp[pi] = q;
    uint r = uint(max3(dl.x, dl.y, dl.z) * 255.0f);
    qs[pi] = uint4(Q_VALID | Q_LAYER | (even && r * 16u <= F.pad3 ? Q_EVEN : 0u) | (qs[pi].x & Q_SKIP), hash, min(r, 0xffffu) | r_own << 16, 4u | (first ? 256u : 0u));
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
#endif
