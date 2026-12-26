// Small jobs on whole light buffers, no rays: add the parts of dimmed lamps, mix two stages of light for the frames between them, fill points that nobody reads, save and restore a list of points.
// Run between the passes of 42 and before a picture. In and out: the cache's buffers.

#if ZN_PART != 1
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
