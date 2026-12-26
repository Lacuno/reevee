// `surface` turns a hit into a material ready for light: colour, roughness, metal, normal, glow, what shines through (record `Surf`), from the simple materials or from the scene's compiled
// Blender nodes. With solid glass in the scene (ZN_BEND) also how a ray is bent and dimmed in it. In: a hit and how wide the ray is there. Called after every hit that is shaded.

inline float2 equirect_uv(float3 d) {
    float u = -atan2(d.y, d.x) / (2.0f * PI) + 0.5f;
    float v = atan2(d.z, length(d.xy)) / PI + 0.5f;
    return float2(u, 1.0f - v);
}

struct Surf { float3 P, N, Ng; float2 uv; float3 base; float metallic, rough, transmission, ior, spec, bsdf; float3 emission; float lod_uv; bool haze; int slot_rho, slot_em; uint lobe; bool graph; float3 behind;
#ifdef ZN_BEND
    bool bend; uint gflags; float3 sigma;
#endif
};
// a bumped metal's normal comes turned already (`surface`), so `shine_cut` does not see it: its share, where a mirror ray is sent. Turned = the view is mirrored to just above the face
inline float metal_cut(thread const Surf& s, float3 d) {
    if (s.metallic <= 0.5f) return 1.0f;
    float c = dot(s.N, s.Ng); return c < 0.9999f && dot(reflect(d, s.N), s.Ng) < 0.0102f ? 1.0f - 0.3f * sqrt(saturate(1.0f - c * c)) : 1.0f;
}

// how a ray sees the graphs: fp = the ray's width at the hit; eye.w = 1: the haze reads the distance to eye.xyz (Blender's View
// Distance: from the camera, whatever the ray), 0: no haze (the light cache: haze between a surface and the camera is no
// light in the scene).
struct Look { float fp; float4 eye; };
Surf surface(thread const Scn& S, Hit h, float3 d, float cone_len, Look look) {
    GInst I = S.inst[h.inst]; GMesh M = S.mesh[I.mesh];
    uint ib = M.idx_off + h.prim * 3;
    uint i0 = M.vtx_off + S.idx[ib], i1 = M.vtx_off + S.idx[ib + 1], i2 = M.vtx_off + S.idx[ib + 2];
    float b1 = h.bary.x, b2 = h.bary.y, b0 = 1.0f - b1 - b2;
    float3 p0 = S.pos[i0], p1 = S.pos[i1], p2 = S.pos[i2];
    Surf s;
    s.P = xf_point(I, b0 * p0 + b1 * p1 + b2 * p2);
    float3 e1 = xf_dir(I, p1 - p0), e2 = xf_dir(I, p2 - p0);
    float3 ng = cross(e1, e2);
    float wa = length(ng);
    s.Ng = wa > 0.0f ? ng / wa : float3(0, 0, 1);
    float3 n = b0 * float3(S.nrm[i0]) + b1 * float3(S.nrm[i1]) + b2 * float3(S.nrm[i2]);
    s.N = normalize(xf_nrm(I, n));
    if (!all(isfinite(s.N))) s.N = s.Ng;
    if (dot(s.N, s.Ng) < 0.0f) s.N = -s.N;              // normals flipped against the winding: follow the winding
    float2 t0 = S.uv[i0], t1 = S.uv[i1], t2 = S.uv[i2];
    s.uv = b0 * t0 + b1 * t1 + b2 * t2;
    float2 du1 = t1 - t0, du2 = t2 - t0;
    float ua = abs(du1.x * du2.y - du1.y * du2.x);
    float cosv = max(abs(dot(d, s.Ng)), 0.15f);
    float fp = cone_len * S.F->pixel_angle / cosv;          // world footprint of a pixel at the hit
    s.lod_uv = log2(max(fp * sqrt(ua / max(wa, 1e-12f)), 1e-12f));
    if (!h.front) { s.Ng = -s.Ng; s.N = -s.N; }

    GMat m = S.mat[mat_index(S, I, M, h.prim)];
    s.base = m.base_color.rgb;
    if (m.tex_base >= 0) s.base *= tex_s(S, m.tex_base, s.uv, s.lod_uv).rgb;
    s.metallic = m.metallic;
    if (m.tex_metal >= 0) s.metallic *= tex_s(S, m.tex_metal, s.uv, s.lod_uv).b;
    s.rough = m.roughness;
    if (m.tex_rough >= 0) s.rough *= tex_s(S, m.tex_rough, s.uv, s.lod_uv).g;
    s.transmission = m.transmission; s.ior = m.ior; s.spec = m.specular; s.bsdf = m.bsdf;
    s.lobe = LOBE_PRINCIPLED; s.graph = false; s.behind = float3(0.0f);
    s.slot_rho = m.slot_rho; s.slot_em = m.slot_em;
    s.haze = (m.flags & MF_HAZE) != 0;
    s.emission = m.emission.rgb;
    if (m.flags & MF_GRAPH) {
        ZnCtx c = graph_ctx(S, I, M, m, h.prim, h.bary, h.front, s.P, s.N, s.Ng, d, look.fp, look.eye.w > 0.0f ? length(s.P - look.eye.xyz) : 0.0f);
        c.bump = look.eye.w > 0.0f;
        ZnSurface z;
        graph_surface(c, m.zfunc, S.par + m.zpar, z);
        s.graph = true; s.haze = false;        // the haze is part of the graph
        s.behind = saturate(z.behind); s.emission = z.emission;
        s.lobe = m.zlobe;
        s.base = max(z.base, 0.0f); s.bsdf = z.bsdf; s.metallic = saturate(z.metallic); s.rough = saturate(z.rough);
        s.spec = max(z.spec, 0.0f); s.transmission = saturate(z.transmission); s.ior = max(z.ior, 1.0f);
        if (m.zlobe == LOBE_DIFFUSE) { s.base = max(z.diffuse, 0.0f); s.bsdf = 1.0f; s.metallic = 0.0f; s.spec = 0.0f; s.rough = 1.0f; s.transmission = 0.0f; }
        else if (m.zlobe == LOBE_GLOSSY) { s.base = max(z.glossy, 0.0f); s.bsdf = 1.0f; s.metallic = 1.0f; s.spec = 0.0f; s.rough = saturate(z.glossy_rough); s.transmission = 0.0f; }
        else if (all(isfinite(z.N))) s.N = z.N;
#if defined(ZN_IMAGES) && !defined(ZN_NO_BEND) // (not in scenes without pictures, whose results stay as they were)
        // a bumped normal must not mirror the view into the surface itself: it is turned towards the face until the mirrored ray just clears it
        if (s.metallic > 0.5f) s.N = shine_normal(s.N, s.Ng, d);   // metal only: other surfaces need this normal for their diffuse light. (The mirror's share: `metal_cut`)
#endif
    }
    if (m.tex_emission >= 0) s.emission *= tex_s(S, m.tex_emission, s.uv, s.lod_uv).rgb;
    if (m.tex_normal >= 0 && m.normal_strength > 0.0f) {
        float r = du1.x * du2.y - du1.y * du2.x;
        if (abs(r) > 1e-12f) {
            float3 T = (e1 * du2.y - e2 * du1.y) / r;
            float3 B = (e2 * du1.x - e1 * du2.x) / r;
            float3 N = s.N;
            T = T - N * dot(N, T);
            float tl = length(T);
            if (tl > 1e-12f) {
                T /= tl;
                float sgn = dot(cross(N, T), B) < 0.0f ? -1.0f : 1.0f;
                float3 Bv = cross(N, T) * sgn;
                float3 tn = tex_s(S, m.tex_normal, s.uv, s.lod_uv).rgb * 2.0f - 1.0f;
                float3 nm = normalize(T * tn.x + Bv * tn.y + N * tn.z);
                float3 nn = normalize(mix(N, nm, m.normal_strength));
                if (all(isfinite(nn))) s.N = nn;
            }
        }
    }
    if (dot(s.N, s.Ng) < 0.0f) s.N = normalize(s.N - s.Ng * (dot(s.N, s.Ng) * 1.01f));
#ifdef ZN_BEND
    s.bend = s.transmission > 0.0f && bends(S, h.inst, h.prim); s.gflags = uint(m.flags); s.sigma = (m.flags & MF_ABSORB) ? m.base_color.rgb : float3(0.0f);
#endif
    return s;
}
#ifdef ZN_BEND
struct Bent { float3 R, D, r, t; float half_w; };       // the mirrored and the bent ray, what each carries (all that comes in: 1), and the half width of the lobe rough glass gives
// u: two numbers for rough glass; wide: the ray is spread already. Then the same two numbers serve again, turned round, so that both faces throw the ray the same way (and each a
// little less, 0.8): with 16 samples two numbers can be spread evenly, four cannot. gid: so few samples would show as so many shifted images, so the pixels of a 4 x 4 block take others
inline Bent bend_at(thread const Surf& s, bool front, float3 d, float2 u, bool wide, uint2 gid) {
    Bent b; float3 N = s.N; if (dot(N, d) > -1e-4f) N = s.Ng;
    float a = 0.8f * s.rough * s.rough; b.half_w = 0.5f * a;
    if (a > 1e-4f) {
        // (within a pixel the 16 numbers stay as evenly spread as they are: a pixel moves them by up to a quarter of the way to the next one)
        uint2 g = uint2((0xd8u >> (2u * (gid.x & 3u))) & 3u, (0xd8u >> (2u * (gid.y & 3u))) & 3u);
        u = fract(u + (float2(g) + 0.5f) / 16.0f);
        float th = atan(a * sqrt(u.x / max(1.0f - u.x, 1e-3f))), ph = 2.0f * PI * u.y + (wide ? PI : 0.0f);
        float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
        float3 H = normalize(t * (sin(th) * cos(ph)) + cross(N, t) * (sin(th) * sin(ph)) + N * cos(th));
        if (dot(H, d) < -1e-3f) N = H;
    }
    float eta = front ? 1.0f / s.ior : s.ior;      // the side it comes from over the other one
    float F = fresnel_dielectric(dot(N, d), 1.0f / eta);
    b.R = reflect(d, N); if (dot(b.R, s.Ng) <= 0.0f) b.R = reflect(d, s.Ng);
    b.D = refract(d, N, eta); if (dot(b.D, b.D) < 0.5f) { b.D = refract(d, s.Ng, eta); F = 1.0f; }
    if (dot(b.D, s.Ng) >= -1e-4f) b.D = dot(b.D, b.D) < 0.5f ? d : normalize(b.D - s.Ng * (dot(b.D, s.Ng) + 1e-3f));
    bool tinted = (s.gflags & (MF_TINTED | MF_NO_MIRROR)) != 0u;
    b.r = (s.gflags & MF_NO_MIRROR) ? float3(0.0f) : F * (tinted ? s.base : float3(1.0f));
    b.t = (s.gflags & MF_NO_MIRROR) ? (F >= 1.0f ? float3(0.0f) : s.base) : (1.0f - F) * (tinted ? s.base : sqrt(max(s.base, 0.0f)));
    return b;
}
inline float2 bend_u(uint si, uint n) { return float2(radical_inverse(si), float(si) / float(n)); }
inline float3 beer(thread const Surf& s, bool front, float t) { return front ? float3(1.0f) : exp(-s.sigma * t); }
#endif
#if defined(ZN_BEND) || defined(ZN_LAMPSEE)
// an area lamp that mirrors show (scene.json: "glossy": true, from Blender's Ray Visibility > Glossy; without the entry it is not shown)
inline bool lamp_mirrored(GLight l) { return lamp_type(l) < 1.5f && l.nl.w < -2.5f; }
// what a ray sees of the lamps themselves, from t0 to tmax. all: a ray that has been in glass; else a mirror ray (ZN_LAMPSEE), which sees `lamp_mirrored` ones.
// (On other ways lamps are not seen: their light is worked out at the surfaces)
// (fat: how wide rough glass has made the ray. The lamp gets soft edges to match: a few rays would hit or miss it by chance)
inline float soft_in(float x, float half_w, float blur) { return blur < 1e-3f * half_w ? float(abs(x) <= half_w) : saturate((x + half_w) / blur + 0.5f) - saturate((x - half_w) / blur + 0.5f); }
inline float3 lamps_seen(thread const Scn& S, float3 o, float3 d, float tmax, float fat, float t0 = 0.0f, bool all = true) {
    float3 L = float3(0.0f);
    for (uint i = 0; i < S.F->nlights; ++i) {
        GLight l = S.lights[i];
        if (lamp_type(l) < 1.5f) {
            if (!all && !lamp_mirrored(l)) continue;
            float c = dot(d, l.nl.xyz); if (c >= -1e-5f) continue;
            float t = dot(l.c.xyz - o, l.nl.xyz) / c; if (t <= t0 || t >= tmax) continue;
            float3 q = o + d * t - l.c.xyz; float x = dot(q, l.u.xyz) / max(dot(l.u.xyz, l.u.xyz), 1e-12f), y = dot(q, l.v.xyz) / max(dot(l.v.xyz, l.v.xyz), 1e-12f);
            float w = 4.0f * fat * t, lu = length(l.u.xyz), lv = length(l.v.xyz);
            if (lamp_type(l) > 0.5f) { float ra = 0.5f * (lu + lv); L += l.rad.rgb * saturate((1.0f - sqrt(x * x + y * y)) * ra / max(w, 1e-4f * ra) + 0.5f) * (ra * ra / (ra * ra + 0.25f * w * w)); }
            else L += l.rad.rgb * soft_in(x * lu, lu, w) * soft_in(y * lv, lv, w);
        } else if (all && l.v.w > 0.0f && lamp_type(l) < 2.5f) {
            float3 q = l.c.xyz - o; float t = dot(q, d); if (t <= 0.0f || t >= tmax) continue;
            float w = 2.0f * fat * t, r2 = l.v.w * l.v.w + w * w;
            if (dot(q, q) - t * t < r2) L += l.rad.rgb / (PI * r2);
        }
    }
    return L;
}
#endif

#ifdef ZN_BEND
// a lamp's light goes straight through solid glass, dimmed by what each face mirrors away and by the colour: the light arrives, but it is not gathered into a bright spot (no caustics)
float3 bend_shadow(thread const Scn& S, thread const Hit& h, float3 d) {
    Surf s = surface(S, h, d, h.t, Look{ 0.0f, float4(0.0f) });
    float F = (s.gflags & MF_NO_MIRROR) ? 0.0f : fresnel_dielectric(dot(s.N, d), s.ior);
    // (a face met at a slant throws the light aside: a ball's shadow is light in the middle and dark at the rim, half as dark as a solid one's on the whole, as Cycles has it)
    float c = abs(dot(s.N, d)); F = 1.0f - (1.0f - F) * mix(1.0f, c, saturate(2.0f * (s.ior - 1.0f)));
    return s.behind + s.bsdf * s.transmission * (1.0f - F) * ((s.gflags & (MF_TINTED | MF_NO_MIRROR)) ? s.base : sqrt(max(s.base, 0.0f)));
}
#endif
