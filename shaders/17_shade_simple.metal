// `shade_simple` colours what a mirror image shows: the first thing the mirrored ray meets, with the light cache, the sun and the sky, but without a second mirror image. `view_transform`
// turns finished light into the colour on the screen. Below them stand the records the picture's kernels hand to each other for each pixel, and the soft lamp shadows of scenes with few lamps.

// What a surface sends back at a bounce, as a diffuse reflectance: the diffuse part plus the specular albedo (left
// out before, which cost dark materials a third of their bounce: the eave 27-47 % under Cycles).
inline float3 bounce_albedo(thread const Scn& S, Surf s, float3 d) {
    if (s.lobe != LOBE_PRINCIPLED) return s.base;      // a Diffuse or Glossy closure: its colour (and weight)
    float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec;
    float2 eb = env_brdf(S, abs(dot(s.N, d)), s.rough);
    float3 f0 = mix(float3(f0d), s.base, s.metallic);
    return (1.0f - s.transmission) * (s.base * (1.0f - s.metallic) * (1.0f - spec_albedo(float3(f0d), eb).x) + spec_albedo(f0, eb));
}

// simple shading for reflection hits: emission + diffuse with the cached irradiance, the sun and the lights
// (sun: the light of the sun there is put in it, for a ray sent later, instead of being added)
struct SunAsk { float3 o, c; bool on; };
float3 shade_simple(instance_acceleration_structure as, thread const Scn& S, texture2d<float> sky, texture2d<float> skyl, float3 o, float3 d, float cone0, float3 sun_dir, float2 lu, float3 eye, float spread, thread float* far = nullptr, thread SunAsk* sun = nullptr
#if defined(ZN_BEND) || defined(ZN_LAMPSEE)
                    , bool lamps = false
#endif
                    ) {
    // through thin glass (up to 8 faces: a pane's inner face reflects what lies beyond its outer face)
    float3 Tg = float3(1.0f);
    Hit h;
    Surf s;
    float tmin = 0.0f;
#if defined(ZN_BEND) || defined(ZN_LAMPSEE)
    float3 Lb = float3(0.0f);
    #define DONE(x) (Lb + (x))
#else
    #define DONE(x) (x)
#endif
    for (int g = 0; ; ++g) {
        h = trace_closest(as, S, o, d, tmin, INFINITY, M_IND_OPAQUE | ((lean(*S.F) & 16u) ? M_MIR_TRANSP : M_IND_TRANSP), 0.5f);
        if (far) *far = h.ok ? h.t : 1e9f;
#ifdef ZN_LAMPSEE
        Lb += Tg * lamps_seen(S, o, d, h.ok ? h.t : INFINITY, spread, tmin, lamps);
#elif defined(ZN_BEND)
        if (lamps) Lb += Tg * lamps_seen(S, o, d, h.ok ? h.t : INFINITY, spread, tmin);
#endif
        if (!h.ok) return DONE(Tg * ((fl(*S.F) & F_GLOSSY_SKY) ? sky_cam(S, sky, d) : sky_light(S, skyl, d)));
        s = surface(S, h, d, cone0 + h.t, Look{ (cone0 + h.t) * S.F->pixel_angle + h.t * spread, float4(eye, 1.0f) });
#ifdef ZN_BEND
        if (s.bend && s.transmission >= 0.5f) {
            // (one way on, the one that carries more, for both)
            Tg *= beer(s, h.front, h.t);
            if (g >= 11 || max3(Tg.x, Tg.y, Tg.z) < 1e-3f) return DONE(Tg * ((fl(*S.F) & F_CACHE) ? cache_at(S, h.inst, h.prim, h.bary, h.front) / PI : sky_light(S, skyl, d)));
            Bent b = bend_at(s, h.front, d, float2(0.0f), true, uint2(0u)); bool up = max3(b.r.x, b.r.y, b.r.z) > max3(b.t.x, b.t.y, b.t.z);
            float3 c = up ? b.r : b.t; Tg *= (s.gflags & MF_NO_MIRROR) ? c : c / max(up ? fresnel_dielectric(dot(s.N, d), h.front ? s.ior : 1.0f / s.ior) : 1.0f - fresnel_dielectric(dot(s.N, d), h.front ? s.ior : 1.0f / s.ior), 0.4f);
            float e = 1e-4f + 2e-6f * length(s.P); cone0 += h.t; lamps = lamps || spread < 0.002f; spread += b.half_w;      // (a rough mirror's 16 rays would show a lamp in the glass 16 times)
            d = up ? b.R : b.D; o = up ? s.P + s.Ng * e : s.P - s.Ng * e; tmin = 0.0f;
            continue;
        }
#endif
        if (s.transmission < 0.5f || g >= 7) break;
        float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0;
        Tg *= s.transmission * (1.0f - f0) * s.base;
        tmin = h.t * 1.00002f + 1e-5f;
    }
    if (s.graph) Tg /= max(1.0f - max3(s.behind.x, s.behind.y, s.behind.z), 0.5f);   // taken as solid (coverage above 0.5): undo its weight
    float3 diff = s.bsdf * bounce_albedo(S, s, d) / PI;
    h = lit_face(as, S, h, d);
    float3 E = (fl(*S.F) & F_CACHE) ? cache_at(S, h.inst, h.prim, h.bary, h.front) : S.F->ambient.rgb * PI;
    float eps = 1e-4f + 2e-6f * length(s.P);
    // The lamps' light in a reflection comes from the cache (one lookup; before, a shadow ray to every lamp)
    if (S.F->nlights > 0u) {
        if ((fl(*S.F) & F_CACHE) && !(fl(*S.F) & F_LAMPS_ALL)) {
            Corners q = cache_corners(S, h.inst, h.prim, h.bary, h.front);
            float3 e = float3(0.0f), e1 = float3(0.0f); float sv = 0.0f, sw = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float3 v = float3(S.esun[q.k[c]].rgb);
                float vw = q.w[c] * fmod(float(S.cache[q.k[c]].w), 2.0f);
                e += vw * v; sv += vw; e1 += q.w[c] * v; sw += q.w[c];
            }
            E += sv > 1e-7f ? e / sv : e1 / max(sw, 1e-7f);
#ifdef ZN_DIRECT_LAMPS
            // (a lamp that throws no light on is not in the stored light: asked itself, or what a mirror shows would lack it)
            for (uint li = 0; li < S.F->nlights; ++li) if (S.lights[li].p.x < -1.5f) { float3 Ld; float so; E += light_irr(as, S, S.lights[li], s.P, s.N, s.Ng, eps, lu, Ld, so); }
#endif
        } else for (uint li = 0; li < S.F->nlights; ++li) if (S.lights[li].p.z < 0.5f) { float3 Ld; float so; E += light_irr(as, S, S.lights[li], s.P, s.N, s.Ng, eps, lu, Ld, so); }
    }
    float3 L = s.emission + diff * E;
    if (fl(*S.F) & F_SUN) {
        float NoL = dot(s.N, sun_dir);
        if (NoL > 0.0f && dot(s.Ng, sun_dir) > 0.0f) {
            float3 c = diff * S.F->sun_irr.rgb * NoL, from = s.P + s.Ng * eps;
            if (sun) { sun->o = from; sun->c = Tg * c; sun->on = true; }
            else L += c * transmittance(as, S, from, sun_dir, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
        }
    }
    return DONE(Tg * L);
    #undef DONE
}

// ZN_NO_MORE: no surface of the scene can be a rough mirror (`src/mirrors.rs`): what is done for them falls away
#ifdef ZN_NO_MORE
#define MORE_ON false
#else
#define MORE_ON true
#endif
#ifndef MORE_AR
#define MORE_AR 0.004f       // a mirror lobe wide enough for more rays (roughness 0.063)
#endif
#ifndef MORE_RAYS
#define MORE_RAYS 32u        // so many (or 64) where the neighbours do not help
#endif
inline float3 view_transform(constant Frame& F, texture3d<float> lut, float3 acc) {
    float3 c = max(acc, 0.0f);
    float3 sh;
    if (F.shaper.x == 1.0f) sh = (log2(max(c, 1e-10f) / F.shaper.w) - F.shaper.y) / (F.shaper.z - F.shaper.y);
    else if (F.shaper.x == 0.0f) sh = (c - F.shaper.y) / (F.shaper.z - F.shaper.y);
    else { c = saturate(c); sh = select(1.055f * pow(c, 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f); }
    sh = saturate(sh);
    float3 disp = sh;
    if (fl(F) & F_LUT) disp = lut.sample(smp_clamp, (sh * (F.lut_n - 1.0f) + 0.5f) / F.lut_n).rgb;
    return saturate(disp);
}

Hit vis_hit(thread const Scn& S, uint2 id, float3 o, float3 d);
Hit vis_geom(thread const Scn& S, uint2 id, float3 o, float3 d, thread float3& Ng);
#define F_VIS 131072u        // depth 0 comes from the rasterized visibility buffer (texture 3)

#ifdef ZN_SOFT      // (its number: the scene's lamps)
#define SOFT_N uint(ZN_SOFT)
// Where a lamp is seen in part, 64 points of it, four for each sample, instead of 16: 16 give a large lamp's shadow 16 steps. The same 64 in every pixel and picture
// (an R2 sequence), so what is left of the steps stays where it is on the wall and nothing crawls
inline float2 soft_point(uint k) { return fract((float(k) + 0.5f) * float2(0.7548776662f, 0.5698402910f)); }
inline float3 soft_rays(uint si, float3 o, GLight l, instance_acceleration_structure as, thread const Scn& S) {
    float3 sum = 0.0f, tg;
    for (uint j = 0; j < 4u; ++j) {
        light_target(l, o, soft_point(si + 16u * j), tg);
        float3 dv = tg - o; float dist = length(dv);
        sum += dist > 1e-6f ? transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP) : float3(1.0f);
    }
    return 0.25f * sum;
}
#endif
// lamps seen from one surface of a pixel in the n samples so far: on = the same visibility T every time (1, or a pane's), off =
// blocked every time
struct LampSeen { uint inst; float3 P, N; uint on, off, n; half3 T[16]; };
inline bool same_T(float3 a, float3 b) { float3 d = abs(a - b); return max3(d.x, d.y, d.z) <= 0.01f; }
inline bool same_plane(float3 P, float3 N, float3 P0, float3 N0) { return dot(N, N0) > 0.98f && abs(dot(P - P0, N0)) <= 0.1f * length(P - P0) + 1e-4f; }

// one pixel, every sample shaded in full (`render` and, for the pixels the quick pass gives back, `render_list`)
// a: everything but the sun and the lamps kept beside it; b: the sun's light without its shadow (layers: the colour on the screen);
// c: up to six lamps' light without its shadow (.w: what is known of the shadow), ids: their numbers, 5 bits each (31: none)
#define Q_KEPT 6u      // lamps whose light a pixel keeps apart from the rest, by whose shadows it may yet change
struct QPix { float4 a, b; half4 c[Q_KEPT]; uint ids, rays, sun, pad; };       // ids: the lamps, 5 bits each (31: none); rays: what `quick_shade` knows of their rays, 5 bits each; sun: 1 + how many of the four see it (0: not known)
struct Four { thread const uint* si; float3 sum, lo, hi; uint hash; bool even; bool one, sun; float3 sc, o, N; uint inst, lon, loff; };   // (lon, loff: lamps known to be seen, or not to count, at its first hit; one: a single sample; its sun light is left to the caller)     // four samples only, and how they agree
inline uint nth_bit(uint m, uint k) { for (; k > 0u; --k) m &= m - 1u; return ctz(m); }
