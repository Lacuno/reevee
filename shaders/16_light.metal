// Light that comes straight from a source: the sky by direction, the sun's and the lamps' highlights (GGX), and `light_irr`: what one lamp gives a place, with its shadow ray or, where
// the caller knows the shadow already, without. In: a place, its normal, a lamp. Out: light. Used by the pictures and by the light cache.

inline float3 sky_cam(thread const Scn& S, texture2d<float> sky, float3 d) {
    if (fl(*S.F) & F_SKY) return sky.sample(smp_clamp, equirect_uv(d)).rgb * S.F->sky_strength;
    if (fl(*S.F) & F_AMBIENT) return S.F->ambient.rgb;
    return float3(0.0f);
}
// what non-camera rays see when they leave the scene
inline float3 sky_light(thread const Scn& S, texture2d<float> skyl, float3 d) {
    if (fl(*S.F) & F_AMBIENT) return S.F->ambient.rgb;
    if (fl(*S.F) & F_SKY) return skyl.sample(smp_clamp, equirect_uv(d)).rgb * S.F->sky_strength;
    return float3(0.0f);
}

// The GGX lobe's directional albedo, split over f0: Es = f0 x + y (Karis' split sum), from a table integrated at startup
// (render.rs, dfg_table: 32 x 32 over NoV and roughness, height-correlated Smith, the shader's own D and Vis). the
// curve fit used before fell to 0 for rough surfaces seen at a flat angle (roughness 0.95, NoV 0.3: 0.010 where the
// integral with the lost multiple scattering is 0.03), which made the eave a third too dark against Cycles.
#define DFG_N 32
inline float2 env_brdf(thread const Scn& S, float NoV, float rough) {
    float x = saturate(NoV) * float(DFG_N) - 0.5f, y = saturate(rough) * float(DFG_N) - 0.5f;
    x = clamp(x, 0.0f, float(DFG_N - 1)); y = clamp(y, 0.0f, float(DFG_N - 1));
    uint i = min(uint(x), uint(DFG_N - 2)), j = min(uint(y), uint(DFG_N - 2));
    float fx = x - float(i), fy = y - float(j);
    device const float2* t = S.dfg + j * DFG_N + i;
    return mix(mix(t[0], t[1], fx), mix(t[DFG_N], t[DFG_N + 1], fx), fy);
}
// light that bounces between the microfacets (lost in the single-scattering lobe), as a factor on it: 1 + f0 (1 - E) / E
inline float3 ms_gain(float3 f0, float2 eb) { return 1.0f + f0 * (1.0f / max(eb.x + eb.y, 0.05f) - 1.0f); }
inline float3 spec_albedo(float3 f0, float2 eb) { return (f0 * eb.x + eb.y) * ms_gain(f0, eb); }
// The mirror share of a rough surface, where the light around it stands in for a mirror ray. A bump or normal map can turn the normal so far that the view
// would mirror into the surface: seen at such a flat angle the share grows many times too large (blue sky in a roof's grooves). As for metal in `surface`, the normal is turned
// back until the mirrored ray just clears the face, and what part of the lobe still points into the face is left out. A surface without a bump keeps its share exactly.
#ifndef ROUGH_CUT
#define ROUGH_CUT 0.3f
#endif
inline float3 rough_albedo(thread const Scn& S, thread const Surf& s, float3 d, float3 f0, float3 Es) {
    float c = dot(s.N, s.Ng);
#ifdef ROUGH_OFF     // (a test: the share as it was)
    return Es;
#endif
    if (c > 0.9999f) return Es;
    float3 N = shine_normal(s.N, s.Ng, d); c = dot(N, s.Ng);
    if (s.lobe == LOBE_PRINCIPLED) Es = min(Es, spec_albedo(f0, env_brdf(S, max(-dot(N, d), 1e-4f), s.rough)));
    return Es * (1.0f - ROUGH_CUT * sqrt(saturate(1.0f - c * c)));
}
inline float3 fresnel_schlick(float3 f0, float3 f90, float c) { float k = pow(1.0f - saturate(c), 5.0f); return f0 + (f90 - f0) * k; }
inline float3 ggx_spec(float3 N, float3 V, float3 L, float rough, float3 f0, float3 f90 = float3(1.0f)) {
    float a = max(rough * rough, 0.01f);
    float3 H = normalize(V + L);
    float NoH = saturate(dot(N, H)), NoV = max(dot(N, V), 1e-4f), NoL = max(dot(N, L), 1e-4f), VoH = saturate(dot(V, H));
    float a2 = a * a;
    float dd = NoH * NoH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (PI * dd * dd);
    float gv = NoL * sqrt(NoV * NoV * (1.0f - a2) + a2), gl = NoV * sqrt(NoL * NoL * (1.0f - a2) + a2);
    float Vis = 0.5f / max(gv + gl, 1e-6f);    // height-correlated Smith / (4 NoL NoV)
    return D * Vis * fresnel_schlick(f0, f90, VoH);
}
inline float3 tangent_dir(float3 N, float3 l) {
    float3 t = abs(N.z) < 0.999f ? normalize(cross(float3(0, 0, 1), N)) : float3(1, 0, 0);
    float3 b = cross(N, t);
    return normalize(t * l.x + b * l.y + N * l.z);
}
inline float2 concentric(float2 u) {
    float a = 2.0f * u.x - 1.0f, b = 2.0f * u.y - 1.0f;
    if (a == 0.0f && b == 0.0f) return float2(0.0f);
    float r, ph;
    if (abs(a) > abs(b)) { r = a; ph = (PI / 4.0f) * (b / a); } else { r = b; ph = PI / 2.0f - (PI / 4.0f) * (a / b); }
    return r * float2(cos(ph), sin(ph));
}

// irradiance at P (normal N) from a one-sided Lambertian polygon (no shadow), exact: the polygon's form factor
// after clipping it to the point's horizon, E = L / 2 * |sum_i theta_i (N . G_i)| (Lambert's polygon formula)
// EEVEE's light threshold reproduced (--light-threshold): l.p.w = influence radius R (0: none, physical)
inline float light_window(GLight l, float3 P) {
    if (l.p.w <= 0.0f) return 1.0f;
    float x = length_squared(P - l.c.xyz) / (l.p.w * l.p.w);
    float t = saturate(1.0f - x * x);
    return t * t;
}
// base: the light that is there without this lamp. a rectangle so far away or so faint that the sum over its corners and its middle taken as a point are the same
// to 1/1000 of that light needs no corners (0: always the corners)
float3 polygon_irradiance(float3 P, float3 N, GLight l, float base = 0.0f) {
    float3 dc = P - l.c.xyz;
    if (dot(dc, l.nl.xyz) <= 0.0f) return float3(0.0f);
    float win = light_window(l, P);
    if (win <= 0.0f) return float3(0.0f);
    if (base > 0.0f && lamp_type(l) < 0.5f) {
        float up = -dot(N, dc), rim = abs(dot(N, l.u.xyz)) + abs(dot(N, l.v.xyz));
        if (up + rim <= 0.0f) return float3(0.0f);
        if (up > rim) {       // (all of it above the surface's horizon)
            float uu = length_squared(l.u.xyz), vv = length_squared(l.v.xyz), d2 = length_squared(dc);
            float3 e = l.rad.rgb * (4.0f * sqrt(uu * vv) * up * dot(dc, l.nl.xyz) / (d2 * d2) * win);
            if (max3(e.x, e.y, e.z) * (uu + vv) < 0.001f * base * d2) return e;
        }
    }
    float3 q[8];
    int nq;
    if (lamp_type(l) < 0.5f) {
        nq = 4;
        q[0] = -dc - l.u.xyz - l.v.xyz; q[1] = -dc + l.u.xyz - l.v.xyz; q[2] = -dc + l.u.xyz + l.v.xyz; q[3] = -dc - l.u.xyz + l.v.xyz;
    } else {
        // a disk (or ellipse) as the regular octagon of the same area
        nq = 8;
        const float k = 1.0539150f;   // sqrt(pi / (2 sqrt 2)): an octagon of circumradius k has the ellipse's area
        for (int i = 0; i < 8; ++i) {
            float a = float(i) * (PI / 4.0f);
            q[i] = -dc + k * (cos(a) * l.u.xyz + sin(a) * l.v.xyz);
        }
    }
    float3 r[12];
    int n = 0;
    // The same sums with each corner's dot product and unit vector computed once, and no whole-number division
    float d0 = dot(N, q[0]), da = d0;
    for (int i = 0; i < nq; ++i) {
        bool last = i + 1 == nq;
        float3 a = q[i], b = q[last ? 0 : i + 1];
        float db = last ? d0 : dot(N, b);
        if (da >= 0.0f) r[n++] = a;
        if ((da >= 0.0f) != (db >= 0.0f)) r[n++] = a + (b - a) * (da / (da - db));
        da = db;
    }
    if (n < 3) return float3(0.0f);
    float sum = 0.0f;
    float3 a0 = normalize(r[0]), a = a0;
    for (int i = 0; i < n; ++i) {
        float3 b = i + 1 == n ? a0 : normalize(r[i + 1]);
        float3 g = cross(a, b);
        float gl = length(g);
        if (gl > 1e-7f) sum += acos(clamp(dot(a, b), -1.0f, 1.0f)) * dot(N, g / gl);
        a = b;
    }
    return l.rad.rgb * (0.5f * abs(sum) * win);
}

// a lamp's corners and its middle, just inside
constant float2 LAMP_PTS[5] = { float2(0.03f, 0.03f), float2(0.97f, 0.97f), float2(0.03f, 0.97f), float2(0.97f, 0.03f), float2(0.5f, 0.5f) };
// the point of light l that a shadow ray from P aims at, for the 2D point u
inline void light_target(GLight l, float3 P, float2 u, thread float3& target) {
    if (lamp_type(l) < 1.5f) {
        float2 c = 2.0f * u - 1.0f;
        if (lamp_type(l) > 0.5f) c = concentric(u);
        target = l.c.xyz + c.x * l.u.xyz + c.y * l.v.xyz;
        return;
    }
    target = l.c.xyz;
    if (l.v.w > 0.0f) {
        float3 L = normalize(l.c.xyz - P);
        float3 t = abs(L.z) < 0.999f ? normalize(cross(float3(0, 0, 1), L)) : float3(1, 0, 0);
        float2 c = concentric(u) * l.v.w;
        target += t * c.x + cross(L, t) * c.y;
    }
}

// Direct irradiance at P from light l (diffuse), with its shadow when the light casts one. u = this sample's 2D
// point (the same for every pixel). Area: the exact unshadowed form factor times the visibility of one point on the
// light (the ratio estimator: exact where nothing blocks it). Point/spot: I cos / r^2, shadow ray to a point of the
// sphere. Ldir/Lint return the direction and the radiometric factor for the specular term (point and spot only).
float3 light_irr(instance_acceleration_structure as, thread const Scn& S, GLight l, float3 P, float3 N, float3 Ng, float eps, float2 u, thread float3& Ldir, thread float& spec_ok, float3 known, thread float3& vis, float base = 0.0f) {
    vis = float3(-1.0f);    // (nothing traced)
    spec_ok = 0.0f;
    float type = lamp_type(l);
    float3 E;
    float3 target;
    if (type < 1.5f) {
        E = polygon_irradiance(P, N, l, base);
        if (max3(E.x, E.y, E.z) <= 0.0f || l.u.w < 0.5f) return E;
    } else {
        float3 dl = l.c.xyz - P;
        float r2 = max(dot(dl, dl), 1e-8f);
        float3 L = dl * rsqrt(r2);
        float cosN = dot(N, L);
        if (cosN <= 0.0f || dot(Ng, L) <= 0.0f) return float3(0.0f);
        float m = 1.0f;
        if (type > 2.5f) {   // spot: cone with a smooth edge (blend)
            float ca = dot(-L, l.nl.xyz);
            if (any(l.u.xyz != 0.0f)) ca *= rsqrt(max(ca * ca + dot(L, l.u.xyz) * dot(L, l.u.xyz) + dot(L, l.v.xyz) * dot(L, l.v.xyz), 1e-12f));   // (stretched: an ellipse)
            if (ca <= l.nl.w) return float3(0.0f);
            if (l.rad.w > 0.0f) m = smoothstep(0.0f, 1.0f, (ca - l.nl.w) / l.rad.w);
        }
        E = l.rad.rgb * (m * cosN / r2 * light_window(l, P));
        Ldir = L; spec_ok = 1.0f;
        if (l.u.w < 0.5f) return E;
    }
    if (known.x >= 0.0f) return E * known;      // (its visibility is known: no ray)
    light_target(l, P, u, target);
    float3 o = P + Ng * eps;
    float3 dv = target - o;
    float dist = length(dv);
    if (dist <= 1e-6f) return E;
    float3 T = transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP);
    vis = T;
    return E * T;
}
inline float3 light_irr(instance_acceleration_structure as, thread const Scn& S, GLight l, float3 P, float3 N, float3 Ng, float eps, float2 u, thread float3& Ldir, thread float& spec_ok) {
    float3 vis;
    return light_irr(as, S, l, P, N, Ng, eps, u, Ldir, spec_ok, float3(-1.0f), vis);
}

#ifdef ZN_LAMPSEE
// the shine of `lamp_mirrored` lamps on a surface too rough for a mirror ray: four points of the lamp, a shadow ray to one of them. (A lamp kept in the light cache is part of
// `Lenv` there and left out here; smoother surfaces see the lamp with their mirror ray: no light twice)
float3 lamps_shine(instance_acceleration_structure as, thread const Scn& S, thread const Surf& s, float3 V, float eps, float2 u, float3 f0, float3 f90) {
    float3 L = 0.0f, o = s.P + s.Ng * eps;
    for (uint i = 0; i < S.F->nlights; ++i) {
        GLight l = S.lights[i]; if (!lamp_mirrored(l) || l.p.z > 0.5f) continue;
        float3 c = 0.0f, to = 0.0f;
        for (uint k = 0; k < 4u; ++k) {
            float3 t; light_target(l, s.P, fract(u + float2(k & 1u, k >> 1) * 0.5f), t); if (k == 0u) to = t;
            float3 dv = t - s.P; float r2 = max(dot(dv, dv), 1e-8f); dv *= rsqrt(r2); float cn = dot(s.N, dv), cl = -dot(dv, l.nl.xyz);
            if (cn > 0.0f && cl > 0.0f && dot(s.Ng, dv) > 0.0f) c += ggx_spec(s.N, V, dv, s.rough, f0, f90) * (cn * cl / r2);
        }
        c *= 0.25f * l.p.y * l.rad.rgb; if (max3(c.x, c.y, c.z) < 1e-4f) continue;
        if (l.u.w > 0.5f) { float3 dv = to - o; float r = max(length(dv), 1e-6f); c *= transmittance(as, S, o, dv / r, r * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP); }
        L += c;
    }
    return L;
}
#endif
