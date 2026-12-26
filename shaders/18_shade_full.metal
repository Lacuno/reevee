// `shade_full` is the reference: one pixel, each of its samples worked out completely, through all panes, with every shadow and mirror ray. The faster kernels below must look like it.
// Whole pictures take this way with another number of samples than 16, lens blur, more than 31 lamps or --shade-all; else only single pixels do, one sample a thread. In: a pixel. Out: its colour.

// NS = how many samples one call shades at most (16: `render`, four null; 4: `quick_layers`; 1: `render_list`, one
// sample a thread). The compiler then knows `four` and `one`, leaves out what the caller never reaches, and the per-sample arrays are as long as needed.
template <int NS>
void shade_full(uint2 gid, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, device const GLight* lights,
                device uchar4* out8, device float4* outf, device float4* accum, texture2d<float> sky, texture2d<float> skyl, texture3d<float> lut, texture2d_array<uint> vis, thread Four* four = nullptr) {
    uint many = F.nsamples;
    uint pi = gid.y * F.width + gid.x;
    float3 acc = float3(0.0f);
    // The sun's penumbra: the first hits' sun light is kept aside (unshadowed), then one test ray per sample goes
    // to the sun's rim, 16 points round it (a chord between two misses at most 0.2 % of the disc). All test rays agree: fully lit or fully shaded, done. Else the pixel is in a
    // penumbra (or on an edge): 4 more rays per sample, 64 directions in all. The directions are the same for every
    // pixel, so nothing crawls, and 64 steps are below one 8-bit level each on roof tiles.
    if (NS == 16) four = nullptr;
    float3 sc[NS], so3[NS], stT[NS]; uint sidx[NS]; uint sI[NS]; float3 sN[NS]; uint sn = 0;
    // The lamps' shadows at the first hits: a pixel whose samples lie on one even surface tests each lamp with five rays,
    // from samples spread over the pixel to the lamp's corners and middle.
    // All free, or all blocked where the light cache says so too: no more rays to that lamp. Else, and on every edge: one ray per sample, as before.
    // Surfaces behind a layer or beside an edge learn the same from their first five samples (render.rs puts those first whose
    // points lie nearest the lamps' corners and middle).
    LampSeen seen[3]; uint met[3] = { 0u, 0u, 0u }, nseen = 0u;
#ifdef ZN_SOFT
    // the first matt surface of each sample: its place, the lamps' light on it without shadow and what one ray to each found, by surface (LampSeen's number)
    // (small numbers: with 2.5 KB a thread instead of 0.6 the room took a third longer)
    // (16 samples at a time, as the sun's; with more samples a pixel the arrays were written past their end and the picture was noise)
    packed_float3 fo[NS]; packed_half3 fW[NS * SOFT_N]; uint fT[NS * SOFT_N]; uchar fg[NS];
    for (uint k = 0; k < uint(NS); ++k) fg[k] = 9;
#endif
    uint lit = 0u;       // lamps seen although the cache calls them blocked
    half3 lamp_T[16];
    uint lamp_off = 0u, lamp_on = 0u, lamp_inst = 0xffffffffu;
    float3 lamp_P = float3(0.0f), lamp_N = float3(0.0f);
    if (!four && (fl(F) & F_VIS) && F.nlights > 0u && many >= 8u && !(fl(F) & (F_LAMPS_ALL | F_DBG_TRAVERSAL | F_DBG_PRIMARY | F_SHOW_CACHE))) {
        float3 tp[5]; bool even = true; uint bl = 0u;
        for (uint k = 0; k < 5u && even; ++k) {
            uint si = k * (F.nsamples - 1u) / 4u;
            constant SampleP& sp = SP[si];
            float2 px = float2(gid) + 0.5f + sp.jit.xy;
            float3 d = normalize(sp.cam_fwd.xyz + (px.x / float(F.width) - 0.5f) * sp.cam_x.xyz + (0.5f - px.y / float(F.height)) * sp.cam_y.xyz), Ng = float3(0.0f);
            Hit h = vis_geom(S, vis.read(gid, si).xy, sp.cam_pos.xyz, d, Ng);
            if (!h.ok) { even = false; break; }
            float3 P = sp.cam_pos.xyz + d * h.t;
            if (k == 0u) { lamp_inst = h.inst; lamp_P = P; lamp_N = Ng; bl = lamps_blocked(S, lit_face(as, S, h, d)); }
            else even = h.inst == lamp_inst && same_plane(P, Ng, lamp_P, lamp_N);
            tp[k] = P + Ng * (1e-4f + 2e-6f * length(P));
        }
        if (!even) lamp_inst = 0xffffffffu;
        else for (uint li = 0; li < min(F.nlights, 16u); ++li) {
            GLight l = lights[li];
            if (l.p.z > 0.5f || l.u.w < 0.5f || (lamp_type(l) < 1.5f && dot(lamp_P - l.c.xyz, l.nl.xyz) <= 0.0f)) continue;
            bool hint = li < 16u && ((bl >> li) & 1u);
            bool off = hint, on = true; float3 T0 = float3(0.0f);    // (five blocked rays alone are no proof: a slit may show the lamp's middle)
            for (uint k = 0; k < 5u && (off || on); ++k) {
                float3 o = tp[k], target;
                light_target(l, o, LAMP_PTS[k], target);
                float3 dv = target - o; float dist = length(dv);
                float3 T = dist > 1e-6f ? transmittance(as, S, o, dv / dist, dist * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP) : float3(1.0f);
                off = off && max3(T.x, T.y, T.z) <= 1e-3f; if (k == 0u) T0 = T; else on = on && same_T(T, T0);
            }
            if (off) lamp_off |= 1u << li; else if (on && !(fl(F) & F_ONCE) && max3(T0.x, T0.y, T0.z) > 1e-3f) { lamp_on |= 1u << li; lamp_T[li] = half3(T0); }
        }
    }
    if (four) { four->lo = 1e9f; four->hi = -1e9f; four->hash = 0u; four->even = true; }
    bool one = NS == 1;
    uint nrun = one ? 1u : four ? 4u : many;
    for (uint run = 0; run < nrun; ++run) {
        uint si = four ? four->si[run] : run, trail = 1u;
        constant SampleP& sp = SP[si];
        uint sn0 = sn;
        bool check = si % 6u == 0u;      // (four samples: the first asks the lamps the light cache calls blocked, and the others where it sees one)
        float2 px = float2(gid) + 0.5f + sp.jit.xy;
        float sx = px.x / float(F.width) - 0.5f, sy = 0.5f - px.y / float(F.height);
        float3 d = normalize(sp.cam_fwd.xyz + sx * sp.cam_x.xyz + sy * sp.cam_y.xyz);
        float3 o = sp.cam_pos.xyz;
        if (sp.lens.w > 0.0f) {      // thin lens: aim at the focus plane through a point on the aperture
            float3 fp = o + d * (sp.lens.w / max(dot(d, sp.cam_z.xyz), 1e-4f));
            o += sp.lens.xyz;
            d = normalize(fp - o);
        }
        // (four samples only: each pixel of a 2 x 2 block looks at other parts of the sun and of the lamps, so that a step shows)
        uint sh = four && !one ? 4u * run + (gid.x & 1u) + 2u * (gid.y & 1u) : si;
        float3 sun_dir = SP[sh].sun.xyz;
        float3 L = float3(0.0f), T = float3(1.0f);
        float tmin = F.clip_start, cone0 = 0.0f, first_t = -1.0f;
        bool first_haze = false;
#ifdef ZN_BEND
        bool bent = false; float fat = 0.0f;      // (its way was bent; how wide rough glass has made it)
#endif
        uint in_pane = 0xffffffffu;
        float3 mN = 0.0f, mP = 0.0f, mL = 0.0f; float mr = -1.0f, mfar = 0.0f;      // The last pane's mirror image
        if (fl(F) & F_DBG_TRAVERSAL) {
            Hit h = (fl(F) & F_VIS) ? vis_hit(S, vis.read(gid, si).xy, o, d) : trace_closest(as, S, o, d, tmin, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.0f);
            acc += h.ok ? float3(fract(h.t)) : float3(0.0f);
            continue;
        }
        for (int depth = 0; depth < 16; ++depth) {
            Hit h = (depth == 0 && (fl(F) & F_VIS)) ? vis_hit(S, vis.read(gid, si).xy, o, d) : trace_closest(as, S, o, d, tmin, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.0f);
            if (four) trail = trail * 2654435761u + (h.ok ? h.inst + 2u : 1u) * (h.front ? 1u : 3u);
#ifdef ZN_BEND
            if (bent) L += T * lamps_seen(S, o, d, h.ok ? h.t : INFINITY, fat);
#endif
            if (!h.ok) { L += T * sky_cam(S, sky, d); break; }
            if ((fl(F) & F_DBG_ID) && si == 0u && depth == 0) outf[pi] = float4(float(h.inst), float(h.prim), h.t, 1.0f);
            float cone = cone0 + h.t;
#ifdef ZN_BEND
            cone += h.t * fat / F.pixel_angle;
#endif
            Surf s = surface(S, h, d, cone, Look{ cone * F.pixel_angle, float4(sp.cam_pos.xyz, 1.0f) });
#ifdef ZN_BEND
            if (s.bend) T *= beer(s, h.front, h.t);
#endif
            if (first_t < 0.0f) { first_t = cone; first_haze = s.haze; }
            float a = h.cov;
            float3 V = -d;
            float3 Nm = shine_normal(s.N, s.Ng, d); float NoV = max(dot(Nm, V), 1e-4f);
            float3 behind = s.graph ? s.behind : float3(1.0f - a);     // what goes straight through, coloured
            if (s.graph) a = 1.0f;             // a graph's closures carry their weights
            if (s.lobe == LOBE_GLOSSY) {
                // leaving a pane that was entered in front of it: the light mirrored between its two faces, summed
                // (parallel faces: 1 + r^2 + r^4 ..., r the glossy reflection inside)
                if (!h.front && in_pane == h.inst) {
                    float r = max3(s.base.x, s.base.y, s.base.z), k = 1.0f / max(1.0f - r * r, 0.05f);
                    behind *= k; s.base *= behind;    // what is mirrored up leaves through the front face
                    in_pane = 0xffffffffu;
                } else in_pane = h.front ? h.inst : 0xffffffffu;
            }
            float3 Ts = T * a;                 // this layer's share; `behind` of T goes on behind it
            float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec;
            float3 f0 = mix(float3(f0d), s.base, s.metallic), f90 = float3(1.0f);
            float2 eb = env_brdf(S, NoV, s.rough);
            float3 Es = spec_albedo(f0, eb), msg = ms_gain(f0, eb);
            float dspec = 1.0f - spec_albedo(float3(f0d), eb).x;
            if (s.lobe != LOBE_PRINCIPLED) {   // Glossy: the colour at every angle; Diffuse: no highlight at all
                f90 = f0; Es = f0; msg = float3(1.0f / max(eb.x + eb.y, 0.05f)); dspec = 1.0f;
            }
            float opaque = 1.0f - s.transmission;
            float3 diffw = s.base * (1.0f - s.metallic) * opaque * dspec;
            float eps = 1e-4f + 2e-6f * length(s.P);
            L += Ts * s.emission;
            float3 Tb = Ts * s.bsdf;           // the BSDF's share (emission and transparency are the rest)
            if (fl(F) & F_DBG_PRIMARY) { L += T * s.base; break; }
            if (fl(F) & F_SHOW_CACHE) { Hit c = lit_face(as, S, h, d); L += T * ((fl(F) & F_CACHE) ? cache_at(S, c.inst, c.prim, c.bary, c.front) : 0.0f) / PI; break; }
            if (fl(F) & F_SUN) {
                float NoL = dot(s.N, sun_dir);
                bool seen_sun = NoL > 0.0f && dot(s.Ng, sun_dir) > 0.0f;
#ifdef ZN_BEND
                if (s.bend && !h.front) seen_sun = false;
#endif
                if (seen_sun && (fl(F) & F_ONCE)) {        // A pane glints only near the mirror direction: no ray for less than a tenth of a level
                    float rs = max(s.rough, 0.08f);
                    float3 c = Tb * F.sun_irr.rgb * NoL * (diffw / PI + opaque * msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90) + s.transmission * ggx_spec(s.N, V, sun_dir, rs, float3(f0d)));
                    seen_sun = max3(c.x, c.y, c.z) > 1e-4f;
                }
                if (seen_sun) {
                    bool pen = depth == 0 && !(fl(F) & (F_DBG_NOSHADOW | F_SUN16));
                    float3 Tsh = (fl(F) & F_DBG_NOSHADOW) ? float3(1.0f) : (pen ? float3(1.0f) : transmittance(as, S, s.P + s.Ng * eps, sun_dir, INFINITY, M_SH_OPAQUE, M_SH_TRANSP));
                    if (pen) {
                        float rs = max(s.rough, 0.08f);
                        float3 brdf = diffw / PI + opaque * msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90);
                        if (s.transmission > 0.0f) brdf += s.transmission * ggx_spec(s.N, V, sun_dir, rs, float3(f0d));
                        sc[sn] = Tb * F.sun_irr.rgb * NoL * brdf; so3[sn] = s.P + s.Ng * eps; sidx[sn] = si; sI[sn] = h.inst; sN[sn] = s.Ng; sn++;
                        Tsh = float3(0.0f);
                    }
                    if (max3(Tsh.x, Tsh.y, Tsh.z) > 0.0f) {
                        float rs = max(s.rough, 0.08f);
                        float3 brdf = diffw / PI + opaque * msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90);
                        if (s.transmission > 0.0f) brdf += s.transmission * ggx_spec(s.N, V, sun_dir, rs, float3(f0d));   // the sun's glint on glass
                        L += Tb * F.sun_irr.rgb * Tsh * NoL * brdf;
                    }
                }
            }
            Hit hc = lit_face(as, S, h, d);
            float3 E = (fl(F) & F_CACHE) ? cache_at(S, hc.inst, hc.prim, hc.bary, hc.front) : F.ambient.rgb * PI;
            E *= sky_share(s.N, s.Ng);
            float3 El = float3(0.0f);
            // the lamps' classes hold for the samples on the tested surface; behind a layer, the cache's blocked lamps are left out
            bool known = depth == 0 && h.inst == lamp_inst && same_plane(s.P, s.Ng, lamp_P, lamp_N);
            uint bl = 0u, off = lamp_off, on = known ? lamp_on : 0u, m = 3u, ms = 3u;
            if (!known && F.nlights > 0u) {
                bl = lamps_blocked(S, hc);
                off = check ? 0u : bl & ~lit;
                if (!(fl(F) & F_LAMPS_ALL)) {
                    for (m = 0u; m < nseen && !(seen[m].inst == h.inst && same_plane(s.P, s.Ng, seen[m].P, seen[m].N)); ++m) {}
                    if (m == nseen && nseen < 3u) seen[nseen++] = LampSeen{ h.inst, s.P, s.Ng, 0u, 0xffffffffu, 0u, {} };
#ifdef ZN_SOFT
                    if (NS == 16 && fg[si & 15u] == 9u) {} else
#endif
                    if (m < 3u && seen[m].n >= 5u) { on = (fl(F) & F_ONCE) ? 0u : seen[m].on; off = seen[m].off & bl; ms = m; m = 3u; }
                }
            }
            // (a layer that shows less than 1/300 of its colour, a ghost before it fades in, is not lit by the lamps)
            float3 wd = Tb * max(diffw, Es);
#ifdef ZN_SOFT
            bool keep = NS == 16 && fg[si & 15u] == 9u && max3(diffw.x, diffw.y, diffw.z) > 0.0f; uint grp = m;
            if (keep) { fg[si & 15u] = uchar(grp); fo[si & 15u] = s.P + s.Ng * eps; for (uint k = 0; k < SOFT_N; ++k) fT[(si & 15u) * SOFT_N + k] = 0u; }
#endif
            uint n_on = one && depth == 0 ? four->lon : 0u, n_off = one && depth == 0 ? four->loff : 0u;
            for (uint li = 0; li < (max3(wd.x, wd.y, wd.z) > 0.003f || (fl(F) & F_LAMPS_ALL) ? F.nlights : 0u); ++li) {
                if (lights[li].p.z > 0.5f || (li < 16u && ((off >> li) & 1u) && !((n_on >> li) & 1u))) continue;   // in the cache, or no light from it here
                // (only point lamps glint; a mirror or a pane without a diffuse part gets nothing from the others)
                if ((fl(F) & F_ONCE) && lamp_type(lights[li]) < 1.5f && max3(diffw.x, diffw.y, diffw.z) <= 0.0f) continue;
                if ((n_off >> li) & 1u) continue;
                float3 Ld; float so; float3 vis;
                bool nb = (n_on >> li) & 1u, have = nb || (li < 16u && ((on >> li) & 1u));
                float3 e = light_irr(as, S, lights[li], s.P, s.N, s.Ng, eps, SP[sh].lsmp.xy, Ld, so, nb ? float3(1.0f) : have ? float3(ms < 3u ? seen[ms].T[li] : lamp_T[li]) : float3(-1.0f), vis);
                if (m < 3u && li < 16u && vis.x >= 0.0f) {
                    uint bit = 1u << li; bool lit_now = max3(vis.x, vis.y, vis.z) > 1e-3f;
                    if (lit_now) seen[m].off &= ~bit;
                    if (!((met[m] >> li) & 1u)) { met[m] |= bit; seen[m].T[li] = half3(vis); if (lit_now) seen[m].on |= bit; }
                    else if (!same_T(vis, float3(seen[m].T[li]))) seen[m].on &= ~bit;
                }
                if (li < 16u && ((bl >> li) & 1u) && max3(e.x, e.y, e.z) > 0.0f) lit |= 1u << li;
#ifdef ZN_SOFT
                if (keep && li < SOFT_N && vis.x >= 0.0f) {
                    float3 Lq, vq; float sq; float3 u = min3(vis.x, vis.y, vis.z) > 0.01f ? e / vis : light_irr(as, S, lights[li], s.P, s.N, s.Ng, eps, float2(0.5f), Lq, sq, float3(1.0f), vq);
                    fT[(si & 15u) * SOFT_N + li] = pack_float_to_unorm4x8(float4(vis, 1.0f)); fW[(si & 15u) * SOFT_N + li] = half3(min(u * Tb * diffw / PI, 6e4f));
                }
#endif
                if (one && !nb && li < 16u && ((bl >> li) & 1u)) e *= 16.0f / 3.0f;      // a lamp the cache calls blocked: only samples 0, 6, 12 look
                El += e;
                if (so > 0.0f && opaque > 0.0f && max3(e.x, e.y, e.z) > 0.0f) L += Tb * opaque * msg * e * ggx_spec(s.N, V, Ld, max(s.rough, 0.08f), f0, f90);
            }
            if (m < 3u) seen[m].n++;
            L += Tb * diffw * (E + El) / PI;
            if (opaque > 0.0f && s.lobe != LOBE_DIFFUSE) {
                float3 Lenv;
                // A mirror image that counts less than 1/250 is not traced (the light around instead); one below 1/12 (paint,
                // plastic, brick seen from the front) in every second sample, for two
                float3 wr = Tb * opaque * Es * shine_cut(Nm, s.N, s.Ng); float wm = (fl(F) & F_LAMPS_ALL) ? 1.0f : max3(wr.x, wr.y, wr.z), two = 1.0f;
                if (s.rough < F.spec_rough_trace && wm < 0.08f && wm > 0.004f && many >= 8u && (!four || one)) two = (si & 1u) ? 0.0f : 2.0f;
                if (two == 0.0f) Lenv = float3(0.0f);
                else if (s.rough < F.spec_rough_trace && !(fl(F) & F_DBG_NOREFL) && wm > 0.004f) {
                    wr *= metal_cut(s, d);
                    // The faces of a window's panes mirror the same view: one ray for those a glass thickness apart, when it looks far (a gasket near by needs its own)
                    bool pane = s.lobe == LOBE_GLOSSY && (fl(F) & F_ONCE);
                    if (pane && mr == s.rough && dot(mN, s.N) > 0.99999f && length(s.P - mP) < min(0.012f, 0.001f * mfar)) Lenv = mL;
                    else {
                    float ar = max(s.rough * s.rough, 1e-4f);
                    float u1 = sp.jit.w, u2 = sp.sun.w;
                    float th = atan(ar * sqrt(u1 / max(1.0f - u1, 1e-6f))), ph = 2.0f * PI * u2;
                    float3 Hh = tangent_dir(Nm, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th)));
                    float3 R = reflect(d, Hh);
                    if (dot(R, s.Ng) <= 0.0f) R = reflect(d, Nm);
                    Lenv = shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, cone, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, 0.5f * ar, &mfar);
                    if (pane) { mN = s.N; mP = s.P; mr = s.rough; mL = Lenv; }
                    }
                } else {
                    Lenv = E / PI; wr = Tb * opaque * rough_albedo(S, s, d, f0, Es);
#ifdef ZN_LAMPSEE
                    L += Tb * opaque * msg * two * lamps_shine(as, S, s, V, eps, SP[sh].lsmp.xy, f0, f90);
#endif
                }
                L += wr * Lenv * two;
            }
            float3 Tn = T * behind;
            bool through = max3(behind.x, behind.y, behind.z) > 0.0f;
#ifdef ZN_BEND
            if (s.bend) {
                Bent b = bend_at(s, h.front, d, bend_u(si, many), fat > 0.0f, gid); float3 w = Tb * s.transmission, side = w * b.r;
                if (max3(b.t.x, b.t.y, b.t.z) > 0.0f || max3(behind.x, behind.y, behind.z) > 0.0f) {
                    if (max3(side.x, side.y, side.z) > 1e-3f) L += side * shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, b.R, cone, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, fat + b.half_w, nullptr, nullptr, true);
                    w *= b.t; o = s.P - s.Ng * eps;
                    if (max3(behind.x, behind.y, behind.z) > 0.0f) {      // (a half clear one: some samples go straight on)
                        float p = max3(w.x, w.y, w.z), q = max3(Tn.x, Tn.y, Tn.z); p /= max(p + q, 1e-6f);
                        if (fract(float(si) * 0.61803399f + 0.31f) < p) { d = b.D; Tn = w / p; } else Tn /= 1.0f - p;
                    } else { d = b.D; Tn = w; }
                } else { d = b.R; Tn = side; o = s.P + s.Ng * eps; }
                if (max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
                if (depth == 15) { L += Tn * E / PI; break; }      // (shut in: what light there is round it)
                fat += b.half_w; bent = true; T = Tn; tmin = 0.0f; cone0 = cone;
                continue;
            }
#endif
            if (s.transmission > 0.0f) {
                float Fr = fresnel_dielectric(NoV, s.ior);
                float3 R = reflect(d, Nm);
                if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.Ng);
                L += Tb * s.transmission * Fr * shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, cone, sun_dir, sp.lsmp.xy, sp.cam_pos.xyz, 0.0f);
                Tn += Tb * s.transmission * (1.0f - Fr) * s.base;
                through = true;
            }
            if (!through || max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
            T = Tn;
            // thin layers: go on straight behind this one
            o = s.P - s.Ng * eps; tmin = 0.0f; cone0 = cone;
        }
        if ((fl(F) & F_HAZE) && first_t > 0.0f && first_haze) {
            float fac = (1.0f - exp(-first_t / F.haze_dist)) * F.haze.w;
            L = mix(L, F.haze.rgb, fac);
            if (sn > sn0) sc[sn0] *= 1.0f - fac;
#ifdef ZN_SOFT
            if (NS == 16 && fg[si & 15u] != 9u) for (uint k = 0; k < SOFT_N; ++k) fW[(si & 15u) * SOFT_N + k] = half3(fW[(si & 15u) * SOFT_N + k]) * half(1.0f - fac);
#endif
        }
        if (!all(isfinite(L))) L = float3(0.0f);
        acc += L;
        if (four) {
            if (run == 0u) four->hash = trail; else if (four->hash != trail) four->even = false;
            four->lo = min(four->lo, L); four->hi = max(four->hi, L);
        }
        if (one) {
            four->sun = sn > 0u; four->sum = acc;
            if (sn > 0u) { four->sc = sc[0]; four->o = so3[0]; four->N = sN[0]; four->inst = sI[0]; }
            return;
        }
        if (sn > 0 && ((run & 15u) == 15u || run + 1 == nrun)) {
            float3 lo = float3(1e9f), hi = float3(-1e9f);
            for (uint k = 0; k < sn; ++k) {
                stT[k] = transmittance(as, S, so3[k], SP[four ? 4u * k + (gid.x & 1u) + 2u * (gid.y & 1u) : sidx[k]].sunt.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                lo = min(lo, stT[k]); hi = max(hi, stT[k]);
            }
            bool mixed = any(hi - lo > 0.02f) || (fl(F) & F_SUNREF);
            if (four) { if (mixed) four->even = false; mixed = false; }
            for (uint k = 0; k < sn; ++k) {
                float3 T = stT[k];
                if (mixed) {
                    T = float3(0.0f);
                    for (uint j = 0; j < 4; ++j) T += transmittance(as, S, so3[k], SP[sidx[k]].sun4[j].xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
                    T *= 0.25f;
                }
                float3 c = sc[k] * T;
                if (all(isfinite(c))) { acc += c; }
            }
            sn = 0;
        }
#ifdef ZN_SOFT
        // a lamp that some samples of a surface see and others do not: four more rays from each of them instead of the one
        if (NS == 16 && ((run & 15u) == 15u || run + 1 == nrun)) {
        uint nk = (run & 15u) + 1u, from = run + 1u - nk;
        for (uint li = 0; li < min(F.nlights, SOFT_N); ++li) {
            float lo[4] = { 9.0f, 9.0f, 9.0f, 9.0f }, hi[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
            for (uint k = 0; k < nk; ++k) if (fg[k] < 4 && fT[k * SOFT_N + li]) { float t = unpack_unorm4x8_to_float(fT[k * SOFT_N + li]).y; lo[fg[k]] = min(lo[fg[k]], t); hi[fg[k]] = max(hi[fg[k]], t); }
            for (uint k = 0; k < nk; ++k) {
                if (fg[k] > 3 || !fT[k * SOFT_N + li] || hi[fg[k]] - lo[fg[k]] < 0.02f) continue;
                float3 c = float3(half3(fW[k * SOFT_N + li])) * (soft_rays(from + k, float3(fo[k]), lights[li], as, S) - unpack_unorm4x8_to_float(fT[k * SOFT_N + li]).rgb);
                if (all(isfinite(c))) acc += c;
            }
        }
        for (uint k = 0; k < 16u; ++k) fg[k] = 9;
        }
#endif
    }
    if (four) { four->sum = acc / 4.0f; return; }
    if (fl(F) & F_ACCUM) { accum[pi] += float4(acc, 0.0f); return; }
    acc /= float(F.nsamples);
    if ((fl(F) & F_EXR) && !(fl(F) & F_DBG_ID)) outf[pi] = float4(acc, 1.0f);
    out8[pi] = uchar4(uchar3(rint(view_transform(F, lut, acc) * 255.0f)), 255);
}
