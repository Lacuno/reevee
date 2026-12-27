// Edge pixels: several surfaces in one pixel. `lean_plan` groups the pixel's 16 visibility samples by surface and picks one to four of each group, `lean_shade1` shades those, `lean_shade2` the
// ones a second look asks for. In: the list of such pixels. Out: a colour for each sample shaded; its shadow and mirror rays go to the lists of file 21.

#if ZN_PART != 2
// ------------------------------------------------------------------------------------- --lean: shade each different surface of a pixel, not each sample
// For the pixels `render_list` shades 16 times. The raster's 16 visibility samples say which surfaces a pixel shows and how much of each. `lean_plan` picks one to four samples a
// surface, `lean_shade` shades those (one thread each), `lean_look` weighs each surface's mean with its share of the 16. Where a surface's samples differ by so much that
// it would show, it gets more of them, or all: a second `lean_shade`, then `lean_join`. A pane is one surface; what differs behind it decides in the same way, and the
// four samples `quick_layers` has taken count.
// lean(F) (--debug lean-N leaves one out): 1 a wide lamp penumbra from the 3 x 3 pixels' own rays, 2 these kernels instead of `render_list`, 4 the light behind a pane apart
// from its shadows, 8 `quick_shade`'s rays kept for the lamps' and the sun's penumbra, 16 mirror rays pass panes without stopping, 32 one ray a lamp first (`lean_pre`)
// (room for every pixel of the picture. With a limit the rest would go through `render_list`, and as the list's order is the threads', which ones would differ from run to run)
struct LPlan { uint2 lead; uint mask, info; };       // lead: each sample's leader (4 bits); mask: samples of the first round, << 16 of the second; info: 1 behind a pane with four samples known

// what the pixel's even neighbours know of the lamps (the sun is always asked: a contact shadow beside a post), for a face at least two of them show
void l_neighbours(uint2 gid, constant Frame& F, uint inst, uint key, device const uint4* qs, device const uint* qi, thread uint& lon, thread uint& loff) {
    uint n = 0u; lon = 0xffffffffu; loff = 0xffffffffu;
    for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x); uint4 t = qs[k];
        if (!(t.x & Q_VALID) || (t.x & (Q_LAYER | Q_DONE)) || qi[k] != inst || (t.x >> 16) != (key >> 16)) continue;
        n++; lon &= t.y & ~t.z & ~t.w; loff &= ~t.y & ~t.w;
    }
    if (n < 2u) { lon = 0u; loff = 0u; }
}

// one sample, all of it (LATE: its shadow rays and mirror images are left for later, in q)
template <bool LATE> float3 lean_sample(uint2 gid, uint si, uint sh, thread uint& trail, thread float3* sunp, thread float4* mir, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, device const GLight* lights, texture2d<float> sky, texture2d<float> skyl,
                   texture2d_array<uint> vis, device const uint4* qs, device const uint* qi, thread Later& q, float sun_known) {
    constant SampleP& sp = SP[si]; constant SampleP& sl = SP[sh];      // (sl: the part of the sun and the lamps it looks at)
    trail = 1u;
    float3 d = q_ray(F, sp, gid), o = sp.cam_pos.xyz, sun_dir = sl.sun.xyz, L = 0.0f, T = 1.0f;
    float cone0 = 0.0f, first_t = -1.0f; bool first_haze = false; uint in_pane = 0xffffffffu;
#ifdef ZN_BEND
    bool bent = false; float fat = 0.0f;      // (as in shade_full)
#endif
    float3 mN = 0.0f, mP = 0.0f, mL = 0.0f; float mr = -1.0f, mfar = 0.0f;
    float keep = 1.0f; uint mAt = 0xffffffffu, mFace = 0u;      // (keep: what the haze leaves; mAt, mFace: the latest mirror image left for later)
    const uint own = Q_VALID | Q_MORE; bool kept = MORE_ON && qi && (qs[gid.y * F.width + gid.x].x & (own | Q_LAYER | Q_ASK)) == own;      // (its mirror image is known: `l_look` adds it)
    Hit h = vis_hit(S, vis.read(gid, si).xy, o, d);
    // (the next hit is looked for at the loop's end: as `depth == 0 ? the raster's : the ray's` at its start the compiler lost the raster's object number in some scenes' kernels)
    for (int depth = 0; depth < 16; ++depth, h = trace_closest(as, S, o, d, 0.0f, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.0f)) {
        trail = trail * 2654435761u + (h.ok ? h.inst + 2u : 1u) * (h.front ? 1u : 3u);
#ifdef ZN_BEND
        if (bent) L += T * lamps_seen(S, o, d, h.ok ? h.t : INFINITY, fat);
#endif
        if (!h.ok) { L += T * sky_cam(S, sky, d); break; }
        float cone = cone0 + h.t;
#ifdef ZN_BEND
        cone += h.t * fat / F.pixel_angle;
#endif
        Surf s = surface(S, h, d, cone, Look{ cone * F.pixel_angle, float4(sp.cam_pos.xyz, 1.0f) });
#ifdef ZN_BEND
        if (s.bend) T *= beer(s, h.front, h.t);
        if (bent) sunp = nullptr;      // (its neighbours look somewhere else: they know nothing of its shadows)
#endif
        if (first_t < 0.0f) { first_t = cone; first_haze = s.haze; if (LATE && (fl(F) & F_HAZE) && s.haze) keep = 1.0f - (1.0f - exp(-cone / F.haze_dist)) * F.haze.w; }
        float a = h.cov; float3 V = -d, Nm = shine_normal(s.N, s.Ng, d); float NoV = max(dot(Nm, V), 1e-4f);
        float3 behind = s.graph ? s.behind : float3(1.0f - a);
        if (s.graph) a = 1.0f;
        if (s.lobe == LOBE_GLOSSY) {      // (as in shade_full: the light mirrored between a pane's two faces)
            if (!h.front && in_pane == h.inst) {
                float r = max3(s.base.x, s.base.y, s.base.z), k = 1.0f / max(1.0f - r * r, 0.05f);
                behind *= k; s.base *= behind; in_pane = 0xffffffffu;
            } else in_pane = h.front ? h.inst : 0xffffffffu;
        }
        float3 Ts = T * a;
        float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec;
        float3 f0 = mix(float3(f0d), s.base, s.metallic), f90 = float3(1.0f);
        float2 eb = env_brdf(S, NoV, s.rough);
        float3 Es = spec_albedo(f0, eb), msg = ms_gain(f0, eb);
        float dspec = 1.0f - spec_albedo(float3(f0d), eb).x;
        if (s.lobe != LOBE_PRINCIPLED) { f90 = f0; Es = f0; msg = float3(1.0f / max(eb.x + eb.y, 0.05f)); dspec = 1.0f; }
        float opaque = 1.0f - s.transmission, eps = 1e-4f + 2e-6f * length(s.P), rs = max(s.rough, 0.08f);
        float3 diffw = s.base * (1.0f - s.metallic) * opaque * dspec, Tb = Ts * s.bsdf;
        L += Ts * s.emission;
        uint ask = 0u; float3 csun = 0.0f;
        uint lon = 0u, loff = 0u; if (depth == 0 && qi) l_neighbours(gid, F, h.inst, q_key(s.Ng), qs, qi, lon, loff);
        float NoL = dot(s.N, sun_dir); bool solid = max3(behind.x, behind.y, behind.z) <= 0.0f && s.transmission <= 0.0f;
#ifdef ZN_BEND
        if (s.bend && !h.front) NoL = -1.0f;
#endif
        if ((fl(F) & F_SUN) && NoL > 0.0f && dot(s.Ng, sun_dir) > 0.0f) {
            float3 c = Tb * F.sun_irr.rgb * NoL * (diffw / PI + opaque * msg * ggx_spec(s.N, V, sun_dir, rs, f0, f90) + (s.transmission > 0.0f ? s.transmission * ggx_spec(s.N, V, sun_dir, rs, float3(f0d)) : float3(0.0f)));
            if (max3(c.x, c.y, c.z) > 1e-4f && all(isfinite(c))) {
                if (sun_known >= 0.0f && (depth == 0 || solid)) { L += c * sun_known; if (solid) sun_known = -1.0f; }      // (what of the sun is seen from here, by the pixels round it)
                else if (LATE) { ask = 1u << 31; csun = c * keep; }
                else if (sunp && depth > 0 && solid) { sunp[0] = c; sunp[1] = transmittance(as, S, s.P + s.Ng * eps, sl.sun16[sun_part(gid)].xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); }     // (kept apart: `l_sun`)
                else L += c * transmittance(as, S, s.P + s.Ng * eps, sun_dir, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
            }
        }
        Hit hc = lit_face(as, S, h, d);
        float3 E = cache_at(S, hc.inst, hc.prim, hc.bary, hc.front) * sky_share(s.N, s.Ng), El = 0.0f, wd = Tb * max(diffw, Es);
        if (F.nlights > 0u && max3(wd.x, wd.y, wd.z) > 0.003f) {
            bool matt = max3(diffw.x, diffw.y, diffw.z) > 0.0f; uint bl = lamps_blocked(S, hc);
            float base = max3(E.x, E.y, E.z), faint = 0.0f;
            if (depth == 0) bl &= loff;      // (at the first surface a lamp the cache calls blocked is asked all the same, unless the neighbours say so too)
            if (LATE) { if (matt) ask |= ((1u << F.nlights) - 1u) & ~loff & ~(bl & 0xffffu); }
            else for (uint li = 0; li < F.nlights; ++li) {
                GLight l = lights[li]; bool nb = (lon >> li) & 1u;
                if (l.p.z > 0.5f || (lamp_type(l) < 1.5f && !matt) || ((loff >> li) & 1u) || (li < 16u && ((bl >> li) & 1u))) continue;
                float3 Ld, v; float so;
                if ((lean(F) & 32u) && !nb) {      // (a lamp under 1/500 of what is there needs no ray; all such together at most 1/100: half of it)
                    float3 u = light_irr(as, S, l, s.P, s.N, s.Ng, eps, sl.lsmp.xy, Ld, so, float3(1.0f), v, base); float c = max3(u.x, u.y, u.z);
                    if (c <= 0.0f) continue;
                    if (so == 0.0f && c < 0.002f * base && faint + c < 0.01f * base) { faint += c; El += 0.5f * u; continue; }
                }
                float3 e = light_irr(as, S, l, s.P, s.N, s.Ng, eps, sl.lsmp.xy, Ld, so, float3(nb ? 1.0f : -1.0f), v);
                if (sunp && depth > 0 && solid && v.x >= 0.0f && so == 0.0f) { float3 u = light_irr(as, S, l, s.P, s.N, s.Ng, eps, sl.lsmp.xy, Ld, so, float3(1.0f), v) * Tb * diffw / PI; sunp[2] += u; sunp[3] += e * Tb * diffw / PI; so = 0.0f; continue; }      // (the lamps too: without and with their shadows)
                El += e;
                if (so > 0.0f && opaque > 0.0f && max3(e.x, e.y, e.z) > 0.0f) L += Tb * opaque * msg * e * ggx_spec(s.N, V, Ld, rs, f0, f90);
            }
        }
        L += Tb * diffw * (E + El) / PI;
        if (LATE && ask) {
            uint at = later_take(q, LATE_SURF);
            if (at != 0xffffffffu) {
                device LSurf& l = q.surf[at];
                l.P = s.P; l.ask = ask; l.N = s.N; l.seen = lon; l.Ng = s.Ng; l.base = max3(E.x, E.y, E.z); l.kd = Tb * diffw / PI * keep; l.next = q.last.x; l.sun = csun;
                l.who = LATE_WHO(q.k, sunp && solid ? 1u : 0u, sh) | (depth == 0 ? 8u : 0u) | sun_part(gid) << 8; q.last.x = at;
            }
        }
        if (opaque > 0.0f && s.lobe != LOBE_DIFFUSE) {
            float3 wr = Tb * opaque * Es * shine_cut(Nm, s.N, s.Ng), Lenv = E / PI;
            if (s.rough < F.spec_rough_trace && !(fl(F) & F_DBG_NOREFL) && max3(wr.x, wr.y, wr.z) > 0.004f) {
                wr *= metal_cut(s, d);
                bool pane = s.lobe == LOBE_GLOSSY, weak = mir && depth < 6 && max3(wr.x, wr.y, wr.z) < 0.045f;      // (0.03 before. A plain pane seen straight on mirrors 0.04 a face; with 0.06 the edges in a test shot's slanted panes grew harder)
                if (kept && depth == 0) Lenv = 0.0f;
                else if (weak && mir[0].w > 0.5f && mir[1 + depth].w == float(h.inst)) { Lenv = mir[1 + depth].rgb; if (LATE) { mAt = uint(Lenv.x) + (uint(Lenv.y) << 16); mFace = uint(Lenv.z); mr = -1.0f; later_use(q, mAt, mFace, wr * keep); Lenv = 0.0f; } }
                else if (!LATE && pane && mr == s.rough && dot(mN, s.N) > 0.99999f && length(s.P - mP) < min(0.012f, 0.001f * mfar)) Lenv = mL;
                else {
                    float ar = max(s.rough * s.rough, 1e-4f), u1 = sp.jit.w, u2 = sp.sun.w;
                    float th = atan(ar * sqrt(u1 / max(1.0f - u1, 1e-6f))), ph = 2.0f * PI * u2;
                    float3 R = reflect(d, tangent_dir(Nm, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))));
                    if (dot(R, s.Ng) <= 0.0f) R = reflect(d, Nm);
                    if (LATE) {
                        // (a pane's second face, a few millimetres on, takes over the first one's image if that lies far enough away: `late_mirror` knows)
                        mFace = pane && mFace == 0u && mAt != 0xffffffffu && mr == s.rough && dot(mN, s.N) > 0.99999f && length(s.P - mP) < 0.012f ? 1u : 0u;
                        if (mFace) { q.mir[mAt].off = half3(s.P + s.Ng * eps - float3(q.mir[mAt].o)); q.mir[mAt].si = ushort(si | 0x100u); }
                        else {
                            mAt = later_take(q, LATE_MIR); mN = s.N; mP = s.P; mr = pane ? s.rough : -1.0f;
                            if (mAt != 0xffffffffu) { device LMir& m = q.mir[mAt]; m.o = s.P + s.Ng * eps; m.si = ushort(si); m.d = R; m.cone = cone; m.spread = 0.5f * ar; }
                        }
                        later_use(q, mAt, mFace, wr * keep); Lenv = 0.0f;
                    } else Lenv = shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, cone, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, 0.5f * ar, &mfar);
                    if (pane && !LATE) { mN = s.N; mP = s.P; mr = s.rough; mL = Lenv; }
                }
                if (weak) mir[1 + depth] = float4(LATE ? float3(float(mAt & 0xffffu), float(mAt >> 16), float(mFace)) : Lenv, float(h.inst));
            } else {
                wr = Tb * opaque * rough_albedo(S, s, d, f0, Es);
#ifdef ZN_LAMPSEE
                if (!(kept && depth == 0)) L += Tb * opaque * msg * lamps_shine(as, S, s, V, eps, sl.lsmp.xy, f0, f90);
#endif
            }
            L += wr * Lenv;
        }
        float3 Tn = T * behind; bool through = max3(behind.x, behind.y, behind.z) > 0.0f;
#ifdef ZN_BEND
        if (s.bend) {
            Bent b = bend_at(s, h.front, d, bend_u(si, F.nsamples), fat > 0.0f, gid); float3 w = Tb * s.transmission, side = w * b.r;
            if (max3(b.t.x, b.t.y, b.t.z) > 0.0f || max3(behind.x, behind.y, behind.z) > 0.0f) {
                if (max3(side.x, side.y, side.z) > 1e-3f) {
                    if (LATE) {
                        uint at = later_take(q, LATE_MIR);
                        if (at != 0xffffffffu) { device LMir& m = q.mir[at]; m.o = s.P + s.Ng * eps; m.si = ushort(si | BEND_LAMPS); m.d = b.R; m.cone = cone; m.spread = fat + b.half_w; }
                        later_use(q, at, 0u, side * keep);
                    } else L += side * shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, b.R, cone, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, fat + b.half_w, nullptr, nullptr, true);
                }
                w *= b.t; o = s.P - s.Ng * eps;
                if (max3(behind.x, behind.y, behind.z) > 0.0f) {
                    float p = max3(w.x, w.y, w.z), r = max3(Tn.x, Tn.y, Tn.z); p /= max(p + r, 1e-6f);
                    if (fract(float(si) * 0.61803399f + 0.31f) < p) { d = b.D; Tn = w / p; } else Tn /= 1.0f - p;
                } else { d = b.D; Tn = w; }
            } else { d = b.R; Tn = side; o = s.P + s.Ng * eps; }
            if (max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
            if (depth == 15) { L += Tn * E / PI; break; }
            fat += b.half_w; bent = true; T = Tn; cone0 = cone; mAt = 0xffffffffu; mr = -1.0f;
            continue;
        }
#endif
        if (s.transmission > 0.0f) {
            float Fr = fresnel_dielectric(NoV, s.ior); float3 R = reflect(d, Nm);
            if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.Ng);
            if (LATE) {
                uint at = later_take(q, LATE_MIR);
                if (at != 0xffffffffu) { device LMir& m = q.mir[at]; m.o = s.P + s.Ng * eps; m.si = ushort(si); m.d = R; m.cone = cone; m.spread = 0.0f; }
                later_use(q, at, 0u, Tb * s.transmission * Fr * keep);
            } else L += Tb * s.transmission * Fr * shade_simple(as, S, sky, skyl, s.P + s.Ng * eps, R, cone, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, 0.0f);
            Tn += Tb * s.transmission * (1.0f - Fr) * s.base; through = true;
        }
        if (!through || max3(Tn.x, Tn.y, Tn.z) < 1e-3f) break;
        T = Tn; o = s.P - s.Ng * eps; cone0 = cone;
    }
    if ((fl(F) & F_HAZE) && first_t > 0.0f && first_haze) { float fac = (1.0f - exp(-first_t / F.haze_dist)) * F.haze.w; L = mix(L, F.haze.rgb, fac); if (sunp) { sunp[0] *= 1.0f - fac; sunp[2] *= 1.0f - fac; sunp[3] *= 1.0f - fac; } }
    return all(isfinite(L)) ? L : float3(0.0f);
}
// k evenly spread members of the set m, `turn` = where to begin
inline uint l_pick(uint m, uint k, uint turn) {
    uint n = popcount(m), r = 0u; if (k >= n) return m;
    for (uint j = 0; j < k; ++j) r |= 1u << nth_bit(m, (j * n + turn % n) / k % n);
    return r;
}
inline uint l_append(device atomic_uint* args, uint round) {
    uint at = atomic_fetch_add_explicit(&args[round * 4u + 3u], 1u, memory_order_relaxed);
    if (at % 32u == 0u) atomic_fetch_add_explicit(&args[round * 4u], 1u, memory_order_relaxed);
    return at;
}
// Whether the pixels round this one agree on every lamp, seen or not: at the edge of a lamp's shadow the first four samples see other parts of it in each pixel of a 2 x 2 block (dots)
bool l_settled(uint2 gid, constant Frame& F, device const uint4* qs) {
    uint4 s = qs[gid.y * F.width + gid.x]; uint mine = s.y | s.z | s.w, bad = s.w;
    for (int y = max(int(gid.y) - 3, 0); y <= min(int(gid.y) + 3, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 3, 0); x <= min(int(gid.x) + 3, int(F.width) - 1); ++x) {
        uint4 t = qs[uint(y) * F.width + uint(x)]; if ((t.x & (Q_VALID | Q_LAYER | Q_DONE)) != Q_VALID || (t.x >> 16) != (s.x >> 16)) continue;
        bad |= mine & (t.y | t.z | t.w) & ((s.y ^ t.y) | (s.z ^ t.z) | t.w);
    }
    return bad == 0u;
}
// A hard step in the surface's own colour in the 3 x 3 pixels (qp.a.w and b.w: `quick_shade`'s mean of four). It is one face, one normal, one depth: only the colour tells
bool l_line(uint2 gid, constant Frame& F, device const QPix* qp, device const uint4* qs) {
    uint key = qs[gid.y * F.width + gid.x].x >> 16; float2 lo = 1e9f, hi = 0.0f;
    for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x); if ((qs[k].x & (Q_VALID | Q_LAYER | Q_DONE)) != Q_VALID || (qs[k].x >> 16) != key) continue;
        float2 c = float2(qp[k].a.w, qp[k].b.w); lo = min(lo, c); hi = max(hi, c);
    }
    return any(hi - lo > 0.35f * hi + 0.01f);
}
kernel void lean_plan(uint i [[thread_position_in_grid]],
                   device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]],
                   device const float2* uv [[buffer(3)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                   device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* imat [[buffer(8)]],
                   device const GMat* mat [[buffer(9)]], device const TexArg* tex [[buffer(10)]], device const uint2* ctri [[buffer(11)]],
                   device const half4* cache [[buffer(12)]], constant Frame& F [[buffer(13)]], constant SampleP* SP [[buffer(14)]],
                   device const QPix* qp [[buffer(15)]],
                   device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],
                   device const GLight* lights [[buffer(22)]], device const float2* dfg [[buffer(28)]],
                   device const float* adat [[buffer(23)]], device const uint2* atab [[buffer(25)]], constant float4* par [[buffer(30)]], device const half4* esun [[buffer(26)]],
                   texture2d<float> sky [[texture(0)]], texture2d<float> skyl [[texture(1)]], texture3d<float> lut [[texture(2)]],
                   texture2d_array<uint> vis [[texture(3)]], device const uint4* qs [[buffer(18)]], device const uint* args [[buffer(27)]], device uint2* ql [[buffer(19)]], device LPlan* lp [[buffer(17)]], device atomic_uint* la [[buffer(24)]], device uint* le [[buffer(29)]], constant QuickP& Q [[buffer(0)]]) {
    if (i >= args[3]) return;
    uint pi = ql[i].x; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    LPlan p; p.lead = 0u; p.mask = 0u; p.info = 0u;
    uint four = (1u << Q.si[0]) | (1u << Q.si[1]) | (1u << Q.si[2]) | (1u << Q.si[3]);
    uint key[16]; bool one = true;
    for (uint si = 0; si < 16u; ++si) {
        uint2 id = vis.read(gid, si).xy;
        if (id.x == 0xffffffffu) key[si] = id.x; else { GInst I = inst[id.x]; float3 Ng; vis_geom(S, id, SP[si].cam_pos.xyz, q_ray(F, SP[si], gid), Ng); uint mi = mat_index(S, I, mesh[I.mesh], id.y); uint3 q = uint3(rint((Ng + 1.0f) * 3.5f + 0.25f)); /* (0.25: a level or upright face, 3.5, would fall to either side and count as several) */ key[si] = ((id.x >> 17) * 2654435761u) ^ ((mi >> 6) * 2246822519u) ^ ((id.x * 64u + (mi & 63u)) * 512u + q.x * 64u + q.y * 8u + q.z); /* (17 bits of the object's number and 6 of the material's fit; the others are mixed in) */ }
        one = one && key[si] == key[0];
    }
    // What the pixels round it saw of the sun holds for the face they show. A pixel at the edge of a sunlit frame whose first four samples all lie on the frame gave the frame's sun to the samples that
    // go past it as well, onto a dark wall behind a pane: a red line along the frame. So: only where all 16 samples see one face, and never for what lies behind a pane
    if (qs[pi].x & Q_LAYER) { p.info = 1u; lp[i] = p; float3 W; ql[i].y = one && Q_FIRST(qs[pi]) && l_wide(gid, F, qp, qs, W) ? 1u + uint(saturate(W.y) * 65535.0f + 0.5f) : 0u; return; }
    if (qs[pi].x & Q_VALID) p.info = 2u;      // one even face whose colour changes here: a pattern
    // Such a pixel sent a ray to the sun from each of 4 to 16 samples, the same 16 directions in every pixel: lines in a wide penumbra. What the 9 x 9 pixels round it saw of 256 parts
    // of the sun is known already (`ql`.y: 1 + 65535 times the share)
    float T; if (one && (qs[pi].x & Q_VALID) && q_sun_wide(gid, F, qp, qs, T)) ql[i].y = 1u + uint(T * 65535.0f + 0.5f); else ql[i].y = 0u;
    uint done = 0u;
    for (uint si = 0; si < 16u; ++si) {
        if ((done >> si) & 1u) continue;
        uint m = 0u; for (uint k = si; k < 16u; ++k) if (key[k] == key[si]) { m |= 1u << k; p.lead[k / 8u] |= si << (4u * (k % 8u)); }
        done |= m; uint n = popcount(m);
        // A pattern (brick, plaster) on one face with a known share of the sun: `quick_shade`'s four samples count, four others beside them (before: eight new ones, then mostly all 16)
        // (with a hard line of the pattern close by, a web between a brick's black holes, all others: four or eight alike may all have missed it)
        bool line = p.info == 2u && n == 16u && l_line(gid, F, qp, qs);
        if (p.info == 2u && n == 16u && ql[i].y && !(qs[pi].x & (Q_MORE | Q_ASK)) && l_settled(gid, F, qs)) { p.info |= 4u; p.mask |= line ? m & ~four : l_pick(m & ~four, 4u, 0u); }
        else if (line) { p.info |= 8u; p.mask |= m; }
        else p.mask |= p.info ? l_pick(m, (n + 1u) / 2u, 0u) : n == 16u ? four : l_pick(m, key[si] == 0xffffffffu ? 1u : n >= 12u ? 4u : n >= 6u ? 3u : n >= 3u ? 2u : 1u, 0u);
    }
    for (uint m = p.mask; m; m &= m - 1u) le[l_append(la, 0u)] = i << 4 | ctz(m);
    lp[i] = p;
}
// the picked samples: `le` holds (place in the pixel list, sample), the second round behind the first; `lr` 16 colours a pixel
void l_shade(uint i, uint round, instance_acceleration_structure as, thread const Scn& S, constant Frame& F, constant SampleP* SP, device const GLight* lights, texture2d<float> sky, texture2d<float> skyl,
             texture2d_array<uint> vis, device const uint4* qs, device const uint* qi, device const uint2* ql, device const uint* la, device const uint* le, device half4* lr, device atomic_uint* ln, device uchar* ld) {
    if (i >= la[round * 4u + 3u]) return;
    uint e = le[(round ? la[3] : 0u) + i], pi = ql[e >> 4].x;
    uint2 gid = uint2(pi % F.width, pi / F.width); uint tr;
    Later q = later_of(ln, ld, round); uint sun = ql[e >> 4].y; float known = sun ? float(sun - 1u) / 65535.0f : -1.0f;
    lr[e] = half4(half3(min(lean_sample<RAYS_LATER>(gid, e & 15u, e & 15u, tr, nullptr, nullptr, as, S, F, SP, lights, sky, skyl, vis, qs, qi, q, known), 6e4f)), 0.0h);      // (w: how bright its mirror images are, `lean_sum`)
    if (RAYS_LATER && i < q.heads) q.head[i] = q.last;
}
// the scene as nearly every kernel wants it
#define LATER_ARGS device atomic_uint* ln [[buffer(15)]], device uchar* ld [[buffer(16)]], constant uint& round [[buffer(17)]]
#define LSHADE_ARGS device const uint* qi [[buffer(17)]], device const uint4* qs [[buffer(18)]], device const uint2* ql [[buffer(19)]], device const uint* la [[buffer(24)]], device const uint* le [[buffer(29)]], device half4* lr [[buffer(27)]], device atomic_uint* ln [[buffer(15)]], device uchar* ld [[buffer(16)]]
kernel void lean_shade1(uint i [[thread_position_in_grid]], SCENE_ARGS, LSHADE_ARGS) {
    SCENE;
    l_shade(i, 0u, as, S, F, SP, lights, sky, skyl, vis, qs, qi, ql, la, le, lr, ln, ld);
}
kernel void lean_shade2(uint i [[thread_position_in_grid]], SCENE_ARGS, LSHADE_ARGS) {
    SCENE;
    l_shade(i, 1u, as, S, F, SP, lights, sky, skyl, vis, qs, qi, ql, la, le, lr, ln, ld);
}
#endif
