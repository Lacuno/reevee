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
                   texture2d_array<uint> vis, device const uint4* qs, device const uint* qi, thread Later& q) {
    constant SampleP& sp = SP[si]; constant SampleP& sl = SP[sh];      // (sl: the part of the sun and the lamps it looks at)
    trail = 1u;
    float3 d = q_ray(F, sp, gid), o = sp.cam_pos.xyz, sun_dir = sl.sun.xyz, L = 0.0f, T = 1.0f;
    float cone0 = 0.0f, first_t = -1.0f; bool first_haze = false; uint in_pane = 0xffffffffu;
#ifdef ZN_BEND
    bool bent = false; float fat = 0.0f;      // (as in shade_full)
#endif
    float3 mN = 0.0f, mP = 0.0f, mL = 0.0f; float mr = -1.0f, mfar = 0.0f;
    float keep = 1.0f; uint mAt = 0xffffffffu, mFace = 0u;      // (keep: what the haze leaves; mAt, mFace: the latest mirror image left for later)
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
        float a = h.cov; float3 V = -d; float NoV = max(dot(s.N, V), 1e-4f);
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
                if (LATE) { ask = 1u << 31; csun = c * keep; }
                else if (sunp && depth > 0 && solid) { sunp[0] = c; sunp[1] = transmittance(as, S, s.P + s.Ng * eps, sun_dir, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); }     // (kept apart: `l_sun`)
                else L += c * transmittance(as, S, s.P + s.Ng * eps, sun_dir, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
            }
        }
        Hit hc = lit_face(as, S, h, d);
        float3 E = cache_at(S, hc.inst, hc.prim, hc.bary, hc.front), El = 0.0f, wd = Tb * max(diffw, Es);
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
                l.who = LATE_WHO(q.k, sunp && depth > 0 && solid ? 1u : 0u, sh); q.last.x = at;
            }
        }
        if (opaque > 0.0f && s.lobe != LOBE_DIFFUSE) {
            float3 wr = Tb * opaque * Es, Lenv = E / PI;
            if (s.rough < F.spec_rough_trace && !(fl(F) & F_DBG_NOREFL) && max3(wr.x, wr.y, wr.z) > 0.004f) {
                bool pane = s.lobe == LOBE_GLOSSY, weak = mir && depth < 6 && max3(wr.x, wr.y, wr.z) < 0.045f;      // (0.03 before. A plain pane seen straight on mirrors 0.04 a face; with 0.06 the edges in a test shot's slanted panes grew harder)
                if (weak && mir[0].w > 0.5f && mir[1 + depth].w == float(h.inst)) { Lenv = mir[1 + depth].rgb; if (LATE) { mAt = uint(Lenv.x) + (uint(Lenv.y) << 16); mFace = uint(Lenv.z); mr = -1.0f; later_use(q, mAt, mFace, wr * keep); Lenv = 0.0f; } }
                else if (!LATE && pane && mr == s.rough && dot(mN, s.N) > 0.99999f && length(s.P - mP) < min(0.012f, 0.001f * mfar)) Lenv = mL;
                else {
                    float ar = max(s.rough * s.rough, 1e-4f), u1 = sp.jit.w, u2 = sp.sun.w;
                    float th = atan(ar * sqrt(u1 / max(1.0f - u1, 1e-6f))), ph = 2.0f * PI * u2;
                    float3 R = reflect(d, tangent_dir(s.N, float3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))));
                    if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.N);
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
            } else wr = Tb * opaque * rough_albedo(S, s, d, f0, Es);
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
            float Fr = fresnel_dielectric(NoV, s.ior); float3 R = reflect(d, s.N);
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
kernel void lean_plan(uint i [[thread_position_in_grid]],
                   device const packed_float3* pos [[buffer(1)]], device const packed_float3* nrm [[buffer(2)]],
                   device const float2* uv [[buffer(3)]], device const uint* idx [[buffer(4)]], device const ushort* tmat [[buffer(5)]],
                   device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* imat [[buffer(8)]],
                   device const GMat* mat [[buffer(9)]], device const TexArg* tex [[buffer(10)]], device const uint2* ctri [[buffer(11)]],
                   device const half4* cache [[buffer(12)]], constant Frame& F [[buffer(13)]], constant SampleP* SP [[buffer(14)]],
                   device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]],
                   device const uint* tbase [[buffer(20)]], device const uint* gobj [[buffer(21)]],
                   device const GLight* lights [[buffer(22)]], device const float2* dfg [[buffer(28)]],
                   device const float* adat [[buffer(23)]], device const uint2* atab [[buffer(25)]], constant float4* par [[buffer(30)]], device const half4* esun [[buffer(26)]],
                   texture2d<float> sky [[texture(0)]], texture2d<float> skyl [[texture(1)]], texture3d<float> lut [[texture(2)]],
                   texture2d_array<uint> vis [[texture(3)]], device const uint4* qs [[buffer(18)]], device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]], device LPlan* lp [[buffer(17)]], device atomic_uint* la [[buffer(24)]], device uint* le [[buffer(29)]], constant QuickP& Q [[buffer(0)]]) {
    if (i >= args[3]) return;
    uint pi = ql[i].x; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    LPlan p; p.lead = 0u; p.mask = 0u; p.info = 0u;
    uint four = (1u << Q.si[0]) | (1u << Q.si[1]) | (1u << Q.si[2]) | (1u << Q.si[3]);
    if (qs[pi].x & Q_LAYER) { p.info = 1u; lp[i] = p; return; }
    if (qs[pi].x & Q_VALID) p.info = 2u;      // one even face whose colour changes here: a pattern
    uint key[16], done = 0u;
    for (uint si = 0; si < 16u; ++si) {
        uint2 id = vis.read(gid, si).xy;
        if (id.x == 0xffffffffu) key[si] = id.x; else { GInst I = inst[id.x]; float3 Ng; vis_geom(S, id, SP[si].cam_pos.xyz, q_ray(F, SP[si], gid), Ng); uint3 q = uint3(rint((Ng + 1.0f) * 3.5f + 0.25f)); /* (0.25: a level or upright face, 3.5, would fall to either side and count as several) */ key[si] = (id.x * 64u + (mat_index(S, I, mesh[I.mesh], id.y) & 63u)) * 512u + q.x * 64u + q.y * 8u + q.z; }
    }
    for (uint si = 0; si < 16u; ++si) {
        if ((done >> si) & 1u) continue;
        uint m = 0u; for (uint k = si; k < 16u; ++k) if (key[k] == key[si]) { m |= 1u << k; p.lead[k / 8u] |= si << (4u * (k % 8u)); }
        done |= m; uint n = popcount(m);
        p.mask |= p.info ? l_pick(m, (n + 1u) / 2u, 0u) : n == 16u ? four : l_pick(m, key[si] == 0xffffffffu ? 1u : n >= 12u ? 4u : n >= 6u ? 3u : n >= 3u ? 2u : 1u, 0u);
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
    Later q = later_of(ln, ld, round);
    lr[e] = half4(half3(min(lean_sample<RAYS_LATER>(gid, e & 15u, e & 15u, tr, nullptr, nullptr, as, S, F, SP, lights, sky, skyl, vis, qs, qi, q), 6e4f)), 0.0h);      // (w: how bright its mirror images are, `lean_sum`)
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
#define MIRROR_SUNS(round) (64u + 4u * (round))      // (where their numbers stand in `ln`)
// a mirror image each
kernel void late_mirror(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= later_count(q, LATE_MIR)) return;
    SCENE;
    LMir m = q.mir[i]; constant SampleP& sp = SP[m.si & 0xffu]; float far; float3 off = float3(m.off);
    SunAsk sun[2]; sun[0].on = sun[1].on = false;
    float3 L = shade_simple(as, S, sky, skyl, m.o, m.d, m.cone, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, m.spread, &far, sun
#ifdef ZN_BEND
                            , (m.si & BEND_LAMPS) != 0
#endif
                            );
    q.mir[i].o = L;
    bool two = (m.si & 0x100u) && length(off) >= 0.001f * far;
    if (two) L = shade_simple(as, S, sky, skyl, float3(m.o) + off, m.d, m.cone, sp.sun.xyz, sp.lsmp.xy, sp.cam_pos.xyz, m.spread, &far, sun + 1);
    q.mir[i].d = L;
    uint n = uint(sun[0].on) + uint(sun[1].on), at = list_take(ln + MIRROR_SUNS(round), n, q.cap[LATE_MIR]); if (at == 0xffffffffu) return;
    for (uint f = 0; f < 2u; ++f) if (sun[f].on) {
        device LSun& s = q.sun[at++]; s.o = sun[f].o; s.at = i * 4u + (two ? 1u + f : 3u); s.c = half3(min(sun[f].c, 6e4f)); s.si = m.si & 0xffu;
    }
}
// the sun's shadow in a mirror image, a ray each (in `late_mirror` itself these rays took up to half of its time)
kernel void mirror_sun(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= min(atomic_load_explicit(&ln[MIRROR_SUNS(round) + 3u], memory_order_relaxed), q.cap[LATE_MIR])) return;
    SCENE;
    LSun s = q.sun[i]; float3 L = float3(s.c) * transmittance(as, S, s.o, SP[s.si].sun.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP);
    device LMir& m = q.mir[s.at >> 2];
    if (s.at & 1u) m.o = float3(m.o) + L;
    if (s.at & 2u) m.d = float3(m.d) + L;
}
// a surface each: lamp by lamp, all threads the same one, as neighbours mostly ask the same lamps
kernel void late_ask(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device const GLight* lights [[buffer(22)]], LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= later_count(q, LATE_SURF)) return;
    LSurf s = q.surf[i]; float3 P = s.P, N = s.N, kd = s.kd, known = 0.0f, asked = 0.0f; float faint = 0.0f; uint last = 0xffffffffu;
    for (uint li = 0; li < 32u; ++li) {
        if (!((s.ask >> li) & 1u)) continue;
        float3 c = s.sun;
        if (li < 31u) {
            GLight l = lights[li]; if (l.p.z > 0.5f) continue;
            float3 u = polygon_irradiance(P, N, l, s.base); float v = max3(u.x, u.y, u.z); c = kd * u;
            if (v <= 0.0f) continue;
            if (l.u.w < 0.5f || ((s.seen >> li) & 1u)) { known += c; continue; }
            // (a lamp under 1/500 of what is there needs no ray; all such together at most 1/100: half of it)
            if (v < 0.002f * s.base && faint + v < 0.01f * s.base) { faint += v; known += 0.5f * c; continue; }
            asked += c;
        }
        uint at = later_take(q, LATE_RAY); if (at == 0xffffffffu) continue;
        device LRay& r = q.ray[at]; r.surf = i; r.c = half3(min(c, 6e4f)); r.li = ushort(li); r.next = last; last = at;
    }
    q.surf[i].N = known; q.surf[i].kd = asked; q.surf[i].seen = last;
}
// a shadow ray each
kernel void late_trace(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= later_count(q, LATE_RAY)) return;
    SCENE;
    uint li = q.ray[i].li; device const LSurf& s = q.surf[q.ray[i].surf]; constant SampleP& sp = SP[s.who >> 4];
    float3 P = s.P, o = P + float3(s.Ng) * (1e-4f + 2e-6f * length(P)), to = sp.sun.xyz; float dist = INFINITY;
    if (li < 31u) { light_target(lights[li], P, sp.lsmp.xy, to); to -= o; dist = max(length(to), 1e-6f); to /= dist; dist *= 0.9999f; }
    float3 T = transmittance(as, S, o, to, dist, M_SH_OPAQUE, M_SH_TRANSP);
    q.ray[i].c = half3(float3(q.ray[i].c) * T);
}
inline bool finite(float3 L) { return all((as_type<uint3>(L) & 0x7f800000u) != 0x7f800000u); }
// `quick_lamps` with its rays in a list. A pixel of the lamps' list: what is known of it, then its rays; a penumbra of the sun narrower than 5 x 5 pixels gets
// 16 rays to the sun and, where they differ, 64 in a second round
struct LPix { packed_float3 c; uint pi, at, lamps, sun, pad; };       // c: the light but for the rays missing; at: the first ray; how many go to lamps (0xffffffff: written), then to the sun
struct LPixRay { uint pi, what; half4 c; };                   // what: lamp (31: the sun), sample << 5, part of the sun << 9 (4: the 16 rays' own); c: a lamp's light, then what came through of it
#define LAMP_RAYS(round) (56u + 4u * (round))                       // the two rounds' numbers in `ln`; the room is ln[5]. The rays lie behind the pixels' records, which `args2` counts as its list 2
kernel void lamps_ask(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], texture3d<float> lut [[texture(2)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const QPix* qp [[buffer(17)]],
                      device const uint4* qs [[buffer(18)]], device const uint2* ql [[buffer(19)]], device atomic_uint* ln [[buffer(20)]], device uchar* ld [[buffer(21)]], device const uint4* qv [[buffer(24)]], device const uint* args [[buffer(27)]],
                      device uint2* ql2 [[buffer(28)]], device atomic_uint* args2 [[buffer(29)]]) {
    if (i >= args[7]) return;
    device LPix* px = reinterpret_cast<device LPix*>(ld); device LPixRay* rays = reinterpret_cast<device LPixRay*>(px + F.width * F.height);
    uint2 e = ql[F.width * F.height + i]; uint pi = e.x & 0x7fffffffu; uint2 gid = uint2(pi % F.width, pi / F.width); QPix q = qp[pi];
    uint kept = 0u, miss[Q_KEPT] = {}, nl = 0u, ns = 0u; float3 c = q.a.rgb;
    for (uint n = 0; n < Q_KEPT; ++n) { uint li = (q.ids >> (5u * n)) & 31u; if (li != 31u) kept |= 1u << li; }
    if (e.y & ~kept) { ql2[F.width * F.height + q_append(args2, 1u)] = e; return; }       // (it must be shaded again: `quick_lamps`)
    for (uint n = 0; n < Q_KEPT; ++n) {
        uint li = (q.ids >> (5u * n)) & 31u; if (li == 31u) continue;
        float3 t = float3(q.c[n].w);
        if ((e.y >> li) & 1u) { miss[n] = ~q_shared(gid, li, F, qv, qs, t) & 0xffffu;
#ifdef ZN_SOFT
            if (!soft_whole(~miss[n] & 0xffffu, t)) { miss[n] = 0xfu; t = 0.0f; }       // (four entries of four samples with four rays each)
#endif
            t /= 16.0f; nl += popcount(miss[n]); }
        c += float3(q.c[n].rgb) * t;
    }
    float T = Q_SUN(qs[pi].x) == 1u ? 1.0f : 0.0f;
    if ((e.x & 0x80000000u) && !q_sun_wide(gid, F, qp, qs, T)) { ns = 16u; T = 0.0f; }
    c += q.b.rgb * T;
    if (nl + ns == 0u) { q_write(pi, c, F, lut, out8, outf); return; }
    uint at = list_take(ln + LAMP_RAYS(0u), nl + ns, atomic_load_explicit(&ln[5], memory_order_relaxed));
    device LPix& p = px[q_append(args2, 2u)]; p.c = c; p.pi = pi; p.at = at; p.lamps = nl; p.sun = ns;
    if (at == 0xffffffffu) return;
    for (uint n = 0; n < Q_KEPT; ++n) for (uint m = miss[n]; m; m &= m - 1u) { device LPixRay& r = rays[at++]; r.pi = pi; r.what = ((q.ids >> (5u * n)) & 31u) | ctz(m) << 5;
#ifdef ZN_SOFT
        r.c = half4(q.c[n].rgb / 4.0h, 1.0h);
#else
        r.c = half4(q.c[n].rgb / 16.0h, 1.0h);
#endif
     }
    for (uint si = 0; si < ns; ++si) { device LPixRay& r = rays[at++]; r.pi = pi; r.what = 31u | si << 5 | 4u << 9; r.c = 1.0h; }
}
kernel void lamps_trace(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS) {
    uint from = round ? atomic_load_explicit(&ln[LAMP_RAYS(0u) + 3u], memory_order_relaxed) : 0u, n = atomic_load_explicit(&ln[LAMP_RAYS(round) + 3u], memory_order_relaxed);
    if (i >= n || from + i >= atomic_load_explicit(&ln[5], memory_order_relaxed)) return;
    SCENE;
    device LPixRay& r = reinterpret_cast<device LPixRay*>(ld + F.width * F.height * sizeof(LPix))[from + i];
    uint what = r.what, li = what & 31u, si = (what >> 5) & 15u, j = what >> 9; uint2 gid = uint2(r.pi % F.width, r.pi / F.width); constant SampleP& sp = SP[si];
#ifdef ZN_SOFT
    if (li < 31u) {
        float3 T = 0.0f;
        for (uint k = si; k < 16u; k += 4u) {
            float3 d = q_ray(F, SP[k], gid), Ng; Hit h = vis_geom(S, vis.read(gid, k).xy, SP[k].cam_pos.xyz, d, Ng);
            T += soft_rays(k, soft_from(SP[k].cam_pos.xyz + d * h.t, Ng), lights[li], as, S);
        }
        r.c.rgb = half3(float3(r.c.rgb) * T * 0.25f);
        return;
    }
#endif
    float3 d = q_ray(F, sp, gid), Ng; Hit h = vis_geom(S, vis.read(gid, si).xy, sp.cam_pos.xyz, d, Ng);
    float3 P = sp.cam_pos.xyz + d * h.t, o = P + Ng * (1e-4f + 2e-6f * length(P)), to = j < 4u ? sp.sun4[j & 3u].xyz : sp.sunt.xyz; float dist = INFINITY;
    if (li < 31u) { light_target(lights[li], P, sp.lsmp.xy, to); to -= o; dist = max(length(to), 1e-6f); to /= dist; dist *= 0.9999f; }
    r.c.rgb = half3(float3(r.c.rgb) * transmittance(as, S, o, to, dist, M_SH_OPAQUE, M_SH_TRANSP));
}
kernel void lamps_sum(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], texture3d<float> lut [[texture(2)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], device const QPix* qp [[buffer(17)]],
                      constant uint& round [[buffer(18)]], device atomic_uint* ln [[buffer(20)]], device uchar* ld [[buffer(21)]], device const uint* args2 [[buffer(29)]]) {
    if (i >= args2[11]) return;
    device LPix* px = reinterpret_cast<device LPix*>(ld); device LPixRay* rays = reinterpret_cast<device LPixRay*>(px + F.width * F.height);
    LPix p = px[i]; uint pi = p.pi, more = 0u; float3 c = p.c;
    if (p.lamps == 0xffffffffu || p.at == 0xffffffffu) return;
    for (uint n = 0; n < p.lamps; ++n) c += float3(rays[p.at + n].c.rgb);
    if (p.sun) {
        float3 lo = 1e9f, hi = -1e9f, t = 0.0f;
        for (uint n = 0; n < p.sun; ++n) { float3 v = float3(rays[p.at + p.lamps + n].c.rgb); lo = min(lo, v); hi = max(hi, v); t += v; }
        if (round == 0u && any(hi - lo > 0.02f)) more = 64u; else c += qp[pi].b.rgb * t / float(p.sun);
    }
    if (round == 0u) {
        uint first = atomic_load_explicit(&ln[LAMP_RAYS(0u) + 3u], memory_order_relaxed), room = atomic_load_explicit(&ln[5], memory_order_relaxed);
        uint at = list_take(ln + LAMP_RAYS(1u), more, room - min(room, first));
        if (more) {      // (written in the next round)
            px[i].c = c; px[i].lamps = 0u; px[i].sun = 64u; px[i].at = at == 0xffffffffu ? at : first + at;
            if (at != 0xffffffffu) for (uint n = 0; n < 64u; ++n) { device LPixRay& r = rays[first + at + n]; r.pi = pi; r.what = 31u | (n >> 2) << 5 | (n & 3u) << 9; r.c = 1.0h; }
            return;
        }
        px[i].lamps = 0xffffffffu;
    }
    q_write(pi, c, F, lut, out8, outf);
}
// a sample of `lean_shade`
kernel void lean_sum(uint i [[thread_position_in_grid]], device const uint* la [[buffer(24)]], device const uint* le [[buffer(29)]], device half4* lr [[buffer(27)]], LATER_ARGS) {
    Later q = later_of(ln, ld, round); if (i >= min(la[round * 4u + 3u], q.heads)) return;
    uint2 at = q.head[i]; if (all(at == 0xffffffffu)) return;
    uint e = le[(round ? la[3] : 0u) + i]; float3 L = float3(lr[e].rgb), im = 0.0f;
    for (uint u = at.y; u != 0xffffffffu; u = q.use[u].next) { device const LMir& m = q.mir[q.use[u].at >> 1]; float3 v = float3(q.use[u].w) * ((q.use[u].at & 1u) ? float3(m.d) : float3(m.o)); L += v; im += v; }
    float Y = dot(im, float3(1.0f / 3.0f));
    for (uint k = at.x; k != 0xffffffffu; k = q.surf[k].next) {
        L += float3(q.surf[k].N);
        for (uint r = q.surf[k].seen; r != 0xffffffffu; r = q.ray[r].next) L += float3(q.ray[r].c);
    }
    if (finite(L)) lr[e] = half4(half3(min(L, 6e4f)), half(finite(Y) ? clamp(Y, 0.0f, 6e4f) : 0.0f));
}
// `quick_layers` with its rays left for later: two threads a pixel, two samples each (lr: 16 bytes a sample, its light and `trail`)
kernel void layers_shade(uint i [[thread_position_in_grid]], SCENE_ARGS, LATER_ARGS, device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]], device uint4* lr [[buffer(18)]], constant QuickP& Q [[buffer(29)]]) {
    if (i >= 2u * args[15]) return;
    uint pi = ql[3u * F.width * F.height + (i >> 1)].x; uint2 gid = uint2(pi % F.width, pi / F.width);
    SCENE;
    Later q = later_of(ln, ld, round); float4 mir[7]; float3 apart[4]; uint tr, ph = (gid.x & 1u) + 2u * (gid.y & 1u);
    for (uint m = 0; m < 7u; ++m) mir[m] = float4(-1.0f);
    for (uint k = 2u * (i & 1u), e = k + 2u; k < e; ++k) {
        uint j = (k * 2u + (k >> 1)) & 3u;       // 0 2 1 3
        mir[0].w = float(k & 1u); q.k = k;      // (a pane's weak mirror image is traced in the first and the third sample, the next one takes it over)
        float3 c = lean_sample<true>(gid, Q.si[j], 4u * j + ph, tr, apart, mir, as, S, F, SP, lights, sky, skyl, vis, nullptr, nullptr, q);
        lr[2u * i + (k & 1u)] = uint4(as_type<uint3>(c), tr);
    }
    if (i < q.heads) q.head[i] = q.last;
}
kernel void layers_sum(uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], texture3d<float> lut [[texture(2)]], LATER_ARGS, device const uint* args [[buffer(27)]], device const uint2* ql [[buffer(19)]],
                       device const uint4* lr [[buffer(18)]], device QPix* qp [[buffer(20)]], device uint4* qs [[buffer(21)]], device half4* mirs [[buffer(22)]]) {
    if (i >= args[15]) return;
    Later q = later_of(ln, ld, round); if (2u * i + 1u >= q.heads) return;
    float3 L[4], un[4], su = 0.0f, st = 0.0f, lu = 0.0f, lt = 0.0f; bool even = true;
    for (uint k = 0; k < 4u; ++k) { uint4 v = lr[4u * i + k]; L[k] = as_type<float3>(v.xyz); un[k] = 0.0f; even = even && v.w == lr[4u * i].w; }
    float3 all4 = 0.0f;      // (--tween: what of it is mirror images)
    for (uint h = 0; h < 2u; ++h) {
        uint2 at = q.head[2u * i + h];
        for (uint u = at.y; u != 0xffffffffu; u = q.use[u].next) { device const LMir& m = q.mir[q.use[u].at >> 1]; float3 im = float3(q.use[u].w) * ((q.use[u].at & 1u) ? float3(m.d) : float3(m.o)); L[q.use[u].who] += im; if (F.pad6) all4 += im; }
        for (uint n = at.x; n != 0xffffffffu; n = q.surf[n].next) {
            device const LSurf& s = q.surf[n]; uint k = s.who & 3u; bool apart = (s.who >> 2) & 1u; float3 sun = 0.0f, lamps = 0.0f;
            for (uint r = s.seen; r != 0xffffffffu; r = q.ray[r].next) if (q.ray[r].li == 31u) sun += float3(q.ray[r].c); else lamps += float3(q.ray[r].c);
            L[k] += float3(s.N);
            if (apart) { if (s.ask >> 31) { su += float3(s.sun); st += sun; un[k] += float3(s.sun); } lu += float3(s.kd); lt += lamps; un[k] += float3(s.kd); } else L[k] += sun + lamps;
        }
    }
    float3 sum = 0.0f, lo = 1e9f, hi = -1e9f;
    for (uint k = 0; k < 4u; ++k) { if (!finite(L[k])) L[k] = 0.0f; sum += L[k]; lo = min(lo, L[k] + un[k]); hi = max(hi, L[k] + un[k]); }
    if (F.pad6) mirs[ql[3u * F.width * F.height + i].x] = half4(half3(finite(all4) ? min(all4 * 0.25f, 6e4f) : float3(0.0f)), 1.0h);
    layer_store(ql[3u * F.width * F.height + i].x, F, lut, sum * 0.25f, su * 0.25f, st * 0.25f, lu * 0.25f, lt * 0.25f, lo, hi, lr[4u * i].w, even, qp, qs);
}
// What the even pixels round an edge pixel show of the same face, from the darkest to the brightest: two to four picked samples that all lie in a shadow agree and say
// nothing of the lit ones beside them. inst = ~0: of any face (no pixel shows this one: a speck darker or brighter than all round it is suspect). 0: no such pixel, 2: a pane.
uint l_face(uint2 gid, constant Frame& F, uint inst, uint key, device const QPix* qp, device const uint4* qs, device const uint* qi, thread float3& lo, thread float3& hi, int R) {
    uint any = 0u; lo = 1e9f; hi = 0.0f;
    for (int y = max(int(gid.y) - R, 0); y <= min(int(gid.y) + R, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - R, 0); x <= min(int(gid.x) + R, int(F.width) - 1); ++x) {
        uint k = uint(y) * F.width + uint(x); uint4 t = qs[k];
        if ((t.x & Q_LAYER) && (lean(F) & 4u) && qi[k] == inst) {      // (a pane: what its four samples show)
            device const half4* m = qp[k].c; float3 c = qp[k].a.rgb + float3(m[1].rgb) + float3(m[0].w, m[1].w, m[2].w); lo = min(lo, c); hi = max(hi, c); any = 2u; continue;
        }
        if (!(t.x & Q_VALID) || (t.x & (Q_LAYER | Q_DONE)) || (inst != 0xffffffffu && (qi[k] != inst || (t.x >> 16) != (key >> 16)))) continue;
        float3 c = qp[k].a.rgb + q_lamps(qp[k]), b = qp[k].b.rgb; uint sun = Q_SUN(t.x), kn = qp[k].sun;
        lo = min(lo, c + (sun == 1u ? b : sun == 3u && kn ? b * (float(kn - 1u) * 0.25f) : float3(0.0f)));
        hi = max(hi, c + (sun == 1u ? b : sun == 3u ? b * (kn ? float(kn - 1u) * 0.25f : 1.0f) : float3(0.0f)));
        any = max(any, 1u);
    }
    return any;
}
// the two looks: how far a surface's samples lie apart on the screen; and the sum
template <bool LAST>
void l_look(uint i, constant Frame& F, device uchar4* out8, device float4* outf, texture3d<float> lut, device const QPix* qp, device const uint4* qs, device const uint2* ql, device const uint* args,
            device LPlan* lp, device atomic_uint* la, device uint* le, device const half4* lr, constant QuickP& Q, constant uint4& W, constant SampleP* SP, thread const Scn& S, texture2d_array<uint> vis, device const uint* qi, device half4* mirs) {
    if (i >= args[3]) return;
    uint pi = ql[i].x; LPlan p = lp[i];
    if (LAST && !(p.mask >> 16)) return;       // (done by the first look)
    uint2 gid = uint2(pi % F.width, pi / F.width);
    uint four = (1u << Q.si[0]) | (1u << Q.si[1]) | (1u << Q.si[2]) | (1u << Q.si[3]), more = 0u, have = (p.mask | p.mask >> 16) & 0xffffu;
    float3 acc = 0.0f; float Y = 0.0f;      // (how bright the mirror images in it are, for --tween's two layers)
    float some = float(W.x), all16 = float(W.y);      // levels (weighted by the surface's share): from here on more samples, from here on all
    if (p.info & 1u) {
        float3 own; bool sharp = l_sharp(gid, F, lut, qp, qs, own); acc = sharp ? own : l_sun(gid, F, qp, qs);
        if (LAST) { // (all 16 anew at a sharp shadow edge: the first four look at other parts of the lamps in each pixel of a 2 x 2 block, which would show as dots)
            uint n = have == 0xffffu ? 0u : (lean(F) & 4u) ? qs[pi].w : 4u; float3 s = float(n) * acc; if (F.pad6) Y = float(n) * dot(float3(mirs[pi].rgb), float3(1.0f / 3.0f)); for (uint m = have; m; m &= m - 1u) { half4 v = lr[i * 16u + ctz(m)]; s += float3(v.rgb); Y += float(v.w); n++; } acc = s / float(n); Y /= float(n); }
        else {
            float r = float(qs[pi].z); float3 vown = view_transform(F, lut, own);        // its four samples' own range; and the steps to the pixels round it (an edge between the four samples)
            for (int y = max(int(gid.y) - 1, 0); y <= min(int(gid.y) + 1, int(F.height) - 1); ++y) for (int x = max(int(gid.x) - 1, 0); x <= min(int(gid.x) + 1, int(F.width) - 1); ++x) {
                uint k = uint(y) * F.width + uint(x); if (!(qs[k].x & Q_LAYER)) continue;
                float3 dl = abs(qp[k].b.rgb - qp[pi].b.rgb); if (qs[k].y != qs[pi].y && (lean(F) & 4u)) { device const half4* c = qp[k].c; dl = abs(view_transform(F, lut, qp[k].a.rgb + float3(c[1].rgb) + float3(c[0].w, c[1].w, c[2].w)) - vown); }      // (another thing: with the shadows it has)
                r = max(r, (qs[k].y == qs[pi].y ? 0.5f : 1.0f) * 255.0f * max3(dl.x, dl.y, dl.z));
            }
            if (sharp) more = 0xffffu; else if (r > float(W.w)) more = 0xffffu & ~four; else if (r > float(W.z)) more = l_pick(0xffffu & ~four, 4u, 0u);
        }
    } else for (uint l = 0; l < 16u; ++l) {
        uint m = 0u; for (uint k = l; k < 16u; ++k) if (((p.lead[k / 8u] >> (4u * (k % 8u))) & 15u) == l) m |= 1u << k;
        if (!(m & (1u << l))) continue;
        uint got = m & have, n = popcount(m), g = popcount(got);
        float3 lo = 1e9f, hi = 0.0f, s = 0.0f; float ys = 0.0f;
        for (uint q = got; q; q &= q - 1u) { half4 v = lr[i * 16u + ctz(q)]; ys += float(v.w); float3 c = float3(v.rgb); lo = min(lo, c); hi = max(hi, c); s += c; }
        acc += s * (float(n) / float(g)); Y += ys * (float(n) / float(g));
        if (LAST || g == n) continue;
        float3 dl = view_transform(F, lut, hi) - view_transform(F, lut, lo);
        float r = 255.0f * max3(dl.x, dl.y, dl.z) * float(n) / 16.0f;
        uint2 id = vis.read(gid, l).xy;
        if (r <= all16 && id.x != 0xffffffffu) {      // the mean against the pixels beside it (a pattern too: four picks that all hit a thin line gave the whole pixel its colour, cut bricks sparkled)
            float3 a, b, Ng; vis_geom(S, id, SP[l].cam_pos.xyz, q_ray(F, SP[l], gid), Ng); s /= float(g);
            uint f = l_face(gid, F, id.x, q_key(Ng), qp, qs, qi, a, b, 2);      // (5 x 5 at once: the one dark pixel of a fence slat vouched for dark picks beside the shadow's edge)
            
            if (f) { dl = view_transform(F, lut, b) - view_transform(F, lut, a); if (255.0f * max3(dl.x, dl.y, dl.z) * float(n) / 16.0f > (f == 2u ? all16 : some)) r = 1e9f; }      // (an edge behind the pane close by; or a shadow's edge on the face: between dark and bright every wrong mean would pass)
            if (f) { dl = abs(view_transform(F, lut, s) - view_transform(F, lut, clamp(s, a, b))); if (255.0f * max3(dl.x, dl.y, dl.z) * float(n) / 16.0f > some * 0.5f) r = 1e9f; }
            else if (n < 16u) r = 1e9f;      // (a face that fills the pixel is no edge: a floor whose pixels are all shaded here has nobody to ask. slivers under 4 samples too, they were compared with any face round them: dark specks on a fence, a wire in dashes)
        }
        if (r > ((p.info & 2u) ? 2.0f : all16)) more |= m & ~got; else if (r > some) more |= l_pick(m & ~got, 4u, 0u);
    }
    if (!LAST && more) {
        for (uint m = more; m; m &= m - 1u) le[atomic_load_explicit(&la[3], memory_order_relaxed) + l_append(la, 1u)] = i << 4 | ctz(m);
        lp[i].mask = p.mask | more << 16;
        return;
    }
    if (!(p.info & 1u)) { acc /= 16.0f; Y /= 16.0f; }
    if (F.pad6 && (LAST || !(p.info & 1u))) { float3 c = float3(mirs[pi].rgb); float y = dot(c, float3(1.0f / 3.0f)); mirs[pi] = half4(half3(y > 1e-6f ? min(c * (Y / y), 6e4f) : float3(Y)), 1.0h); }
    if (F.nrays == 3u) { uint n = popcount(have) + ((p.info & 1u) ? 4u : 0u); out8[pi] = uchar4((p.info & 1u) ? 255 : 0, uchar(n * 15u), LAST ? 255 : 0, 255); return; }      // (--debug lean-map)
    q_write(pi, acc, F, lut, out8, outf);
}
#define LLOOK_ARGS uint i [[thread_position_in_grid]], constant Frame& F [[buffer(13)]], device uchar4* out8 [[buffer(15)]], device float4* outf [[buffer(16)]], texture3d<float> lut [[texture(2)]], device const QPix* qp [[buffer(17)]], \
    device const uint4* qs [[buffer(18)]], device const uint2* ql [[buffer(19)]], device const uint* args [[buffer(27)]], device LPlan* lp [[buffer(20)]], device atomic_uint* la [[buffer(24)]], device uint* le [[buffer(29)]], \
    device const half4* lr [[buffer(21)]], constant QuickP& Q [[buffer(22)]], constant uint4& W [[buffer(23)]], \
    device const packed_float3* pos [[buffer(1)]], device const uint* idx [[buffer(4)]], device const GMesh* mesh [[buffer(6)]], device const GInst* inst [[buffer(7)]], device const uint* qi [[buffer(8)]], device half4* mirs [[buffer(28)]], constant SampleP* SP [[buffer(14)]], texture2d_array<uint> vis [[texture(3)]]
kernel void lean_look(LLOOK_ARGS) { Scn S = {}; S.pos = pos; S.idx = idx; S.mesh = mesh; S.inst = inst; S.F = &F; l_look<false>(i, F, out8, outf, lut, qp, qs, ql, args, lp, la, le, lr, Q, W, SP, S, vis, qi, mirs); }
kernel void lean_join(LLOOK_ARGS) { Scn S = {}; S.pos = pos; S.idx = idx; S.mesh = mesh; S.inst = inst; S.F = &F; l_look<true>(i, F, out8, outf, lut, qp, qs, ql, args, lp, la, le, lr, Q, W, SP, S, vis, qi, mirs); }
#endif
