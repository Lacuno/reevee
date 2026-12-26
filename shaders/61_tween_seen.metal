// `tween_seen` notes for each pixel of a picture what stands in its middle: the thing behind the panes, its distance, what it mirrors, which of the moving things may throw a shadow on it.
// Runs after the raster of every picture of a --tween run. In: the visibility pictures. Out: the tables that `tween` compares.

#if ZN_PART != 2
kernel void tween_seen(uint2 gid [[thread_position_in_grid]], SCENE_ARGS, device uint4* seen [[buffer(16)]], device uint4* mir [[buffer(17)]], constant uint& ask [[buffer(18)]], constant float4* box [[buffer(19)]], constant uint* odd [[buffer(24)]], device half4* mirs [[buffer(27)]]) {
    if (gid.x >= F.width || gid.y >= F.height) return;
    SCENE; uint n = F.width * F.height, pi = gid.y * F.width + gid.x, si = 0u; float best = 1e9f; device uint2* sm = reinterpret_cast<device uint2*>(seen + n);
    for (uint k = 0; k < F.nsamples; ++k) { float2 j = SP[k].jit.xy; float d2 = dot(j, j) + 0.02f * abs(SP[k].lsmp.z); if (d2 < best) { best = d2; si = k; } }
    if (ask & 4u) mirs[pi] = 0.0h;
    constant SampleP& sp = SP[si]; sm[pi] = uint2(0xfffffffeu, 0u); mir[pi] = 0u;
    // (all four tables, before the way out for the sky: the buffer has served another picture)
    device uint4* cells = reinterpret_cast<device uint4*>(tw_glint(seen, n) + ((n + 3u) & ~3u)); tw_glint(seen, n)[pi] = 0.0f; if (all((gid & 1u) == 0u)) cells[tw_cell(gid, uint2(F.width, F.height))] = 0u;
    uint2 id = vis.read(gid, si).xy; seen[pi] = uint4(0xffffffffu, 0u, as_type<uint>(1e9f), 0u); if (id.x == 0xffffffffu) return;
    float3 d = q_ray(F, sp, gid), o = sp.cam_pos.xyz; Hit h = vis_hit(S, id, o, d), h0 = h; uint mark = 0u; float along = dot(d, sp.cam_z.xyz);
    // (glass that lets the view through is no solid thing here, whatever its cover: what one sees lies behind it, straight on, as the shading goes)
    bool clear = false; { Hit g = h; if (!g.ok || g.cov < 0.5f) g = trace_closest(as, S, o, d, F.clip_start, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.5f);
        for (uint k = 0; k < 16u && g.ok && tw_clear(S, g, o, d); ++k) { clear = true; g = trace_closest(as, S, o, d, g.t * 1.00002f + 1e-5f, INFINITY, M_CAM_OPAQUE | M_CAM_TRANSP, 0.5f); }
        if (clear || !h.ok || h.cov < 0.5f) h = g; else if (h.cov < 0.97f && !(ask & 64u)) mark |= TS_VEIL; }
    if (!h0.ok || h0.cov < 0.5f || clear) { mark = TS_PANE;
        // what it looks through, every layer: they all move their own way
        // (in one go, whatever its order, not a ray a layer)
        ThruP all; all.F = &F; all.odd = odd; all.mark = 0u; all.sum = 0u; all.n = 0u;
        each_hit(as, F.rays.thru, ray(o, d, F.clip_start, h.ok ? h.t * 0.99999f : INFINITY), M_CAM_OPAQUE | M_CAM_TRANSP, all);
        mark |= all.mark; uint thru = all.sum, np = all.n;
        // Each pane mirrors a moving thing at a place of its own, with a window seen from the side 60 pixels and more from the first one's image: these images are layers too
        for (uint k = 0; k < np && ((ask >> 8) & 255u); ++k) {
            GInst I = inst[all.inst[k]]; GMesh M = mesh[I.mesh]; uint e = M.idx_off + all.prim[k] * 3u; float3 p0 = xf_point(I, float3(pos[M.vtx_off + idx[e]])), N = normalize(cross(xf_point(I, float3(pos[M.vtx_off + idx[e + 1u]])) - p0, xf_point(I, float3(pos[M.vtx_off + idx[e + 2u]])) - p0));
            if (dot(N, d) > 0.0f) N = -N; float3 P = o + d * all.t[k], R = reflect(d, N); P += N * (1e-4f + 2e-6f * length(P)); if (!tw_crosses(box, (ask >> 8) & 255u, P, R, INFINITY)) continue;
            Hit m = trace_closest(as, S, P, R, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f); if (!m.ok || (m.inst < 2048u && !((odd[66u + (m.inst >> 5)] >> (m.inst & 31u)) & 1u))) continue;
            uint q = (m.inst + 4097u) * 2654435761u; thru += (q ^ (q >> 15)) * 2246822519u; }
        mark |= (((thru * 2654435761u) >> 13) | 1u) << 13; }
#ifdef ZN_BEND
    // What solid glass shows moves in no way that is known here: drawn. So is what mirrors it or is seen through a pane with it behind
    if ((h0.ok && bends(S, h0.inst, h0.prim)) || (h.ok && bends(S, h.inst, h.prim))) mark |= TS_ODD;
    { float w; Hit g = h0; float3 go = o, gd = d; for (uint k = 0; k < 4u && g.ok && !(mark & TS_ODD); ++k) {
        if (bends(S, g.inst, g.prim)) { mark |= TS_ODD; break; }
        Surf s = surface(S, g, gd, g.t, Look{ g.t * F.pixel_angle, float4(o, 1.0f) }); if (s.lobe == LOBE_DIFFUSE || !(s.rough < F.spec_rough_trace)) break;
        float3 Nm = shine_normal(s.N, s.Ng, gd); float f0 = (s.ior - 1.0f) / (s.ior + 1.0f); f0 *= f0 * 2.0f * s.spec; float3 e = s.lobe == LOBE_PRINCIPLED ? spec_albedo(mix(float3(f0), s.base, s.metallic), env_brdf(S, max(dot(Nm, -gd), 1e-4f), s.rough)) : s.base; w = max3(e.x, e.y, e.z) * s.bsdf;
        if (w < 0.02f && s.transmission <= 0.05f) break;
        float3 R = reflect(gd, Nm); if (dot(R, s.Ng) <= 0.0f) R = reflect(gd, s.Ng); go = s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)); gd = R;
        g = trace_closest(as, S, go, gd, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f);
    } }
#endif
    float shine = 0.0f;
    if ((ask & 1u) && h0.ok) {
        Surf s = surface(S, h0, d, h0.t, Look{ h0.t * F.pixel_angle, float4(o, 1.0f) });
        float3 Nm = shine_normal(s.N, s.Ng, d); float f0d = (s.ior - 1.0f) / (s.ior + 1.0f); f0d *= f0d * 2.0f * s.spec; float3 f0 = s.lobe == LOBE_PRINCIPLED ? mix(float3(f0d), s.base, s.metallic) : s.base;
        float3 w = spec_albedo(f0, env_brdf(S, max(dot(Nm, -d), 1e-4f), s.rough)); float wm = max3(w.x, w.y, w.z) * s.bsdf;
        shine = tw_shine(S, F, as, lut, s, h0, d, sp.sun.xyz); if (h0.cov < 0.97f && s.lobe != LOBE_GLOSSY && h0.cov > 0.03f && !(ask & 64u)) mark |= TS_VEIL;
        if (!(mark & (TS_PANE | TS_VEIL)) && s.transmission <= 0.0f && (s.lobe == LOBE_GLOSSY || (1.0f - s.metallic) * max3(s.base.x, s.base.y, s.base.z) < 0.03f)) mark |= TS_PURE;
        if (!(ask & 128u) && wm > 0.2f * (wm + (1.0f - s.metallic) * dot(s.base, float3(0.2126f, 0.7152f, 0.0722f)))) mark |= TS_STRONG;
        bool sharp = s.lobe != LOBE_DIFFUSE && (s.rough < F.spec_rough_trace || s.transmission > 0.0f), flat = dot(s.N, s.Ng) > 0.9995f && tw_flat(S, h0);
#ifdef ZN_LAMPSEE
        // a lamp in the mirror image moves otherwise than what lies behind it
        if (sharp && wm > 0.004f) {
            float3 R = reflect(d, Nm); if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.Ng);
            float3 from = s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)), c = lamps_seen(S, from, R, INFINITY, 0.5f * s.rough * s.rough + 0.002f, 0.0f, false) * w * s.bsdf;
            if (max3(c.x, c.y, c.z) > 0.002f) { Hit m = trace_closest(as, S, from, R, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f); c = lamps_seen(S, from, R, m.ok ? m.t : INFINITY, 0.5f * s.rough * s.rough + 0.002f, 0.0f, false); if (max3(c.x, c.y, c.z) > 0.0f) mark |= TS_ODD; }
        }
#endif
        // what moves, seen in a rough or a curved mirror: its image has soft edges or a motion nobody knows
        if (sharp && wm > 0.004f && (ask >> 16) && !(ask & 8u) && !(flat && s.rough < 0.05f)) { float3 R = reflect(d, Nm); if (tw_meets(box + 2u * ((ask >> 8) & 255u), ask >> 16, s.P, R, 6.0f * s.rough * s.rough + 0.01f)) mark |= TS_ODD; }
        if (sharp && !flat && wm > 0.02f && s.rough < 0.15f && !(ask & 16u)) { mark |= TS_CURVE; float3 R = reflect(d, Nm); if (dot(R, s.Ng) <= 0.0f) R = reflect(d, s.Ng); Hit m = trace_closest(as, S, s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)), R, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f); if (m.ok && m.inst >= 0xffffu) mark |= TS_ODD; sm[pi] = uint2(m.ok ? m.inst & 0xffffu : 0xffffu, as_type<uint>(m.ok ? (h0.t + m.t) * along : 1e9f)); }
        if (s.lobe != LOBE_DIFFUSE && s.rough < F.spec_rough_trace && max3(w.x, w.y, w.z) > (mark ? 0.004f : 0.02f) && flat) {
            float3 R = reflect(d, s.Ng); Hit m = trace_closest(as, S, s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)), R, 0.0f, INFINITY, M_IND_OPAQUE | M_IND_TRANSP, 0.5f);
            // (the mirrored object, 0xffff none; << 16 a hash of what the mirror ray passes on its way, a half clear ribbon)
            ViaP way = { &F, odd, ask, 0u, 0u };
            each_hit(as, F.rays.via, ray(s.P + s.Ng * (1e-4f + 2e-6f * length(s.P)), R, 0.0f, m.ok ? m.t * 0.99999f : INFINITY), M_IND_OPAQUE | M_IND_TRANSP, way);
            mark |= way.mark; uint via = way.sum;
            // the shadow of something that moves, on what a strong mirror shows: nothing in the pictures beside this one tells of it
            uint nc = ask >> 16; if (m.ok && nc && wm > 0.1f && !(ask & 32u)) { constant float4* bc = box + 2u * ((ask >> 8) & 255u); float3 Q = s.P + R * m.t, Nm; vis_geom(S, uint2(m.inst, m.prim), s.P, R, Nm); if (dot(Nm, R) > 0.0f) Nm = -Nm; float3 from = Q + Nm * (1e-4f + 2e-6f * length(Q)); bool dark = false;
                if ((fl(F) & F_SUN) && dot(Nm, sp.sun.xyz) > 0.02f && tw_crosses(bc, nc, from, sp.sun.xyz, INFINITY)) { float3 v = transmittance(as, S, from, sp.sun.xyz, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); dark = max3(v.x, v.y, v.z) < 0.8f; }
                for (uint k = 0; k < min(F.nlights, 31u) && !dark; ++k) { if (lights[k].p.z > 0.5f || lights[k].u.w < 0.5f) continue; float3 to; light_target(lights[k], Q, float2(0.5f), to); to -= from; float l = length(to); if (dot(Nm, to) <= 0.0f || !tw_crosses(bc, nc, from, to, 1.0f)) continue; float3 v = transmittance(as, S, from, to / l, l * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP); dark = max3(v.x, v.y, v.z) < 0.8f; }
                if (dark) mark |= TS_ODD; }
            sm[pi] = uint2((m.ok ? m.inst & 0xffffu : 0xffffu) | (via ^ (via << 16)) & 0xffff0000u, as_type<uint>(m.ok ? (h0.t + m.t) * along : 1e9f)); mark |= TS_MIR | (m.ok && (m.inst >= 0xffffu || tw_odd(odd, m.inst)) ? TS_ODD | TS_ODDMIR : 0u);      // (the table has 16 bits for the object: a mirror that shows one beyond is drawn)
            mir[pi] = uint4(m.ok ? m.prim : 0u, m.ok ? pack_float_to_unorm2x16(m.bary) : 0u, h0.inst, h0.prim);
        }
    }
    if ((ask & 1u) && h.ok && (h.inst != h0.inst || h.prim != h0.prim)) { Surf s = surface(S, h, d, h.t, Look{ h.t * F.pixel_angle, float4(o, 1.0f) }); shine += tw_shine(S, F, as, lut, s, h, d, sp.sun.xyz); }
    tw_glint(seen, n)[pi] = shine;
    uint boxes = (ask >> 8) & 255u; uint4 lamp = 0u; if (h.ok && boxes && all((gid & 1u) == 0u)) {
        float3 Ng; Hit g = vis_geom(S, uint2(h.inst, h.prim), o, d, Ng); (void)g; if (dot(Ng, d) > 0.0f) Ng = -Ng; float3 P = o + d * h.t, from = P + Ng * (1e-4f + 2e-6f * length(P));
        float3 sun = sp.sun4[((gid.x >> 1) & 1u) + (gid.y & 2u)].xyz;
        if ((fl(F) & F_SUN) && dot(Ng, sun) > 0.02f && tw_crosses(box, boxes, from, sun, INFINITY)) { float3 v = transmittance(as, S, from, sun, INFINITY, M_SH_OPAQUE, M_SH_TRANSP); mark |= TS_SUNASK; tw_note(lamp, 31u, v); }
        // every lamp that gives it a twentieth of what the strongest gives, and whose way crosses such a box
        float light[31], most = 0.0f; uint nl = min(F.nlights, 31u); for (uint k = 0; k < nl; ++k) { light[k] = 0.0f; if (lights[k].p.z > 0.5f || lights[k].u.w < 0.5f) continue; float3 L, vis; float so; float3 e = light_irr(as, S, lights[k], P, Ng, Ng, 1e-4f, float2(0.5f), L, so, float3(1.0f), vis); light[k] = max3(e.x, e.y, e.z); most = max(most, light[k]); }
        for (uint k = 0; k < nl; ++k) { if (light[k] <= 0.05f * most || !tw_crosses(box, boxes, from, lights[k].c.xyz - from, 1.05f)) continue;
            float3 to; light_target(lights[k], P, float2(0.5f), to); to -= from; float l = length(to); float3 v = transmittance(as, S, from, to / l, l * 0.9999f, M_SH_OPAQUE, M_SH_TRANSP);
            mark |= TS_LAMPASK; tw_note(lamp, k, v); }
    }
    if (all((gid & 1u) == 0u)) cells[tw_cell(gid, uint2(F.width, F.height))] = lamp;
    if (h0.ok) mark |= tw_odd(odd, h0.inst); if (h.ok) mark |= tw_odd(odd, h.inst);
    if (h.ok) seen[pi] = uint4(h.inst, h.prim, as_type<uint>(h.t * along), mark); else seen[pi].w = mark;
}
#endif
