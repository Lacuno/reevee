//! The frame loop: GPU scene, world-space irradiance cache, per-frame instances and samples, output.
mod opts;
mod tween_plan;
pub(crate) use opts::*;
mod shot;
mod start;
mod write;
use shot::*;
use start::*;
use write::*;
use tween_plan::*;
use crate::points::*;
use crate::records::*;
use crate::samples::*;
use crate::store::{Hash, Meta, Store};
use crate::types::*;
use crate::geometry::*;
use crate::gpu::{self, Accel, Buf, Gpu, InstDesc, Tex};
use crate::scene::{ObjState, Scene, M4};
use glam::Vec3;
use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLPurgeableState, MTLResource, MTLSize};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

/// from this share of a picture's places without light points of their own on, the run says so (`cache_unlit`). and from so many on: where nearly all lies behind glass or leaves some 85
/// places of a picture are asked, and one of them is no fault (good runs have single ones: 3 of 263,133).
const UNLIT_WARN: (f32, usize) = (0.005, 20);
fn too_dark(bad: usize, asked: usize) -> bool {
    bad >= UNLIT_WARN.1 && bad as f32 > UNLIT_WARN.0 * asked as f32
}
#[test]
fn a_few_places_are_no_alarm() {
    // (a picture full of hedge: 85 asked; a picture in the open: 4,128. 5 % of it dark; single ones)
    for (bad, asked, told) in [(0, 0, false), (1, 85, false), (4, 85, false), (40, 85, true), (85, 85, true), (1, 4128, false), (19, 4128, false), (25, 4128, true), (206, 4128, true), (0, 4128, false)] {
        assert_eq!(too_dark(bad, asked), told, "{bad} of {asked}");
    }
}

pub fn run(o: &Opts) -> Result<Stats, String> {
    let Start { t0, sc, w, h, ns, graphs, acols, fixed, bend, gpu, nv, ni, mut tmat, mut gm, ntris, default_mat, base_mats, mats, texs, dummy: _dummy, tex_ids, sky_hash, sky_tex, skyl_tex, lut_tex, lut_n, shaper, b_pos, b_nrm, b_uv, b_idx, b_mat, b_tex, b_dfg, n_attr, attr_tab, attr_span, b_adat, b_atab, base_params, b_par, b_par_cache, load_ms, upload_ms, blas_plan, sun_i, sun_irr, sun_dir, sun_tan, mut flags, mat_keys, dims, shines, own_light, nslots, group, light_ids, ambient, haze, haze_dist } = start(o)?;
    let j = &sc.json;
    let debug = |word: &str| o.debug.split(',').any(|d| d == word);
    let env_f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    let gm_of = |i: usize| graphs.as_ref().map(|g| (&g.materials[i], &acols[..]));
    let no_record = |mi: usize| gm_of(mi).is_some() && sc.raw_materials.get(mi).is_some_and(|r| r.get("emission").is_none() && r.get("base_color").is_none());
    let mem = |what: &str| crate::book::line(what, &gpu.device);
    // (all vertices and triangles lie in shared buffers alone; the CPU reads them there)
    let (pos, nrm, uv, idx): (&[[f32; 3]], &[[f32; 3]], &[[f32; 2]], &[u32]) = (Gpu::read(&b_pos, nv), Gpu::read(&b_nrm, nv), Gpu::read(&b_uv, nv), Gpu::read(&b_idx, ni));
    let attr_dat: &[f32] = Gpu::read(&b_adat, n_attr);

    crate::prof::phase("output buffers");
    // ---- frames
    let mut frames: Vec<i32> = match &o.frames {
        Some(v) => v.clone(),
        None => sc.tracks.iter().map(|t| t.frame).collect(),
    };
    if o.tween > 1 {
        // (a frame is taken from one before it and one after it: in the order of the film, each once, and only those there are)
        for f in frames.iter().filter(|f| !sc.tracks.iter().any(|t| t.frame == **f)) {
            eprintln!("frame {f}: not in tracks.json, skipped");
        }
        frames.retain(|f| sc.tracks.iter().any(|t| t.frame == *f));
        frames.sort();
        frames.dedup();
    }
    let mut b_tween = None;
    let mut b_mir = None;
    let mut b_mirs: Option<Buf> = None; // (a picture's mirror images alone)
    std::fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let b_gm = gpu.buffer_from(&gm);
    // A picture stays in the buffer it was made in, for the writer and for the pictures between it and the next one (`finished`)
    let (out_pool, seen_pool, keep_pool) = (gpu::Pool::new((w * h * 4) as usize, true), gpu::Pool::new((w * h) as usize * 28 + 16 + (w.div_ceil(2) * h.div_ceil(2)) as usize * 16, false), gpu::Pool::new((w * h) as usize * 16, false));
    let b_outf = gpu.buffer(if o.exr || o.pick.is_some() || o.tween > 1 { w as usize * h as usize * 16 } else { 16 });

    let (tx, broken, writers) = writers(o);

    let mut stats = Stats { load_ms, upload_ms, blas_ms: 0.0, cache_ms: vec![], cache_points: 0, cache_hash: 0, frame_gpu_ms: vec![], frame_wall_ms: vec![] };
    crate::prof::phase("layout of the light points and the stage plan");
    let base: Vec<ObjState> = j.objects.iter().enumerate().map(|(i, ob)| ObjState { mesh: sc.mesh_of[i], matrix: ob.matrix, visible: ob.visible, mats: sc.mats_of[i].clone() }).collect();
    // objects that never change over the rendered frames are merged into one BLAS per ray mask (multi-geometry):
    // the export's objects are large merged meshes whose boxes all overlap the subject, so separate instances made
    // every ray walk many BLASes
    // An object is dynamic when any frame of the shot changes it or one of its materials (a fade changes its ray
    // masks). Taken over all of tracks.json, not the rendered frames, so a frame renders the same in any run.
    let mut dynamic = vec![false; j.objects.len()];
    for tr in &sc.tracks {
        for ov in &tr.objects {
            if ov.object < dynamic.len() {
                dynamic[ov.object] = true;
            }
        }
    }
    for (oi, ms) in sc.mats_of.iter().enumerate() {
        if ms.iter().flatten().any(|m| mat_keys.contains_key(m)) {
            dynamic[oi] = true;
        }
    }
    if std::env::var("REEVEE_NO_MERGE").is_ok() {
        dynamic.iter_mut().for_each(|d| *d = true);
    }
    // test switch: every light casts shadows (to test whether the export's shadow flags explain a difference)
    let force_shadow = std::env::var("REEVEE_FORCE_LIGHT_SHADOW").is_ok();
    // test switch: scale every light but the sun (REEVEE_LIGHT_SCALE=0 renders without them)
    let light_scale: f32 = std::env::var("REEVEE_LIGHT_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);

    // EEVEE's light threshold as a cutoff (--light-threshold, for comparisons with an EEVEE picture; off by default)
    let light_cutoff: f32 = if o.light_threshold {
        let t = j.eevee.as_ref().and_then(|e| e.get("light_threshold")).and_then(|x| x.as_f64()).unwrap_or(0.01) as f32;
        eprintln!("lights: EEVEE's light threshold {t} reproduced (influence radius sqrt(P x 0.01 / threshold) m)");
        t
    } else {
        0.0
    };
    let base_sun = (sun_irr, sun_dir, sun_tan);
    // ---- One frame's stage, as pure functions of tracks.json
    let state_of = |tr: &crate::scene::FrameTrack| -> Vec<ObjState> {
        let mut state = base.clone();
        for ov in &tr.objects {
            if ov.object >= state.len() {
                continue;
            }
            let s = &mut state[ov.object];
            if let Some(m) = ov.matrix {
                s.matrix = m;
            }
            if let Some(v) = ov.visible {
                s.visible = v;
            }
            if let Some(m) = ov.mesh {
                s.mesh = Some(m);
            }
            if let Some(m) = &ov.materials {
                s.mats = m.clone();
            }
        }
        state
    };
    struct FrameSet {
        mats: Vec<GMat>,
        transp: Vec<bool>,
        mats_cache: Vec<GMat>,
        params: Vec<[f32; 4]>,
        params_cache: Vec<[f32; 4]>,
        coef: [[f32; 4]; MAX_SLOTS],
        sun_irr: [f32; 4],
        sun_dir: [f32; 4],
        sun_tan: f32,
        gl_render: Vec<GLight>,
        gl_cache: Vec<GLight>,
    }
    let frame_set = |tr: &crate::scene::FrameTrack| -> Result<FrameSet, String> {
        let mut params = base_params.clone();
        let mut params_cache = base_params.clone();
        let mut mats = base_mats.0.clone();
        let mut transp = base_mats.1.clone();
        for (mi, ov) in &tr.materials {
            if *mi < j.materials.len() {
                if let (Some(g), Some(set)) = (&graphs, ov.get("graph_set").and_then(|x| x.as_object())) {
                    for (k, v) in set {
                        for (s, v) in g.resolve(*mi, k, v).map_err(|e| format!("frame {}: {e}", tr.frame))? {
                            params[s] = v;
                            // (ripples that drift change nothing in the stored light, which knows no bumps; it was worked out again for them)
                            if !g.only_bump[s] { params_cache[s] = v; }
                        }
                    }
                }
                let mut raw = sc.raw_materials[*mi].clone();
                if let (Some(r), Some(o2)) = (raw.as_object_mut(), ov.as_object()) {
                    for (k, v) in o2 {
                        r.insert(k.clone(), v.clone());
                    }
                }
                match serde_json::from_value::<crate::scene::MaterialDesc>(raw) {
                    Ok(md) => {
                        let (g, t) = make_gmat(&sc, &md, gm_of(*mi));
                        mats[*mi] = g;
                        transp[*mi] = t;
                    }
                    Err(e) => eprintln!("frame {}: material {mi} override: {e}", tr.frame),
                }
            }
        }
        // A value that changes nothing at what the others are (a pattern whose weight is 0) stands still for the stored light, which was worked out again for it
        if let Some(g) = graphs.as_ref().filter(|_| !debug("no-idle")) {
            for (mi, _) in tr.materials.iter().filter(|(mi, ov)| *mi < j.materials.len() && ov.get("graph_set").is_some()) {
                let spans: Vec<_> = g.materials[*mi].attributes.iter().map(|a| acols.iter().position(|c| c == a).and_then(|c| attr_span[c])).collect();
                for (k, s) in &g.materials[*mi].slots {
                    if s.iter().any(|&s| params_cache[s as usize] != base_params[s as usize]) && g.idle_now(*mi, k, &params_cache, &spans) {
                        s.iter().for_each(|&s| params_cache[s as usize] = base_params[s as usize]);
                    }
                }
            }
        }
        let mut coef = [[0f32; 4]; MAX_SLOTS];
        if let Some(g) = &graphs {
            for mi in (0..j.materials.len()).filter(|&mi| no_record(mi)) {
                let (c, w, m, e) = g.look(mi, &params);
                let t = &mut mats[mi];
                if t.flags & MF_ABSORB == 0 { t.base_color[..3].copy_from_slice(&c); } // (there the glass keeps what it takes away)
                (t.bsdf, t.metallic) = (w, m);
                t.emission[..3].copy_from_slice(&e);
            }
        }
        let mut mats_cache = mats.clone();
        if let Some(g) = graphs.as_ref().filter(|_| !debug("no-idle")) {
            // (of a material with a graph the light passes read the graph alone; its record only helps to choose what gets rays of its own. So the record stands still with the graph)
            for &(mi, _) in tr.materials.iter().filter(|(mi, _)| *mi < j.materials.len() && gm_of(*mi).is_some()) {
                let q = g.materials[mi].param_offset as usize..(g.materials[mi].param_offset + g.materials[mi].param_count) as usize;
                if params_cache[q.clone()] == base_params[q] && mats[mi].flags == base_mats.0[mi].flags {
                    mats_cache[mi] = base_mats.0[mi];
                    if no_record(mi) {
                        let ((c, w, m, e), t) = (g.look(mi, &params_cache), &mut mats_cache[mi]);
                        if t.flags & MF_ABSORB == 0 { t.base_color[..3].copy_from_slice(&c); }
                        (t.bsdf, t.metallic) = (w, m);
                        t.emission[..3].copy_from_slice(&e);
                    }
                }
            }
        }
        let (mut sun_irr, mut sun_dir, mut sun_tan) = (base_sun.0, base_sun.1, base_sun.2);
        for (li, ov) in &tr.lights {
            if Some(*li) == sun_i {
                let l = &j.lights[*li];
                let m: Option<M4> = ov.get("matrix").and_then(|m| serde_json::from_value(m.clone()).ok());
                let mm = m.unwrap_or(l.matrix);
                let d = Vec3::new(mm[2], mm[6], mm[10]).normalize();
                let col: [f32; 3] = ov.get("color").and_then(|c| serde_json::from_value(c.clone()).ok()).unwrap_or(l.color);
                let en = ov.get("energy").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(l.energy);
                let an = ov.get("angle").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(l.angle);
                let vis = ov.get("visible").and_then(|x| x.as_bool()).unwrap_or(l.visible);
                sun_dir = [d.x, d.y, d.z, 0.0];
                sun_irr = if vis { [col[0] * en, col[1] * en, col[2] * en, 1.0] } else { [0.0; 4] };
                sun_tan = (an * 0.5).tan();
            }
        }
        // the other lights
        let mut gl_render: Vec<GLight> = Vec::new();
        let mut gl_cache: Vec<GLight> = Vec::new();
        for &li in &light_ids {
            let ov = tr.lights.iter().find(|x| x.0 == li).map(|x| &x.1);
            let own = own_light.iter().position(|x| *x == li).map(|s| if group.is_some() { 0 } else { s });
            let mut g = make_glight(&j.lights[li], ov, own.map_or(-1, |s| s as i32), light_cutoff);
            if force_shadow {
                g.u[3] = 1.0;
            }
            for c in 0..3 {
                g.rad[c] *= light_scale;
            }
            // a static unshadowed area light is smooth: its direct light goes into the cache (exact per point)
            if own.is_none() && g.u[3] < 0.5 && g.c[3] < 1.5 && j.lights[li].bounces {
                g.p[2] = 1.0;
            }
            gl_render.push(g);
            if !j.lights[li].bounces {
                gl_cache.push(no_glight());
                continue;
            }
            if let (Some(_), Some(top)) = (own, group) {
                let mut r = make_glight(&j.lights[li], sc.tracks[top].lights.iter().find(|x| x.0 == li).map(|x| &x.1), 0, light_cutoff);
                (0..3).for_each(|c| r.rad[c] *= light_scale);
                let (now, full) = (g.rad[0].max(g.rad[1]).max(g.rad[2]), r.rad[0].max(r.rad[1]).max(r.rad[2]));
                if full > 0.0 { // (a black lamp says nothing about the factor)
                    coef[..3].fill([now / full, now / full, now / full, 0.0]);
                }
                g.rad = r.rad;
                g.p[3] = r.p[3];
            } else if let Some(s) = own {
                coef[s] = [g.rad[0], g.rad[1], g.rad[2], 0.0];
                (g.rad[0], g.rad[1], g.rad[2]) = (1.0, 1.0, 1.0);
            }
            gl_cache.push(g);
        }
        Ok(FrameSet { mats, transp, mats_cache, params, params_cache, coef, sun_irr, sun_dir, sun_tan, gl_render, gl_cache })
    };

    let Shot { inst_objs, key_frame, key_state, key_mesh, src, obj_meshes, pre, lay, total, ctri, b_ctri, mut slot_mesh, key_hidden, one_grid, mut unmarked, no_place, b_pts, mut groups_of, ngroups, k_of, rattles, moves, tie_marks, unsure, places, together } = plan_shot(o, &sc, &gpu, &mut gm, &b_gm, &base, &base_mats, graphs.as_ref(), bend.as_ref(), &dynamic, (w, h), &state_of, nrm, nslots)?;
    let key_tr = sc.tracks.iter().find(|t| t.frame == key_frame).unwrap();
    let move_of = |k: usize, st: &ObjState| -> Option<f32> {
        let (oi, m) = (inst_objs[k], st.mesh?);
        if m >= gm.len() || src[m] != src[key_mesh[k]] {
            return None;
        }
        let (a, b, ma, mb) = (&sc.meshes[key_mesh[k]], &sc.meshes[m], &key_state[oi].matrix, &st.matrix);
        Some(a.pos.iter().zip(&b.pos).map(|(p, q)| (xf_point(ma, Vec3::from(*p)) - xf_point(mb, Vec3::from(*q))).length()).fold(0f32, f32::max))
    };

    // instances of a stage, in inst_objs order (an object without a mesh this frame keeps its key mesh, hidden)
    let instances = |state: &[ObjState], fs: &FrameSet| -> (Vec<GInst>, Vec<InstDesc>, Vec<u32>) {
        let mut gi: Vec<GInst> = Vec::new();
        let mut descs: Vec<InstDesc> = Vec::new();
        let mut imats: Vec<u32> = Vec::new();
        for (k, &oi) in inst_objs.iter().enumerate() {
            let s = &state[oi];
            let (mi, shown) = match s.mesh {
                Some(m) if m < gm.len() && gm[m].tri_count > 0 => (m, s.visible),
                _ => (key_mesh[k], false),
            };
            let m = &s.matrix;
            let m3 = mat3_of(m);
            let nmat = m3.inverse().transpose();
            let mat_off = imats.len() as u32;
            let mut transp = false;
            let (mut all_invis, mut all_sh_invis) = (true, true);
            for slot in s.mats.iter() {
                let mm = slot.map(|x| x as u32).unwrap_or(default_mat);
                transp |= fs.transp[mm as usize];
                let g = &fs.mats[mm as usize];
                all_invis &= g.alpha < 1e-4 && g.tex_alpha < 0 && g.emission[..3].iter().all(|&e| e == 0.0);
                all_sh_invis &= (g.flags & MF_SH_ALPHA) != 0 && g.sh_alpha < 1e-4;
                imats.push(mm);
            }
            if s.mats.is_empty() {
                all_invis = false;
                all_sh_invis = false;
                imats.push(default_mat);
            }
            let needs_test = imats[mat_off as usize..].iter().any(|&mm| fs.mats[mm as usize].flags & (MF_ALPHA | MF_CULL) != 0);
            let mat_count = (imats.len() as u32 - mat_off) | if needs_test { 0x8000_0000 } else { 0 } | if unsure[oi] { 0x4000_0000 } else { 0 } | if bend.as_ref().is_some_and(|b| b.flat[oi]) { 0x2000_0000 } else { 0 }; // (bit 30: every hit on it is checked for a tie)
            let ob = &j.objects[oi];
            // ray masks: camera 1/2, shadow 4/8, indirect (diffuse, glossy) 16/32; opaque / with transparency.
            // Fully invisible objects (alpha 0 everywhere: proxies) get no camera / indirect bits, and no
            // shadow bits when their shadow is transparent too: rays never stop at them (it halved the cost of a pass with a proxy over the roof)
            let mut mask = 0u32;
            if shown {
                if ob.visible_camera && !all_invis {
                    mask |= if transp { 2 } else { 1 };
                }
                if ob.cast_shadow && !all_sh_invis {
                    mask |= if transp || bend.as_ref().is_some_and(|b| b.solid[oi]) { 8 } else { 4 };
                }
                if !all_invis {
                    mask |= if transp { 32 } else { 16 };
                    // An object of panes only: a mirror ray goes straight through it (`coverage`), so it need not stop at each face (M_MIR_TRANSP)
                    let panes = imats[mat_off as usize..].iter().all(|&mm| { let g = &fs.mats[mm as usize]; g.zlobe == 2 && g.flags & MF_GRAPH != 0 && g.flags & MF_ALPHA != 0 });
                    if o.lean && transp && !panes {
                        mask |= 128;
                    }
                }
            }
            gi.push(GInst { m: [row(m, 0), row(m, 1), row(m, 2)], n: [nmat.row(0).extend(0.0).into(), nmat.row(1).extend(0.0).into(), nmat.row(2).extend(0.0).into()], mesh: mi as u32, mat_off, mat_count, cache_base: lay.inst_base[k] });
            descs.push(InstDesc { transform: [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]], [m[3], m[7], m[11]]], options: gpu::as_options(mask), mask, ift_offset: 0, as_index: mi as u32 });
        }
        (gi, descs, imats)
    };
    // the static objects (never changed by the shot) merged into one BLAS per ray mask, from the key stage
    let key_fs = frame_set(key_tr)?;
    let (key_gi, key_descs, key_imats) = instances(&key_state, &key_fs);
    // an earlier build, a test: still objects whose mesh stands in the scene so many times stay instances of one structure (0: all still ones are written out into the merged one)
    let often: Vec<bool> = {
        let n = env_f("REEVEE_INSTANCE", 0.0) as usize;
        let mut c = vec![0usize; gm.len()];
        key_mesh.iter().for_each(|&m| c[m] += 1);
        inst_objs.iter().enumerate().map(|(k, _)| n > 0 && c[key_mesh[k]] >= n && gm[key_mesh[k]].tri_count >= 1000).collect()
    };
    let (gblas, whole_blas, groups, b_tmat, gms) = merge_still(o, &sc, &gpu, &gm, idx, &mut tmat, &b_idx, &inst_objs, &key_state, &key_mesh, &k_of, &dynamic, &moves, &places, &together, &unsure, tie_marks, &key_gi, &key_descs, &often);
    stats.blas_ms += gms;
    let (tie_cells, tie_bits) = (tmat.len() as u32 / 2, tmat.len() as u32 / 2 + tmat.len() as u32);
    mem("merged BLAS");
    let (blas, own_ms) = own_structures(&gpu, &gm, &blas_plan, &b_pos, &b_idx, &gblas, |k| dynamic[inst_objs[k]] || key_descs[k].mask == 0 || often[k], &obj_meshes);
    stats.blas_ms += own_ms;
    mem("BLAS per mesh");
    // (the merged ones with the covered faces are for `cache_place` alone: kept only while it may still be asked)
    let whole_blas = std::cell::RefCell::new(whole_blas);
    let all_blas: Vec<Accel> = blas.iter().chain(gblas.iter()).cloned().collect();
    // a stage's TLAS: the merged static groups, then every dynamic instance with a mask
    // `whole`: with the covered faces, which `cache_place` needs to tell a solid's inside from its outside
    let make_tlas_of = |descs: &[InstDesc], whole: bool| -> (Accel, Buf, Buf) {
        let mut tdescs: Vec<InstDesc> = Vec::new();
        let mut tbase: Vec<u32> = Vec::new();
        let mut gobj: Vec<u32> = Vec::new();
        let mut in_group = vec![false; descs.len()];
        for (g, (mask, objs)) in groups.iter().enumerate() {
            tdescs.push(InstDesc { transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], options: gpu::as_options(*mask), mask: *mask, ift_offset: 0, as_index: (blas.len() + g) as u32 });
            tbase.push(gobj.len() as u32);
            for oi in objs {
                let k = k_of[oi];
                in_group[k] = true;
                gobj.push(k as u32);
            }
        }
        for (k, d) in descs.iter().enumerate() {
            if !in_group[k] && d.mask != 0 {
                tdescs.push(*d);
                tbase.push(gobj.len() as u32);
                gobj.push(k as u32);
            }
        }
        let bd = gpu.buffer_from(&tdescs);
        let t = if whole {
            gpu.build_tlas(&blas.iter().chain(whole_blas.borrow().iter()).cloned().collect::<Vec<_>>(), &bd, tdescs.len())
        } else {
            gpu.build_tlas(&all_blas, &bd, tdescs.len())
        };
        (t, gpu.buffer_from(&tbase), gpu.buffer_from(&gobj))
    };
    let make_tlas = |descs: &[InstDesc]| make_tlas_of(descs, false);

    // ---- the cache buffers: one per pass (a local update reads every pass's key values), the points' direct
    // sun and lights (esun), the linear slots and their per-frame combination
    // up to 16 of the shot's cameras (of all of tracks.json, so a frame renders the same in any run), for the cells that get more rays
    let cams: Vec<[[f32; 4]; 5]> = shot_windows(&sc.tracks, 16, w, h).iter().map(|k| k.place_cam(true)).collect();
    if let (false, Some(e)) = (o.no_cache, crate::geometry::store_misses("the cells close to a camera", &cams, &sc.tracks, 16, w, h)) { crate::geometry::store_warns(&e); }
    let ncams = cams.len() as u32;
    let close = !debug("no-close") && !cams.is_empty();
    // Moves the points a..b of the grid out of the solids that stand on their faces (cache_place); returns the GPU ms.
    // Once over all points at the key stage; an object that shows another mesh gets it at its own stage.
    let place = |tl: &Accel, binst: &Buf, tbase: &Buf, gobj: &Buf, a: usize, b: usize| -> f64 {
        let (mut ms, mut start) = (0.0, a);
        let list: Vec<Accel> = blas.iter().chain(whole_blas.borrow().iter()).cloned().collect();
        while start < b && !no_place {
            let end = (start + (1 << 20)).min(b);
            let range = [start as u32, end as u32];
            let cmd = gpu.queue.commandBuffer().unwrap();
            let bound = gpu::Bound {
                tlas: tl,
                blas: &list,
                textures: &[],
                buffers: vec![(1, &b_pos), (4, &b_idx), (6, &b_gm), (7, binst), (11, &b_ctri), (17, &b_pts), (20, tbase), (21, gobj)],
                bytes: vec![(19, bytemuck::bytes_of(&range)), (12, if close { bytemuck::cast_slice(&cams) } else { bytemuck::bytes_of(&range) }), (14, bytemuck::bytes_of(if close { &ncams } else { &0u32 }))],
                tex_slots: vec![],
            };
            gpu::encode(&cmd, &gpu.place, &bound, MTLSize { width: end - start, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
            crate::prof::run(&cmd, "compute");
            ms += gpu::gpu_ms(&cmd);
            start = end;
        }
        ms
    };
    let b_mat_cache = gpu.buffer_from(&mats);
    // the points in groups of the same number of rays (unseen, seen, close), so that no SIMD group waits for one long point; then
    // those that copy one; and where the seen ones and where the copies begin
    let npass = 1 + o.bounces.max(1) as usize;
    let nsl = if group.is_some() { npass - 1 } else { nslots }; // (the group's light, each bounce's part by itself, as the local updates need them)
    let nhs = if group.is_some() { 1 } else { nslots }; // (what is kept of an anchor and mixed: the group's light as one sum)
    let by_rays = |list: Option<&[u32]>| -> (Vec<u32>, usize, usize) {
        let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
        let class = |i: u32| { let p = &pts[i as usize]; if p[0] == u32::MAX { 0 } else if p[0] & PT_SMALL != 0 { 5 } else if p[0] & PT_SEEN != 0 { 2 + (p[2] >> 31) as usize } else if p[0] & PT_COPY != 0 { 4 } else { 1 } };
        let n = list.map_or(total, |l| l.len());
        let c = n.div_ceil(12).max(1);
        let parts: Vec<[Vec<u32>; 6]> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..n).step_by(c).map(|a| sc.spawn(move || {
                let mut v: [Vec<u32>; 6] = Default::default();
                for k in a..(a + c).min(n) {
                    let i = list.map_or(k as u32, |l| l[k]);
                    v[class(i)].push(i);
                }
                v
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut v = Vec::with_capacity(n);
        let mut at = [0; 6];
        for q in [0, 1, 5, 2, 3, 4] {
            at[q] = v.len();
            parts.iter().for_each(|p| v.extend_from_slice(&p[q]));
        }
        (v, at[5], at[4])
    };
    // Which points the shot's cameras see, at the key stage, once with and once without the objects that change
    // (`cache_mark`); returns the GPU ms. Up to 48 cameras of all of tracks.json, so every run of the shot marks the same.
    let coarse: u32 = if debug("no-coarse") { 0 } else { std::env::var("REEVEE_COARSE").ok().and_then(|v| u32::from_str_radix(&v, 16).ok()).unwrap_or(COARSE + 0x0101_0101 * (o.cache_rays / 256).max(1).ilog2()) }; // (more --cache-rays go to what is seen)
    if env_f("REEVEE_CELL_MEAN", 1.0) > 0.0 {
        flags |= F_CELL_MEAN;
    }
    let mflags = flags & !(F_SH_ONEWALK | F_LAMPS_ALL | F_ONCE);
    let mcams = sc.tracks.len().min(48);
    let b_mc = gpu.buffer_from(&shot_windows(&sc.tracks, mcams, w, h).iter().map(|k| k.place_cam(false)).collect::<Vec<_>>());
    if let (false, Some(e)) = (o.no_cache, crate::geometry::store_misses("what the shot's cameras see", Gpu::read(&b_mc, mcams), &sc.tracks, mcams, w, h)) { crate::geometry::store_warns(&e); }
    let b_seen = gpu.buffer(if o.no_cache || coarse == 0 { 16 } else { total * 3 }); // (three planes: seen; in cells over SMALL_PX wide; looked at in any way)
    // a stage to look at, and its cameras (first, end, step)
    struct Stage { tl: Accel, tb: Buf, go: Buf, bi: Buf, bim: Buf, mats: Buf, par: Buf, cams: (usize, usize, usize), near: bool }
    // the points of a..b that the stages show become seen (or copies); returns the GPU ms and (seen, copies, small)
    // `faint`: also what only faint and rough mirror images show (for `find_need`)
    let look = |stages: &[Stage], a: usize, b: usize, faint: bool| -> (f64, [usize; 3]) {
        for q in [a..b, total + a..total + b, 2 * total + a..2 * total + b] {
            Gpu::bytes_mut(&b_seen, total * 3)[q].fill(0);
        }
        let mw = env_f("REEVEE_MARK_W", 960.0) as u32;
        let mh = (mw * h as u32 / w as u32).max(1);
        let mp = [mw, mh, mcams as u32, 0];
        let px = mw as usize * mh as usize;
        let fr = Frame { split: faint as u32, flags: mflags, pixel_angle: 1e-3, clip_start: sc.tracks[0].camera.clip_start, spec_rough_trace: o.spec_trace, npoints: total as u32, acols: acols.len() as u32, tie_cells, tie_bits, ..Default::default() };
        let mut ms = 0.0;
        for s in stages {
            let mut todo: Vec<(usize, usize)> = Vec::new();
            for c in (s.cams.0..s.cams.1).step_by(s.cams.2) {
                match todo.last_mut() {
                    Some(l) if l.1 == c * px && l.1 - l.0 < 8 * px => l.1 += px,
                    _ => todo.push((c * px, (c + 1) * px)),
                }
            }
            for (start, end) in todo {
                let range = [start as u32, end as u32];
                let cmd = gpu.queue.commandBuffer().unwrap();
                let bound = gpu::Bound {
                    tlas: &s.tl,
                    blas: &all_blas,
                    textures: &texs,
                    buffers: vec![(1, &b_pos), (2, &b_nrm), (3, &b_uv), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, &s.bi), (8, &s.bim), (9, &s.mats), (10, &b_tex), (11, &b_ctri), (17, &b_mc), (18, &b_seen), (20, &s.tb), (21, &s.go), (28, &b_dfg), (23, &b_adat), (25, &b_atab), (30, &s.par)],
                    bytes: vec![(13, bytemuck::bytes_of(&fr)), (14, bytemuck::bytes_of(&mp)), (19, bytemuck::bytes_of(&range))],
                    tex_slots: vec![],
                };
                gpu::encode(&cmd, &gpu.mark, &bound, MTLSize { width: end - start, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
                crate::prof::run(&cmd, "compute");
                ms += gpu::gpu_ms(&cmd);
            }
        }
        let (seen, large): (&[u8], &[u8]) = Gpu::read(&b_seen, total * 2).split_at(total);
        let pts: &mut [[u32; 4]] = bytemuck::cast_slice_mut(Gpu::bytes_mut(&b_pts, total * 16));
        let mut near_stage = 0;
        // the points close to what is seen
        let list: Vec<u32> = (a..b).filter(|&i| pts[i][0] != u32::MAX && (seen[i] == 1 || pts[i][0] & PT_SEEN != 0)).map(|i| i as u32).collect();
        for s in stages.iter().filter(|s| s.near && !list.is_empty()) {
            let bl = gpu.buffer_from(&list);
            near_stage += 1;
            let fr = Frame { nrays: 64, near_max: NEAR_M, split: if stages.len() > 1 { env_f("REEVEE_REACH_STEP", 4.0) as u32 } else { 1 }, sample0: near_stage, ..fr };
            let mut start = 0;
            while start < list.len() {
                let end = (start + (1 << 20)).min(list.len());
                let range = [start as u32, end as u32];
                let cmd = gpu.queue.commandBuffer().unwrap();
                let bound = gpu::Bound {
                    tlas: &s.tl,
                    blas: &all_blas,
                    textures: &[],
                    buffers: vec![(1, &b_pos), (2, &b_nrm), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, &s.bi), (11, &b_ctri), (17, &b_pts), (18, &b_seen), (20, &s.tb), (21, &s.go), (27, &bl)],
                    bytes: vec![(13, bytemuck::bytes_of(&fr)), (19, bytemuck::bytes_of(&range))],
                    tex_slots: vec![],
                };
                gpu::encode(&cmd, &gpu.reach, &bound, MTLSize { width: end - start, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
                crate::prof::run(&cmd, "compute");
                ms += gpu::gpu_ms(&cmd);
                start = end;
            }
        }
        let c = (b - a).div_ceil(12).max(1);
        let ns: [usize; 3] = std::thread::scope(|sc| {
            let hs: Vec<_> = pts[a..b].chunks_mut(c).zip(seen[a..b].chunks(c)).zip(large[a..b].chunks(c)).map(|((p, s), l)| sc.spawn(move || {
                let mut ns = [0usize; 3];
                for ((p, &s), &l) in p.iter_mut().zip(s).zip(l) {
                    if p[0] == u32::MAX {
                        continue;
                    }
                    if s == 1 {
                        p[0] |= PT_SEEN;
                        if l == 0 {
                            p[0] |= PT_SMALL;
                            ns[2] += 1;
                        }
                    }
                    if p[0] & PT_SEEN != 0 {
                        ns[0] += 1;
                    } else if s != 0 {
                        p[0] |= PT_NEAR;
                    } else if p[3] & 0xff != 0 && block_mid(p[3] & 0xff, p[2] & 0xffff, (p[2] >> 16) & 0x3fff) != (p[2] & 0xffff, (p[2] >> 16) & 0x3fff) {
                        p[0] |= PT_COPY;
                        ns[1] += 1;
                    }
                }
                ns
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold([0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        });
        (ms, ns)
    };
    // How far each point's light is looked up by what the shot's cameras see: 0 = by nothing, p = its light up to pass p - 1 by the rays of
    // pass p, npass = seen itself or beside something seen. Local updates compute no more than that.
    let need = std::cell::RefCell::new(vec![npass as u8; if o.no_cache { 0 } else { total }]);
    let looked_at: std::cell::RefCell<Vec<Stage>> = Default::default(); // the stages with changing objects that `mark` looked at
    let mark = |bimat: &Buf, binst: &Buf| -> Result<f64, String> {
        if coarse == 0 {
            return Ok(0.0);
        }
        // the stages looked at: every camera sees the shot without the objects that change; and five parts of the shot
        // (none in a shot in which nothing changes), each at one frame's stage
        let (n, m) = (sc.tracks.len(), mcams);
        let mut stages: Vec<Stage> = Vec::new();
        {
            let mut still = key_descs.clone();
            inst_objs.iter().enumerate().filter(|(_, oi)| dynamic[**oi]).for_each(|(k, _)| still[k].mask = 0);
            let (tl, tb, go) = make_tlas(&still);
            stages.push(Stage { tl, tb, go, bi: binst.clone(), bim: bimat.clone(), mats: b_mat_cache.clone(), par: b_par_cache.clone(), cams: (0, m, 1), near: true });
        }
        if dynamic.iter().any(|&d| d) {
            // And the key stage itself, by eight cameras. A mesh that grows is left out below unless it is the key stage's, and that
            // one was often shown at none of the five: a growing strip of tape counted as unseen (an eighth of the rays) and looked quilted
            let (tl, tb, go) = make_tlas(&key_descs);
            stages.push(Stage { tl, tb, go, bi: binst.clone(), bim: bimat.clone(), mats: b_mat_cache.clone(), par: b_par_cache.clone(), cams: (0, m, m.div_ceil(8)), near: true });
            let parts = m.min(5);
            for q in 0..parts {
                let (a, b) = (q * m / parts, (q + 1) * m / parts);
                // (the first and the last frame themselves; else the middle of the part)
                let t = if q == 0 { 0 } else if q + 1 == parts { n - 1 } else { ((a + b) / 2) * (n - 1) / (m - 1).max(1) };
                let st = state_of(&sc.tracks[t]);
                let fs = frame_set(&sc.tracks[t])?;
                let (gi, mut descs, imats) = instances(&st, &fs);
                // (a mesh with another grid than the key stage's has its points marked when it is shown)
                gi.iter().zip(&mut descs).enumerate().filter(|(k, (g, _))| src[g.mesh as usize] != src[key_mesh[*k]]).for_each(|(_, (_, d))| d.mask = 0);
                let (tl, tb, go) = make_tlas(&descs);
                stages.push(Stage { tl, tb, go, bi: gpu.buffer_from(&gi), bim: gpu.buffer_from(&imats), mats: gpu.buffer_from(&fs.mats), par: gpu.buffer_from(&fs.params), cams: (a, b, 1), near: q % 2 == 0 });
            }
        }
        let (ms, ns) = look(&stages, 0, total, true);
        *looked_at.borrow_mut() = stages;
        eprintln!("cache points: of {total}, {} seen by the shot's cameras ({ms:.0} ms), {} of them in cells of a few pixels, {} copy a neighbour", ns[0], ns[2], ns[1]);
        if o.timing {
            let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
            let mut v: Vec<(usize, usize)> = (0..inst_objs.len()).map(|k| { let a = lay.inst_base[k] as usize; (pts[a..a + lay.caps[k] as usize].iter().filter(|p| p[0] != u32::MAX && p[0] & (PT_SEEN | PT_SMALL) == PT_SEEN).count(), k) }).collect();
            v.sort_unstable_by(|a, b| b.cmp(a));
            eprintln!("cache points: most seen, larger: {}", v.iter().take(8).map(|&(n, k)| format!("{} {n}", j.objects[inst_objs[k]].name)).collect::<Vec<_>>().join(", "));
        }
        Ok(ms)
    };
    // the placed points of the objects that may show another mesh for a while
    let mut key_pts: std::collections::HashMap<usize, Vec<[u32; 4]>> = std::collections::HashMap::new();
    let use_cache = !o.no_cache && total > 0;
    let pbuf: Vec<Buf> = (0..if use_cache { npass } else { 1 }).map(|_| gpu.buffer(if use_cache { total * 8 } else { 16 })).collect();
    let b_esun = gpu.buffer(if use_cache { total * 8 } else { 16 });
    let b_slots = gpu.buffer(if use_cache && nslots > 0 { total * 8 * nslots * npass.saturating_sub(1).clamp(1, 3) } else { 16 });
    let b_eslot = gpu.buffer(if use_cache { total * 8 * (nslots + 1) } else { 16 });
    let b_lamp = gpu.buffer(if use_cache { total * 8 } else { 16 }); // this frame's lamps at every point (cache_lamps)
    let b_final = if use_cache && nslots > 0 { gpu.buffer(total * 8) } else { gpu.buffer(16) };
    stats.cache_points = total;
    let b_lights = gpu.buffer(light_ids.len().max(1) * std::mem::size_of::<GLight>());
    // (behind the lamps: HOT_MAX places on hot surfaces, then the table of their densities, HOT_TABLE words; see `find_hot`)
    let hot_table = key_gi.len() + (key_gi.iter().map(|g| gm[g.mesh as usize].tri_count as usize).sum::<usize>()).min(HOT_TABLE) + HOT_TABLE;
    // (the first size: `set_hot` makes room where a scene needs more)
    let b_lights_cache = std::cell::RefCell::new(gpu.buffer((light_ids.len().max(1) + HOT_MAX) * std::mem::size_of::<GLight>() + hot_table * 4));
    let hot = std::cell::Cell::new(0u32); // Frame.hot
    // Glowing things are a good part of what the places stand on: a seen point then chooses among them (`cache_pass_glow`), so many rays of it
    let glow_rays = std::cell::Cell::new(0u32);
    let whole_later_rays = std::cell::Cell::new(false); // --later-rays does not count for now
    let glow_shot = std::cell::Cell::new(false); // the glow changes in this shot
    let many = std::cell::Cell::new(false); // so many points are seen that choosing rays is worth weighing the places (with 20,000 the weighing costs more)
    let glow_max = if nslots == 0 && coarse != 0 { env_f("REEVEE_GLOW_RAYS", GLOW_RAYS as f32) as u32 } else { 0 };
    let b_accum = gpu.buffer(16);
    let b_sel_dummy = gpu.buffer(16);
    // the passes over all points (sel None) or a list of points; returns each pass's GPU ms
    let cflags = flags & !(F_SH_ONEWALK | F_LAMPS_ALL | F_ONCE);
    fixed[1].check(cflags)?;
    let rough_mirrors = fixed[0].mirrors;
    let no_split = debug("no-split");
    let (b_psum, psum_len) = (std::cell::RefCell::new(gpu.buffer(16)), std::cell::Cell::new(16usize));
    let pass_rays = |pass: usize| match pass { 0 => o.cache_rays, 1 => (o.cache_rays / 2).max(16), p => (o.cache_rays2 >> (p - 2)).max(16) };
    // What a change is, for pass 0 of a local update (KEEP_ in the shaders): the changed triangles, before and after, their box,
    // the touch kernel's bits
    struct Change { both: Accel, blas: Vec<Accel>, lo: [f32; 4], hi: [f32; 4], bits: Vec<u8>, whole: bool } // (whole, the lamps' strengths change too, so every point gets their light anew; the sky's stays where nothing moved)
    const KEEP_SKY: u32 = 0x8000_0000;
    const KEEP_FACE: u32 = 0x4000_0000;
    let pass_frame = |pass: usize, sun_irr: [f32; 4], sun_dir: [f32; 4], nl: u32, listed: bool| -> Frame {
        Frame {
            // transmittance in the cache: an any-hit query on opaque casters, then the walk through the
            // transparent ones (one scene's pass 0: 2.7 s; a closest-hit walk over both 4.7 s; any-hit over
            // both first 2.8 s, no gain). The render uses the any-hit-over-both variant (F_SH_ONEWALK).
            flags: cflags,
            sun_irr,
            sun_dir,
            ambient,
            sky_strength: j.world.sky_strength,
            npoints: total as u32,
            nrays: pass_rays(pass),
            pass: pass as u32,
            pixel_angle: 1e-3,
            near_max: 0.25,
            nlights: nl,
            hot: hot.get(),
            pad6: if whole_later_rays.get() { 0 } else { o.later_rays },
            nslots: nslots as u32,
            pad3: listed as u32,
            coarse,
            last: npass as u32 - 1,
            acols: acols.len() as u32,
            tie_cells,
            tie_bits,
            split: glow_rays.get() << 16,
            ..Default::default()
        }
    };
    let around: std::cell::RefCell<Option<Buf>> = Default::default(); // what pass 1 takes for the light of pass 0, instead of that pass's own store
    let run_passes = |tl: &Accel, binst: &Buf, bimat: &Buf, tbase: &Buf, gobj: &Buf, sel: Option<(&Buf, usize)>, passes: std::ops::Range<usize>, sun_irr: [f32; 4], sun_dir: [f32; 4], nl: u32, change: Option<&Change>, wait: bool| -> Vec<f64> {
        let mut pass_ms = vec![0f64; npass];
        // Sorted by their number of rays
        let all = sel.map(|x| x.1).unwrap_or(total);
        let need = need.borrow();
        let what = if sel.is_some() { "update" } else if crate::prof::cur_frame() < 0 { "key" } else { "full" };
        for pass in passes {
            crate::prof::sub(|| format!("{what} pass {pass}"));
            // (a list's points whose light is needed up to this pass)
            let (ours, n, first, copies) = if coarse != 0 {
                let mut part: Option<Vec<u32>> = sel.map(|(b, n)| Gpu::read::<u32>(b, n).iter().copied().filter(|&i| need[i as usize] as usize > pass).collect());
                // pass 0 of a change: nothing to do where neither the sky light nor the sun or a lamp changed (a block's other points; copies follow theirs)
                let change = change.filter(|_| pass == 0);
                if let (Some(c), Some(p)) = (change, &mut part) {
                    let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
                    p.retain(|&i| c.whole || pts[i as usize][0] & PT_COPY != 0 || c.bits[i as usize] & 13 != 0);
                }
                if part.as_ref().is_some_and(|p| p.is_empty()) {
                    continue;
                }
                let (mut v, s, c) = by_rays(part.as_deref());
                if let Some(q) = change {
                    v[..c].iter_mut().for_each(|i| { let b = q.bits[*i as usize]; if b & 24 == 0 { *i |= KEEP_FACE | if b & 1 == 0 { KEEP_SKY } else { 0 } } });
                }
                if o.timing {
                    eprintln!("  {what} pass {pass}: {} points computed, {} seen, {} copies", s, c - s, v.len() - c);
                }
                (Some(gpu.buffer_from(&v)), v.len(), s, c)
            } else {
                (None, all, 0, all)
            };
            let change = change.filter(|_| pass == 0);
            let near_by: Option<Vec<Accel>> = change.map(|c| all_blas.iter().chain(&c.blas).cloned().collect());
            let fr = Frame { box_lo: change.map_or([0.0; 4], |c| c.lo), box_hi: change.map_or([0.0; 4], |c| c.hi), ..pass_frame(pass, sun_irr, sun_dir, nl, sel.is_some() || ours.is_some()) };
            let around = around.borrow();
            let (cin, cout, cpp) = (around.as_ref().filter(|_| pass == 1).unwrap_or(&pbuf[pass.max(1) - 1]), &pbuf[pass], &pbuf[pass.max(2) - 2]);
            let chunk = 1usize << 20;
            let mut start = 0;
            while start < n {
                let end = (start + chunk).min(if start < first { first } else if start < copies { copies } else { n });
                // (threads that share a seen point's rays, where there are few points: up to 2^19 threads)
                let parts = if coarse != 0 && start >= first && start < copies && !no_split { ((1usize << 19) / (end - start)).clamp(1, 16).next_power_of_two().min(16) as u32 } else { 1 };
                if parts > 1 {
                    let need = (end - start) * parts as usize * (1 + nslots) * 16;
                    let mut b = b_psum.borrow_mut();
                    if psum_len.get() < need {
                        psum_len.set(need.next_power_of_two());
                        *b = gpu.buffer(need.next_power_of_two());
                    }
                }
                let ps = b_psum.borrow().clone();
                let (fshare, fgather) = (Frame { split: fr.split | parts, ..fr }, Frame { split: fr.split | parts | 256, ..fr });
                let range = [start as u32, end as u32];
                let cmd = gpu.queue.commandBuffer().unwrap();
                let runs = if parts > 1 { vec![(&fshare, (end - start) * parts as usize), (&fgather, end - start)] } else { vec![(&fr, end - start)] };
                for (fr, width) in runs {
                crate::prof::sub(|| format!("{what} pass {pass}{}", if fr.split & 256 != 0 { ", sums" } else if fr.split & 255 > 1 { ", shared rays" } else if start >= copies { ", copies" } else { "" }));
                let lights_now = b_lights_cache.borrow().clone();
                let bound = gpu::Bound {
                    tlas: tl,
                    blas: near_by.as_ref().unwrap_or(&all_blas),
                    textures: &texs,
                    buffers: vec![(1, &b_pos), (2, &b_nrm), (3, &b_uv), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, binst), (8, bimat), (9, &b_mat_cache), (10, &b_tex), (11, &b_ctri), (12, cin), (29, cpp), (17, &b_pts), (18, cout), (20, tbase), (21, gobj), (22, &lights_now), (28, &b_dfg), (24, &b_slots), (14, &b_eslot), (26, &b_esun), (23, &b_adat), (25, &b_atab), (30, &b_par_cache), (15, &ps), (27, ours.as_ref().or(sel.map(|x| x.0)).unwrap_or(&b_sel_dummy))],
                    bytes: vec![(13, bytemuck::bytes_of(fr)), (19, bytemuck::bytes_of(&range))],
                    tex_slots: vec![(1, &skyl_tex)],
                };
                gpu::encode_with(&cmd, if nslots > 0 { &gpu.cache_own } else if pass > 0 && glow_rays.get() > 0 && hot.get() & 0xffff > 0 { &gpu.cache_glow } else if coarse != 0 { &gpu.cache } else { &gpu.cache_old }, &bound, &[(16, change.map_or(tl, |c| &c.both))], MTLSize { width, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
                }
                if wait {
                    crate::prof::run(&cmd, "compute");
                    pass_ms[pass] += gpu::gpu_ms(&cmd);
                } else {
                    crate::prof::send(&cmd, "compute");
                }
                start = end;
            }
        }
        crate::prof::sub(String::new);
        pass_ms
    };
    // (every pass, esun, the linear slots, the slot lamps' direct light)
    let backup_bufs = |n: usize| -> Vec<Buf> { (0..npass + 1).map(|_| gpu.buffer(n * 8)).chain([nsl.max(1), nslots + 1].map(|c| gpu.buffer(n * 8 * c))).collect() };
    let need_run = |s: &Stage, fr: &Frame, b: &Buf, bl: &Buf, range: [u32; 2]| -> f64 {
        let cmd = gpu.queue.commandBuffer().unwrap();
        let bound = gpu::Bound {
            tlas: &s.tl,
            blas: &all_blas,
            textures: &[],
            buffers: vec![(1, &b_pos), (2, &b_nrm), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, &s.bi), (11, &b_ctri), (12, &pbuf[0]), (17, &b_pts), (18, b), (20, &s.tb), (21, &s.go), (22, &b_mc), (27, bl)],
            bytes: vec![(13, bytemuck::bytes_of(fr)), (19, bytemuck::bytes_of(&range))],
            tex_slots: vec![],
        };
        gpu::encode(&cmd, &gpu.need, &bound, MTLSize { width: (range[1] - range[0]) as usize, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
        crate::prof::run(&cmd, "compute");
        gpu::gpu_ms(&cmd)
    };
    let slot_of = |k: usize| lay.inst_base[k] as usize..(lay.inst_base[k] + lay.caps[k]) as usize;
    // Fills `need`, once a shot (so a frame renders the same in any run): from the points the cameras see and those of their runs of 16 through
    // the rays of the last pass, of the one before ... at the stages `mark` looked at. `sky` computes pass 0 of the points it is given, each before its
    // own rays are followed (which side it looks to is known then). Returns the GPU ms.
    let find_need = |sky: &mut dyn FnMut(&[u32])| -> f64 {
        let mut stages = looked_at.take();
        if coarse == 0 || stages.is_empty() || debug("no-need") {
            return 0.0;
        }
        let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
        let b = gpu.buffer(total);
        let v = Gpu::bytes_mut(&b, total);
        v.fill(0);
        let top = npass as u8;
        let used: &[u8] = &Gpu::read::<u8>(&b_seen, total * 3)[2 * total..];
        for i in par_pick(total, &|i| pts[i][0] != u32::MAX && (pts[i][0] & PT_SEEN != 0 || used[i] != 0)) {
            v[i as usize & !15..(i as usize | 15).min(total - 1) + 1].fill(top);
        }
        // what changes in the shot, all of it but for the largest: it may be anywhere at a frame that was not looked at (all of the largest too: a test shot's light +29 %)
        for (k, _) in inst_objs.iter().enumerate().filter(|(k, oi)| dynamic[**oi] && lay.caps[*k] <= 50_000) {
            v[slot_of(k)].fill(top);
        }
        // what stands in the open (without the objects that change: they hide nothing for good)
        let open = par_pick(total, &|i| v[i] != top && pts[i][0] != u32::MAX && pts[i][0] & PT_COPY == 0);
        let bo = gpu.buffer(total);
        let mut ms = 0.0;
        {
            let (s, bl, step) = (&stages[0], gpu.buffer_from(&open), mcams.div_ceil(env_f("REEVEE_OPEN_CAMS", 48.0) as usize));
            let fr = Frame { flags: cflags, nrays: mcams.div_ceil(step) as u32, near_max: env_f("REEVEE_OPEN_M", 0.03), split: step as u32, clip_start: sc.tracks[0].camera.clip_start, npoints: total as u32, ..Default::default() };
            for start in (0..open.len()).step_by(1 << 20) {
                let end = (start + (1 << 20)).min(open.len());
                ms += need_run(s, &fr, &bo, &bl, [start as u32, end as u32]);
            }
            // (the largest: what stands in the open where they are at the parts of the shot that were looked at)
            let big: Vec<u32> = inst_objs.iter().enumerate().filter(|(k, oi)| dynamic[**oi] && lay.caps[*k] > 50_000).flat_map(|(k, _)| slot_of(k)).filter(|&i| v[i] != top && pts[i][0] != u32::MAX && pts[i][0] & PT_COPY == 0).map(|i| i as u32).collect();
            let bl = gpu.buffer_from(if big.is_empty() { &[0] } else { &big });
            for s in stages.iter().skip(1) {
                for start in (0..big.len()).step_by(1 << 20) {
                    ms += need_run(s, &fr, &bo, &bl, [start as u32, (start + (1 << 20)).min(big.len()) as u32]);
                }
            }
        }
        let found: &[u8] = Gpu::read(&bo, total);
        if let Ok(dir) = std::env::var("REEVEE_DUMP_CACHE") {
            // (test: 0 = not asked whether it stands in the open, 1 = it does not, 2 = it does)
            let mut a = vec![0u8; total];
            open.iter().for_each(|&i| a[i as usize] = 1 + (found[i as usize] != 0) as u8);
            let _ = std::fs::write(format!("{dir}/open.bin"), a);
        }
        let mut nopen = 0;
        for i in open.iter().copied().filter(|&i| found[i as usize] != 0) {
            block_of(i, pts, |q| { v[q] = top; nopen += 1 });
        }
        if stages.len() > 1 {
            stages.remove(0);
        }
        for i in par_pick(total, &|i| v[i] == top && pts[i][0] != u32::MAX && pts[i][0] & PT_COPY != 0) {
            v[copy_of(i, &pts[i as usize]) as usize] = top;
        }
        let mut ns = vec![0usize; npass];
        let mut has_sky = vec![false; total];
        let mut sky_of_new = |v: &[u8]| {
            let new = par_pick(total, &|i| v[i] != 0 && !has_sky[i]);
            new.iter().for_each(|&i| has_sky[i as usize] = true);
            sky(&new);
        };
        for pass in (1..npass).rev() {
            sky_of_new(v);
            crate::prof::sub(|| format!("need {pass}"));
            let list = par_pick(total, &|i| v[i] as usize > pass);
            ns[pass] = list.len();
            let bl = gpu.buffer_from(&list);
            let step = env_f("REEVEE_NEED_STEP", if stages.len() > 1 { 16.0 } else { 4.0 }) as u32;
            let fr = Frame { flags: cflags, nrays: pass_rays(pass), pass: pass as u32, near_max: 0.25, npoints: total as u32, coarse, last: npass as u32 - 1, acols: acols.len() as u32, tie_cells, tie_bits, split: step, ..Default::default() };
            for (q, s) in stages.iter().enumerate() {
                let fr = Frame { sample0: q as u32, ..fr };
                for start in (0..list.len()).step_by(1 << 20) {
                    let end = (start + (1 << 20)).min(list.len());
                    let range = [start as u32, end as u32];
                    ms += need_run(s, &fr, &b, &bl, range);
                }
            }
        }
        sky_of_new(v);
        crate::prof::sub(String::new);
        need.borrow_mut().copy_from_slice(v);
        ns[0] = par_pick(total, &|i| v[i] != 0).len();
        eprintln!("cache points: {nopen} more in the open; looked up by what is seen, up to pass 0, 1, ...: {ns:?} ({ms:.0} ms)");
        ms
    };
    // some rays of the next pass meet points that no ray of `find_need` met: they take a neighbour's light. Each pass has its own: what is needed
    // for the bounces' first passes only has no later ones
    let slot_part = |pass: usize| if pass < 2 { 0 } else { 1 + (pass & 1) }; // (as SL_AT in the shaders)
    // Who takes whose is the same as long as the needs and the meshes are, so a shot whose light changes as a whole again and again (a test shot: 19 stages) works it out once;
    // and the GPU does the copying (a value taken from is never one that takes)
    // Object by object: only where needs, mesh or places changed since the last time (`old`: for each pass the objects to do again)
    struct Fill { need: Vec<u8>, shown: Vec<usize>, from: Vec<Option<Buf>>, old: Vec<Vec<bool>> }
    let new_places: std::cell::RefCell<Vec<usize>> = Default::default(); // objects whose points were written since then
    let filling: std::cell::RefCell<Option<Fill>> = Default::default();
    let again = std::cell::Cell::new(true); // the light is computed as a whole more than once? (A group's hardly ever.) Else a pass's list goes as soon as it was used
    let fill = |nd: &[u8], pass: usize, shown: &[usize]| {
        let mut lists: Vec<(&Buf, usize)> = vec![(&pbuf[pass], 0)];
        if pass == 0 {
            lists.extend([(&b_esun, 0)].into_iter().chain((0..nslots + 1).map(|s| (&b_eslot, s))));
        }
        if pass > 0 {
            lists.extend((0..nslots).map(|s| (&b_slots, slot_part(pass) * nslots + s)));
        }
        let mut kept = filling.borrow_mut();
        let k = kept.get_or_insert_with(|| Fill { need: nd.to_vec(), shown: shown.to_vec(), from: vec![None; npass], old: vec![vec![true; shown.len()]; npass] });
        let mut other = new_places.take();
        if k.shown != shown || k.need != nd {
            other.extend(par_pick(shown.len(), &|o| { let r = lay.inst_base[o] as usize..(lay.inst_base[o] + lay.caps[o]) as usize; k.shown[o] != shown[o] || k.need[r.clone()] != nd[r] }).iter().map(|&o| o as usize));
            for &o in &other {
                let r = lay.inst_base[o] as usize..(lay.inst_base[o] + lay.caps[o]) as usize;
                k.need[r.clone()].copy_from_slice(&nd[r]);
            }
            k.shown.copy_from_slice(shown);
        }
        k.old.iter_mut().for_each(|v| other.iter().for_each(|&o| v[o] = true));
        let from = k.from[pass].get_or_insert_with(|| { let b = gpu.buffer(total * 4); Gpu::bytes_mut(&b, total * 4).fill(0xff); b });
        let which: Vec<usize> = (0..shown.len()).filter(|&o| std::mem::take(&mut k.old[pass][o]) && lay.caps[o] > 0).collect();
        // (no command that reads the list is running: `run` waits)
        fill_from(&lay, nd, pass, Gpu::read(&b_pts, total), &Faces { pos, nrm, idx, gm: &gm, mesh: shown }, env_f("REEVEE_OLD_FILL", 0.0) > 0.0, &which, bytemuck::cast_slice_mut(Gpu::bytes_mut(from, total * 4)));
        let from = &*from;
        let cmd = gpu.queue.commandBuffer().unwrap();
        for (b, s) in lists {
            let p = [(s * total) as u32, total as u32];
            let bound = gpu::Bound { tlas: &all_blas[0], blas: &[], textures: &[], buffers: vec![(1, from), (2, b)], bytes: vec![(14, bytemuck::bytes_of(&p))], tex_slots: vec![] };
            gpu::encode_plain(&cmd, &gpu.fill, &bound, MTLSize { width: total, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
        }
        crate::prof::run(&cmd, "compute");
        drop(cmd);
        if !again.get() {
            k.from[pass] = None;
            k.old[pass].fill(true);
        }
    };
    // puts what pass `pass` added to the lamps' own light to the whole of it
    let add_part = |tl: &Accel, pass: usize| {
        let n = (total * nslots) as u32;
        let p = [0u32, slot_part(pass) as u32 * n, n, 0];
        let cmd = gpu.queue.commandBuffer().unwrap();
        let bound = gpu::Bound { tlas: tl, blas: &[], textures: &[], buffers: vec![(24, &b_slots)], bytes: vec![(14, bytemuck::bytes_of(&p))], tex_slots: vec![] };
        gpu::encode_plain(&cmd, &gpu.add, &bound, MTLSize { width: n as usize, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
        crate::prof::run(&cmd, "compute");
        gpu::gpu_ms(&cmd)
    };
    let mut filled = false; // Such points hold the light of a stage that was computed whole, not the key stage's
    // Small bright things. A lamp's own post a hand away from it, or a shade that shines, is met by few of a point's rays, and as all points send theirs the same ways it drew
    // blotches and wavy streaks over a plain room's walls. So: places on what is far brighter than the rest (pass 0, the sun, the lamps, its own light), spread by the light, get a ray
    // from every seen point in pass 1 (GLight: c = place and places per m2, u = normal). The places' density stands in a table too: a ray that meets such a surface by chance counts for less.
    // Looked for where triangles over HOT times the middle of what is seen stand out (a scene without them traces nothing extra), but then by the CELL of a triangle's
    // grid and from HOT_LOW times on: a post's triangle is as long as the post and glows at its top only, and rays that met that end by chance were nearly alone to find it.
    // And at every stage whose light is computed whole, with what moves: a moving lamp's shade is as bright as a still one's.
    let strongest: Vec<f32> = { let mut v = vec![0f32; nslots]; if nslots > 0 { for t in &sc.tracks { let c = frame_set(t)?.coef; v.iter_mut().zip(c).for_each(|(a, c)| *a = a.max(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])) } } v };
    // `light`: computes pass 0 at a list of points. Returns the points that were needed for it alone, which it marks in `need`.
    // The table: per instance where its triangles begin (or none), per triangle where its cells begin (0: none), per cell the density.
    struct Hot { places: Vec<GLight>, table: Vec<u32>, objs: Vec<bool>, n: u32, glows: bool, first: bool }
    let middle = std::cell::Cell::new(0f32); // of what is seen: as `find_hot` found it last
    let only_hot: std::sync::RwLock<std::collections::HashSet<u32>> = Default::default(); // points that only the key stage's bright surfaces need
    let hot_key: std::cell::RefCell<Option<Hot>> = Default::default(); // the key stage's
    let set_hot = |h: Option<&Hot>| {
        if let Some(h) = h {
            let (lamps, head) = (light_ids.len() * std::mem::size_of::<GLight>(), (light_ids.len() + HOT_MAX) * std::mem::size_of::<GLight>());
            // The table has a word for every triangle of every object with a bright one: in a scene full of leaves (18 M of them placed) that is more than the first size holds
            let mut b = b_lights_cache.borrow_mut();
            if objc2_metal::MTLBuffer::length(&**b) < head + h.table.len() * 4 {
                let more = gpu.buffer(head + h.table.len() * 4);
                Gpu::write(&more, Gpu::read::<u8>(&b, lamps));
                *b = more;
            }
            Gpu::write_at(&b, light_ids.len(), &h.places);
            Gpu::write_at(&b, head / 4, &h.table);
        }
        if let Some(h) = h.filter(|h| h.first) { glow_rays.set(if many.get() && (h.glows || glow_shot.get()) { glow_max } else { 0 }) } // (the look after pass 1 belongs to the same stage)
        hot.set(h.map_or(0, |h| (light_ids.len() as u32) << 16 | h.n));
    };
    // `again`: after pass 1, for the later bounces. What a glowing thing lights is known only then (a lamp's light is in pass 0 already).
    let find_hot = |again: bool, gi: &[GInst], descs: &[InstDesc], fs: &FrameSet, imats: &[u32], light: &mut dyn FnMut(&[u32])| -> (Option<Hot>, Vec<u32>) {
        let hot_at = env_f("REEVEE_HOT", 12.0);
        if coarse == 0 || debug("no-hot") {
            return (None, vec![]);
        }
        let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
        let (c0, sun): (&[[u16; 4]], &[[u16; 4]]) = (Gpu::read(&pbuf[0], total), Gpu::read(&b_esun, total));
        let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let c1: &[[u16; 4]] = Gpu::read(&pbuf[again as usize], total);
        // (a lamp with a buffer of its own: as bright as it ever is)
        let own: &[[u16; 4]] = Gpu::read(&b_eslot, total * (nslots + 1));
        let lit = |i: usize| if again { lum(half_rgb(&c1[i])) } else { lum(half_rgb(&c0[i])) + lum(half_rgb(&sun[i])) + (0..nslots).map(|s| strongest[s] * lum(half_rgb(&own[s * total + i]))).sum::<f32>() };
        let here: Vec<usize> = (0..gi.len()).filter(|&k| descs[k].mask & MASK_IND != 0).collect();
        let work: Vec<(usize, usize, usize)> = here.iter().flat_map(|&k| { let n = gm[gi[k].mesh as usize].tri_count as usize; (0..n).step_by(20_000).map(move |a| (k, a, (a + 20_000).min(n))) }).collect();
        // a triangle's points, `step` of them on each side
        let each = |k: usize, t: usize, step: usize, f: &mut dyn FnMut(usize)| {
            let (g, m) = (&gi[k], &gm[gi[k].mesh as usize]);
            for side in 0..1 + (m.cache_two_sided != 0) as usize {
                let off = g.cache_base as usize + side * m.cache_half as usize;
                if m.cache_vertex_mode != 0 {
                    (0..3).for_each(|c| f(off + idx[m.idx_off as usize + 3 * t + c] as usize));
                } else {
                    let c = ctri[m.tri_off as usize + t];
                    let r = (c[1] & 0xffff) as usize;
                    let n = (r + 1) * (r + 2) / 2;
                    (0..n).step_by((n / step).max(1)).for_each(|i| f(off + c[0] as usize + i));
                }
            }
        };
        let look_of = |k: usize, t: usize| -> (f32, f32) { // (what it throws back of its light, its own)
            let (g, m) = (&gi[k], &gm[gi[k].mesh as usize]);
            let slot = (tmat[m.tri_off as usize + t] as u32 & 0xfff).min((g.mat_count & 0x1fff_ffff) - 1);
            let mt = &fs.mats_cache[imats[(g.mat_off + slot) as usize] as usize];
            (if mt.flags & MF_ABSORB != 0 { 0.0 } else { mt.bsdf } * lum([mt.base_color[0], mt.base_color[1], mt.base_color[2]]) / std::f32::consts::PI, if again { 0.0 } else { lum([mt.emission[0], mt.emission[1], mt.emission[2]]) })
        };
        let corners = |k: usize, t: usize| -> [Vec3; 3] {
            let (g, m) = (&gi[k], &gm[gi[k].mesh as usize]);
            [0, 1, 2].map(|c| { let p = pos[(m.vtx_off + idx[m.idx_off as usize + 3 * t + c]) as usize]; Vec3::from(std::array::from_fn(|r| g.m[r][0] * p[0] + g.m[r][1] * p[1] + g.m[r][2] * p[2] + g.m[r][3])) })
        };
        let area = |q: [Vec3; 3]| 0.5 * (q[1] - q[0]).cross(q[2] - q[0]).length();
        // the triangles `f` gives a value for
        let sift = |f: &(dyn Fn(usize, usize) -> Option<f32> + Sync)| -> Vec<(usize, usize, f32)> {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let mut v: Vec<(usize, usize, f32)> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..12).map(|_| sc.spawn(|| {
                    let mut v = vec![];
                    while let Some(&(k, a, b)) = work.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        v.extend((a..b).filter_map(|t| f(k, t).map(|x| (k, t, x))));
                    }
                    v
                })).collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            v.sort_unstable_by_key(|x| (x.0, x.1));
            v
        };
        let (mean, mut list) = {
            let nd = need.borrow();
            let nd: &[u8] = &nd;
            let e = |i: usize| (pts[i][0] != u32::MAX && nd[i] != 0).then(|| lit(i));
            let seen = par_pick(total, &|i| pts[i][0] != u32::MAX && pts[i][0] & PT_SEEN != 0);
            let mean = seen.iter().step_by(1 + seen.len() / 200_000).filter_map(|&i| e(i as usize)).fold((0f64, 0f64), |a, x| (a.0 + x as f64, a.1 + 1.0));
            let mean = (mean.0 / mean.1.max(1.0)) as f32 * 0.5 / std::f32::consts::PI;
            if !again { middle.set(mean); many.set(seen.len() > 300_000); }
            // does anything stand out?
            // (without the points that are known only because the key stage's bright surfaces wanted them: the answer must not hang on what shone there)
            let only: &std::collections::HashSet<u32> = &only_hot.read().unwrap();
            let first = sift(&|k, t| {
                let (mut s, mut n) = (0f32, 0f32);
                each(k, t, 12, &mut |i| if let (Some(x), false) = (e(i), only.contains(&(i as u32))) { s += x; n += 1.0 });
                let (refl, own) = look_of(k, t);
                let l = s / n.max(1.0) * refl + own;
                (l > hot_at * mean && l.is_finite()).then(|| l * area(corners(k, t)))
            });
            let sum: f64 = first.iter().map(|x| x.2 as f64).sum();
            if sum < env_f("REEVEE_HOT_SUM", 0.05) as f64 * mean as f64 || sum <= 0.0 {
                return (None, vec![]);
            }
            let low = env_f("REEVEE_HOT_LOW", 4.0) * mean;
            (mean, sift(&|k, t| {
                let mut top = 0f32;
                each(k, t, usize::MAX, &mut |i| if let Some(x) = e(i) { top = top.max(x) });
                let (refl, own) = look_of(k, t);
                let l = top * refl + own;
                (l > low && l.is_finite()).then_some(l)
            }))
        };
        let cells = |k: usize, t: usize| { let m = &gm[gi[k].mesh as usize]; if m.cache_vertex_mode != 0 { 1 } else { (ctri[m.tri_off as usize + t][1] & 0xffff) as usize } };
        // (no room for all: the brightest)
        let size = |l: &[(usize, usize, f32)]| l.iter().map(|&(k, t, _)| cells(k, t).pow(2)).sum::<usize>();
        if size(&list) > HOT_TABLE {
            list.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then((a.0, a.1).cmp(&(b.0, b.1))));
            let mut left = HOT_TABLE;
            list.retain(|&(k, t, _)| { let n = cells(k, t).pow(2); let ok = n <= left; if ok { left -= n } ok });
            list.sort_unstable_by_key(|x| (x.0, x.1));
        }
        let mut new = vec![];
        {
            let mut nd = need.borrow_mut();
            for &(k, t, _) in &list {
                each(k, t, usize::MAX, &mut |i| for q in [i, if pts[i][0] != u32::MAX && pts[i][0] & PT_COPY != 0 { copy_of(i as u32, &pts[i]) as usize } else { i }] {
                    if pts[q][0] != u32::MAX && nd[q] == 0 { nd[q] = 1; new.push(q as u32); }
                });
            }
        }
        new.sort_unstable();
        light(&new);
        // the cells' light (the mean of their corners, the buried ones left out, over both sides), then their densities
        let mut table = vec![u32::MAX; gi.len()];
        let mut lit_cells: Vec<(usize, usize, u32, f32, f32)> = vec![]; // (instance, triangle, cell, light, area)
        for &(k, t, _) in &list {
            let m = &gm[gi[k].mesh as usize];
            if table[k] == u32::MAX {
                table[k] = table.len() as u32;
                table.resize(table.len() + m.tri_count as usize, 0);
            }
            let (r, (refl, own)) = (cells(k, t), look_of(k, t));
            let at = table.len();
            let first = table[k] as usize + t;
            table[first] = at as u32;
            table.resize(at + r * r, 0);
            let a = area(corners(k, t)) / (r * r) as f32;
            let grid = |i: usize, j: usize| i * (r + 1) - (i * i.wrapping_sub(1)) / 2 + j;
            for j in 0..r {
                for i in 0..r - j {
                    for up in 0..if i + j + 2 > r { 1 } else { 2 } {
                        let q = if up == 0 { [(i, j), (i + 1, j), (i, j + 1)] } else { [(i + 1, j + 1), (i + 1, j), (i, j + 1)] };
                        let (mut s, mut n, mut s1) = (0f32, 0f32, 0f32);
                        for side in 0..1 + (m.cache_two_sided != 0) as usize {
                            let off = gi[k].cache_base as usize + side * m.cache_half as usize;
                            for (c, &(i, j)) in q.iter().enumerate() {
                                let p = off + if m.cache_vertex_mode != 0 { idx[m.idx_off as usize + 3 * t + c] as usize } else { ctri[m.tri_off as usize + t][0] as usize + grid(i, j) };
                                s1 += lit(p);
                                if matches!(c0[p][3], 0x3c00 | 0x4200) { s += lit(p); n += 1.0 }
                            }
                        }
                        let l = if n > 0.0 { s / n } else { s1 / 3.0 } * refl + own;
                        if l > 0.0 && l.is_finite() && a > 0.0 { lit_cells.push((k, t, (j * (2 * r - j) + 2 * i + up) as u32, l, a)); }
                    }
                }
            }
        }
        let sum: f64 = lit_cells.iter().map(|x| x.3 as f64 * x.4 as f64).sum();
        if sum <= 0.0 {
            return (None, new);
        }
        let glows = !again && lit_cells.iter().filter(|x| look_of(x.0, x.1).1 > 0.0).map(|x| x.3 as f64 * x.4 as f64).sum::<f64>() > 0.1 * sum;
        // (where each point chooses its rays among them, there are more to choose from)
        let choose = glow_max > 0 && if again { glow_rays.get() > 0 } else { many.get() && (glows || glow_shot.get()) };
        let hot_n = (env_f("REEVEE_HOT_N", if o.bright_places > 0 && !choose { o.bright_places } else if choose { HOT_MAX } else { HOT_N } as f32) as usize).clamp(1, HOT_MAX);
        eprintln!("cache: small bright surfaces: {} triangles, {} cells, light {:.3} m2 of the middle: {hot_n} places on them get rays", list.len(), lit_cells.len(), sum / mean as f64);
        if o.timing {
            let mut by: std::collections::BTreeMap<usize, (f64, f64, f64)> = Default::default();
            for x in &lit_cells { let e = by.entry(x.0).or_default(); let l = x.3 as f64 * x.4 as f64 / sum; e.0 += l; e.1 += x.4 as f64; e.2 += l * (look_of(x.0, x.1).1 / x.3) as f64; }
            let mut v: Vec<_> = by.into_iter().collect();
            v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            eprintln!("  bright (share of the light, m2, of it its own): {}", v.iter().take(12).map(|(k, x)| format!("{} {:.3} {:.1} {:.3}", j.objects[inst_objs[*k]].name, x.0, x.1, x.2)).collect::<Vec<_>>().join(", "));
        }
        let dens = |l: f32| (hot_n as f64 * l as f64 / sum) as f32;
        for &(k, t, c, l, _) in &lit_cells {
            let at = table[table[k] as usize + t] + c;
            table[at as usize] = dens(l).to_bits();
        }
        let mut upto = 0f64;
        let ends: Vec<f64> = lit_cells.iter().map(|x| { upto += x.3 as f64 * x.4 as f64; upto }).collect();
        let places: Vec<GLight> = (0..hot_n).map(|n| {
            let (k, t, c, l, _) = lit_cells[ends.partition_point(|&s| s < (n as f64 + 0.5) / hot_n as f64 * sum).min(lit_cells.len() - 1)];
            let r = cells(k, t);
            let j = (0..r).rev().find(|&j| j * (2 * r - j) <= c as usize).unwrap();
            let c = c as usize - j * (2 * r - j);
            let (i, up) = (c / 2, c % 2 == 1);
            let (x, y) = ((0.5 + 0.754_877_7 * n as f32).fract(), (0.5 + 0.569_840_3 * n as f32).fract());
            let (x, y) = if (x + y > 1.0) != up { (1.0 - x, 1.0 - y) } else { (x, y) };
            let q = corners(k, t);
            let (a, u, v) = (q[0], q[1] - q[0], q[2] - q[0]);
            GLight { c: (a + u * ((i as f32 + x) / r as f32) + v * ((j as f32 + y) / r as f32)).extend(dens(l)).into(), u: u.cross(v).normalize().extend(0.0).into(), ..Default::default() }
        }).collect();
        // (where a glow changes, a thing that gives a fiftieth of this light at most may move without all light being computed anew: a fan in the shine of a pipe)
        let mut share = vec![0f64; gi.len()];
        lit_cells.iter().for_each(|x| share[x.0] += x.3 as f64 * x.4 as f64 / sum);
        let objs = (0..gi.len()).map(|k| table[k] != u32::MAX && (!glow_shot.get() || !many.get() || share[k] > 0.02)).collect();
        (Some(Hot { places, table, objs, n: hot_n as u32, glows, first: !again }), new)
    };
    let key_middle = std::cell::Cell::new(0f32); // the middle of what is seen at the key stage
    // save (gather) or restore (scatter) every cache buffer at a list of points
    // (sent: whoever reads or writes these values on the CPU waits first, `prof::sent_ms`)
    let copy_points = |sel: &Buf, n: usize, backup: &[Buf], restore: bool| {
        let cmd = gpu.queue.commandBuffer().unwrap();
        // (esun twice: with the slots, then with the slot lamps' direct light)
        let fulls: Vec<&Buf> = pbuf.iter().chain([&b_esun, &b_esun]).collect();
        for (i, full) in fulls.iter().enumerate() {
            let last = i >= npass;
            let prm = [n as u32, restore as u32, if i > npass { nslots as u32 + 1 } else if last { nsl as u32 } else { 0 }, total as u32];
            let bound = gpu::Bound {
                tlas: &all_blas[0],
                blas: &[],
                textures: &[],
                buffers: vec![(1, sel), (2, full), (3, &backup[i.min(npass)]), (4, if i > npass { &b_eslot } else { &b_slots }), (5, &backup[npass + 1 + (i > npass) as usize])],
                bytes: vec![(6, bytemuck::cast_slice(&prm))],
                tex_slots: vec![],
            };
            gpu::encode_plain(&cmd, &gpu.copy, &bound, MTLSize { width: n.max(1), height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
        }
        crate::prof::send(&cmd, "compute");
    };

    // Which points a change from the stage `old` to the stage `new` reaches: the touch kernel, against the triangles that are in one of the two and not in the other. a closure of its
    // own, as the pictures between two anchors ask too (`--local-mix`). `cbi`, `cdescs`: the new stage as the cache sees it. Returns the change and the GPU ms.
    type StageOf<'a> = (&'a [GInst], &'a [InstDesc], &'a [ObjState]);
    // `least`: what part of a point's rays must meet the change (0: one is enough); `asked`: only points that are needed up to so many passes; `not`: things whose own points are not asked
    let touch_of = |old: StageOf, new: StageOf, cdescs: &[InstDesc], cbi: &Buf, changed: &[usize], same_mats: &[bool], reach: f32, fs: &FrameSet, (least, asked, not): (f32, u8, &[usize])| -> (Change, f64) {
        let mut ms = 0.0;
        let ind = MASK_IND;
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let (mut any_tr, mut any_mat) = (false, false);
        let mut od: Vec<InstDesc> = Vec::new();
        let mut nd: Vec<InstDesc> = Vec::new();
        let mut rest = cdescs.to_vec();
        let (mut didx, mut dplan): (Vec<u32>, Vec<Vec<(usize, usize, usize)>>) = (Vec::new(), Vec::new());
        for (ci, &k) in changed.iter().enumerate() {
            let oi = inst_objs[k];
            rest[k].mask = 0;
            // only the triangles that are in one of the two stages and not in the other (a wall whose
            // reveal moves, a tape being laid); all of them when the material or the visibility changed
            let sides = [(old.0[k].mesh as usize, &old.2[oi].matrix), (new.0[k].mesh as usize, &new.2[oi].matrix)];
            let keys: Vec<Vec<[[u32; 3]; 3]>> = if same_mats[ci] && old.1[k].mask == new.1[k].mask { sides.iter().map(|&(mi, m)| tri_keys(&sc.meshes[mi], m)).collect() } else { vec![vec![], vec![]] };
            let sets: Vec<std::collections::HashSet<&[[u32; 3]; 3]>> = keys.iter().map(|v| v.iter().collect()).collect();
            for (side, (src_d, out)) in [(&old.1[k], &mut od), (&new.1[k], &mut nd)].into_iter().enumerate() {
                let mut d = *src_d;
                let (mi, m) = sides[side];
                let io = didx.len();
                if d.mask != 0 {
                    let ms = &sc.meshes[mi];
                    for (t, c) in ms.idx.chunks_exact(3).enumerate() {
                        if keys[side].get(t).is_some_and(|x| sets[1 - side].contains(x)) {
                            continue;
                        }
                        didx.extend_from_slice(c);
                        for &i in c {
                            let q = xf_point(m, Vec3::from(ms.pos[i as usize]));
                            lo = lo.min(q);
                            hi = hi.max(q);
                        }
                    }
                }
                let nt = (didx.len() - io) / 3;
                if nt == 0 {
                    d.mask = 0;
                }
                d.as_index = dplan.len() as u32;
                dplan.push(vec![(gm[mi].vtx_off as usize, io, nt)]);
                any_tr |= d.mask & (8 | 32) != 0;
                if !same_mats[ci] && d.mask & ind != 0 {
                    d.mask |= 64;
                    any_mat = true;
                }
                out.push(d);
            }
        }
        let (rt, rtb, rgo) = make_tlas(&rest);
        if didx.is_empty() {
            didx.extend([0, 0, 0]);
            dplan[0] = vec![(0, 0, 1)]; // (all hidden; the masks are 0)
        }
        let (dblas, _) = gpu.build_blas_groups(&b_pos, &gpu.buffer_from(&didx), &dplan, false);
        let ot = gpu.build_tlas(&dblas, &gpu.buffer_from(&od), od.len());
        let nt = gpu.build_tlas(&dblas, &gpu.buffer_from(&nd), nd.len());
        // both states together: one ray through it tells that most rays meet no change at all
        let bd: Vec<InstDesc> = od.iter().chain(&nd).copied().collect();
        let abt = gpu.build_tlas(&dblas, &gpu.buffer_from(&bd), bd.len());
        let tp = TouchP { lo: (lo - Vec3::splat(1e-3)).extend(reach).into(), hi: (hi + Vec3::splat(1e-3)).extend(least).into(), k0: o.cache_rays, k1: (o.cache_rays / 2).max(16), any_tr: any_tr as u32, any_mat: any_mat as u32 };
        let fr = Frame { flags: cflags, sun_irr: fs.sun_irr, sun_dir: fs.sun_dir, near_max: 0.25, nlights: fs.gl_cache.len() as u32, hot: hot.get(), npoints: total as u32, coarse, last: npass as u32 - 1, ..Default::default() };
        let bout = gpu.buffer(total);
        let nd = need.borrow();
        let nd: &[u8] = &nd;
        let mut list = par_pick(total, &|i| nd[i] >= asked);
        if !not.is_empty() { list.retain(|&i| !not.iter().any(|&k| slot_of(k).contains(&(i as usize)))); }
        let bl = gpu.buffer_from(&list);
        let tblas: Vec<Accel> = all_blas.iter().chain(&dblas).cloned().collect();
        let mut start = 0;
        while start < list.len() {
            let end = (start + (1 << 21)).min(list.len());
            let range = [start as u32, end as u32];
            let cmd = gpu.queue.commandBuffer().unwrap();
            let lights_now = b_lights_cache.borrow().clone();
            let bound = gpu::Bound {
                tlas: &rt,
                blas: &tblas,
                textures: &[],
                buffers: vec![(1, &b_pos), (2, &b_nrm), (4, &b_idx), (6, &b_gm), (7, cbi), (11, &b_ctri), (12, &pbuf[0]), (17, &b_pts), (18, &bout), (20, &rtb), (21, &rgo), (22, &lights_now), (27, &bl)],
                bytes: vec![(13, bytemuck::bytes_of(&fr)), (14, bytemuck::bytes_of(&tp)), (19, bytemuck::bytes_of(&range))],
                tex_slots: vec![],
            };
            gpu::encode_with(&cmd, &gpu.touch, &bound, &[(15, &ot), (16, &nt), (3, &abt)], MTLSize { width: end - start, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
            crate::prof::run(&cmd, "compute");
            ms += gpu::gpu_ms(&cmd);
            start = end;
        }
        let mut v = Gpu::read::<u8>(&bout, total).to_vec();
        // the changed objects' own points, where their surface moved (or is another mesh)
        for &k in changed {
            let oi = inst_objs[k];
            let (km, cm) = (old.0[k].mesh as usize, new.0[k].mesh as usize);
            if new.1[k].mask == 0 {
                continue;
            }
            let base = lay.inst_base[k] as usize;
            if src[km] != src[cm] || old.1[k].mask == 0 {
                v[base..base + lay.caps[k] as usize].fill(15);
                if o.timing {
                    eprintln!("  own points of {}: all {}", j.objects[oi].name, lay.caps[k]);
                }
                continue;
            }
            let (a, b) = (&sc.meshes[km], &sc.meshes[cm]);
            let (ma, mb) = (&old.2[oi].matrix, &new.2[oi].matrix);
            let moved: Vec<bool> = a.pos.iter().zip(&b.pos).map(|(p, q)| xf_point(ma, Vec3::from(*p)).distance(xf_point(mb, Vec3::from(*q))) > 1e-5).collect();
            let mut own: Vec<u32> = Vec::new();
            for (t, c) in a.idx.chunks_exact(3).enumerate() {
                if c.iter().any(|&i| moved[i as usize]) {
                    tri_points(&lay, &gm, idx, lay.inst_base[k], km, t, &mut own);
                }
            }
            own.iter().for_each(|&p| v[p as usize] = 15);
        }
        par_each(&mut v, &|i, x| if nd[i] == 0 { *x = 0 });
        (Change { both: abt, blas: dblas, lo: tp.lo, hi: tp.hi, bits: v, whole: false }, ms)
    };
    // A second base beside the key stage. A shot whose glow is another than at the key stage for a while computed ALL light at each anchor of that while, though only a fan turned: every
    // stage was worked out from the key stage. Now the key stage with that glow is computed once, and what else moves is a local update of it (`steps`).
    struct Base { sig: Vec<u8>, hot: Option<Hot>, later: Option<Option<Hot>>, saved: Vec<(Buf, usize, Vec<Buf>)>, need: Vec<(usize, Vec<u8>)>, filled: bool, rep: Vec<Vec<[u16; 4]>>, rep_slot: Vec<Vec<[u16; 4]>> }
    enum Step { Whole, Base, Local }
    // how a stage differs from the key stage, as the light cache sees it (sig: everything its cache depends on)
    struct CacheStage {
        all_change: bool,
        changed: Vec<usize>,
        changed_same_mats: Vec<bool>,
        changed_reach: Vec<f32>,
        attached: usize,
        cgi: Vec<GInst>,
        cdescs: Vec<InstDesc>,
        geo_sig: Vec<u8>,
        sig: Vec<u8>,
    }
    let cache_stage = |state: &[ObjState], fs: &FrameSet, gi: &[GInst], descs: &[InstDesc], imats: &[u32]| -> CacheStage {
        // which objects differ from the key stage (as the cache sees them)
        let all_change = fs.sun_irr != key_fs.sun_irr || fs.sun_dir != key_fs.sun_dir || bytemuck::cast_slice::<GLight, u8>(&fs.gl_cache) != bytemuck::cast_slice::<GLight, u8>(&key_fs.gl_cache);
        let mut changed: Vec<usize> = Vec::new();
        let mut changed_same_mats: Vec<bool> = Vec::new();
        let mut changed_reach: Vec<f32> = Vec::new();
        let mut attached = 0usize;
        // the stage as the cache sees it: attached objects stay at the key's pose (so a frame's cache depends on
        // what counts as changed and on nothing else)
        let (mut cgi, mut cdescs) = (gi.to_vec(), descs.to_vec());
        let mut geo_sig: Vec<u8> = Vec::new();
        let mut sig: Vec<u8> = Vec::new();
        for (k, &oi) in inst_objs.iter().enumerate() {
            if !dynamic[oi] {
                continue;
            }
            let (kg, cg) = (&key_gi[k], &gi[k]);
            let (km, cm) = (key_descs[k].mask, descs[k].mask);
            if km == 0 && cm == 0 {
                continue;
            }
            // the materials as the cache sees them: the records and the graphs' parameters
            let mr = |g: &GInst, im: &[u32], ms: &[GMat], ps: &[[f32; 4]]| -> Vec<u8> {
                let r = g.mat_off as usize..(g.mat_off + (g.mat_count & 0x1fff_ffff)) as usize;
                im[r].iter().flat_map(|&mm| {
                    let mut v = bytemuck::bytes_of(&ms[mm as usize]).to_vec();
                    if let Some(g) = graphs.as_ref().and_then(|g| g.materials.get(mm as usize)) {
                        v.extend_from_slice(bytemuck::cast_slice(&ps[g.param_offset as usize..(g.param_offset + g.param_count) as usize]));
                    }
                    v
                }).collect()
            };
            let same_mats = mr(kg, &key_imats, &key_fs.mats_cache, &key_fs.params_cache) == mr(cg, imats, &fs.mats_cache, &fs.params_cache);
            if same_mats && km == cm && kg.m == cg.m && kg.mesh == cg.mesh {
                continue;
            }
            let mut moved = f32::MAX;
            if same_mats && km == cm && src[kg.mesh as usize] == src[cg.mesh as usize] {
                let d = move_of(k, &state[oi]).unwrap_or(f32::MAX);
                moved = d;
                if rattles[k] {
                    attached += 1;
                    (cgi[k].m, cgi[k].n, cgi[k].mesh) = (kg.m, kg.n, kg.mesh);
                    (cdescs[k].transform, cdescs[k].as_index) = (key_descs[k].transform, key_descs[k].as_index);
                    continue;
                }
            }
            changed.push(k);
            changed_same_mats.push(same_mats);
            // how far from it a moved surface can matter: REACH times its move (one ray in 128 further out carries
            // too little to see; the sampled points below still look everywhere). No limit for a light source.
            let glows = state[oi].mats.iter().flatten().any(|&m| fs.mats_cache[m].emission[..3].iter().any(|&e| e > 0.0) || fs.mats_cache[m].slot_em >= 0);
            changed_reach.push(if glows || moved == f32::MAX { 1e20 } else { (moved * REACH).max(0.1) });
            geo_sig.extend_from_slice(&changed_reach.last().unwrap().to_le_bytes());
            geo_sig.extend_from_slice(&(k as u32).to_le_bytes());
            geo_sig.extend_from_slice(bytemuck::cast_slice(&cg.m));
            geo_sig.extend_from_slice(&[cg.mesh, cm, same_mats as u32].map(u32::to_le_bytes).concat());
            sig.extend_from_slice(&(k as u32).to_le_bytes());
            sig.extend_from_slice(bytemuck::bytes_of(cg));
            sig.extend_from_slice(&cm.to_le_bytes());
            sig.extend(mr(cg, imats, &fs.mats_cache, &fs.params_cache));
        }
        if all_change {
            sig.extend_from_slice(b"all");
            sig.extend_from_slice(bytemuck::cast_slice(&fs.sun_irr));
            sig.extend_from_slice(bytemuck::cast_slice(&fs.sun_dir));
            sig.extend_from_slice(bytemuck::cast_slice(&fs.gl_cache));
        }
        CacheStage { all_change, changed, changed_same_mats, changed_reach, attached, cgi, cdescs, geo_sig, sig }
    };

    // the lamps differ in their strength at most (and one without a shadow, whose light pass 0 adds to the sky's, not even in that)
    let lamps_stand = |a: &[GLight], b: &[GLight]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| { let (mut a, mut b) = (*a, *b); if a.p[2] <= 0.5 { for l in [&mut a, &mut b] { l.rad = [0.0; 4]; l.p[3] = 0.0; } } bytemuck::bytes_of(&a) == bytemuck::bytes_of(&b) });
    // what differs between two stages as the light cache sees them: the things, whether their materials are the same, and how far it can matter (as in `cache_stage`)
    type SeenStage<'a> = (&'a [GInst], &'a [InstDesc], &'a [ObjState], &'a [u32], &'a FrameSet);
    // (a thing whose materials alone differ is left out and only counted: they change step by step, which the mix follows; plaster that spreads over a wall reached all that is seen)
    let told = std::cell::RefCell::new(None::<usize>);
    let differ_between = |a: SeenStage, b: SeenStage| -> (Vec<usize>, Vec<bool>, f32, usize) {
        let mats = |x: &SeenStage, k: usize| -> Vec<u8> {
            let g = &x.0[k];
            x.3[g.mat_off as usize..(g.mat_off + (g.mat_count & 0x1fff_ffff)) as usize].iter().flat_map(|&m| {
                let mut v = bytemuck::bytes_of(&x.4.mats_cache[m as usize]).to_vec();
                if let Some(g) = graphs.as_ref().and_then(|g| g.materials.get(m as usize)) { v.extend_from_slice(bytemuck::cast_slice(&x.4.params_cache[g.param_offset as usize..(g.param_offset + g.param_count) as usize])); }
                v
            }).collect()
        };
        let (mut changed, mut same, mut reach, mut left) = (vec![], vec![], 0.1f32, 0);
        for (k, &oi) in inst_objs.iter().enumerate().filter(|(k, oi)| dynamic[**oi] && a.1[*k].mask | b.1[*k].mask != 0) {
            let alike = mats(&a, k) == mats(&b, k);
            let (g, h) = (&a.0[k], &b.0[k]);
            // (nor one that grows, another mesh in picture after picture: its own points are computed anyway, and what it does to the rest is mixed as before)
            // (only a big one: a hose that comes to a halt with other meshes turned points of a foil beside it dark or not a picture too late, whole triangles in the foil)
            let grows = src[g.mesh as usize] != src[h.mesh as usize] && lay.caps[k] as f32 > env_f("REEVEE_GROWS", 50_000.0);
            if grows && !told.borrow_mut().replace(k).is_some_and(|x| x == k) { eprintln!("--local-mix: {} has another mesh in every picture and {} light points: taken as growing, what it does to the light round it is mixed", j.objects[oi].name, lay.caps[k]); }
            if a.1[k].mask == b.1[k].mask && g.m == h.m && (g.mesh == h.mesh || grows) { left += ((!alike || grows) && (a.1[k].mask | b.1[k].mask) & (8 | 32) != 0) as usize; continue; }
            let glows = [a, b].iter().any(|x| x.2[oi].mats.iter().flatten().any(|&m| x.4.mats_cache[m].emission[..3].iter().any(|&e| e > 0.0) || x.4.mats_cache[m].slot_em >= 0));
            let moved = if alike && a.1[k].mask == b.1[k].mask && src[g.mesh as usize] == src[h.mesh as usize] {
                let (p, q) = (&sc.meshes[g.mesh as usize].pos, &sc.meshes[h.mesh as usize].pos);
                p.iter().zip(q).map(|(p, q)| xf_point(&a.2[oi].matrix, Vec3::from(*p)).distance(xf_point(&b.2[oi].matrix, Vec3::from(*q)))).fold(0f32, f32::max)
            } else { f32::MAX };
            reach = reach.max(if glows || moved == f32::MAX { 1e20 } else { moved * REACH });
            changed.push(k);
            same.push(alike);
        }
        (changed, same, reach, left)
    };

    // ---- Which stages' caches a frame needs. While something changes from frame to frame (a fade, a window gliding in, a
    // flowing streak), the indirect light changes slowly: it is computed at anchor frames, at most --cache-every apart, and
    // mixed in between. The two ends of every change are anchors, so is every frame beside a step (an object that comes,
    // goes or grows, a sun or lamp change). Taken from tracks.json alone, so a frame renders the same in any run.
    let order: Vec<usize> = { let mut v: Vec<usize> = (0..sc.tracks.len()).collect(); v.sort_by_key(|&i| sc.tracks[i].frame); v };
    let mut glow_moves = false;
    let mut light_moves = false; // some frame of the shot has another light than the key stage
    let mut plan: std::collections::HashMap<i32, (usize, usize, Option<f32>)> = std::collections::HashMap::new(); // frame -> anchors (track indices); how far from one to the other, where that is known
    // How strongly the lamps and materials shine that change in nothing else (`dims`, `shines`), and the frame without that
    let strengths = |fs: &FrameSet| -> Vec<f32> {
        dims.iter().filter(|_| nslots == 0).filter_map(|li| light_ids.iter().position(|x| x == li)).flat_map(|q| fs.gl_cache[q].rad[..3].to_vec()).chain(shines.iter().flat_map(|&mi| fs.mats_cache[mi].emission[..3].to_vec())).collect()
    };
    let without = |fs: &mut FrameSet| {
        for li in dims.iter().filter(|_| nslots == 0) {
            if let Some(q) = light_ids.iter().position(|x| x == li) {
                (fs.gl_cache[q].rad[0], fs.gl_cache[q].rad[1], fs.gl_cache[q].rad[2], fs.gl_cache[q].p[3]) = (0.0, 0.0, 0.0, 0.0);
            }
        }
        for &mi in &shines {
            fs.mats_cache[mi].emission = [0.0; 4];
            if let Some(g) = graphs.as_ref().and_then(|g| g.materials.get(mi)) {
                fs.params_cache[g.param_offset as usize..(g.param_offset + g.param_count) as usize].fill([0.0; 4]);
            }
        }
    };
    let mut epoch: std::collections::HashMap<usize, usize> = Default::default(); // (--tween) track index -> which light, counted up at every change
    // a material's values that the light cache's mix goes by
    let mix_values = |fs: &FrameSet, mi: usize| -> Vec<f32> {
        let g = &fs.mats_cache[mi];
        let mut v = vec![g.alpha, g.sh_alpha, g.bsdf, g.roughness, g.metallic];
        v.extend(&g.base_color[..3]);
        v.extend(&g.emission[..3]);
        if let Some(g) = graphs.as_ref().and_then(|g| g.materials.get(mi)) {
            v.extend(fs.params_cache[g.param_offset as usize..(g.param_offset + g.param_count) as usize].iter().flatten());
        }
        v
    };
    // What a frame's changing objects (the corners of their boxes) and materials (each value) look like, to find the turning points
    let boxes: Vec<[Vec3; 8]> = sc.meshes.iter().map(|m| {
        let (lo, hi) = m.pos.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(Vec3::from(*p)), b.max(Vec3::from(*p))));
        std::array::from_fn(|k| Vec3::new([lo.x, hi.x][k & 1], [lo.y, hi.y][(k >> 1) & 1], [lo.z, hi.z][k >> 2]))
    }).collect();
    // (an object that goes round in its place, or stands: the corners of its box move, their middle hardly does)
    let in_place = |a: &[Vec3; 8], b: &[Vec3; 8]| {
        let (sum, far) = a.iter().zip(b).fold((Vec3::ZERO, 0f32), |s, (p, q)| (s.0 + (*q - *p), s.1 + (*q - *p).length_squared()));
        (sum / 8.0).length_squared() <= 0.1 * far / 8.0
    };
    type Poses = (Vec<(usize, [Vec3; 8])>, Vec<(usize, Vec<f32>)>);
    let poses = |tr: &crate::scene::FrameTrack| -> Result<Poses, String> {
        let (st, fs) = (state_of(tr), frame_set(tr)?);
        let ob = inst_objs.iter().enumerate().filter(|(k, oi)| dynamic[**oi] && !rattles[*k] && st[**oi].visible).filter_map(|(_, &oi)| {
            let m = st[oi].mesh.filter(|&m| m < boxes.len())?;
            Some((oi, boxes[m].map(|p| xf_point(&st[oi].matrix, p))))
        }).collect();
        let ma = mat_keys.keys().filter(|&&mi| mi < j.materials.len()).map(|&mi| (mi, mix_values(&fs, mi))).collect();
        Ok((ob, ma))
    };
    // how much of frame f's picture a changing thing covers, about (its box seen from the camera; one outside the picture counts too, its shadow may be seen), and its size
    let cover = |x: &[Vec3; 8], cam: &crate::scene::CameraDesc| -> (f32, f32) {
        let mut e = [x[0].distance(x[1]), x[0].distance(x[2]), x[0].distance(x[4])];
        e.sort_unstable_by(|a, b| b.total_cmp(a));
        let size = x[0].distance(x[7]).max(1e-6);
        let eye = Vec3::new(cam.matrix[3], cam.matrix[7], cam.matrix[11]);
        let r = (x.iter().copied().sum::<Vec3>() / 8.0).distance(eye).max(size * 0.5);
        let f = cam.lens_mm / r;
        ((e[0] * f * e[1] * f / (cam.sensor_width_mm * cam.sensor_height_mm.unwrap_or(cam.sensor_width_mm))).min(1.0), size)
    };
    // and what a mix of the light at a and b gets wrong at f: (what it is off the way from a to b, how far it goes from a to b), each as a part of the picture
    let mix_fault = |a: &Poses, f: &Poses, b: &Poses, w: f32, cam: &crate::scene::CameraDesc| -> (f32, f32) {
        let mut sum = (0f32, 0f32);
        for (oi, x) in &f.0 {
            let (Some((_, p)), Some((_, q))) = (a.0.iter().find(|y| y.0 == *oi), b.0.iter().find(|y| y.0 == *oi)) else { continue };
            if p == q && p == x { continue; }
            let (c, size) = cover(x, cam);
            let mean = |g: &dyn Fn(usize) -> f32| (0..8).map(g).sum::<f32>() / 8.0;
            sum.0 += c * (mean(&|i| x[i].distance(p[i] + (q[i] - p[i]) * w)) / size).min(1.0);
            sum.1 += c * (mean(&|i| p[i].distance(q[i])) / size).min(1.0);
        }
        sum
    };
    if use_cache {
        let mut sigs: Vec<(u64, Vec<u8>, Vec<u32>)> = Vec::new(); // the cache's view of a frame, the part of it that cannot be mixed, and each object's grid of points (0: hidden)
        let hash = |v: &[u8]| v.iter().fold(v.len() as u64, |a, &x| (a ^ x as u64).wrapping_mul(0x100000001b3).rotate_left(23));
        let mut lum: Vec<(u64, Vec<f32>)> = Vec::new(); // the same without the strengths, and these
        for &i in &order {
            let tr = &sc.tracks[i];
            if tr.objects.is_empty() && tr.materials.is_empty() && tr.lights.is_empty() && !sigs.is_empty() && sc.tracks[order[sigs.len() - 1]].objects.is_empty() && sc.tracks[order[sigs.len() - 1]].materials.is_empty() && sc.tracks[order[sigs.len() - 1]].lights.is_empty() {
                sigs.push(sigs.last().unwrap().clone());
                lum.push(lum.last().unwrap().clone());
                continue;
            }
            let st = state_of(tr);
            let mut fs = frame_set(tr)?;
            let (gi, descs, imats) = instances(&st, &fs);
            let mut cs = cache_stage(&st, &fs, &gi, &descs, &imats);
            light_moves |= !cs.sig.is_empty();
            // (some glow of the shot changes: its light is computed whole again and again)
            glow_moves = glow_moves || mat_keys.keys().filter(|&&mi| mi < j.materials.len()).any(|&mi| { let (a, b) = (mix_values(&key_fs, mi), mix_values(&fs, mi)); a != b && a[8..11].iter().chain(&b[8..11]).any(|&x| x > 0.0) });
            let full = hash(&cs.sig);
            let now = strengths(&fs);
            if !now.is_empty() {
                without(&mut fs);
                cs = cache_stage(&st, &fs, &gi, &descs, &imats);
            }
            lum.push((hash(&cs.sig), now));
            let shown: Vec<u32> = descs.iter().zip(&gi).map(|(d, g)| if d.mask != 0 { src[g.mesh as usize] as u32 + 1 } else { 0 }).collect();
            let mut step: Vec<u8> = Vec::new();
            if cs.all_change {
                step.extend_from_slice(bytemuck::cast_slice(&[fs.sun_irr, fs.sun_dir]));
                step.extend_from_slice(bytemuck::cast_slice(&fs.gl_cache));
            }
            sigs.push((full, step, shown));
        }
        let n = order.len();
        let every = if o.cache_full { 1 } else { o.cache_every.max(1) };
        if o.cache_full {
            eprintln!("note: --cache-full computes all light anew in every picture whose light changes: --cache-every, --local-mix, --grow-max and --lamp-mix save nothing beside it");
        }
        // An object that comes or goes is a step, and so is one that shows another mesh once. one that shows another in frame after frame grows (plaster,
        // foam, tape): the light around it is mixed, and all its own points are computed in every frame (GROWN_MAX of them at most). Before, each
        // such frame was an anchor: mixing its own points, which are others in every frame, had put X01's tape off by up to 28 levels
        let grows = env_f("REEVEE_GROW_MIX", 1.0) > 0.0 && coarse != 0;
        let grown_max = if o.grow_max > 0 { o.grow_max } else { GROWN_MAX };
        let swap = |i: usize| (0..sigs[i].2.len()).any(|k| {
            let at = |q: usize| sigs[q].2[k];
            let (a, b) = (at(i), at(i + 1));
            a != b && (!grows || a == 0 || b == 0 || lay.caps[k] > grown_max || !((i > 0 && at(i - 1) != 0 && at(i - 1) != a) || (i + 2 < sigs.len() && at(i + 2) != 0 && at(i + 2) != b)))
        });
        // Frames between which only the strengths change stand apart from the others
        let dims_only = |i: usize| lum[i].0 == lum[i + 1].0 && lum[i].1 != lum[i + 1].1;
        let step = |i: usize| dims_only(i) || sigs[i].1 != sigs[i + 1].1 || swap(i) || sc.tracks[order[i + 1]].frame != sc.tracks[order[i]].frame + 1; // between i and i + 1
        let still = |i: usize| sigs[i].0 == sigs[i + 1].0;
        let mut is_anchor = vec![false; n];
        // (each strength as a part of its greatest)
        let top: Vec<f32> = (0..lum[0].1.len()).map(|c| lum.iter().map(|l| l.1[c]).fold(1e-12, f32::max)).collect();
        let at = |i: usize| -> Vec<f32> { lum[i].1.iter().zip(&top).map(|(x, t)| x / t).collect() };
        let apart = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
        // where between a and b frame i's strengths lie, and how far off
        let between = |a: usize, i: usize, b: usize| -> (f32, f32) {
            let (a, i, b) = (at(a), at(i), at(b));
            let w = (0..a.len()).map(|c| (i[c] - a[c]) * (b[c] - a[c])).sum::<f32>() / apart(&a, &b).max(1e-20);
            let w = w.clamp(0.0, 1.0);
            (w, (0..a.len()).map(|c| (a[c] + w * (b[c] - a[c]) - i[c]).abs()).fold(0.0, f32::max))
        };
        // of frames that differ in the strengths alone as many as possible are mixed from two of them, wherever these stand
        let mut by_strength: Vec<Option<(usize, usize, f32)>> = vec![None; n];
        let mut i = 0;
        while i < n {
            let mut e = i;
            while e + 1 < n && lum[e + 1].0 == lum[i].0 {
                e += 1;
            }
            let mut s = i;
            while s <= e && (i..e).any(dims_only) {
                let ends = |t: usize| {
                    let far = |p: usize| { let x = at(p); (s..=t).max_by(|&a, &b| apart(&at(a), &x).total_cmp(&apart(&at(b), &x)).then(b.cmp(&a))).unwrap() };
                    let p = far(s);
                    let q = far(p);
                    (p.min(q), p.max(q))
                };
                let mut t = s;
                while t < e && { let (p, q) = ends(t + 1); (s..=t + 1).all(|f| between(p, f, q).1 < o.lamp_mix) } {
                    t += 1;
                }
                let (p, q) = ends(t);
                for f in s..=t {
                    by_strength[f] = Some(if lum[p].1 == lum[q].1 { (f, f, 0.0) } else { (p, q, between(p, f, q).0) });
                }
                s = t + 1;
            }
            i = e + 1;
        }
        let mut i = 0;
        while i < n {
            // a run in which every frame differs from the one before, without a step
            let mut e = i;
            while e + 1 < n && !still(e) && !step(e) {
                e += 1;
            }
            // Where anything turns back is an anchor too: an object whose way leaves the direction it set out in by more than
            // 90 degrees, a value of a material that rises and falls. Between two of them everything goes one way
            let mut ends = vec![i];
            if every > 1 && e > i + 1 {
                let mut way: std::collections::HashMap<usize, [Vec3; 8]> = Default::default();
                let mut dir: std::collections::HashMap<(usize, usize), f32> = Default::default();
                let mut p = poses(&sc.tracks[order[i]])?;
                for f in i..e {
                    let q = poses(&sc.tracks[order[f + 1]])?;
                    let mut turn = false;
                    // Where a glow changes from picture to picture each anchor computes all light anew, and a fan that goes round in its place asked for one at every quarter turn.
                    // Its own points are computed for every picture anyway (`spin` below), so there it asks for none. (8..11: what a material sends out, `mix_values`)
                    let glow = p.1.iter().zip(&q.1).any(|(a, b)| a.1 != b.1 && a.1[8..11].iter().chain(&b.1[8..11]).any(|&x| x > 0.0));
                    for (oi, x1) in &q.0 {
                        let Some((_, x0)) = p.0.iter().find(|x| x.0 == *oi) else { continue };
                        let d: [Vec3; 8] = std::array::from_fn(|c| x1[c] - x0[c]);
                        if d.iter().map(|v| v.length_squared()).sum::<f32>() < 1e-10 {
                            continue;
                        }
                        if glow && !debug("no-idle") && in_place(x0, x1) {
                            continue;
                        }
                        // no reason for light everywhere; `all_seen` weighs them picture by picture. But where a lamp's strength changes close by, `apart` finds nothing
                        // (it cannot tell a lamp's change from a shadow's), so what is too small for `all_seen` would keep a stale shadow: there it asks as before
                        let quiet = o.move_mix > 0.0 && (o.local_mix || { let (a, b) = (f.saturating_sub(every).max(i), (f + every).min(e)); (a..b).all(|k| lum[k].1 == lum[k + 1].1) }); // (--local-mix asks the rays themselves, lamps or not)
                        if let Some(w) = way.get(oi) {
                            if d.iter().zip(w).map(|(a, b)| a.dot(*b)).sum::<f32>() >= 0.0 {
                                continue;
                            }
                            // (the longest way through its box)
                            let size = (0..4).map(|c| x1[c].distance(x1[7 - c])).fold(0f32, f32::max);
                            if o.timing && !quiet { eprintln!("  turns at {}: {} {size:.3} m", sc.tracks[order[f]].frame, j.objects[*oi].name); }
                            turn |= !quiet;
                        }
                        way.insert(*oi, d);
                    }
                    for (mi, x1) in &q.1 {
                        let Some((_, x0)) = p.1.iter().find(|x| x.0 == *mi) else { continue };
                        for (c, (a, b)) in x0.iter().zip(x1).enumerate() {
                            let d = b - a;
                            if d.abs() <= 1e-6 * (a.abs() + b.abs()) + 1e-9 {
                                continue;
                            }
                            if let Some(w) = dir.insert((*mi, c), d) {
                                turn |= w * d < 0.0;
                                if o.timing && w * d < 0.0 { eprintln!("  turns at {}: material {}", sc.tracks[order[f]].frame, j.materials[*mi].name); }
                            }
                        }
                    }
                    if turn && f > i {
                        ends.push(f);
                    }
                    p = q;
                }
            }
            ends.push(e);
            for w in ends.windows(2) {
                let (i, e) = (w[0], w[1]);
                let parts = (e - i).div_ceil(every).max(1);
                for q in 0..=parts {
                    is_anchor[i + (q * (e - i) + parts / 2) / parts] = true;
                }
                // (where the strengths change along with the rest: more of them, until the frames between lie on the way from one to the next)
                let mut a = i;
                while a < e && lum[i..=e].iter().any(|l| l.1 != lum[i].1) {
                    let b = (a + 1..=e).find(|&q| is_anchor[q]).unwrap();
                    match (a + 1..b).map(|f| (between(a, f, b).1, f)).max_by(|x, y| x.0.total_cmp(&y.0)) {
                        Some((d, f)) if d >= o.lamp_mix => is_anchor[f] = true,
                        _ => a = b,
                    }
                }
            }
            i = e + 1;
        }
        let (mut a, mut count) = (0, 0);
        for i in 0..n {
            if is_anchor[i] {
                a = i;
                count += (i > 0 && !still(i - 1) && by_strength[i].is_none()) as usize;
            }
            let b = (i..n).find(|&q| is_anchor[q]).unwrap();
            let w = (lum[a].1 != lum[b].1).then(|| between(a, i, b).0);
            plan.insert(sc.tracks[order[i]].frame, by_strength[i].map_or((order[a], order[b], w), |(p, q, w)| (order[p], order[q], Some(w))));
            let e = if i == 0 { 0 } else { epoch[&order[i - 1]] + (!still(i - 1)) as usize };
            epoch.insert(order[i], e);
        }
        if by_strength.iter().any(|x| x.is_some()) {
            let mut v: Vec<usize> = by_strength.iter().flatten().flat_map(|x| [x.0, x.1]).collect();
            v.sort_unstable();
            v.dedup();
            eprintln!("cache: lamps or shining materials change their strength alone on {} of {n} frames; mixed from {} of them", by_strength.iter().flatten().count(), v.len());
        }
        if o.timing {
            eprintln!("cache: anchors {}", (0..n).map(|i| format!("{}{}", if is_anchor[i] { format!("[{}]", sc.tracks[order[i]].frame) } else { ".".into() }, if i + 1 < n && step(i) { "S" } else if i + 1 < n && still(i) { "=" } else { "" })).collect::<Vec<_>>().join(""));
        }
        let ch = (1..n).filter(|&i| !still(i - 1) && by_strength[i].is_none()).count();
        if ch > 0 {
            eprintln!("cache: the light changes on {ch} of {n} frames; computed at {count} of them, mixed between (--cache-every {every})");
        }
    }
    glow_shot.set(glow_moves);
    // how far a frame has come from anchor a to anchor b: each changing object's (by its surface's way) and material's (by its
    // values) own progress, averaged; by time where nothing can be measured (a mesh that grows)
    let progress = |ta: usize, tf: usize, tb: usize| -> Result<f32, String> {
        let [a, f, b] = [ta, tf, tb].map(|i| &sc.tracks[i]);
        let (sa, sf, sb) = (state_of(a), state_of(f), state_of(b));
        let (fa, ff, fb) = (frame_set(a)?, frame_set(f)?, frame_set(b)?);
        let mut ws: Vec<(f64, f64)> = Vec::new(); // (how far, how much it counts: with --move-mix as much as it covers of the picture; many crumbs outvoted a few boards)
        let mut add = |d0: f64, d1: f64, c: f64| if d0 + d1 > 1e-7 { ws.push((d0 / (d0 + d1), c)) };
        let mut most = 0f64;
        let glow = !debug("no-idle") && mat_keys.keys().filter(|&&mi| mi < j.materials.len()).any(|&mi| { let (x, y) = (mix_values(&fa, mi), mix_values(&fb, mi)); x != y && x[8..11].iter().chain(&y[8..11]).any(|&e| e > 0.0) });
        for (k, &oi) in inst_objs.iter().enumerate() {
            if !dynamic[oi] || rattles[k] || !sf[oi].visible {
                continue;
            }
            let (Some(ma), Some(mf), Some(mb)) = (sa[oi].mesh, sf[oi].mesh, sb[oi].mesh) else { continue };
            if ma >= gm.len() || mf >= gm.len() || mb >= gm.len() || src[ma] != src[mf] || src[mb] != src[mf] || (ma, sa[oi].matrix) == (mb, sb[oi].matrix) {
                continue;
            }
            let way = |m0: usize, x0: &M4, m1: usize, x1: &M4| -> f64 {
                let (p, q) = (&sc.meshes[m0].pos, &sc.meshes[m1].pos);
                p.iter().zip(q).step_by(p.len() / 4096 + 1).map(|(p, q)| xf_point(x0, Vec3::from(*p)).distance(xf_point(x1, Vec3::from(*q))) as f64).sum()
            };
            // (how far a fan has turned says nothing of how far a glow beside it has come: the light jumped to and fro between the two anchors)
            if glow && in_place(&boxes[ma].map(|p| xf_point(&sa[oi].matrix, p)), &boxes[mb].map(|p| xf_point(&sb[oi].matrix, p))) && in_place(&boxes[ma].map(|p| xf_point(&sa[oi].matrix, p)), &boxes[mf].map(|p| xf_point(&sf[oi].matrix, p))) {
                continue;
            }
            let c = if o.move_mix > 0.0 && mf < boxes.len() { cover(&boxes[mf].map(|p| xf_point(&sf[oi].matrix, p)), &f.camera).0 as f64 + 1e-9 } else { 1.0 };
            most = most.max(c);
            add(way(ma, &sa[oi].matrix, mf, &sf[oi].matrix), way(mf, &sf[oi].matrix, mb, &sb[oi].matrix), c);
        }
        for &mi in mat_keys.keys() {
            if mi >= j.materials.len() {
                continue;
            }
            let v = |fs: &FrameSet| mix_values(fs, mi);
            let (x, y, z) = (v(&fa), v(&ff), v(&fb));
            let d = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| (a - b).abs() as f64).sum::<f64>();
            add(d(&x, &y), d(&y, &z), if o.move_mix > 0.0 && most > 0.0 { most } else { 1.0 });
        }
        Ok(if ws.is_empty() { (f.frame - a.frame) as f32 / (b.frame - a.frame).max(1) as f32 } else { (ws.iter().map(|x| x.0 * x.1).sum::<f64>() / ws.iter().map(|x| x.1).sum::<f64>()) as f32 }.clamp(0.0, 1.0))
    };
    mem("cache");
    let mut prev_state: Option<Vec<ObjState>> = None;
    let mut prev_extra = String::new();
    let (mut sun_irr, mut sun_dir, mut sun_tan) = base_sun;
    let mut tlas: Option<Accel> = None;
    let mut b_inst: Option<Buf> = None;
    let mut b_imat: Option<Buf> = None;
    let mut b_tbase: Option<Buf> = None;
    let mut b_gobj: Option<Buf> = None;
    let mut b_cache: Option<Buf> = None;
    let mut inst_count = 0usize;
    let mut key_done = false;
    let lamps_of = |cmd: &gpu::Cmd, a: &Buf, b: &Buf, w: f32, coef: &[[f32; 4]; MAX_SLOTS], r: [u32; 2]| {
        let fr = Frame { npoints: total as u32, nslots: nslots as u32, ..Default::default() };
        let bound = gpu::Bound {
            tlas: &all_blas[0],
            blas: &[],
            textures: &[],
            buffers: vec![(12, a), (11, b), (18, &b_lamp)],
            bytes: vec![(13, bytemuck::bytes_of(&fr)), (14, bytemuck::bytes_of(&w)), (25, bytemuck::cast_slice(coef)), (19, bytemuck::cast_slice(&r))],
            tex_slots: vec![],
        };
        gpu::encode_plain(cmd, &gpu.lamps, &bound, MTLSize { width: r[1] as usize, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
    };
    // (--move-mix, where lamps or shining materials change) an anchor's light as the pass before the last left it: what `around` needs of the points that no camera sees. The last pass does not compute these: they hold a neighbour's there
    let mut held_less: Vec<(usize, Buf)> = Vec::new();
    let keep_less = o.move_mix > 0.0 && npass > 1 && plan.values().any(|p| p.2.is_some());
    let mut held: Vec<(usize, Buf, Buf, Buf)> = Vec::new(); // anchors' results: (track, cache, slots, lamps' direct light)
    let mut mix_buf: Option<(Buf, Buf)> = None;
    let mut apart: Option<((usize, usize, bool), Vec<u32>)> = None; // two anchors, and the points they disagree on (`far_apart`)
    let mut own_need: Vec<(usize, Vec<u8>)> = Vec::new(); // what `need` said of the points it says more of for the loaded stage
    let mut loaded: Option<usize> = None; // the stage whose values are in pbuf
    let apart_rel = if coarse != 0 { env_f("REEVEE_APART", 0.08) } else { 0.08 };
    let mut prev_sig: Option<Vec<u8>> = None;
    let mut saved: Vec<(Buf, usize, Vec<Buf>)> = Vec::new();
    let mut key_rep = vec![vec![[0u16; 4]; ngroups]; npass];
    let mut key_rep_slot = vec![vec![[0u16; 4]; ngroups]; nsl];
    let mut e_floor = 0f32;
    let mut second: Option<Base> = None;
    let mut go_on: Vec<usize> = vec![]; // the things that stand in more than two ways at the shot's anchors
    let mut glow_stages: Option<std::collections::HashMap<Vec<u8>, usize>> = None; // how many anchors each glow has
    let mut touch_memo: Option<(Vec<u8>, std::rc::Rc<Change>)> = None;
    let mut prev_coef: Option<[[f32; 4]; MAX_SLOTS]> = None;
    let touch_rel = env_f("REEVEE_TOUCH_REL", TOUCH_REL);
    let mut nlights = 0u32;
    let mut vis_draws: Vec<gpu::Draw> = Vec::new();
    let mut vis_boxes: Vec<[Vec3; 8]> = Vec::new(); // (the corners of each one's box, in the world)
    // the tests of the full path (and what the quick pass does not know) shade in full
    // Shader bits (LEAN_*); --debug lean-1 ... leaves one out
    let lean: u32 = if o.lean { 63 & !o.debug.split(',').filter_map(|w| w.strip_prefix("lean-")?.parse::<u32>().ok()).fold(0, |a, b| a | b) } else { 0 };
    let quick_ok = !o.shade_all && !o.show_cache && !o.no_cache && ["primary", "traversal", "noshadow", "sun16", "sunref", "lamps-all", "id"].iter().all(|x| !o.debug.split(',').any(|d| d == *x));
    let mut b_lean: Option<(Buf, Buf, Buf, Buf)> = None;
    // The shadow rays and mirror images `lean_shade` leaves for later (shaders, Later): counts, and room for so many of each
    let later = fixed[0].rects && graphs.is_some();
    let mut b_later: Option<(Buf, Buf, [u32; 5])> = None;
    let mut later_seen = LaterSeen::default();
    let mut b_lamps2: Option<(Buf, Buf)> = None;
    let mut b_quick: Option<(Buf, Buf, Buf, Buf, Buf, Buf)> = None;
    let vis_tex = if o.raster { Some(gpu.vis_targets(w, h, ns as u32)) } else { None };
    mem("visibility targets");
    let mut vis_ms: Vec<f64> = Vec::new();
    let mut cache_note = String::new();
    // places of the pictures looked at by `cache_unlit`, how many of them had no light point of their own, the worst picture and its share
    let (mut lit_asked, mut unlit, mut unlit_worst) = (0usize, 0usize, (0f32, 0i32));
    let check = env_f("REEVEE_CHECK", 1.0) > 0.0;
    let mut own_slots: Vec<std::ops::Range<usize>> = vec![]; // (the points of things that grow, computed for one picture alone and given back since)
    let mut mats_last: Vec<String> = Vec::new();
    let mut region_points: Vec<usize> = Vec::new();

    // fixed sample patterns: the same every frame (nothing crawls)
    // The pixel filter: a Blackman-Harris window of 2 x Blender's filter_size px in all (the scene's pixel_filter /
    // filter_size, else 1.5 px), or --filter-width (the whole window). Measured on one frame against EEVEE's
    // lossless frame (median step/max-slope edge width over 2,100 edges): EEVEE 1.59 px; Reevee
    // window 1.5 px 1.34, 2.25 px 1.49, 3.0 px 1.69. So Blender's 1.5 px is a radius: the window spans 3 px.
    let fsize = j.pixel_filter.as_ref().and_then(|v| v.get("width").or(v.get("filter_size")).and_then(|x| x.as_f64()).map(|x| x as f32)).or(j.filter_size).unwrap_or(1.5);
    let fw = o.filter_width.unwrap_or(FILTER_SCALE * fsize);
    eprintln!("pixel filter: Blackman-Harris, window {fw:.2} px");
    let inv = bh_invcdf(fw);
    let (p1, p2, p3, p4, p5) = (perm(ns, 11), perm(ns, 23), perm(ns, 37), perm(ns, 41), perm(ns, 53));

    if o.hold {
        gpu.compile_all()?;
        eprintln!("prepared after {:.2} s", t0.elapsed().as_secs_f64());
        if !std::io::stdin().read_line(&mut String::new()).is_ok_and(|n| n > 0) {
            return Err("--hold: the film's process is gone".into());
        }
        // the film keeps the line open while this shot renders: its end means the film was stopped, and the GPU is no longer ours
        crate::room::listen();
    }
    // The frames out of their order, each after the two it takes from: frame -> (before, after). A group ends where the light is an anchor, so no anchor is computed twice
    let mut between: std::collections::HashMap<i32, (i32, i32)> = Default::default();
    let mut finished: std::collections::HashMap<i32, (Arc<gpu::Lent>, Option<Arc<gpu::Lent>>, Option<Arc<gpu::Lent>>, Option<Buf>)> = Default::default(); // (picture, `seen`, `keep`; with --exr its linear one)
    // With --ahead whoever fetches the pictures does so in the order of the film, a group is drawn in another: pictures wait here for their turn (a group at most), and what is written counts
    let in_turn: Vec<i32> = frames.iter().copied().filter(|f| sc.tracks.iter().any(|t| t.frame == *f)).collect();
    let sorted = o.tween > 1 && o.ahead != usize::MAX;
    // --tween: what keeps every frame of this run from being taken from others; and how many frames were drawn in full for another reason, counted as they come
    let no_tween = if o.tween < 2 || frames.len() < 3 {
        None
    } else if ns != 16 {
        Some(format!("it needs 16 samples a pixel, this run has {ns}"))
    } else if !o.raster || !quick_ok || lean & 32 == 0 {
        Some("one of the switches given turns off what it needs".to_string())
    } else {
        None
    };
    if let Some(why) = &no_tween { eprintln!("--tween {} brings nothing here, every frame is drawn in full: {why}", o.tween) }
    let mut whole: std::collections::BTreeMap<&str, usize> = Default::default();
    let mut waiting: std::collections::HashMap<i32, _> = Default::default();
    let mut turn = 0;
    let mut b_places: Option<Buf> = None; // (--tween with --exr: where each pixel stood in its two neighbours)
    let mut ends: std::collections::HashMap<i32, (i32, i32)> = Default::default(); // (the first and the last of its group)
    let frames = if o.tween > 1 && frames.len() > 2 && no_tween.is_none() {
        let n = frames.len();
        // each group of n: its last frame, then the middle one from the two ends, then the middles of the halves, and so on
        let mut order = vec![frames[0]];
        let mut a = 0;
        while a < n - 1 {
            let last = (a + o.tween).min(n - 1);
            // the light goes one way through a group: its last frame's is computed first and stays loaded, the one before it is held. Two lights at most,
            // and no frame between that has the earlier one alone, or lights would be computed again and again as the frames go back and forth
            let ep = |i: usize| plan.get(&frames[i]).map_or((0, 0), |p| (epoch[&p.0], epoch[&p.1]));
            let mut far = a + 1;
            for i in a + 2..=last {
                let end = ep(i).1;
                let mut other: Vec<usize> = (a + 1..i).map(|k| ep(k).0).chain([ep(i).0]).filter(|&e| e != end).collect();
                other.sort();
                other.dedup();
                if other.len() > 1 || (a + 1..i).any(|k| ep(k).1 != end) { break }
                far = i;
            }
            let last = far.max(a + 1);
            let b = (a + 1..=last).rev().find(|&i| plan.get(&frames[i]).is_some_and(|p| p.0 == p.1)).unwrap_or(last);
            order.push(frames[b]);
            // (the first half whole, then the second: the same neighbours for every picture as row by row, but 6 pictures of a group of 16 are held at most instead of 17)
            let by_rows = std::env::var("REEVEE_TW_ROWS").is_ok_and(|v| v == "1");
            let mut rows = std::collections::VecDeque::from([(a, b)]);
            while let Some((x, y)) = if by_rows { rows.pop_front() } else { rows.pop_back() } {
                if y - x > 1 {
                    let m = (x + y) / 2;
                    between.insert(frames[m], (frames[x], frames[y]));
                    ends.insert(frames[m], (frames[a], frames[b]));
                    order.push(frames[m]);
                    rows.extend(if by_rows { [(x, m), (m, y)] } else { [(m, y), (x, m)] });
                }
            }
            a = b;
        }
        order
    } else {
        frames
    };
    let turn_of: std::collections::HashMap<i32, usize> = frames.iter().enumerate().map(|(i, &f)| (f, i)).collect();
    let mut asked_last: std::collections::HashMap<i32, usize> = Default::default(); // when the last picture that takes from this one is made
    for (f, &(a, b)) in &between {
        [a, b, ends[f].0, ends[f].1].iter().for_each(|k| { let t = asked_last.entry(*k).or_default(); *t = (*t).max(turn_of[f]); });
    }
    if o.tween > 1 && no_tween.is_none() && frames.len() > 2 && between.len() * 2 < frames.len() {
        eprintln!("--tween: only {} of {} frames can be taken from others: the light has to be computed anew at the rest (the sun or a lamp moves or is switched, or --cache-every is small)", between.len(), frames.len());
    }
    // the frames whose groups frame f belongs to (an end belongs to two)
    let reach_of = |f: i32| -> Vec<i32> {
        let of: Vec<(i32, i32)> = ends.values().copied().filter(|&(a, b)| a <= f && f <= b).collect();
        let (a, b) = (of.iter().map(|x| x.0).min().unwrap_or(f), of.iter().map(|x| x.1).max().unwrap_or(f));
        frames.iter().copied().filter(|x| (a..=b).contains(x)).collect()
    };
    // an anchor -> the last of the frames, in their order here, that is mixed from it
    let last_use: std::collections::HashMap<usize, usize> = frames.iter().enumerate().flat_map(|(k, f)| plan.get(f).filter(|p| p.0 != p.1).into_iter().flat_map(move |p| [(p.0, k), (p.1, k)])).collect();
    let mut drawn = 0; // (a frame that tracks.json does not have is no picture that anybody fetches)
    for (nth, &f) in frames.iter().enumerate() {
        own_slots.clear();
        let mut own_light = false; // (--move-mix computed what is seen for this very picture)
        let Some(tr) = sc.tracks.iter().find(|t| t.frame == f) else {
            eprintln!("frame {f}: not in tracks.json, skipped");
            continue;
        };
        if !sorted {
            crate::room::wait_for_turn(drawn, o.ahead, &broken);
        }
        if broken.get().is_some() {
            break; // (the other writers finish what they have begun; the error follows below)
        }
        drawn += 1;
        let tf = Instant::now();
        crate::prof::frame(f);
        crate::prof::phase("frame setup (tracks, materials, instances)");
        let state = state_of(tr);
        let mut cache_ms_this = 0.0;
        // per-frame material and light overrides (tracks.json)
        let extra_key: String = tr.materials.iter().map(|(i, v)| format!("m{i}:{v};")).chain(tr.lights.iter().map(|(i, v)| format!("l{i}:{v};"))).collect();
        if prev_state.as_ref() != Some(&state) || prev_extra != extra_key {
            prev_extra = extra_key.clone();
            let fs = frame_set(tr)?;
            Gpu::write(&b_mat, &fs.mats);
            Gpu::write(&b_par, &fs.params);
            (sun_irr, sun_dir, sun_tan) = (fs.sun_irr, fs.sun_dir, fs.sun_tan);
            nlights = fs.gl_render.len() as u32;
            if !fs.gl_render.is_empty() {
                Gpu::write(&b_lights, &fs.gl_render);
            }
            let (gi, descs, imats) = instances(&state, &fs);
            inst_count = gi.len();
            vis_draws = descs.iter().enumerate().filter(|(_, d)| d.mask & 3 != 0).map(|(k, _)| { let g = &gm[gi[k].mesh as usize]; (g.idx_off as usize, g.tri_count as usize, g.vtx_off as isize, k, gi[k].mat_count & 0x8000_0000 != 0, u32::MAX) }).collect();
            vis_boxes = vis_draws.iter().map(|d| boxes[gi[d.3].mesh as usize].map(|p| xf_point(&state[inst_objs[d.3]].matrix, p))).collect();
            mats_last = inst_objs.iter().map(|&oi| state[oi].mats.iter().map(|m| m.map(|x| j.materials[x].name.clone()).unwrap_or_default()).collect::<Vec<_>>().join("+")).collect();
            let bi = gpu.buffer_from(&gi);
            let bim = gpu.buffer_from(&imats);
            let (t, tb, go) = make_tlas(&descs);
            if use_cache {
                cache_note = String::new();
                let (ta, tb2, how_far) = plan[&f];
                let mixed = ta != tb2;
                let ti = sc.tracks.iter().position(|t| t.frame == f).unwrap();
                // (a frame whose anchor is one stage has that stage's cache: its own)
                for ai in if mixed { vec![ta, tb2] } else { vec![ti] } {
                if mixed && held.iter().any(|h| h.0 == ai) && (ai == ta || loaded == Some(ai)) {
                    continue;
                }
                let own;
                let (state, fs, gi, descs, imats, t, tb, go, bi, bim) = if ai == ti {
                    (&state, &fs, &gi, &descs, &imats, &t, &tb, &go, &bi, &bim)
                } else {
                    let st = state_of(&sc.tracks[ai]);
                    let fs = frame_set(&sc.tracks[ai])?;
                    let (gi, descs, imats) = instances(&st, &fs);
                    let (t, tb, go) = make_tlas(&descs);
                    let (bi, bim) = (gpu.buffer_from(&gi), gpu.buffer_from(&imats));
                    own = (st, fs, gi, descs, imats, t, tb, go, bi, bim);
                    (&own.0, &own.1, &own.2, &own.3, &own.4, &own.5, &own.6, &own.7, &own.8, &own.9)
                };
                // the key stage, once per run (with its own instances and TLAS)
                crate::prof::phase("light update, CPU");
                if !key_done {
                    crate::prof::frame(-1);
                    crate::prof::phase("key light, CPU");
                    Gpu::write(&b_mat_cache, &key_fs.mats_cache);
                    Gpu::write(&b_par_cache, &key_fs.params_cache);
                    if !key_fs.gl_cache.is_empty() {
                        Gpu::write(&b_lights_cache.borrow(), &key_fs.gl_cache);
                    }
                    let (kt, ktb, kgo) = make_tlas(&key_descs);
                    let (wt, wtb, wgo) = make_tlas_of(&key_descs, true);
                    let (kbi, kbim) = (gpu.buffer_from(&key_gi), gpu.buffer_from(&key_imats));
                    // The same cache from an earlier run (another shot of the same stage, a preview rendered before)
                    let kt0 = Instant::now();
                    let place_ms = place(&wt, &kbi, &wtb, &wgo, 0, total) + mark(&kbim, &kbi)?;
                    if o.timing {
                        let (mut nm, mut nc) = (0usize, 0usize);
                        for p in Gpu::read::<[u32; 4]>(&b_pts, total).iter().filter(|p| p[0] != u32::MAX) {
                            nm += (p[3] > 0xff) as usize;
                            nc += (p[2] >> 31) as usize;
                        }
                        eprintln!("cache points: {nm} moved out of a solid, {nc} close to the camera (more rays)");
                    }
                    cache_ms_this += place_ms;
                    // Points are placed again only where an object shows a mesh with another grid, or appears later (`to_place`, `grown`)
                    if !key_hidden.contains(&true) && one_grid {
                        whole_blas.borrow_mut().clear();
                    }
                    for (k, ms) in obj_meshes.iter().enumerate() {
                        if ms.iter().any(|&m| m != key_mesh[k]) {
                            let a = lay.inst_base[k] as usize;
                            key_pts.insert(k, Gpu::read::<[u32; 4]>(&b_pts, total)[a..a + lay.caps[k] as usize].to_vec());
                        }
                    }
                    let store = o.cache_dir.as_ref().and_then(|d| {
                        let mut h = Hash::new();
                        // the very program: every build has its own caches (ray counts and the order of the passes are Rust code)
                        match std::env::current_exe().and_then(std::fs::read) {
                            Ok(b) => h.add("program", &b),
                            Err(e) => {
                                eprintln!("warn: --cache-dir: cannot read this program ({e}); no cache is kept");
                                return None;
                            }
                        }
                        h.add("graphs", graphs.as_ref().map(|g| format!("{}{}", crate::graph::NODES_METAL, g.source)).unwrap_or_default().as_bytes());
                        h.add("machine", gpu.machine().as_bytes());
                        h.add("layout", bytemuck::cast_slice(&[total as u32, npass as u32, nslots as u32 | (group.is_some() as u32) << 16, cflags, o.cache_rays, o.cache_rays2, key_fs.gl_cache.len() as u32, acols.len() as u32]));
                        if o.bright_places > 0 || o.later_rays > 0 { h.add("bright places", bytemuck::cast_slice(&[o.bright_places as u32, o.later_rays])); }
                        h.add("world", bytemuck::cast_slice(&[key_fs.sun_irr, key_fs.sun_dir, ambient, [j.world.sky_strength, 0.0, 0.0, 0.0]]));
                        h.add("skyl", bytemuck::cast_slice(&sky_hash.done()));
                        h.add("pos", bytemuck::cast_slice(pos));
                        h.add("nrm", bytemuck::cast_slice(nrm));
                        h.add("uv", bytemuck::cast_slice(uv));
                        h.add("idx", bytemuck::cast_slice(idx));
                        h.add("tmat", bytemuck::cast_slice(&tmat));
                        // (every test switch: some leave points out, or mark them)
                        let mut sw: Vec<String> = std::env::vars().filter(|(k, _)| k.starts_with("REEVEE_")).map(|(k, v)| format!("{k}={v}")).collect();
                        sw.sort();
                        h.add("switches", format!("{sw:?} {:?} {}", (debug("no-need"), env_f("REEVEE_OLD_FILL", 0.0) > 0.0, debug("no-slots")), debug("no-hot")).as_bytes());
                        h.add("cut", &[debug("tie-keep") as u8, debug("no-tiebreak") as u8, tie_marks as u8]);
                        h.add("gm", bytemuck::cast_slice(&gm));
                        h.add("ctri", bytemuck::cast_slice(&ctri));
                        h.add("pts", Gpu::read::<u8>(&b_pts, total * 16));
                        h.add("inst", bytemuck::cast_slice(&key_gi));
                        h.add("desc", bytemuck::cast_slice(&key_descs));
                        h.add("imat", bytemuck::cast_slice(&key_imats));
                        for (m, objs) in &groups {
                            h.add(&format!("group {m}"), bytemuck::cast_slice(&objs.iter().map(|&x| x as u64).collect::<Vec<_>>()));
                        }
                        h.add("mats", bytemuck::cast_slice(&key_fs.mats_cache));
                        h.add("params", bytemuck::cast_slice(&key_fs.params_cache));
                        h.add("lights", bytemuck::cast_slice(&key_fs.gl_cache));
                        h.add("attr", bytemuck::cast_slice(attr_dat));
                        h.add("attrtab", bytemuck::cast_slice(&attr_tab));
                        for t in &sc.textures {
                            h.add(&format!("tex {} {} {}", t.w, t.h, t.srgb), bytemuck::cast_slice(&t.key));
                        }
                        Some((Store { dir: d.clone(), limit: (o.cache_dir_gb * 1e9) as u64 }, h.done()))
                    });
                    // a shot whose light never leaves the key stage's needs only the finished pass
                    let all = light_moves || o.cache_full;
                    again.set(all && group.is_none());
                    let mut parts: Vec<(&Buf, usize)> = if all { pbuf.iter().chain([&b_esun]).map(|b| (b, total * 8)).collect() } else { vec![(&pbuf[npass - 1], total * 8)] };
                    parts.push((&b_eslot, total * 8 * (nslots + 1)));
                    if nslots > 0 {
                        parts.push((&b_slots, total * 8 * nsl));
                    }
                    let hit = store.as_ref().and_then(|(st, k)| st.load(*k, all, &mut parts.iter().map(|&(b, n)| Gpu::bytes_mut(b, n)).collect::<Vec<_>>()));
                    let run_key = |list: Option<&[u32]>, ps: std::ops::Range<usize>| {
                        let b = list.map(|l| (gpu.buffer_from(l), l.len()));
                        run_passes(&kt, &kbi, &kbim, &ktb, &kgo, b.as_ref().map(|(b, n)| (b, *n)), ps, key_fs.sun_irr, key_fs.sun_dir, key_fs.gl_cache.len() as u32, None, true)
                    };
                    let mut pm = vec![0f64; npass];
                    // Only the points that something looks up; the others take the value of the last such point before them on their object
                    let sparse = coarse != 0 && !debug("no-need") && !o.cache_full;
                    if sparse && (hit.is_none() || light_moves) {
                        cache_ms_this += find_need(&mut |l| if hit.is_none() && !l.is_empty() { pm[0] += run_key(Some(l), 0..1)[0] });
                    }
                    if hit.is_none() && !sparse {
                        pm = run_key(None, 0..1);
                    }
                    if hit.is_none() || light_moves {
                        let (h, new) = find_hot(false, &key_gi, &key_descs, &key_fs, &key_imats, &mut |l| if hit.is_none() && !l.is_empty() { pm[0] += run_key(Some(l), 0..1)[0] });
                        *hot_key.borrow_mut() = h;
                        key_middle.set(middle.get());
                        only_hot.write().unwrap().extend(new);
                        set_hot(hot_key.borrow().as_ref());
                    }
                    if hit.is_none() && !sparse && nslots == 0 {
                        pm.iter_mut().zip(run_key(None, 1..npass)).for_each(|(a, b)| *a += b);
                    } else if hit.is_none() {
                        for pass in 0..npass {
                            let list = { let nd = need.borrow(); let nd: &[u8] = &nd; par_pick(total, &|i| nd[i] != 0) };
                            if pass > 0 {
                                pm[pass] += run_key(Some(&list[..]).filter(|_| sparse), pass..pass + 1)[pass];
                            }
                            if pass == 1 && npass > 2 && hot_key.borrow().as_ref().is_some_and(|h| h.glows) {
                                let (h, new) = find_hot(true, &key_gi, &key_descs, &key_fs, &key_imats, &mut |l| if !l.is_empty() { run_key(Some(l), 0..2).iter().zip(&mut pm).for_each(|(a, b)| *b += a) });
                                only_hot.write().unwrap().extend(new);
                                set_hot(h.as_ref());
                            }
                            let nd = need.borrow();
                            let nd: &[u8] = &nd;
                            if pass + 1 == npass && std::env::var("REEVEE_MARK_SKIPPED").is_ok() {
                                // (test: what was left out glows magenta; a picture must show none of it)
                                let v: &mut [[u16; 4]] = bytemuck::cast_slice_mut(Gpu::bytes_mut(&pbuf[pass], total * 8));
                                let all: Vec<usize> = (0..lay.caps.len()).collect();
                                let mut from = vec![u32::MAX; total];
                                fill_from(&lay, nd, pass, Gpu::read(&b_pts, total), &Faces { pos, nrm, idx, gm: &gm, mesh: &key_mesh }, env_f("REEVEE_OLD_FILL", 0.0) > 0.0, &all, &mut from);
                                from.iter().zip(v).filter(|(f, _)| **f != u32::MAX).for_each(|(_, v)| *v = [0x5640, 0, 0x5640, 0x3c00]);
                                continue;
                            }
                            if sparse { fill(nd, pass, &slot_mesh); }
                            if group.is_none() && nslots > 0 && pass > 2 { pm[pass] += add_part(&kt, pass - 1); }
                            if group.is_none() && nslots > 0 && pass > 1 && pass + 1 == npass { pm[pass] += add_part(&kt, pass); }
                        }
                    }
                    cache_ms_this += pm.iter().sum::<f64>();
                    if let Ok(dir) = std::env::var("REEVEE_DUMP_CACHE") {
                        // test: the key stage's buffers to files (to compare two processes)
                        for (n, b, sz) in pbuf.iter().enumerate().map(|(i, b)| (format!("pass{i}"), b, 8)).chain([("esun".to_string(), &b_esun, 8), ("pts".to_string(), &b_pts, 16)]) {
                            std::fs::write(format!("{dir}/{n}.bin"), Gpu::read::<u8>(b, total * sz)).map_err(|e| e.to_string())?;
                        }
                        let names: Vec<&str> = inst_objs.iter().map(|&oi| j.objects[oi].name.as_str()).collect();
                        std::fs::write(format!("{dir}/names.txt"), names.join("\n")).map_err(|e| e.to_string())?;
                    }
                    cache_note = if hit.is_some() { format!(" (key stage f{key_frame}: from --cache-dir in {:.0} ms)", kt0.elapsed().as_secs_f64() * 1e3) } else { format!(" (key stage f{key_frame}: points placed in {place_ms:.0} ms, passes {} ms)", pm.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>().join(" + ")) };
                    key_done = true;
                    crate::prof::phase("key light, checksum and store");
                    // (a group's sample is a point that is computed, not one that copies)
                    {
                        let (pts, c0): (&[[u32; 4]], &[[u16; 4]]) = (Gpu::read(&b_pts, total), Gpu::read(&pbuf[0], total));
                        for g in groups_of.iter_mut() {
                            let p = &pts[g.2 as usize];
                            if p[0] != u32::MAX && p[0] & PT_COPY != 0 {
                                let q = copy_of(g.2, p);
                                if matches!(c0[q as usize][3], 0x3c00 | 0x4200) { g.2 = q; }
                            }
                        }
                    }
                    if light_moves {
                        // (a group's sample is one that is needed, as far as any of the group is)
                        let (nd, pts): (_, &[[u32; 4]]) = (need.borrow(), Gpu::read(&b_pts, total));
                        for g in groups_of.iter_mut().filter(|g| coarse != 0 && nd[g.2 as usize] < npass as u8) {
                            if let Some(q) = (g.0..g.0 + g.1).filter(|&q| pts[q as usize][0] != u32::MAX && pts[q as usize][0] & PT_COPY == 0).max_by_key(|&q| nd[q as usize]).filter(|&q| nd[q as usize] > nd[g.2 as usize]) {
                                g.2 = q;
                            }
                        }
                    }
                    for (g, &(_, _, r)) in groups_of.iter().enumerate() {
                        for p in 0..npass {
                            key_rep[p][g] = Gpu::read::<[u16; 4]>(&pbuf[p], total)[r as usize];
                        }
                        for s in 0..nsl {
                            key_rep_slot[s][g] = Gpu::read::<[u16; 4]>(&b_slots, total * nsl)[s * total + r as usize];
                        }
                    }
                    // the light level below which a change is not visible: a share of the mean over the shot
                    let me = key_rep[npass - 1].iter().map(|v| half_rgb(v).iter().sum::<f32>() as f64 / 3.0).filter(|x| x.is_finite()).sum::<f64>() / ngroups.max(1) as f64;
                    e_floor = env_f("REEVEE_TOUCH_FLOOR", TOUCH_FLOOR) * me as f32;
                    if o.timing {
                        let nd = need.borrow();
                        let m = |p: usize, f: &dyn Fn(usize) -> bool| { let v: Vec<f64> = groups_of.iter().enumerate().filter(|(_, x)| f(x.2 as usize)).map(|(g, _)| half_rgb(&key_rep[p][g]).iter().sum::<f32>() as f64 / 3.0).collect(); mean(&v) };
                        eprintln!("cache floor: {e_floor:.5}, mean light of all samples {:.4} (sky only {:.4}), of the needed {:.4}, of the seen {:.4}", me, m(0, &|_| true), m(npass - 1, &|i| nd[i] as usize == npass), m(npass - 1, &|i| Gpu::read::<[u32; 4]>(&b_pts, total)[i][0] & PT_SEEN != 0));
                    }
                    stats.cache_hash = hit.unwrap_or_else(|| {
                        let mut hs: Vec<u64> = pbuf.iter().chain([&b_esun]).map(|b| hash_buf(b, total)).collect();
                        hs.push(hash_buf(&b_slots, total * nsl));
                        hs.iter().fold(0u64, |a, &h| a.rotate_left(9) ^ h)
                    });
                    if let (Some((st, k)), None) = (&store, hit) {
                        cache_ms_this += crate::prof::sent_ms(); // (ends the program if the GPU failed: such light must not be stored)
                        match st.save(*k, &Meta { all, cache_hash: stats.cache_hash }, &parts.iter().map(|&(b, n)| Gpu::read::<u8>(b, n)).collect::<Vec<_>>()) {
                            Ok(n) => cache_note.push_str(&format!(" (stored, {} MB)", n >> 20)),
                            Err(e) => eprintln!("warn: the cache is not stored: {e}"),
                        }
                    }
                    crate::prof::frame(f);
                    crate::prof::phase("light update, CPU");
                    prev_sig = Some(Vec::new());
                    prev_coef = None;
                    // Where the light is the same in the whole shot, only its last pass is asked from here on: the memory of the others goes back before the
                    // buffers of the picture's size are made. (Metal's `MTLPurgeableState::Empty`: the buffers stay, their contents and their memory do not.)
                    if !light_moves && !o.cache_full && o.ref_probe.is_none() {
                        crate::prof::sent_ms();
                        filling.borrow_mut().take();
                        pbuf[..npass - 1].iter().chain([&b_esun, &b_pts, &b_seen]).for_each(|b| { MTLResource::setPurgeableState(&**b, MTLPurgeableState::Empty); });
                        // The driver keeps what the GPU has just used for about a second more, longer than it takes to reach the first picture. A residency set that ends asks for it sooner
                        // (measured in a scene with 20 million points: 900 MB back within half a second)
                        gpu.let_go(pbuf[..npass - 1].iter().chain([&b_esun, &b_pts, &b_seen]));
                    }
                    mem("light");
                }
                let whole = cache_stage(state, fs, gi, descs, imats);
                // (a small bright surface that moves or changes is a lamp to what sees it)
                // (and what begins or ends to shine that brightly, or changes its strength)
                let bright = |k: usize, state: &[ObjState], fs: &FrameSet, descs: &[InstDesc]| hot_key.borrow().as_ref().is_some_and(|h| h.objs[k])
                    || [(&key_state[..], &key_fs, key_descs[k].mask), (state, fs, descs[k].mask)].iter().any(|(st, fs, mask)| *mask != 0 && st[inst_objs[k]].mats.iter().flatten().any(|&m| {
                        let e = fs.mats_cache[m].emission;
                        shines.contains(&m) || 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2] > 12.0 * key_middle.get()
                    }));
                // (what makes all light new; and the stage's glow, if the rest of what changes only moves)
                let glow_of = |go_on: &[usize], cs: &CacheStage, state: &[ObjState], fs: &FrameSet, gi: &[GInst], descs: &[InstDesc], imats: &[u32]| -> (Vec<usize>, Option<Vec<u8>>) {
                    let lit: Vec<usize> = cs.changed.iter().copied().filter(|&k| bright(k, state, fs, descs)).collect();
                    // (other lamps or another sun than at the key stage, as long as it stands so for several anchors, is a base of its own too: after the last lamp of a walk through the house
                    // had come on, all light was computed anew at each of 40 anchors though only three people moved)
                    if !cs.all_change && lit.is_empty() || cs.all_change && !o.local_mix {
                        return (lit, None);
                    }
                    let lamps: Vec<u8> = if cs.all_change { [&b"lamps"[..], bytemuck::bytes_of(&fs.sun_irr), bytemuck::bytes_of(&fs.sun_dir), bytemuck::cast_slice(&fs.gl_cache)].concat() } else { vec![] };
                    if lit.is_empty() { return (lit, Some(lamps)); }
                    // (with whatever has another material than at the key stage, a dim glow beside the bright ones, and what only comes or goes: all but the things that move on)
                    let lit: Vec<usize> = cs.changed.iter().zip(&cs.changed_same_mats).filter(|(k, same)| !**same || lit.contains(k) || !go_on.contains(k)).map(|x| *x.0).collect();
                    let mut v = lamps;
                    for &k in &lit {
                        v.extend_from_slice(&(k as u32).to_le_bytes());
                        v.extend_from_slice(bytemuck::bytes_of(&gi[k]));
                        v.extend_from_slice(&descs[k].mask.to_le_bytes());
                        for q in gi[k].mat_off as usize..(gi[k].mat_off + (gi[k].mat_count & 0x1fff_ffff)) as usize {
                            let m = imats[q] as usize;
                            v.extend_from_slice(bytemuck::bytes_of(&fs.mats_cache[m]));
                            if let Some(g) = graphs.as_ref().and_then(|g| g.materials.get(m)) {
                                v.extend_from_slice(bytemuck::cast_slice(&fs.params_cache[g.param_offset as usize..(g.param_offset + g.param_count) as usize]));
                            }
                        }
                    }
                    (lit, Some(v))
                };
                let two_bases = (glow_moves || o.local_mix) && nslots == 0 && coarse != 0 && !o.cache_full && !debug("no-idle");
                if two_bases && glow_stages.is_none() {
                    // (from the whole shot's anchors, so that a picture does not hang on which others are rendered)
                    let mut at: Vec<usize> = plan.values().flat_map(|p| [p.0, p.1]).collect();
                    at.sort_unstable();
                    at.dedup();
                    let mut n: std::collections::HashMap<Vec<u8>, std::collections::HashSet<Vec<u8>>> = Default::default();
                    let mut poses: std::collections::HashMap<usize, std::collections::HashSet<Vec<u8>>> = Default::default();
                    for &t in &at {
                        let (st, fs) = (state_of(&sc.tracks[t]), frame_set(&sc.tracks[t])?);
                        let (gi, descs, _) = instances(&st, &fs);
                        for k in (0..gi.len()).filter(|&k| dynamic[inst_objs[k]]) { poses.entry(k).or_default().insert([bytemuck::bytes_of(&gi[k].m), &gi[k].mesh.to_le_bytes()[..], &descs[k].mask.to_le_bytes()[..]].concat()); }
                    }
                    go_on = poses.into_iter().filter(|x| x.1.len() > 2).map(|x| x.0).collect();
                    for t in at {
                        let (st, fs) = (state_of(&sc.tracks[t]), frame_set(&sc.tracks[t])?);
                        let (gi, descs, imats) = instances(&st, &fs);
                        let cs = cache_stage(&st, &fs, &gi, &descs, &imats);
                        if let (_, Some(v)) = glow_of(&go_on, &cs, &st, &fs, &gi, &descs, &imats) { n.entry(v).or_default().insert(cs.sig); }
                    }
                    let n: std::collections::HashMap<Vec<u8>, usize> = n.into_iter().map(|(k, v)| (k, v.len())).collect();
                    eprintln!("cache: {} glows other than the key stage's, {} of them for several stages: computed once, what moves beside them locally", n.len(), n.values().filter(|&&x| x > 1).count());
                    glow_stages = Some(n);
                }
                let CacheStage { all_change, changed, changed_same_mats, changed_reach, attached, cgi, cdescs, geo_sig, sig } = whole;
                let whole = CacheStage { all_change, changed: changed.clone(), changed_same_mats: changed_same_mats.clone(), changed_reach: vec![], attached, cgi: vec![], cdescs: vec![], geo_sig: vec![], sig: vec![] };
                let (lit, glow_sig) = glow_of(&go_on, &whole, state, fs, gi, descs, imats);
                let glow_sig = glow_sig.filter(|v| two_bases && glow_stages.as_ref().unwrap().get(v).is_some_and(|&n| n > 1));
                let all_change = all_change || !lit.is_empty();
                if prev_sig.as_ref() != Some(&sig) {
                    let mut steps = std::collections::VecDeque::from(match &glow_sig {
                        None => vec![Step::Whole],
                        Some(v) if second.as_ref().is_some_and(|b| b.sig == *v) => vec![Step::Local],
                        Some(_) => vec![Step::Base, Step::Local],
                    });
                    let mut whole_hot: Option<Hot> = None;
                    let mut whole_later: Option<Option<Hot>> = None; // (where the look after pass 1 found others, or none, for the later bounces)
                    while let Some(step) = steps.pop_front() {
                    // (what the step sees: the stage; the key stage with this glow; the stage against that)
                    let moving = |k: &usize| !lit.contains(k);
                    let standing: Vec<usize> = if matches!(step, Step::Base) { lit.clone() } else { changed.clone() };
                    let own_base;
                    let (state, gi, descs, t, tb, go, bi) = if matches!(step, Step::Base) {
                        let (mut st, mut g, mut d) = (state.to_vec(), gi.to_vec(), descs.to_vec());
                        for &k in changed.iter().filter(|k| moving(k)) {
                            st[inst_objs[k]] = key_state[inst_objs[k]].clone();
                            (g[k].m, g[k].n, g[k].mesh) = (key_gi[k].m, key_gi[k].n, key_gi[k].mesh);
                            d[k] = key_descs[k];
                        }
                        let (t, tb, go) = make_tlas(&d);
                        let bi = gpu.buffer_from(&g);
                        own_base = (st, g, d, t, tb, go, bi);
                        (&own_base.0, &own_base.1, &own_base.2, &own_base.3, &own_base.4, &own_base.5, &own_base.6)
                    } else {
                        (state, gi, descs, t, tb, go, bi)
                    };
                    let (mut cgi, mut cdescs) = (cgi.clone(), cdescs.clone());
                    if matches!(step, Step::Base) {
                        for &k in changed.iter().filter(|k| moving(k)) {
                            (cgi[k], cdescs[k]) = (gi[k], descs[k]);
                        }
                    }
                    let part = |f: &dyn Fn(&usize) -> bool| -> (Vec<usize>, Vec<bool>, Vec<f32>) { let v: Vec<usize> = (0..changed.len()).filter(|&q| f(&changed[q])).collect(); (v.iter().map(|&q| changed[q]).collect(), v.iter().map(|&q| changed_same_mats[q]).collect(), v.iter().map(|&q| changed_reach[q]).collect()) };
                    let (changed, changed_same_mats, changed_reach) = match step { Step::Whole => part(&|_| true), Step::Base => part(&|k| !moving(k)), Step::Local => part(&moving) };
                    let geo_sig = if matches!(step, Step::Local) { [&sig[..], b"second base"].concat() } else { geo_sig.clone() };
                    let all_change = all_change && !matches!(step, Step::Local);
                    // back to the key stage's values (or the second base's), then recompute where this frame differs from it
                    for (ssel, sn, sb) in saved.drain(..) {
                        copy_points(&ssel, sn, &sb, true);
                    }
                    if !matches!(step, Step::Local) {
                        if let Some(b) = second.take() {
                            for (ssel, sn, sb) in b.saved {
                                copy_points(&ssel, sn, &sb, true);
                            }
                            own_need.extend(b.need);
                            filled |= b.filled;
                            (key_rep, key_rep_slot) = (b.rep, b.rep_slot);
                        }
                    }
                    if matches!(step, Step::Local) && second.as_ref().is_some_and(|b| b.hot.as_ref().is_some_and(|h| changed.iter().any(|&k| h.objs[k]))) {
                        // (what moves shines brightly in this glow: all light after all, and for its other stages too)
                        glow_stages.as_mut().unwrap().insert(glow_sig.clone().unwrap(), 0);
                        steps.push_back(Step::Whole);
                        continue;
                    }
                    let mut to_place: Vec<(usize, usize)> = Vec::new();
                    for (k, &km) in key_mesh.iter().enumerate() {
                        let want = if standing.contains(&k) { gi[k].mesh as usize } else { km };
                        let want = if src[want] == src[km] { km } else { want };
                        let first = want == km && key_hidden[k] && standing.contains(&k);
                        if slot_mesh[k] != want || (first && unmarked[k]) {
                            let a = lay.inst_base[k] as usize;
                            new_places.borrow_mut().push(k);
                            match key_pts.get(&k).filter(|_| want == km && !first) {
                                Some(p) => {
                                    Gpu::write_at(&b_pts, a, p);
                                    unmarked[k] = key_hidden[k];
                                }
                                None => {
                                    Gpu::write_at(&b_pts, a, &obj_points(&lay, &pre, &src, &gm, k, want, dynamic[inst_objs[k]] && !no_place, false));
                                    to_place.push((a, a + lay.block[want] as usize));
                                    unmarked[k] = false;
                                }
                            }
                            slot_mesh[k] = want;
                        }
                    }
                    // (all points of an object count that stands there with other points than the key stage's, or was hidden then)
                    if !own_need.is_empty() || changed.iter().any(|&k| src[gi[k].mesh as usize] != src[key_mesh[k]] || key_hidden[k]) {
                        let mut nd = need.borrow_mut();
                        for (a, v) in own_need.drain(..) {
                            nd[a..a + v.len()].copy_from_slice(&v);
                        }
                        for &k in changed.iter().filter(|&&k| descs[k].mask != 0 && (src[gi[k].mesh as usize] != src[key_mesh[k]] || key_hidden[k])) {
                            let q = lay.inst_base[k] as usize..(lay.inst_base[k] + lay.caps[k]) as usize;
                            own_need.push((q.start, nd[q.clone()].to_vec()));
                            nd[q].fill(npass as u8);
                        }
                    }
                    if filled && !all_change {
                        cache_ms_this += crate::prof::sent_ms();
                        let nd = need.borrow();
                        (0..npass).for_each(|p| fill(&nd, p, &slot_mesh));
                        filled = false;
                    }
                    if all_change || !changed.is_empty() {
                        let lt = Instant::now();
                        Gpu::write(&b_mat_cache, &fs.mats_cache);
                        Gpu::write(&b_par_cache, &fs.params_cache);
                        if !fs.gl_cache.is_empty() {
                            Gpu::write(&b_lights_cache.borrow(), &fs.gl_cache);
                        }
                        match second.as_ref() { Some(b) => set_hot(b.hot.as_ref()), None => set_hot(hot_key.borrow().as_ref()) }
                        let nl = fs.gl_cache.len() as u32;
                        let (ct, cbi, ctb, cgo) = if attached > 0 { // (the second base too: its things that move stand at the key stage's place)
                            let (a, b, c) = make_tlas(&cdescs);
                            (a, gpu.buffer_from(&cgi), b, c)
                        } else {
                            (t.clone(), bi.clone(), tb.clone(), go.clone())
                        };
                        for (a, b) in to_place {
                            let (wt, wtb, wgo) = make_tlas_of(&cdescs, true);
                            cache_ms_this += place(&wt, &cbi, &wtb, &wgo, a, b);   // (the stage as the cache sees it)
                            if coarse != 0 {
                                // Seen by eight of the shot's cameras, at this stage
                                let st = Stage { tl: ct.clone(), tb: ctb.clone(), go: cgo.clone(), bi: cbi.clone(), bim: bim.clone(), mats: gpu.buffer_from(&fs.mats), par: gpu.buffer_from(&fs.params), cams: (0, mcams, mcams.div_ceil(8)), near: true };
                                cache_ms_this += look(&[st], a, b, false).0;
                            }
                        }
                        let mut touch_ms = 0.0;
                        // which points the change reaches: the touch kernel, one run per distinct geometry of the change
                        let change: Option<std::rc::Rc<Change>> = if all_change || o.cache_full {
                            None
                        } else if let Some((_, b)) = touch_memo.as_ref().filter(|(g, _)| *g == geo_sig) {
                            Some(b.clone())
                        } else {
                            let (v, ms) = touch_of((&key_gi, &key_descs, &key_state), (gi, descs, state), &cdescs, &cbi, &changed, &changed_same_mats, changed_reach.iter().copied().fold(0f32, f32::max), fs, (0.0, 1, &[]));
                            touch_ms += ms;
                            let v = std::rc::Rc::new(v);
                            touch_memo = Some((geo_sig.clone(), v.clone()));
                            Some(v)
                        };
                        cache_ms_this += touch_ms;
                        let mut pass_ms = vec![0f64; npass];
                        let mut run = |sel: &Buf, n: usize, ps: std::ops::Range<usize>| {
                            // (beside the second base each bounce takes the places the base's own took, or the test of what has changed finds the difference between them everywhere)
                            let later = second.as_ref().filter(|_| matches!(step, Step::Local)).and_then(|b| b.later.as_ref().map(|l| (&b.hot, l)));
                            let parts = match later { Some(_) if ps.start < 2 && ps.end > 2 => vec![ps.start..2, 2..ps.end], _ => vec![ps] };
                            for ps in parts {
                                if let Some((first, later)) = later { set_hot(if ps.start < 2 { first.as_ref() } else { later.as_ref() }) }
                                for (a, b) in pass_ms.iter_mut().zip(run_passes(&ct, &cbi, &bim, &ctb, &cgo, Some((sel, n)), ps, fs.sun_irr, fs.sun_dir, nl, change.as_deref(), true)) {
                                    *a += b;
                                }
                            }
                        };
                        let bits = change.as_ref().map(|c| &c.bits);
                        let nbits = bits.map(|b| par_pick(total, &|i| b[i] != 0).len()).unwrap_or(total);
                        let mut grown = vec![0usize; npass];
                        let mut npts = total;
                        let save = |list: &[u32], saved: &mut Vec<(Buf, usize, Vec<Buf>)>| -> Buf {
                            let n = list.len();
                            let bs = gpu.buffer_from(list);
                            let bk = backup_bufs(n);
                            copy_points(&bs, n, &bk, false);
                            saved.push((bs.clone(), n, bk));
                            bs
                        };
                        // (what no camera sees counts as changed at four times the difference)
                        let differ = |i: usize, a: &[f32; 3], b: &[f32; 3]| { let u = if coarse != 0 && Gpu::read::<[u32; 4]>(&b_pts, total)[i][0] & PT_SEEN == 0 { 4.0 } else { 1.0 }; (0..3).any(|c| (a[c] - b[c]).abs() > u * (touch_rel * a[c].min(b[c]) + e_floor)) };
                        // All of it is computed anew: pass 0 first, then the small bright surfaces of this very stage
                        let anew = bits.is_none();
                        let mut glows = false;
                        (whole_hot, whole_later) = (None, None);
                        if anew {
                            let list = { let nd = need.borrow(); let nd: &[u8] = &nd; par_pick(total, &|i| nd[i] != 0) };
                            let bs = save(&list, &mut saved);
                            // where the sun stands still and the lamps do but for their strength, pass 0 keeps the sky's light of the key stage wherever nothing moved
                            if o.local_mix && coarse != 0 && matches!(step, Step::Whole) && !changed.is_empty() && fs.sun_irr == key_fs.sun_irr && fs.sun_dir == key_fs.sun_dir && lamps_stand(&fs.gl_cache, &key_fs.gl_cache) {
                                let (mut c, t) = touch_of((&key_gi, &key_descs, &key_state), (gi, descs, state), &cdescs, &cbi, &changed, &changed_same_mats, changed_reach.iter().copied().fold(0f32, f32::max), fs, (0.0, 1, &[]));
                                c.whole = true;
                                touch_ms += t;
                                cache_ms_this += t;
                                let p0 = run_passes(&ct, &cbi, &bim, &ctb, &cgo, Some((&bs, list.len())), 0..1, fs.sun_irr, fs.sun_dir, nl, Some(&c), true)[0];
                                cache_ms_this += p0;
                                cache_note.push_str(&format!(" (the sky's light kept at {} of {} points: test {t:.0} ms, pass 0 {p0:.0} ms)", list.iter().filter(|&&i| c.bits[i as usize] & 25 == 0).count(), list.len()));
                            } else {
                                run(&bs, list.len(), 0..1);
                            }
                            let (h, new) = find_hot(false, &cgi, &cdescs, fs, imats, &mut |l| if !l.is_empty() { let b = save(l, &mut saved); run(&b, l.len(), 0..1) });
                            set_hot(h.as_ref());
                            own_need.extend(new.iter().map(|&i| (i as usize, vec![0u8])));
                            glows = npass > 2 && h.as_ref().is_some_and(|h| h.glows);
                            whole_hot = h;
                        }
                        if glows {
                            // (pass 1, then what stands out for the later ones)
                            let fills = coarse != 0 && !debug("no-need") && !o.cache_full;
                            let list = { let nd = need.borrow(); let nd: &[u8] = &nd; if fills { fill(nd, 0, &slot_mesh); } par_pick(total, &|i| nd[i] != 0) };
                            run(&gpu.buffer_from(&list), list.len(), 1..2);
                            let (h, new) = find_hot(true, &cgi, &cdescs, fs, imats, &mut |l| if !l.is_empty() { let b = save(l, &mut saved); run(&b, l.len(), 0..2) });
                            set_hot(h.as_ref());
                            whole_later = Some(h);
                            own_need.extend(new.iter().map(|&i| (i as usize, vec![0u8])));
                        }
                        let nd = need.borrow();
                        let nd: &[u8] = &nd;
                        // (every other point stays out of all that follows)
                        let needed: Vec<u32> = par_pick(total, &|i| nd[i] != 0);
                        let nneed = needed.len();
                        match bits {
                            // (nearly) everything: every point, as a full build does
                            // (and what no point needs takes its neighbour's, pass by pass, as there: before, it kept the key stage's light, that of a lamp that is off by now)
                            None => {
                                let (bs, fills) = (gpu.buffer_from(&needed), coarse != 0 && !debug("no-need") && !o.cache_full);
                                cache_ms_this += crate::prof::sent_ms();
                                for p in 0..npass {
                                    if p > glows as usize { run(&bs, nneed, p..p + 1); }
                                    if fills { fill(nd, p, &slot_mesh); }
                                }
                                filled |= fills;
                            }
                            Some(_) if nbits * 10 > nneed * 9 => {
                                let bs = save(&needed, &mut saved);
                                run(&bs, nneed, 0..npass);
                            }
                            Some(bits) => {
                                // state per point: 1 = saved, 2 = its bounce passes run, 4 = the ray test reached them, but whether
                                // the change is large enough to see is not known yet: every fourth such point is computed
                                // first, and its neighbours only where it changed (a lamp seen by one ray in 128 far away)
                                let mut st = vec![0u8; total];
                                // (every one that no camera sees: they have few rays, and others copy them; tested for bounces again) and whole blocks (block_of)
                                let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
                                needed.iter().map(|&i| i as usize).for_each(|i| {
                                    let b = bits[i];
                                    st[i] = if b & 8 != 0 { 3 } else if b & 3 != 0 { if i % 4 == 0 || (coarse != 0 && pts[i][0] & PT_SEEN == 0) { 7 } else { 5 } } else if b != 0 { 1 } else { 0 };
                                });
                                // Every run of 16 with such seen points has one that decides: before, only a point whose number divides by
                                // four did, which was often an unseen one (not tested for bounces), so the seen ones kept the key stage's light
                                if coarse != 0 {
                                    for run in needed.chunk_by(|a, b| a / 16 == b / 16) {
                                        if !run.iter().any(|&i| st[i as usize] == 7) {
                                            if let Some(&i) = run.iter().find(|&&i| st[i as usize] == 5) {
                                                st[i as usize] = 7;
                                            }
                                        }
                                    }
                                }
                                // (16: only a group's sample; its block comes along when the group changes. what no camera sees is
                                // sampled in every fourth group)
                                groups_of.iter().enumerate().filter(|(_, x)| nd[x.2 as usize] != 0).filter(|(g, x)| coarse == 0 || g % 4 == 0 || pts[x.2 as usize][0] & PT_SEEN != 0).for_each(|(_, g)| { let s = &mut st[g.2 as usize]; if *s & 2 == 0 { *s |= if coarse != 0 && *s & 4 == 0 { 19 } else { 3 } } });
                                // adds the blocks of a list to it; the points that were not saved yet go to `fresh`
                                let whole = |list: Vec<u32>, st: &mut Vec<u8>, fresh: &mut Vec<u32>| -> Vec<u32> {
                                    if coarse == 0 {
                                        return list;
                                    }
                                    let mut out = list.clone();
                                    for &i in &list {
                                        if st[i as usize] & 16 != 0 {
                                            continue;
                                        }
                                        block_of(i, pts, |q| if st[q] & 2 == 0 && nd[q] != 0 {
                                            if st[q] == 0 {
                                                fresh.push(q as u32);
                                            }
                                            st[q] |= 3;
                                            out.push(q as u32);
                                        });
                                    }
                                    out
                                };
                                let pick = |f: &(dyn Fn(usize) -> bool + Sync)| -> Vec<u32> { par_pick(needed.len(), &|q| f(needed[q] as usize)).into_iter().map(|q| needed[q as usize]).collect() };
                                let s1 = whole(pick(&|i| st[i] & 2 != 0), &mut st, &mut Vec::new());
                                let mut p0 = pick(&|i| bits[i] & 5 != 0);
                                if coarse != 0 {
                                    let mut on = vec![false; total];
                                    p0.iter().for_each(|&i| block_of(i, pts, |q| if nd[q] != 0 { on[q] = true; st[q] |= 1; }));
                                    p0 = pick(&|i| on[i]);
                                }
                                let l0 = pick(&|i| st[i] != 0);
                                save(&l0, &mut saved);
                                if !p0.is_empty() {
                                    run(&gpu.buffer_from(&p0), p0.len(), 0..1);
                                }
                                let mut lists: Vec<(Buf, usize)> = Vec::new();
                                let b1 = gpu.buffer_from(&s1);
                                run(&b1, s1.len(), 1..2);
                                cache_ms_this += crate::prof::sent_ms();
                                // where the ray test's own points changed visibly: runs of 16 points, and the runs beside them
                                let mut hot4 = vec![false; total / 16 + 2];
                                {
                                    // a point that became buried or free (its validity) changes what its triangle shows
                                    let (_, n0, bk) = saved.last().unwrap();
                                    let (k0, n) = (Gpu::read::<[u16; 4]>(&bk[0], *n0), Gpu::read::<[u16; 4]>(&pbuf[0], total));
                                    l0.iter().zip(k0).filter(|&(&i, k)| k[3] != n[i as usize][3]).for_each(|(&i, _)| hot4[i as usize / 16] = true);
                                }
                                {
                                    let now: &[[u16; 4]] = Gpu::read(&pbuf[1], total);
                                    let sl: &[[u16; 4]] = Gpu::read(&b_slots, total * nsl);
                                    let (_, n0, bk) = saved.last().unwrap();
                                    let key: &[[u16; 4]] = Gpu::read(&bk[1], *n0);
                                    let ksl: &[[u16; 4]] = Gpu::read(&bk[npass + 1], *n0 * nslots);
                                    for (q, &i) in l0.iter().enumerate() {
                                        let i = i as usize;
                                        if st[i] == 7 {
                                            let (mut a, mut b) = (half_rgb(&key[q]), half_rgb(&now[i]));
                                            for s in 0..nslots {
                                                let (x, y) = (half_rgb(&ksl[s * n0 + q]), half_rgb(&sl[s * total + i]));
                                                for c in 0..3 {
                                                    a[c] += fs.coef[s][c] * x[c];
                                                    b[c] += fs.coef[s][c] * y[c];
                                                }
                                            }
                                            hot4[i / 16] |= differ(i, &a, &b);
                                        }
                                    }
                                }
                                let near = |i: usize| hot4[i / 16] || hot4[i / 16 + 1] || (i >= 16 && hot4[i / 16 - 1]);
                                let mut fresh = Vec::new();
                                let more = pick(&|i| st[i] == 5 && near(i));
                                let more = whole(more, &mut st, &mut fresh);
                                if !fresh.is_empty() {
                                    // (their first pass is the key stage's: no ray test reached them)
                                    save(&fresh, &mut saved);
                                }
                                if !more.is_empty() {
                                    run(&gpu.buffer_from(&more), more.len(), 1..2);
                                }
                                more.iter().for_each(|&i| st[i as usize] = 3);
                                grown[0] = more.len();
                                let reps: Vec<u32> = groups_of.iter().map(|g| g.2).filter(|&r| st[r as usize] == 7).collect();
                                needed.iter().map(|&i| i as usize).for_each(|i| if st[i] & 4 != 0 { st[i] = if st[i] == 7 && near(i) { 3 } else { 1 } });
                                reps.iter().for_each(|&r| st[r as usize] = 3);
                                let s2 = whole(pick(&|i| st[i] & 2 != 0), &mut st, &mut Vec::new());
                                lists.push((gpu.buffer_from(&s2), s2.len()));
                                for p in 1..npass {
                                    if p > 1 {
                                        for (b, n) in &lists {
                                            run(b, *n, p..p + 1);
                                        }
                                    }
                                    // one point of every group is recomputed whatever the test says; where it changed, the
                                    // group and its neighbours follow
                                    let last = p + 1 == npass;
                                    let now: &[[u16; 4]] = Gpu::read(&pbuf[p], total);
                                    let sl: &[[u16; 4]] = Gpu::read(&b_slots, total * nsl);
                                    let mut hot = vec![false; ngroups];
                                    let mut extra: Vec<u32> = Vec::new();
                                    for (g, &(_, _, r)) in groups_of.iter().enumerate() {
                                        let (mut a, mut b) = (half_rgb(&key_rep[p][g]), half_rgb(&now[r as usize]));
                                        if last || group.is_some() {
                                            for s in 0..if group.is_some() { p } else { nslots } { // (the group's: the passes up to this one)
                                                let (x, y) = (half_rgb(&key_rep_slot[s][g]), half_rgb(&sl[s * total + r as usize]));
                                                for c in 0..3 {
                                                    a[c] += fs.coef[s][c] * x[c];
                                                    b[c] += fs.coef[s][c] * y[c];
                                                }
                                            }
                                        }
                                        hot[g] = st[r as usize] & 2 != 0 && differ(r as usize, &a, &b);
                                        if hot[g] && st[r as usize] & 16 != 0 {
                                            // its block too
                                            st[r as usize] &= !16;
                                            extra.push(r);
                                        }
                                    }
                                    let (mut fresh, mut add) = (Vec::new(), Vec::new());
                                    for g in 0..ngroups {
                                        if hot[g] || (g > 0 && hot[g - 1]) || (g + 1 < ngroups && hot[g + 1]) {
                                            let (s0, n, _) = groups_of[g];
                                            for i in s0..s0 + n {
                                                let x = &mut st[i as usize];
                                                if *x & 2 == 0 && nd[i as usize] != 0 {
                                                    if *x == 0 {
                                                        fresh.push(i);
                                                    }
                                                    add.push(i);
                                                    *x = 3;
                                                }
                                            }
                                        }
                                    }
                                    // (the samples themselves have run)
                                    let n0 = extra.len();
                                    add.splice(0..0, extra);
                                    let add = whole(add, &mut st, &mut fresh).split_off(n0);
                                    grown[p] = add.len();
                                    if !fresh.is_empty() {
                                        save(&fresh, &mut saved);
                                    }
                                    if !add.is_empty() {
                                        let b = gpu.buffer_from(&add);
                                        run(&b, add.len(), 1..p + 1);
                                        lists.push((b, add.len()));
                                    }
                                }
                                npts = if o.timing { st.iter().filter(|&&x| x != 0).count() } else { 0 };
                            }
                        }
                        cache_ms_this += pass_ms.iter().sum::<f64>();
                        region_points.push(npts);
                        cache_note.push_str(&format!(" (local update: {} objects, {npts} points; {nbits} touched in {touch_ms:.0} ms, then {:?}, passes {} ms, {:.0} ms in all)", changed.len(), &grown[..], pass_ms.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>().join(" + "), lt.elapsed().as_secs_f64() * 1e3));
                    }
                    if attached > 0 && o.timing {
                        cache_note.push_str(&format!(" ({attached} objects attached)"));
                    }
                    if matches!(step, Step::Base) {
                        cache_ms_this += crate::prof::sent_ms();
                        let mut b = Base { sig: glow_sig.clone().unwrap(), hot: whole_hot.take(), later: whole_later.take(), saved: std::mem::take(&mut saved), need: std::mem::take(&mut own_need), filled: std::mem::take(&mut filled), rep: key_rep.clone(), rep_slot: key_rep_slot.clone() };
                        std::mem::swap(&mut b.rep, &mut key_rep);
                        std::mem::swap(&mut b.rep_slot, &mut key_rep_slot);
                        for (g, &(_, _, r)) in groups_of.iter().enumerate() {
                            (0..npass).for_each(|p| key_rep[p][g] = Gpu::read::<[u16; 4]>(&pbuf[p], total)[r as usize]);
                            (0..nsl).for_each(|s| key_rep_slot[s][g] = Gpu::read::<[u16; 4]>(&b_slots, total * nsl)[s * total + r as usize]);
                        }
                        second = Some(b);
                    }
                    }
                    prev_sig = Some(sig);
                    prev_coef = None;
                    cache_ms_this += crate::prof::sent_ms();
                }
                loaded = Some(ai);
                // (--tween: also an anchor that is a picture of its own; the frames mixed from it come later)
                if (mixed || o.tween > 1 && last_use.contains_key(&ai)) && !held.iter().any(|h| h.0 == ai) {
                    // keep this anchor's result: in the buffers of an anchor that is no longer needed
                    let (b0, b1, b2) = match held.iter().position(|h| h.0 != ta && h.0 != tb2 && (o.tween < 2 || held.len() > 4 || last_use.get(&h.0).is_none_or(|&l| l < nth))) {
                        Some(q) => { let h = held.swap_remove(q); (h.1, h.2, h.3) }
                        None => (gpu.buffer(total * 8), gpu.buffer(if nslots > 0 { total * 8 * nhs } else { 16 }), gpu.buffer(total * 8 * (nslots + 1))),
                    };
                    par_copy(&b0, &pbuf[npass - 1], total);
                    par_copy(&b2, &b_eslot, total * (nslots + 1));
                    if group.is_some() {
                        let cmd = gpu.queue.commandBuffer().unwrap();
                        use objc2_metal::{MTLBlitCommandEncoder, MTLCommandEncoder};
                        let blit = cmd.blitCommandEncoder().unwrap();
                        blit.fillBuffer_range_value(&b1, objc2_foundation::NSRange::new(0, total * 8), 0);
                        blit.endEncoding();
                        let fr = Frame { npoints: total as u32, nslots: nsl as u32, ..Default::default() };
                        let bound = gpu::Bound { tlas: &t, blas: &[], textures: &[], buffers: vec![(12, &b1), (18, &b1), (24, &b_slots)], bytes: vec![(13, bytemuck::bytes_of(&fr)), (25, bytemuck::cast_slice(&[[1f32; 4]; MAX_SLOTS]))], tex_slots: vec![] };
                        gpu::encode_plain(&cmd, &gpu.combine, &bound, MTLSize { width: total, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
                        crate::prof::run(&cmd, "compute");
                        cache_ms_this += gpu::gpu_ms(&cmd);
                    } else if nslots > 0 {
                        par_copy(&b1, &b_slots, total * nslots);
                    }
                    held.push((ai, b0, b1, b2));
                    if keep_less {
                        let b = match held_less.iter().position(|x| !held.iter().any(|h| h.0 == x.0)) { Some(q) => held_less.swap_remove(q).1, None => gpu.buffer(total * 8) };
                        par_copy(&b, &pbuf[npass - 2], total);
                        held_less.push((ai, b));
                    }
                    apart = None;
                }
                }
                if mixed {
                    let lt = Instant::now();
                    let w = match how_far { Some(w) => w, None => progress(ta, ti, tb2)? };
                    let (ha, hb) = (held.iter().find(|h| h.0 == ta).unwrap(), held.iter().find(|h| h.0 == tb2).unwrap());
                    let mb = mix_buf.get_or_insert_with(|| (gpu.buffer(total * 8), gpu.buffer(if nslots > 0 { total * 8 * nhs } else { 16 })));
                    let fr = Frame { npoints: total as u32, nslots: nhs as u32, ..Default::default() };
                    let cmd = gpu.queue.commandBuffer().unwrap();
                    let bound = gpu::Bound {
                        tlas: &t,
                        blas: &[],
                        textures: &[],
                        buffers: vec![(11, &hb.1), (12, &ha.1), (18, &mb.0), (24, &ha.2), (26, &hb.2), (27, &mb.1)],
                        bytes: vec![(13, bytemuck::bytes_of(&fr)), (14, bytemuck::bytes_of(&w))],
                        tex_slots: vec![],
                    };
                    gpu::encode_plain(&cmd, &gpu.mix, &bound, MTLSize { width: total, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
                    lamps_of(&cmd, &ha.3, &hb.3, w, &fs.coef, [0, total as u32]);
                    crate::prof::send(&cmd, "compute");
                    let mut ms = 0.0;
                    // Points that were covered or uncovered on the way (a reveal behind a gliding frame), or whose light changed by more
                    // than a twelfth: a mix is wrong there, so they are computed for this very frame, with the later anchor's light
                    // around them (that anchor is always the loaded one).
                    // (the same for all pictures between the same two anchors: up to 15 looks at 16 million pairs saved)
                    if apart.as_ref().is_none_or(|x| x.0 != (ta, tb2, how_far.is_some())) {
                        // Where only the glow of things differs between the two (and what goes round in its place), nothing is covered or uncovered, and light adds up: a mix is as
                        // right as the anchors stand close. Of a pattern running along a pipe half a million points were computed for every picture
                        let (pa, pb) = (poses(&sc.tracks[ta])?, poses(&sc.tracks[tb2])?);
                        let shines_only = pa.1.iter().zip(&pb.1).any(|(a, b)| a.1 != b.1) && pa.1.iter().zip(&pb.1).all(|(a, b)| a.1 == b.1 || a.1[8..11].iter().chain(&b.1[8..11]).any(|&x| x > 0.0))
                            && pa.0.len() == pb.0.len() && pa.0.iter().zip(&pb.0).all(|(a, b)| a.0 == b.0 && in_place(&a.1, &b.1))
                            && inst_objs.iter().enumerate().all(|(k, &oi)| !dynamic[oi] || rattles[k] || state_of(&sc.tracks[ta])[oi].mesh == state_of(&sc.tracks[tb2])[oi].mesh);
                        let apart_rel = if shines_only && !debug("no-idle") { env_f("REEVEE_APART_GLOW", 3.0) } else { apart_rel };
                        apart = Some(((ta, tb2, how_far.is_some()), far_apart(&ha.1, &hb.1, group.map(|_| (&ha.2, &hb.2)), total, e_floor, if how_far.is_some() { f32::INFINITY } else { apart_rel }))); // (a lamp's change is no error of the mix)
                    }
                    let mut list = apart.as_ref().unwrap().1.clone();
                    // and every point of an object that has turned by more than 10 degrees since either anchor (a fan)
                    let (sa, sb) = (state_of(&sc.tracks[ta]), state_of(&sc.tracks[tb2]));
                    let turned = |a: &M4, b: &M4| { let (a, b) = (mat3_of(a), mat3_of(b)); (0..3).any(|c| a.col(c).normalize_or_zero().dot(b.col(c).normalize_or_zero()) < 0.985) };
                    let spin: Vec<usize> = (0..inst_objs.len()).filter(|&k| { let oi = inst_objs[k]; dynamic[oi] && !rattles[k] && descs[k].mask != 0 && (turned(&sa[oi].matrix, &state[oi].matrix) || turned(&sb[oi].matrix, &state[oi].matrix)) }).collect();
                    if !spin.is_empty() {
                        spin.iter().for_each(|&k| list.extend(lay.inst_base[k]..lay.inst_base[k] + lay.caps[k]));
                        list.sort_unstable();
                        list.dedup();
                    }
                    // An object that grows between the anchors has other points here than there: all of them are computed, on this frame's mesh
                    let grown: Vec<usize> = (0..inst_objs.len()).filter(|&k| { let oi = inst_objs[k]; let m = |s: &[ObjState]| s[oi].mesh.map(|m| src[m]); dynamic[oi] && descs[k].mask != 0 && gm[gi[k].mesh as usize].tri_count > 0 && (m(&sa) != m(&state) || m(&sb) != m(&state)) }).collect();
                    // a board that falls past a wall shades it in this picture and at neither end (`list` does not know: the ends agree). Where that much moves, all that is seen is
                    // computed for this picture, and the inside of a gap that has just opened with it (what lies beside what is seen, `need`)
                    // (a fading lamp is no reason to leave it out; what the light around lacks is added below. The mix then goes by the lamp's way, not by the time)
                    let mut much = false; // (so much moves that the picture is drawn in full too)
                    let all_seen = o.move_mix > 0.0 && coarse != 0 && {
                        let (a, b) = (&sc.tracks[ta], &sc.tracks[tb2]);
                        let (d, way) = mix_fault(&poses(a)?, &poses(&sc.tracks[ti])?, &poses(b)?, how_far.unwrap_or((f - a.frame) as f32 / (b.frame - a.frame).max(1) as f32), &sc.tracks[ti].camera);
                        if o.timing { eprintln!("  moves between {} and {}: {d:.4} off the way, {way:.4} of the picture", a.frame, b.frame); }
                        much = d + 0.25 * way > if how_far.is_some() { 0.02 * o.move_mix } else { 0.5 * o.move_mix };
                        let much_as_before = d + 0.25 * way > if how_far.is_some() { 0.02 * o.move_mix } else { o.move_mix };
                        if !o.local_mix { much = much_as_before; }
                        d + 0.25 * way > if how_far.is_some() { 0.02 * o.move_mix } else if o.local_mix { 0.1 * o.move_mix } else { o.move_mix } // (beside a fading lamp `apart` names nothing, not even the places where the two ends differ: a fiftieth is enough there)
                    };
                    own_light = all_seen && much;
                    // of all that is seen only what a moving thing reaches differently here than at one of the two ends (its own rays, `cache_touch`); the rest is as right mixed
                    let mut reached: Option<Change> = None;
                    if all_seen && o.local_mix {
                        let hot_here = hot_key.borrow();
                        set_hot(second.as_ref().map_or(hot_here.as_ref(), |b| b.hot.as_ref()).filter(|h| (0..h.objs.len()).all(|k| !h.objs[k] || (gi[k].m == key_gi[k].m && gi[k].mesh == key_gi[k].mesh && descs[k].mask == key_descs[k].mask))));
                        if !fs.gl_cache.is_empty() { Gpu::write(&b_lights_cache.borrow(), &fs.gl_cache); }
                        let here = cache_stage(&state, &fs, &gi, &descs, &imats);
                        let cbi = gpu.buffer_from(&here.cgi);
                        let before = list.clone();
                        let lamp_alone_not = env_f("REEVEE_LAMP_BIT", 0.0) == 0.0; // (read once: asked at every point it took half a second a picture)
                        let want_need = (env_f("REEVEE_NEED", npass as f32) as usize).clamp(1, npass);
                        for &(end, st) in &[(ta, &sa), (tb2, &sb)] {
                            let fe = frame_set(&sc.tracks[end])?;
                            let (ge, de, me) = instances(st, &fe);
                            let there = cache_stage(st, &fe, &ge, &de, &me);
                            let (changed, same, reach, left) = differ_between((&there.cgi, &there.cdescs, st, &me, &fe), (&here.cgi, &here.cdescs, &state, &imats, &fs));
                            if changed.is_empty() { reached = None; continue; }
                            let (mut c, t) = touch_of((&there.cgi, &there.cdescs, st), (&here.cgi, &here.cdescs, &state), &here.cdescs, &cbi, &changed, &same, reach, &fs, (env_f("REEVEE_LEAST", 0.01), want_need as u8, &grown));
                            let all_bits = c.bits.clone();
                            if lamp_alone_not { c.bits[..].iter_mut().for_each(|b| if *b & 0b1011 == 0 { *b = 0 }) } // (the sun or a lamp alone: the picture traces those itself)
                            ms += t;
                            let nd = need.borrow();
                            let nd: &[u8] = &nd;
                            if o.timing { eprintln!("  reached from {}: {} things, {} points, {} of them seen, {t:.0} ms", sc.tracks[end].frame, changed.len(), par_pick(total, &|i| c.bits[i] != 0).len(), par_pick(total, &|i| c.bits[i] != 0 && nd[i] as usize >= want_need).len()); }
                            list.extend(par_pick(total, &|i| c.bits[i] != 0 && nd[i] as usize >= want_need));
                            // (review of b16: a point listed for another reason gets its lamps' shadows and strengths of this picture too, not the later anchor's)
                            c.bits = all_bits;
                            c.whole = bytemuck::cast_slice::<GLight, u8>(&fe.gl_cache) != bytemuck::cast_slice::<GLight, u8>(&fs.gl_cache);
                            reached = Some(c).filter(|_| left == 0 && lamps_stand(&fe.gl_cache, &fs.gl_cache)); // (the later anchor's: it is the loaded one, so pass 0 may keep what did not change since)
                        }
                        // (what is computed for another reason gets all of its light anew)
                        if let Some(c) = &mut reached { before.iter().for_each(|&i| c.bits[i as usize] = 31); grown.iter().for_each(|&k| c.bits[slot_of(k)].fill(31)); }
                        list.sort_unstable();
                        list.dedup();
                    } else if all_seen { list = (0..total as u32).collect(); }
                    if coarse != 0 {
                        let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
                        // (what no camera sees may stay a mix; but not close to a seen point, it would lend the later anchor's light)
                        let nd = need.borrow();
                        list.retain(|&i| if all_seen && !o.local_mix { nd[i as usize] as usize >= npass } else { pts[i as usize][0] & (PT_SEEN | PT_NEAR) != 0 && nd[i as usize] != 0 });
                    }
                    own_slots = grown.iter().map(|&k| slot_of(k)).collect();
                    let mut nf = list.len();
                    if nf > 0 || !grown.is_empty() {
                        let CacheStage { cgi, cdescs, .. } = cache_stage(&state, &fs, &gi, &descs, &imats);
                        let (ct, ctb, cgo) = make_tlas(&cdescs);
                        let cbi = gpu.buffer_from(&cgi);
                        let mut anchors_own: Vec<(usize, Vec<[u32; 4]>, Vec<u8>)> = Vec::new(); // the later anchor's points and needs in those slots
                        if !grown.is_empty() {
                            list.retain(|&i| !grown.iter().any(|&k| slot_of(k).contains(&(i as usize))));
                            let (wt, wtb, wgo) = make_tlas_of(&cdescs, true);
                            // (computed for this frame alone: the three of the shot's cameras that stand closest to it look)
                            let near_cam = if sc.tracks.len() > 1 { (ti * (mcams - 1) + (sc.tracks.len() - 1) / 2) / (sc.tracks.len() - 1) } else { 0 };
                            for &k in &grown {
                                let (q, mi) = (slot_of(k), gi[k].mesh as usize);
                                let want = if src[mi] == src[key_mesh[k]] { key_mesh[k] } else { mi };
                                anchors_own.push((q.start, Gpu::read::<[u32; 4]>(&b_pts, total)[q.clone()].to_vec(), need.borrow()[q.clone()].to_vec()));
                                let end = q.start + lay.block[want] as usize;
                                need.borrow_mut()[q.clone()].fill(npass as u8);
                                // (on the key stage's grid its points stand where they were placed there, as in an anchor's update: placed anew on the bent
                                // mesh, the tape's points in the corner lay in the dark again, a test shot)
                                if let Some(p) = key_pts.get(&k).filter(|_| want == key_mesh[k] && !key_hidden[k]) {
                                    Gpu::write_at(&b_pts, q.start, p);
                                    list.extend((0..lay.block[want] as usize).filter(|&i| p[i][0] != u32::MAX).map(|i| (q.start + i) as u32));
                                    continue;
                                }
                                Gpu::write_at(&b_pts, q.start, &obj_points(&lay, &pre, &src, &gm, k, want, !no_place, false));
                                ms += place(&wt, &cbi, &wtb, &wgo, q.start, end);
                                let st = Stage { tl: ct.clone(), tb: ctb.clone(), go: cgo.clone(), bi: cbi.clone(), bim: bim.clone(), mats: gpu.buffer_from(&fs.mats), par: gpu.buffer_from(&fs.params), cams: (near_cam.saturating_sub(1), (near_cam + 2).min(mcams), 1), near: true };
                                ms += look(&[st], q.start, end, false).0;
                                let pts: &[[u32; 4]] = Gpu::read(&b_pts, total);
                                list.extend((q.start..end).filter(|&i| pts[i][0] != u32::MAX).map(|i| i as u32));
                            }
                            nf = list.len();
                        }
                        let bs = gpu.buffer_from(&list);
                        let bk = backup_bufs(nf);
                        copy_points(&bs, nf, &bk, false);
                        Gpu::write(&b_mat_cache, &fs.mats_cache);
                        Gpu::write(&b_par_cache, &fs.params_cache);
                        if !fs.gl_cache.is_empty() {
                            Gpu::write(&b_lights_cache.borrow(), &fs.gl_cache);
                        }
                        // (what is computed for a few points alone: with the key stage's small bright surfaces, if they stand still)
                        let hot_here = hot_key.borrow();
                        set_hot(second.as_ref().map_or(hot_here.as_ref(), |b| b.hot.as_ref()).filter(|h| (0..h.objs.len()).all(|k| !h.objs[k] || (gi[k].m == key_gi[k].m && gi[k].mesh == key_gi[k].mesh && descs[k].mask == key_descs[k].mask))));
                        let some = |ps| run_passes(&ct, &cbi, &bim, &ctb, &cgo, Some((&bs, nf)), ps, fs.sun_irr, fs.sun_dir, fs.gl_cache.len() as u32, reached.as_ref(), false);
                        // (beside a glow the later bounces here still aim at what is bright at first, as only an anchor looks for what is bright by then; with --later-rays 2 a wall was 9 levels off)
                        whole_later_rays.set(second.as_ref().map_or(hot_here.as_ref(), |b| b.hot.as_ref()).is_some_and(|h| h.glows));
                        if how_far.is_some() && npass > 1 {
                            // Lamps or shining materials change on the way too, so the later anchor's light around these points is too weak or too strong: a wall that grew while the lamps
                            // faded out fell 13 levels short just behind each anchor. So what the light around them differs by, mix less anchor, is added to what their first bounce meets: light adds up, so that is what they lack (a negative number is right too)
                            some(0..1);
                            ms += crate::prof::sent_ms();
                            let (mix, end): (&[[u16; 4]], &[[u16; 4]]) = (Gpu::read(&mb.0, total), Gpu::read(&hb.1, total));
                            let b = gpu.buffer(total * 8);
                            par_copy(&b, &pbuf[0], total);
                            let own = { let mut v = vec![0u64; total.div_ceil(64)]; list.iter().for_each(|&i| v[i as usize / 64] |= 1 << (i % 64)); v };
                            let less = |t: usize| held_less.iter().find(|x| x.0 == t).map(|x| Gpu::read::<[u16; 4]>(&x.1, total));
                            if let (Some(a), Some(z)) = (less(ta), less(tb2)) {
                                // where all that is seen is computed this counts for much more: the light of the pass before the last (`held_less`), and what the lamps themselves throw there, which is kept apart
                                // and is the later anchor's too. Without the one a room under a fading glow was up to 4 levels too bright, without the other one under fading lamps 2.4 too dark. (Without --move-mix all stays as it was)
                                let own_at = nslots * total;
                                let (la, lz): (&[[u16; 4]], &[[u16; 4]]) = (Gpu::read(&ha.3, own_at + total), Gpu::read(&hb.3, own_at + total));
                                par_each(bytemuck::cast_slice_mut::<u8, [u16; 4]>(Gpu::bytes_mut(&b, total * 8)), &|i, x| if own[i / 64] >> (i % 64) & 1 == 0 && (a[i] != z[i] || la[own_at + i] != lz[own_at + i]) {
                                    let (v, a, z, la, lz) = (half_rgb(x), half_rgb(&a[i]), half_rgb(&z[i]), half_rgb(&la[own_at + i]), half_rgb(&lz[own_at + i]));
                                    (0..3).for_each(|c| { let y = v[c] + (1.0 - w) * (a[c] - z[c] + la[c] - lz[c]); x[c] = half_of(y.abs()) | if y < 0.0 { 0x8000 } else { 0 } });
                                });
                            } else {
                                par_each(bytemuck::cast_slice_mut::<u8, [u16; 4]>(Gpu::bytes_mut(&b, total * 8)), &|i, x| if mix[i] != end[i] && own[i / 64] >> (i % 64) & 1 == 0 {
                                    let (v, m, e) = (half_rgb(x), half_rgb(&mix[i]), half_rgb(&end[i]));
                                    (0..3).for_each(|c| { let y = v[c] + m[c] - e[c]; x[c] = half_of(y.abs()) | if y < 0.0 { 0x8000 } else { 0 } });
                                });
                            }
                            around.replace(Some(b));
                            some(1..npass);
                            ms += crate::prof::sent_ms();
                            around.replace(None);
                        } else {
                            some(0..npass);
                            ms += crate::prof::sent_ms();
                        }
                        whole_later_rays.set(false);
                        let one = |to: &Buf, from: &Buf, o: usize| {
                            let f: &[u64] = Gpu::read(from, o + total);
                            let t: &mut [u64] = bytemuck::cast_slice_mut(Gpu::bytes_mut(to, (o + total) * 8));
                            list.iter().for_each(|&i| t[o + i as usize] = f[o + i as usize]);
                        };
                        one(&mb.0, &pbuf[npass - 1], 0);
                        if group.is_some() {
                            let f: &[[u16; 4]] = Gpu::read(&b_slots, total * nsl);
                            let t: &mut [[u16; 4]] = bytemuck::cast_slice_mut(Gpu::bytes_mut(&mb.1, total * 8));
                            for i in list.iter().map(|&i| i as usize) {
                                let v = (0..nsl).fold([0f32; 3], |v, s| { let x = half_rgb(&f[s * total + i]); [v[0] + x[0], v[1] + x[1], v[2] + x[2]] });
                                t[i] = [half_of(v[0]), half_of(v[1]), half_of(v[2]), 0];
                            }
                        } else {
                            (0..nslots).for_each(|s| one(&mb.1, &b_slots, s * total));
                        }
                        if nslots == 0 {
                            one(&b_lamp, &b_eslot, 0);
                        } else if nlights > 0 {
                            // (the lamps' own sum, their slots times this frame's strengths, and which are blocked)
                            let e: &[[u16; 4]] = Gpu::read(&b_eslot, total * (nslots + 1));
                            let l: &mut [[u16; 4]] = bytemuck::cast_slice_mut(Gpu::bytes_mut(&b_lamp, total * 8));
                            for i in list.iter().map(|&i| i as usize) {
                                let own = &e[nslots * total + i];
                                let mut v = half_rgb(own);
                                (0..nslots).for_each(|s| { let x = half_rgb(&e[s * total + i]); (0..3).for_each(|c| v[c] += fs.coef[s][c] * x[c]) });
                                l[i] = [half_of(v[0]), half_of(v[1]), half_of(v[2]), own[3]];
                            }
                        }
                        copy_points(&bs, nf, &bk, true);
                        for (a, p, n) in anchors_own {
                            Gpu::write_at(&b_pts, a, &p);
                            need.borrow_mut()[a..a + n.len()].copy_from_slice(&n);
                        }
                    }
                    cache_ms_this += ms;
                    cache_note.push_str(&format!(" (mixed {:.3} of the way from f{} to f{}, {nf} points computed, {ms:.0} ms GPU, {:.0} ms in all)", w, sc.tracks[ta].frame, sc.tracks[tb2].frame, lt.elapsed().as_secs_f64() * 1e3));
                    prev_coef = None;
                }
                if !mixed && nlights > 0 {
                    let cmd = gpu.queue.commandBuffer().unwrap();
                    lamps_of(&cmd, &b_eslot, &b_eslot, 0.0, &fs.coef, [0, total as u32]);
                    crate::prof::send(&cmd, "compute");
                }
                let (c_base, c_slots) = if mixed { let m = mix_buf.as_ref().unwrap(); (m.0.clone(), m.1.clone()) } else { (pbuf[npass - 1].clone(), b_slots.clone()) };
                if nslots > 0 && prev_coef != Some(fs.coef) {
                    let fr = Frame { npoints: total as u32, nslots: if mixed { nhs } else { nsl } as u32, ..Default::default() };
                    let cmd = gpu.queue.commandBuffer().unwrap();
                    let bound = gpu::Bound {
                        tlas: &t,
                        blas: &[],
                        textures: &[],
                        buffers: vec![(12, &c_base), (18, &b_final), (24, &c_slots)],
                        bytes: vec![(13, bytemuck::bytes_of(&fr)), (25, bytemuck::cast_slice(&fs.coef))],
                        tex_slots: vec![],
                    };
                    gpu::encode(&cmd, &gpu.combine, &bound, MTLSize { width: total, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
                    crate::prof::send(&cmd, "compute");
                    cache_note.push_str(" (slots combined)");
                    prev_coef = Some(fs.coef);
                }
                flags |= F_CACHE;
                b_cache = Some(if nslots > 0 { b_final.clone() } else { c_base });
                if o.timing && !cache_note.is_empty() {
                    cache_ms_this += crate::prof::sent_ms();
                    cache_note.push_str(&format!(" [cache hash {:016x}]", hash_buf(b_cache.as_ref().unwrap(), total)));
                }
            } else {
                b_cache = Some(pbuf[0].clone());
            }
            tlas = Some(t);
            b_inst = Some(bi);
            b_imat = Some(bim);
            b_tbase = Some(tb);
            b_gobj = Some(go);
            prev_state = Some(state);
        }

        crate::prof::phase("camera and commands");
        // ---- per-sample camera, jitter, shutter time, sun point
        let cam = &tr.camera;
        let win = Window::of(cam, w, h);
        let (p0, q0) = (win.eye(), win.turn());
        let mirror = crate::geometry::mirrored(cam);
        let prev = tr.cam_prev.as_ref().map(cam_basis);
        let next = tr.cam_next.as_ref().map(cam_basis);
        let (ext_w, ext_h) = win.ext();
        // depth of field (Blender's names): aperture radius = focal length / f-number / 2
        let dof = cam.dof.as_ref().filter(|d| d.get("use_dof").or(d.get("use")).and_then(|x| x.as_bool()).unwrap_or(true));
        let (ap_r, focus) = match dof {
            Some(d) => {
                let fs = d.get("aperture_fstop").or(d.get("fstop")).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                let fd = d.get("focus_distance").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                if fs > 0.0 && fd > 0.0 { (cam.lens_mm * 1e-3 / (2.0 * fs), fd) } else { (0.0, 0.0) }
            }
            None => (0.0, 0.0),
        };
        let sd = Vec3::from_slice(&sun_dir[..3]);
        let st = if sd.z.abs() < 0.999 { Vec3::Z.cross(sd).normalize() } else { Vec3::X };
        let sb = sd.cross(st);
        let mut sps = Vec::with_capacity(ns);
        let mut sunt_order = [[0.0f32; 4]; 16];
        for s in 0..ns {
            let hx = (s as f32 + 0.5) / ns as f32;
            let hy = (radical_inverse(s as u32) + 0.5 / ns as f32) % 1.0;
            let (jx, jy) = (inv(hx), inv(hy));
            // shutter time in [-1, 1] (x shutter/2 frames)
            let tau = (p1[s] as f32 + 0.5) / ns as f32 * 2.0 - 1.0;
            let (cp, cq) = match (tau < 0.0, &prev, &next) {
                (true, Some((pp, pq)), _) => (p0.lerp(*pp, -tau), q0.slerp(*pq, -tau)),
                (false, _, Some((np, nq))) => (p0.lerp(*np, tau), q0.slerp(*nq, tau)),
                _ => (p0, q0),
            };
            let (cx, cy, cz) = (cq * Vec3::X, cq * Vec3::Y, cq * Vec3::Z);
            let fwd = -cz + cx * win.shift().0 + cy * win.shift().1;
            let (du, dv) = concentric((p2[s] as f32 + 0.5) / ns as f32, (radical_inverse(p2[s] as u32) + 0.5 / ns as f32 + 0.37) % 1.0);
            let sdir = (sd + (st * du + sb * dv) * sun_tan).normalize();
            // the penumbra test: 16 points round the sun's rim (measured against all 64 directions everywhere: 0.03 %
            // of pixels off by more than 4 levels; half of them inside the disc 0.05 %; 8 rays per pixel 0.2-0.8 %); the
            // estimate: 4 of 4 x ns points of an R2 sequence on the disc
            let at = |r: f32, a: f32| -> [f32; 4] { (sd + (st * (r * a.cos()) + sb * (r * a.sin())) * sun_tan).normalize().extend(0.0).into() };
            let sunt = at(0.97, std::f32::consts::TAU * ((s % 16) as f32 / 16.0 + 0.03));
            sunt_order[s % 16] = sunt;
            let sun4: [[f32; 4]; 4] = std::array::from_fn(|k| {
                // sample s takes points s, s + ns, ...: each quarter covers the disc too
                let i = (s + k * ns) as f64 + 0.5;
                let (u, v) = ((i * 0.754_877_666_246_692_7).fract() as f32, (i * 0.569_840_290_998_053_2).fract() as f32);
                let (x, y) = concentric(u, v);
                (sd + (st * x + sb * y) * sun_tan).normalize().extend(0.0).into()
            });
            let sun16: [[f32; 4]; 16] = std::array::from_fn(|k| {
                // sample s takes points s, s + ns, ...: each quarter covers the disc too
                let i = (s + (k % 4) * ns + (k / 4) * 4 * ns) as f64 + 0.5;
                let (u, v) = ((i * 0.754_877_666_246_692_7).fract() as f32, (i * 0.569_840_290_998_053_2).fract() as f32);
                let (x, y) = concentric(u, v);
                (sd + (st * x + sb * y) * sun_tan).normalize().extend(0.0).into()
            });
            // a point on area and sphere lights, and on the lens: own stratified sequences (fixed per sample index)
            let lu = ((p3[s] as f32 + 0.5) / ns as f32, (radical_inverse(p3[s] as u32) + 0.5 / ns as f32 + 0.21) % 1.0);
            let (ax, ay) = concentric((p5[s] as f32 + 0.5) / ns as f32, (radical_inverse(p1[s] as u32) + 0.5 / ns as f32 + 0.53) % 1.0);
            let lens = if ap_r > 0.0 { (cx * ax + cy * ay) * ap_r } else { Vec3::ZERO };
            sps.push(SampleP {
                cam_pos: [cp.x, cp.y, cp.z, 1.0],
                cam_fwd: [fwd.x, fwd.y, fwd.z, 0.0],
                cam_x: (cx * ext_w).extend(0.0).into(),
                cam_y: (cy * ext_h).extend(0.0).into(),
                jit: [jx, jy, (p3[s] as f32 + 0.5) / ns as f32, (p4[s] as f32 + 0.5) / ns as f32],
                sun: [sdir.x, sdir.y, sdir.z, radical_inverse(p5[s] as u32)],
                lsmp: [lu.0, lu.1, tau, 0.0], // (z: for near_quarters only)
                lens: [lens.x, lens.y, lens.z, if ap_r > 0.0 { focus } else { 0.0 }],
                cam_z: [-cz.x, -cz.y, -cz.z, 0.0],
                sunt,
                sun4,
                sun16,
            });
        }
        // the samples whose lamp points lie nearest the corners and the middle come first (the shader learns from them; the
        // sum does not depend on the order)
        if ns >= 8 && !debug("lamps-all") {
            for (q, c) in [[0.0f32, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5]].iter().enumerate() {
                let d = |p: &SampleP| (p.lsmp[0] - c[0]).powi(2) + (p.lsmp[1] - c[1]).powi(2);
                let b = (q..ns).min_by(|&x, &y| d(&sps[x]).total_cmp(&d(&sps[y]))).unwrap();
                sps.swap(q, b);
            }
        }
        let b_sps = gpu.buffer_from(&sps);
        let fr = Frame {
            width: w,
            height: h,
            nsamples: ns as u32,
            flags,
            sun_irr,
            sun_dir,
            ambient,
            haze,
            shaper,
            box_lo: [0.0; 4],
            box_hi: [0.0; 4],
            haze_dist,
            sky_strength: j.world.sky_strength,
            pixel_angle: ext_w / w as f32,
            lut_n,
            sun_tan,
            clip_start: cam.clip_start,
            spec_rough_trace: o.spec_trace,
            near_max: 0.25,
            ntex: tex_ids.len() as u32,
            npoints: stats.cache_points as u32,
            nrays: 0,
            pass: 0,
            nlights: if debug("nolamps") { 0 } else { nlights },
            nslots: nslots as u32,
            sample0: 0,
            pad3: (o.shade_tol * 16.0) as u32,
            acols: acols.len() as u32,
            tie_cells,
            tie_bits,
            pad6: 0,
            pad: [0; 3],
            lean,
            coarse: 0,
            last: 0,
            split: 0,
            hot: 0,
            rays: Default::default(),
        };
        let fr = Frame { nrays: if debug("shade-map") { 1 } else if debug("lamp-rays") { 2 } else if debug("lean-map") { 3 } else { 0 }, ..fr };
        // rasterized visibility (depth 0 of every sample), unless the lens needs rays
        let use_vis = vis_tex.is_some() && sps.iter().all(|p| p.lens[3] == 0.0);
        let mut fr = fr;
        for a in o.ablate.split(',') {
            match a {
                "sun" => fr.flags &= !F_SUN,
                "lamps" => fr.nlights = 0,
                "reflections" => fr.flags |= F_DBG_NOREFL,
                _ => {}
            }
        }
        fixed[0].check(fr.flags)?;
        let mut gms = 0.0;
        // every place the picture shows must have been given light points of its own. Asked with the picture's own camera, some 4,000 places a picture
        if use_cache && coarse != 0 && !debug("no-need") && check {
            let step = ((w as f32 * h as f32 / 4096.0).sqrt() as u32).max(1);
            let (nx, ny) = (w.div_ceil(step), h.div_ceil(step));
            let grid = [nx, step];
            let out = gpu.buffer((nx * ny) as usize * 16);
            let cmd = gpu.queue.commandBuffer().unwrap();
            let bound = gpu::Bound {
                tlas: tlas.as_ref().unwrap(),
                blas: &all_blas,
                textures: &[],
                buffers: vec![(1, &b_pos), (2, &b_nrm), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, b_inst.as_ref().unwrap()), (11, &b_ctri), (12, &b_sps), (18, &out), (20, b_tbase.as_ref().unwrap()), (21, b_gobj.as_ref().unwrap())],
                bytes: vec![(13, bytemuck::bytes_of(&fr)), (14, bytemuck::bytes_of(&grid))],
                tex_slots: vec![],
            };
            gpu::encode(&cmd, &gpu.unlit, &bound, MTLSize { width: nx as usize, height: ny as usize, depth: 1 }, MTLSize { width: 8, height: 8, depth: 1 });
            crate::prof::run(&cmd, "compute");
            let nd = need.borrow();
            let (mut asked, mut bad) = (0usize, 0usize);
            for q in Gpu::read::<[u32; 4]>(&out, (nx * ny) as usize).iter().filter(|q| q[0] != u32::MAX && !own_slots.iter().any(|r| r.contains(&(q[0] as usize)))) {
                asked += 1;
                bad += ((0..3).map(|c| if nd.get(q[c] as usize).is_some_and(|&n| (n as usize) < npass) { q[3] >> (10 * c) & 1023 } else { 0 }).sum::<u32>() > 500) as usize;
            }
            lit_asked += asked;
            unlit += bad;
            let share = bad as f32 / asked.max(1) as f32;
            if too_dark(bad, asked) {
                // (at once, at the first such picture: a wrong window is not to be found out after the whole shot)
                if unlit_worst.0 == 0.0 { eprintln!("WARNING: frame {f}: {bad} of the {asked} places looked at have no light points of their own and are too dark or wrong. The light store does not know what the camera sees there (src/geometry.rs, `Window`). --cache-full computes it all, slowly."); }
                if share > unlit_worst.0 { unlit_worst = (share, f); }
            }
        }
        let b_out8 = out_pool.take(&gpu);
        let cmd = gpu.queue.commandBuffer().unwrap();
        if use_vis {
            fr.flags |= F_VIS;
            let (vt, dt) = vis_tex.as_ref().unwrap();
            let spb: Vec<&[u8]> = sps.iter().map(bytemuck::bytes_of).collect();
            // An object is not drawn for the samples in whose picture its box lies wholly outside one side (as `vis_vs` projects; a hair of room for the roundings)
            if ns <= 32 {
                let sides: Vec<[glam::Vec4; 5]> = sps.iter().map(|p| {
                    let v = |a: &[f32; 4]| Vec3::from_slice(&a[..3]);
                    let (eye, x, y, z, f) = (v(&p.cam_pos), v(&p.cam_x), v(&p.cam_y), v(&p.cam_z), v(&p.cam_fwd));
                    let (ew, eh) = (x.length(), y.length());
                    let (cx, cy) = (x / ew, y / eh);
                    // what a place's x, y and w in the raster are, each a plane: normal and distance
                    let px = (cx - z * f.dot(cx)) * (2.0 / ew) - z * (2.0 * p.jit[0] / w as f32);
                    let py = (cy - z * f.dot(cy)) * (2.0 / eh) + z * (2.0 * p.jit[1] / h as f32);
                    [z + px, z - px, z + py, z - py, z].map(|n| n.extend(-n.dot(eye) - if n == z { cam.clip_start } else { 0.0 }))
                }).collect();
                let look = |i: usize, d: &mut gpu::Draw| {
                    let q = &vis_boxes[i];
                    d.5 = sides.iter().enumerate().fold(0, |m, (s, sides)| {
                        let out = sides.iter().any(|n| q.iter().all(|c| n.dot(c.extend(1.0)) < -1e-3 - 1e-4 * c.distance(Vec3::from_slice(&sps[s].cam_pos[..3]))));
                        m | (!out as u32) << s
                    });
                };
                if vis_draws.len() < 1000 { vis_draws.iter_mut().enumerate().for_each(|(i, d)| look(i, d)) } else { par_each(&mut vis_draws, &look) }
            }
            gpu::encode_vis(&gpu, &cmd, vt, dt, &b_idx, &vis_draws, &[(1, &b_pos), (7, b_inst.as_ref().unwrap())], &[(3, &b_uv), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, b_inst.as_ref().unwrap()), (8, b_imat.as_ref().unwrap()), (9, &b_mat), (10, &b_tex)], &texs, bytemuck::bytes_of(&fr), &spb);
            if o.timing {
                crate::prof::run(&cmd, "compute");
                let v = gpu::gpu_ms(&cmd);
                vis_ms.push(v);
                gms += v;
            }
        }
        // (the timed raster's commands are sent off: all that follows, --tween's first of all, needs new ones)
        let cmd = if use_vis && o.timing { gpu.queue.commandBuffer().unwrap() } else { cmd };
        // This frame from the two finished ones beside it, and the mask of what must be drawn all the same
        let mut tween_note = String::new();
        let mut tween_odd = false;
        let mut seen = (o.tween > 1 && use_vis).then(|| {
            let s = seen_pool.take(&gpu);
            let two = later && quick_ok && ns == 16 && nlights <= 31 && env_f("REEVEE_TW_TWO", 1.0) > 0.0;
            let mut ask = env_f("REEVEE_TW_ASK", 3.0) as u32; // (1: mirror images, 2: shadows and lamps, << 8: how many boxes)
            let mut bx: Vec<[f32; 4]> = if ask & 2 != 0 { restless(&sc, &reach_of(f), &state_of) } else { vec![] };
            // (behind them the boxes of what moves from the one neighbour to the other: nearer, for what a rough mirror shows)
            let close = match between.get(&f) { Some(&(fa, fb)) if ask & 1 != 0 => restless(&sc, &frames.iter().copied().filter(|x| (fa..=fb).contains(x)).collect::<Vec<_>>(), &state_of), _ => vec![] };
            // (a test: REEVEE_TW_OFF leaves a rule out, to see what it costs: 8 rough or curved mirrors of what moves, 16 curved mirrors, 32 shadows in mirrors, 64 half clear things, 128 strong mirror images)
            ask = ask & 3 | env_f("REEVEE_TW_OFF", 0.0) as u32 & 0xf8 | (two as u32) << 2 | (bx.len() as u32 / 2) << 8 | (close.len() as u32 / 2) << 16;
            bx.extend(close);
            let mut od = [0u32; 130]; // (from 66 on a bit for each object: it moves somewhere in the shot)
            inst_objs.iter().enumerate().filter(|&(k, &oi)| k < 2048 && dynamic[oi]).for_each(|(k, _)| od[66 + k / 32] |= 1 << (k % 32));
            if let Some(&(fa, fb)) = between.get(&f) {
                let (odd, state) = (uneven(&sc, fa, f, fb), state_of(tr));
                let (sa, sb) = (state_of(sc.tracks.iter().find(|t| t.frame == fa).unwrap()), state_of(sc.tracks.iter().find(|t| t.frame == fb).unwrap()));
                // (another mesh a frame, yet every point where it was: plaster that is written anew each frame)
                let stands = |a: usize, b: usize| {
                    let (a, b) = (&gm[a], &gm[b]);
                    let all: &[f32] = Gpu::read(&b_pos, 3 * (a.vtx_off + a.vtx_count).max(b.vtx_off + b.vtx_count) as usize);
                    let of = |g: &GMesh| &all[3 * g.vtx_off as usize..3 * (g.vtx_off + g.vtx_count) as usize];
                    a.vtx_count == b.vtx_count && a.tri_count == b.tri_count && of(a).iter().zip(of(b)).all(|(x, y)| (x - y).abs() < 1e-3)
                };
                for (k, &oi) in inst_objs.iter().enumerate() {
                    let n = &state[oi];
                    if n.mesh.is_some() && [&sa[oi], &sb[oi]].iter().any(|s| s.matrix != n.matrix || s.mesh.is_some_and(|m| m != n.mesh.unwrap() && !stands(m, n.mesh.unwrap()))) {
                        od[33] += 1;
                        if od[33] <= 32 { od[33 + od[33] as usize] = k as u32 }
                    }
                }
                for (k, &oi) in inst_objs.iter().enumerate() {
                    if state[oi].mats.iter().flatten().any(|m| odd.contains(m)) || turned(&sa[oi].matrix, &state[oi].matrix) || turned(&sb[oi].matrix, &state[oi].matrix) {
                        od[0] += 1;
                        if od[0] <= 32 { od[od[0] as usize] = k as u32 }
                    }
                }
            }
            tween_odd = od[0] + od[33] > 0;
            bx.resize(bx.len().max(2), [0.0; 4]);
            let b = gpu::Bound {
                tlas: tlas.as_ref().unwrap(),
                blas: &all_blas,
                textures: &texs,
                buffers: vec![(1, &b_pos), (2, &b_nrm), (3, &b_uv), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, b_inst.as_ref().unwrap()), (8, b_imat.as_ref().unwrap()), (9, &b_mat), (10, &b_tex), (11, &b_ctri), (12, b_cache.as_ref().unwrap()), (16, &s), (17, b_mir.get_or_insert_with(|| gpu.private_buffer((w * h) as usize * 16))), (27, b_mirs.get_or_insert_with(|| gpu.private_buffer((w * h) as usize * 8))), (20, b_tbase.as_ref().unwrap()), (21, b_gobj.as_ref().unwrap()), (22, &b_lights), (28, &b_dfg), (23, &b_adat), (25, &b_atab), (30, &b_par), (26, &b_lamp), (14, &b_sps)],
                bytes: vec![(13, bytemuck::bytes_of(&fr)), (18, bytemuck::bytes_of(&ask)), (19, bytemuck::cast_slice(&bx)), (24, bytemuck::cast_slice(&od))],
                tex_slots: vec![(0, &sky_tex), (1, &skyl_tex), (2, &lut_tex), (3, &vis_tex.as_ref().unwrap().0)],
            };
            gpu::encode(&cmd, &gpu.tween[4], &b, MTLSize { width: w as usize, height: h as usize, depth: 1 }, MTLSize { width: 8, height: 8, depth: 1 });
            s
        });
        let keep = (o.tween > 1 && use_vis).then(|| keep_pool.take(&gpu));
        let two = later && quick_ok && ns == 16 && nlights <= 31 && env_f("REEVEE_TW_TWO", 1.0) > 0.0;
        if keep.is_some() && two { fr.pad6 = 2; fr.flags |= F_EXR; }
        let mut tween_count = None;
        let mut tween_again: Option<Box<dyn Fn(&gpu::Cmd) + '_>> = None;
        let any_odd = tween_odd;
        // why this frame, one between two others, is drawn in full all the same
        let not = between.get(&f).and_then(|&(fa, fb)| {
            let (ea, eb) = ends[&f];
            if !use_vis || [fa, fb, ea, eb].iter().any(|x| finished.get(x).is_none_or(|p| p.1.is_none())) {
                Some("depth of field")
            } else if own_light {
                // (--tween compares the two neighbours, and these agree where a shadow passed between them: 12 levels off)
                Some("big things that move, their light computed for each picture (--move-mix)")
            } else if nlights > 31 {
                Some("more than 31 lamps")
            } else if !steady(&sc, fa, f, fb) {
                Some("lamps that change unevenly")
            } else if uneven(&sc, fa, f, fb).iter().any(|m| shines.contains(m)) {
                Some("shining materials that change unevenly")
            } else {
                None
            }
        });
        if let Some(why) = not { *whole.entry(why).or_default() += 1 }
        if let Some(&(fa, fb)) = between.get(&f).filter(|_| not.is_none() && quick_ok && ns == 16 && lean & 32 != 0) {
            let n = (w * h) as usize;
            let (ab, mk) = b_tween.get_or_insert_with(|| (gpu.private_buffer(n * 48), gpu.private_buffer(n * 4)));
            let (qs, _) = (&b_quick.get_or_insert_with(|| (gpu.private_buffer(n * 96), gpu.private_buffer(n * 16), gpu.private_buffer(n * 4), gpu.private_buffer(n * 32), gpu.buffer(64), gpu.private_buffer(n * 16))).1, ());
            let track = |f: i32| sc.tracks.iter().find(|t| t.frame == f).unwrap();
            let camera = |c: &crate::scene::CameraDesc| Window::of(c, w, h).tween_cam();
            let (ea, eb) = ends[&f];
            let own = (ea, eb) != (fa, fb);
            let cams = [camera(cam), camera(&track(fa).camera), camera(&track(fb).camera), camera(&track(ea).camera), camera(&track(eb).camera)];
            // where every object stands in frame f; `mesh` the mesh it has there; bit 31: it looks otherwise there (another material, one that changes unevenly), nothing is taken from it
            let odd = uneven(&sc, fa, f, fb);
            if std::env::var("REEVEE_TW_SAY").is_ok() { let (a, n) = (state_of(track(fa)), state_of(track(f))); for (k, &oi) in inst_objs.iter().enumerate() { let (s, m) = (a[oi].mesh.or(n[oi].mesh).unwrap_or(0), b_inst.as_ref().map(|b| Gpu::read::<GInst>(b, k + 1)[k].mesh).unwrap_or(0)); if s as u32 != m || a[oi].mats != n[oi].mats { eprintln!("say {f} inst {k} {} mesh {s} / {m} state {:?} mats {:?} {:?}", j.objects[oi].name, n[oi].mesh, a[oi].mats, n[oi].mats) } } }
            let now = state_of(track(f));
            let moved = |f: i32| {
                let st = state_of(track(f));
                let g: Vec<GInst> = inst_objs.iter().map(|&oi| {
                    let (s, n) = (&st[oi], &now[oi]);
                    let other = turned(&s.matrix, &n.matrix) || s.mats != n.mats || n.mats.iter().flatten().any(|m| odd.contains(m));
                    GInst { m: [row(&s.matrix, 0), row(&s.matrix, 1), row(&s.matrix, 2)], mesh: s.mesh.or(n.mesh).unwrap_or(0) as u32 | if other { 0x8000_0000 } else { 0 }, ..Default::default() }
                }).collect();
                gpu.buffer_from(&g)
            };
            let (ia, ib) = (moved(fa), moved(fb));
            let (ie0, ie1) = if own { (moved(ea), moved(eb)) } else { (ia.clone(), ib.clone()) };
            let te: [f32; 4] = [(f - ea) as f32 / (eb - ea) as f32, f32::from_bits((own && env_f("REEVEE_TW_ENDS", 6.0) > 0.0) as u32), f32::from_bits(two as u32 | (any_odd as u32) << 1 | ((fa == ea || env_f("REEVEE_TW_RIM", 1.0) == 0.0) as u32) << 2 | ((fb == eb || env_f("REEVEE_TW_RIM", 1.0) == 0.0) as u32) << 3 | (o.exr as u32) << 4), env_f("REEVEE_TW_PANE2", 0.7)];
            let tp: [f32; 12] = [(f - fa) as f32 / (fb - fa) as f32, env_f("REEVEE_TW_HI", 20.0), env_f("REEVEE_TW_LO", 4.0), env_f("REEVEE_TW_SPREAD", 0.6), env_f("REEVEE_TW_LO2", 6.0), (env_f("REEVEE_TW_ONLY", 0.0) - 1.0).max(0.0), env_f("REEVEE_TW_SHARP", 0.2), env_f("REEVEE_TW_PANE", 0.3), env_f("REEVEE_TW_ENDS", 6.0).max(1e-3), env_f("REEVEE_TW_SHARP1", 0.4), env_f("REEVEE_TW_SAME", 4.0), env_f("REEVEE_TW_BOUND", 0.0)];
            let count = gpu.buffer(80);
            let places = b_places.get_or_insert_with(|| gpu.private_buffer(if o.exr { n * 16 } else { 16 }));
            // What these passes write, the drawing reads and writes over (`qs`: which pixels to draw): a picture drawn again needs them again. Up to an earlier build it went on with what was left
            let encode = {
                let (gpu, tlas, vis, inst, mir, seen, keep, finished) = (&gpu, tlas.as_ref().unwrap(), &vis_tex.as_ref().unwrap().0, b_inst.as_ref().unwrap(), b_mir.as_ref().unwrap(), seen.as_ref().unwrap(), keep.as_ref().unwrap(), &finished);
                let (lut_tex, b_pos, b_idx, b_gm, b_sps, b_out8, b_outf) = (&lut_tex, &b_pos, &b_idx, &b_gm, &b_sps, &b_out8, &b_outf);
                let (ab, mk, qs, places, count) = (ab.clone(), mk.clone(), qs.clone(), places.clone(), count.clone());
                move |cmd: &gpu::Cmd| {
                        Gpu::write(&count, &[0u32; 20]);
                        let b = |buffers| gpu::Bound { tlas, blas: &[], textures: &[], buffers, bytes: vec![(13, bytemuck::bytes_of(&fr)), (9, bytemuck::bytes_of(&cams)), (10, bytemuck::bytes_of(&tp)), (24, bytemuck::bytes_of(&te))], tex_slots: vec![(2, lut_tex), (3, vis)] };
                        let (gr, tg) = (MTLSize { width: w as usize, height: h as usize, depth: 1 }, MTLSize { width: 8, height: 8, depth: 1 });
                        gpu::encode_plain(cmd, &gpu.tween[0], &b(vec![(1, b_pos), (4, b_idx), (6, b_gm), (7, inst), (2, &ia), (3, &ib), (5, &finished[&fa].0), (8, &finished[&fb].0), (11, seen), (12, finished[&fa].1.as_ref().unwrap()), (15, finished[&fb].1.as_ref().unwrap()), (14, b_sps), (16, &ab), (17, mir), (18, &ie0), (19, &ie1), (20, &finished[&ea].0), (21, &finished[&eb].0), (22, finished[&ea].1.as_ref().unwrap()), (23, finished[&eb].1.as_ref().unwrap()), (25, finished[&fa].2.as_ref().unwrap()), (26, finished[&fb].2.as_ref().unwrap()), (27, finished[&ea].2.as_ref().unwrap()), (28, finished[&eb].2.as_ref().unwrap()), (29, keep), (30, &places)]), gr, tg);
                        gpu::encode_plain(cmd, &gpu.tween[1], &b(vec![(15, b_out8), (16, &ab), (17, &mk), (18, b_outf), (11, &count), (12, seen)]), gr, tg);
                        if let (Some(la), Some(lb)) = (&finished[&fa].3, &finished[&fb].3) {
                            gpu::encode_plain(cmd, &gpu.tween[6], &b(vec![(16, &places), (17, &mk), (18, b_outf), (19, la), (20, lb)]), gr, tg);
                        }
                        gpu::encode_plain(cmd, &gpu.tween[2], &b(vec![(17, &mk), (16, &ab)]), gr, tg);
                        gpu::encode_plain(cmd, &gpu.tween[3], &b(vec![(16, &ab), (18, &qs), (11, &count), (12, seen)]), gr, tg);
                }
            };
            encode(&cmd);
            tween_again = Some(Box::new(encode));
            fr.pad6 = 1;
            tween_count = Some(count);
        }
        let vt_dummy;
        let vt_ref = match &vis_tex {
            Some((vt, _)) => vt,
            None => {
                vt_dummy = gpu.texture2d(1, 1, Some(&[0, 0, 0, 0]), None, false, false);
                &vt_dummy
            }
        };
        let bound = gpu::Bound {
            tlas: tlas.as_ref().unwrap(),
            blas: &all_blas,
            textures: &texs,
            buffers: vec![(1, &b_pos), (2, &b_nrm), (3, &b_uv), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, b_inst.as_ref().unwrap()), (8, b_imat.as_ref().unwrap()), (9, &b_mat), (10, &b_tex), (11, &b_ctri), (12, b_cache.as_ref().unwrap()), (15, &b_out8), (16, &b_outf), (20, b_tbase.as_ref().unwrap()), (21, b_gobj.as_ref().unwrap()), (22, &b_lights), (28, &b_dfg), (23, &b_adat), (25, &b_atab), (30, &b_par), (24, &b_accum), (26, &b_lamp), (14, &b_sps)],
            bytes: vec![(13, bytemuck::bytes_of(&fr))],
            tex_slots: vec![(0, &sky_tex), (1, &skyl_tex), (2, &lut_tex), (3, vt_ref)],
        };
        let (grid, tg) = (MTLSize { width: w as usize, height: h as usize, depth: 1 }, MTLSize { width: 8, height: 8, depth: 1 });
        // Shade four samples, look round, and the full path only where they differ (shaders, quick_shade)
        let quick = quick_ok && use_vis && ns == 16 && nlights <= 31;
        // (--tween: what lies behind a pane and what it mirrors, for the pictures between: at the end of the picture's commands)
        let keep_layers = |cmd: &gpu::Cmd| {
            let Some(k) = keep.as_ref().filter(|_| two) else { return };
            let all = tween_count.is_none() as u32;
            let mk = b_tween.as_ref().map_or(k as &Buf, |b: &(Buf, Buf)| &b.1);
            let b = gpu::Bound { tlas: tlas.as_ref().unwrap(), blas: &[], textures: &[], buffers: vec![(16, &b_outf), (17, mk), (27, b_mirs.as_ref().unwrap()), (29, k)], bytes: vec![(13, bytemuck::bytes_of(&fr)), (18, bytemuck::bytes_of(&all))], tex_slots: vec![] };
            gpu::encode_plain(cmd, &gpu.tween[5], &b, grid, tg);
        };
        let mut quick_note = String::new();
        let mut cmd = Some(cmd);
        let quick = if tween_count.is_some() && env_f("REEVEE_TW_ONLY", 0.0) > 0.0 { crate::prof::run(cmd.as_ref().unwrap(), "compute"); gms += gpu::gpu_ms(cmd.as_ref().unwrap()); cmd = None; false } else { quick };
        while quick {
            let (qp, qs, qi, ql, args, qv) = b_quick.get_or_insert_with(|| {
                let n = (w * h) as usize;
                (gpu.private_buffer(n * 96), gpu.private_buffer(n * 16), gpu.private_buffer(n * 4), gpu.private_buffer(n * 40), gpu.buffer(80), gpu.private_buffer(n * 16))
            });
            Gpu::write(args, &[0u32, 1, 1, 0].repeat(5));
            let qb = gpu.buffer_from(&[quick_samples(&sps, sunt_order)]);
            let with = |more: &[(usize, &'_ Buf)]| {
                let mut b = bound.buffers.clone();
                b.retain(|x| !more.iter().any(|m| m.0 == x.0));
                b.extend(more.iter().map(|m| (m.0, unsafe { std::mem::transmute::<&Buf, &Buf>(m.1) })));
                b
            };
            let bd = |buffers| gpu::Bound { tlas: bound.tlas, blas: bound.blas, textures: bound.textures, buffers, bytes: bound.bytes.clone(), tex_slots: bound.tex_slots.clone() };
            let mut cmds = vec![cmd.take().unwrap_or_else(|| gpu.queue.commandBuffer().unwrap())];
            let split = |cmds: &mut Vec<_>| {
                if o.timing || crate::prof::counting() {
                    let c: &gpu::Cmd = cmds.last().unwrap();
                    if crate::prof::on() { crate::prof::run(c, "compute") } else { c.commit() }
                    cmds.push(gpu.queue.commandBuffer().unwrap());
                }
            };
            let mut pre_ms = 0.0;
            if lean & 32 != 0 {
                // One ray a lamp and pixel (shaders, lean_pre); its answers lie where the lamps' bits come later
                gpu::encode(cmds.last().unwrap(), &gpu.lean[6], &bd(with(&[(17, qv), (18, qs)])), MTLSize { width: grid.width.div_ceil(2), ..grid }, tg);
                split(&mut cmds);
            }
            let (lp, la, le, lr) = b_lean.get_or_insert_with(|| {
                let n = (w * h) as usize; // (room for all of them, 208 bytes each)
                (gpu.private_buffer(n * 16), gpu.buffer(32), gpu.private_buffer(n * 64), gpu.private_buffer(n * 128))
            });
            let (ln, ld, room) = b_later.get_or_insert_with(|| {
                // (enough for all but the shots full of glass. 600 bytes a pixel, before 440: in a finished film 79 pictures had to be drawn again, 37 of 87 shots had one)
                let n = w * h;
                later_room(&gpu, if later { [n * 13 / 4, n * 17 / 10, n * 7, n * 5, n * 17 / 10] } else { [0; 5] })
            });
            let bytes: usize = room.iter().zip(LATER_BYTES).map(|(&n, b)| n as usize * b).sum();
            let lamp_rays = bytes.saturating_sub((w * h) as usize * 32) / 16; // (the same memory: LPix, LPixRay)
            Gpu::write(ln, &[room.as_slice(), &[lamp_rays as u32, 0, 0], &[0u32, 1, 1, 0].repeat(17)].concat());
            // the mirror images and the shadow rays that a round of `lean_shade` (0, 1) or `layers_shade` (2) has left
            let rest = |cmds: &mut Vec<_>, round: usize| {
                for (k, at) in [(1, 32 + round * 64), (9, 256 + round * 16), (2, 48 + round * 64), (3, 80 + round * 64)] { // (late_mirror, mirror_sun, late_ask, late_trace: where the numbers of their lists stand)
                    let mut b = bd(with(&[(15, &*ln), (16, &*ld)]));
                    b.buffers.retain(|x| x.0 != 17);
                    b.bytes.push((17, bytemuck::bytes_of(&ROUNDS[round])));
                    if k == 2 {
                        gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.late[k], &b, ln, at);
                    } else {
                        gpu::encode_indirect(cmds.last().unwrap(), &gpu.late[k], &b, ln, at);
                    }
                    split(cmds);
                }
            };
            let bd_round = |more: &[(usize, &Buf)], round: usize| {
                let mut b = bd(with(more));
                b.buffers.retain(|x| x.0 != 17);
                b.bytes.push((17, bytemuck::bytes_of(&ROUNDS[round])));
                b
            };
            let first = cmds.len() - 1;
            let mut b0 = vec![(17, &*qp), (18, &*qs), (19, &*qi), (27, &*args), (24, &*ql), (29, &qb)];
            if lean & 32 != 0 {
                b0.push((16, &*qv));
            }
            gpu::encode(cmds.last().unwrap(), &gpu.quick[0], &bd(with(&b0)), grid, tg);
            split(&mut cmds);
            if later {
                gpu::encode_indirect(cmds.last().unwrap(), &gpu.late[0], &bd_round(&[(15, ln), (16, ld), (18, lr), (19, ql), (27, args), (29, &qb)], 2), args, 48);
                split(&mut cmds);
                rest(&mut cmds, 2);
                gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.late[4], &bd_round(&[(15, ln), (16, ld), (18, lr), (19, ql), (27, args), (20, qp), (21, qs), (22, b_mirs.as_ref().unwrap_or(&b_lights))], 2), args, 48);
            } else {
                gpu::encode_indirect(cmds.last().unwrap(), &gpu.quick[5], &bd(with(&[(17, qp), (18, qs), (19, ql), (27, args), (29, &qb)])), args, 48);
            }
            split(&mut cmds);
            // what rough mirrors show, over the pixels round each (`lr` is free until `lean_shade`)
            if rough_mirrors {
                gpu::encode_plain(cmds.last().unwrap(), &gpu.quick[8], &bd(with(&[(17, qp), (18, qs), (20, lr)])), grid, tg);
                split(&mut cmds);
            }
            gpu::encode_plain(cmds.last().unwrap(), &gpu.quick[1], &bd(with(&[(17, qp), (18, qs), (19, qi), (27, args), (24, ql), (29, qv), (20, lr)])), grid, tg);
            if !debug("shade-map") {
                // rough mirrors whose own and whose neighbours' rays do not settle what they show
                if rough_mirrors {
                    split(&mut cmds);
                    gpu::encode_indirect(cmds.last().unwrap(), &gpu.quick[7], &bd(with(&[(17, qp), (18, qs), (19, ql), (27, args), (29, &qb)])), args, 64);
                }
                for (k, l) in [(4usize, 2usize), (6, 1), (3, 1), (2, 0)] {
                    split(&mut cmds);
                    if l == 0 && lean & 2 != 0 {
                        // The surfaces of these pixels, not their samples (shaders, lean_plan)
                        Gpu::write(la, &[0u32, 1, 1, 0, 0, 1, 1, 0]);
                        let tol = gpu.buffer_from(&[o.lean_tol]);
                        let look: &[(usize, &Buf)] = &[(17, qp), (18, qs), (19, ql), (27, args), (20, lp), (24, la), (29, le), (21, lr), (22, &qb), (23, &tol), (8, qi), (28, b_mirs.as_ref().unwrap_or(&b_lights))];
                        let shade: &[(usize, &Buf)] = &[(17, qi), (18, qs), (19, ql), (24, la), (29, le), (27, lr), (15, ln), (16, ld)];
                        gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.lean[0], &bd(with(&[(18, qs), (19, ql), (27, args), (17, lp), (24, la), (29, le), (15, qp), (0, &qb)])), args, 0);
                        split(&mut cmds);
                        gpu::encode_indirect(cmds.last().unwrap(), &gpu.lean[1], &bd(with(shade)), la, 0);
                        split(&mut cmds);
                        if later {
                            rest(&mut cmds, 0);
                            gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.late[5], &bd_round(&[(15, ln), (16, ld), (24, la), (29, le), (27, lr)], 0), la, 0);
                            split(&mut cmds);
                        }
                        gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.lean[2], &bd(with(look)), args, 0);
                        split(&mut cmds);
                        gpu::encode_indirect(cmds.last().unwrap(), &gpu.lean[3], &bd(with(shade)), la, 16);
                        split(&mut cmds);
                        if later {
                            rest(&mut cmds, 1);
                            gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.late[5], &bd_round(&[(15, ln), (16, ld), (24, la), (29, le), (27, lr)], 1), la, 16);
                            split(&mut cmds);
                        }
                        gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.lean[4], &bd(with(look)), args, 0);
                        split(&mut cmds);
                    }
                    let mut from: (&Buf, &Buf) = (&*ql, &*args);
                    if k == 3 && lean & 8 != 0 && !later {
                        // First those whose rays all stand in the pixels round them (lean_lamps); the others in a list of their own
                        let (q2, a2) = b_lamps2.get_or_insert_with(|| (gpu.private_buffer((w * h) as usize * 16), gpu.buffer(64)));
                        Gpu::write(a2, &[0u32, 1, 1, 0].repeat(3));
                        gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.lean[5], &bd(with(&[(17, qp), (18, qs), (19, ql), (24, qv), (27, args), (20, q2), (21, a2)])), args, 16);
                        split(&mut cmds);
                        from = (&*q2, &*a2);
                    }
                    let shared = if l == 1 { (24, &*qv) } else { (24, &b_accum) };
                    if k == 3 && later {
                        // (shaders, lamps_ask) What the pixels round it know, else the missing rays from a list; a pixel that must be shaded again goes on to `quick_lamps`
                        let (q2, a2) = b_lamps2.get_or_insert_with(|| (gpu.private_buffer((w * h) as usize * 16), gpu.buffer(64)));
                        Gpu::write(a2, &[0u32, 1, 1, 0].repeat(3));
                        let ask: &[(usize, &Buf)] = &[(17, qp), (18, qs), (19, ql), (20, ln), (21, ld), (24, qv), (27, args), (28, q2), (29, a2)];
                        gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.late[6], &bd(with(ask)), args, 16);
                        for round in 0..2 {
                            split(&mut cmds);
                            gpu::encode_indirect(cmds.last().unwrap(), &gpu.late[7], &bd_round(&[(15, ln), (16, ld)], round), ln, 224 + round * 16);
                            split(&mut cmds);
                            let mut b = bd(with(&[(17, qp), (20, ln), (21, ld), (29, a2)]));
                            b.buffers.retain(|x| x.0 != 18);
                            b.bytes.push((18, bytemuck::bytes_of(&ROUNDS[round])));
                            gpu::encode_indirect_plain(cmds.last().unwrap(), &gpu.late[8], &b, a2, 32);
                        }
                        split(&mut cmds);
                        from = (&*q2, &*a2);
                    }
                    gpu::encode_indirect(cmds.last().unwrap(), &gpu.quick[k], &bd(with(&[shared, (17, if l == 0 { &*qi } else { &*qp }), (18, qs), (19, from.0), (27, from.1), (29, &qb)])), from.1, l * 16);
                }
            }
            keep_layers(cmds.last().unwrap());
            crate::prof::run(cmds.last().unwrap(), "compute");
            cache_ms_this += crate::prof::sent_ms();
            let ms: Vec<f64> = cmds.iter().map(|c| gpu::gpu_ms(c)).collect();
            gms += ms.iter().sum::<f64>();
            // more left for later than there was room for: again with more room
            if let Some((ln, _, room)) = b_later.as_ref().filter(|_| later) {
                let c: &[u32] = Gpu::read(ln, 76);
                let la: &[u32] = Gpu::read(la, 8);
                let layers = Gpu::read::<u32>(args, 16)[15];
                let most = |l: usize| (0..3).map(|r| c[8 + 16 * r + 4 * l + 3]).max().unwrap();
                let lamp_used = c[59] + c[63];
                let lamp_rays = lamp_used.saturating_sub(c[5]); // (more of them than fit)
                let suns = (0..3).map(|r| c[64 + 4 * r + 3]).max().unwrap();
                let mut need = [most(0).max(suns), most(1), most(2), if lamp_rays > 0 { room[3] + lamp_rays } else { most(3) }, la[3].max(la[7]).max(2 * layers)];
                if crate::book::level() > 0 {
                    eprintln!("later {f}: bytes a pixel needed {:.0}, room {:.0}; per list {:?}", (need.iter().zip(LATER_BYTES).map(|(&n, b)| n as usize * b).sum::<usize>() + need[0] as usize * 24) as f64 / (w * h) as f64,
                        (room.iter().zip(LATER_BYTES).map(|(&n, b)| n as usize * b).sum::<usize>() + room[0] as usize * 24) as f64 / (w * h) as f64, need.iter().map(|&n| (n as f32 / (w * h) as f32 * 100.0).round() / 100.0).collect::<Vec<_>>());
                }
                // (also when it is nearly full: the next picture would have to be drawn again)
                let short = |share: f32| need.iter().zip(room).any(|(&n, &r)| n as f32 > share * r as f32);
                if short(0.85) {
                    let again = short(1.0);
                    // (surfaces that found no room left no rays, so these are not counted yet: room for one each, or the picture is drawn a third time)
                    if need[1] > room[1] { need[3] = need[3].max(need[1]) }
                    if again { eprintln!("frame {f}: {need:?} mirror images, surfaces, uses, rays and samples left for later, room for {room:?}: drawn again") }
                    let room = std::array::from_fn(|i| if need[i] as f32 > 0.85 * room[i] as f32 { need[i] + (need[i] as f32 * env_f("REEVEE_LATER_MORE", 0.25)) as u32 } else { room[i] });
                    drop(b_later.take()); // (its memory first)
                    b_later = Some(later_room(&gpu, room));
                    if again {
                        // (`lean_look` adds up in b_mirs, which only `tween_seen` empties. Without this the second drawing went on from the first one's sums, and the pictures
                        // between took over a wrong share of mirror images)
                        let c = gpu.queue.commandBuffer().unwrap();
                        if let Some(m) = b_mirs.as_ref() {
                            gpu::clear(&c, m);
                        }
                        if let Some(encode) = &tween_again {
                            encode(&c);
                        }
                        cmd = Some(c);
                        continue;
                    }
                }
                // After the first two pictures: as much as three times, then twice what they needed. (More than that later: the picture is drawn again, as above)
                if let Some(less) = later_seen.fit(need, lamp_used, b_later.as_ref().unwrap().2, w * h) {
                    gpu.let_go(b_later.iter().map(|b| &b.1));
                    drop(b_later.take());
                    b_later = Some(later_room(&gpu, less));
                }
            }
            if first > 0 {
                pre_ms = ms[0];
            }
            let ms = &ms[first..];
            if crate::prof::on() {
                let c: &[u32] = Gpu::read(args, 16);
                crate::prof::class(serde_json::json!({"pixels": w * h, "full": c[3], "lamps": c[7], "sun": c[11], "layers": c[15]}));
            }
            if o.timing {
                let c: &[u32] = Gpu::read(args, 16);
                let pc = |i: usize| c[i] as f64 * 100.0 / (w * h) as f64;
                let lean_n = b_lean.as_ref().map(|b| { let a: &[u32] = Gpu::read(&b.1, 8); (a[3] as f64 / c[3].max(1) as f64, a[7] as f64 / c[3].max(1) as f64) });
                quick_note = format!(" [first rays {pre_ms:.1} ms] [4 samples {:.1} ms; full {:.2} %, lamps {:.2} %, sun {:.2} %, layers {:.2} % of pixels; layers, look, sun, lamps, lamps, full {:?} ms; lean samples a full pixel {lean_n:.2?}]", ms[0], pc(3), pc(7), pc(11), pc(15), ms[1..].iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>());
            }
            break;
        }
        drop(tween_again);
        if !quick && cmd.is_some() {
            let cmd = cmd.take().unwrap();
            gpu::encode(&cmd, &gpu.render, &bound, grid, tg);
            keep_layers(&cmd);
            crate::prof::run(&cmd, "compute");
            gms += gpu::gpu_ms(&cmd);
        }
        cache_ms_this += crate::prof::sent_ms(); // (all is done by now: its time alone)
        if cache_ms_this > 0.0 {
            stats.cache_ms.push(cache_ms_this);
        }
        crate::prof::phase("read the picture back");
        if let Some(c) = &tween_count {
            let c: &[u32] = Gpu::read(c, 20);
            let pc = |i: usize| c[i] as f64 * 100.0 / (w * h) as f64;
            tween_note = format!(" [between: drawn {:.2} %, four samples {:.2} %, first rays {:.2} %] [why {}]", pc(0), pc(1), pc(2), (4..20).map(|i| format!("{:.2}", pc(i))).collect::<Vec<_>>().join(" "));
        }
        if o.tween > 1 {
            // (all it may still be needed for lies in this group or begins the next one)
            let lin = o.exr.then(|| {
                let to = gpu.private_buffer((w * h) as usize * 8);
                let cmd = gpu.queue.commandBuffer().unwrap();
                gpu::encode_plain(&cmd, &gpu.tween[7], &gpu::Bound { tlas: tlas.as_ref().unwrap(), blas: &[], textures: &[], buffers: vec![(16, &b_outf), (17, &to)], bytes: vec![(13, bytemuck::bytes_of(&fr))], tex_slots: vec![] }, grid, tg);
                crate::prof::run(&cmd, "compute");
                gms += gpu::gpu_ms(&cmd);
                to
            });
            finished.insert(f, (b_out8.clone(), seen.take(), keep.clone(), lin));
            // Held only while a picture still to come takes from it (its `seen` and `keep` are 48 bytes a pixel)
            let now = turn_of[&f];
            finished.retain(|k, _| asked_last.get(k).is_some_and(|&t| t > now));
        }
        if let Some(pk) = &o.pick {
            let ids: &[f32] = Gpu::read(&b_outf, (w * h * 4) as usize);
            for p in pk.split(';') {
                let v: Vec<u32> = p.split(',').filter_map(|x| x.parse().ok()).collect();
                if v.len() == 2 && v[0] < w && v[1] < h {
                    let i = ((v[1] * w + v[0]) * 4) as usize;
                    let k = ids[i] as usize;
                    let name = inst_objs.get(k).map(|&oi| j.objects[oi].name.as_str()).unwrap_or("?");
                    let mat = mats_last.get(k).cloned().unwrap_or_default();
                    println!("pick {},{}: object {k} '{name}' prim {} t {:.2} m, materials {mat}", v[0], v[1], ids[i + 1] as u32, ids[i + 2]);
                }
            }
        }
        if let Some(rp) = &o.ref_probe {
            // brute-force reference of the cache at listed pixels (tests only)
            let px: Vec<[u32; 2]> = rp.split(';').filter_map(|p| { let v: Vec<u32> = p.split(',').filter_map(|x| x.parse().ok()).collect(); (v.len() == 2).then(|| [v[0], v[1]]) }).collect();
            let n = px.len();
            let bp = gpu.buffer_from(&px);
            let bo = gpu.buffer(n * 16 * (2 + 64 + 4 + 6));
            let frp = Frame { npoints: n as u32, nrays: o.ref_bounces, ..fr };
            let cmd = gpu.queue.commandBuffer().unwrap();
            let bound = gpu::Bound {
                tlas: tlas.as_ref().unwrap(),
                blas: &all_blas,
                textures: &texs,
                buffers: vec![(1, &b_pos), (2, &b_nrm), (3, &b_uv), (4, &b_idx), (5, &b_tmat), (6, &b_gm), (7, b_inst.as_ref().unwrap()), (8, b_imat.as_ref().unwrap()), (9, &b_mat), (10, &b_tex), (11, &b_ctri), (12, b_cache.as_ref().unwrap()), (16, &bo), (17, &bp), (18, &b_pts), (20, b_tbase.as_ref().unwrap()), (21, b_gobj.as_ref().unwrap()), (22, &b_lights), (28, &b_dfg), (23, &b_adat), (25, &b_atab), (30, &b_par), (14, &b_sps)],
                bytes: vec![(13, bytemuck::bytes_of(&frp))],
                tex_slots: vec![(1, &skyl_tex)],
            };
            gpu::encode(&cmd, &gpu.refp, &bound, MTLSize { width: n * 64, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
            crate::prof::run(&cmd, "compute");
            let r: &[f32] = Gpu::read(&bo, n * 4 * 76);
            for (i, p) in px.iter().enumerate() {
                let (e, c) = (&r[i * 4..i * 4 + 3], &r[(n + i) * 4..(n + i) * 4 + 4]);
                let pi = std::f32::consts::PI;
                println!("ref {},{}: E/pi reference ({} bounces) {:.4} {:.4} {:.4} | cache {:.4} {:.4} {:.4} | t {:.2} m", p[0], p[1], o.ref_bounces, e[0] / pi, e[1] / pi, e[2] / pi, c[0] / pi, c[1] / pi, c[2] / pi, c[3]);
                let q = &r[(66 * n + i * 4) * 4..][..16];
                println!("    points: green {:.4} {:.4} {:.4} | open {:.0} {:.0} {:.0} | weight {:.2} {:.2} {:.2}", q[1] / pi, q[5] / pi, q[9] / pi, q[3], q[7], q[11], q[12], q[13], q[14]);
                let q = &r[(70 * n + i * 6) * 4..][..24];
                for c in 0..3 {
                    let (a, b) = (&q[c * 4..], &q[12 + c * 4..]);
                    println!("      at {:.3} {:.3} {:.3}, cell {:.3} m, closed {:.2} (within 2 cm {:.2}), moved {:.2} {:.2}", a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
                }
            }
        }
        let mut lin = if o.exr && o.pick.is_none() { Some(Gpu::read::<f32>(&b_outf, (w * h * 4) as usize).to_vec()) } else { None };
        if let (true, Some(l)) = (mirror, &mut lin) {
            bytemuck::cast_slice_mut::<f32, [f32; 4]>(l).chunks_exact_mut(w as usize).for_each(|r| r.reverse());
        }
        let path = o.out.join(format!("frame.{:04}.jpg", f));
        crate::prof::phase("waiting for the JPEG writers");
        if sorted {
            waiting.insert(f, (path, w, h, b_out8, mirror, lin));
            let mut gone = false;
            while let Some(job) = in_turn.get(turn).and_then(|f| waiting.remove(f)) {
                crate::room::wait_for_turn(turn, o.ahead, &broken);
                gone = broken.get().is_some() || tx.send(job).is_err();
                if gone {
                    break;
                }
                turn += 1;
            }
            if gone {
                break;
            }
        } else if tx.send((path, w, h, b_out8, mirror, lin)).is_err() {
            break;
        }
        crate::prof::phase("frame setup (tracks, materials, instances)");
        let wall = tf.elapsed().as_secs_f64() * 1e3;
        stats.frame_gpu_ms.push(gms);
        stats.frame_wall_ms.push(wall);
        let vis_note = if use_vis && o.timing { format!(" [visibility raster {:.1} ms + shading {:.1} ms]", vis_ms.last().unwrap(), gms - vis_ms.last().unwrap()) } else if use_vis { " [raster visibility]".to_string() } else { String::new() };
        if crate::book::level() > 0 && stats.frame_gpu_ms.len() <= 2 {
            mem(&format!("picture {}", stats.frame_gpu_ms.len()));
        }
        println!("frame {f}: {wall:.1} ms wall, render {gms:.1} ms GPU ({:.2} ms/sample){vis_note}{quick_note}{tween_note}{}, {inst_count} instances", gms / ns as f64, if cache_ms_this > 0.0 { format!(", cache {cache_ms_this:.1} ms GPU{cache_note}") } else { String::new() });
    }
    mem("end");
    drop(tx);
    crate::prof::frame(-2);
    crate::prof::phase("waiting for the last JPEGs");
    let tw = Instant::now();
    let mut write_err = None;
    for wt in writers {
        if let Err(e) = wt.join().unwrap_or(Err("writer thread panicked".into())) {
            write_err = Some(e);
        }
    }
    if let Some(e) = broken.get().or(write_err) {
        return Err(e);
    }
    if stats.frame_gpu_ms.is_empty() {
        return Err("no frame rendered (none of the requested frames is in tracks.json)".into());
    }
    let drain = tw.elapsed().as_secs_f64() * 1e3;
    println!(
        "summary: {} frames {}x{} x{} samples | load {:.0} ms, upload {:.0} ms, waited for shaders {:.0} ms, BLAS {:.1} ms GPU ({} meshes, {} tris), cache {:.0} ms GPU ({} points) | render GPU mean {:.1} ms/frame ({:.2} ms/sample), wall mean {:.1} ms/frame, writer drain {:.0} ms | key cache hash {:016x}{}",
        stats.frame_gpu_ms.len(),
        w,
        h,
        ns,
        stats.load_ms,
        stats.upload_ms,
        gpu::compile_wait_ms(),
        stats.blas_ms,
        gm.len(),
        ntris,
        stats.cache_ms.iter().sum::<f64>(),
        stats.cache_points,
        mean(&stats.frame_gpu_ms),
        mean(&stats.frame_gpu_ms) / ns as f64,
        mean(&stats.frame_wall_ms),
        drain,
        stats.cache_hash,
        if lit_asked == 0 { if crate::geometry::STORE_WRONG.load(std::sync::atomic::Ordering::SeqCst) { " | WARNING: without light points, perhaps: see above".into() } else { String::new() } } else { format!(" | {}without light points: {unlit} of {lit_asked} places looked at", if unlit_worst.0 > 0.0 || crate::geometry::STORE_WRONG.load(std::sync::atomic::Ordering::SeqCst) { "WARNING: " } else { "" }) }
    );
    if unlit_worst.0 > 0.0 {
        eprintln!("WARNING: parts of the pictures have no light points of their own, most in frame {}: {:.1} % of what it shows", unlit_worst.1, unlit_worst.0 * 100.0);
    }
    if !whole.is_empty() {
        let n: usize = whole.values().sum();
        let why: Vec<String> = whole.iter().map(|(w, k)| if whole.len() > 1 { format!("{w} ({k})") } else { w.to_string() }).collect();
        eprintln!("--tween: {n} of the {} frames between two others were drawn in full: {}", between.len(), why.join(", "));
    }
    if let Some(p) = &o.profile {
        crate::prof::finish(p, serde_json::json!({"scene": o.scene.file_name().map(|x| x.to_string_lossy().into_owned()), "frames": stats.frame_gpu_ms.len(), "width": w, "height": h, "samples": ns, "points": stats.cache_points, "triangles": ntris, "slots": nslots, "lights": nlights, "debug": o.debug, "frame_wall_ms": stats.frame_wall_ms}))?;
    }
    Ok(stats)
}

