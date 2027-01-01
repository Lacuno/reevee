//! The start of a run, once: reads the scene, cuts big triangles up, turns the material graphs into shader code, starts the shaders' compiling and puts everything on the GPU.
//! In: the options. Out: `Start`, which `run` takes apart. No picture and no light yet; the shot's instances and its light points follow in shot.rs.
use super::*;

/// a number of a material or lamp -> what of it the shot changes
pub(super) type Keys = std::collections::BTreeMap<usize, std::collections::BTreeSet<String>>;

/// What the start leaves for the shot: the scene, the GPU with the scene on it, and what of the light changes over the shot.
pub(super) struct Start {
    pub(super) t0: Instant,
    pub(super) sc: Scene,
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) ns: usize,
    pub(super) graphs: Option<crate::graph::Compiled>,
    pub(super) acols: Vec<String>,
    pub(super) fixed: [Fixed; 2],
    pub(super) bend: Option<crate::bend::Bend>,
    pub(super) gpu: Gpu,
    pub(super) nv: usize,
    pub(super) ni: usize,
    pub(super) tmat: Vec<u16>,
    pub(super) gm: Vec<GMesh>,
    pub(super) ntris: usize,
    pub(super) default_mat: u32,
    pub(super) base_mats: (Vec<GMat>, Vec<bool>),
    pub(super) mats: Vec<GMat>,
    pub(super) texs: Vec<Tex>,
    pub(super) dummy: Tex,
    pub(super) tex_ids: Vec<u64>,
    pub(super) sky_hash: Hash,
    pub(super) sky_tex: Tex,
    pub(super) skyl_tex: Tex,
    pub(super) lut_tex: Tex,
    pub(super) lut_n: f32,
    pub(super) shaper: [f32; 4],
    pub(super) b_pos: Buf,
    pub(super) b_nrm: Buf,
    pub(super) b_uv: Buf,
    pub(super) b_idx: Buf,
    pub(super) b_mat: Buf,
    pub(super) b_tex: Buf,
    pub(super) b_dfg: Buf,
    pub(super) n_attr: usize,
    pub(super) attr_span: Vec<Option<(f32, f32)>>,
    pub(super) attr_tab: Vec<[u32; 2]>,
    pub(super) b_adat: Buf,
    pub(super) b_atab: Buf,
    pub(super) base_params: Vec<[f32; 4]>,
    pub(super) b_par: Buf,
    pub(super) b_par_cache: Buf,
    pub(super) load_ms: f64,
    pub(super) upload_ms: f64,
    pub(super) blas_plan: Vec<(usize, usize, usize)>,
    pub(super) sun_i: Option<usize>,
    pub(super) sun_irr: [f32; 4],
    pub(super) sun_dir: [f32; 4],
    pub(super) sun_tan: f32,
    pub(super) flags: u32,
    pub(super) mat_keys: Keys,
    pub(super) dims: Vec<usize>,
    pub(super) shines: Vec<usize>,
    pub(super) own_light: Vec<usize>,
    pub(super) nslots: usize,
    pub(super) group: Option<usize>,
    pub(super) light_ids: Vec<usize>,
    pub(super) ambient: [f32; 4],
    pub(super) haze: [f32; 4],
    pub(super) haze_dist: f32,
}

/// The picture `from` (4 values a pixel) made smaller: the mean over each new pixel's box, a pixel on its edge with the part of it that lies inside.
fn shrink(rgba: &[f32], (w, h): (usize, usize), (lw, lh): (usize, usize)) -> Vec<f32> {
    // (which old pixels a new one covers, and how much of each)
    let parts = |n: usize, m: usize| -> Vec<Vec<(usize, f64)>> {
        let s = n as f64 / m as f64;
        (0..m).map(|k| {
            let (a, b) = (k as f64 * s, (k + 1) as f64 * s);
            (a as usize..(b.ceil() as usize).min(n)).map(|i| (i, ((i + 1) as f64).min(b) - (i as f64).max(a))).filter(|p| p.1 > 1e-9).collect()
        }).collect()
    };
    let (cols, rows) = (parts(w, lw), parts(h, lh));
    let mut out = Vec::with_capacity(lw * lh * 4);
    for r in &rows {
        for c in &cols {
            let (mut sum, mut all) = ([0f64; 4], 0f64);
            for &(y, fy) in r {
                for &(x, fx) in c {
                    all += fx * fy;
                    (0..4).for_each(|k| sum[k] += rgba[(y * w + x) * 4 + k] as f64 * fx * fy);
                }
            }
            out.extend(sum.map(|s| (s / all) as f32));
        }
    }
    out
}

pub(super) fn start(o: &Opts) -> Result<Start, String> {
    let t0 = Instant::now();
    crate::prof::phase("read the scene files");
    let mut sc = Scene::load(&o.scene)?;
    for name in &o.hide {
        let hit: Vec<usize> = sc.json.objects.iter().enumerate().filter(|(_, ob)| ob.name == *name).map(|(i, _)| i).collect();
        if hit.is_empty() {
            return Err(format!("--hide: no object {name}"));
        }
        for oi in hit {
            sc.mesh_of[oi] = None;
            sc.json.objects[oi].visible = false;
            for tr in &mut sc.tracks {
                tr.objects.retain(|x| x.object != oi);
            }
        }
    }
    // big triangles (a ground plane) are split uniformly, so the cache can reach ~4 cm texels near the subject
    // (r <= 128 per triangle); a uniform split per mesh shares the midpoints, so it makes no T-junctions
    crate::prof::phase("split big triangles");
    let mut scale_of = vec![0f32; sc.meshes.len()];
    let mut cam_vis = vec![false; sc.meshes.len()];
    for (oi, ob) in sc.json.objects.iter().enumerate() {
        if let Some(mi) = sc.mesh_of[oi] {
            cam_vis[mi] |= ob.visible_camera;
            let m3 = mat3_of(&ob.matrix);
            scale_of[mi] = scale_of[mi].max(m3.x_axis.length().max(m3.y_axis.length()).max(m3.z_axis.length()));
        }
    }
    // test switches for the split (BVH quality against triangle count): edge (m), largest mesh, budget per mesh
    let debug = |word: &str| o.debug.split(',').any(|d| d == word);
    let env_f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    let (split_edge, split_tris, split_budget) = (env_f("REEVEE_SPLIT_EDGE", 4.0), env_f("REEVEE_SPLIT_TRIS", 4096.0) as usize, env_f("REEVEE_SPLIT_BUDGET", 200_000.0) as usize);
    for (mi, m) in sc.meshes.iter_mut().enumerate() {
        let ntri = m.idx.len() / 3;
        let maxe = (0..ntri).map(|t| {
            let (a, b, c) = (Vec3::from(m.pos[m.idx[t * 3] as usize]), Vec3::from(m.pos[m.idx[t * 3 + 1] as usize]), Vec3::from(m.pos[m.idx[t * 3 + 2] as usize]));
            (b - a).length().max((c - b).length()).max((a - c).length())
        }).fold(0f32, f32::max) * scale_of[mi];
        let mut levels = 0;
        let (sp_e, sp_n, sp_b) = (split_edge, split_tris, split_budget);
        while cam_vis[mi] && ntri <= sp_n && maxe / (1u32 << levels) as f32 > sp_e && levels < 7 && ntri * 4usize.pow(levels + 1) <= sp_b {
            levels += 1;
        }
        if levels > 0 {
            let before = ntri;
            for _ in 0..levels {
                subdivide(m);
            }
            eprintln!("mesh '{}': {} big triangles (max edge {:.1} m) split {}x -> {}", m.name, before, maxe, levels, m.idx.len() / 3);
        }
    }
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    for w in sc.warnings.iter().take(20) {
        eprintln!("warn: {w}");
    }
    if sc.warnings.len() > 20 {
        eprintln!("warn: ... {} more", sc.warnings.len() - 20);
    }
    // the images are freed once they are textures (230 MB in one scene)
    let (sky_img, lut_img) = (sc.sky.take(), sc.lut.take());
    let (has_sky, has_lut) = (sky_img.is_some(), lut_img.is_some());
    let j = &sc.json;
    let (w, h) = o.res.unwrap_or((j.res[0].max(1), j.res[1].max(1)));
    let ns = o.samples.unwrap_or(if j.samples > 0 { j.samples } else { 16 }).clamp(1, 256) as usize;
    // ---- The material graphs, compiled to Metal together with the renderer. Whatever this build does not know is an
    // error here, before anything is rendered.
    crate::prof::phase("material graphs to shader code");
    let graphs = compile_graphs(&sc, o.no_graphs)?;
    let mut acols: Vec<String> = Vec::new();
    for m in graphs.iter().flat_map(|g| &g.materials) {
        for a in &m.attributes {
            if !acols.contains(a) {
                acols.push(a.clone());
            }
        }
        for n in &m.notes {
            eprintln!("note: material '{}': {n}", m.name);
        }
    }
    // every attribute a material reads is on every mesh that shows it, in any frame (Blender would read 0 without a word; here it
    // means that something was renamed or lost on the way)
    if let Some(g) = &graphs {
        let has = |mi: usize, mats: &[Option<usize>], on: &str| -> Result<(), String> {
            let Some(m) = sc.meshes.get(mi) else { return Ok(()) };
            for mt in mats.iter().flatten().filter_map(|&x| g.materials.get(x)) {
                for a in &mt.attributes {
                    let there = m.attrs.iter().any(|x| x.name == *a) || a.strip_prefix("uv:").is_some_and(|u| m.uv0_name.as_deref() == Some(u));
                    if !there {
                        return Err(format!("mesh '{}' (object '{on}') has no {} that material '{}' reads", m.name, a.strip_prefix("uv:").map_or(format!("attribute '{a}'"), |u| format!("UV map '{u}'")), mt.name));
                    }
                }
            }
            Ok(())
        };
        for (oi, ob) in j.objects.iter().enumerate() {
            if let Some(mi) = sc.mesh_of[oi] {
                has(mi, &sc.mats_of[oi], &ob.name)?;
            }
        }
        for ov in sc.tracks.iter().flat_map(|t| &t.objects) {
            if let (Some(mi), true) = (ov.mesh.or(sc.mesh_of.get(ov.object).copied().flatten()), ov.object < j.objects.len()) {
                has(mi, ov.materials.as_ref().unwrap_or(&sc.mats_of[ov.object]), &j.objects[ov.object].name)?;
            }
        }
    }
    let gm_of = |i: usize| graphs.as_ref().map(|g| (&g.materials[i], &acols[..]));
    if let Some(g) = &graphs {
        eprintln!("graphs: {} materials -> {} functions, {} parameters, attributes {:?}", g.materials.len(), g.funcs, g.params.len(), acols);
    }
    crate::prof::phase("shader compile: library");
    let lampsee = j.lights.iter().any(|l| l.glossy && l.visible && l.kind.eq_ignore_ascii_case("AREA"));
    let mirrors = if lampsee { Some("an area lamp's shine") } else { crate::mirrors::rough(&sc, o.spec_trace) };
    if o.timing {
        eprintln!("rough mirrors: {}", mirrors.map_or("none, their work is left out".to_string(), |m| format!("possible ({m})")));
    }
    let fixed = fixed_flags(j, o, has_sky, mirrors.is_some());
    // 64 points of a lamp where it is seen in part (shaders, `soft_rays`), in scenes of few lamps: there one lamp's 16 steps show, and the rays are few.
    // A scene with more lamps keeps its 16 points, its pictures and its time. (REEVEE_SOFT=0 or 1: for tests)
    let few = j.lights.iter().filter(|l| !l.kind.eq_ignore_ascii_case("SUN")).count();
    let soft = std::env::var("REEVEE_SOFT").map_or((1..=SOFT_LAMPS).contains(&few), |v| v == "1");
    let soft = if soft { few.clamp(1, SOFT_LAMPS) } else { 0 };
    let bend = if debug("no-bend") { None } else {
        crate::bend::find(&sc, &(0..j.materials.len()).map(|mi| graphs.as_ref().and_then(|g| g.materials.get(mi)).map_or(j.materials[mi].transmission > 0.0, |m| m.clear)).collect::<Vec<_>>())
    };
    crate::gpu::OWN.store(sc.tracks.iter().any(|t| !t.lights.is_empty()) && sc.tracks.iter().all(|t| t.materials.is_empty() && t.objects == sc.tracks[0].objects), std::sync::atomic::Ordering::SeqCst);
    let gpu = Gpu::new(include_str!(concat!(env!("OUT_DIR"), "/reevee.metal")), graphs.as_ref().map(|g| format!("{}{}\n{}", g.defines, crate::graph::NODES_METAL, g.source)), fixed.map(|f| f.defines()), bend.is_some(), soft, lampsee, j.lights.iter().any(|l| !l.bounces))?;
    let t1 = Instant::now();
    let mem = |what: &str| crate::book::line(what, &gpu.device);
    crate::book::watch(&gpu.device);
    mem("start");

    crate::prof::phase("geometry and textures to the GPU");
    // ---- geometry, concatenated
    // Written straight into the GPU's buffers, which the CPU reads as well (one memory): no second copy stays in Rust, and what only the shaders need
    // (normals, uv, attributes) leaves the meshes
    let (nv, ni): (usize, usize) = sc.meshes.iter().fold((0, 0), |n, m| (n.0 + m.pos.len(), n.1 + m.idx.len()));
    let (b_pos, b_nrm, b_uv, b_idx) = (gpu.buffer(nv * 12), gpu.buffer(nv * 12), gpu.buffer(nv * 8), gpu.buffer(ni * 4));
    let mut tmat: Vec<u16> = Vec::with_capacity(ni / 3 + 1);
    mem("scene loaded");
    let mut gm: Vec<GMesh> = Vec::new();
    let mut blas_plan = Vec::new();
    let (mut at_v, mut at_i) = (0, 0);
    for m in &mut sc.meshes {
        let g = GMesh { vtx_off: at_v as u32, idx_off: at_i as u32, tri_off: tmat.len() as u32, tri_count: (m.idx.len() / 3) as u32, vtx_count: m.pos.len() as u32, ..Default::default() };
        blas_plan.push((g.vtx_off as usize, g.idx_off as usize, g.tri_count as usize));
        // (one entry per vertex each, as the shaders count on)
        assert!(m.nrm.len() == m.pos.len() && m.uv.len() == m.pos.len());
        Gpu::write_at(&b_pos, at_v, &m.pos);
        Gpu::write_at(&b_nrm, at_v, &std::mem::take(&mut m.nrm));
        Gpu::write_at(&b_uv, at_v, &std::mem::take(&mut m.uv));
        Gpu::write_at(&b_idx, at_i, &m.idx);
        tmat.extend_from_slice(&m.tmat);
        (at_v, at_i) = (at_v + m.pos.len(), at_i + m.idx.len());
        gm.push(g);
    }
    if tmat.len() % 2 == 1 {
        tmat.push(0);
    }
    let ntris: usize = gm.iter().map(|g| g.tri_count as usize).sum();

    // ---- materials (+ one default grey at the end)
    let mut mats: Vec<GMat> = Vec::new();
    let mut mat_transparent: Vec<bool> = Vec::new();
    for (i, m) in j.materials.iter().enumerate() {
        let (g, t) = make_gmat(&sc, m, gm_of(i));
        mats.push(g);
        mat_transparent.push(t);
    }
    let default_mat = mats.len() as u32;
    mats.push(GMat { base_color: [0.8, 0.8, 0.8, 1.0], roughness: 0.5, ior: 1.5, specular: 0.5, sh_alpha: 1.0, bsdf: 1.0, slot_rho: -1, slot_em: -1, alpha: 1.0, tex_base: -1, tex_metal: -1, tex_rough: -1, tex_normal: -1, tex_alpha: -1, tex_emission: -1, ..Default::default() });
    mat_transparent.push(false);
    let base_mats = (mats.clone(), mat_transparent.clone());

    // ---- textures
    let mut texs: Vec<Tex> = Vec::new();
    for i in 0..sc.textures.len() {
        if let Some(k) = sc.textures[i].same {
            // (the same file under another name: one picture)
            texs.push(texs[k].clone());
            let (w, h, key) = (sc.textures[k].w, sc.textures[k].h, sc.textures[k].key);
            (sc.textures[i].w, sc.textures[i].h, sc.textures[i].key) = (w, h, key);
            continue;
        }
        let t = &mut sc.textures[i];
        // (the picture is on the GPU then, so its copy here goes)
        let (b, f, h) = (t.rgba8.take(), t.rgbaf.take(), t.rgbah.take());
        texs.push(match &h { Some(h) => gpu.texture2d_half(t.w, t.h, h), None => gpu.texture2d(t.w, t.h, b.as_deref(), f.as_deref(), t.srgb, true) });
        if o.cache_dir.is_some() {
            let mut k = Hash::new();
            k.add("texture", b.as_deref().or(f.as_deref().map(bytemuck::cast_slice)).or(h.as_deref().map(bytemuck::cast_slice)).unwrap_or(&[]));
            t.key = k.done();
        }
    }
    let dummy = gpu.texture2d(1, 1, Some(&[255, 255, 255, 255]), None, false, false);
    let mut tex_ids: Vec<u64> = texs.iter().map(Gpu::resource_id).collect();
    if tex_ids.is_empty() {
        tex_ids.push(Gpu::resource_id(&dummy));
    }
    let mut sky_hash = Hash::new(); // (the sky as the cache reads it)
    let (sky_tex, skyl_tex) = match sky_img {
        Some(e) => {
            // the light version: box-filtered to 256 x 128 (keeps the energy, cuts the variance of the cache rays)
            let (lw, lh) = (256usize.min(e.w as usize), 128usize.min(e.h as usize));
            let mut l = vec![0f32; lw * lh * 4];
            let (sx, sy) = (e.w as usize / lw, e.h as usize / lh);
            if e.w as usize % lw != 0 || e.h as usize % lh != 0 {
                // Another size: each pixel counts with the part of it that lies in the box (before, the right and lower rest of the sky was left out)
                l = shrink(&e.rgba, (e.w as usize, e.h as usize), (lw, lh));
            } else { for y in 0..lh {
                for x in 0..lw {
                    let mut acc = [0f32; 4];
                    for yy in 0..sy {
                        for xx in 0..sx {
                            let i = ((y * sy + yy) * e.w as usize + x * sx + xx) * 4;
                            for c in 0..4 {
                                acc[c] += e.rgba[i + c];
                            }
                        }
                    }
                    for c in 0..4 {
                        l[(y * lw + x) * 4 + c] = acc[c] / (sx * sy) as f32;
                    }
                }
            } }
            sky_hash.add(&format!("sky {lw} {lh}"), bytemuck::cast_slice(&l));
            (gpu.texture2d(e.w, e.h, None, Some(&e.rgba), false, false), gpu.texture2d(lw as u32, lh as u32, None, Some(&l), false, false))
        }
        None => (dummy.clone(), dummy.clone()),
    };
    let (lut_tex, lut_n, shaper) = match lut_img {
        Some(l) => (gpu.texture3d(l.n, &l.rgba), l.n as f32, l.shaper),
        None => (gpu.texture3d(2, &[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), 2.0, [2.0, 0.0, 1.0, 1.0]),
    };

    let b_mat = gpu.buffer_from(&mats);
    let mats = mats;
    let b_tex = gpu.buffer_from(&tex_ids);
    let b_dfg = gpu.buffer_from(&dfg_table());
    // the mesh attributes: all values in one buffer, and a table (mesh x attribute) of where they lie; a mesh switched per
    // frame brings its own row, so its values change with it
    let (attr_dat, attr_tab) = {
        let (mut dat, mut tab): (Vec<f32>, Vec<[u32; 2]>) = (vec![], vec![]);
        for m in &sc.meshes {
            for name in &acols {
                tab.push(match (m.attrs.iter().find(|a| a.name == *name), name.strip_prefix("uv:")) {
                    (Some(a), _) => {
                        dat.extend_from_slice(&a.data);
                        [(dat.len() - a.data.len()) as u32, a.comps as u32]
                    }
                    (None, Some(u)) if m.uv0_name.as_deref() == Some(u) => [0, 9],
                    _ => [0, 0],
                });
            }
        }
        (dat, tab)
    };
    let (b_adat, b_atab) = (gpu.buffer_from(&attr_dat), gpu.buffer_from(&attr_tab));
    let n_attr = attr_dat.len();
    // Between which values each attribute lies in the whole scene (with the 0 of the meshes that do not have it); a UV map: not looked at
    let attr_span: Vec<Option<(f32, f32)>> = (0..acols.len()).map(|c| {
        attr_tab.chunks_exact(acols.len()).zip(&sc.meshes).try_fold((0f32, 0f32), |s, (row, m)| match row[c] {
            [_, 0] => Some(s),
            [_, 9] => None,
            [at, n] => attr_dat[at as usize..at as usize + m.pos.len() * n as usize].iter().try_fold(s, |s, &x| x.is_finite().then(|| (s.0.min(x), s.1.max(x)))),
        })
    }).collect();
    drop(attr_dat);
    sc.meshes.iter_mut().for_each(|m| m.attrs = vec![]);
    let base_params: Vec<[f32; 4]> = graphs.as_ref().map(|g| g.params.clone()).unwrap_or(vec![[0.0; 4]]);
    let (b_par, b_par_cache) = (gpu.buffer_from(&base_params), gpu.buffer_from(&base_params));
    let upload_ms = t1.elapsed().as_secs_f64() * 1e3;
    mem("buffers and textures");
    crate::prof::phase("lights and stage tables");
    // ---- world
    let sun_i = j.world.sun.filter(|&i| i < j.lights.len() && j.lights[i].kind.eq_ignore_ascii_case("SUN")).or(j.lights.iter().position(|l| l.kind.eq_ignore_ascii_case("SUN")));
    let mut flags = 0u32;
    let (mut sun_irr, mut sun_dir, mut sun_tan) = ([0f32; 4], [0f32, 0.0, 1.0, 0.0], 0f32);
    if let Some(si) = sun_i {
        let l = &j.lights[si];
        let d = Vec3::new(l.matrix[2], l.matrix[6], l.matrix[10]).normalize();
        sun_dir = [d.x, d.y, d.z, 0.0];
        // (a sun that is not there in the first frame gives nothing until a frame says that it shines)
        sun_irr = if l.visible { [l.color[0] * l.energy, l.color[1] * l.energy, l.color[2] * l.energy, 1.0] } else { [0.0; 4] };
        sun_tan = (l.angle * 0.5).tan();
        flags |= F_SUN;
    }
    // ---- lights other than the sun: direct light per pixel (with a shadow ray when they cast shadows) and their
    // bounce in the cache. Units measured in Blender 5.2.2 (
    // Cycles and EEVEE agree within 0.4 %): area radiance L = P / (pi A), A the shape's area (a disk: pi/4 x size^2);
    // point and spot intensity I = P / (4 pi) (a spot as bright as a point light of the same power, inside its cone);
    // sun irradiance = strength.
    let mut mat_keys: std::collections::BTreeMap<usize, std::collections::BTreeSet<String>> = Default::default();
    let mut light_keys: std::collections::BTreeMap<usize, std::collections::BTreeSet<String>> = Default::default();
    let mut lit_later: std::collections::BTreeSet<usize> = Default::default(); // of the lamps that throw no light on: those that change. They change nothing of the stored light
    for tr in &sc.tracks {
        for (mi, v) in &tr.materials {
            if let Some(o) = v.as_object() {
                mat_keys.entry(*mi).or_default().extend(o.keys().cloned());
            }
        }
        for (li, v) in &tr.lights {
            if j.lights.get(*li).is_some_and(|l| !l.bounces) && Some(*li) != sun_i {
                lit_later.insert(*li);
            } else if let Some(o) = v.as_object() {
                light_keys.entry(*li).or_default().extend(o.keys().cloned());
            }
        }
    }
    // Whose strength or colour changes, and nothing else: a lamp, or a material that only shines more or less. Light is in proportion to them, so the frames between two
    // strengths are a mix of the two, to the digit (`plan`).
    let dims: Vec<usize> = light_keys.iter().filter(|(li, keys)| Some(**li) != sun_i && **li < j.lights.len() && keys.iter().all(|k| ["energy", "color", "visible"].contains(&k.as_str()))).map(|(li, _)| *li).collect();
    // (a material without a record: its graph tells what it looks like)
    let no_record = |mi: usize| gm_of(mi).is_some() && sc.raw_materials.get(mi).is_some_and(|r| r.get("emission").is_none() && r.get("base_color").is_none());
    let shines: Vec<usize> = mat_keys.iter().filter(|(mi, keys)| **mi < j.materials.len() && no_record(**mi) && keys.iter().all(|k| k == "graph_set") && graphs.as_ref().is_some_and(|g| g.only_shines(**mi))).map(|(mi, _)| *mi).collect();
    for (li, keys) in &light_keys {
        if Some(*li) != sun_i && *li < j.lights.len() && !dims.contains(li) {
            eprintln!("note: light '{}' changes per frame ({}): each change is a new stage (full cache build)", j.lights[*li].name, keys.iter().cloned().collect::<Vec<_>>().join(","));
        }
    }
    // Where nothing else in the whole shot changes the light, each such lamp has a buffer with its light at strength 1, all its bounces, and each frame adds them up:
    // the rays are the same for all of them, so many lamps cost little more than one stage. Else its light belongs to the stages (`strengths`).
    // (With one bounce only, and nothing of the small bright surfaces, a room whose lamp is switched would come out dark and in patches)
    let still_shot = mat_keys.is_empty() && light_keys.keys().all(|li| dims.contains(li) || *li >= j.lights.len()) && sc.tracks.iter().all(|t| t.objects == sc.tracks[0].objects);
    // --lamp-groups: objects move AND lamps change, all of them by one common factor. Their light then has one buffer together, at the strength of the brightest frame (`group`: its
    // place in sc.tracks), and each frame adds it times its factor: an anchor computes anew only what the moving objects change, not all light. Lamps with factors of their own stay with the stages.
    let energy = |t: &crate::scene::FrameTrack, li: usize| t.lights.iter().find(|x| x.0 == li).and_then(|x| x.1.get("energy")).and_then(|x| x.as_f64()).unwrap_or(j.lights[li].energy as f64);
    let only_energy = !still_shot && !dims.is_empty() && mat_keys.is_empty() && light_keys.iter().all(|(li, k)| *li >= j.lights.len() || dims.contains(li) && k.iter().all(|k| k == "energy") && j.lights[*li].visible);
    let group: Option<usize> = (o.lamp_groups && only_energy && (1..=3).contains(&o.bounces)).then(|| {
        let sum = |t: usize| dims.iter().map(|&l| energy(&sc.tracks[t], l)).sum::<f64>();
        let top = (0..sc.tracks.len()).max_by(|&a, &b| sum(a).total_cmp(&sum(b)))?;
        let of = |t: usize, l: usize| energy(&sc.tracks[t], l) / energy(&sc.tracks[top], l);
        // (lamps that jump or flicker stay with the stages, which then compute nearly every picture; a group would mix what moves over eight pictures beside them: gaps in the shadow under a moving box)
        let smooth = std::env::var("REEVEE_LAMP_ANY").is_ok() || sc.tracks.windows(3).enumerate().all(|(i, t)| t[1].frame != t[0].frame + 1 || t[2].frame != t[1].frame + 1 || (of(i, dims[0]) + of(i + 2, dims[0]) - 2.0 * of(i + 1, dims[0])).abs() < 0.1);
        (smooth && dims.iter().all(|&l| energy(&sc.tracks[top], l) > 0.0) && (0..sc.tracks.len()).all(|t| dims.iter().all(|&l| (of(t, l) - of(t, dims[0])).abs() < 1e-4))).then_some(top)
    }).flatten();
    if group.is_some() {
        eprintln!("light: {} lamps change by one common factor: their light is computed once and scaled (--lamp-groups 0: computed anew)", dims.len());
    }
    let own_light: Vec<usize> = if group.is_some() { dims.clone() } else if still_shot && dims.len() <= MAX_SLOTS && !debug("no-slots") { dims.clone() } else { vec![] };
    let nslots = if group.is_some() { 1 } else { own_light.len() };
    // the lights that can ever emit (a light at energy 0 that never changes is left out)
    let light_ids: Vec<usize> = (0..j.lights.len())
        .filter(|&i| Some(i) != sun_i && !j.lights[i].kind.eq_ignore_ascii_case("SUN"))
        .filter(|&i| (j.lights[i].energy > 0.0 && j.lights[i].visible) || light_keys.contains_key(&i) || lit_later.contains(&i))
        .collect();
    for (i, l) in j.lights.iter().enumerate() {
        if Some(i) != sun_i && l.kind.eq_ignore_ascii_case("SUN") {
            eprintln!("warn: a second sun '{}' is not rendered", l.name);
        }
    }
    let direct = light_ids.iter().filter(|&&i| !j.lights[i].bounces).count();
    eprintln!("lights: {} rendered ({} with shadows{})", light_ids.len(), light_ids.iter().filter(|&&i| j.lights[i].shadow).count(), if direct > 0 { format!(", {direct} light directly only") } else { String::new() });
    let mut ambient = [0f32; 4];
    if let Some(a) = j.world.ambient {
        let s = j.world.ambient_strength.unwrap_or(1.0);
        ambient = [a[0] * s, a[1] * s, a[2] * s, 0.0];
        flags |= F_AMBIENT;
    }
    let mut haze = [0f32; 4];
    let mut haze_dist = 1.0;
    if let Some(hz) = &j.world.haze {
        haze = [hz.color[0] * hz.strength, hz.color[1] * hz.strength, hz.color[2] * hz.strength, hz.max];
        haze_dist = hz.dist.max(1e-3);
        flags |= F_HAZE;
    }
    if has_sky {
        flags |= F_SKY;
        if j.world.ambient.is_none() || j.world.sky_rays.as_deref().map_or(false, |r| r.contains("glossy")) {
            flags |= F_GLOSSY_SKY;
        }
    }
    if has_lut {
        flags |= F_LUT;
    }
    if o.exr {
        flags |= F_EXR;
    }
    if o.show_cache {
        flags |= F_SHOW_CACHE;
    }
    if !o.shade_all {
        flags |= F_ONCE;
    }
    // sun shadows in one closest-hit walk over opaque and transparent casters (13 ms less on the first test pass, the same
    // picture); --debug shadow-twostep restores the any-hit + transparent walk
    flags |= F_SH_ONEWALK;
    for d in o.debug.split(',') {
        flags |= match d {
            "primary" => F_DBG_PRIMARY,
            "noshadow" => F_DBG_NOSHADOW,
            "norefl" => F_DBG_NOREFL,
            "traversal" => F_DBG_TRAVERSAL,
            "cache-sunray" => F_CACHE_SUNRAY,
            "no-tiebreak" => F_NO_TIEBREAK,
            "tie-all" => F_TIE_ALL,
            "sun16" => F_SUN16,
            "sunref" => F_SUNREF,
            "lamps-all" => F_LAMPS_ALL,
            "nosun" => {
                flags &= !F_SUN;
                0
            }
            "shadow-twostep" => {
                flags &= !F_SH_ONEWALK;
                0
            }
            "id" => F_DBG_ID | F_EXR,
            _ => 0,
        };
    }
    Ok(Start { t0, sc, w, h, ns, graphs, acols, fixed, bend, gpu, nv, ni, tmat, gm, ntris, default_mat, base_mats, mats, texs, dummy, tex_ids, sky_hash, sky_tex, skyl_tex, lut_tex, lut_n, shaper, b_pos, b_nrm, b_uv, b_idx, b_mat, b_tex, b_dfg, n_attr, attr_tab, attr_span, b_adat, b_atab, base_params, b_par, b_par_cache, load_ms, upload_ms, blas_plan, sun_i, sun_irr, sun_dir, sun_tan, flags, mat_keys, dims, shines, own_light, nslots, group, light_ids, ambient, haze, haze_dist })
}
