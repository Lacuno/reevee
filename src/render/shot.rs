//! The shot as a whole, once, before its first light: which objects it shows, the key stage (the middle frame) the light is worked out for, where the light's points lie, what moves,
//! and one tree for all objects that never change. In: the scene and the options. Out: `Shot`, and the trees. The same for every run of a shot, whichever frames are asked for.
use super::*;

/// The shot as a whole: its objects, where each stands at the key stage, and the light points' places.
pub(super) struct Shot {
    pub(super) inst_objs: Vec<usize>,
    pub(super) key_frame: i32,
    pub(super) key_state: Vec<ObjState>,
    pub(super) key_mesh: Vec<usize>,
    pub(super) src: Vec<usize>,
    pub(super) obj_meshes: Vec<Vec<usize>>,
    pub(super) pre: LayoutPre,
    pub(super) lay: CacheLayout,
    pub(super) total: usize,
    pub(super) ctri: Vec<[u32; 2]>,
    pub(super) b_ctri: Buf,
    pub(super) slot_mesh: Vec<usize>,
    pub(super) key_hidden: Vec<bool>,
    /// every object shows meshes with one and the same grid of points in the whole shot (an empty mesh in between counts as another)
    pub(super) one_grid: bool,
    pub(super) unmarked: Vec<bool>,
    pub(super) no_place: bool,
    pub(super) b_pts: Buf,
    pub(super) groups_of: Vec<(u32, u32, u32)>,
    pub(super) ngroups: usize,
    pub(super) k_of: std::collections::HashMap<usize, usize>,
    pub(super) rattles: Vec<bool>,
    pub(super) moves: Vec<bool>,
    pub(super) tie_marks: bool,
    pub(super) unsure: Vec<bool>,
    pub(super) places: Vec<(usize, usize, Vec<M4>)>,
    pub(super) together: Vec<[(usize, usize); 2]>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_shot(o: &Opts, sc: &Scene, gpu: &Gpu, gm: &mut Vec<GMesh>, b_gm: &Buf, base: &[ObjState], base_mats: &(Vec<GMat>, Vec<bool>), graphs: Option<&crate::graph::Compiled>, bend: Option<&crate::bend::Bend>,
                        dynamic: &[bool], (w, h): (u32, u32), state_of: &dyn Fn(&crate::scene::FrameTrack) -> Vec<ObjState>, nrm: &[[f32; 3]], nslots: usize) -> Result<Shot, String> {
    let j = &sc.json;
    let debug = |word: &str| o.debug.split(',').any(|d| d == word);
    let env_f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    let mem = |what: &str| crate::book::line(what, &gpu.device);
    // ---- The shot's instances (every object that shows a mesh in any frame, for the whole shot) and its key
    // stage (the middle frame of tracks.json). The cache of any frame = the key stage's cache, recomputed where the
    // frame differs from the key (a pure function of the frame's stage and the shot; see `cache_touch` in the shaders).
    let mut obj_meshes_all: Vec<std::collections::BTreeSet<usize>> = vec![Default::default(); j.objects.len()];
    for (oi, st) in base.iter().enumerate() {
        if let Some(m) = st.mesh {
            obj_meshes_all[oi].insert(m);
        }
    }
    for tr in &sc.tracks {
        for ov in &tr.objects {
            if let (Some(m), true) = (ov.mesh, ov.object < j.objects.len()) {
                obj_meshes_all[ov.object].insert(m);
            }
        }
    }
    let inst_objs: Vec<usize> = (0..j.objects.len()).filter(|&oi| obj_meshes_all[oi].iter().any(|&m| m < gm.len() && gm[m].tri_count > 0)).collect();
    let mut tframes: Vec<i32> = sc.tracks.iter().map(|t| t.frame).collect();
    tframes.sort_unstable();
    let Some(&key_frame) = tframes.get(tframes.len() / 2) else { return Err("tracks.json has no frames".into()) };
    let key_tr = sc.tracks.iter().find(|t| t.frame == key_frame).unwrap();
    let mut key_state = state_of(key_tr);
    let key_mesh: Vec<usize> = inst_objs.iter().map(|&oi| key_state[oi].mesh.filter(|&m| m < gm.len() && gm[m].tri_count > 0).unwrap_or_else(|| *obj_meshes_all[oi].iter().find(|&&m| m < gm.len() && gm[m].tri_count > 0).unwrap())).collect();
    for (k, &oi) in inst_objs.iter().enumerate() {
        if key_state[oi].mesh != Some(key_mesh[k]) {
            key_state[oi].mesh = Some(key_mesh[k]);
            key_state[oi].visible = false;
        }
    }
    // a mesh with the same triangles as the object's key mesh (a deformed copy) uses the key mesh's cache grid
    let mut src: Vec<usize> = (0..gm.len()).collect();
    for (k, &oi) in inst_objs.iter().enumerate() {
        let km = key_mesh[k];
        for &m in &obj_meshes_all[oi] {
            if m != km && m < gm.len() && src[m] == m && src[km] == km && gm[m].tri_count == gm[km].tri_count && gm[m].vtx_count == gm[km].vtx_count && sc.meshes[m].idx == sc.meshes[km].idx {
                src[m] = km;
            }
        }
    }
    let one_grid = inst_objs.iter().enumerate().all(|(k, &oi)| obj_meshes_all[oi].iter().all(|&m| m < gm.len() && src[m] == src[key_mesh[k]]));
    let obj_meshes: Vec<Vec<usize>> = inst_objs.iter().enumerate().map(|(k, &oi)| {
        let mut v = vec![key_mesh[k]];
        v.extend(obj_meshes_all[oi].iter().copied().filter(|&m| m != key_mesh[k] && m < gm.len() && gm[m].tri_count > 0));
        v
    }).collect();
    let mut uses: Vec<Vec<usize>> = vec![vec![]; gm.len()];
    for (k, &oi) in inst_objs.iter().enumerate() {
        for &m in &obj_meshes[k] {
            if src[m] == m {
                uses[m].push(oi);
            }
        }
    }
    mem("before layout");
    let lt = Instant::now();
    let mut texel = o.texel;
    let vtx_mean = debug("vtx-mean"); // the older rule
    // (what light can pass in any frame of the shot)
    let clear: Vec<bool> = base_mats.1.iter().enumerate().map(|(mi, t)| *t || base_mats.0[mi].transmission > 0.0 || mi < j.materials.len() && graphs.as_ref().is_some_and(|g| g.lets_through(mi))).collect();
    let culled: Vec<bool> = base_mats.0.iter().map(|m| m.flags & MF_CULL != 0).collect();
    let pre = layout_pre(&sc, nrm, &key_state, &inst_objs, &uses, &gm, o.subject_max, (w, h), &clear, &culled);
    let mut lay = make_layout(&pre, &gm, &src, &obj_meshes, texel, true, f32::MAX);
    for _ in 0..8 {
        if lay.total <= o.cache_budget {
            break;
        }
        texel *= (lay.total as f32 / o.cache_budget as f32).sqrt().max(1.1);
        lay = make_layout(&pre, &gm, &src, &obj_meshes, texel, true, f32::MAX);
    }
    // (the budget is met by the old rule for vertex meshes; the 0.3 to 0.5 M points of the new one come on top. Counted in, they made
    // one scene's cells 8.1 cm instead of 7.4, and the shifted points left dark dabs at the foot of a wall)
    if !vtx_mean {
        lay = make_layout(&pre, &gm, &src, &obj_meshes, texel, false, f32::MAX);
    }
    // No cell wider than a NEAR_CELL of the picture where a camera comes close (at 0.7 m, cells of 6.5 cm were 270 pixels), for
    // up to NEAR_POINTS points more
    // (on; the patches it brought in a window frame's chambers came from `bury_len` in the shaders. REEVEE_NEAR_CELL=0 turns it off)
    let near_cell = env_f("REEVEE_NEAR_CELL", 1.0 / 64.0);
    if near_cell > 0.0 {
        let (base, mut near) = (lay.total, near_cell);
        for _ in 0..12 {
            let l = make_layout(&pre, &gm, &src, &obj_meshes, texel, vtx_mean, near);
            if l.total <= base + NEAR_POINTS {
                eprintln!("cache: cells at most 1/{:.0} of the picture wide: {} points more", 1.0 / near, l.total - base);
                lay = l;
                break;
            }
            near *= 1.4;
        }
    }
    let lay = lay;
    let total = lay.total;
    crate::fit::check(&gpu.device, &crate::fit::Need {
        points: if o.no_cache { 0 } else { total },
        npass: 1 + o.bounces.max(1) as usize,
        nslots,
        placed: (0..key_mesh.len()).filter(|&k| !dynamic[inst_objs[k]]).map(|k| gm[key_mesh[k]].tri_count as usize).sum(),
        pixels: (w * h) as usize,
        tween: o.tween > 1,
        moving: dynamic.contains(&true),
        later: only_rects(j) && graphs.is_some(),
    })?;
    {
        let mut top: Vec<(u64, usize)> = key_mesh.iter().map(|&mi| (lay.block[mi] as u64, mi)).collect();
        top.sort_unstable_by(|a, b| b.cmp(a));
        eprintln!("cache: key stage = frame {key_frame}; subject box {:?}..{:?} m", pre.lo.to_array().map(|x| x.round()), pre.hi.to_array().map(|x| x.round()));
        eprintln!("cache: largest blocks {}", top.iter().take(4).map(|(n, mi)| format!("{}={}{}", sc.meshes[*mi].name, n, if lay.vertex_mode[*mi] { "v" } else { "" })).collect::<Vec<_>>().join(" "));
        eprintln!("cache texel near the subject: {:.1} cm", texel * 100.0);
        eprintln!(
            "cache layout: {} points ({} vertex-mode meshes of {}), {} open meshes with a back-side copy, {} closed shells turned inside out (their outside is cached), {} mesh variants on their key mesh's grid, {:.0} ms CPU",
            total,
            lay.vertex_mode.iter().filter(|&&v| v).count(),
            gm.len(),
            lay.two_sided.iter().filter(|&&v| v).count(),
            pre.flipped_shells,
            (0..gm.len()).filter(|&m| src[m] != m).count(),
            lt.elapsed().as_secs_f64() * 1e3
        );
    }
    for (mi, g) in gm.iter_mut().enumerate() {
        g.cache_vertex_mode = lay.vertex_mode[mi] as u32;
        g.cache_two_sided = lay.two_sided[mi] as u32;
        g.cache_half = if lay.two_sided[mi] { lay.block[mi] / 2 } else { 0 };
    }
    Gpu::write(&b_gm, &gm);
    // with the triangles' solids in the high bits (cache_place)
    let ctri: Vec<[u32; 2]> = {
        let mut v = lay.ctri.clone();
        for (mi, g) in gm.iter().enumerate() {
            // (a deformed copy has its key mesh's marks, as it has its grid. It had none, so every second stage of the tape counted as open)
            for (t, &f) in pre.solid[src[mi]].iter().enumerate() {
                v[g.tri_off as usize + t][1] |= f;
            }
            for (t, _) in bend.iter().flat_map(|b| b.tris[mi].iter().enumerate()).filter(|x| *x.1) {
                v[g.tri_off as usize + t][1] |= 0x2000_0000;
            }
        }
        v
    };
    let b_ctri = gpu.buffer_from(&ctri);
    let slot_mesh: Vec<usize> = key_mesh.clone();
    // An object the key stage does not show: no camera was asked about its points there, so its key mesh has them looked at when it is shown, as
    // every other mesh has. (Seen in the one frame with such a mesh: its points copied their neighbours', streaks along the plaster's edge)
    let key_hidden: Vec<bool> = inst_objs.iter().map(|&oi| !key_state[oi].visible).collect();
    let unmarked = key_hidden.clone();
    // written object by object into the Metal buffer (as one list first, it cost 550 MB more for a moment)
    let no_place = debug("no-place");
    let b_pts = gpu.buffer(if o.no_cache { 16 } else { total * 16 });
    if !o.no_cache {
        for (k, &km) in key_mesh.iter().enumerate() {
            Gpu::write_at(&b_pts, lay.inst_base[k] as usize, &obj_points(&lay, &pre, &src, &gm, k, km, dynamic[inst_objs[k]] && !no_place, false));
        }
    }
    mem("points");
    let groups_of = rep_groups(&lay, &gm, &slot_mesh, env_f("REEVEE_REP_GROUP", REP_GROUP as f32) as u32);
    let ngroups = groups_of.len();
    let k_of: std::collections::HashMap<usize, usize> = inst_objs.iter().enumerate().map(|(k, &oi)| (oi, k)).collect();

    // objects that only rattle: over the whole shot no vertex is ever further than --cache-attach from its key place. The
    // light cache leaves them there. Decided per shot, not per frame: an object that travels further is followed from
    // its first millimetre, so nothing jumps when it passes the limit.
    let move_of = |k: usize, st: &ObjState| -> Option<f32> {
        let (oi, m) = (inst_objs[k], st.mesh?);
        if m >= gm.len() || src[m] != src[key_mesh[k]] {
            return None;
        }
        let (a, b, ma, mb) = (&sc.meshes[key_mesh[k]], &sc.meshes[m], &key_state[oi].matrix, &st.matrix);
        Some(a.pos.iter().zip(&b.pos).map(|(p, q)| (xf_point(ma, Vec3::from(*p)) - xf_point(mb, Vec3::from(*q))).length()).fold(0f32, f32::max))
    };
    let mut rattles = vec![!o.cache_full; inst_objs.len()];
    for tr in &sc.tracks {
        let st = state_of(tr);
        for ov in &tr.objects {
            if let Some(&k) = k_of.get(&ov.object) {
                rattles[k] = rattles[k] && (ov.mesh.is_none() && ov.matrix.is_none() || st[ov.object].mesh.is_none() || move_of(k, &st[ov.object]).is_some_and(|d| d <= o.cache_attach));
            }
        }
    }
    // (a picture that gives an object no place shows it at scene.json's, which may be far from the key stage's. The export leaves out what stands as in its first picture: that picture kept
    // the light of the key stage, where the thing lay elsewhere. Seen in lists of pictures with jumps)
    for (k, &oi) in inst_objs.iter().enumerate() {
        if !rattles[k] || !dynamic[oi] {
            continue;
        }
        let left_out = sc.tracks.iter().any(|t| {
            let mut mine = t.objects.iter().filter(|ov| ov.object == oi).peekable();
            let shown = mine.clone().filter_map(|ov| ov.visible).last().unwrap_or(base[oi].visible);
            shown && (mine.peek().is_none() || mine.all(|ov| ov.mesh.is_none() && ov.matrix.is_none()))
        });
        rattles[k] = !left_out || base[oi].mesh.is_none() || move_of(k, &base[oi]).is_some_and(|d| d <= o.cache_attach);
    }

    // Objects that are ever in another place or shape than at the key stage (a change of material or visibility is none)
    let mut moves = vec![false; j.objects.len()];
    for tr in &sc.tracks {
        for ov in &tr.objects {
            if let Some(&k) = k_of.get(&ov.object) {
                let key = &key_state[ov.object];
                moves[ov.object] |= ov.matrix.is_some_and(|m| m != key.matrix) || ov.mesh.is_some_and(|m| m != key_mesh[k]);
            }
        }
    }
    // (an override in some frames only leaves the others at scene.json's place, so that is compared too)
    for &oi in &inst_objs {
        moves[oi] |= base[oi].mesh.is_some() && (base[oi].matrix != key_state[oi].matrix || base[oi].mesh != key_state[oi].mesh);
    }

    // their places over the whole shot, mesh by mesh: (object, mesh, places). An object is checked at every hit (`unsure`) only if it shares
    // a mesh with another one or has too many places to look at
    // (--debug tie-old: every hit is checked and the nearest wins to the last bit)
    let tie_marks = !debug("tie-old");
    let mut unsure = if tie_marks { moves.clone() } else { vec![true; moves.len()] };
    let mut places: Vec<(usize, usize, Vec<M4>)> = Vec::new();
    if tie_marks && !debug("tie-movers") {
        let mut users = vec![0u32; gm.len()];
        obj_meshes.iter().flatten().for_each(|&m| users[m] += 1);
        let mut budget = 1_500_000usize;
        for (k, &oi) in inst_objs.iter().enumerate().filter(|x| moves[*x.1]) {
            let mut mine: Vec<(usize, usize, Vec<M4>)> = Vec::new();
            let mut add = |m: Option<usize>, x: &M4| {
                let Some(m) = m.filter(|&m| m < gm.len() && gm[m].tri_count > 0) else { return };
                match mine.iter_mut().find(|p| p.1 == m) {
                    Some(p) => if !p.2.contains(x) { p.2.push(*x) },
                    None => mine.push((oi, m, vec![*x])),
                }
            };
            add(Some(key_mesh[k]), &key_state[oi].matrix);
            add(base[oi].mesh, &base[oi].matrix);
            for ov in sc.tracks.iter().flat_map(|t| &t.objects).filter(|ov| ov.object == oi) {
                add(ov.mesh.or(base[oi].mesh), &ov.matrix.unwrap_or(base[oi].matrix));
            }
            let n: usize = mine.iter().map(|p| gm[p.1].tri_count as usize * p.2.len()).sum();
            if n <= budget && mine.iter().all(|p| users[p.1] == 1) {
                budget -= n;
                unsure[oi] = false;
                places.extend(mine);
            }
        }
    }
    // which places are ever in the picture together (an object that only rattles is also seen by the light at its key place)
    let together: Vec<[(usize, usize); 2]> = {
        let mut set: std::collections::BTreeSet<[(usize, usize); 2]> = Default::default();
        let find = |oi: usize, m: Option<usize>, x: &M4| places.iter().position(|p| p.0 == oi && Some(p.1) == m).and_then(|a| places[a].2.iter().position(|y| y == x).map(|b| (a, b)));
        let movers: Vec<usize> = inst_objs.iter().copied().filter(|&oi| moves[oi] && !unsure[oi]).collect();
        let mut stage = |at: Vec<(usize, (usize, usize))>| {
            for (i, a) in at.iter().enumerate() {
                for b in &at[i + 1..] {
                    if a.0 != b.0 {
                        set.insert([a.1.min(b.1), a.1.max(b.1)]);
                    }
                }
            }
        };
        let of = |oi: usize, st: &ObjState| find(oi, st.mesh, &st.matrix).map(|x| (oi, x));
        if movers.len() > 1 {
            for tr in &sc.tracks {
                let st = state_of(tr);
                stage(movers.iter().flat_map(|&oi| [of(oi, &st[oi]), of(oi, &key_state[oi]).filter(|_| rattles[k_of[&oi]])]).flatten().collect());
            }
        }
        set.into_iter().collect()
    };
    Ok(Shot { inst_objs, key_frame, key_state, key_mesh, src, obj_meshes, pre, lay, total, ctri, b_ctri, slot_mesh, key_hidden, one_grid, unmarked, no_place, b_pts, groups_of, ngroups, k_of, rattles, moves, tie_marks, unsure, places, together })
}

/// One BLAS for each ray mask of the objects that never change (`gblas`; `whole`: the same with the faces that another object covers, for `cache_place` alone). Marks where faces of two objects coincide (tie.rs), in `tmat`.
/// Out: the BLASes, which objects lie in which, the marks on the GPU, the GPU's ms.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn merge_still(o: &Opts, sc: &Scene, gpu: &Gpu, gm: &[GMesh], idx: &[u32], tmat: &mut [u16], b_idx: &Buf, inst_objs: &[usize], key_state: &[ObjState], key_mesh: &[usize], k_of: &std::collections::HashMap<usize, usize>,
                          dynamic: &[bool], moves: &[bool], places: &[(usize, usize, Vec<M4>)], together: &[[(usize, usize); 2]], unsure: &[bool], tie_marks: bool, key_gi: &[GInst], key_descs: &[InstDesc], often: &[bool]) -> (Vec<Accel>, Vec<Accel>, Vec<(u32, Vec<usize>)>, Buf, f64) {
    let j = &sc.json;
    let debug = |word: &str| o.debug.split(',').any(|d| d == word);
    let mut groups: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
    for (k, &oi) in inst_objs.iter().enumerate() {
        if !dynamic[oi] && key_descs[k].mask != 0 && !often[k] {
            groups.entry(key_descs[k].mask).or_default().push(oi);
        }
    }
    let mut wpos: Vec<[f32; 3]> = Vec::new();
    let mut plans: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    for objs in groups.values() {
        let mut p = Vec::new();
        for &oi in objs {
            let mi = key_mesh[k_of[&oi]];
            let off = wpos.len();
            for v in &sc.meshes[mi].pos {
                wpos.push(xf_point(&key_state[oi].matrix, Vec3::from(*v)).into());
            }
            p.push((off, gm[mi].idx_off as usize, gm[mi].tri_count as usize));
        }
        plans.push(p);
    }
    // Where on which triangles a hit needs a second query (tie.rs), as bits 12-15 of their material slot. An object that moves is
    // not looked at: all its hits are checked (bit 30 of mat_count). Taken from the key stage and all of tracks.json: the same in any run.
    crate::prof::phase("coincident triangles");
    let tt = Instant::now();
    // (all their room at once: growing, a list is there twice)
    let count = |all: &mut dyn Iterator<Item = usize>| all.map(|k| sc.meshes[key_mesh[k]].idx.len() / 3).sum::<usize>();
    let still = count(&mut (0..inst_objs.len()).filter(|&k| tie_marks && !moves[inst_objs[k]]));
    let mut tris: Vec<[Vec3; 3]> = Vec::with_capacity(still);
    let mut at: Vec<u32> = Vec::with_capacity(still);
    // per triangle: its object, and its group's number + 1 if it may be left out of the rays' geometry (0: may not)
    let mut of: Vec<(u32, u32)> = Vec::with_capacity(still);
    let mut first_of: std::collections::HashMap<usize, usize> = Default::default();
    let solid = |k: usize| key_gi[k].mat_count & 0x8000_0000 == 0;
    for (k, &oi) in inst_objs.iter().enumerate() {
        if tie_marks && !moves[oi] {
            let m = &sc.meshes[key_mesh[k]];
            let g = groups.keys().position(|&x| x == key_descs[k].mask).filter(|_| !dynamic[oi] && solid(k) && !often[k]).map_or(0, |g| g as u32 + 1);
            first_of.insert(oi, tris.len());
            of.resize(tris.len() + m.idx.len() / 3, (k as u32, g));
            let p: Vec<Vec3> = m.pos.iter().map(|v| xf_point(&key_state[oi].matrix, Vec3::from(*v))).collect();
            tris.extend(m.idx.chunks_exact(3).map(|t| [p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]]));
            at.extend((0..m.idx.len() as u32 / 3).map(|t| gm[key_mesh[k]].tri_off + t));
        }
    }
    if std::env::var("REEVEE_TIE_LIST").is_ok() {
        places.iter().enumerate().for_each(|(i, p)| eprintln!("  mover {i} = {} ({})", j.objects[p.0].name, sc.meshes[p.1].name));
    }
    let movers: Vec<crate::tie::Mover> = places.iter().map(|(_, mi, ms)| {
        let m = &sc.meshes[*mi];
        at.extend((0..gm[*mi].tri_count).map(|t| gm[*mi].tri_off + t));
        let square = |x: &M4| mat3_of(x).transpose() * mat3_of(x);
        crate::tie::Mover {
            poses: ms.iter().map(|x| {
                let p: Vec<Vec3> = m.pos.iter().map(|v| xf_point(x, Vec3::from(*v))).collect();
                m.idx.chunks_exact(3).map(|t| [p[t[0] as usize], p[t[1] as usize], p[t[2] as usize]]).collect()
            }).collect(),
            rigid: ms.iter().all(|x| square(x).abs_diff_eq(square(&ms[0]), 1e-5)),
        }
    }).collect();
    let mut seen = vec![false; tmat.len()];
    if std::env::var("REEVEE_TIE_LIST").is_ok() {
        inst_objs.iter().enumerate().for_each(|(k, &oi)| eprintln!("  #{k} {}", j.objects[oi].name));
    }
    let mut found = crate::tie::marks(&tris, &of, !debug("tie-keep"), &movers, &together);
    drop((tris, of, movers));
    let marks = &found.slot;
    let mut tcells = vec![0u32; tmat.len()];
    for ((&m, &t), &c) in marks.iter().zip(&at).zip(&found.cells) {
        // (a mesh that several objects show: the widest rim, and marked as a whole if one of them is)
        let v = &mut tmat[t as usize];
        let old = if seen[t as usize] { *v } else { 0x7000 };
        tcells[t as usize] = if seen[t as usize] { 0 } else { c };
        seen[t as usize] = true;
        *v = (*v & 0xfff) | (old & 0x7000).min(m & 0x7000) | ((old | m) & 0x8000);
    }
    // behind the slots, from the next word on: a word per triangle (tie::Marks::cells), then the cells' bits
    let b_tmat = gpu.buffer(tmat.len() * 2 + (tcells.len() + found.bits.len()) * 4);
    Gpu::write(&b_tmat, &tmat);
    Gpu::write_at(&b_tmat, tmat.len() / 2, &tcells);
    Gpu::write_at(&b_tmat, tmat.len() / 2 + tcells.len(), &found.bits);
    // the covered faces: triangles without an area in the merged geometry, so that the others keep their numbers
    drop((at, tcells));
    (found.slot, found.cells) = Default::default();
    let mut widx: Vec<u32> = Vec::with_capacity(3 * count(&mut (0..inst_objs.len()).filter(|&k| !dynamic[inst_objs[k]] && key_descs[k].mask != 0 && !often[k])));
    let mut cut: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    for (objs, p) in groups.values().zip(&plans) {
        cut.push(objs.iter().zip(p).map(|(oi, &(off, i0, n))| {
            let at = widx.len();
            widx.extend_from_slice(&idx[i0..i0 + n * 3]);
            for t in 0..n {
                if first_of.get(oi).is_some_and(|f| found.gone[f + t]) {
                    widx[at + t * 3 + 1] = widx[at + t * 3];
                    widx[at + t * 3 + 2] = widx[at + t * 3];
                }
            }
            (off, at, n)
        }).collect());
    }
    eprintln!("coincident: {} faces covered by another object's are left out; {} of {} still triangles marked ({} touching pairs, {} KB of cells), {} moving objects ({} places) looked at, {} checked always, {:.0} ms CPU", found.gone.iter().filter(|&&g| g).count(), found.marked, still, found.pairs, found.bits.len() / 256, inst_objs.iter().filter(|&&oi| moves[oi] && !unsure[oi]).count(), places.iter().map(|p| p.2.len()).sum::<usize>(), inst_objs.iter().filter(|&&oi| unsure[oi]).count(), tt.elapsed().as_secs_f64() * 1e3);
    crate::prof::phase("lights and stage tables");
    let bw = gpu.buffer_from(&wpos);
    let bi = gpu.buffer_from(&widx);
    drop((wpos, widx));
    let (gb, gms) = gpu.build_blas_groups(&bw, &bi, &cut, true);
    drop(bi);
    // A group without a covered face is the same with and without them
    let full: Vec<bool> = groups.values().map(|objs| !objs.iter().any(|oi| first_of.get(oi).is_some_and(|&f| (0..gm[key_mesh[k_of[oi]]].tri_count as usize).any(|t| found.gone[f + t])))).collect();
    let (mut more, _) = gpu.build_blas_groups(&bw, &b_idx, &plans.iter().zip(&full).filter(|x| !x.1).map(|x| x.0.clone()).collect::<Vec<_>>(), false);
    let whole: Vec<Accel> = full.iter().zip(&gb).map(|(&f, g)| if f { g.clone() } else { more.remove(0) }).collect();
    eprintln!("static objects merged: {} objects into {} BLAS (by ray mask), {:.1} ms GPU", groups.values().map(|v| v.len()).sum::<usize>(), gb.len(), gms);
    (gb, whole, groups.into_iter().collect::<Vec<_>>(), b_tmat, gms)
}

/// A mesh's own structure only where an object that moves or changes shows it (`alone`: this object does): the others are in the merged ones alone, and get the first of
/// those as a stand-in that no ray asks for. `obj_meshes`: per object the meshes it shows in the shot. Out: one structure a mesh, and the GPU's ms.
#[allow(clippy::too_many_arguments)]
pub(super) fn own_structures(gpu: &Gpu, gm: &[GMesh], blas_plan: &[(usize, usize, usize)], b_pos: &Buf, b_idx: &Buf, gblas: &[Accel], alone: impl Fn(usize) -> bool, obj_meshes: &[Vec<usize>]) -> (Vec<Accel>, f64) {
    let mut own = vec![gblas.is_empty(); gm.len()];
    (0..obj_meshes.len()).filter(|&k| alone(k)).for_each(|k| obj_meshes[k].iter().for_each(|&m| own[m] = true));
    let (made, ms) = gpu.build_blas(b_pos, b_idx, &blas_plan.iter().zip(&own).filter(|x| *x.1).map(|x| *x.0).collect::<Vec<_>>());
    let mut made = made.into_iter();
    (own.iter().map(|&o| if o { made.next().unwrap() } else { gblas[0].clone() }).collect(), ms)
}
