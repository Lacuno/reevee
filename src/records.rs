//! The scene's meshes, lamps, materials and tables as the kernels read them.
use crate::scene::{Scene, M4};
use glam::Vec3;
use crate::samples::*;
use crate::types::*;

/// 1 -> 4 midpoint split of every triangle, midpoints shared through an edge map (watertight).
pub(crate) fn subdivide(m: &mut crate::scene::Mesh) {
    use std::collections::HashMap;
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut idx = Vec::with_capacity(m.idx.len() * 4);
    let mut tmat = Vec::with_capacity(m.tmat.len() * 4);
    let ntri = m.idx.len() / 3;
    for t in 0..ntri {
        let v = [m.idx[t * 3], m.idx[t * 3 + 1], m.idx[t * 3 + 2]];
        let mut e = [0u32; 3];
        for k in 0..3 {
            let (a, b) = (v[k], v[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            e[k] = *mid.entry(key).or_insert_with(|| {
                let (pa, pb) = (Vec3::from(m.pos[a as usize]), Vec3::from(m.pos[b as usize]));
                let (na, nb) = (Vec3::from(m.nrm[a as usize]), Vec3::from(m.nrm[b as usize]));
                let (ua, ub) = (m.uv[a as usize], m.uv[b as usize]);
                m.pos.push(((pa + pb) * 0.5).into());
                m.nrm.push((na + nb).normalize_or(na).into());
                m.uv.push([(ua[0] + ub[0]) * 0.5, (ua[1] + ub[1]) * 0.5]);
                for at in m.attrs.iter_mut() {
                    for c in 0..at.comps {
                        at.data.push((at.data[a as usize * at.comps + c] + at.data[b as usize * at.comps + c]) * 0.5);
                    }
                }
                (m.pos.len() - 1) as u32
            });
        }
        let s = m.tmat.get(t).copied().unwrap_or(0);
        idx.extend_from_slice(&[v[0], e[0], e[2], e[0], v[1], e[1], e[2], e[1], v[2], e[0], e[1], e[2]]);
        tmat.extend_from_slice(&[s, s, s, s]);
    }
    m.idx = idx;
    m.tmat = tmat;
}

/// A light (not the sun) with this frame's override, for the kernels. Units as measured (see the lights block).
/// `cutoff`: EEVEE's light threshold (0: none, the physical default). With it, the light fades to 0 at the influence
/// distance R = sqrt(power x max colour x 0.01 / threshold) m as (1 - (d/R)^4)^2, d the distance to the light's
/// centre: a law fitted to Blender 5.2.2's EEVEE renders (5 points, two lights,
/// within 0.2 %). For comparisons with an EEVEE picture only.
/// What the stored light sees of a lamp that throws no light on (`bounces` false): nothing, and the same nothing in every picture. (No shadow: the store would note it as "blocked"
/// nearly everywhere, and the picture asks fewer rays of such a lamp. Its place in the list stays taken, for lamps are known by their number.)
pub(crate) fn no_glight() -> GLight {
    GLight { c: [0.0, 0.0, -1000.0, 2.0], nl: [0.0, 0.0, -1.0, -2.0], p: [-1.0, 0.0, 0.0, 0.0], ..Default::default() }
}

pub(crate) fn make_glight(l: &crate::scene::LightDesc, ov: Option<&serde_json::Value>, slot: i32, cutoff: f32) -> GLight {
    let get_f = |k: &str| ov.and_then(|o| o.get(k)).and_then(|x| x.as_f64()).map(|x| x as f32);
    let m: M4 = ov.and_then(|o| o.get("matrix")).and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or(l.matrix);
    let col: [f32; 3] = ov.and_then(|o| o.get("color")).and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or(l.color);
    let en = get_f("energy").unwrap_or(l.energy);
    let vis = ov.and_then(|o| o.get("visible")).and_then(|x| x.as_bool()).unwrap_or(l.visible);
    let shadow = ov.and_then(|o| o.get("shadow")).and_then(|x| x.as_bool()).unwrap_or(l.shadow);
    let size: Vec<f32> = ov.and_then(|o| o.get("size")).and_then(|v| match v {
        serde_json::Value::Number(n) => Some(vec![n.as_f64()? as f32]),
        serde_json::Value::Array(a) => Some(a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()),
        _ => None,
    }).unwrap_or_else(|| l.size.clone());
    let spot: Vec<f32> = ov.and_then(|o| o.get("spot")).and_then(|v| serde_json::from_value(v.clone()).ok()).or_else(|| l.spot.clone()).unwrap_or_default();
    let kind = l.kind.to_ascii_uppercase();
    let shape = l.shape.as_deref().unwrap_or("SQUARE").to_ascii_uppercase();
    let (ax, ay, az) = (Vec3::new(m[0], m[4], m[8]), Vec3::new(m[1], m[5], m[9]), Vec3::new(m[2], m[6], m[10]));
    let nl = -az.normalize_or(Vec3::Z);
    let power = if vis { en } else { 0.0 };
    let mut g = GLight { c: [m[3], m[7], m[11], 0.0], p: [slot as f32, 0.0, 0.0, 0.0], ..Default::default() };
    g.u[3] = shadow as u32 as f32;
    if !l.bounces {
        g.p[0] = -2.0; // (shaders, `shade_simple`: not in the stored light)
    }
    g.nl = [nl.x, nl.y, nl.z, -2.0];
    let k;
    if kind == "AREA" {
        let sx = size.first().copied().unwrap_or(1.0);
        let sy = if shape == "RECTANGLE" || shape == "ELLIPSE" { size.get(1).copied().unwrap_or(sx) } else { sx };
        let (cx, cy) = (ax * (sx * 0.5), ay * (sy * 0.5));
        let disk = shape == "DISK" || shape == "ELLIPSE";
        let area = 4.0 * cx.length() * cy.length() * if disk { std::f32::consts::FRAC_PI_4 } else { 1.0 };
        g.c[3] = if disk { 1.0 } else { 0.0 };
        g.u[..3].copy_from_slice(&cx.to_array());
        g.v[..3].copy_from_slice(&cy.to_array());
        g.p[1] = area;
        g.nl[3] = if l.glossy { -3.0 } else { -2.0 };
        k = 1.0 / (std::f32::consts::PI * area.max(1e-8));
    } else {
        // POINT and SPOT: size = the sphere's radius
        g.c[3] = if kind == "SPOT" { 3.0 } else { 2.0 };
        g.v[3] = size.first().copied().unwrap_or(0.0).max(0.0);
        if kind == "SPOT" {
            // cone: the full angle spot[0]; blend spot[1] softens the edge over blend x (1 - cos half angle) in cos
            // (the blend's exact curve is not verified against Blender; the cone and the unit are)
            let half = spot.first().copied().unwrap_or(std::f32::consts::FRAC_PI_4) * 0.5;
            let ch = half.cos();
            g.nl[3] = ch;
            // (a stretched spot's cone is an ellipse: the lamp's scale along z over that along x and y)
            let (lx, ly, lz) = (ax.length(), ay.length(), az.length());
            if lx > 1e-8 && ly > 1e-8 && ((lx - lz).abs() > 1e-4 * lz || (ly - lz).abs() > 1e-4 * lz) {
                g.u[..3].copy_from_slice(&(ax * (lz / (lx * lx))).to_array());
                g.v[..3].copy_from_slice(&(ay * (lz / (ly * ly))).to_array());
            }
            g.rad[3] = spot.get(1).copied().unwrap_or(0.0).max(0.0) * (1.0 - ch);
        }
        k = 1.0 / (4.0 * std::f32::consts::PI);
    }
    for c in 0..3 {
        g.rad[c] = col[c] * power * k;
    }
    if cutoff > 0.0 {
        let mc = col.iter().cloned().fold(0f32, f32::max);
        g.p[3] = (en.max(0.0) * mc * 0.01 / cutoff).sqrt().max(1e-6);
    }
    g
}

/// A material for the kernels, and whether rays can pass through it. With a graph (`gr`: its compiled form and the attribute
/// table's columns) the record gives only the render settings: colours, closures, transparency and haze are the graph's.
pub(crate) fn make_gmat(sc: &Scene, m: &crate::scene::MaterialDesc, gr: Option<(&crate::graph::Material, &[String])>) -> (GMat, bool) {
        let ta = sc.tex_id(&m.alpha_tex);
        let tb = sc.tex_id(&m.base_color_tex);
        let mode = m.alpha_mode.as_deref().unwrap_or("OPAQUE").to_ascii_uppercase();
        let mut flags = 0;
        if m.backface_cull {
            flags |= MF_CULL;
        }
        // alpha: format v0's alpha_mode, or the export's render_method (DITHERED = hashed, BLENDED = blend)
        let mode = if m.alpha_mode.is_none() { if m.render_method.as_deref() == Some("BLENDED") { "BLEND".to_string() } else { "HASHED".to_string() } } else { mode };
        let has_alpha = (m.alpha < 0.999 || ta >= 0) && mode != "OPAQUE";
        if has_alpha {
            flags |= MF_ALPHA;
        }
        let sh_alpha = m.shadow_alpha.unwrap_or(m.alpha);
        if m.transparent_shadow && sh_alpha < 0.999 {
            flags |= MF_SH_ALPHA;
        }
        if m.haze {
            flags |= MF_HAZE;
        }
        let bc = |i: usize, d: f32| m.base_color.get(i).copied().unwrap_or(d);
        if ta >= 0 && ta == tb {
            flags |= MF_ALPHA_FROM_A;
        }
        let es = m.emission_strength;
        let g = GMat {
            base_color: [bc(0, 0.8), bc(1, 0.8), bc(2, 0.8), bc(3, 1.0)],
            specular: m.specular,
            sh_alpha,
            bsdf: m.bsdf_weight.unwrap_or(1.0),
            slot_rho: -1,
            slot_em: -1,
            emission: [m.emission[0] * es, m.emission[1] * es, m.emission[2] * es, 0.0],
            metallic: m.metallic,
            roughness: m.roughness.clamp(0.0, 1.0),
            ior: if m.ior > 1.0 { m.ior } else { 1.5 },
            transmission: m.transmission.clamp(0.0, 1.0),
            alpha: m.alpha,
            normal_strength: m.normal_strength,
            tex_base: tb,
            tex_metal: sc.tex_id(&m.metallic_tex),
            tex_rough: sc.tex_id(&m.roughness_tex),
            tex_normal: sc.tex_id(&m.normal_tex),
            tex_alpha: ta,
            tex_emission: sc.tex_id(&m.emission_tex),
            alpha_mode: match mode.as_str() {
                "CLIP" => 1,
                "BLEND" => 2,
                "HASHED" => 3,
                _ => 0,
            },
            flags,
            ..Default::default()
        };
        if let Some((c, cols)) = gr {
            let mut g = g;
            g.flags = flags & MF_CULL | MF_GRAPH | if c.clear { MF_CLEAR } else { 0 };
            if c.transparent {
                g.flags |= MF_ALPHA | if m.transparent_shadow { MF_SH_ALPHA } else { 0 };
            }
            // (alpha 0: nothing to see in any frame, `instances` gives the object no ray mask)
            g.alpha = if c.invisible { 0.0 } else { 1.0 };
            g.sh_alpha = g.alpha;
            g.alpha_mode = 2;
            (g.tex_base, g.tex_metal, g.tex_rough, g.tex_normal, g.tex_alpha, g.tex_emission) = (-1, -1, -1, -1, -1, -1);
            if c.invisible {
                g.emission = [0.0; 4];
            }
            (g.zfunc, g.zpar, g.zlobe) = (c.func, c.param_offset, c.lobe);
            g.zattr = std::array::from_fn(|k| c.attributes.get(k).and_then(|a| cols.iter().position(|x| x == a)).map_or(-1, |x| x as i32));
            g.flags |= match c.glass { 1 => MF_TINTED, 2 => MF_NO_MIRROR, _ => 0 };
            if c.absorb.iter().any(|&a| a > 0.0) {
                g.flags |= MF_ABSORB;
                g.base_color = [c.absorb[0], c.absorb[1], c.absorb[2], 1.0]; // (a graph's own colour is not read from here)
            }
            return (g, c.transparent);
        }
        (g, has_alpha || m.transmission > 0.0 || (flags & MF_SH_ALPHA) != 0)
}

pub fn shader_report(scenes: &[String]) -> Result<(), String> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
    let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    let mut seen: Vec<String> = vec![];
    let mut shapes: std::collections::BTreeMap<String, usize> = Default::default();
    for d in scenes {
        let sc = Scene::load(std::path::Path::new(d))?;
        let Some(g) = compile_graphs(&sc, false)? else { println!("{d}: no graphs"); continue };
        let n = seen.iter().position(|s| *s == g.source).unwrap_or_else(|| { seen.push(g.source.clone()); seen.len() - 1 });
        if n + 1 == seen.len() {
            let source = format!("{}{}\n{}", g.defines, crate::graph::NODES_METAL, g.source);
            device.newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(&source), None).map_err(|e| format!("{d}: the materials do not compile: {}", e.localizedDescription()))?;
        }
        for p in &g.progs {
            *shapes.entry(p.shape()).or_default() += 1;
        }
        println!("{d}: {} materials, {} functions, {} parameters, {} KB, program {n}; functions in all scenes so far: {}", g.materials.len(), g.funcs, g.params.len(), g.source.len() / 1024, shapes.len());
    }
    println!("{} scenes, {} different programs", scenes.len(), seen.len());
    Ok(())
}

/// The scene's graphs, compiled (None: the scene has none, or the records are asked for). A scene where only some materials
/// have a graph is an error: a record beside graphs would lose the haze and the patterns without a word.
pub(crate) fn compile_graphs(sc: &Scene, off: bool) -> Result<Option<crate::graph::Compiled>, String> {
    let ms = &sc.json.materials;
    if off || ms.iter().all(|m| m.graph.is_none()) {
        return Ok(None);
    }
    let bare: Vec<&str> = ms.iter().filter(|m| m.graph.is_none()).map(|m| m.name.as_str()).collect();
    if !bare.is_empty() {
        return Err(format!("materials without a graph beside others with one: {}", bare.join(", ")));
    }
    let mut keys: Vec<std::collections::BTreeSet<String>> = vec![Default::default(); ms.len()];
    for tr in &sc.tracks {
        for (mi, ov) in &tr.materials {
            if *mi >= ms.len() {
                return Err(format!("tracks.json, frame {}: material {mi} of {}", tr.frame, ms.len()));
            }
            if ov.get("graph").is_some_and(|g| !g.is_null()) {
                return Err(format!("tracks.json, frame {}: material '{}' changes its whole graph; only values (graph_set) can change per frame", tr.frame, ms[*mi].name));
            }
            keys[*mi].extend(ov.get("graph_set").and_then(|x| x.as_object()).into_iter().flatten().map(|(k, _)| k.clone()));
        }
    }
    let inputs: Vec<crate::graph::Input> = ms.iter().zip(keys).map(|(m, k)| crate::graph::Input { name: &m.name, graph: m.graph.as_ref().unwrap(), images: sc.textures.len(), animated: k.into_iter().collect() }).collect();
    crate::graph::compile(&inputs).map(Some).map_err(|e| format!("material graphs:\n{e}"))
}

/// The GGX lobe's directional albedo as (A, B): albedo = f0 A + B with Schlick's Fresnel, over NoV (x) and roughness (y),
/// 32 x 32 cell centres. Integrated by sampling the normal distribution (512 Hammersley points), with the shader's
/// alpha = roughness^2 and height-correlated Smith visibility.
pub(crate) fn dfg_table() -> Vec<[f32; 2]> {
    const N: usize = 32;
    const K: u32 = 512;
    let mut t = Vec::with_capacity(N * N);
    for y in 0..N {
        let rough = (y as f32 + 0.5) / N as f32;
        let a2 = (rough * rough).powi(2).max(1e-6);
        for x in 0..N {
            let nv = (x as f32 + 0.5) / N as f32;
            let v = Vec3::new((1.0 - nv * nv).sqrt(), 0.0, nv);
            let (mut a, mut b) = (0f64, 0f64);
            for i in 0..K {
                let (u1, u2) = ((i as f32 + 0.5) / K as f32, radical_inverse(i));
                let ch = ((1.0 - u1) / (1.0 + (a2 - 1.0) * u1)).sqrt();
                let sh = (1.0 - ch * ch).max(0.0).sqrt();
                let ph = std::f32::consts::TAU * u2;
                let h = Vec3::new(sh * ph.cos(), sh * ph.sin(), ch);
                let vh = v.dot(h);
                let nl = 2.0 * vh * h.z - v.z;
                if nl <= 0.0 || vh <= 0.0 {
                    continue;
                }
                let vis = 0.5 / (nl * (nv * nv * (1.0 - a2) + a2).sqrt() + nv * (nl * nl * (1.0 - a2) + a2).sqrt());
                let w = (4.0 * vis * nl * vh / h.z) as f64;
                let fc = (1.0 - vh).powi(5) as f64;
                a += w * (1.0 - fc);
                b += w * fc;
            }
            t.push([(a / K as f64) as f32, (b / K as f64) as f32]);
        }
    }
    t
}
