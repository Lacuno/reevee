//! From the list of steps to Metal: tidies it up, puts materials of one shape together and writes one function for each shape (`compile`).
//! In: all graphs of the scene. Out: the text of the functions and the table of their numbers.
use super::*;

impl Prog {
    /// Drops operations nothing reads (folding leaves some behind).
    pub(super) fn prune(&mut self) {
        for s in &mut self.subs {
            s.prune();
        }
        let mut live = vec![false; self.code.len()];
        let mark = |a: &Arg, live: &mut Vec<bool>| {
            if let Arg::Reg(i, _) = a {
                live[*i] = true
            }
        };
        self.out.iter().for_each(|a| mark(a, &mut live));
        for i in (0..self.code.len()).rev() {
            if live[i] {
                self.code[i].args.iter().for_each(|a| mark(a, &mut live));
            }
        }
        let mut to = vec![0; live.len()];
        let mut n = 0;
        for i in 0..live.len() {
            to[i] = n;
            n += live[i] as usize;
        }
        let mut k = 0;
        self.code.retain(|_| {
            k += 1;
            live[k - 1]
        });
        for a in self.code.iter_mut().flat_map(|c| c.args.iter_mut()).chain(self.out.iter_mut()) {
            if let Arg::Reg(i, _) = a {
                *i = to[*i];
            }
        }
        // the programs of bumps and pictures that are gone
        let mut used: Vec<usize> = vec![];
        for k in self.code.iter().filter_map(|c| c.sub) {
            if !used.contains(&k) {
                used.push(k);
            }
        }
        let subs = std::mem::take(&mut self.subs);
        self.subs = used.iter().map(|&i| subs[i].clone()).collect();
        for c in &mut self.code {
            if let Some(s) = &mut c.sub {
                *s = used.iter().position(|u| u == s).unwrap();
            }
        }
    }

    /// Whether the result is the same at every point (the view distance apart: the light cache passes 0).
    fn uniform(&self) -> bool {
        self.subs.is_empty() && self.code.iter().all(|c| !c.ctx || c.f == "zn_normal" || c.f == "zn_view_distance")
    }

    /// Nothing but `behind` = 1.
    fn invisible(&self) -> bool {
        let is = |k: usize, x: f32| self.out[k].fixed().is_some_and(|v| v[..if self.out[k].ty() == Ty::F { 1 } else { 3 }].iter().all(|q| *q == x));
        is(1, 0.0) && is(8, 0.0) && is(9, 0.0) && is(11, 0.0) && is(12, 1.0)
    }

    /// For every one of `constants` whether it goes into a bump or a normal map and nowhere else. The light passes take every surface as smooth (`ZnCtx.bump` is false
    /// there: `zn_bump` gives its third argument back, `zn_normal_map` the plain normal), so the stored light is the same to the bit whatever these are.
    fn only_bumps(&self) -> Vec<bool> {
        let reads = |c: &Instr, i: usize| match &c.f[..] { "zn_bump" => i == 2, "zn_normal_map" => false, _ => true };
        let mut live = vec![false; self.code.len()];
        let mark = |a: &Arg, live: &mut Vec<bool>| if let Arg::Reg(i, _) = a { live[*i] = true };
        self.out.iter().for_each(|a| mark(a, &mut live));
        for i in (0..self.code.len()).rev() {
            if live[i] { self.code[i].args.iter().enumerate().filter(|x| reads(&self.code[i], x.0)).for_each(|(_, a)| mark(a, &mut live)); }
        }
        let mut v = vec![]; // (in the order of `constants`)
        for (i, s) in self.subs.iter().enumerate() {
            v.resize(v.len() + s.constants().len(), !self.code.iter().zip(&live).any(|(c, l)| *l && c.sub == Some(i) && c.f != "zn_bump"));
        }
        for (c, l) in self.code.iter().zip(&live) {
            v.extend(c.args.iter().enumerate().filter(|a| matches!(a.1, Arg::Const { .. })).map(|(i, _)| !l || !reads(c, i)));
        }
        v.resize(v.len() + self.out.iter().filter(|a| matches!(a, Arg::Const { .. })).count(), false);
        v
    }

    /// Every constant in a fixed order, the height programs first.
    pub(super) fn constants(&self) -> Vec<&Arg> {
        let mut v: Vec<&Arg> = self.subs.iter().flat_map(|s| s.constants()).collect();
        v.extend(self.code.iter().flat_map(|c| c.args.iter()).chain(self.out.iter()).filter(|a| matches!(a, Arg::Const { .. })));
        v
    }

    /// The program without its constants' values: materials with equal shapes share a function.
    pub fn shape(&self) -> String {
        let mut s = String::new();
        for p in &self.subs {
            let _ = write!(s, "{{{}}}", p.shape());
        }
        let arg = |a: &Arg| match a {
            Arg::Reg(i, _) => format!("r{i}"),
            Arg::Const { ty, .. } => format!("{ty:?}"),
        };
        for c in &self.code {
            let _ = write!(s, "{}({}){:?};", c.f, c.args.iter().map(arg).collect::<Vec<_>>().join(","), c.sub);
        }
        let _ = write!(s, "={}", self.out.iter().map(arg).collect::<Vec<_>>().join(","));
        s
    }

    /// The body as Metal; `lit` gives the text of the next constant.
    /// (`sub`: a program that a bump or a picture evaluates at places of its own; it returns one value)
    fn metal(&self, lit: &mut dyn FnMut(&Arg) -> String, name: &str, sub: bool) -> (String, String) {
        let mut pre = String::new();
        for (k, sub) in self.subs.iter().enumerate() {
            let (p, body) = sub.metal(lit, &format!("{name}h{k}"), true);
            let _ = write!(pre, "{p}static {} {name}h{k}(thread const ZnCtx& c, constant float4* P) {{\n{body}}}\n", sub.out[0].ty().metal());
        }
        let mut s = String::new();
        let mut arg = |a: &Arg| match a {
            Arg::Reg(i, _) => format!("v{i}"),
            c => lit(c),
        };
        for (i, c) in self.code.iter().enumerate() {
            let args: Vec<String> = c.args.iter().map(&mut arg).collect();
            if let Some(k) = c.sub {
                let h = format!("{name}h{k}");
                if c.f.starts_with("zn_axis") {
                    // how the picture's coordinate changes along one axis of the pixel's footprint
                    let (v, w) = (&args[0], format!("c.w{}", &c.f[7..8]));
                    let _ = if c.f.ends_with("_bent") {
                        writeln!(s, "  float3 v{i} = zn_smaller({h}(zn_moved(c, {w} * 0.125f), P) - {v}, {v} - {h}(zn_moved(c, {w} * -0.125f), P)) * (8.0f * ZN_IMAGE_WIDTH * {});", args[1])
                    } else {
                        writeln!(s, "  float3 v{i} = ({h}(zn_moved(c, {w}), P) - {v}) * (ZN_IMAGE_WIDTH * {});", args[1])
                    };
                    continue;
                }
                let _ = write!(
                    s,
                    "  float3 v{i} = {n};\n  if (c.bump && {st} > 0.0f) {{\n    ZnStep b = zn_bump_step(c);\n    float4 h = float4({h}(zn_moved(c, b.e1), P), {h}(zn_moved(c, -b.e1), P), {h}(zn_moved(c, b.e2), P), {h}(zn_moved(c, -b.e2), P));\n    v{i} = zn_bump(b, h, {st}, {d}, {n});\n  }}\n",
                    st = args[0],
                    d = args[1],
                    n = args[2]
                );
                continue;
            }
            let all = c.ctx.then(|| "c".to_string()).into_iter().chain(args).collect::<Vec<_>>().join(", ");
            let _ = writeln!(s, "  {} v{i} = {}({all});", c.ret.metal(), c.f);
        }
        let outs: Vec<String> = self.out.iter().map(&mut arg).collect();
        if sub {
            let _ = writeln!(s, "  return {};", outs[0]);
        } else {
            s.push_str("  ZnSurface s;\n");
            for ((field, _), v) in FIELDS.iter().zip(outs) {
                let _ = writeln!(s, "  s.{field} = {v};");
            }
            s.push_str("  return s;\n");
        }
        (pre, s)
    }
}

/// Folds an operation whose result is known: constants, and factors of 0 and 1 (most glow drivers are 0 all film long).
pub(super) fn simplify(name: &str, a: &[Arg], ret: Ty) -> Option<Arg> {
    let is = |i: usize, x: f32| a.get(i).and_then(|q| q.fixed()).is_some_and(|v| v[..if a[i].ty() == Ty::F { 1 } else { 3 }].iter().all(|q| *q == x));
    let zero = || Arg::Const { v: [0.0, 0.0, 0.0, 1.0], ty: ret, key: None };
    match name {
        "zn_mul" | "zn_vmul" | "zn_vscale" if is(0, 0.0) || is(1, 0.0) => return Some(zero()),
        "zn_mul" | "zn_vmul" if is(0, 1.0) => return Some(a[1].clone()),
        "zn_mul" | "zn_vmul" | "zn_vscale" if is(1, 1.0) => return Some(a[0].clone()),
        "zn_add" | "zn_vadd" if is(0, 0.0) => return Some(a[1].clone()),
        "zn_add" | "zn_vadd" | "zn_sub" | "zn_vsub" if is(1, 0.0) => return Some(a[0].clone()),
        "zn_mix" | "zn_mix_vector" | "zn_mix_float" if is(0, 0.0) => return Some(a[1].clone()),
        "zn_mix" | "zn_mix_vector" | "zn_mix_float" if is(0, 1.0) => return Some(a[2].clone()),
        n if n.starts_with("zn_mix_") && is(0, 0.0) => return Some(a[1].clone()),
        _ => {}
    }
    if a.is_empty() {
        return None;
    }
    let v: Vec<[f32; 4]> = a.iter().map(|x| x.fixed()).collect::<Option<_>>()?;
    let x = v[0][0];
    let y = v.get(1).map_or(0.0, |y| y[0]);
    let r = match name {
        "zn_add" => x + y,
        "zn_sub" => x - y,
        "zn_mul" => x * y,
        "zn_div" if y != 0.0 => x / y,
        "zn_muladd" => x * y + v[2][0],
        "zn_min" => x.min(y),
        "zn_max" => x.max(y),
        "zn_floor" => x.floor(),
        "zn_exp" => x.exp(),
        "zn_clamp01" => x.clamp(0.0, 1.0),
        "zn_less" => (x < y) as u8 as f32,
        "zn_greater" => (x > y) as u8 as f32,
        "zn_f2v" | "zn_f2c" => return Some(Arg::Const { v: [x, x, x, 1.0], ty: ret, key: None }),
        "zn_c2v" | "zn_v2c" => return Some(Arg::Const { v: [x, v[0][1], v[0][2], 1.0], ty: ret, key: None }),
        "zn_vscale" => return Some(Arg::Const { v: [x * y, v[0][1] * y, v[0][2] * y, 1.0], ty: ret, key: None }),
        "zn_vmul" => return Some(Arg::Const { v: [x * y, v[0][1] * v[1][1], v[0][2] * v[1][2], 1.0], ty: ret, key: None }),
        "zn_vadd" => return Some(Arg::Const { v: [x + y, v[0][1] + v[1][1], v[0][2] + v[1][2], 1.0], ty: ret, key: None }),
        _ => return None,
    };
    Some(Arg::Const { v: [r, r, r, 1.0], ty: ret, key: None })
}

fn literal(v: [f32; 4], ty: Ty) -> String {
    let x = |a: f32| format!("{a:e}f");
    match ty {
        Ty::F => x(v[0]),
        Ty::V => format!("float3({}, {}, {})", x(v[0]), x(v[1]), x(v[2])),
        Ty::C => format!("float4({}, {}, {}, {})", x(v[0]), x(v[1]), x(v[2]), x(v[3])),
    }
}

/// Whether a graph reads pictures, or has a bump whose height reads an attribute: then the shading point carries what that needs.
fn needs_slopes(g: &Value) -> bool {
    let list = |k: &str| g[k].as_array().map_or(&[][..], |a| &a[..]);
    let kind = |id: &Value| list("nodes").iter().find(|n| n["id"] == *id).and_then(|n| n["type"].as_str()).unwrap_or("");
    if list("nodes").iter().any(|n| matches!(n["type"].as_str(), Some("ShaderNodeTexImage" | "ShaderNodeNormalMap"))) {
        return true;
    }
    let (mut todo, mut seen): (Vec<&Value>, Vec<&Value>) = (list("links").iter().filter(|l| l[3] == "Height" && kind(&l[2]) == "ShaderNodeBump").map(|l| &l[0]).collect(), vec![]);
    while let Some(id) = todo.pop() {
        if seen.contains(&id) {
            continue;
        }
        if matches!(kind(id), "ShaderNodeAttribute" | "ShaderNodeUVMap") {
            return true;
        }
        seen.push(id);
        todo.extend(list("links").iter().filter(|l| l[2] == *id).map(|l| &l[0]));
    }
    false
}

/// Compiles all materials of a scene. The error lists every material that failed, not only the first.
pub fn compile(inputs: &[Input]) -> Result<Compiled, String> {
    compile_with(inputs, MAX_ATTR)
}

/// The same for a ZN_MAX_ATTR other than the default (up to 8).
pub fn compile_with(inputs: &[Input], max_attr: usize) -> Result<Compiled, String> {
    let (mut materials, mut progs, mut bad) = (vec![], vec![], vec![]);
    let slopes = inputs.iter().any(|i| needs_slopes(i.graph));
    for i in inputs {
        let r = Lower::new(i.graph, &i.animated, max_attr, i.images, slopes).and_then(|mut l| {
            for k in &i.animated {
                let p: Vec<&str> = k.splitn(3, '/').collect();
                let ok = p.len() == 3 && l.nodes.get(p[0]).is_some_and(|n| match p[1] {
                    "in" => !n["in"][p[2]].is_null() || l.links.contains_key(&(p[0], p[2])),
                    "props" => !n["props"][p[2]].is_null(),
                    _ => false,
                });
                if !ok {
                    return Err(format!("the track changes '{k}', which the graph does not have"));
                }
                // a setting that is part of the code (an operation, a blend type) cannot change without a new compile
                if p[1] == "props" && p[2] != "value" {
                    return Err(format!("the track changes the setting '{k}'; only values can change per frame"));
                }
            }
            let (transparent, lobe) = l.run(i.graph)?;
            l.notes.sort();
            l.notes.dedup();
            Ok((l.prog, l.attributes, transparent, lobe, l.notes, (l.glass, l.absorb)))
        });
        match r {
            Ok((prog, attributes, transparent, lobe, notes, (glass, absorb))) => {
                materials.push(Material { name: i.name.into(), func: 0, param_offset: 0, attributes, slots: BTreeMap::new(), transparent, glass, absorb, clear: prog.out[6].fixed().is_none_or(|v| v[0] > 0.0), bump: prog.code.iter().any(|c| c.f == "zn_bump" || c.f == "zn_normal_map"), param_count: 0, invisible: prog.invisible(), uniform: prog.uniform(), lobe, idle: vec![], notes });
                progs.push(prog);
            }
            Err(e) => bad.push(format!("material {}: {e}", i.name)),
        }
    }
    if !bad.is_empty() {
        return Err(bad.join("\n"));
    }
    let mut groups: Vec<(String, Vec<usize>)> = vec![];
    for (i, p) in progs.iter().enumerate() {
        let s = p.shape();
        match groups.iter_mut().find(|g| g.0 == s) {
            Some(g) => g.1.push(i),
            None => groups.push((s, vec![i])),
        }
    }
    let mut source = String::new();
    let mut params: Vec<[f32; 4]> = vec![];
    let mut only_bump: Vec<bool> = vec![];
    for (func, (_, members)) in groups.iter().enumerate() {
        let consts: Vec<Vec<&Arg>> = members.iter().map(|&m| progs[m].constants()).collect();
        // which constants differ inside the group or are animated: those are parameters
        let mut slot: Vec<Option<usize>> = vec![];
        let mut n = 0;
        for k in 0..consts[0].len() {
            let same = consts.iter().all(|c| match (c[k], consts[0][k]) {
                (Arg::Const { v, ty, key: None }, Arg::Const { v: w, .. }) => {
                    let m = [1, 3, 4][*ty as usize];
                    v[..m].iter().zip(&w[..m]).all(|(a, b)| a.to_bits() == b.to_bits())
                }
                _ => false,
            });
            slot.push((!same).then_some(n));
            n += !same as usize;
        }
        for (&m, c) in members.iter().zip(&consts) {
            materials[m].func = func as u32;
            materials[m].param_offset = params.len() as u32;
            for ((a, s), d) in c.iter().zip(&slot).zip(progs[m].only_bumps()) {
                if let (Arg::Const { v, key, .. }, Some(_)) = (a, s) {
                    if let Some(key) = key {
                        materials[m].slots.entry(key.clone()).or_default().push(params.len() as u32);
                    }
                    params.push(*v);
                    only_bump.push(d);
                }
            }
            materials[m].param_count = params.len() as u32 - materials[m].param_offset;
            materials[m].idle = inputs[m].animated.iter().filter(|k| !materials[m].slots.contains_key(*k)).cloned().collect();
        }
        let mut k = 0;
        let mut lit = |a: &Arg| {
            let Arg::Const { v, ty, .. } = a else { unreachable!() };
            k += 1;
            match slot[k - 1] {
                Some(s) => format!("P[{s}]{}", [".x", ".xyz", ""][*ty as usize]),
                None => literal(*v, *ty),
            }
        };
        let name = format!("zn_m{func}");
        let (pre, body) = progs[members[0]].metal(&mut lit, &name, false);
        let list: Vec<&str> = members.iter().take(4).map(|&m| &materials[m].name[..]).collect();
        let _ = write!(source, "\n// {} material(s): {}\n{pre}static ZnSurface {name}(thread const ZnCtx& c, constant float4* P) {{\n{body}}}\n", members.len(), list.join(", "));
    }
    source.push_str("\n// P: the parameter buffer moved to the material's param_offset\nstatic ZnSurface zn_material(uint func, thread const ZnCtx& c, constant float4* P) {\n  switch (func) {\n");
    for i in 0..groups.len() {
        let _ = writeln!(source, "    case {i}: return zn_m{i}(c, P);");
    }
    source.push_str("  }\n  return zn_unset();\n}\n");
    // the part a shadow ray or an alpha test needs: the same code, of which only `behind` is read (the compiler drops the rest)
    source.push_str("static float3 zn_behind(uint func, thread const ZnCtx& c, constant float4* P) {\n  switch (func) {\n");
    for (i, g) in groups.iter().enumerate() {
        if g.1.iter().any(|&m| materials[m].transparent) {
            let _ = writeln!(source, "    case {i}: return zn_m{i}(c, P).behind;");
        }
    }
    source.push_str("  }\n  return float3(0.0f);\n}\n");
    if params.is_empty() {
        params.push([0.0; 4]);
        only_bump.push(false);
    }
    Ok(Compiled { source, defines: if slopes { "#define ZN_IMAGES 1\n" } else { "" }, materials, params, only_bump, progs, funcs: groups.len() })
}
