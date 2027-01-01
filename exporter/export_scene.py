# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes a Blender scene as a folder that Reevee renders. Meant for Blender 5.2; see docs/BLENDER.md.

  blender -b FILE.blend -P export_scene.py -- --out DIR [--frames A-B] [--camera NAME]
                                              [--samples N] [--sky-width 2048]

The scene is read through a render engine of our own that draws nothing. That way Blender hands over exactly what it
would render: render visibility, render subdivision levels, instances, and every frame in order.
"""
import contextlib
import json
import math
import os
import re
import shlex
import sys
import time
import traceback

import bpy
import mathutils

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rv_geometry  # noqa: E402
import rv_materials  # noqa: E402
import rv_nodes  # noqa: E402
import rv_world  # noqa: E402

SHAPES = ("MESH", "CURVE", "FONT", "SURFACE", "META")
SILENT = ("EMPTY", "CAMERA", "ARMATURE", "LATTICE", "SPEAKER", "LIGHT_PROBE")
MANY = 400                    # above this many objects one material is not split up for each object any more


def r6(x):
    return round(float(x), 6)


def mat16(m):
    return [round(float(m[i][j]), 7) for i in range(4) for j in range(4)]


class Report:
    """What could not be taken over: message -> the objects or materials it concerns."""

    def __init__(self):
        self.d, self.shown = {}, set()

    def note(self, who, text):
        self.d.setdefault(text, {})[who] = 1

    def lines(self, new=False):
        out = []
        for text, who in self.d.items():
            if new and text in self.shown:
                continue
            self.shown.add(text)
            w = list(who)
            kind = {x.split(" ", 1)[0] for x in w}
            if len(w) > 1 and len(kind) == 1 and " " in w[0]:    # "materials A, B" instead of "material A, material B"
                w = [w[0].split(" ", 1)[0] + "s " + w[0].split(" ", 1)[1]] + [x.split(" ", 1)[1] for x in w[1:]]
            out.append(f"- {', '.join(w[:4])}{f' and {len(w) - 4} more' if len(w) > 4 else ''}: {text}")
        return out


def arguments():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    o = {"--out": None, "--frames": None, "--camera": None, "--samples": "16", "--sky-width": "2048"}
    while a:
        k = a.pop(0)
        if k not in o or not a:
            raise SystemExit(f"Unknown or incomplete option {k}. Options: {', '.join(o)}")
        o[k] = a.pop(0)
    if not o["--out"]:
        raise SystemExit("Where to? Add  -- --out FOLDER")
    for k in ("--samples", "--sky-width"):
        if not o[k].isdigit() or int(o[k]) < 1:
            raise SystemExit(f"{k}: a whole number above 0")
    return o


def frame_list(sc, text):
    if text is None:
        return list(range(sc.frame_start, sc.frame_end + 1, sc.frame_step))
    m = re.fullmatch(r"(-?\d+)(?:-(-?\d+))?", text)
    if not m or (m[2] and int(m[2]) < int(m[1])):
        raise SystemExit(f"--frames {text}: write 1-100 or 42")
    return list(range(int(m[1]), int(m[2] or m[1]) + 1))


class Export:
    def __init__(self, o):
        self.sc, self.out, self.rep = bpy.context.scene, os.path.abspath(os.path.expanduser(o["--out"])), Report()
        self.o, self.frames, self.t0 = o, frame_list(self.sc, o["--frames"]), time.time()
        if not self.frames:
            raise SystemExit("The scene's frame range is empty.")
        self.error, self.done = None, False
        self.deep = {}                                         # orthographic cameras: how far from them most objects are
        self.at = "the scene's settings"                       # what is being read, for the message if it fails
        self.geo = self.images = None
        self.objects, self.lights = {}, {}                     # key -> {"base": .., "frames": {frame: state}}
        self.cams = {}
        self.mats, self.mat_index, self.mat_src, self.mat_tracks = [], {}, [], {}
        self.records, self.reads, self.many = {}, {}, set()
        self.sigs, self.sources = {}, {}
        if o["--camera"]:
            c = bpy.data.objects.get(o["--camera"])
            if c is None or c.type != "CAMERA":
                raise SystemExit(f"No camera '{o['--camera']}'. Cameras: {', '.join(x.name for x in bpy.data.objects if x.type == 'CAMERA') or 'none'}")
        elif self.sc.camera is None and not any(m.camera for m in self.sc.timeline_markers):
            raise SystemExit("The scene has no camera. Add one, or name one with --camera.")

    # ---- before the frames: what is known from the scene alone
    def scan(self):
        sc, note = self.sc, self.rep.note
        for ob in sc.objects:
            if ob.hide_render:
                continue
            if ob.type not in SHAPES + SILENT + ("LIGHT",):
                note(f"object {ob.name}", f"{ob.type.replace('_', ' ').lower()} objects are not supported and left out")
            for ps in ob.particle_systems:
                if ps.settings.render_type == "PATH":
                    note(f"object {ob.name}", "hair is not supported and left out")
            if ob.type in SHAPES and (ob.is_holdout or ob.is_shadow_catcher):
                note(f"object {ob.name}", "holdout and shadow catcher are not supported: it is drawn as a normal object")
        if sc.render.use_motion_blur and len(self.frames) > 1:
            note("scene", "motion blur: only the camera's movement is blurred, not the objects'")
        if sc.render.pixel_aspect_x != sc.render.pixel_aspect_y:
            note("scene", "pixels that are not square are not supported")
        if sc.render.use_border:
            note("[setup] scene", "the render border is ignored: the whole picture is rendered")
        if sc.render.film_transparent:
            note("scene", "a transparent background is not supported: the sky is drawn")
        tree = getattr(sc, "compositing_node_group", None) or getattr(sc, "node_tree", None)
        if tree is not None and sc.render.use_compositing:
            note("[setup] scene", "compositing is not carried over")
        if sum(l.use for l in sc.view_layers) > 1:
            note("[setup] scene", "only the active view layer is exported")

    # ---- materials
    def variant(self, mat, ob, texspace, info):
        """Material and whatever of the object its nodes read -> a number in scene.json."""
        name = mat.name if mat else None
        reads = self.what_it_reads(mat, texspace, info)
        key = (name, texspace if "texspace" in reads else None)
        if "obj" in reads and name not in self.many:
            if sum(k[0] == name for k in self.mat_index) >= MANY:
                self.many.add(name)
                self.rep.note(f"material {name}", f"it differs from object to object (Object Info); after {MANY} objects the rest share one version")
            else:
                key += (repr(info),)
        if key not in self.mat_index:
            self.mat_index[key] = len(self.mats)
            rec = dict(self.record(mat, texspace, info))
            rec["name"] = (name or "no material") + (f" #{len(self.mats)}" if len(key) > 2 or key[1] else "")
            self.mats.append(rec)
            self.mat_src.append((name, texspace, info))
        return self.mat_index[key]

    def what_it_reads(self, mat, texspace, info):
        name = mat.name if mat else None
        if name not in self.reads:                             # the first look tells
            self.reads[name] = self.lower(mat, texspace, info)[1].reads
        return self.reads[name]

    def lower(self, mat, texspace, info):
        self.at = f"material '{mat.name}'" if mat else self.at
        note = lambda t: self.rep.note(f"material {mat.name if mat else '-'}", t)                             # noqa: E731
        flat, outs = rv_nodes.flatten(mat.node_tree) if mat and mat.node_tree else (rv_nodes.Flat(), {})
        low = rv_nodes.Lower(flat, note, texspace, info, self.images.index, bool(mat) and mat.name in self.moving)
        if outs:
            return low.material(outs), low, note
        c = tuple(mat.diffuse_color) if mat else (0.8, 0.8, 0.8, 1.0)
        K = lambda v: ("c", v, "VALUE")                                                                       # noqa: E731
        return low.surf(low.lit("Principled", ("c", list(c), "RGBA"), K(mat.metallic if mat else 0.0), K(mat.roughness if mat else 0.5)), K(1.0)), low, note

    def record(self, mat, texspace, info, again=False):
        """-> the fields for scene.json. again: read it anew, its values may have changed."""
        reads = self.what_it_reads(mat, texspace, info)
        key = (mat.name if mat else None, texspace if "texspace" in reads else None, repr(info) if "obj" in reads else None)
        if again or key not in self.records:
            got = self.make_record(mat, texspace, info)
            if again:
                return got
            self.records[key] = got
        return self.records[key]

    def make_record(self, mat, texspace, info):
        r, low, _ = self.lower(mat, texspace, info)
        rec = dict(graph=low.graph(r))
        if mat:
            rec.update(backface_cull=bool(mat.use_backface_culling), render_method=mat.surface_render_method,
                       transparent_shadow=bool(getattr(mat, "use_transparent_shadow", True)))
        return rec

    # ---- one frame
    def camera(self, dg, f):
        cam = bpy.data.objects[self.o["--camera"]] if self.o["--camera"] else None
        if cam is None:
            marks = [m for m in self.sc.timeline_markers if m.camera]
            before = [m for m in marks if m.frame <= f] or sorted(marks, key=lambda m: m.frame)[:1]
            cam = max(before, key=lambda m: m.frame).camera if before else self.sc.camera
        self.at = f"camera '{cam.name}'"
        ob = cam.evaluated_get(dg)
        cd, M = ob.data, ob.matrix_world.copy().normalized()
        d = dict(matrix=mat16(M), lens_mm=r6(cd.lens), sensor_width_mm=r6(cd.sensor_width), sensor_height_mm=r6(cd.sensor_height),
                 sensor_fit=cd.sensor_fit, shift_x=r6(cd.shift_x), shift_y=r6(cd.shift_y), clip_start=r6(cd.clip_start), clip_end=r6(cd.clip_end))
        if cd.type == "ORTHO":                                 # a very long lens from far away
            self.rep.note(f"camera {cam.name}", "an orthographic camera is drawn with a very long lens from far away")
            # (not farther than needed: from 1000 m and more a hit's place is too coarse, and the surfaces shade themselves in stripes)
            # its picture has the right size at the depth of most objects
            deep = self.deep.get(cam.name)
            if deep is None:
                z = M.col[2].to_3d()
                ds = sorted((M.translation - o.matrix_world @ (sum((mathutils.Vector(c) for c in o.bound_box), mathutils.Vector()) / 8)).dot(z) for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render)
                deep = self.deep[cam.name] = max(ds[len(ds) // 2], 0.0) if ds else 0.0
            far = max(min(60.0 * cd.ortho_scale, max(400.0, 8.0 * cd.ortho_scale)), 1.25 * deep) - deep
            back = M.copy()
            back.translation = M.translation + M.col[2].to_3d() * far
            # (a shift moves such a camera's parallel rays sideways: so does the camera itself, and at every depth; the lens of the stand-in would do it only at one)
            across, up = M.col[0].to_3d(), M.col[1].to_3d()
            back.translation += (across * cd.shift_x + up * cd.shift_y) * cd.ortho_scale
            fit = cd.sensor_height if cd.sensor_fit == "VERTICAL" else cd.sensor_width
            d.update(shift_x=0.0, shift_y=0.0, matrix=mat16(back), lens_mm=r6(fit * (far + deep) / cd.ortho_scale), clip_start=r6(far + cd.clip_start), clip_end=r6(far + cd.clip_end))
        elif cd.type != "PERSP":
            self.rep.note(f"camera {cam.name}", f"camera type {cd.type} is not supported: a normal lens is used")
        if cd.dof.use_dof and cd.type == "PERSP":
            dist, fo = cd.dof.focus_distance, cd.dof.focus_object
            if fo is not None:
                p = fo.evaluated_get(dg).matrix_world.translation
                dist = abs((p - M.translation).dot(M.col[2].to_3d()))
            d["dof"] = dict(use_dof=True, focus_distance=r6(dist), aperture_fstop=r6(cd.dof.aperture_fstop))
            if cd.dof.aperture_blades or abs(cd.dof.aperture_ratio - 1) > 1e-3:
                self.rep.note(f"camera {cam.name}", "depth of field: the aperture is round")
        return d

    def light(self, ob, M):
        ld, who = ob.data, f"light {ob.name}"
        col = list(ld.color)
        if getattr(ld, "use_temperature", False):
            col = [a * b for a, b in zip(col, ld.temperature_color)]
        en = ld.energy * 2.0 ** getattr(ld, "exposure", 0.0)
        if ld.use_nodes and ld.node_tree:
            em = [n for n in ld.node_tree.nodes if n.bl_idname == "ShaderNodeEmission"]
            if len(em) == 1 and not any(s.is_linked for s in em[0].inputs):
                k = em[0].inputs["Strength"].default_value
                col, en = [a * b for a, b in zip(col, em[0].inputs["Color"].default_value)], en * k
            elif ld.node_tree.nodes:
                self.rep.note(who, "a light with nodes shines evenly, without them")
        d = dict(name=ob.name, type=ld.type, color=[r6(x) for x in col], energy=r6(en), matrix=mat16(M), shadow=bool(ld.use_shadow), visible=True)
        if getattr(getattr(ld, "cycles", None), "max_bounces", 1024) == 0:      # Light > Max Bounces 0: its light is not thrown on by what it meets
            d["bounces"] = False
            if ld.type == "SUN":
                self.rep.note(who, "the sun's Max Bounces 0 is ignored: its light is thrown on")
        if ld.type == "SUN":
            d["angle"] = r6(ld.angle)
        elif ld.type == "AREA":
            d.update(shape=ld.shape, size=[r6(ld.size), r6(ld.size_y)], glossy=bool(ob.visible_glossy))
            if getattr(ld, "spread", math.pi) < math.pi - 1e-3:
                self.rep.note(who, "the area light's Spread is ignored: it shines to all sides of its front")
        else:
            d["size"] = r6(ld.shadow_soft_size)
            if ld.type == "SPOT":
                d["spot"] = [r6(ld.spot_size), r6(ld.spot_blend)]
        if any(abs(getattr(ld, k, 1.0) - 1) > 1e-4 for k in ("diffuse_factor", "specular_factor", "transmission_factor", "volume_factor")[:3]):
            self.rep.note(who, "the light's diffuse, glossy and transmission factors are ignored")
        return d

    def snapshot(self, dg, f):
        seen, lit, sig_now, drawn, curves = {}, {}, {}, [], []
        for inst in dg.object_instances:
            ob, typ = inst.object, inst.object.type
            if not inst.show_self or typ not in SHAPES + ("LIGHT",):
                continue
            key = ob.name
            if inst.is_instance:
                key = f"{inst.parent.name if inst.parent else '-'}/{ob.name}/{'.'.join(str(x) for x in inst.persistent_id if x != 2147483647)}"
            M = inst.matrix_world.copy()
            self.at = f"{'light' if typ == 'LIGHT' else 'object'} '{ob.name}'"
            if typ == "LIGHT":
                lit[key] = self.light(ob, M)
                continue
            data = (ob.data.as_pointer(), ob.name if typ != "MESH" else "")
            info = dict(random=round(inst.random_id / 2 ** 32, 6), location=tuple(r6(x) for x in M.translation), color=tuple(r6(x) for x in ob.color),
                        index=ob.pass_index, attrs={k: rv_nodes.plain(ob[k]) for k in ob.keys() if isinstance(ob[k], (int, float)) or hasattr(ob[k], "to_list")})
            slots = tuple((s.material.name if s.material else None) if s.link == "OBJECT" else 0 for s in ob.material_slots)
            if (data, slots) not in sig_now:
                sig_now[data, slots] = self.read_mesh(ob, key, slots)
            got = sig_now[data, slots]
            if got is None:
                continue
            mesh, names, texspace = got
            mats = [self.variant(self.eval_mats.get(n), ob, texspace, info) for n in names]
            (drawn if typ == "MESH" else curves).append((key, ob.name, tuple(mat16(M))))
            seen[key] = dict(mesh=mesh, matrix=mat16(M), materials=mats, visible=True, cast_shadow=bool(ob.visible_shadow), visible_camera=bool(ob.visible_camera))
        twice = {d[1:] for d in drawn}                         # Blender lists curves, text and metaballs a second time, as meshes
        for key, *what in curves:
            if tuple(what) in twice:
                del seen[key]
        for store, now in ((self.objects, seen), (self.lights, lit)):
            for k, st in now.items():
                store.setdefault(k, {})[f] = st

    def read_mesh(self, ob, key, slots):
        """-> (mesh number, material names, texture space) or None"""
        me = ob.data if ob.type == "MESH" else ob.to_mesh()
        try:
            if me is None or not len(me.polygons):
                return None
            mats = list(me.materials)
            if ob.material_slots:
                mats = [ob.material_slots[i].material if i < len(ob.material_slots) and ob.material_slots[i].link == "OBJECT" else (mats[i] if i < len(mats) else None)
                        for i in range(max(len(mats), len(ob.material_slots)))]
            for m in mats:
                if m is not None:
                    self.eval_mats[m.name] = m
            names = [m.name if m else None for m in mats] or [None]
            src = ob.original.data if ob.original is not None and ob.type == "MESH" and isinstance(ob.original.data, bpy.types.Mesh) else ob.data
            texspace = tuple(tuple(r6(x) for x in getattr(src, a, d)) for a, d in (("texspace_location", (0, 0, 0)), ("texspace_size", (1, 1, 1))))
            sig = (self.geo.signature(me), tuple(names), texspace)
            if sig not in self.sigs:
                self.sigs[sig] = self.geo.add(me, key, self.wants(names, texspace))
            return None if self.sigs[sig] is None else (self.sigs[sig], names, texspace)
        finally:
            if ob.type != "MESH":
                ob.to_mesh_clear()

    def wants(self, names, texspace):
        """What the mesh must carry for its materials: the attributes, UV maps and tangents that their graphs read."""
        attrs = set()
        info = dict(random=0.5, location=(0, 0, 0), color=(1, 1, 1, 1), index=0, attrs={})
        for n in names:
            m = self.eval_mats.get(n)
            if n not in self.sources:
                r, low, _ = self.lower(m, texspace, info)
                g, s = low.graph(r), set()
                for x in g["nodes"]:
                    if x["type"] == "ShaderNodeAttribute":
                        s.add(x["props"]["attribute_name"])
                    elif x["type"] == "ShaderNodeUVMap":
                        s.add("uv:" + x["props"]["uv_map"])
                    elif x["type"] == "ShaderNodeNormalMap":
                        s.add("tan:" + x["props"]["uv_map"])
                if len(s) > 4:
                    self.rep.note(f"material {n}", "it reads more than 4 attributes, UV maps and normal maps' tangents: Reevee stops there")
                s.discard("uv:")                               # every mesh carries it anyway
                self.sources[n] = s
            attrs |= self.sources[n]
        return sorted(attrs)

    def material_changes(self, f):
        """Animated materials: the values that differ from the first frame."""
        d = {}
        for i, (name, texspace, info) in enumerate(self.mat_src):
            if name not in self.moving:
                continue
            now, base = self.record(self.eval_mats[name], texspace, info, True), self.mats[i]
            a, b = base["graph"], now["graph"]
            if [n["type"] for n in a["nodes"]] != [n["type"] for n in b["nodes"]] or a["links"] != b["links"]:
                self.rep.note(f"material {name}", "its animation changes the nodes themselves: it stays as in the first frame")
                continue
            c = {}
            for x, y in zip(a["nodes"], b["nodes"]):
                for k, v in y["in"].items():
                    if v != x["in"][k]:
                        c[f"{x['id']}/in/{k}"] = v
                if x["props"] != y["props"]:
                    self.rep.note(f"material {name}", "a setting of its nodes changes over time: it stays as in the first frame")
            c = {"graph_set": c} if c else {}
            if c:
                d[str(i)] = c
        return d

    def animated_materials(self):
        """Materials whose nodes have keyframes or drivers."""
        def moves(tree, seen):
            if tree is None or tree in seen:
                return False
            seen.add(tree)
            a = tree.animation_data
            return bool(a and (a.action or a.drivers or a.nla_tracks)) or any(moves(n.node_tree, seen) for n in tree.nodes if n.bl_idname == "ShaderNodeGroup")
        return {m.name for m in bpy.data.materials if moves(m.node_tree, set())} if len(self.frames) > 1 else set()

    def run(self, engine, dg):
        """Called by Blender with its render data; steps through the frames."""
        r = self.sc.render
        half = r.motion_blur_shutter / 2 if r.use_motion_blur else 0.0
        mid = {"START": half, "END": -half}.get(r.motion_blur_position, 0.0)
        for n, f in enumerate(self.frames):
            self.eval_mats = {}
            blur = {}
            if half:
                t = f + mid - half
                engine.frame_set(math.floor(t), t - math.floor(t))
                blur["camera_prev"] = self.camera(dg, f)
            engine.frame_set(f, 0.0)
            cam = self.camera(dg, f)
            self.snapshot(dg, f)
            changes = self.material_changes(f) if self.moving else {}
            if half:
                t = f + mid + half
                engine.frame_set(math.floor(t), t - math.floor(t))
                blur["camera_next"] = self.camera(dg, f)
            keep = any(b["matrix"] != cam["matrix"] or b["lens_mm"] != cam["lens_mm"] for b in blur.values())
            self.cams[f] = dict(camera=cam, **(blur if keep else {}))
            self.mat_tracks[f] = changes
            if n == 0:
                self.tell("What Reevee will show differently:")
            print(f"Frame {f} read ({n + 1} of {len(self.frames)}, {time.time() - self.t0:.0f} s)", flush=True)
        self.done = True

    def tell(self, head):
        ls = self.rep.lines(new=True)
        if ls:
            print("\n".join([head] + ls), flush=True)

    # ---- the files
    def tracks(self, store, order):
        """-> (state in scene.json, {frame: {number: what differs}})"""
        base, per = [], {f: {} for f in self.frames}
        for i, k in enumerate(order):
            st = store[k]
            first = dict(st[min(st)], visible=self.frames[0] in st)
            base.append(first)
            for f in self.frames:
                now = st.get(f)
                d = {"visible": False} if now is None and first["visible"] else {} if now is None else {a: v for a, v in now.items() if v != first.get(a)}
                if d:
                    per[f][i] = d
        return base, per

    def write(self, world, sky_sun, color, res):
        objs, otr = self.tracks(self.objects, list(self.objects))
        lights, ltr = self.tracks(self.lights, list(self.lights))
        for k, o in zip(self.objects, objs):
            o["name"] = k
        if sky_sun:
            lights.append(sky_sun)
        suns = [i for i, l in enumerate(lights) if l["type"] == "SUN"]
        if suns:
            best = max(suns, key=lambda i: lights[i]["energy"] * max(lights[i]["color"]))
            world["sun"] = best
            if len(suns) > 1:
                self.rep.note(", ".join(lights[i]["name"] for i in suns if i != best), f"Reevee has one sun: only '{lights[best]['name']}' shines")
        dead = {"cast_shadow", "visible_camera"}
        if any(set(d) & dead for t in otr.values() for d in t.values()):
            self.rep.note("scene", "ray visibility that changes over time stays as in the first frame")
        scene = dict(version=0, res=res, samples=int(self.o["--samples"]), fps=self.sc.render.fps / self.sc.render.fps_base, filter_size=r6(self.sc.render.filter_size),
                     meshes=self.geo.meshes, materials=self.mats, textures=self.images.tex, objects=objs, lights=lights, world=world, color=color)
        frames = [dict(frame=f, **self.cams[f], objects=[dict(object=i, **{k: v for k, v in d.items() if k not in dead}) for i, d in otr[f].items()],
                       lights={str(i): d for i, d in ltr[f].items()}, materials=self.mat_tracks[f]) for f in self.frames]
        for name, d in (("scene.json", scene), ("tracks.json", dict(frames=frames))):
            with open(os.path.join(self.out, name), "w", encoding="utf-8") as fh:
                json.dump(d, fh, separators=(",", ":"), allow_nan=False)
        return len(objs), len(lights)


JOB = [None]


def why(at):
    """One sentence for whoever made the scene; the error itself goes to error.txt."""
    e = sys.exc_info()[1]
    if isinstance(e, MemoryError):
        return "There is not enough memory for this scene."
    if isinstance(e, OSError) and e.errno == 28:
        return "The disk is full."
    if isinstance(e, OSError):
        return f"A file could not be read or written: {e.filename or at} ({e.strerror or e})."
    return f"Reevee's exporter cannot handle {at}. Please report it."


def failed(out, sentence, trace):
    p = os.path.join(out, "error.txt")
    try:
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(trace)
        return f"{sentence} Details: {p}"
    except OSError:
        return sentence


class Reader(bpy.types.RenderEngine):
    bl_idname, bl_label, bl_use_shading_nodes_custom = "REEVEE_READER", "Reevee export", False

    def render(self, depsgraph):
        j = JOB[0]
        if j.done or j.error:
            return
        try:
            j.run(self, depsgraph)
        except BaseException:                                  # noqa: BLE001 (Blender would swallow it)
            j.error = traceback.format_exc()
            j.why = why(j.at)


@contextlib.contextmanager
def reading_render(sc, camera):
    """The scene set up for one tiny render that only reads it. Afterwards, also after an error, every setting is as it was."""
    r = sc.render
    keep = {k: getattr(r, k) for k in ("engine", "use_compositing", "use_sequencer", "resolution_percentage", "use_border")}
    active, layers = sc.camera, {l.name: l.use for l in sc.view_layers}
    at = sc.frame_float
    try:
        # Blender refuses pictures without a pixel, and films under 16 pixels: whole picture, a picture format, 16 pixels or more
        r.engine, r.use_compositing, r.use_sequencer, r.use_border = Reader.bl_idname, False, False, False
        r.resolution_percentage = min(100, max(1, math.ceil(1600 / min(r.resolution_x, r.resolution_y))))
        sc.camera = camera                                     # Blender starts no render without one, even though the export asks for its own
        for l in sc.view_layers:
            l.use = l == bpy.context.view_layer
        with rv_world.picture_format(r.image_settings):
            yield
    finally:
        for k, v in keep.items():
            setattr(r, k, v)
        sc.camera = active
        for l in sc.view_layers:
            l.use = layers[l.name]
        sc.frame_float = at                                    # (cheap: Blender computes that frame only when somebody asks)


def main():
    o = arguments()
    j = JOB[0] = Export(o)
    sc, r = j.sc, j.sc.render
    os.makedirs(j.out, exist_ok=True)
    for n in ("scene.json", "tracks.json"):                    # a folder without them is an unfinished export
        if os.path.exists(os.path.join(j.out, n)):
            os.remove(os.path.join(j.out, n))
    res = [max(1, int(r.resolution_x * r.resolution_percentage / 100)), max(1, int(r.resolution_y * r.resolution_percentage / 100))]
    j.images, j.geo = rv_materials.Images(j.out), rv_geometry.Geometry(os.path.join(j.out, "geom.bin"))
    j.scan()
    j.moving = j.animated_materials()
    j.tell("Not taken over:")
    bpy.utils.register_class(Reader)
    camera = bpy.data.objects[o["--camera"]] if o["--camera"] else sc.camera or next(m.camera for m in sc.timeline_markers if m.camera)
    try:
        with reading_render(sc, camera):
            bpy.ops.render.render()
    finally:
        bpy.utils.unregister_class(Reader)
        j.geo.close()
    if j.error or not j.done:
        raise SystemExit(failed(j.out, j.why, j.error) if j.error else "Blender did not start the export.")
    if not j.objects:
        j.rep.note("scene", "there is no visible object")
    j.at = "the sky"
    print(f"{len(j.frames)} frames read, {time.time() - j.t0:.0f} s. Now the sky and the colours.", flush=True)
    at = sc.frame_float
    sc.frame_set(j.frames[0])                                  # (the sky is the first frame's)
    try:
        note = lambda t: j.rep.note(f"world {sc.world.name}", t)                                              # noqa: E731
        world, sun = rv_world.sky(sc.world, j.out, int(o["--sky-width"]), note, "EEVEE" in r.engine) if sc.world else ({}, None)
        j.at = "the colour management"
        color = rv_world.color_table(sc, j.out)
    finally:
        sc.frame_float = at
    j.at = "the scene's files"
    no, nl = j.write(world, sun, color, res)
    j.tell("Also:")
    with open(os.path.join(j.out, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(["What Reevee shows differently from Blender:"] + (j.rep.lines() or ["- nothing known"])) + "\n")
    a, b = j.frames[0], j.frames[-1]
    print(f"Done in {time.time() - j.t0:.0f} s: {no} objects, {len(j.geo.meshes)} meshes, {len(j.mats)} materials, "
          f"{len(j.images.tex)} images, {nl} lights.\nRender it:  target/release/reevee render --scene {shlex.quote(o['--out'])} --out FOLDER --frames {a}{f'-{b}' if b != a else ''}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code:
            print(f"\nThe export stopped. {e.code}", file=sys.stderr, flush=True)
            sys.stdout.flush()
            os._exit(1)
    except BaseException:                                      # noqa: BLE001
        j = JOB[0]
        t = traceback.format_exc()
        print(f"\nThe export stopped. {failed(j.out, why(j.at), t) if j else why('the command')}", file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(1)
