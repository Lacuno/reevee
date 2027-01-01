"""Does the exporter hand over the camera Blender shows? Every fit, landscape and upright, perspective and orthographic, mirrored or not, a shift that moves from frame to frame: four places are
projected by what was exported and by Blender (world_to_camera_view) and must meet. No GPU, a few seconds:
  blender -b --factory-startup --python-exit-code 3 -P exporter/tests/lens_shift.py [-- EXPORTER.py]"""
import bpy, json, os, runpy, sys, tempfile
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

own = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
EXPORTER = own[0] if own else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "export_scene.py")
sc = bpy.context.scene
r, c = sc.render, bpy.data.objects["Camera"]
sc.camera = c
r.resolution_percentage = 100
wrong = 0
with tempfile.TemporaryDirectory() as out:
    for w, h in ((1280, 720), (720, 1280)):
        for fit in ("AUTO", "VERTICAL", "HORIZONTAL"):
            for typ in ("PERSP", "ORTHO"):
                for mirror in (1, -1):
                    r.resolution_x, r.resolution_y = w, h
                    c.data.type, c.data.ortho_scale, c.data.sensor_fit, c.scale = typ, 6, fit, (mirror, 1, 1)
                    c.data.animation_data_clear()
                    for f, s in ((1, (0.4, -0.3)), (3, (-0.2, 0.5))):
                        c.data.shift_x, c.data.shift_y = s
                        c.data.keyframe_insert("shift_x", frame=f); c.data.keyframe_insert("shift_y", frame=f)
                    sys.argv = ["x", "--", "--out", out, "--frames", "1-3"]
                    runpy.run_path(EXPORTER, run_name="__main__")
                    off = 0.0
                    for t in json.load(open(out + "/tracks.json"))["frames"]:
                        sc.frame_set(t["frame"]); k = t["camera"]
                        fit_k = k["sensor_fit"]
                        up = fit_k == "VERTICAL" or fit_k == "AUTO" and h > w
                        e = (k["sensor_height_mm"] if fit_k == "VERTICAL" else k["sensor_width_mm"]) / k["lens_mm"]
                        ew, eh = (e * w / h, e) if up else (e, e * h / w)
                        back = Matrix([k["matrix"][i * 4:i * 4 + 4] for i in range(4)]).inverted()
                        places = ((0, 0, 0), (1, 1, 1), (-1, 1, -1), (1, -1, 1))
                        if typ == "ORTHO":      # (along the middle of its picture, from near to far: there the stand-in, a very long lens from far away, is exact)
                            m = c.matrix_world; o = Vector((c.data.shift_x, c.data.shift_y)) * c.data.ortho_scale
                            places = [m.translation + m.col[0].xyz.normalized() * o.x + m.col[1].xyz.normalized() * o.y - m.col[2].xyz.normalized() * d for d in (1, 5, 20, 60)]
                        for p in places:
                            v = back @ Vector(p)
                            b = world_to_camera_view(sc, c, Vector(p))
                            off = max(off, abs((v.x / -v.z - k["shift_x"] * e) / ew + 0.5 - b.x), abs((v.y / -v.z - k["shift_y"] * e) / eh + 0.5 - b.y))
                    ok = off < 1e-3
                    wrong += not ok
                    print("ok   " if ok else "WRONG", f"{w}x{h} {fit} {typ}{' mirrored' if mirror < 0 else ''}: {off:.5f} of the picture off")
print("lens_shift.py:", "all as in Blender" if not wrong else f"{wrong} of 24 cameras are not Blender's")
sys.exit(3 if wrong else 0)
