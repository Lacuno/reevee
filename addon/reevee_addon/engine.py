# SPDX-License-Identifier: GPL-3.0-or-later
"""The render engine: Blender asks for a frame, a Job brings it."""
import os
import sys
import threading
import traceback

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import job, leftovers, scripts, system

jobs = {}                                                      # (scene, view layer) -> the Job that is running
lock = threading.Lock()


def close_all():
    with lock:
        for j in jobs.values():
            j.close()
        jobs.clear()


def single_frames():
    """blender -f 1..5 asks for frames one at a time, but Blender calls that an animation as well."""
    if not bpy.app.background:
        return False
    a = sys.argv[:sys.argv.index("--")] if "--" in sys.argv else sys.argv
    return any(x in ("-f", "--render-frame") for x in a) and not any(x in ("-a", "--render-anim") for x in a)


def frames_from(scene, animation):
    now = scene.frame_current
    if not animation or single_frames() or not scene.frame_start <= now <= scene.frame_end:
        return [now], 1
    r = scene.render
    step = max(1, scene.frame_step)
    fs = list(range(now, scene.frame_end + 1, step))
    if not r.use_overwrite and not r.is_movie_format:          # Blender skips pictures that are there already
        fs = [f for f in fs if f == now or not os.path.exists(bpy.path.abspath(r.frame_path(frame=f)))]
    return fs, step


shown = {}                                                     # (scene, layer) -> the last picture of a running animation


class ReeveeRender(bpy.types.RenderEngine):
    bl_idname = "REEVEE"
    bl_label = "Reevee"
    bl_use_preview = False                                     # material previews come from EEVEE
    bl_use_eevee_viewport = True
    bl_use_postprocess = True
    bl_use_shading_nodes_custom = False

    def render(self, depsgraph):
        scene, layer = depsgraph.scene, depsgraph.view_layer.name
        try:
            wrong = system.problem()
            if wrong:
                raise job.Failed(wrong)
            frame, key = scene.frame_current, (scene.name, layer)
            with lock:
                j = jobs.get(key)
                if j is None or (frame not in j.frames):
                    if j:
                        j.close()
                    j = jobs[key] = job.Job(scene.original if hasattr(scene, "original") else scene, layer, *frames_from(scene, self.is_animation))
            if self.is_animation and key in shown:             # Blender starts every frame with a black picture: show the last one until this one is ready
                self.put(*shown[key], layer)
            path = j.picture(frame, self.test_break, self.tell)
            self.warn(j)
            self.show(path, scene, layer)
            try:
                os.remove(path)
            except OSError:
                pass
            j.tell_fetched(j.frames.index(frame) + 1)
        except job.Stopped:
            close_all()
        except job.Failed as e:
            print(f"Reevee: {e}\n{job.last_log[0]}", flush=True)
            self.fail(str(e))
        except Exception:                                      # noqa: BLE001 (the user gets a sentence, the details stay readable)
            job.last_log[0] = traceback.format_exc()
            print(job.last_log[0], flush=True)
            close_all()
            self.fail("The Reevee add-on made a mistake. 'Show Details' in the Reevee panel says more.")
        finally:
            if not self.is_animation:
                close_all()

    def warn(self, j):
        if j.warning and not j.warned:                         # once for a render, not for every frame
            j.warned = True
            print(f"Reevee: {j.warning}", flush=True)
            self.report({"WARNING"}, j.warning)

    def fail(self, text):
        self.report({"ERROR"}, text)                           # (error_set alone lets Blender save an empty picture and go on)

    def tell(self, text, part):
        self.update_stats("", text)
        self.update_progress(part)

    def show(self, path, scene, layer):
        import OpenImageIO as oiio
        f = oiio.ImageInput.open(path)
        if f is None:
            raise job.Failed("Reevee's picture could not be read.")
        s = f.spec()
        a = np.asarray(f.read_image(0, 0, 0, s.nchannels, "float")).reshape(s.height, s.width, s.nchannels)
        names = list(s.channelnames)
        f.close()
        a = a[::-1, :, [names.index(c) for c in "RGBA"]]       # Blender keeps the bottom row first
        h, w = a.shape[:2]
        x, y, rw, rh = 0, 0, w, h
        r = scene.render
        if r.use_border:
            x, y = int(r.border_min_x * w), int(r.border_min_y * h)
            rw, rh = int(r.border_max_x * w) - x, int(r.border_max_y * h) - y
            a = a[y:y + rh, x:x + rw]
        flat = np.ascontiguousarray(a, np.float32).ravel()
        self.put(rw, rh, flat, layer)
        if self.is_animation:
            shown[(scene.name, layer)] = (rw, rh, flat)

    def put(self, rw, rh, flat, layer):
        result = self.begin_result(0, 0, rw, rh, layer=layer)
        for lay in result.layers:
            for p in lay.passes:
                if p.name == "Combined":
                    p.rect.foreach_set(flat)
        self.end_result(result)


@persistent
def on_end(*_):
    shown.clear()
    close_all()


HANDLERS = ("render_init", "render_complete", "render_cancel", "load_pre")


def register():
    import atexit
    bpy.utils.register_class(ReeveeRender)
    for h in HANDLERS:
        getattr(bpy.app.handlers, h).append(on_end)
    bpy.app.handlers.load_post.append(scripts.on_load)
    bpy.app.handlers.save_post.append(scripts.on_save)
    atexit.register(close_all)
    leftovers.clean()


def unregister():
    import atexit
    close_all()
    atexit.unregister(close_all)
    bpy.app.handlers.load_post.remove(scripts.on_load)
    bpy.app.handlers.save_post.remove(scripts.on_save)
    for h in HANDLERS:
        getattr(bpy.app.handlers, h).remove(on_end)
    bpy.utils.unregister_class(ReeveeRender)
