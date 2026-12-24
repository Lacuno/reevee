# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs inside the second, invisible Blender: chooses scene, view layer and frames, then runs the exporter unchanged.
   blender -b COPY.blend -P reader.py -- JOB.json"""
import json
import os
import runpy
import sys
import threading

import bpy


def leave_with_parent():
    """Ends this Blender when the one that started it is gone (its end of the pipe closes)."""
    try:
        while os.read(0, 4096):
            pass
    except OSError:
        pass
    os._exit(3)


def main():
    with open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8") as f:
        job = json.load(f)
    if bpy.app.autoexec_fail:
        print("ADDON-NOTE Python scripts and drivers of this file were not run for the render. They run only if Blender may run them by itself when it opens the file, and has done so", flush=True)
    sc = bpy.data.scenes.get(job["scene"])
    if sc is None:
        print("The export stopped. The scene was not found in the copy of the file.", flush=True)
        os._exit(1)
    win = bpy.context.window
    win.scene = sc
    if job["layer"] in sc.view_layers:
        win.view_layer = sc.view_layers[job["layer"]]
    sc.frame_start, sc.frame_end, sc.frame_step = job["frames"]
    # The exporter keeps the sun of a Sky Texture only for a scene that is set to Cycles
    sc.render.engine = "CYCLES" if job["sky_sun"] else "BLENDER_EEVEE"
    sys.argv = [sys.argv[0], "--", "--out", job["out"], "--samples", str(job["samples"])]
    sys.path.insert(0, os.path.dirname(job["exporter"]))
    runpy.run_path(job["exporter"], run_name="__main__")


threading.Thread(target=leave_with_parent, daemon=True).start()
main()
