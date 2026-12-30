# SPDX-License-Identifier: GPL-3.0-or-later
"""One render: a temporary folder, the export in a second Blender, then the Reevee program."""
import json
import os
import re
import signal
import subprocess
import threading
import time

import bpy

from . import leftovers, scripts, system

QUALITY = {                                                    # rays for the first light, rays for each bounce, bounces
    "DRAFT": ("64", "32", "2"),
    "NORMAL": ("256", "64", "3"),                              # the program's own defaults
    "HIGH": ("1024", "256", "6"),
}
TWEEN = 16                                                     # "Faster Animation": so many frames from one picture drawn in full to the next
QUICKER_LIGHT = ["--later-rays", "2", "--bright-places", "256", "--move-mix", "0.01"]     # "Faster Light for Moving Things"
TWEEN_SAMPLES = 16                                             # the program can do it with this number of samples only
AHEAD = 4                                                      # finished pictures that may wait for Blender
reports = {}                                                   # scene name -> list of lines
last_log = [""]
SMALLER = "Try a smaller picture or fewer objects."


class Stopped(Exception):
    """The user pressed Cancel."""


class Failed(Exception):
    """Its text is for the user."""


def save_copy(path, stop):
    """Writes the open file, with everything not saved yet, to path. The user's own file stays as it is."""
    def save():
        bpy.ops.wm.save_as_mainfile(filepath=path, copy=True, compress=False, check_existing=False)

    if threading.current_thread() is threading.main_thread():
        return wrap_save(save, path)
    # F12 renders in a thread of its own, but Blender may only save in the main one: a timer runs there
    done, err = threading.Event(), []

    def later():
        if not done.is_set():
            try:
                save()
            except Exception as e:                             # noqa: BLE001 (it belongs to the other thread)
                err.append(e)
            done.set()

    bpy.app.timers.register(later, first_interval=0.0)
    t0 = time.monotonic()
    while not done.wait(0.05):
        if stop():
            done.set()
            raise Stopped
        if time.monotonic() - t0 > 120:
            done.set()
            raise Failed("Blender did not write the temporary copy of the scene. Please try again.")
    if err:
        raise Failed(save_failed(err[0]))


def save_failed(e):
    last_log[0] = str(e)
    return "The temporary copy of the scene could not be written. Is the disk full?"


def wrap_save(save, path):
    try:
        save()
    except Exception as e:                                     # noqa: BLE001
        raise Failed(save_failed(e)) from None
    if not os.path.isfile(path):
        raise Failed(save_failed("no file"))


class Process:
    """A program in a process group of its own; its output is read by a thread."""

    def __init__(self, cmd, folder):
        env = dict(os.environ, TMPDIR=folder)
        for k in [k for k in env if k.startswith("REEVEE_")]:
            del env[k]
        self.lines, self.lock = [], threading.Lock()
        try:
            self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=folder, env=env, start_new_session=True)
        except OSError as e:
            last_log[0] = str(e)
            raise Failed("macOS did not let Blender start the Reevee program. Please install the add-on again.") from None
        self.t = threading.Thread(target=self.read, daemon=True)
        self.t.start()

    def read(self):
        for b in self.p.stdout:
            with self.lock:
                self.lines.append(b.decode("utf-8", "replace").rstrip())

    def say(self, text):
        try:
            self.p.stdin.write(text)
            self.p.stdin.flush()
        except OSError:
            pass                                               # it has ended; its exit code says why

    def text(self):
        with self.lock:
            return "\n".join(self.lines)

    def ended(self):
        code = self.p.poll()
        if code is not None:
            self.t.join(2)
        return code

    def stop(self):
        if self.p.poll() is None:
            for sig, wait in ((signal.SIGTERM, 2), (signal.SIGKILL, 5)):
                try:
                    os.killpg(self.p.pid, sig)
                    self.p.wait(wait)
                    break
                except (ProcessLookupError, PermissionError):  # it has just ended (macOS says "not permitted" then)
                    try:
                        self.p.kill()                          # (does nothing if it has ended)
                        self.p.wait(wait)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                    break
                except subprocess.TimeoutExpired:
                    continue
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except (OSError, ValueError):
                pass


class Job:
    """frames: all frames this render will be asked for. next_frame() waits for one of them."""

    def __init__(self, scene, layer, frames, step):
        s = scene.reevee
        self.scene, self.layer, self.frames, self.step = scene.name, layer, list(frames), step
        self.samples, self.quality, self.sky_sun = s.samples, s.light_quality, s.sky_sun
        self.faster = s.faster_animation and self.samples == TWEEN_SAMPLES and len(self.frames) > 2
        self.quicker_light = s.quicker_light and len(self.frames) > 1
        self.auto = scripts.allowed()
        try:
            self.folder = leftovers.make()
        except OSError as e:
            raise Failed(save_failed(e)) from None
        self.proc, self.error, self.exported, self.fetched = None, None, False, 0
        self.warning, self.warned = None, False                 # a sentence about the memory, and whether the user has read it
        self.notes = notes_from(scene, layer)

    def close(self):
        if self.proc:
            self.proc.stop()
            self.proc = None
        try:
            leftovers.remove(self.folder)
        except OSError:
            pass

    # ---- the export
    def export(self, stop, tell):
        tell("Saving a copy of the scene", 0.01)
        copy = os.path.join(self.folder, "scene.blend")
        save_copy(copy, stop)
        if stop():
            raise Stopped
        self.out = os.path.join(self.folder, "scene")
        self.pictures = os.path.join(self.folder, "pictures")
        path = os.path.join(self.folder, "job.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(scene=self.scene, layer=self.layer, frames=[self.frames[0], self.frames[-1], self.step], out=self.out,
                           samples=self.samples, sky_sun=self.sky_sun, exporter=system.EXPORTER), f)
        auto = "--enable-autoexec" if self.auto else "--disable-autoexec"
        self.proc = Process([bpy.app.binary_path, "-b", "--factory-startup", "--offline-mode", auto, copy, "-P", os.path.join(system.HERE, "reader.py"), "--", path], self.folder)
        n = len(self.frames)
        while (code := self.proc.ended()) is None:
            if stop():
                raise Stopped
            read = re.findall(r"^Frame (-?\d+) read", self.proc.text(), re.M)
            tell("Reading the scene" + (f": frame {read[-1]}, {n} in all" if read else ""), 0.05)
            time.sleep(0.05)
        text = self.proc.text()
        self.proc.stop()
        self.proc = None
        os.remove(copy)
        if code or not os.path.isfile(os.path.join(self.out, "tracks.json")):
            raise Failed(export_failed(code, text, self.out))
        self.notes += [x.removeprefix("ADDON-NOTE ") for x in text.splitlines() if x.startswith("ADDON-NOTE ")]
        reports[self.scene] = self.report()
        self.exported = True

    def report(self):
        try:
            with open(os.path.join(self.out, "report.txt"), encoding="utf-8") as f:
                ls = [x[2:].strip() for x in f if x.startswith("- ")]
        except OSError:
            ls = []
        return [x for x in ls if x != "nothing known" and not x.startswith("[setup]")] + self.notes

    # ---- the pictures
    def start(self):
        rays, rays2, bounces = QUALITY[self.quality]
        self.fetched = 0
        # --ahead: the disk never holds more than a few pictures. --hold: the program ends by itself when its input closes, so also if Blender crashes
        self.proc = Process([system.PROGRAM, "render", "--scene", self.out, "--out", self.pictures, *self.chosen(), "--exr", "--no-jpeg", "--hold", "--ahead", str(AHEAD), *(["--tween", str(TWEEN)] if self.faster else []), *(QUICKER_LIGHT if self.quicker_light else []), "--cache-rays", rays, "--cache-rays2", rays2, "--bounces", bounces], self.folder)
        self.proc.say(b"\n")

    def chosen(self):
        """The frames, only if some are left out: without them the program renders all."""
        every = list(range(self.frames[0], self.frames[-1] + 1, self.step))
        return [] if self.frames == every else ["--frames", ",".join(str(f) for f in self.frames)]

    def tell_fetched(self, n):
        """n pictures of the row are done with, fetched or not wanted: the program may go on."""
        if self.proc and n > self.fetched:
            self.proc.say(b"\n" * (n - self.fetched))
            self.fetched = n

    def picture(self, frame, stop, tell):
        """-> the path of the frame's finished EXR."""
        if self.error:
            raise Failed(self.error)
        try:
            if not self.exported:
                self.export(stop, tell)
            if self.proc is None:
                self.start()
            self.tell_fetched(self.frames.index(frame))
            path = os.path.join(self.pictures, f"frame.{frame:04}.exr")
            while True:
                code = self.proc.ended()                       # asked before the look at the file
                self.look_at_memory(self.proc.text())
                if os.path.isfile(path):                       # (it gets this name when it is whole)
                    return path
                if code is not None:
                    raise Failed(render_failed(code, self.proc.text()))
                if stop():
                    raise Stopped
                what, part = stage(self.proc.text())
                tell(what + (". Memory is tight: this can take long" if self.warning else ""), part)
                time.sleep(0.03)
        except Failed as e:
            self.error = str(e)
            raise

    def look_at_memory(self, text):
        """The program says before the first picture what it needs. If that is tight, the user reads it, also in the panel."""
        if self.warning is None and (w := memory_warning(text)):
            self.warning = w
            reports.setdefault(self.scene, []).append(w)


def memory_warning(text):
    m = re.search(r"^warning: memory: .*?about ([\d.]+)(?: to ([\d.]+))? GB, and ([\d.]+) GB", text, re.M)
    if not m:
        return None
    need = f"{m[1]} to {m[2]}" if m[2] else m[1]
    return f"This render needs about {need} GB of memory, and the graphics chip can use {m[3]} GB. It may be very slow or stop. {SMALLER}"


def stage(text):
    if re.search(r"^frame -?\d+: ", text, re.M):
        return "Writing the picture", 0.95
    if "prepared after" in text:
        return "Light and picture", 0.6
    if "shaders:" in text or "graphs:" in text:
        return "Preparing the materials (longer the first time)", 0.4
    return "Loading the scene", 0.3


def notes_from(scene, layer):
    """What only the open file knows."""
    out = []
    dirty = [im.name for im in bpy.data.images if im.is_dirty and im.source in {"FILE", "GENERATED"} and im.users]
    if dirty:
        out.append(f"image{'s' if len(dirty) > 1 else ''} {', '.join(dirty[:4])}{f' and {len(dirty) - 4} more' if len(dirty) > 4 else ''}: painted but not saved, so the last saved state is used")
    if scene.render.use_multiview:
        out.append("scene: stereo is not supported: every view shows the same picture")
    vl = scene.view_layers.get(layer)
    if vl and any(getattr(vl, k, False) for k in ("use_pass_z", "use_pass_mist", "use_pass_normal", "use_pass_vector", "use_pass_cryptomatte_object", "use_pass_ambient_occlusion")):
        out.append("scene: render passes such as depth or normal are not supported: there is only the finished picture")
    return out


def export_failed(code, text, folder):
    text = re.sub(r" Details: .*error\.txt$", "", text, flags=re.M)   # (the file named there is deleted with the folder)
    last_log[0] = text
    try:                                                       # the exporter's own account of the error: its folder is deleted in a moment
        with open(os.path.join(folder, "error.txt"), encoding="utf-8") as f:
            last_log[0] = f.read().rstrip() + "\n\nWhat the export said before:\n" + text
    except OSError:
        pass
    if "No space left" in text or "os error 28" in text:
        return "The disk is full: the scene could not be prepared for Reevee."
    m = re.search(r"The export stopped\. (.*)", text)
    why = m[1].strip() if m else ""
    if why and "Traceback" not in why:
        return why + (" 'Show Details' in the Reevee panel has the text for the report." if "Please report it" in why else "")
    if "MemoryError" in text or code == -signal.SIGKILL:
        return "Preparing the scene was stopped from outside. Perhaps the memory ran out."
    if "Traceback" in text:
        return "Reevee's exporter cannot handle something in this scene. 'Show Details' in the Reevee panel names it."
    return "Blender could not prepare the scene for Reevee. 'Show Details' in the Reevee panel says more."


def render_failed(code, text):
    last_log[0] = text
    low = text.lower()
    m = re.findall(r"^error: (.*)", text, re.M)
    why = m[-1] if m else ""
    if "no metal ray tracing" in low or "no metal device" in low:
        return "This Mac's graphics chip cannot trace rays with Metal. Reevee needs an Apple chip (M1 or later)."
    if code == 28 or "no space left" in low:                   # (28: the program's own sign for it)
        return "The disk is full: Reevee could not write its pictures."
    if "shader compile" in why or "pipeline" in why:
        return "Reevee cannot draw one of this scene's materials. 'Show Details' in the Reevee panel says more."
    if why.startswith("the GPU stopped the work"):             # (the program checks every piece of work it gives to the graphics chip)
        if "memory" in why.lower():
            return "The graphics chip ran out of memory, so this picture was not finished. Try a smaller picture or fewer objects, and close other programs that use much memory."
        return "The graphics chip stopped in the middle of this picture, so it was not finished. Please render again. If it stops again, try a smaller picture or fewer samples."
    m = re.search(r"\bneeds? ([\d.]+) GB", why)               # (the program refuses before it draws: its own advice is for the command line)
    if m:
        return f"This scene is too large for this Mac: one part of it alone needs {m[1]} GB of memory. {SMALLER}"
    if code == -signal.SIGKILL:
        return f"Reevee was stopped from outside. Perhaps the memory ran out. {SMALLER}"
    if "memory" in why.lower():
        return f"The memory ran out, so Reevee stopped. {SMALLER}"
    if why.startswith("material graphs:"):                     # the material and the reason stand in the lines below
        which = next((x.strip() for x in text[text.rfind("material graphs:"):].splitlines()[1:] if x.strip()), "")
        if which and len(which) < 200:
            return f"Reevee cannot draw one of this scene's materials. {which[0].upper() + which[1:]}"
        return "Reevee cannot draw one of this scene's materials. 'Show Details' in the Reevee panel says more."
    if why and len(why) < 200 and "/" not in why and "--" not in why:
        return f"Reevee stopped: {why}"
    if code == 0:
        return "Reevee ended without writing this frame. 'Show Details' in the Reevee panel says more."
    return "Reevee stopped unexpectedly. 'Show Details' in the Reevee panel says more."
