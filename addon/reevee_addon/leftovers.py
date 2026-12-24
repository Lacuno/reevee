# SPDX-License-Identifier: GPL-3.0-or-later
"""Our own temporary folders: made with a mark, and removed later if Blender crashed before it could do so.

A folder is removed only if ALL of this is true (any doubt, any error: it stays):
1. it is named reevee_* and lies directly in a folder blender_*, beside this Blender's own temporary folder;
2. neither of the two is a link, and the folder belongs to this user;
3. it holds our mark, a plain file whose content names this very folder;
4. the Blender named there is gone: no process has its number, or the one that has it now was started at another time.
Nothing outside such a folder is touched, not even the emptied blender_* folder: that is Blender's."""
import json
import os
import shutil
import stat
import subprocess
import tempfile

import bpy

MARK = "made_by_reevee_addon.json"


def started(pid):
    """-> when the process was started, "" if there is none, None if that is not known."""
    try:
        r = subprocess.run(["/bin/ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=10, env={"LC_ALL": "C", "TZ": "UTC"})
    except (OSError, subprocess.SubprocessError):
        return None
    text = " ".join(r.stdout.split())
    if text:
        return text
    return "" if r.returncode == 1 and not r.stderr.strip() else None


def make():
    folder = os.path.realpath(tempfile.mkdtemp(prefix="reevee_", dir=bpy.app.tempdir))
    try:
        with open(os.path.join(folder, MARK), "w", encoding="utf-8") as f:
            json.dump(dict(made_by="Reevee add-on", folder=folder, blender=os.getpid(), started=started(os.getpid())), f)
    except OSError:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


def remove(folder):
    """The mark goes last: a removal that is interrupted can be finished at the next start."""
    try:
        for e in list(os.scandir(folder)):
            if e.name == MARK:
                continue
            if e.is_dir(follow_symlinks=False):
                shutil.rmtree(e.path, ignore_errors=True)
            else:
                os.unlink(e.path)
    except OSError:
        pass
    if os.listdir(folder) == [MARK]:
        os.unlink(os.path.join(folder, MARK))
        os.rmdir(folder)


def abandoned(folder):
    try:
        for p in (os.path.dirname(folder), folder):
            s = os.lstat(p)
            if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid():
                return False
        mark = os.path.join(folder, MARK)
        if not stat.S_ISREG(os.lstat(mark).st_mode):
            return False
        with open(mark, encoding="utf-8") as f:
            m = json.load(f)
        if m["made_by"] != "Reevee add-on" or m["folder"] != folder or type(m["blender"]) is not int or m["blender"] <= 1 or not m["started"]:
            return False
        now = started(m["blender"])
        return now is not None and now != m["started"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def clean():
    """-> the folders removed"""
    gone = []
    try:
        own = os.path.realpath(bpy.app.tempdir)
        if not os.path.basename(own).startswith("blender_"):   # not the place we know
            return gone
        for b in os.scandir(os.path.dirname(own)):
            if not b.name.startswith("blender_") or b.path == own or not b.is_dir(follow_symlinks=False):
                continue
            try:
                inside = [e.path for e in os.scandir(b.path) if e.name.startswith("reevee_")]
            except OSError:
                continue
            for p in inside:
                if abandoned(p):
                    try:
                        remove(p)
                        gone.append(p)
                    except OSError:
                        pass
    except OSError:
        pass
    return gone
