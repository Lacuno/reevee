# SPDX-License-Identifier: GPL-3.0-or-later
"""May the scripts in the user's file run in the second Blender? Only where Blender itself has run them; if in doubt, no.

Yes needs ALL of this: "Auto Run Python Scripts" is on; this Blender was not started with scripts off; the file was saved, and
does not lie in one of the excluded folders; Blender refused nothing in it; and every registered text was there when the file was opened
(one that was appended later has never run)."""
import fnmatch
import os
import sys

import bpy
from bpy.app.handlers import persistent

opened = {"file": None, "texts": set()}


@persistent
def on_load(*_):
    opened["file"] = bpy.data.filepath
    opened["texts"] = {t.name for t in bpy.data.texts if t.use_module}


@persistent
def on_save(*_):
    if opened["file"]:                                         # saved under another name: the same file for Blender
        opened["file"] = bpy.data.filepath


def excluded(path, rules):
    """rules: (folder or pattern, is it a pattern). Compared more widely than Blender does: large and small letters are the same, links are followed."""
    forms = {p.casefold() for q in (path, os.path.realpath(path)) for p in (q, os.path.dirname(q), os.path.dirname(q) + os.sep)}
    for rule, pattern in rules:
        if not rule:
            continue
        for r in {rule.casefold(), rule.rstrip(os.sep).casefold(), os.path.realpath(rule).casefold()}:
            if r and any(fnmatch.fnmatchcase(f, r) if pattern else f.startswith(r) for f in forms):
                return True
    return False


def started_without():
    a = sys.argv[:sys.argv.index("--")] if "--" in sys.argv else sys.argv
    return any(x in ("-Y", "--disable-autoexec") for x in a)


def allowed():
    p = bpy.context.preferences
    file = bpy.data.filepath
    return bool(p.filepaths.use_scripts_auto_execute and not started_without() and file and opened["file"] == file and not bpy.app.autoexec_fail
                and not excluded(file, [(bpy.path.abspath(x.path), x.use_glob) for x in p.autoexec_paths])
                and {t.name for t in bpy.data.texts if t.use_module} <= opened["texts"])
