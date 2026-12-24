# SPDX-License-Identifier: GPL-3.0-or-later
"""Reevee as a render engine in Blender. The renderer itself is a separate program (bin/reevee): this add-on writes the
scene to a temporary folder, starts the program and hands its pictures to Blender."""
from . import engine, ui


def register():
    engine.register()
    ui.register()


def unregister():
    ui.unregister()
    engine.unregister()
