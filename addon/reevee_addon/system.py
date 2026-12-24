# SPDX-License-Identifier: GPL-3.0-or-later
"""Can Reevee run here? Every answer is a sentence for the user."""
import os
import platform
import stat
import subprocess

# The program calls MTLCompileOptions.mathMode, which Apple's headers mark as macOS 15.0 and later.
MIN_MACOS = (15, 0)
HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM = os.path.join(HERE, "bin", "reevee")
EXPORTER = os.path.join(HERE, "exporter", "export_scene.py")


def ask(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def judge(system, apple_chip, version):
    """-> what is wrong with this computer, or None. version: "15.1" or empty (not known)."""
    if system != "Darwin":
        return f"Reevee runs only on Macs with an Apple chip. This computer runs {system or 'another system'}."
    if not apple_chip:
        return "Reevee needs a Mac with an Apple chip (M1 or later). This Mac has an Intel processor."
    parts = version.split(".")
    if parts[0].isdigit():
        have = (int(parts[0]), int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0)
        if have < MIN_MACOS:
            return f"Reevee needs macOS {MIN_MACOS[0]} or later. This Mac has macOS {version}: please update it in System Settings."
    return None


_known = {}


def problem():
    """-> a sentence, or None if everything is in place."""
    if "computer" not in _known:
        mac = platform.system() == "Darwin"
        # (asked from the system, because a Blender for Intel on an Apple chip says "x86_64")
        chip = mac and (platform.machine() == "arm64" or ask("/usr/sbin/sysctl", "-n", "hw.optional.arm64") == "1")
        _known["computer"] = judge(platform.system(), chip, ask("/usr/bin/sw_vers", "-productVersion") if mac else "")
    return _known["computer"] or files_problem()


def files_problem():
    for path in (PROGRAM, EXPORTER):
        if not os.path.isfile(path):
            return "The Reevee add-on is incomplete: a part of it is missing. Please install it again."
    if not os.access(PROGRAM, os.X_OK):                       # Blender's installer drops the "may be run" mark
        try:
            os.chmod(PROGRAM, os.stat(PROGRAM).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            return "Blender may not start the Reevee program in the add-on's folder. Please install the add-on for your own user."
    return None
