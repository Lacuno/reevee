# Contributing

Bug reports and changes are welcome.

**Reporting a fault.** Say which Mac and macOS version you use, give the full command and attach the picture. A small
scene that shows the fault helps most.

**Changing code**
- Build with `cargo build --release` and render the example before and after. `tools/imgdiff.py` compares two frames
  (it needs Python with NumPy and Pillow).
- State speeds only as measured, with the Mac, the resolution and the samples.
- Add new scene fields as optional ones and describe them in `docs/SCENE_FORMAT.md`.
- After a change of the dependencies run `python3 tools/third_party.py`.

**Do not copy from Blender.** Blender's source code, Cycles included, is under the GPL or other licences than ours. The
code here is written from published algorithms and from measuring what Blender renders. Please keep it so: no code from
Blender, and no port of it. Write in `docs/NODES.md` where a new material node comes from.

**Private data.** Run `python3 tools/scan_private.py` before you share a change. It looks for home folders, email
addresses and keys.

Your contribution is published under the MIT licence; in the folders `exporter/` and `addon/` under GPL-3.0-or-later.
