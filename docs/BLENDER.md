# Rendering a Blender scene

Two ways: the [add-on](#the-add-on), where you press Render in Blender, or [two commands](#two-commands-in-terminal) in Terminal.
[What is carried over](#what-is-carried-over) and [what is not](#what-is-not) holds for both.

## The add-on

### What it needs

- a Mac with an Apple chip (M1 or later). It was tried on an M3 Max only.
- macOS 15 or later. It was tried on macOS 27 only.
- Blender 5.2

You need neither Xcode nor Rust. The program is inside the add-on.

### Installing

1. Download `reevee-…-macos-arm64.zip`. Do not unpack it.
2. In Blender: Edit > Preferences > Add-ons, the small arrow at the top right, Install from Disk, choose the zip.
3. In the Render properties, set Render Engine to Reevee.

On another computer Blender refuses the zip with "This platform (…) isn't one of (macos-arm64)".

### The first render

Press F12. The first picture of a scene takes some seconds longer, because its materials are compiled; macOS remembers them.
For an animation press Ctrl F12. Blender's own output settings, colour management, compositor and render region apply.

| Setting | Meaning |
|---|---|
| Samples | samples per pixel, 1 to 256; more give smoother edges and soft shadows |
| Light Quality | Draft: 64 rays, 2 bounces. Normal: 256 rays, 3 bounces. High: 1024 rays, 6 bounces: brighter rooms, less blotchy, slower |
| Sun of the Sky Texture | on: its sun shines, as in Cycles. Off: as in EEVEE |
| Faster Light for Moving Things | for animations in which large things move: the light everywhere is worked out less often, and with fewer rays. Slightly rougher. Off at first; stills are not changed |
| Faster Animation (experimental) | for animations with 16 samples: some frames are drawn in full, and the frames between take from them what stays the same. Off at first |

**When to switch Faster Light for Moving Things on.** It helps where large things move in rooms with small bright spots, such as daylight outside a window. Where the light was not the slow
part it brings nothing, and where a lamp or a shining material fades while things move it can take longer. Walls and wood can come out a little more mottled. Slim or
small things that move fast can still leave a faint shadow behind. With Faster Animation, frames in which large things move are drawn in full.

**When to switch Faster Animation on.** It is experimental: things that move behind two or more panes or behind a half clear (alpha) surface, and mirror
images seen through glass, can lose pieces. Look at the result if your scene has them. It helps where one picture takes long: large pictures, glass, many lamps. Small, simple scenes gain
nothing. The frames between differ a little from the normal way, mostly along edges. If you change the colours strongly afterwards, in the
compositor or with another view transform, the normal way suits better, because those frames are made from pictures with 8 bits a colour. Frames
in which a light or a material jumps are drawn in full. Stills always are, and so are animations of one or two frames or with another number of samples.
It needs more memory.

The panel "What Reevee Does Not Support in This Scene" lists what will look different, after a render or after a click on Check This
Scene. If a render fails, Blender shows one sentence, and Show Details puts the program's messages into the Text Editor. If a scene needs about as much
memory as the graphics chip can use, or more, Blender shows a warning and the panel keeps it. A scene that cannot fit stops with a sentence.

### What it does not do

- The 3D view shows EEVEE's picture. Reevee draws when you render.
- There are no render passes (depth, normals and so on), no transparent background and no stereo.
- Every F12 reads the whole scene again. An animation reads all its frames before the first picture appears.
- An image you painted but did not save is rendered as it was last saved. The panel says so.
- Physics caches kept on disk beside the .blend file may be missing (not tested). If something does not move, turn off Disk Cache and bake again.
- Everything under [What is not](#what-is-not).

### What it writes, and where

Your .blend file is not changed. For each render the add-on makes a folder `reevee_…` in Blender's temporary folder (Preferences >
File Paths > Temporary Files; if that is empty, macOS's own temporary folder). In it are

- a full copy of your open file, only while the scene is read. A second Blender without a window reads it.
- the scene for the program, with its images. How large it gets depends on your scene.
- finished pictures waiting for Blender, at most four: about 28 MB each at 1920x1080 and 50 MB at 2560x1440.

The folder goes when the render ends, also after Cancel or an error. If Blender crashes it stays; Reevee removes it when Blender next
starts with the add-on, if the crashed Blender is really gone. You may also delete such a folder by hand while Blender is not running.
If the disk is full, the render stops and says so.

The add-on never goes online. Its links open your browser, and only when you click them.

### Scripts in your file

A .blend file can hold Python scripts and drivers. The second Blender runs them only if Blender has run them itself when you opened the
file: Auto Run Python Scripts is on in the preferences, the file is not in an excluded folder, and Blender refused nothing in it. In
all other cases they do not run, also in some where Blender would allow it: a file that was never saved, a script added after
opening, or an add-on that was switched on after the file was opened (open the file again). The panel then says so. Simple
drivers, for example `frame / 10`, always work.

### Removing it

Preferences > Get Extensions, find Reevee, open its menu, Uninstall. Nothing else stays behind, except perhaps a folder from a crash, as above.

### Licences

The add-on and the exporter are under GPL-3.0-or-later. The program `bin/reevee` inside the zip is separate and under the MIT licence.
The texts are in the zip's folder `licenses`.

## Two commands in Terminal

You need Blender 5.2 and a built Reevee (`./setup.sh`):

```
/Applications/Blender.app/Contents/MacOS/Blender -b house.blend -P exporter/export_scene.py -- --out house_scene
target/release/reevee render --scene house_scene --out house_pictures --frames 1-250
```

The first writes the folder `house_scene`, the second one picture per frame. The export does not change your .blend file. At
its start it lists, in plain English, what Reevee will show differently; the same list is in `house_scene/report.txt`. Its last
line is the render command with the right frame numbers.
Lines that begin with `[setup]` are about Blender's own render settings. If the export fails, it says in one sentence at which
object, light or material; the details are in `house_scene/error.txt`.

## Options of the export

| Option | Meaning |
|---|---|
| `--out DIR` | the scene folder to write |
| `--frames 1-100` or `42` | which frames; without it the scene's own range |
| `--camera NAME` | which camera; without it the scene's camera and its timeline markers |
| `--samples 16` | samples per pixel written into the scene; `reevee render --samples` replaces them |
| `--sky-width 2048` | width of the sky picture; more for a sharp HDRI |

## Images

Images and node patterns mix freely in one material: several images with mappings of their own, tints, noise over an image, an
image's Alpha as a cut-out, bump and normal maps from images. Projection Flat, Box (with Blend), Sphere and Tube; extension
Repeat, Extend, Clip and Mirror; interpolation Linear and Closest (Cubic and Smart are drawn as Linear). An image that lies
small or flat in the picture is averaged over each pixel, so it does not flicker when the camera moves.

8-bit images are written as PNG, all others as EXR with 16-bit floats. Image sequences and UDIM tiles are not supported: one
picture is used. One material can read four attributes, UV maps and normal maps' tangents together.

## What is carried over

- meshes, curves, text, surfaces and metaballs, with all modifiers at their render settings
- instances: collections, particles, geometry nodes. Each mesh is stored once.
- movement, meshes that change shape, objects that appear and disappear, animated lights and material values
- the camera with focal length, shift, a mirrored picture (negative scale), depth of field, motion blur and camera markers
- sun, area, point and spot lights, stretched spots too; the sky as a colour, an HDRI or a sky texture. A bright sun in an HDRI becomes a sun lamp, as in EEVEE.
  The sun disc of a Sky Texture is used only if the scene's render engine is Cycles, because EEVEE does not show it.
- the colour management: AgX, Filmic, looks, exposure, curves
- materials: Principled, Diffuse, Glossy, Metallic, Glass, Emission, Transparent, Mix and Add; most colour, maths, coordinate and pattern
  nodes; node groups. Color Ramp, curves, Brick, Checker, Wave, Gradient and others are rebuilt from the nodes Reevee has.

## What is not

- Volumes and fog, hair, point clouds and Grease Pencil are left out. So is an object whose material is nothing but a volume.
- An area light's Spread is ignored. Mirrors and shiny surfaces show area lights, unless Glossy is off under Object > Visibility > Ray Visibility. Point and spot lamps are not visible themselves.
- Subsurface scattering, clear coat, sheen and anisotropy are left out; the rest of the material stays.
- Displacement in materials becomes a bump. The Displace modifier works.
- Glass: solid glass bends light where it enters and where it leaves, by the material's IOR. A flat pane does not: what is
  behind it shows straight through. Reevee decides this for each connected piece of a mesh. A piece is a pane if at least 80 %
  of its area faces one direction or the exact opposite, as in a single flat face or a box about eight times as wide and long
  as it is thick. Everything else bends, curved open sheets too. The face normals must point outwards.
- Glass throws a soft shadow and no caustics: the bright spots of light gathered by a ball or a lens are missing. A flat pane
  made with Transmission blocks the lamps' and the sun's direct light.
- Soft shadows of area lamps: in scenes of up to four lamps (the sun not counted) a half-shadow is drawn from 64 points of the lamp.
  With more lamps it is 16, and a large lamp's shadow can show visible steps.
- Solid glass, three limits: an IOR below 1 is drawn as 1. Shade Smooth over sharp glass rims can break into jagged pieces, Auto Smooth cures it.
  If a glass object's size is animated, its first exported frame decides whether it counts as a pane.
- Rough glass is drawn with 16 samples and shows a faint pattern from a roughness of about 0.3.
- A Volume Absorption node with fixed values colours solid glass by its thickness. Other volumes are ignored.
- Two shaders mixed become one surface with blended settings.
- One sun per scene: the strongest shines.
- Object motion blur, light linking, compositing, render passes and transparent backgrounds.
- An animated sky stays as in the first frame of the export.
- Generated coordinates are right for the mesh before its modifiers and only close after them.

## Checking the exporter

`exporter/tests/make_scenes.py` builds five small scenes and renders them with EEVEE for comparison.
`exporter/tests/all_nodes.py` builds a scene with every shader node; `reevee shaders SCENE_DIR` then builds
and compiles every material without rendering.
