# Reevee

Reevee is a renderer for animated scenes made in Blender. It is written in Rust and Metal and runs on Macs with Apple
chips. It reads a folder with a scene in its own simple format and writes one picture per frame.

![A terrace in the evening sun, rendered with Reevee](docs/images/terrace.jpg)

## Use it in Blender

You need a Mac with an Apple chip, macOS 15 or later, and Blender 5.2.

1. **[Download Reevee for Blender](https://github.com/Lacuno/reevee/releases/latest)**: take the file `reevee-…-macos-arm64.zip` and leave it zipped. If Safari unpacked it, download it with another browser or
   switch off "Open safe files after downloading" in Safari's settings.
2. In Blender: Edit > Preferences > Add-ons, the small arrow at the top right, "Install from Disk", choose the file.
3. In the Render properties choose Reevee as the render engine and press F12.

What the add-on carries over from Blender and what it does not: [docs/BLENDER.md](docs/BLENDER.md). Please read the [known limits](#known-limits) before you try a very large scene.
Watch the film about Reevee on [YouTube](https://www.youtube.com/@reevee-yt).

## Build it yourself

You need a Mac with an Apple chip and macOS 15 or later.

```
./setup.sh
./render_example.sh
```

`setup.sh` checks your Mac, tells you what is missing and asks before it installs anything. Then it builds Reevee.
`render_example.sh` writes a small house scene, renders one frame of it and opens the picture. Our own code makes the
whole scene; nothing is downloaded for it.

To render your own scene folder:

```
target/release/reevee render --scene SCENE_DIR --out OUT_DIR --frames 1-100 --res 2560x1440
```

The frames are named `frame.0001.jpg` and so on. `target/release/reevee` without arguments lists all options.

## Where scenes come from

From Blender, with the exporter in `exporter/`: [docs/BLENDER.md](docs/BLENDER.md) shows the two commands and lists what is
carried over. It is a first version. The add-on's sources are in [addon/](addon/README.md).

Any other program can write a scene as well. The format is described in [docs/SCENE_FORMAT.md](docs/SCENE_FORMAT.md), and
`src/testscene.rs` is a complete example in 240 lines.

## What it does

- sun, area, point and spot lights with soft shadows, traced in hardware on M3 and later
- sky light and several bounces, computed in world space and kept from frame to frame, so the light does not crawl
- glass that bends light, reflections, transparency, normal maps and image textures
- 30 of Blender's material node types, Image Texture and Normal Map among them, mixed freely in one material and turned into Metal code for each scene
- camera motion blur and depth of field
- Blender's colour look, through a 3D lookup table stored with the scene
- moving, appearing and changing objects
- JPEG output, and EXR with `--exr` (`--no-jpeg`: EXR only)

## What it does not do

- The program itself does not open `.blend` files: the add-on or the exporter hands the scene over.
- The 3D view in Blender shows EEVEE's picture. Reevee draws when you render.
- It runs only on Macs with Apple chips.
- Moving objects have no motion blur. Only the camera does.
- Solid glass bends light, flat panes do not: what is behind them shows straight through. No caustics, the bright spots of light behind a glass ball.
- No volumes, hair, subsurface scattering, caustics or displacement.
- Procedural noise has the same character as Blender's, but the spots fall in other places.
- A material node it does not know stops the render with an error that names the material and the node.
- It writes no video files.

## Speed

Measured with version 0.1.0. One real film: 87 shots, 11,242 frames at 2560x1440, 16 samples per pixel, on an M3 Max with a 40-core GPU and 48 GB of memory.

| | Whole film | Per frame | |
|---|---|---|---|
| EEVEE (Blender 5.2.2) | 4 h 29 min | 1.43 s | |
| Reevee | 44.2 min | 0.24 s | 6.1 times as fast |
| Reevee with `--tween 16` (experimental) | **26.1 min** | 0.14 s | 10.3 times as fast |

Please read the numbers with their conditions:

- Both Reevee films were rendered with `reevee film`, which draws two shots at once from 48 GB of memory on. EEVEE ran as one process.
  The 10.3 needs both: `--tween 16` and two shots at once. With less memory Reevee draws one shot at a time, which took 15 % longer
  on eleven of the shots (measured twice).
- The export from Blender is not counted. For two shots we timed it too, with an earlier build without `--tween`: 158 s in EEVEE against
  19 s, or 35 s with the export (middle of three runs); and 225 s against 24 s, or 81 s with the export (one run).
- `--tween 16` is experimental, for animations, and off unless you ask for it. It draws one frame in sixteen in full. The frames between take from their
  neighbours what still fits and draw the rest. We compared all 11,242 frames with the film rendered without it: edges and soft shadows on
  moving things can differ slightly, and in a few frames a thin line or a small reflection lacks a piece.
- EEVEE ran with the settings we used for our films: 16 samples, screen-space ray tracing at half resolution, motion blur.
- Measured on 23 and 24 December 2026: EEVEE and Reevee without `--tween` once, with `--tween 16` twice (26.6 and 26.1 min; in the first
  run, as in the one without `--tween`, eight of the 87 shots were slightly older versions of the scenes). It is one film, a house being built, on one machine. Your scenes will differ.
- Memory: one shot of this film took up to 16 GB, two at once up to 32 GB. A Mac with 16 GB is too small for its largest shots at this size.

## Known limits

- **Big scenes need a lot of memory.** Our two largest test scenes peak at 11 to 14 GB at 2560x1440 with `--tween 16`, a small room at 5 GB. A forest or
  other scattered detail can need far more. Reevee estimates the need before it draws the first frame and prints it beside what the graphics chip can use. If it looks tight it
  warns and goes on; it stops only when the scene cannot fit. For large scenes the estimate can be off by about a quarter, for small ones it can be much too high.
- Trees with many leaves can come out wrong: in one of our scenes the crowns were white on top and had a flat band through them.
- Reevee is made for animation. A single still picture is quicker in EEVEE, because the light is worked out first.
- A material can read at most four attributes. With more, the render stops with an error.
- `--tween` ("Faster Animation" in the add-on) is experimental. Things that move behind two or more glass panes or behind a half clear (alpha)
  surface, and mirror images seen through glass, can lose pieces or get patches.
- Tested on one Mac only: M3 Max, macOS 27.0, Xcode 27.3. M1 and M2 should work, with slower ray tracing. Nobody has tried.
- Rooms came out 12 to 14 % darker than a Cycles reference at the default of three bounces. `--bounces` raises it.
- A room made of one closed mesh is lit inside if a camera of the shot stands in it, or if one of its own faces is glass, transparent
  or not drawn from behind. Any other closed shell counts as a solid thing: no light is kept for its inside. The log names every mesh taken for a room.
- While something moves, the light bounced around it is computed at every eighth frame or more often and mixed in between. Behind a fast object
  a soft shadow can be missing or a faint trace of colour can stay. `--cache-every 1` computes it for every frame, which takes longer.
- `--later-rays 2 --bright-places 256 --move-mix 0.01` ("Faster Light for Moving Things" in the add-on) can save light time in shots where large things move; how much depends on the shot.
  The light is slightly rougher. Where a lamp or a shining material fades while things move, it can take longer than without. Off unless you ask for it.
- Lamps that only dim, switch or change colour cost almost nothing while nothing else moves (up to 12 lamps). While objects move, the same holds
  for lamps that all change by one common factor. Otherwise the light is computed again and again, a second or more each time.
- With depth of field, rough mirrors can show faint copies of what they reflect.
- Rooms lit by small glowing objects alone look mottled and come out darker than in Cycles. Lamps in their place give smooth light.
- Light from the sky and light bounced by other things follow bumps and normal maps only roughly. Strong bumps in the shade look flatter than in Cycles.
- Point and spot lamps are not visible themselves. EEVEE and Cycles draw them as bright balls.
- A very bright edge thinner than a pixel behind glass can flicker as single bright dots.
- The shadows of thin bars on patterned walls can look slightly rough.
- The first render of a scene takes longer, because its materials are compiled.
- The log's "left for later ... drawn again" is harmless: a list was too small, and the frame was drawn again with a larger one.

## Work with me

Reevee is free. If you need a renderer, an exporter or a slow pipeline made faster for your own work, you can hire me:
mail@chrisweiler.at

## Licence

MIT, see [LICENSE](LICENSE), except the folders `exporter/` and `addon/`, which use Blender's Python interface and are under GPL-3.0-or-later ([exporter/LICENSE](exporter/LICENSE)). The libraries it uses are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
Where the material nodes come from is written down in [docs/NODES.md](docs/NODES.md).

Independent project, not affiliated with Blender or the Blender Foundation.
