# The shaders: the way of one picture

These files are the part of the renderer that runs on the graphics chip. Each `kernel` is a small program that the chip starts once for every pixel, every light point or every entry of a list. The Rust side (`../src`, `render.rs` and the folder `render`) decides which kernel runs when, and with which buffers.

The words (instance, slot, base light, lean ...) are explained in [`../src/README.md`](../src/README.md#what-the-words-mean).

The numbered files are **one text** for the compiler, joined in the order of their numbers by `../build.rs`. So a file can use everything in the files before it. `nodes.metal` stands apart: it is put in front only for scenes that bring Blender materials of their own.

## What happens for one picture

**1. Light on the surfaces, at the start of a shot and where something changes.** Light from the sky, and light that walls and floors throw at each other, changes slowly along a surface. So it is worked out at points spread over the surfaces, not in every pixel.

| Step | File | Kernels |
|---|---|---|
| Where the points lie; move them out of walls | `40`, `41` | `light_place` |
| Which points a camera will ever ask for | `41` | `light_mark`, `light_reach`, `light_need` |
| The light itself, one pass for each bounce | `42` | `light_pass` |
| Something moved: which points does it touch? | `43` | `light_touch`, then `light_pass` for those |
| Mix, add up, copy | `44` | `light_mix`, `light_combine`, `light_fill` ... |

**2. What does each pixel show?** The chip's rasterizer draws the scene 16 times, each time shifted by a part of a pixel, and stores only the numbers of the object and the triangle: `50`, `raster_vertex`, `raster_solid`, `raster_with_alpha_test`.

**3. Most pixels are easy.** Every second pixel sends one ray to each lamp and to the sun (`lean_first_rays`, `22`). Then each pixel that shows one even surface gets four samples (`quick_shade`, `20`). Pixels behind glass go through `layers_shade` and `layers_sum` (`33`), or `quick_layers` (`21`) where rays are traced in place.

**4. Look at the neighbours.** `quick_decide` (`22`) finishes a pixel, or puts it on a list for more work:

| List | Why | Kernels |
|---|---|---|
| sun | the edge of the sun's shadow | `quick_sun` (`22`) |
| lamps | the edge of a lamp's shadow | `quick_lamp_rays` (`22`), `lamps_ask`, `lamps_trace`, `lamps_sum` (`32`), `quick_lamps` (`22`) |
| all | several surfaces in one pixel | `lean_plan`, `lean_shade1`, `lean_look`, `lean_shade2`, `lean_join` (`30`, `33`) |

**5. Rays that were put off.** Tracing a ray inside a big kernel is slow. So the big ones only write down which mirror images and shadow rays they need (`21`); small kernels work the lists off (`31`: `late_mirror`, `mirror_sun`, `late_ask`, `late_trace`), and `lean_sum` or `layers_sum` add the results. This happens in scenes whose lamps are all rectangles and that have materials of their own; elsewhere the rays are traced in place.

**6. Light becomes colour.** `view_transform` (`17`) turns the sum into what the screen shows, with Blender's colour look.

`render` (`20`) with `shade_full` (`18`) is the long way: all 16 samples of a pixel, with every ray. It is what the quick way is compared with. Whole pictures take it with another number of samples, with lens blur, with more than 31 lamps, or with `--shade-all`.

## With `--tween`

Only one picture in 16 is drawn as above. For the others, `tween_seen` (`61`) notes what each pixel shows, `tween` (`62`) fetches that place from the finished pictures before and after, and `tween_test` (`63`) compares the two. Where they agree the pixel is done; the rest goes through the steps above.

## What all of them use

| File | Holds |
|---|---|
| `10_records` | the records shared with Rust (`../src/types.rs`, `../src/records`). Change both sides together |
| `11_flags_scene` | the switches `F_*`, `Scene` (all buffers of the scene in one handle) |
| `12_surface_inputs`, `14_surface` | from a hit to a material |
| `13_rays` | the nearest hit, shadow rays through glass |
| `15_light_lookup` | reading the light of step 1 |
| `16_light` | sky, sun, lamps, highlights |
| `17_shade_simple` | what a mirror image shows |

## Before you change something

- `ZN_PART` cuts the text into two libraries that compile side by side: 1 for the pictures, 2 for the light (files `40` to `44`). A file inside such a block opens and closes it itself.
- `ZN_...` names are switches set for one scene: `ZN_SOLID_GLASS`, `ZN_SOFT_LAMP_COUNT` few lamps, `ZN_ONLY_RECTANGLE_LAMPS`, `ZN_GRAPHS` own materials, `ZN_NO_ROUGH_MIRRORS` (`src/rough_mirrors.rs`).
- An order of additions, a `min`, a larger array: each can change the last digit of a picture or cost a tenth of the speed. Compare raw pictures (`--raw`) and times before and after.
