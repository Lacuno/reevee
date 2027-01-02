# The Rust side: the way of one picture

This part reads the scene, decides what has to be computed, gives the graphics chip its work and writes the files. What the chip does with it is told in [`../shaders/README.md`](../shaders/README.md).

## One run, from start to end

1. **`main.rs`** hands the command line to `command_line.rs`, which fills `Options` (`render/options.rs`), and calls
   `render::render_shot`. `film.rs` does this for many shots, each in a process of its own.
2. **`render/start.rs`**, once: `scene/load.rs` reads the folder (`scene/json.rs` says which words scene.json knows).
   `graph/` turns the Blender materials into shader code. `gpu/device.rs` starts compiling the kernels on several
   threads. Meshes and pictures go to the chip.
3. **`render/shot.rs`**, once: looks at the whole shot. What moves, what never does? Things that never move become one
   tree for the rays. `points/` spreads the points at which light is stored. `coincident_faces.rs` marks triangles that lie exactly
   on each other, so every run picks the same one. `memory_need.rs` says how much memory the shot needs and how much
   there is, before anything large is made for it.
4. **`render.rs`**, `render_shot`: the plan of the light (`render/light_plan.rs`), then the loop over the frames. For each frame:
   - what it shows (`render/shot_scene.rs`), and the tree of the objects that move;
   - the light (`render/light_update.rs`): is there a change? Then only the points it reaches are computed again. While
     things move, light is worked out for every eighth frame and mixed in between;
   - the picture (`render/draw.rs`): raster, quick shading, edges, glass (steps 2 to 6 in the shaders' README);
   - the finished picture goes to the writers.
5. **`render/write.rs`**: four threads write JPEG, EXR or raw files. A file gets its real name only when it is whole.
   `disk_full.rs` handles a full disk.

## The files

| File | What it is for |
|---|---|
| `command_line.rs`, `usage.txt` | the options of `render`, and the text that explains them |
| `render.rs` | the loop over the frames |
| `render/scene_state.rs`, `picture.rs`, `camera_samples.rs` | the scene state of one frame on the chip; the record of one picture; its 16 samples |
| `render/unlit.rs`, `probe.rs` | warns of places without stored light; prints single pixels (`--pick`, `--ref-probe`) |
| `render/options.rs`, `start.rs`, `shot.rs`, `report.rs`, `write.rs` | options; the parts that run once; the lines of the log; the writers |
| `render/timeline.rs`, `shot_scene.rs`, `still_objects.rs`, `motion.rs` | what changes in the shot; what one frame shows; what never moves; how large a movement is in the picture |
| `render/light_store.rs` | the buffers of the stored light |
| `render/light_plan.rs`, `order.rs` | for which frames light is computed; the order in which the pictures are drawn |
| `render/light_base.rs`, `light_passes.rs`, `light_seen.rs`, `light_bright.rs`, `light_emitters.rs` | the light of the base frame: all its passes; which points anybody needs; small bright surfaces; things that glow |
| `render/light_update.rs`, `light_step.rs`, `light_reach.rs`, `light_mix.rs`, `light_local.rs`, `light_difference.rs` | the light when something changes: one step to new light; which points a change reaches; mixing between two moments; only what is seen; what differs between two scene states |
| `render/draw.rs`, `draw_quick.rs`, `draw_between.rs`, `raster.rs` | one picture: the choice of the way; the quick way; taken from its neighbours (`--tween`); what each sample hits first |
| `render/tween_plan.rs` | `--tween`: which frames can be made from their neighbours |
| `gpu.rs`, `gpu/` | the thin layer over Metal: `device`, `library` and `pipelines` (the kernels by name), `later` (kernels still being compiled), `memory`, `textures`, `ray_structures`, `encode` (put a kernel into a command buffer), `probe` (asks the chip once whether several objects may go in one draw) |
| `scene.rs`, `scene/` | the scene in memory; `json` its words, `load` the reader, `geometry_file`, `images` and `tracks_file` its parts |
| `graph.rs`, `graph/` | Blender's material nodes to Metal: `reader` and `node_tables` from nodes to steps, `fold` computes what is constant, `compile` from steps to Metal |
| `points.rs`, `points/` | the light's points: `layout`, `mesh_facts` (how fine), `sources` (points nobody looks at copy a neighbour), `par` (loops on all cores) |
| `types.rs`, `records.rs`, `records/` | the records shared with the shaders, and how they are filled |
| `samples.rs`, `geometry.rs` | the 16 samples of a pixel; matrices and the camera (`CameraWindow`: the one description of what a camera sees, lens shift and all; take it, never work it out again) |
| `solid_glass.rs`, `rough_mirrors.rs`, `compiled_flags.rs` | which glass bends light; can there be a blurred mirror; what the shaders can leave out for this scene |
| `coincident_faces.rs`, `coincident_faces/` | triangles at the same place |
| `late_rays.rs` | room for the rays that are left for later |
| `memory_need.rs` | does the shot fit into the memory: one sentence, a warning, or an error if it surely does not |
| `memory_book.rs` | only for measuring: which line of the code made which buffer (`REEVEE_MEM=1..4`) |
| `light_files.rs` | finished light kept on disk (`--cache-dir`) |
| `profiler.rs` | sends work to the chip and waits for it; with `--profile`, where the time goes |
| `disk_full.rs`, `fetched_pictures.rs` | a full disk and the end after an error; `--ahead` |
| `picture_tools.rs`, `testscene.rs` | numbers about EXR files, a small house to try things with |

## What the words mean

**Three things are counted, and each index says which.** An *object* is an entry of scene.json. An *instance* is an object that the shot ever shows, with triangles; the chip knows only these. A *triangle* lies in a mesh. So `object_index`, `instance_index`, `triangle_index`, `mesh_index`, `material_index`, `point_index`; `object_of_instance[instance_index]` leads from one to the other. Lists are named after what they hold, "`x_of_y`" is asked with a `y`. A `frame_number` is the number of a picture (it may start at 1444), a `track_index` is an entry of `scene.tracks`. They are plain numbers, not types of their own. A bit mask ends in `_bits` or `_mask`, a number of bytes in `_byte_count`; `_bytes` are the bytes themselves.

| Word | Meaning |
|---|---|
| shot, frame | the run of pictures of one scene folder; one picture of it. (The record `FrameRecord` is what the kernels know of a picture or of a light pass) |
| scene state | all that one frame shows: where things stand, which meshes, which materials and lamps (`SceneState`) |
| track, track key | a row of tracks.json: what changes in one frame; the name of a value that changes |
| base frame | the middle frame of the shot. Its light is computed in full (the *base light*), that of all others worked out from it |
| second base | a second light computed in full and kept, for a lamp or an emitter that stands for a while where it was not in the base frame |
| light keyframe | a frame for which light is computed; the frames between two of them mix their light (`--cache-every`) |
| point | a place on a surface where light is stored. *Seen*: a camera of the shot shows it. *Copy*: nobody sees it, it takes its light from a neighbour |
| pass | one round of the light over all points: pass 0 the sky, sun and lamps, each further one a bounce more |
| slot | room for the light of one lamp (or group of lamps) whose strength alone changes: stored at strength 1, scaled for each picture. A *material slot* is Blender's: the n-th material of an object |
| emitter | a surface that glows |
| bright place | a place on a small, very bright surface that gets a ray from every seen point, because chance would miss it |
| attached | an object that only rattles: for the light it stays where it is in the base frame (`--cache-attach`) |
| coincident faces | two triangles at the same place. Which one a ray reports is chance, so a second query settles it |
| quick way | four samples a pixel first, all 16 only where they differ |
| lean | an edge pixel's surfaces are shaded once each, not for each of the 16 samples |
| kept lamps | a few lamps of a pixel whose light is stored one by one, those with an uncertain shadow first: so only their shadows have to be asked again |
| late rays | rays that a large kernel writes into a list and a small one traces afterwards |
| tween | a picture taken from the finished ones before and after it (`--tween`) |
| lamp, sun, sky | a lamp of the scene; the one sun; the light from everywhere else |

Some words of the log, the switches and the `REEVEE_*` variables are older than these names, and scripts read them: "key stage" is the base frame, "anchor" a light keyframe, "glow" an emitter, "tie" coincident faces, "cache" the stored light.

## Where the memory goes

- Vertices, triangles and normals stand once, in buffers that the chip and the CPU share (`render/start.rs`); the other parts read them there. Rust keeps no copy.
- One tree for all that stands still; an object has a tree of its own only if it moves or changes (`render/shot.rs`).
- The lists of rays left for later start large and shrink after two pictures (`LateRaysUsed` in `late_rays.rs`). A picture that needs more is **drawn again** with more room. What was
  worked out before the drawing has to be repeated then: see `encode_preparation_again` in `render/draw_quick.rs`.
- If the light never changes, all but its last pass is given back before the first picture (`setPurgeableState` in `render/light_update.rs`).

## Two rules

- **The same picture in every run.** Light is stored under a checksum, and pictures are compared byte for byte. So nothing may depend on the order in which threads finish.
- **The records in `types.rs` and `shaders/10_records.metal` are the same bytes.** A field added on one side only gives garbage without an error.
