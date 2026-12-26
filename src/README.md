# The Rust side: the way of one picture

This part reads the scene, decides what has to be computed, gives the graphics chip its work and writes the files. What the chip does with it is told in [`../shaders/README.md`](../shaders/README.md).

## One run, from start to end

1. **`main.rs`** reads the command line into `Opts` (`render/opts.rs`) and calls `render::run`. `film.rs` does this for many shots, each in a process of its own.
2. **`render/start.rs`**, once: `scene/load.rs` reads the folder (`scene/json.rs` says which words scene.json knows). `graph.rs` turns the Blender materials into shader code: `graph/lower.rs` from nodes to steps, `graph/prog.rs` from steps to Metal. `gpu/device.rs` starts compiling the kernels on several threads (`gpu/later.rs`). Meshes and pictures go to the chip (`gpu/mem.rs`, `gpu/accel.rs`).
3. **`render/shot.rs`**, once: looks at the whole shot. What moves, what never does? Things that never move become one tree for the rays. `points/layout.rs` spreads the points at which light is stored. `tie.rs` marks triangles that lie exactly on each other, so every run picks the same one. `fit.rs` says how much memory the shot needs and how much there is, before anything large is made for it.
4. **`render.rs`**, `run`: the plan of the light's stages, then the loop over the frames. For each frame:
   - what is different in this frame (`frame_set`), and the tree of the objects that move;
   - light: is there a change? Then only the points it reaches are computed again. While things move, light is worked out for every eighth frame and mixed in between;
   - the picture: raster, quick shading, edges, glass (steps 2 to 6 in the shaders' README);
   - the finished picture goes to the writers.
5. **`render/write.rs`**: four threads write JPEG, EXR or raw files. A file gets its real name only when it is whole. `room.rs` handles a full disk.

## The files

| File | What it is for |
|---|---|
| `render.rs` | the frame loop, and the light's plan |
| `render/opts.rs`, `start.rs`, `shot.rs`, `write.rs` | options; the parts that run once; the writers |
| `render/tween_plan.rs` | `--tween`: which frames can be made from their neighbours |
| `gpu.rs`, `gpu/` | the thin layer over Metal: `device`, `mem`, `accel`, `encode` (put a kernel into a command buffer), `probe` (asks the chip once whether several objects may go in one draw), `later` (kernels still being compiled) |
| `scene.rs`, `scene/` | the scene in memory; `json` its words, `load` the reader |
| `graph.rs`, `graph/` | Blender's material nodes to Metal |
| `points.rs`, `points/` | the light's points: `layout`, `fill` (points nobody looks at copy a neighbour), `par` (loops on all cores) |
| `types.rs`, `records.rs` | the records shared with the shaders, and how they are filled |
| `samples.rs`, `geometry.rs` | the 16 samples of a pixel; matrices and the camera |
| `bend.rs` | which glass is solid and bends light |
| `tie.rs` | triangles at the same place |
| `fit.rs` | does the shot fit into the memory: one sentence, a warning, or an error if it surely does not |
| `book.rs` | only for measuring: which line of the code made which buffer (`REEVEE_MEM=1..4`) |
| `store.rs` | finished light kept on disk (`--cache-dir`) |
| `prof.rs` | sends work to the chip and waits for it; with `--profile`, where the time goes |
| `testscene.rs` | a small house to try things with |

## Where the memory goes

- Vertices, triangles and normals stand once, in buffers that the chip and the CPU share (`render/start.rs`); `run` reads them there. Rust keeps no copy.
- One tree for all that stands still; an object has a tree of its own only if it moves or changes (`own_structures` in `render/shot.rs`).
- The lists of rays left for later start large and shrink after two pictures (`LaterSeen` in `types.rs`). A picture that needs more is **drawn again** with more room. What was
  worked out before the drawing has to be repeated then: see `tween_again` in `render.rs`.
- If the light never changes, all but its last pass is given back before the first picture (`setPurgeableState` in `render.rs`).

## Two rules

- **The same picture in every run.** Light is stored under a checksum, and pictures are compared byte for byte. So nothing may depend on the order in which threads finish.
- **The records in `types.rs` and `shaders/10_records.metal` are the same bytes.** A field added on one side only gives garbage without an error.
