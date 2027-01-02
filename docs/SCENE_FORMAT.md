# The scene format (version 0)

A scene is a folder. One folder is one shot: things may move and change, the scene's lists stay the same.

| File | What it holds |
|---|---|
| `scene.json` | meshes, materials, textures, objects, lights, sky, colour |
| `geom.bin` | the geometry's numbers, little-endian |
| `tracks.json` | for every frame the camera and whatever differs from `scene.json` |
| an EXR file | the sky, seen all round (named in `scene.json`) |
| a `.cube` file | the 3D table that turns light into picture colours (named in `scene.json`) |
| image files | textures, usually in `tex/` |

`src/testscene.rs` writes a complete scene. To look at one: `target/release/reevee testscene --out examples/house`.

## Conventions

Metres, Z up, right-handed. A matrix is 16 numbers row by row, object to world, as Blender's `matrix_world`. A camera
and a light look along their own -Z; a camera's +Y is up. Colours are linear RGB unless a texture says sRGB. Unknown
fields are ignored. Fields marked * are required. A number in brackets is what Reevee takes if the field is missing.

## scene.json

- `version`: 0. `res`: [width, height]. `samples`: per pixel. `--res` and `--samples` replace them. `film`, `pass`, `frames`, `fps` and
  `shutter` are for people and other tools; Reevee does not use them. Motion blur comes from the cameras in `tracks.json`.
- `filter_size`: Blender's pixel filter size in pixels (1.5). `pixel_filter`: {`width`} says the same and goes first.
- `eevee`: {`light_threshold`}, read only with `--light-threshold`.
- `meshes`*: each has `name`, `positions`* (3 floats a vertex), `normals` (3 floats), `uv0` (2 floats), `indices`* (u32,
  three a triangle), `tri_material` (u16, the material slot of each triangle). Each of them is `{"offset", "count"}` or
  `[offset, count]`: the offset in bytes into `geom.bin`, a multiple of 4; the count in vertices, index values or triangles.
  Split a vertex where its normal or UV differs. `attributes`: further values per vertex for material graphs, by name:
  `{offset*, count*, components*}` (1 to 4 floats), the count in vertices. `uv0_name`: the name of the UV map in `uv0`, for graphs that ask for one by name.
- `materials`*: `name`, `base_color` (0.8 grey), `metallic` (0), `roughness` (0.5), `ior` (1.5), `specular` (0.5), `transmission` (0; glass is
  1), `alpha` (1), `emission` (black), `emission_strength` (0: set it, or nothing glows), `backface_cull` (false), `normal_strength` (1),
  `bsdf_weight` (1; the weight of all but the emission), `haze` (false; true: `world.haze` covers it).
  `alpha_mode`: `OPAQUE`, `CLIP`, `BLEND` or `HASHED`. Without it `render_method` decides, `BLENDED` or `DITHERED`, as in Blender.
  `transparent_shadow` (false): light passes where the surface is clear, by `shadow_alpha` (the value of `alpha`). Textures:
  `base_color_tex`, `metallic_tex`, `roughness_tex`, `alpha_tex`, `normal_tex`, `emission_tex`, each a number into
  `textures`. A texture multiplies the value; metallic reads its blue channel, roughness its green one. `graph`: see below. Beside a graph only `name`, `backface_cull` and `transparent_shadow` count.
- `textures`: `{"file"*, "colorspace"}`, the latter `sRGB` (without it) or `Non-Color`.
- `objects`*: `name`, `mesh` (a number), `materials` (a number for each slot), `matrix`*, `visible` (true), `cast_shadow` (true),
  `visible_camera` (true; false: only mirrors, light and shadows know it), `is_subject` (false; true: light is stored finest around it. If no
  object says so, all count). Many objects may use one mesh; it is stored once.
- `lights`: `name`, `type`* (`SUN`, `AREA`, `POINT`, `SPOT`), `color` (white), `energy` (0), `matrix`*, `visible` (true), `shadow` (true). SUN: `angle` in
  radians. AREA: `shape` (`SQUARE`, `RECTANGLE`, `DISK`, `ELLIPSE`) and `size` in metres. `glossy` (true or false): whether mirrors and shiny
  surfaces show the lamp; without the key they do not. POINT, SPOT: `size` is the radius.
  `bounces` (true): false = the lamp lights what it shines on, but that light is not thrown on (Blender: the light's Max Bounces 0; not for a SUN).
  A small lamp that moves then costs no new light store for each picture.
  SPOT: `spot` = [full cone angle in radians, blend]; a `matrix` scaled unevenly stretches the cone to an ellipse. Energy is in Blender's units: watts, for the sun W/m².
- `world`: `sky` (the EXR), `sky_strength` (1), `sun` (the sun's number in `lights`; without it the first `SUN`. One sun shines), `ambient`
  (linear RGB for all light but what the camera sees; without it the sky lights the scene), `ambient_strength` (1), `sky_rays` (with
  `ambient`: `"glossy"` lets mirrors see the sky), `haze` {`color`*, `strength` (1), `dist`* in metres, `max` (1)}.
- `color`: `lut` (the `.cube` file) and `shaper`, how light is spread over the table: `{"type": "srgb"}`, `{"type": "linear"}` or
  `{"type": "log2", "lo", "hi", "mid"}`, `lo` and `hi` in stops around `mid`.

**The sky** is an equirectangular picture, first row at the top. The direction d is at u = 0.5 - atan2(d.y, d.x) / 2π,
v = 0.5 - asin(d.z) / π, v counted from the top edge. The picture's centre looks along +X.

## tracks.json

`{"frames": [...]}`, one entry for each frame:

- `frame`: its number. `camera`*: `matrix`*, `lens_mm` (50), `sensor_width_mm` (36), `sensor_height_mm` (as the width; used with `VERTICAL`),
  `sensor_fit` (`AUTO`, `HORIZONTAL`, `VERTICAL`), `shift_x`, `shift_y`, `clip_start` (0.1), and for depth of field `dof` {`use_dof` (true),
  `focus_distance`, `aperture_fstop`}. The aperture is round. There is no far limit: `clip_end` is ignored.
- `camera_prev`, `camera_next`: the camera when the shutter opens and closes, for motion blur: `matrix` and `lens_mm`.
- `objects`: a list of `{"object": number or name, ...}` with any of `matrix`, `visible`, `mesh`, `materials`.
- `lights`, `materials`: `{"number": {the fields that change}}`. For a material with a graph that is `graph_set`: the inputs whose value
  changes, as `{"node id/in/socket": value}`, or `"node id/props/value"` for a Value or RGB node.

Every frame is compared with `scene.json`, not with the frame before. For a mesh that changes shape, write one mesh for each
shape and switch between them.

## Material graphs (g1)

`materials[i].graph` holds a flattened Blender node tree: `{"v": 1, "nodes", "links", "out"}`.

- `nodes`: `{id, type, name, props, in}`. `type` is Blender's node type, such as `ShaderNodeTexNoise`. `props` are the node's
  settings, `in` the values of its unlinked inputs.
- `links`: `[from id, from socket, to id, to socket, from type, to type]`.
- `out`: `{"surface": [node id, socket]}`.

If one material has a graph, all need one. `src/graph/node_tables.rs` lists the node types and the settings it knows. Anything
else is an error that names the material and the node.

Two nodes read pictures, and both work beside every other node:

- `ShaderNodeTexImage`: `props` are `image` (a number into `textures`), `projection` (`FLAT` or `BOX`, with
  `projection_blend` 0 to 1), `extension` (`REPEAT`, `EXTEND`, `CLIP`, `MIRROR`) and `interpolation` (`Linear`, `Closest`).
  Input `Vector`, outputs `Color` and `Alpha`. The file's numbers come out as they are; where a picture has holes, store its
  colour times its alpha, and divide in the graph if you need the plain colour.
- `ShaderNodeNormalMap`: `space` `TANGENT`, `uv_map`; inputs `Strength` and `Color`. It reads the mesh attribute
  `tan:<uv_map>`: the tangent in object space and the bitangent's sign, 4 floats a vertex.

Two optional settings of `ShaderNodeBsdfPrincipled` in `props` are for solid glass: `glass` (`GLASS`: the colour also tints the
mirror image, and counts whole at each face; `REFRACTION`: no mirror image) and `absorption` (three numbers, per metre, for red,
green and blue). Triangles of solid glass must be wound so that their normals point outwards. [BLENDER.md](BLENDER.md) says which
glass bends light and which counts as a flat pane.

The `*_tex` fields work only in scenes without graphs.
