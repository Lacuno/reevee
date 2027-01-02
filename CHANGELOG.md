# Changes

## Unreleased (branch `dev`)

**New, off unless you ask for it**
- `--local-mix 1`, together with `--move-mix`: in the frames between two light steps only the points whose own rays meet something that moved are computed, no longer everything the camera sees.
- `--grow-max 2000000`: a thing that grows from frame to frame (a floor being poured, a wall being plastered) no longer asks for new light in the whole scene.
- `--lamp-mix 0.05`: a lamp that is being turned up or down may lie a little further off the straight way between two light steps before the light is computed anew.
- Try them together with the switches from 0.1.3:
  `--later-rays 2 --bright-places 256 --move-mix 0.01 --local-mix 1 --grow-max 2000000 --lamp-mix 0.05`
- In three slow shots of a house film (2560x1440, 16 samples, M3 Max, one run each) the whole shot took 270 s instead of 349, 249 instead of 343 and 400 instead of 508.
  These were among the slowest shots of that film. Shots without such movement take as long as before.
- The price: the pictures differ from the ones without these three switches by 0.13 to 0.21 levels of 255 on average, by about 3 in the worst block of 16x16 pixels.

**Mended**
- A camera with a lens shift (Shift X or Y): what lay only in the shifted part of the picture got no stored light and came out black or far too dark. Every part of the renderer now takes the
  camera's window from one place, and the exporter hands over the shift of an orthographic camera too.
- With only some pictures of a shot rendered, a moving thing could be black in the first of them.

**New**
- A lamp with Max Bounces 0 in Blender (`"bounces": false` in scene.json) lights what it shines on, but that light is not thrown on. A small lamp that moves then no longer asks for new light in
  the whole scene. The sun ignores it.
- The program warns when a part of a picture has no stored light of its own.
- Tests for all this: `cargo test --release -- --test-threads 1` (needs the graphics chip) and `exporter/tests/lens_shift.py` (in Blender).

**Easier to read, same pictures**
- The source is tidied from end to end. The main function went from about 3,700 lines to just over 100 and now reads like a table of contents; names say what they hold; comments say why.
  Start with `src/README.md` and `shaders/README.md`, which follow one picture through the program.
- 25 pictures of real films are the same as before, byte for byte (EXR: pixel for pixel), and it is as fast as before.

**Faster**
- After a change, no light point is computed twice in the same pass.
- With `--shade-all` or another number of samples than usual, the shader for it is compiled from the start: 4 to 9 seconds less waiting in two test scenes.

**Mended too**
- `--debug id` without `--exr` wrote outside its buffer.

**Not tested yet:** the Blender add-on (it does not use these switches), upright pictures, glass with large movement.

Without these switches, a lens shift or a lamp with Max Bounces 0, every picture should stay as in 0.1.3, apart from the black first picture mended above.

## 0.1.3

**New, off unless you ask for it**
- Faster light for shots in which large things move: `--later-rays 2 --bright-places 256 --move-mix 0.01`, or "Faster Light for Moving Things" in the add-on. The light everywhere is computed only at every
  eighth frame or so (`--cache-every`). Between them, where large things move, the light on what the camera sees is computed for that very frame, so their shadows do not trail.
- How much it saves depends on the shot. In five short stretches of a house film (12 pictures each, 16 samples, M3 Max, one run each) the graphics chip needed 6.4 s for the light
  instead of 12.4 once (at 540x960), about the same in three, and 5.7 instead of 4.6 once (at 1080x1920).
- The price: the light is slightly rougher. In two of these stretches the mean difference from the normal way was 0.11 and 0.02 levels of 255.
- Beside a lamp or a shining material that fades, the light is then computed for each frame as soon as anything moves. That is slower, and closer to right: in a small test
  scene with a falling board the largest error (blocks of 16x16 pixels) was about 3 levels with fading lamps and 2 with a fading glow; without the switches it was 27 and 21.
- With `--tween 16`, frames in which large things move are then drawn in full.

**Known**
- `--move-mix 0.01` does not catch slim or small things that move fast: they can leave a faint shadow behind. `--move-mix 0.002` catches more and takes longer.

Without these switches every picture stays as in 0.1.2.

## 0.1.2

**Better pictures**
- Soft shadows of the sun on brick, plaster and other surfaces that Reevee treats as possibly see-through were grainy or showed fine stripes. Wide soft shadows
  are now smooth. In two test pictures the mean difference from a picture with 64 samples fell from 1.6 to 0.6 and from 1.1 to 0.7 levels of 255.

**Faster**
- Sunlit walls of brick with detailed materials: in three shots of a house film, 2560x1440, 16 samples, on an M3 Max, eight pictures each,
  the graphics chip needed 607 ms a picture instead of 799 without this change, 133 instead of 207, and 145 instead of 281.
- Of five other test scenes, two were about 15 % faster than with 0.1.1, three within 1 % of it. Six shots of older films with `--tween 16`: from 8 % faster to 2 % slower.
  (One run each; the times of 0.1.1 were measured the day before.)
- Shots in which things glow and other things move: the stored light is no longer computed anew for every step. How much that saves depends on the shot. With a test build of
  this change, one shot of 85 pictures took 41 s instead of 293, and one of 196 pictures 315 s instead of 1,023. It does not change the time of the two shots without changing glow that we checked.
- If the materials of a shot have a changing value that cannot be seen (a pattern whose strength is 0), the stored light is kept.

**Known**
- In the middle of a wide soft shadow on brick a faint band of grain can remain. It is weaker than the grain of 0.1.1.
- A shadow that is thin and faint can come out a little weaker on brick than with many samples.
- A shot with changing glow can need more memory: up to about 1.7 GB more in the one shot where we compared it.

## 0.1.1

**Mended**
- More than 16 samples with one to four soft lamps gave a garbage picture.
- Lamps with shadows switched off were too dark along edges.
- Sky pictures with a width that is not a multiple of 256 came out cropped or black. (Blender's exporter never writes those.)
- A sun that is hidden in the first frame still shone.
- Two materials whose numbers lie 64 apart on one object could be mixed up.
- Lamps that fade while objects grow or turn left wrong brightness behind.
- `--tween`: a frame that had to be drawn a second time could come out wrong.
- Strongly bent normal maps made painted walls whitish. Mirror images now use a normal that is turned back towards the surface, as in Cycles, and
  a bent surface no longer gets too much light from the sky. In our tests nearly all such surfaces came closer to Cycles. Rough metal under the sky,
  seen at a flat angle, moved slightly away from it.
- Reflections on rough, shiny floors were broken into pieces.
- Mirrors and shiny surfaces now show area lights, as in Cycles.
- If the graphics chip reports an error, Reevee stops with a message and writes no picture. Before, it wrote a faulty one.
- A file called `.jpg` is now always a whole picture. If you stop a render, an unfinished `.jpg.part` can stay behind; you can delete it.

**Mended in the Blender add-on**
- With the output set to a video format, renders at 1920x1080 and 2560x1440 stopped with an error. Very small render regions did too.
- If a scene needs too much memory, Blender now says so in plain words, and it shows a warning when memory is tight.
- After an error in the export, Show Details holds the whole error text.
- A material that Reevee cannot draw is named in the error message.

**Faster, and with less memory**
- Shots with moving objects: only the light of what changed is laid out again.
- Lamps that change by one common factor while objects move: their light is computed once and scaled (`--lamp-groups 0` switches it off).
- Many copies of the same object draw faster.
- Large scenes need up to about 40 % less memory, and Reevee says before drawing how much a shot needs.

**Slower**
- Single pictures of scenes with rough mirrors, or with area lamps that show up in shiny surfaces, can take about 3 % longer, because the new
  reflections are more work. We measured five scenes at 2560x1440: two were about 3 % slower than with 0.1.0, two less than 1 % slower, one 2 % faster.

**Code**
- The shaders are split into small files, and so are parts of the largest Rust files. `src/render.rs`, with the loop over the frames, is still
  long. Start reading at [src/README.md](src/README.md) and [shaders/README.md](shaders/README.md).
- `setup.sh` now asks for macOS 15, which the program needs. It used to accept macOS 14.

Light stored with `--cache-dir` by 0.1.0 is computed once more.
