# Where the material nodes come from

`shaders/nodes.metal` contains our own code for Blender's material nodes. Nobody opened Blender's or Cycles' source for it,
searched it or ported it. The formulas come from general knowledge of published algorithms. What each node does exactly was
measured by rendering test pictures in Blender 5.2.2 and reading the values.

The papers are named from general knowledge. Nobody opened them while writing, and Blender's manual was not available.

| Node | Source |
|---|---|
| Math, Vector Math, Mix, Map Range, Clamp, Separate and Combine XYZ | plain arithmetic; edge cases measured |
| Hue/Saturation/Value | the hexcone model (Smith 1978); neutral hue and limits measured |
| Mapping | scale, rotate, move; order measured |
| colour to value | the mean of R, G and B, as EEVEE does; measured |
| Noise | gradient noise with a quintic fade and twelve edge gradients (Perlin 2002), octaves as fractal Brownian motion, our own lattice hash on `pcg` (Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 2020, written from memory); gain 0.98 measured |
| Voronoi F1 | one random point per cell (Worley 1996), the hash `pcg3d` (the same JCGT article, from memory) |
| White Noise | the hash alone |
| Layer Weight, Fresnel | the dielectric Fresnel formula with c and g (Cook and Torrance 1982); its limits measured |
| Layer Weight, Facing | 1 - cos^k, k read from ten measured blends |
| Bump | the perturbed normal of Blinn 1978, slopes taken in the surface; Strength, Distance and Invert measured |
| Glass, Refraction, Principled with Transmission | Snell's law and the dielectric Fresnel formula at every face, total reflection inside, Beer's law for absorption; rough glass tilts the normal by the GGX distribution (Walter et al. 2007, named from general knowledge). Where the colour is applied was measured against Cycles |
| Image Texture | the picture read by the graphics chip, smoothed over the pixel's size |
| Normal Map | the bent normal in the surface's own directions; tangent space only |
| Wave, Brick, Checker, Gradient, Color Ramp, Bright/Contrast | put together from simpler nodes in `exporter/rv_nodes.py` (GPL), from general knowledge of what these nodes do |
| Emission, Diffuse, Transparent, Glossy, Principled, Add and Mix Shader | weights only; the light reflection is the renderer's (GGX with height-correlated Smith) |

Noise, Voronoi and White Noise have Blender's statistics, not its values: the same character, but the spots fall in other places.

Where EEVEE and Cycles differ, Reevee follows EEVEE. Two examples: arcsine outside -1 to 1 gives 0, and Compare treats
differences up to 0.00001 as equal.
