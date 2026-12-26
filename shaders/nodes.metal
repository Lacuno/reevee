// Reevee's material nodes: pure functions, no bindings. src/graph.rs writes calls to them, one function per material shape.
//
// Clean-room (MIT): written from general knowledge of published algorithms and from measurements of Blender as a black box.
// The source of every node is logged in docs/NODES.md. Never consult Blender's or Cycles' code here.
#include <metal_stdlib>
using namespace metal;

#ifndef ZN_MAX_ATTR
#define ZN_MAX_ATTR 4 // graph.rs MAX_ATTR; the test tool sets 8
#endif

#ifdef ZN_IMAGES // (graph.rs defines it for scenes whose graphs read pictures, or whose bumps read attributes; all others compile without this part)
struct TexArg { texture2d<float> t; }; // the scene's pictures, by number
#endif

// The shading point, filled by the renderer .
struct ZnCtx {
  float3 P_obj;       // position in the object's space ("Object" coordinates)
  float3 P;           // world position
  float3 N, Ng;       // shading and geometric normal, world, unit, on the viewer's side
  float3 I;           // unit vector from the point to the viewer (or back along the ray)
  float view_dist;    // distance from the camera
  float fp, fp_obj;   // width of the pixel's (or ray's) footprint on the surface in world and object units; 0 = no filtering
  float back;         // 1 on the back of the face
  bool bump;          // false: leave the bumps out (light that arrives over an area, the light cache)
  float3x3 to_obj;    // world to object, the linear part (bump: moves P_obj along with P)
  float4 attr[ZN_MAX_ATTR]; // Material::attributes, in order; a scalar x as (x, x, x, 1), a UV as (u, v, 0, 1)
#ifdef ZN_IMAGES
  device const TexArg* tex;
  float3x3 to_world;  // object to world, the linear part
  float3 g1, g2;      // how the triangle's barycentric coordinates 1 and 2 change with the world position (their gradients)
  float4 d1[ZN_MAX_ATTR], d2[ZN_MAX_ATTR]; // attr's change along them: corner 1 - corner 0, corner 2 - corner 0
  float3 w1, w2;      // the two axes of the pixel's footprint on the surface, full width, world; w1 is the long one
#endif
};

// What a material is at the point. Outgoing light = bsdf * Principled(base, ...) + Lambert(diffuse) + GGX(glossy, glossy_rough)
// + emission + behind * (what lies behind). The weights are already in diffuse, glossy, emission and behind.
struct ZnSurface {
  float3 base;
  float bsdf, metallic, rough, ior, spec, transmission;
  float3 N;           // the Principled's normal, bumped
  float3 diffuse, glossy;
  float glossy_rough;
  float3 emission, behind;
  float3 Nd;          // the normal of diffuse and glossy: never bumped
};

static ZnSurface zn_unset() {
  ZnSurface s;
  s.base = float3(1, 0, 1); s.bsdf = 0; s.metallic = 0; s.rough = 1; s.ior = 1.5; s.spec = 0; s.transmission = 0;
  s.N = s.Nd = float3(0, 0, 1); s.diffuse = 0; s.glossy = 0; s.glossy_rough = 1; s.emission = float3(1, 0, 1); s.behind = 0;
  return s;
}

// ---- conversions between socket types
static float3 zn_f2v(float x) { return float3(x); }
static float4 zn_f2c(float x) { return float4(x, x, x, 1); }
static float zn_v2f(float3 v) { return (v.x + v.y + v.z) / 3.0f; }
static float4 zn_v2c(float3 v) { return float4(v, 1); }
static float zn_c2f(float4 c) { return (c.r + c.g + c.b) / 3.0f; } // EEVEE: the mean (Cycles: the luminance)
static float3 zn_c2v(float4 c) { return c.rgb; }

// ---- the shading point
static float3 zn_object(thread const ZnCtx& c) { return c.P_obj; }
static float3 zn_position(thread const ZnCtx& c) { return c.P; }
static float3 zn_normal(thread const ZnCtx& c) { return c.N; }
static float3 zn_true_normal(thread const ZnCtx& c) { return c.Ng; }
static float3 zn_incoming(thread const ZnCtx& c) { return c.I; }
static float zn_backfacing(thread const ZnCtx& c) { return c.back; }
static float zn_view_distance(thread const ZnCtx& c) { return c.view_dist; }
static float zn_footprint_object(thread const ZnCtx& c) { return c.fp_obj; }
static float zn_footprint_world(thread const ZnCtx& c) { return c.fp; }
static float4 zn_attr0(thread const ZnCtx& c) { return c.attr[0]; }
static float4 zn_attr1(thread const ZnCtx& c) { return c.attr[1]; }
static float4 zn_attr2(thread const ZnCtx& c) { return c.attr[2]; }
static float4 zn_attr3(thread const ZnCtx& c) { return c.attr[3]; }
#if ZN_MAX_ATTR > 4
static float4 zn_attr4(thread const ZnCtx& c) { return c.attr[4]; }
static float4 zn_attr5(thread const ZnCtx& c) { return c.attr[5]; }
static float4 zn_attr6(thread const ZnCtx& c) { return c.attr[6]; }
static float4 zn_attr7(thread const ZnCtx& c) { return c.attr[7]; }
#endif
static float zn_attr_fac(float4 a) { return (a.x + a.y + a.z) / 3.0f; }

// ---- Math
static float zn_add(float a, float b) { return a + b; }
static float zn_sub(float a, float b) { return a - b; }
static float zn_mul(float a, float b) { return a * b; }
static float zn_div(float a, float b) { return b == 0.0f ? 0.0f : a / b; }
static float zn_muladd(float a, float b, float c) { return a * b + c; }
static float zn_pow(float a, float b) {
  if (b == 0.0f) return 1.0f;
  if (a == 0.0f) return 0.0f;
  if (a > 0.0f) return pow(a, b);
  if (abs(b - rint(b)) > 1e-3f) return 0.0f; // no real result (EEVEE takes an exponent this close to a whole one as whole)
  float r = pow(-a, b);
  return (int(rint(b)) & 1) ? -r : r;
}
static float zn_log(float a, float b) { return a > 0.0f && b > 0.0f && b != 1.0f ? log(a) / log(b) : 0.0f; }
static float zn_sqrt(float a) { return a > 0.0f ? sqrt(a) : 0.0f; }
static float zn_invsqrt(float a) { return a > 0.0f ? rsqrt(a) : 0.0f; }
static float zn_abs(float a) { return abs(a); }
static float zn_exp(float a) { return exp(a); }
static float zn_min(float a, float b) { return min(a, b); }
static float zn_max(float a, float b) { return max(a, b); }
static float zn_less(float a, float b) { return a < b ? 1.0f : 0.0f; }
static float zn_greater(float a, float b) { return a > b ? 1.0f : 0.0f; }
static float zn_sign(float a) { return sign(a); }
static float zn_compare(float a, float b, float eps) { return abs(a - b) <= max(eps, 1e-5f) ? 1.0f : 0.0f; }
static float zn_round(float a) { float f = floor(a); return a - f >= 0.5f ? f + 1.0f : f; } // -0.5 gives 0
static float zn_floor(float a) { return floor(a); }
static float zn_ceil(float a) { return ceil(a); }
static float zn_trunc(float a) { return trunc(a); }
static float zn_fract(float a) { return a - floor(a); }
static float zn_modulo(float a, float b) { return b == 0.0f ? 0.0f : a - b * trunc(a / b); }
static float zn_floormod(float a, float b) { return b == 0.0f ? 0.0f : a - b * floor(a / b); }
static float zn_wrap(float a, float hi, float lo) { float r = hi - lo; return r == 0.0f ? lo : a - r * floor((a - lo) / r); }
static float zn_snap(float a, float b) { return b == 0.0f ? 0.0f : floor(a / b) * b; }
static float zn_pingpong(float a, float b) { return b == 0.0f ? 0.0f : abs(zn_fract((a - b) / (b * 2.0f)) * b * 2.0f - b); }
static float zn_sin(float a) { return sin(a); }
static float zn_cos(float a) { return cos(a); }
static float zn_tan(float a) { return tan(a); }
static float zn_asin(float a) { return abs(a) <= 1.0f ? asin(a) : 0.0f; } // EEVEE: 0 outside (Cycles: clamped)
static float zn_acos(float a) { return abs(a) <= 1.0f ? acos(a) : 0.0f; }
static float zn_atan(float a) { return atan(a); }
static float zn_atan2(float a, float b) { return a == 0.0f && b == 0.0f ? 0.0f : atan2(a, b); }
static float zn_radians(float a) { return a * (M_PI_F / 180.0f); }
static float zn_degrees(float a) { return a * (180.0f / M_PI_F); }
static float zn_clamp01(float a) { return clamp(a, 0.0f, 1.0f); }
static float4 zn_clamp01c(float4 a) { return clamp(a, 0.0f, 1.0f); }

// ---- Vector Math, Separate and Combine XYZ
static float3 zn_vmul(float3 a, float3 b) { return a * b; }
static float3 zn_vadd(float3 a, float3 b) { return a + b; }
static float3 zn_vsub(float3 a, float3 b) { return a - b; }
static float3 zn_vdiv(float3 a, float3 b) { return float3(zn_div(a.x, b.x), zn_div(a.y, b.y), zn_div(a.z, b.z)); }
static float3 zn_vcross(float3 a, float3 b) { return cross(a, b); }
static float zn_vdot(float3 a, float3 b) { return dot(a, b); }
static float zn_vdistance(float3 a, float3 b) { return length(a - b); }
static float zn_vlength(float3 a) { return length(a); }
static float3 zn_vnormalize(float3 a) { float l = length(a); return l > 0.0f ? a / l : float3(0.0f); }
static float3 zn_vscale(float3 a, float s) { return a * s; }
static float zn_x(float3 a) { return a.x; }
static float zn_y(float3 a) { return a.y; }
static float zn_z(float3 a) { return a.z; }
static float3 zn_xyz(float x, float y, float z) { return float3(x, y, z); }

// ---- Mix. t is clamped by the caller where the node says so; the alpha follows the factor in MIX and stays A's otherwise
static float zn_mix_float(float t, float a, float b) { return a * (1.0f - t) + b * t; }
static float3 zn_mix_vector(float t, float3 a, float3 b) { return a * (1.0f - t) + b * t; }
static float4 zn_mix(float t, float4 a, float4 b) { return a * (1.0f - t) + b * t; }
static float4 zn_blend(float t, float4 a, float3 r) { return float4(a.rgb * (1.0f - t) + r * t, a.a); }
static float4 zn_mix_multiply(float t, float4 a, float4 b) { return zn_blend(t, a, a.rgb * b.rgb); }
static float4 zn_mix_add(float t, float4 a, float4 b) { return zn_blend(t, a, a.rgb + b.rgb); }
static float4 zn_mix_subtract(float t, float4 a, float4 b) { return zn_blend(t, a, a.rgb - b.rgb); }
static float4 zn_mix_screen(float t, float4 a, float4 b) { return zn_blend(t, a, 1.0f - (1.0f - a.rgb) * (1.0f - b.rgb)); }
static float4 zn_mix_darken(float t, float4 a, float4 b) { return zn_blend(t, a, min(a.rgb, b.rgb)); }
static float4 zn_mix_lighten(float t, float4 a, float4 b) { return zn_blend(t, a, max(a.rgb, b.rgb)); }
static float4 zn_mix_difference(float t, float4 a, float4 b) { return zn_blend(t, a, abs(a.rgb - b.rgb)); }
static float4 zn_mix_overlay(float t, float4 a, float4 b) {
  return zn_blend(t, a, select(1.0f - 2.0f * (1.0f - a.rgb) * (1.0f - b.rgb), 2.0f * a.rgb * b.rgb, a.rgb < 0.5f));
}
static float4 zn_mix_divide(float t, float4 a, float4 b) { return zn_blend(t, a, select(a.rgb / b.rgb, a.rgb, b.rgb == 0.0f)); }

// ---- Map Range, Clamp
static float zn_maprange(float x, float a0, float a1, float b0, float b1) { return a1 == a0 ? 0.0f : b0 + (x - a0) / (a1 - a0) * (b1 - b0); }
static float zn_maprange_clamp(float x, float a0, float a1, float b0, float b1) {
  return clamp(zn_maprange(x, a0, a1, b0, b1), min(b0, b1), max(b0, b1));
}
static float zn_clamp(float x, float lo, float hi) { return min(max(x, lo), hi); }
static float zn_clamp_range(float x, float a, float b) { return clamp(x, min(a, b), max(a, b)); }

// ---- Hue Saturation Value: the hexcone model (Smith 1978, general knowledge)
static float4 zn_hsv(float hue, float sat, float val, float fac, float4 c) {
  float hi = max3(c.r, c.g, c.b), lo = min3(c.r, c.g, c.b), d = hi - lo;
  float s = hi != 0.0f ? d / hi : 0.0f, h = 0.0f;
  if (s != 0.0f) {
    if (hi == c.r) h = (c.g - c.b) / d;
    else if (hi == c.g) h = 2.0f + (c.b - c.r) / d;
    else h = 4.0f + (c.r - c.g) / d;
    h /= 6.0f;
  }
  h = zn_fract(h + hue + 0.5f); // 0.5 leaves the hue
  s = clamp(s * sat, 0.0f, 1.0f);
  float v = hi * val;
  float3 k = saturate(abs(fract(h + float3(0.0f, 2.0f, 1.0f) / 3.0f) * 6.0f - 3.0f) - 1.0f);
  float3 r = v * (1.0f - s + s * k);
  return float4(max(c.rgb * (1.0f - fac) + r * fac, 0.0f), c.a);
}

// ---- Mapping, Point: scale, then rotate about X, Y, Z, then move
static float3 zn_mapping_point(float3 v, float3 loc, float3 rot, float3 scale) {
  v *= scale;
  float3 s = sin(rot), c = cos(rot);
  v = float3(v.x, c.x * v.y - s.x * v.z, s.x * v.y + c.x * v.z);
  v = float3(c.y * v.x + s.y * v.z, v.y, -s.y * v.x + c.y * v.z);
  v = float3(c.z * v.x - s.z * v.y, s.z * v.x + c.z * v.y, v.z);
  return v + loc;
}

// ---- hashes: pcg and pcg3d (Jarzynski and Olano, JCGT 2020), written from memory, the paper not opened
static uint zn_pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
static uint3 zn_pcg3d(uint3 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}

// ---- White Noise: one random value per input. Our own hash: the statistics are Blender's, the single values are not.
static float zn_white_value(float3 v) { return float(zn_pcg3d(as_type<uint3>(v + 0.0f)).x) * 2.3283064365386963e-10f; }
static float3 zn_white_color(float3 v) { return float3(zn_pcg3d(as_type<uint3>(v + 0.0f))) * 2.3283064365386963e-10f; }

// ---- Noise: gradient noise (Perlin 2002, general knowledge: twelve edge gradients, the quintic fade) with a nested lattice
// hash of pcg; octaves summed as fractal Brownian motion, all on one lattice (measured: docs/NODES.md).
static float zn_grad(uint h, float3 p) {
  uint e = uint((ulong(h) * 12u) >> 32u); // the edge: which axis it leaves out (3) times the signs of the other two (4)
  float2 q = e < 4u ? p.xy : (e < 8u ? p.yz : p.zx);
  return ((e & 1u) ? -q.x : q.x) + ((e & 2u) ? -q.y : q.y);
}
static float zn_perlin(float3 p) {
  float3 i = floor(p), f = p - i;
  uint3 a = uint3(int3(i));
  float3 w = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
  uint z0 = zn_pcg(a.z), z1 = zn_pcg(a.z + 1u);
  uint4 y = uint4(zn_pcg(a.y + z0), zn_pcg(a.y + 1u + z0), zn_pcg(a.y + z1), zn_pcg(a.y + 1u + z1));
  float4 lo, hi;
  for (uint k = 0; k < 4; k++) {
    float3 q = f - float3(0.0f, float(k & 1u), float(k >> 1u));
    lo[k] = zn_grad(zn_pcg(a.x + y[k]), q);
    hi[k] = zn_grad(zn_pcg(a.x + 1u + y[k]), q - float3(1, 0, 0));
  }
  float4 x = mix(lo, hi, w.x);
  float2 r = mix(x.xz, x.yw, w.y);
  return mix(r.x, r.y, w.z);
}
constant float ZN_NOISE_GAIN = 0.98f; // the measured spread of Blender's output over this noise's own (0.1324 / 0.1352; docs/NODES.md)

// How much of an octave is left after averaging over a square of w cells: fitted to this noise (within 0.011 up to 4
// cells, and Blender's own falls the same way; docs/NODES.md), then led to 0 at 8 cells so that far octaves cost nothing.
static float zn_octave_left(float w) {
  if (w <= 0.0f) return 1.0f;
  return pow(1.0f + pow(w * 1.399f, 2.65f), -0.3774f) * (1.0f - smoothstep(4.0f, 8.0f, w));
}

// fp: the pixel's width in the units of p before scaling. Octaves finer than the pixel fade to their mean instead of
// sparkling, as averaging many samples in the pixel would do; a faded octave costs nothing.
static float zn_noise(float3 p, float scale, float detail, float rough, float lacunarity, float fp) {
  p *= scale;
  fp *= abs(scale);
  detail = clamp(detail, 0.0f, 15.0f);
  int whole = int(detail);
  float part = detail - float(whole), amp = 1.0f, total = 0.0f, sum = 0.0f;
  for (int o = 0; o <= whole + 1; o++) {
    float a = o <= whole ? amp : amp * part;
    if (a <= 0.0f) break;
    float left = zn_octave_left(fp);
    if (left > 0.0f) sum += a * left * zn_perlin(p);
    total += a;
    amp *= rough; p *= lacunarity; fp *= lacunarity;
  }
  return clamp(0.5f + 0.5f * ZN_NOISE_GAIN * sum / total, 0.0f, 1.0f);
}

// ---- Voronoi F1, Euclidean: one random point per cell (Worley 1996, general knowledge).
// Returns the distance (x) and the nearest cell's random colour (yzw).
static float4 zn_voronoi_f1(float3 p, float scale, float randomness) {
  p *= scale;
  float3 i = floor(p), f = p - i;
  float best = 1e30f;
  int3 cell = int3(0);
  for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        int3 c = int3(x, y, z);
        float3 r = float3(zn_pcg3d(uint3(int3(i) + c)) >> 8u) * (1.0f / 16777216.0f);
        float3 d = float3(c) + mix(float3(0.0f), r, clamp(randomness, 0.0f, 1.0f)) - f;
        float q = dot(d, d);
        if (q < best) { best = q; cell = int3(i) + c; }
      }
  float3 col = float3(zn_pcg3d(uint3(cell) ^ uint3(0xA511E9B3u, 0x63D83595u, 0x1F1D8E33u)) >> 8u) * (1.0f / 16777215.0f);
  return float4(sqrt(best), col);
}
static float zn_voronoi_distance(float4 v) { return v.x; }
static float4 zn_voronoi_color(float4 v) { return float4(v.yzw, 1); }

// ---- Layer Weight. Fresnel: the unpolarised dielectric formula (Cook and Torrance 1982) with IOR 1 / (1 - blend).
// Facing: 1 - cos^k; k(blend) is fitted to a measurement of ten blends (docs/NODES.md).
static float zn_fresnel(float cosi, float ior) {
  float c = abs(cosi), g2 = ior * ior - 1.0f + c * c;
  if (g2 <= 0.0f) return 1.0f;
  float g = sqrt(g2), a = (g - c) / (g + c), b = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
  return 0.5f * a * a * (1.0f + b * b);
}
static float zn_layer_fresnel(thread const ZnCtx& c, float blend, float3 n) {
  float ior = 1.0f / max(1.0f - blend, 1e-5f);
  return zn_fresnel(dot(c.I, n), c.back > 0.5f ? 1.0f / ior : ior);
}
static float zn_layer_facing(thread const ZnCtx& c, float blend, float3 n) {
  float b = clamp(blend, 0.0f, 0.99999f);
  return 1.0f - pow(abs(dot(c.I, n)), b < 0.5f ? 2.0f * b : 0.5f / (1.0f - b));
}

// ---- Bump: the perturbed normal (Blinn 1978, general knowledge) in surface-gradient form: N' = N - distance * surface gradient of the
// height. The gradient is taken in the surface, not on the screen: the height is evaluated again at four points, half a
// footprint to either side along two tangents. (h(+) - h(-)) / width is the exact mean slope across one pixel, so slopes
// finer than the pixel cancel; the step follows the distance continuously and the tangents depend on N alone, so nothing
// depends on the pixel grid. Measured: a quarter-pixel move changes the clay's normal 3 to 5 times less (docs/NODES.md).
struct ZnStep { float3 e1, e2; float inv; };
static ZnStep zn_bump_step(thread const ZnCtx& c) {
  // without a footprint: small, but well above the rounding of P
  float w = max(c.fp, 2e-5f * max(1.0f, max3(abs(c.P.x), abs(c.P.y), abs(c.P.z))));
  float3 a = abs(c.N.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
  float3 t = normalize(cross(a, c.N));
  ZnStep s;
  s.e1 = t * (0.5f * w);
  s.e2 = cross(c.N, t) * (0.5f * w);
  s.inv = 1.0f / w;
  return s;
}
static ZnCtx zn_moved(thread const ZnCtx& c, float3 d) {
  ZnCtx m = c;
  m.P += d;
  m.P_obj += c.to_obj * d;
#ifdef ZN_IMAGES
  float k1 = dot(d, c.g1), k2 = dot(d, c.g2);
  for (int i = 0; i < ZN_MAX_ATTR; i++) m.attr[i] += c.d1[i] * k1 + c.d2[i] * k2;
#endif
  return m;
}
static float3 zn_bump(thread const ZnStep& s, float4 h, float strength, float dist, float3 n) {
  float3 g = (normalize(s.e1) * (h.x - h.y) + normalize(s.e2) * (h.z - h.w)) * s.inv;
  return normalize(mix(n, normalize(n - dist * g), saturate(strength)));
}

#ifdef ZN_IMAGES
// ---- Image Texture. Filtered over the pixel's footprint: graph.rs evaluates the picture's coordinate again at the ends of the footprint's two axes
// (zn_axis1, zn_axis2: the coordinate's change along each), whatever nodes lie between, and the sampler averages along the longer one (anisotropic).
// WIDTH: the footprint's share that one sample averages over (a pixel has several samples, which average as well; measured, not reasoned).
#ifndef ZN_IMAGE_WIDTH
#define ZN_IMAGE_WIDTH 1.0f
#endif
// a coordinate that is no straight function of the place can jump (a tile's edge): the smaller of the two sides' steps is the one without the jump
static float3 zn_smaller(float3 a, float3 b) { return dot(a, a) <= dot(b, b) ? a : b; }

// EXT: 0 repeat, 1 extend, 2 clip (nothing outside), 3 mirror. NEAR: no smoothing between the picture's points when they are larger than a pixel
#define ZN_SAMPLE(adr, magf) { constexpr sampler s(coord::normalized, address::adr, mag_filter::magf, min_filter::linear, mip_filter::linear, max_anisotropy(16)); return t.sample(s, p, gradient2d(a, b)); }
template <int EXT, bool NEAR> static float4 zn_sample(texture2d<float> t, float2 p, float2 a, float2 b) {
  if (EXT == 1) {
    // Beyond the edge the picture's outermost row goes on. The small copies of the picture (mips) have an outermost row that is the mean of many: so the footprint is
    // cut off at the edge, and where all of it lies outside, it has no width across the edge
    float2 w = 0.5f * (abs(a.xy) + abs(b.xy)), lo = p.xy - w, hi = p.xy + w;
    bool2 out = lo < 0.0f || hi > 1.0f;
    float2 l = saturate(lo), h = saturate(hi), k = select(float2(1.0f), (h - l) / max(2.0f * w, 1e-20f), out);
    p.xy = select(p.xy, 0.5f * (l + h), out); a.xy *= k; b.xy *= k;
  }
  p.y = 1.0f - p.y; a.y = -a.y; b.y = -b.y;      // the file's first row is the top one
  if (EXT == 1) { if (NEAR) ZN_SAMPLE(clamp_to_edge, nearest) else ZN_SAMPLE(clamp_to_edge, linear) }
  if (EXT == 2) { if (NEAR) ZN_SAMPLE(clamp_to_zero, nearest) else ZN_SAMPLE(clamp_to_zero, linear) }
  if (EXT == 3) { if (NEAR) ZN_SAMPLE(mirrored_repeat, nearest) else ZN_SAMPLE(mirrored_repeat, linear) }
  if (NEAR) ZN_SAMPLE(repeat, nearest) else ZN_SAMPLE(repeat, linear)
}
template <int EXT, bool NEAR> static float4 zn_image(thread const ZnCtx& c, float tex, float3 p, float3 a, float3 b) {
  return zn_sample<EXT, NEAR>(c.tex[uint(tex)].t, p.xy, a.xy, b.xy);
}
// Box: the picture on the three pairs of sides, chosen by the normal in the object's space
template <int EXT, bool NEAR> static float4 zn_image_box(thread const ZnCtx& c, float tex, float blend, float3 p, float3 a, float3 b) {
  float3 n = normalize((c.back > 0.5f ? -c.N : c.N) * c.to_world);   // (row times matrix: the transpose, as a normal goes back)
  float3 m = abs(n) / (abs(n.x) + abs(n.y) + abs(n.z));
  // the share of each side: fitted to a black-box measurement of blends 0.2, 0.5 and 1 (mean error 0.001 to 0.006)
  float3 w = max(m - 0.5f * (1.0f - blend) * (1.0f - min3(m.x, m.y, m.z)), 0.0f);
  float all = w.x + w.y + w.z;
  w = all > 0.0f ? w / all : float3(1.0f, 0.0f, 0.0f);      // (blend 0 and two sides alike: the first, as Cycles)
  float sx = n.x < 0.0f ? -1.0f : 1.0f, sy = n.y > 0.0f ? -1.0f : 1.0f, sz = n.z > 0.0f ? -1.0f : 1.0f;
  float4 r = 0.0f;
  texture2d<float> t = c.tex[uint(tex)].t;
  if (w.x > 0.0f) r += w.x * zn_sample<EXT, NEAR>(t, float2(sx < 0.0f ? 1.0f - p.y : p.y, p.z), float2(sx * a.y, a.z), float2(sx * b.y, b.z));
  if (w.y > 0.0f) r += w.y * zn_sample<EXT, NEAR>(t, float2(sy < 0.0f ? 1.0f - p.x : p.x, p.z), float2(sy * a.x, a.z), float2(sy * b.x, b.z));
  if (w.z > 0.0f) r += w.z * zn_sample<EXT, NEAR>(t, float2(sz < 0.0f ? 1.0f - p.y : p.y, p.x), float2(sz * a.y, a.x), float2(sz * b.y, b.x));
  return r;
}
static float zn_alpha(float4 c) { return c.a; }

// ---- Normal Map, tangent space. tan: the UV map's tangent at the corners (object space) and the bitangent's sign, as the exporter wrote them.
static float3 zn_normal_map(thread const ZnCtx& c, float strength, float4 col, float4 tan) {
  float3 n = c.back > 0.5f ? -c.N : c.N, t = c.to_world * tan.xyz;
  float l = length(t);
  if (!c.bump || l < 1e-12f) return c.N;
  float3 b = cross(n, t) * (tan.w < 0.0f ? -1.0f : 1.0f) * (determinant(c.to_world) < 0.0f ? -1.0f : 1.0f);
  float3 m = col.rgb * 2.0f - 1.0f;
  float3 r = normalize((t * m.x + b * m.y) / l + n * m.z);
  r = normalize(n + (r - n) * max(strength, 0.0f));
  if (!all(isfinite(r))) return c.N;
  return c.back > 0.5f ? -r : r;
}
#endif
