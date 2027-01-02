// The material nodes: pure functions, no bindings. The names start with zn_ (Reevee node), so that they meet no others.
// src/graph writes calls to them, one function per material shape. In the Math functions a, b, c are Blender's inputs
// in their order.
// Clean-room (MIT): written from general knowledge of published algorithms and from measurements of Blender as a black
// box. The source of every node is logged in docs/NODES.md. Never consult Blender's or Cycles' code here.
#include <metal_stdlib>
using namespace metal;

#ifndef ZN_MAX_ATTRIBUTES
#define ZN_MAX_ATTRIBUTES 4 // as MOST_ATTRIBUTES in src/graph.rs
#endif

// (src/graph defines it for scenes whose graphs read pictures, or whose bumps read attributes; all others compile
// without this part)
#ifdef ZN_IMAGES
// the scene's pictures, by number
struct TexArg {
    texture2d<float> t;
};
#endif

// The shading point, filled by the renderer (`graph_point` in 12_surface_inputs).
struct ZnPoint {
    float3 place_in_object;     // position in the object's space ("Object" coordinates)
    float3 place;               // world position
    float3 normal, face_normal; // shading and geometric normal, world, unit, on the viewer's side
    float3 to_viewer;           // unit vector from the point to the viewer (or back along the ray)
    float view_distance;        // distance from the camera
    // width of the pixel's (or ray's) footprint on the surface in world and object units; 0 = no filtering
    float footprint, footprint_in_object;
    float is_back;      // 1 on the back of the face
    bool uses_bumps;    // false: leave the bumps out (light that arrives over an area, the stored light)
    float3x3 to_object; // world to object, the linear part (bump: moves place_in_object along with place)
    // the material's attributes, in order; a scalar x as (x, x, x, 1), a UV as (u, v, 0, 1)
    float4 attributes[ZN_MAX_ATTRIBUTES];
#ifdef ZN_IMAGES
    device const TexArg* pictures;
    float3x3 to_world; // object to world, the linear part
    // how the triangle's barycentric coordinates 1 and 2 change with the world position
    float3 bary_1_gradient, bary_2_gradient;
    float4 attribute_slopes_1[ZN_MAX_ATTRIBUTES],
        // the attributes' change along them: corner 1 - corner 0, corner 2 - corner 0
        attribute_slopes_2[ZN_MAX_ATTRIBUTES];
    // the two axes of the pixel's footprint on the surface, full width, world
    float3 footprint_long, footprint_short;
#endif
};

// What a material is at the point. Outgoing light = principled_weight * Principled(base_color, ...) + Lambert(diffuse)
// + GGX(glossy, glossy_roughness) + emission + behind * (what lies behind). The weights are already in diffuse, glossy,
// emission and behind.
struct ZnSurface {
    float3 base_color;
    float principled_weight, metallic, roughness, ior, specular, transmission;
    float3 normal; // the Principled's normal, bumped
    float3 diffuse, glossy;
    float glossy_roughness;
    float3 emission, behind;
    float3 plain_normal; // the normal of diffuse and glossy: never bumped
};

static ZnSurface zn_unset_surface() {
    ZnSurface surface;
    surface.base_color = float3(1, 0, 1);
    surface.principled_weight = 0;
    surface.metallic = 0;
    surface.roughness = 1;
    surface.ior = 1.5;
    surface.specular = 0;
    surface.transmission = 0;
    surface.normal = surface.plain_normal = float3(0, 0, 1);
    surface.diffuse = 0;
    surface.glossy = 0;
    surface.glossy_roughness = 1;
    surface.emission = float3(1, 0, 1);
    surface.behind = 0;
    return surface;
}

// Conversions between socket types
static float3 zn_number_to_vector(float number) {
    return float3(number);
}

static float4 zn_number_to_color(float number) {
    return float4(number, number, number, 1);
}

static float zn_vector_to_number(float3 vector) {
    return (vector.x + vector.y + vector.z) / 3.0f;
}

static float4 zn_vector_to_color(float3 vector) {
    return float4(vector, 1);
}

static float zn_color_to_number(float4 color) {
    return (color.r + color.g + color.b) / 3.0f;
} // EEVEE: the mean (Cycles: the luminance)

static float3 zn_color_to_vector(float4 color) {
    return color.rgb;
}

// The shading point
static float3 zn_object(thread const ZnPoint& point) {
    return point.place_in_object;
}

static float3 zn_position(thread const ZnPoint& point) {
    return point.place;
}

static float3 zn_normal(thread const ZnPoint& point) {
    return point.normal;
}

static float3 zn_true_normal(thread const ZnPoint& point) {
    return point.face_normal;
}

static float3 zn_incoming(thread const ZnPoint& point) {
    return point.to_viewer;
}

static float zn_backfacing(thread const ZnPoint& point) {
    return point.is_back;
}

static float zn_view_distance(thread const ZnPoint& point) {
    return point.view_distance;
}

static float zn_footprint_object(thread const ZnPoint& point) {
    return point.footprint_in_object;
}

static float zn_footprint_world(thread const ZnPoint& point) {
    return point.footprint;
}

static float4 zn_attribute0(thread const ZnPoint& point) {
    return point.attributes[0];
}

static float4 zn_attribute1(thread const ZnPoint& point) {
    return point.attributes[1];
}

static float4 zn_attribute2(thread const ZnPoint& point) {
    return point.attributes[2];
}

static float4 zn_attribute3(thread const ZnPoint& point) {
    return point.attributes[3];
}
#if ZN_MAX_ATTRIBUTES > 4
static float4 zn_attribute4(thread const ZnPoint& point) {
    return point.attributes[4];
}

static float4 zn_attribute5(thread const ZnPoint& point) {
    return point.attributes[5];
}

static float4 zn_attribute6(thread const ZnPoint& point) {
    return point.attributes[6];
}

static float4 zn_attribute7(thread const ZnPoint& point) {
    return point.attributes[7];
}
#endif
static float zn_mean_of_attribute(float4 attribute) {
    return (attribute.x + attribute.y + attribute.z) / 3.0f;
}

// Math
static float zn_add(float a, float b) {
    return a + b;
}

static float zn_sub(float a, float b) {
    return a - b;
}

static float zn_mul(float a, float b) {
    return a * b;
}

static float zn_div(float a, float b) {
    return b == 0.0f ? 0.0f : a / b;
}

static float zn_multiply_add(float a, float b, float c) {
    return a * b + c;
}

static float zn_pow(float a, float b) {
    if (b == 0.0f) return 1.0f;
    if (a == 0.0f) return 0.0f;
    if (a > 0.0f) return pow(a, b);
    // no real result (EEVEE takes an exponent this close to a whole one as whole)
    if (abs(b - rint(b)) > 1e-3f) return 0.0f;
    float result = pow(-a, b);
    return (int(rint(b)) & 1) ? -result : result;
}

static float zn_log(float a, float b) {
    return a > 0.0f && b > 0.0f && b != 1.0f ? log(a) / log(b) : 0.0f;
}

static float zn_sqrt(float a) {
    return a > 0.0f ? sqrt(a) : 0.0f;
}

static float zn_inverse_sqrt(float a) {
    return a > 0.0f ? rsqrt(a) : 0.0f;
}

static float zn_abs(float a) {
    return abs(a);
}

static float zn_exp(float a) {
    return exp(a);
}

static float zn_min(float a, float b) {
    return min(a, b);
}

static float zn_max(float a, float b) {
    return max(a, b);
}

static float zn_less(float a, float b) {
    return a < b ? 1.0f : 0.0f;
}

static float zn_greater(float a, float b) {
    return a > b ? 1.0f : 0.0f;
}

static float zn_sign(float a) {
    return sign(a);
}

static float zn_compare(float a, float b, float tolerance) {
    return abs(a - b) <= max(tolerance, 1e-5f) ? 1.0f : 0.0f;
}

// -0.5 gives 0
static float zn_round(float a) {
    float whole = floor(a);
    return a - whole >= 0.5f ? whole + 1.0f : whole;
}

static float zn_floor(float a) {
    return floor(a);
}

static float zn_ceil(float a) {
    return ceil(a);
}

static float zn_trunc(float a) {
    return trunc(a);
}

static float zn_fract(float a) {
    return a - floor(a);
}

static float zn_modulo(float a, float b) {
    return b == 0.0f ? 0.0f : a - b * trunc(a / b);
}

static float zn_floored_modulo(float a, float b) {
    return b == 0.0f ? 0.0f : a - b * floor(a / b);
}

static float zn_wrap(float a, float highest_value, float lowest_value) {
    float range = highest_value - lowest_value;
    return range == 0.0f ? lowest_value : a - range * floor((a - lowest_value) / range);
}

static float zn_snap(float a, float b) {
    return b == 0.0f ? 0.0f : floor(a / b) * b;
}

static float zn_pingpong(float a, float b) {
    return b == 0.0f ? 0.0f : abs(zn_fract((a - b) / (b * 2.0f)) * b * 2.0f - b);
}

static float zn_sin(float a) {
    return sin(a);
}

static float zn_cos(float a) {
    return cos(a);
}

static float zn_tan(float a) {
    return tan(a);
}

static float zn_asin(float a) {
    return abs(a) <= 1.0f ? asin(a) : 0.0f;
} // EEVEE: 0 outside (Cycles: clamped)

static float zn_acos(float a) {
    return abs(a) <= 1.0f ? acos(a) : 0.0f;
}

static float zn_atan(float a) {
    return atan(a);
}

static float zn_atan2(float a, float b) {
    return a == 0.0f && b == 0.0f ? 0.0f : atan2(a, b);
}

static float zn_radians(float a) {
    return a * (M_PI_F / 180.0f);
}

static float zn_degrees(float a) {
    return a * (180.0f / M_PI_F);
}

static float zn_clamp01(float a) {
    return clamp(a, 0.0f, 1.0f);
}

static float4 zn_clamp01_color(float4 a) {
    return clamp(a, 0.0f, 1.0f);
}

// Vector Math, Separate and Combine XYZ
static float3 zn_vector_mul(float3 a, float3 b) {
    return a * b;
}

static float3 zn_vector_add(float3 a, float3 b) {
    return a + b;
}

static float3 zn_vector_sub(float3 a, float3 b) {
    return a - b;
}

static float3 zn_vector_div(float3 a, float3 b) {
    return float3(zn_div(a.x, b.x), zn_div(a.y, b.y), zn_div(a.z, b.z));
}

static float3 zn_vector_cross(float3 a, float3 b) {
    return cross(a, b);
}

static float zn_vector_dot(float3 a, float3 b) {
    return dot(a, b);
}

static float zn_vector_distance(float3 a, float3 b) {
    return length(a - b);
}

static float zn_vector_length(float3 a) {
    return length(a);
}

static float3 zn_vector_normalize(float3 a) {
    float size = length(a);
    return size > 0.0f ? a / size : float3(0.0f);
}

static float3 zn_vector_scale(float3 a, float factor) {
    return a * factor;
}

static float zn_x(float3 a) {
    return a.x;
}

static float zn_y(float3 a) {
    return a.y;
}

static float zn_z(float3 a) {
    return a.z;
}

static float3 zn_xyz(float x, float y, float z) {
    return float3(x, y, z);
}

// Mix. The factor is clamped by the caller where the node says so; the alpha follows the factor in MIX and stays the
// first colour's otherwise.
static float zn_mix_float(float factor, float first, float second) {
    return first * (1.0f - factor) + second * factor;
}

static float3 zn_mix_vector(float factor, float3 first, float3 second) {
    return first * (1.0f - factor) + second * factor;
}

static float4 zn_mix(float factor, float4 first, float4 second) {
    return first * (1.0f - factor) + second * factor;
}

static float4 zn_blend(float factor, float4 first, float3 blended) {
    return float4(first.rgb * (1.0f - factor) + blended * factor, first.a);
}

static float4 zn_mix_multiply(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, first.rgb * second.rgb);
}

static float4 zn_mix_add(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, first.rgb + second.rgb);
}

static float4 zn_mix_subtract(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, first.rgb - second.rgb);
}

static float4 zn_mix_screen(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, 1.0f - (1.0f - first.rgb) * (1.0f - second.rgb));
}

static float4 zn_mix_darken(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, min(first.rgb, second.rgb));
}

static float4 zn_mix_lighten(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, max(first.rgb, second.rgb));
}

static float4 zn_mix_difference(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, abs(first.rgb - second.rgb));
}

static float4 zn_mix_overlay(float factor, float4 first, float4 second) {
    return zn_blend(
        factor, first,
        select(1.0f - 2.0f * (1.0f - first.rgb) * (1.0f - second.rgb), 2.0f * first.rgb * second.rgb, first.rgb < 0.5f)
    );
}

static float4 zn_mix_divide(float factor, float4 first, float4 second) {
    return zn_blend(factor, first, select(first.rgb / second.rgb, first.rgb, second.rgb == 0.0f));
}

// Map Range, Clamp
static float zn_map_range(float number, float from_low, float from_high, float to_low, float to_high) {
    return from_high == from_low ? 0.0f : to_low + (number - from_low) / (from_high - from_low) * (to_high - to_low);
}

static float zn_map_range_clamp(float number, float from_low, float from_high, float to_low, float to_high) {
    return clamp(
        zn_map_range(number, from_low, from_high, to_low, to_high), min(to_low, to_high), max(to_low, to_high)
    );
}

static float zn_clamp(float number, float lowest_value, float highest_value) {
    return min(max(number, lowest_value), highest_value);
}

static float zn_clamp_range(float number, float one_end, float other_end) {
    return clamp(number, min(one_end, other_end), max(one_end, other_end));
}

// Hue Saturation Value: the hexcone model (Smith 1978, general knowledge)
static float4
zn_hue_saturation_value(float hue_shift, float saturation_factor, float brightness_factor, float factor, float4 color) {
    float highest_channel = max3(color.r, color.g, color.b), lowest_channel = min3(color.r, color.g, color.b),
        range = highest_channel - lowest_channel;
    float saturation = highest_channel != 0.0f ? range / highest_channel : 0.0f, hue = 0.0f;
    if (saturation != 0.0f) {
        if (highest_channel == color.r)
            hue = (color.g - color.b) / range;
        else if (highest_channel == color.g)
            hue = 2.0f + (color.b - color.r) / range;
        else
            hue = 4.0f + (color.r - color.g) / range;
        hue /= 6.0f;
    }
    hue = zn_fract(hue + hue_shift + 0.5f); // 0.5 leaves the hue
    saturation = clamp(saturation * saturation_factor, 0.0f, 1.0f);
    float brightness = highest_channel * brightness_factor;
    float3 pure_hue = saturate(abs(fract(hue + float3(0.0f, 2.0f, 1.0f) / 3.0f) * 6.0f - 3.0f) - 1.0f);
    float3 changed_color = brightness * (1.0f - saturation + saturation * pure_hue);
    return float4(max(color.rgb * (1.0f - factor) + changed_color * factor, 0.0f), color.a);
}

// Mapping, Point: scale, then rotate about X, Y, Z, then move
static float3 zn_mapping_point(float3 place, float3 shift, float3 angles, float3 scale) {
    place *= scale;
    float3 sines = sin(angles), cosines = cos(angles);
    place = float3(place.x, cosines.x * place.y - sines.x * place.z, sines.x * place.y + cosines.x * place.z);
    place = float3(cosines.y * place.x + sines.y * place.z, place.y, -sines.y * place.x + cosines.y * place.z);
    place = float3(cosines.z * place.x - sines.z * place.y, sines.z * place.x + cosines.z * place.y, place.z);
    return place + shift;
}

// Hashes: pcg and pcg3d (Jarzynski and Olano, JCGT 2020), written from memory, the paper not opened
static uint zn_pcg(uint number) {
    uint state = number * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static uint3 zn_pcg3d(uint3 mixed) {
    mixed = mixed * 1664525u + 1013904223u;
    mixed.x += mixed.y * mixed.z;
    mixed.y += mixed.z * mixed.x;
    mixed.z += mixed.x * mixed.y;
    mixed ^= mixed >> 16u;
    mixed.x += mixed.y * mixed.z;
    mixed.y += mixed.z * mixed.x;
    mixed.z += mixed.x * mixed.y;
    return mixed;
}

// White Noise: one random value per input. Our own hash: the statistics are Blender's, the single values are not.
static float zn_white_noise_value(float3 place) {
    return float(zn_pcg3d(as_type<uint3>(place + 0.0f)).x) * 2.3283064365386963e-10f;
}

static float3 zn_white_noise_color(float3 place) {
    return float3(zn_pcg3d(as_type<uint3>(place + 0.0f))) * 2.3283064365386963e-10f;
}

// Noise: gradient noise (Perlin 2002, general knowledge: twelve edge gradients, the quintic fade) with a nested lattice
// hash of pcg; octaves summed as fractal Brownian motion, all on one lattice (measured: docs/NODES.md).
static float zn_gradient_along(uint hash, float3 from_corner) {
    // the edge: which axis it leaves out (3) times the signs of the other two (4)
    uint edge = uint((ulong(hash) * 12u) >> 32u);
    float2 two_axes = edge < 4u ? from_corner.xy : (edge < 8u ? from_corner.yz : from_corner.zx);
    return ((edge & 1u) ? -two_axes.x : two_axes.x) + ((edge & 2u) ? -two_axes.y : two_axes.y);
}

static float zn_perlin(float3 place) {
    float3 corner = floor(place), place_in_cell = place - corner;
    uint3 lattice = uint3(int3(corner));
    float3 fade_weights =
        place_in_cell * place_in_cell * place_in_cell * (place_in_cell * (place_in_cell * 6.0f - 15.0f) + 10.0f);
    uint hash_low = zn_pcg(lattice.z), hash_high = zn_pcg(lattice.z + 1u);
    uint4 row_hashes = uint4(
        zn_pcg(lattice.y + hash_low), zn_pcg(lattice.y + 1u + hash_low), zn_pcg(lattice.y + hash_high),
        zn_pcg(lattice.y + 1u + hash_high)
    );
    float4 at_low_x, at_high_x;
    for (uint row = 0; row < 4; row++) {
        float3 from_corner = place_in_cell - float3(0.0f, float(row & 1u), float(row >> 1u));
        at_low_x[row] = zn_gradient_along(zn_pcg(lattice.x + row_hashes[row]), from_corner);
        at_high_x[row] = zn_gradient_along(zn_pcg(lattice.x + 1u + row_hashes[row]), from_corner - float3(1, 0, 0));
    }
    float4 along_x = mix(at_low_x, at_high_x, fade_weights.x);
    float2 along_y = mix(along_x.xz, along_x.yw, fade_weights.y);
    return mix(along_y.x, along_y.y, fade_weights.z);
}

// the measured spread of Blender's output over this noise's own (0.1324 / 0.1352; docs/NODES.md)
constant float ZN_NOISE_GAIN = 0.98f;

// How much of an octave is left after averaging over a square of `width` cells: fitted to this noise (within 0.011 up
// to 4 cells, and Blender's own falls the same way; docs/NODES.md), then led to 0 at 8 cells so that far octaves cost
// nothing.
static float zn_share_left_of_octave(float width) {
    if (width <= 0.0f) return 1.0f;
    return pow(1.0f + pow(width * 1.399f, 2.65f), -0.3774f) * (1.0f - smoothstep(4.0f, 8.0f, width));
}

// `footprint`: the pixel's width in the units of `place` before scaling. Octaves finer than the pixel fade to their
// mean instead of sparkling, as averaging many samples in the pixel would do; a faded octave costs nothing.
static float zn_noise(float3 place, float scale, float detail, float roughness, float lacunarity, float footprint) {
    place *= scale;
    footprint *= abs(scale);
    detail = clamp(detail, 0.0f, 15.0f);
    int whole_octaves = int(detail);
    float last_part = detail - float(whole_octaves), weight = 1.0f, noise_sum = 0.0f, sum = 0.0f;
    for (int octave = 0; octave <= whole_octaves + 1; octave++) {
        float weight_here = octave <= whole_octaves ? weight : weight * last_part;
        if (weight_here <= 0.0f) break;
        float octave_share = zn_share_left_of_octave(footprint);
        if (octave_share > 0.0f) sum += weight_here * octave_share * zn_perlin(place);
        noise_sum += weight_here;
        weight *= roughness;
        place *= lacunarity;
        footprint *= lacunarity;
    }
    return clamp(0.5f + 0.5f * ZN_NOISE_GAIN * sum / noise_sum, 0.0f, 1.0f);
}

// Voronoi F1, Euclidean: one random point per cell (Worley 1996, general knowledge). Returns the distance (x) and the
// nearest cell's random colour (yzw).
static float4 zn_voronoi_f1(float3 place, float scale, float randomness) {
    place *= scale;
    float3 corner = floor(place), place_in_cell = place - corner;
    float least_distance_squared = 1e30f;
    int3 cell = int3(0);
    for (int z = -1; z <= 1; z++)
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) {
                int3 offset = int3(x, y, z);
                float3 random = float3(zn_pcg3d(uint3(int3(corner) + offset)) >> 8u) * (1.0f / 16777216.0f);
                float3 to_feature_point = float3(offset) + mix(
                    float3(0.0f), random, clamp(randomness, 0.0f, 1.0f)
                ) - place_in_cell;
                float distance_squared = dot(to_feature_point, to_feature_point);
                if (distance_squared < least_distance_squared) {
                    least_distance_squared = distance_squared;
                    cell = int3(corner) + offset;
                }
            }
    float3 color =
        float3(zn_pcg3d(uint3(cell) ^ uint3(0xA511E9B3u, 0x63D83595u, 0x1F1D8E33u)) >> 8u) * (1.0f / 16777215.0f);
    return float4(sqrt(least_distance_squared), color);
}

static float zn_voronoi_distance(float4 distance_and_color) {
    return distance_and_color.x;
}

static float4 zn_voronoi_color(float4 distance_and_color) {
    return float4(distance_and_color.yzw, 1);
}

// Layer Weight. Fresnel: the unpolarised dielectric formula (Cook and Torrance 1982) with IOR 1 / (1 - blend). Facing:
// 1 - cos^k; k(blend) is fitted to a measurement of ten blends (docs/NODES.md).
static float zn_fresnel(float cos_view, float ior) {
    float cosine = abs(cos_view), g_squared = ior * ior - 1.0f + cosine * cosine;
    if (g_squared <= 0.0f) return 1.0f;
    float g = sqrt(g_squared), a = (g - cosine) / (g + cosine),
          b = (cosine * (g + cosine) - 1.0f) / (cosine * (g - cosine) + 1.0f);
    return 0.5f * a * a * (1.0f + b * b);
}

static float zn_layer_fresnel(thread const ZnPoint& point, float blend, float3 normal) {
    float ior = 1.0f / max(1.0f - blend, 1e-5f);
    return zn_fresnel(dot(point.to_viewer, normal), point.is_back > 0.5f ? 1.0f / ior : ior);
}

static float zn_layer_facing(thread const ZnPoint& point, float blend, float3 normal) {
    float used_blend = clamp(blend, 0.0f, 0.99999f);
    return 1.0f -
        pow(abs(dot(point.to_viewer, normal)), used_blend < 0.5f ? 2.0f * used_blend : 0.5f / (1.0f - used_blend));
}

// Bump: the perturbed normal (Blinn 1978, general knowledge) in surface-gradient form: new normal = normal - distance *
// surface gradient of the height. The gradient is taken in the surface, not on the screen: the height is evaluated
// again at four points, half a footprint to either side along two tangents. Their differences over the width are the
// exact mean slopes across one pixel, so slopes finer than the pixel cancel; the step follows the distance continuously
// and the tangents depend on the normal alone, so nothing depends on the pixel grid. Measured: a quarter-pixel move
// changes the clay's normal 3 to 5 times less (docs/NODES.md).
struct ZnBumpStep {
    float3 half_step_1, half_step_2;
    float inverse_width;
};

static ZnBumpStep zn_bump_step(thread const ZnPoint& point) {
    // without a footprint: small, but well above the rounding of the place
    float width =
        max(point.footprint, 2e-5f * max(1.0f, max3(abs(point.place.x), abs(point.place.y), abs(point.place.z))));
    float3 helper_axis = abs(point.normal.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 tangent = normalize(cross(helper_axis, point.normal));
    ZnBumpStep bump_step;
    bump_step.half_step_1 = tangent * (0.5f * width);
    bump_step.half_step_2 = cross(point.normal, tangent) * (0.5f * width);
    bump_step.inverse_width = 1.0f / width;
    return bump_step;
}

static ZnPoint zn_moved_point(thread const ZnPoint& point, float3 shift) {
    ZnPoint moved_point = point;
    moved_point.place += shift;
    moved_point.place_in_object += point.to_object * shift;
#ifdef ZN_IMAGES
    float bary_change_1 = dot(shift, point.bary_1_gradient), bary_change_2 = dot(shift, point.bary_2_gradient);
    for (int attribute_index = 0; attribute_index < ZN_MAX_ATTRIBUTES; attribute_index++)
        moved_point.attributes[attribute_index] +=
            point.attribute_slopes_1[attribute_index] * bary_change_1 +
                point.attribute_slopes_2[attribute_index] * bary_change_2;
#endif
    return moved_point;
}

static float3 zn_bump(
    thread const ZnBumpStep& bump_step, float4 heights, float strength, float distance, float3 normal
) {
    float3 gradient = (normalize(bump_step.half_step_1) * (heights.x - heights.y) +
                       normalize(bump_step.half_step_2) * (heights.z - heights.w)) *
        bump_step.inverse_width;
    return normalize(mix(normal, normalize(normal - distance * gradient), saturate(strength)));
}

#ifdef ZN_IMAGES
// Image Texture. Filtered over the pixel's footprint: the generated code evaluates the picture's coordinate again at
// the ends of the footprint's two axes (the steps zn_axis1 and zn_axis2 of src/graph/steps.rs: the coordinate's change
// along each), whatever nodes lie between, and the sampler averages along the longer one (anisotropic). WIDTH: the
// footprint's share that one sample averages over (a pixel has several samples, which average as well; measured, not
// reasoned).
#ifndef ZN_IMAGE_WIDTH
#define ZN_IMAGE_WIDTH 1.0f
#endif
// a coordinate that is no straight function of the place can jump (a tile's edge): the smaller of the two sides' steps
// is the one without the jump
static float3 zn_smaller_step(float3 one_side, float3 other_side) {
    return dot(one_side, one_side) <= dot(other_side, other_side) ? one_side : other_side;
}

// EDGE: 0 repeat, 1 extend, 2 clip (nothing outside), 3 mirror. NEAREST: no smoothing between the picture's points when
// they are larger than a pixel.
#define ZN_RETURN_SAMPLE(EDGE_MODE, ENLARGING)                                                                         \
    {                                                                                                                  \
        constexpr sampler picture_sampler(                                                                             \
            coord::normalized, address::EDGE_MODE, mag_filter::ENLARGING, min_filter::linear, mip_filter::linear,      \
            max_anisotropy(16)                                                                                         \
        );                                                                                                             \
        return picture.sample(picture_sampler, place, gradient2d(step_long, step_short));                              \
    }

template <int EDGE, bool NEAREST>
static float4 zn_sample_picture(texture2d<float> picture, float2 place, float2 step_long, float2 step_short) {
    if (EDGE == 1) {
        // Beyond the edge the picture's outermost row goes on. The small copies of the picture (mips) have an outermost
        // row that is the mean of many: so the footprint is cut off at the edge, and where all of it lies outside, it
        // has no width across the edge.
        float2 half_size = 0.5f * (abs(step_long.xy) + abs(step_short.xy)), low = place.xy - half_size,
               high = place.xy + half_size;
        bool2 is_outside = low < 0.0f || high > 1.0f;
        float2 low_inside = saturate(low), high_inside = saturate(high),
               share_inside =
                   select(float2(1.0f), (high_inside - low_inside) / max(2.0f * half_size, 1e-20f), is_outside);
        place.xy = select(place.xy, 0.5f * (low_inside + high_inside), is_outside);
        step_long.xy *= share_inside;
        step_short.xy *= share_inside;
    }
    // the file's first row is the top one
    place.y = 1.0f - place.y;
    step_long.y = -step_long.y;
    step_short.y = -step_short.y;
    if (EDGE == 1) {
        if (NEAREST) ZN_RETURN_SAMPLE(clamp_to_edge, nearest) else ZN_RETURN_SAMPLE(clamp_to_edge, linear)
    }
    if (EDGE == 2) {
        if (NEAREST) ZN_RETURN_SAMPLE(clamp_to_zero, nearest) else ZN_RETURN_SAMPLE(clamp_to_zero, linear)
    }
    if (EDGE == 3) {
        if (NEAREST) ZN_RETURN_SAMPLE(mirrored_repeat, nearest) else ZN_RETURN_SAMPLE(mirrored_repeat, linear)
    }
    if (NEAREST) ZN_RETURN_SAMPLE(repeat, nearest) else ZN_RETURN_SAMPLE(repeat, linear)
}

template <int EDGE, bool NEAREST>
static float4
zn_image(thread const ZnPoint& point, float picture_number, float3 place, float3 step_long, float3 step_short) {
    return zn_sample_picture<EDGE, NEAREST>(
        point.pictures[uint(picture_number)].t, place.xy, step_long.xy, step_short.xy
    );
}

// Box: the picture on the three pairs of sides, chosen by the normal in the object's space
template <int EDGE, bool NEAREST>
static float4 zn_image_box(
    thread const ZnPoint& point, float picture_number, float blend, float3 place, float3 step_long, float3 step_short
) {
    // (row times matrix: the transpose, as a normal goes back)
    float3 normal = normalize((point.is_back > 0.5f ? -point.normal : point.normal) * point.to_world);
    float3 axis_weights = abs(normal) / (abs(normal.x) + abs(normal.y) + abs(normal.z));
    // the share of each side: fitted to a black-box measurement of blends 0.2, 0.5 and 1 (mean error 0.001 to 0.006)
    float3 weights = max(
        axis_weights - 0.5f * (1.0f - blend) * (1.0f - min3(axis_weights.x, axis_weights.y, axis_weights.z)), 0.0f
    );
    float weight_sum = weights.x + weights.y + weights.z;
    // (blend 0 and two sides alike: the first, as Cycles)
    weights = weight_sum > 0.0f ? weights / weight_sum : float3(1.0f, 0.0f, 0.0f);
    float sign_x = normal.x < 0.0f ? -1.0f : 1.0f, sign_y = normal.y > 0.0f ? -1.0f : 1.0f,
          sign_z = normal.z > 0.0f ? -1.0f : 1.0f;
    float4 color = 0.0f;
    texture2d<float> picture = point.pictures[uint(picture_number)].t;
    if (weights.x > 0.0f)
        color += weights.x *
            zn_sample_picture<EDGE, NEAREST>(
                     picture, float2(sign_x < 0.0f ? 1.0f - place.y : place.y, place.z),
                     float2(sign_x * step_long.y, step_long.z), float2(sign_x * step_short.y, step_short.z)
            );
    if (weights.y > 0.0f)
        color += weights.y *
            zn_sample_picture<EDGE, NEAREST>(
                     picture, float2(sign_y < 0.0f ? 1.0f - place.x : place.x, place.z),
                     float2(sign_y * step_long.x, step_long.z), float2(sign_y * step_short.x, step_short.z)
            );
    if (weights.z > 0.0f)
        color += weights.z *
            zn_sample_picture<EDGE, NEAREST>(
                     picture, float2(sign_z < 0.0f ? 1.0f - place.y : place.y, place.x),
                     float2(sign_z * step_long.y, step_long.x), float2(sign_z * step_short.y, step_short.x)
            );
    return color;
}

static float zn_alpha(float4 color) {
    return color.a;
}

// Normal Map, tangent space. `tangent_and_sign`: the UV map's tangent at the corners (object space) and the bitangent's
// sign, as the exporter wrote them.
static float3 zn_normal_map(thread const ZnPoint& point, float strength, float4 color, float4 tangent_and_sign) {
    float3 normal = point.is_back > 0.5f ? -point.normal : point.normal,
           tangent = point.to_world * tangent_and_sign.xyz;
    float tangent_length = length(tangent);
    if (!point.uses_bumps || tangent_length < 1e-12f) return point.normal;
    float3 bitangent = cross(normal, tangent) * (tangent_and_sign.w < 0.0f ? -1.0f : 1.0f) *
        (determinant(point.to_world) < 0.0f ? -1.0f : 1.0f);
    float3 mapped_normal = color.rgb * 2.0f - 1.0f;
    float3 result = normalize(
        (tangent * mapped_normal.x + bitangent * mapped_normal.y) / tangent_length + normal * mapped_normal.z
    );
    result = normalize(normal + (result - normal) * max(strength, 0.0f));
    if (!all(isfinite(result))) return point.normal;
    return point.is_back > 0.5f ? -result : result;
}
#endif
