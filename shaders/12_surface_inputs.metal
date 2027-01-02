// What is read from the scene's buffers at a hit: places and directions from an object's space to the world's, the
// material's number, pictures, vertex attributes, and how much of the surface covers what lies behind it. In: the scene
// and a hit. Out: the values of which `surface_at` (14) makes a material. Called at every hit of every ray.

inline float3 place_to_world(InstanceRecord object, float3 point) {
    return float3(
        dot(object.to_world_0.xyz, point) + object.to_world_0.w,
        dot(object.to_world_1.xyz, point) + object.to_world_1.w, dot(object.to_world_2.xyz, point) + object.to_world_2.w
    );
}

inline float3 direction_to_world(InstanceRecord object, float3 vector) {
    return float3(
        dot(object.to_world_0.xyz, vector), dot(object.to_world_1.xyz, vector), dot(object.to_world_2.xyz, vector)
    );
}

inline float3 normal_to_world(InstanceRecord object, float3 normal) {
    return float3(
        dot(object.normals_to_world_0.xyz, normal), dot(object.normals_to_world_1.xyz, normal),
        dot(object.normals_to_world_2.xyz, normal)
    );
}

inline float radical_inverse(uint number) {
    return float(reverse_bits(number)) * 2.3283064365386963e-10f;
}

inline uint material_index(thread const Scene& scene, InstanceRecord object, MeshRecord meshes, uint triangle_index) {
    uint buffer_in_slot =
        // (the bits above: src/coincident_faces.rs)
        scene.material_slots[meshes.first_triangle + triangle_index] & 0xfffu;
    return scene
        .material_indices[object.first_material + min(
            buffer_in_slot, (object.material_count_and_hit_bits & 0x1fffffffu) - 1
        )];
}

inline float4 sample_texture(thread const Scene& scene, int texture_index, float2 uvs, float level_for_one_pixel) {
    texture2d<float> texture = scene.textures[texture_index].t;
    float mip_level = level_for_one_pixel + log2(float(max(texture.get_width(), texture.get_height())));
    return texture.sample(repeating_sampler, float2(uvs.x, 1.0f - uvs.y), level(max(mip_level, 0.0f)));
}

inline float2 hit_uv(thread const Scene& scene, MeshRecord meshes, uint triangle_index, float2 bary) {
    uint first_index = meshes.first_index + triangle_index * 3;
    return (1.0f - bary.x - bary.y) * scene.uvs[meshes.first_vertex + scene.indices[first_index]] +
        bary.x * scene.uvs[meshes.first_vertex + scene.indices[first_index + 1]] +
        bary.y * scene.uvs[meshes.first_vertex + scene.indices[first_index + 2]];
}

#ifdef ZN_SOLID_GLASS
// Solid glass bends light. The program sets ZN_SOLID_GLASS only for a scene that has such glass, so every other scene's
// code is what it was. Which triangles: src/solid_glass.rs (bit 29 of a triangle's grid; bit 29 of an object's
// material_count: not on this object). Snell and Fresnel at each face, from the side that the ray meets: a face met
// from the front is entered, one met from behind is left, as Blender takes it. So glass in glass, a camera in the glass
// and a sheet without a second side need no special case.
#define SEES_LAMPS_FROM_GLASS                                                                                          \
    0x200u // (among a mirror image's sample bits: this ray comes from glass and sees the lamps)

inline bool bends_light(thread const Scene& scene, uint instance_index, uint triangle_index) {
    device const InstanceRecord& object = scene.objects[instance_index];
    return (scene.triangle_grids[scene.meshes[object.mesh_index].first_triangle +
        triangle_index].y & 0x20000000u) != 0u &&
        !(object.material_count_and_hit_bits & 0x20000000u);
}
#endif
// The normal that a mirror image uses. A normal map, a bump or the smooth shading of a coarse mesh can turn the normal
// so far that the view would mirror into the surface; the share of the mirror image then grows towards a full mirror.
// So it is turned back towards the face, in the plane of the two, until the mirrored ray leaves the face at a height of
// 0.01. That is what Cycles draws (measured from outside: 9 view heights, 336 normals each, at most 0.01 degrees off).
// The diffuse light keeps the bent normal. Where nothing is turned the normal comes back bit for bit.
inline float3 normal_for_mirror(float3 normal, float3 face_normal, float3 direction) {
    float view_height = -dot(direction, face_normal), least_height = min(0.01f, view_height);
    // (a hair less: a normal that was turned already stays; rounding must not turn it once more in some samples)
    if (dot(reflect(direction, normal), face_normal) >= least_height - 1e-4f || view_height <= 0.0f) return normal;
    float3 normal_along_face = normal - face_normal * dot(normal, face_normal);
    float length_sideways = length(normal_along_face);
    if (length_sideways < 1e-5f) return normal;
    // half way between the look back and the mirrored ray, both of one length: their sum points there, no angles needed
    normal_along_face /= length_sideways;
    float view_sideways = -dot(direction, normal_along_face);
    return normalize(
        normal_along_face *
            (view_sideways +
             sqrt(max(view_sideways * view_sideways + view_height * view_height - least_height * least_height, 0.0f))) +
        face_normal * (view_height + least_height)
    );
}

// What of a turned mirror's lobe still points into the face is left out.
inline float share_outside_face(float3 mirror_normal, float3 normal, float3 face_normal) {
    return all(mirror_normal == normal)
        ? 1.0f
        : 1.0f - 0.3f * sqrt(saturate(1.0f - dot(mirror_normal, face_normal) * dot(mirror_normal, face_normal)));
}

// How much of the face's stored light reaches a bent normal: a part of the half sky that it looks at lies below the
// face.
inline float share_of_stored_light(float3 normal, float3 face_normal) {
    return 0.5f + 0.5f * saturate(dot(normal, face_normal));
}

inline float fresnel_dielectric(float cos_view, float relative_ior) {
    cos_view = abs(cos_view);
    float refracted_cosine = relative_ior * relative_ior - 1.0f + cos_view * cos_view;
    if (refracted_cosine <= 0.0f) return 1.0f;
    refracted_cosine = sqrt(refracted_cosine);
    float root_across = (refracted_cosine - cos_view) / (refracted_cosine + cos_view),
          root_ratio = (cos_view * (refracted_cosine + cos_view) - 1.0f) / (cos_view * (refracted_cosine - cos_view) +
              1.0f);
    return 0.5f * root_across * root_across * (1.0f + root_ratio * root_ratio);
}

// One attribute of a mesh at a hit, as Blender's Attribute node gives it: a number x as (x, x, x, 1), a UV as (u, v, 0,
// 1).
inline float4 attribute_at(thread const Scene& scene, uint mesh_index, int column, uint3 corners, float3 weights) {
    if (column < 0) return float4(0.0f);
    uint2 table_entry = scene.attribute_table[mesh_index * scene.attribute_count + uint(column)];
    if (table_entry.y == 0u) return float4(0.0f, 0.0f, 0.0f, 1.0f); // the mesh does not have it
    if (table_entry.y == 9u) {
        uint first_vertex = scene.meshes[mesh_index].first_vertex;
        return float4(
            weights.x * scene.uvs[first_vertex + corners.x] + weights.y * scene.uvs[first_vertex + corners.y] +
                weights.z * scene.uvs[first_vertex + corners.z],
            0.0f, 1.0f
        );
    }
    float4 result = float4(0.0f, 0.0f, 0.0f, 1.0f);
    for (uint component_index = 0; component_index < table_entry.y; ++component_index)
        result[component_index] =
            weights.x * scene.attribute_values[table_entry.x + corners.x * table_entry.y + component_index] +
            weights.y * scene.attribute_values[table_entry.x + corners.y * table_entry.y + component_index] +
            weights.z * scene.attribute_values[table_entry.x + corners.z * table_entry.y + component_index];
    return table_entry.y == 1u ? float4(result.xxx, 1.0f) : result;
}

#ifdef ZN_IMAGES
// The footprint of a ray of this width on the surface: an ellipse, the longer along the view direction the flatter the
// view.
inline void set_footprint(thread ZnPoint& point, float ray_width) {
    float cos_view = abs(dot(point.to_viewer, point.face_normal));
    float3 view_along_face = point.to_viewer - point.face_normal * dot(point.to_viewer, point.face_normal);
    float length_along = length(view_along_face);
    view_along_face = length_along > 1e-4f
        ? view_along_face / length_along
        : normalize(cross(abs(point.face_normal.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0), point.face_normal));
    point.footprint_long = view_along_face * (ray_width / max(cos_view, 0.05f));
    point.footprint_short = cross(point.face_normal, view_along_face) * ray_width;
}
#endif
// The point that a material's graph is asked about. The normals are on the viewer's side. `ray_width`: at the hit,
// across the ray (not divided by the view angle: the nodes average over a square of this width).
inline ZnPoint graph_point(
    thread const Scene& scene, InstanceRecord object, MeshRecord meshes, MaterialRecord material, uint triangle_index,
    float2 bary, bool is_front, float3 place, float3 normal, float3 face_normal, float3 direction, float ray_width,
    float view_distance
) {
    uint first_index = meshes.first_index + triangle_index * 3;
    uint3 corners = uint3(scene.indices[first_index], scene.indices[first_index + 1], scene.indices[first_index + 2]);
    float3 weights = float3(1.0f - bary.x - bary.y, bary.x, bary.y);
    ZnPoint point;
    point.place_in_object = weights.x * float3(scene.positions[meshes.first_vertex + corners.x]) +
        weights.y * float3(scene.positions[meshes.first_vertex + corners.y]) +
        weights.z * float3(scene.positions[meshes.first_vertex + corners.z]);
    point.place = place;
    point.normal = normal;
    point.face_normal = face_normal;
    point.to_viewer = -direction;
    point.view_distance = view_distance;
    point.is_back = is_front ? 0.0f : 1.0f;
    point.uses_bumps = false;
    point.to_object = float3x3(
        object.normals_to_world_0.xyz, object.normals_to_world_1.xyz, object.normals_to_world_2.xyz
    ); // (they hold the inverse's transpose)
    // object units in a metre: the mean over the three axes (they agree unless the object is scaled unevenly)
    point.footprint = ray_width;
    point.footprint_in_object = ray_width * pow(abs(determinant(point.to_object)), 1.0f / 3.0f);
    for (int attribute_index = 0; attribute_index < 4; ++attribute_index)
        point.attributes[attribute_index] =
            attribute_at(scene, object.mesh_index, material.graph_attributes[attribute_index], corners, weights);
#ifdef ZN_IMAGES
    point.pictures = scene.textures;
    point.to_world = transpose(float3x3(object.to_world_0.xyz, object.to_world_1.xyz, object.to_world_2.xyz));
    float3 edge_1 = direction_to_world(
               object,
               float3(scene.positions[meshes.first_vertex + corners.y]) -
                   float3(scene.positions[meshes.first_vertex + corners.x])
           ),
           edge_2 = direction_to_world(
               object,
               float3(scene.positions[meshes.first_vertex + corners.z]) -
                   float3(scene.positions[meshes.first_vertex + corners.x])
           );
    float3 normal_by_area = cross(edge_1, edge_2);
    float area_squared = dot(normal_by_area, normal_by_area);
    point.bary_1_gradient = area_squared > 0.0f ? cross(edge_2, normal_by_area) / area_squared : float3(0.0f);
    point.bary_2_gradient = area_squared > 0.0f ? cross(normal_by_area, edge_1) / area_squared : float3(0.0f);
    for (int attribute_index = 0; attribute_index < 4; ++attribute_index) {
        bool is_used = material.graph_attributes[attribute_index] >= 0;
        float4 at_first_corner = is_used
            ? attribute_at(
                scene, object.mesh_index, material.graph_attributes[attribute_index], corners, float3(1, 0, 0)
            )
            : float4(0.0f);
        point.attribute_slopes_1[attribute_index] = is_used
            ? attribute_at(
                scene, object.mesh_index, material.graph_attributes[attribute_index], corners, float3(0, 1, 0)
            ) -
                at_first_corner
            : float4(0.0f);
        point.attribute_slopes_2[attribute_index] = is_used
            ? attribute_at(
                scene, object.mesh_index, material.graph_attributes[attribute_index], corners, float3(0, 0, 1)
            ) -
                at_first_corner
            : float4(0.0f);
    }
    set_footprint(point, ray_width);
#endif
    return point;
}

// The generated code stays out of line: it is called from many places in the kernels, and inlined it was no faster.
__attribute__((noinline)) void
ask_graph(thread const ZnPoint& point, uint function, constant float4* parameters, thread ZnSurface& graph) {
    graph = zn_material(function, point, parameters);
}

__attribute__((noinline)) float3
ask_graph_behind(thread const ZnPoint& point, uint function, constant float4* parameters) {
    return saturate(zn_behind(function, point, parameters));
}

// What comes through a graph's material at a hit, straight on and coloured: 1 nothing is there, 0 it is solid.
inline float3 light_through_graph(
    thread const Scene& scene, InstanceRecord object, MeshRecord meshes, MaterialRecord material, Hit hit,
    float3 direction
) {
    uint first_index = meshes.first_index + hit.triangle_index * 3;
    uint vertex_0 = meshes.first_vertex + scene.indices[first_index],
         vertex_1 = meshes.first_vertex + scene.indices[first_index + 1],
         vertex_2 = meshes.first_vertex + scene.indices[first_index + 2];
    float weight_1 = hit.bary.x, weight_2 = hit.bary.y, weight_0 = 1.0f - weight_1 - weight_2;
    float3 place_0 = scene.positions[vertex_0], place_1 = scene.positions[vertex_1],
           place_2 = scene.positions[vertex_2];
    float3 face_normal =
        normalize(cross(direction_to_world(object, place_1 - place_0), direction_to_world(object, place_2 - place_0)));
    float3 normal = normalize(normal_to_world(
        object,
        weight_0 * float3(scene.normals[vertex_0]) + weight_1 * float3(scene.normals[vertex_1]) +
            weight_2 * float3(scene.normals[vertex_2])
    ));
    if (!all(isfinite(normal))) normal = face_normal;
    if (dot(normal, face_normal) < 0.0f) normal = -normal;
    if (!hit.is_front) {
        normal = -normal;
        face_normal = -face_normal;
    }
    ZnPoint point = graph_point(
        scene, object, meshes, material, hit.triangle_index, hit.bary, hit.is_front,
        place_to_world(object, weight_0 * place_0 + weight_1 * place_1 + weight_2 * place_2), normal, face_normal,
        direction, 0.0f, 0.0f
    );
#ifdef ZN_IMAGES
    // (a leaf's outline comes from a picture: it needs the ray's width here, too)
    set_footprint(point, hit.distance * scene.frame->pixel_angle);
#endif
    return ask_graph_behind(point, material.graph_function, scene.graph_parameters + material.first_parameter);
}

// How much of a hit covers what is behind it, 0 to 1: culled back faces, alpha (with CLIP 0 or 1). `pass_glass`: for a
// ray of a mirror image, which goes straight through panes; the mirroring inside a pane is summed up in `render`.
inline float coverage_of_hit(thread const Scene& scene, Hit hit, float3 direction, bool pass_glass) {
    InstanceRecord object = scene.objects[hit.instance_index];
    // no alpha and no culling on this object
    if (!(object.material_count_and_hit_bits & 0x80000000u)) return 1.0f;
    MeshRecord meshes = scene.meshes[object.mesh_index];
    MaterialRecord material = scene.materials[material_index(scene, object, meshes, hit.triangle_index)];
#ifdef ZN_SOLID_GLASS
    // (what was entered must be left)
    if ((material.flags & MF_CULLS_BACK) && !hit.is_front &&
        !bends_light(scene, hit.instance_index, hit.triangle_index))
        return 0.0f;
#else
    if ((material.flags & MF_CULLS_BACK) && !hit.is_front) return 0.0f;
#endif
    if (!(material.flags & MF_ALPHA)) return 1.0f;
    if (material.flags & MF_GRAPH) {
        if (pass_glass && material.graph_lobe == LOBE_GLOSSY) return 0.0f;
        float3 see_through_color = light_through_graph(scene, object, meshes, material, hit, direction);
        return 1.0f - max3(see_through_color.x, see_through_color.y, see_through_color.z);
    }
    float alpha = material.alpha;
    if (material.alpha_texture >= 0) {
        float4 texel =
            sample_texture(scene, material.alpha_texture, hit_uv(scene, meshes, hit.triangle_index, hit.bary), -6.0f);
        alpha *= (material.flags & MF_ALPHA_FROM_BASE_COLOR) ? texel.a : texel.r;
    }
    if (material.alpha_mode == 1) return alpha >= 0.5f ? 1.0f : 0.0f; // CLIP
    return saturate(alpha);
}
