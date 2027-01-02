// Stored light. Light from the sky and from other surfaces changes slowly over a wall, so it is worked out at points on
// the surfaces and read from there by all pictures (15). This file says where such a point lies: its cell on the
// triangle, its normal, how far it is lifted off the surface, several places in a big cell. Used by the kernels of 41
// to 43.

// How the light is computed (42): one thread a point. Pass 0: the sky's light with what blocks it, and whether the
// point is valid (32 short rays: a point whose near surroundings are mostly closed, under a lap or inside another
// solid, is "buried", .w = 0). Each later pass: the sky + one more matt bounce (where a ray ends: the sun, the lamps,
// the glow and the light of the pass before). Light of materials and lamps that change goes to slots of its own, put
// together for each picture.
// The direction of a ray: one fixed Hammersley set, more of them near the normal, the same for every point, so the
// result is the same in every run.
inline float3 direction_of_ray(uint ray, uint ray_count, float3 tangent, float3 bitangent, float3 normal) {
    float random_1 = (float(ray) + 0.5f) / float(ray_count),
          random_2 = fract(radical_inverse(ray) + 0.5f / float(ray_count));
    float disc_radius = sqrt(random_1), disc_angle = 2.0f * PI * random_2;
    return normalize(
        tangent * (disc_radius * cos(disc_angle)) + bitangent * (disc_radius * sin(disc_angle)) +
            normal * sqrt(max(0.0f, 1.0f - random_1))
    );
}

// The share of 32 such rays of a given length that hit something solid.
inline float closed_share(
    instance_acceleration_structure structure, float3 origin, float3 normal, float3 face_normal, float ray_length
) {
    float3 tangent = abs(normal.z) < 0.999f ? normalize(cross(float3(0, 0, 1), normal)) : float3(1, 0, 0);
    float3 bitangent = cross(normal, tangent);
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(true);
    uint hit_count = 0, ray_count = 0;
    for (uint ray_index = 0; ray_index < 32; ++ray_index) {
        float3 direction = direction_of_ray(ray_index, 32, tangent, bitangent, normal);
        if (dot(direction, face_normal) <= 0.0f) continue;
        ray_count++;
        COUNT_RAYS(8);
        ray tested_ray(origin, direction, 0.0f, ray_length);
        if (tracer.intersect(tested_ray, structure, MASK_INDIRECT_OPAQUE).type != intersection_type::none) hit_count++;
    }
    return ray_count > 0 ? float(hit_count) / float(ray_count) : 1.0f;
}

// How far around a point is looked to tell whether it is buried: half its cell. (A cell is as long as its longest edge.
// With a whole one, in a window frame's chamber, 3 cm wide and a metre long, points 2 to 5 cm in counted as buried
// though a camera looks at them, and the cells between them and the open ones took the open ones' light alone: bright
// rectangles with a hard edge.)
inline float reach_of_burying(float spacing, float nearness_limit, bool is_moved) {
    float distance = clamp(spacing, 0.01f, nearness_limit);
    return is_moved ? max(distance, 0.1f) : max(0.5f * distance, 0.01f);
}

#define POINT_SHIFT_STEP (1.0f / 1024.0f) // a moved point's shift, in cells of its grid

inline float2 shift_of_point(uint packed_shift) {
    return float2(int2(int(packed_shift << 12) >> 20, int(packed_shift) >> 20)) * POINT_SHIFT_STEP;
}

// A vertex point's flat triangle (bits 0-29 of point.z: its number + 1) as two edges from the vertex. False: it has
// none.
inline bool cell_of_vertex(
    InstanceRecord object, MeshRecord mesh, uint4 point, device const packed_float3* positions,
    device const uint* indices, thread float3& edge_a, thread float3& edge_b
) {
    uint triangle_index = point.z & 0x3fffffffu;
    if (triangle_index == 0u) return false;
    uint first_index = mesh.first_index + (triangle_index - 1u) * 3;
    uint corner_index = indices[first_index] == point.y ? 0u : indices[first_index + 1] == point.y ? 1u : 2u;
    float3 vertex_place = float3(positions[mesh.first_vertex + point.y]);
    edge_a = direction_to_world(
        object, float3(positions[mesh.first_vertex + indices[first_index + (corner_index + 1u) % 3u]]) - vertex_place
    );
    edge_b = direction_to_world(
        object, float3(positions[mesh.first_vertex + indices[first_index + (corner_index + 2u) % 3u]]) - vertex_place
    );
    return true;
}

// A light point's place, its normals (the smooth one, and the face's on the side that the winding gives) and the
// spacing of its grid.
inline void place_of_point(
    InstanceRecord object, MeshRecord mesh, uint4 point, device const packed_float3* positions,
    device const packed_float3* normals, device const uint* indices, float nearness_limit, thread float3& place,
    thread float3& normal, thread float3& face_normal, thread float& spacing
) {
    if ((point.w & 0xffu) == 0u) {
        uint vertex_index = mesh.first_vertex + point.y;
        place = place_to_world(object, float3(positions[vertex_index]));
        float3 edge_a, edge_b;
        if (point.w != 0u && cell_of_vertex(object, mesh, point, positions, indices, edge_a, edge_b)) {
            float2 shift_in_cells = shift_of_point(point.w);
            place += edge_a * shift_in_cells.x + edge_b * shift_in_cells.y;
        }
        normal = normalize(normal_to_world(object, float3(normals[vertex_index])));
        face_normal = normal;
        spacing = 0.2f * nearness_limit;
    } else {
        uint first_index = mesh.first_index + point.y * 3;
        uint vertex_0 = mesh.first_vertex + indices[first_index],
             vertex_1 = mesh.first_vertex + indices[first_index + 1],
             vertex_2 = mesh.first_vertex + indices[first_index + 2];
        float cells_per_side = float(point.w & 0xffu);
        float2 shift_in_cells = shift_of_point(point.w); // moved out of a solid (`light_place`)
        float weight_1 = (float(point.z & 0xffffu) + shift_in_cells.x) / cells_per_side,
              weight_2 = (float((point.z >> 16) & 0x3fffu) + shift_in_cells.y) / cells_per_side,
                  weight_0 = 1.0f - weight_1 - weight_2;
        float3 place_0 = positions[vertex_0], place_1 = positions[vertex_1], place_2 = positions[vertex_2];
        place = place_to_world(object, weight_0 * place_0 + weight_1 * place_1 + weight_2 * place_2);
        float3 edge_1 = direction_to_world(object, place_1 - place_0),
               edge_2 = direction_to_world(object, place_2 - place_0), edge_3 = edge_2 - edge_1;
        // the side that the winding gives, as in the renderer's test for front and back
        face_normal = normalize(cross(edge_1, edge_2));
        normal = normalize(normal_to_world(
            object,
            weight_0 * float3(normals[vertex_0]) + weight_1 * float3(normals[vertex_1]) +
                weight_2 * float3(normals[vertex_2])
        ));
        if (dot(normal, face_normal) < 0.0f) normal = -normal;
        spacing = sqrt(max(max(dot(edge_1, edge_1), dot(edge_2, edge_2)), dot(edge_3, edge_3))) / cells_per_side;
    }
    // the other side (a back copy, or a closed shell turned inside out)
    if (point.z & 0x40000000u) {
        normal = -normal;
        face_normal = -face_normal;
    }
}

#define POINT_SEEN 0x40000000u // (points.x: a camera of the shot sees its cell, `light_mark`)

// A cell's point, where a camera sees it, stands for the whole cell, not for the one spot that it lies on. So its rays
// start all over the cell (half a cell to each side), where the face is open. If all started at the point, one beside a
// pipe, under a frame's foot or where a bar comes out would have the light of that spot and spread it a cell far: dark
// dabs along pipes, a comb where strips of triangles run under a bar. Spots inside something, over the face's edge or
// with something close over them (`reach_of_burying`) take the opposite one, else the point itself.
struct CellSpots {
    float3 place, face_normal, cell_edge_a, cell_edge_b;
    float ray_start_lift, needed_free_height;
    bool is_spread;
    uint tested_spots, open_at_spot, open_opposite_spot;
};

inline CellSpots spots_of_cell(
    InstanceRecord object, MeshRecord mesh, uint4 point, device const packed_float3* positions,
    device const uint* indices, constant FrameRecord& frame, float3 place, float3 face_normal, float ray_start_lift,
    float spacing
) {
    CellSpots cell_spots = {place, face_normal, 0.0f, 0.0f, ray_start_lift, 0.0f, false, 0u, 0u, 0u};
    uint cells_per_side = point.w & 0xffu;
    if (!(flags_of(frame) & F_LIGHT_IS_CELL_MEAN) || cells_per_side == 0u || !(point.x & POINT_SEEN)) return cell_spots;
    uint first_index = mesh.first_index + point.y * 3;
    float3 place_0 = positions[mesh.first_vertex + indices[first_index]];
    cell_spots.cell_edge_a =
        direction_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 1]]) - place_0) /
        float(cells_per_side);
    cell_spots.cell_edge_b =
        direction_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 2]]) - place_0) /
        float(cells_per_side);
    cell_spots.needed_free_height = reach_of_burying(spacing, frame.nearness_limit, point.w > 0xffu);
    cell_spots.is_spread = true;
    return cell_spots;
}

inline bool is_spot_open(instance_acceleration_structure structure, thread const CellSpots& spots, float3 spot_shift) {
    Tracer tracer;
    tracer.assume_geometry_type(geometry_type::triangle);
    tracer.force_opacity(forced_opacity::opaque);
    tracer.accept_any_intersection(true);
    float3 origin = spots.place + spots.face_normal * spots.ray_start_lift;
    float way_length = length(spot_shift);
    if (way_length > 1e-6f &&
        tracer.intersect(
            ray(origin, spot_shift / way_length, 0.0f, way_length), structure, MASK_INDIRECT_OPAQUE
        ).type !=
            intersection_type::none)
        return false;
    if (tracer
            .intersect(
                ray(
                    origin + spot_shift, spots.face_normal, 0.0f, spots.needed_free_height
                ), structure, MASK_INDIRECT_OPAQUE
            )
            .type != intersection_type::none)
        return false;
    // over the face's edge there is nothing under it: out of the mouth of a window frame's chamber the light is ten
    // times brighter
    return tracer
               .intersect(
                   ray(origin + spot_shift, -spots.face_normal, 0.0f, 2e-3f + 0.1f * way_length), structure,
                   MASK_INDIRECT_OPAQUE | MASK_INDIRECT_CLEAR
               )
               .type != intersection_type::none;
}

inline float3 shift_in_cell(thread const CellSpots& spots, uint spot_index) {
    return spots.cell_edge_a * (fract(0.5f + 0.7548776662f * float(spot_index)) - 0.5f) +
        spots.cell_edge_b * (fract(0.5f + 0.5698402910f * float(spot_index)) - 0.5f);
}

// SPOTS places in the cell for all rays of a point, each tested once. Ray k starts at spot_of_ray(k): each run of SPOTS
// rays takes every place once, shifted from run to run, so a place's rays look into all directions.
#define SPOTS_PER_CELL 32u

// Which place a ray takes must not hang together with where it goes. The compass direction of ray k is k's bits read
// backwards, its height k / ray_count. With the places in their plain order the four rays of one height and eighth of
// the compass got four places in one narrow strip of the cell, and the shade of a window reveal was lost (2 to 3
// levels). So the places are a Hammersley set, and each bit of k switches bits of the place's number. The numbers come
// from a search for the least error at 4,000 random edges seen through random windows, for 64 to 1,024 rays; within a
// run of 32 rays every place comes once.
inline uint switch_bits(uint switched_number, thread const uint* mask_of_bit, uint bit_count) {
    uint result = 0u;
    for (uint bit_index = 0; bit_index < bit_count; ++bit_index)
        result ^= (switched_number >> bit_index & 1u) ? mask_of_bit[bit_index] : 0u;
    return result;
}

inline uint turn_of_run(uint ray) {
    const uint mask_of_bit[5] = {29u, 1u, 10u, 7u, 28u};
    return switch_bits(ray / SPOTS_PER_CELL, mask_of_bit, 5u);
}

inline uint spot_of_ray(uint ray) {
    const uint mask_of_bit[5] = {9u, 12u, 19u, 25u, 7u};
    return switch_bits(ray, mask_of_bit, 5u) ^ turn_of_run(ray);
}

// The n-th ray to trace, so that threads which share a point's rays (n = part, part + parts, ...) have few places each
// (`parts` divides SPOTS): the ray of n's run that starts at place n % SPOTS.
inline uint ray_of_index(uint ray_number) {
    const uint mask_of_bit[5] = {30u, 19u, 29u, 31u, 9u};
    return (ray_number & ~(SPOTS_PER_CELL - 1u)) | switch_bits(
        (ray_number ^ turn_of_run(ray_number)) & (SPOTS_PER_CELL - 1u), mask_of_bit, 5u
    );
}

inline float3 shift_of_spot(thread const CellSpots& spots, uint spot_index) {
    return spots.cell_edge_a * ((float(spot_index) + 0.5f) / float(SPOTS_PER_CELL) - 0.5f) +
        spots.cell_edge_b * (radical_inverse(spot_index) + 0.5f / float(SPOTS_PER_CELL) - 0.5f);
}

// Where ray k starts (without the lift off the face).
inline float3 start_in_cell(instance_acceleration_structure structure, thread CellSpots& spots, uint ray) {
    if (!spots.is_spread) return spots.place;
    uint spot_index = spot_of_ray(ray);
    uint spot_bit = 1u << spot_index;
    float3 spot_shift = shift_of_spot(spots, spot_index);
    if ((spots.tested_spots & spot_bit) == 0u) {
        spots.tested_spots |= spot_bit;
        if (is_spot_open(structure, spots, spot_shift))
            spots.open_at_spot |= spot_bit;
        else if (is_spot_open(structure, spots, -spot_shift))
            spots.open_opposite_spot |= spot_bit;
    }
    return (spots.open_at_spot & spot_bit) != 0u      ? spots.place + spot_shift
        : (spots.open_opposite_spot & spot_bit) != 0u ? spots.place - spot_shift
                                            : spots.place;
}

// One of the shot's cameras (`Window::for_light_store` in src/geometry.rs, the one place that reads lens and shift).
// Ask it only through the two functions below. `eye`: its place, and pixels per radian. `x`, `y`, `z`: its axes, and
// the half picture's tangents. `shift_and_slant`: the shifted middle's tangents, and how much a margin grows by them.
struct PlaceCamera {
    float4 eye, right, up, forward, shift_and_slant;
};

// The ray through a place (-1 to 1, y down) of its picture; `enlargement`: of a picture so many times as large.
inline float3 ray_of_place_camera(PlaceCamera camera, float2 place_in_picture, float enlargement) {
    float3 middle_direction =
        camera.forward.xyz + camera.right.xyz * camera.shift_and_slant.x + camera.up.xyz * camera.shift_and_slant.y;
    return normalize(
        middle_direction + camera.right.xyz * (place_in_picture.x * camera.right.w * enlargement) -
            camera.up.xyz * (place_in_picture.y * camera.up.w * enlargement)
    );
}

// Does the picture show a place, seen from the eye, or anything up to `margin` beside it?
inline bool place_camera_shows(PlaceCamera camera, float3 eye_to_place, float margin) {
    float view_depth = dot(eye_to_place, camera.forward.xyz);
    float3 across_axis = camera.right.xyz - camera.forward.xyz * camera.shift_and_slant.x,
           upward_axis = camera.up.xyz - camera.forward.xyz * camera.shift_and_slant.y;
    return !(
        view_depth < -margin || abs(dot(eye_to_place, across_axis)) > max(view_depth, 0.0f) * camera.right.w +
            margin * camera.shift_and_slant.z ||
        abs(dot(eye_to_place, upward_axis)) > max(view_depth, 0.0f) * camera.up.w + margin * camera.shift_and_slant.w
    );
}

#define LEAST_CLOSE_CELL_PIXELS 16.0f
// (four in pass 1 would take 9 % more time; more in the later bounces showed nothing)
#define RAYS_WHEN_CLOSE(pass) ((pass) == 0u ? 4u : (pass) == 1u ? 2u : 1u)

inline bool is_cell_close(
    instance_acceleration_structure structure, InstanceRecord object, MeshRecord mesh, uint4 point,
    device const packed_float3* positions, device const uint* indices, constant PlaceCamera* cameras, uint camera_count
) {
    float3 cell_place, edge_a, edge_b;
    uint cells_per_side = point.w & 0xffu;
    if (cells_per_side > 0u) {
        uint first_index = mesh.first_index + point.y * 3;
        cell_place = place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index]]));
        edge_a =
            (place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 1]])) - cell_place) /
            float(cells_per_side);
        edge_b =
            (place_to_world(object, float3(positions[mesh.first_vertex + indices[first_index + 2]])) - cell_place) /
            float(cells_per_side);
        cell_place += edge_a * float(point.z & 0xffffu) + edge_b * float((point.z >> 16) & 0x3fffu);
    } else {
        if (!cell_of_vertex(object, mesh, point, positions, indices, edge_a, edge_b)) return false;
        cell_place = place_to_world(object, float3(positions[mesh.first_vertex + point.y]));
    }
    float3 cell_normal = cross(edge_a, edge_b);
    float cell_size = sqrt(length(cell_normal));
    cell_normal = normalize(cell_normal);
    if (!all(isfinite(cell_normal))) return false;
    for (uint camera = 0; camera < camera_count; ++camera) {
        float3 eye_to_place = cell_place - cameras[camera].eye.xyz;
        float distance = length(eye_to_place);
        if (distance > cell_size * cameras[camera].eye.w / LEAST_CLOSE_CELL_PIXELS || distance < 1e-3f) continue;
        float margin = 2.0f * cell_size; // a cell reaches into the picture from outside
        if (!place_camera_shows(cameras[camera], eye_to_place, margin)) continue;
        // seen from there, or one of its neighbours is (the point itself may stand in a wall): the ray may end one cell
        // early
        float3 direction = eye_to_place / distance;
        Tracer tracer;
        tracer.assume_geometry_type(geometry_type::triangle);
        tracer.force_opacity(forced_opacity::opaque);
        tracer.accept_any_intersection(true);
        float last_distance = distance - min(cell_size / max(abs(dot(direction, cell_normal)), 0.2f), 0.5f * distance);
        if (tracer
                .intersect(
                    ray(cameras[camera].eye.xyz, direction, 0.0f, last_distance), structure, MASK_INDIRECT_OPAQUE
                )
                .type == intersection_type::none)
            return true;
    }
    return false;
}

// Points that no camera of the shot sees (directly, through a pane or in a mirror image) only feed the bounces, where a
// hundred of them are averaged. They get fewer rays, turned by a random angle per point so that their errors average
// out, and no last bounce. And only one point in a block of 4 x 4 of a triangle's grid (near its middle: a triangle's
// corners stand in the corners of rooms, where it is darker) is computed; the others copy it, unless it is buried.
// points.x: bit 30 seen (`light_mark`), bit 29 copies, bits 0-27 the object.
#define POINT_COPIES 0x20000000u
// seen, but its cells never cover more than SMALL_PIXELS pixels: half the rays, turned (a pixel averages several)
#define POINT_SMALL_IN_PICTURE 0x10000000u
// (off: 2.5 made some shots grainier, and most have hardly any such points)
#define LARGEST_SMALL_CELL_PIXELS 0.0f
// (bit 31, in Rust only: not seen, but close to a point that is)
#define OBJECT_OF_POINT(packed) ((packed) & 0x0fffffffu)
#define COARSE_BLOCK_MASK 3u

inline uint copied_point(uint point_index, uint4 point) {
    uint cells_per_side = point.w & 0xffu, column = point.z & 0xffffu, row = (point.z >> 16) & 0x3fffu,
         block_column = column & ~COARSE_BLOCK_MASK, block_row = row & ~COARSE_BLOCK_MASK;
    if (block_column + block_row + 2u <= cells_per_side) {
        block_column++;
        block_row++;
    }
#define INDEX_IN_GRID(column, row) ((column) * (cells_per_side + 1u) - ((column) * ((column) - 1u)) / 2u + (row))
    return point_index - INDEX_IN_GRID(column, row) + INDEX_IN_GRID(block_column, block_row);
#undef INDEX_IN_GRID
}

inline uint rays_of_point(uint full_count, uint pass, uint4 point, constant FrameRecord& frame) {
    if (point.x & POINT_SMALL_IN_PICTURE) return full_count >> 1;
    if ((point.x & POINT_SEEN) || frame.ray_halvings_of_unseen == 0u)
        return full_count * ((point.z & 0x80000000u) ? RAYS_WHEN_CLOSE(pass) : 1u);
    return max(full_count >> ((frame.ray_halvings_of_unseen >> (8u * min(pass, 3u))) & 0xffu), 4u);
}

inline void turn_directions(
    uint point_index, uint4 point, constant FrameRecord& frame, thread float3& tangent, thread float3& bitangent
) {
    if ((point.x & (POINT_SEEN | POINT_SMALL_IN_PICTURE)) == POINT_SEEN || frame.ray_halvings_of_unseen == 0u) return;
    uint point_hash = point_index * 0x9E3779B9u;
    point_hash ^= point_hash >> 15;
    point_hash *= 0x2C1B3C6Du;
    point_hash ^= point_hash >> 12;
    point_hash *= 0x297A2D39u;
    point_hash ^= point_hash >> 15;
    float turn_angle = float(point_hash) * (2.0f * PI / 4294967296.0f), cosine = cos(turn_angle),
        sine = sin(turn_angle);
    float3 turned_tangent = tangent * cosine + bitangent * sine;
    bitangent = bitangent * cosine - tangent * sine;
    tangent = turned_tangent;
}
