//! Small bright surfaces: a lamp's own post a hand away from it, a shade that shines. Few of a point's rays meet them,
//! and as all points send their rays the same ways, that drew blotches and wavy streaks over a plain room's walls. So
//! places on whatever is far brighter than the rest (by the sky, the sun, the lamps or its own glow), spread by their
//! light, get a ray from every seen point in pass 1. How close together they lie stands in a table: a ray that meets
//! such a surface by chance counts for less.
//!
//! They are looked for where whole triangles stand out (a scene without any traces nothing extra), but then cell by
//! cell of a triangle's grid: a post's triangle is as long as the post and glows at its top only. And at every scene
//! state whose light is computed as a whole, with what moves: a moving lamp's shade is as bright as a still one's.
use super::*;

pub(super) struct BrightPlaces {
    /// (`c`: the place, and places per m2 there; `u`: the surface's normal)
    place_records: Vec<LampRecord>,
    /// per instance where its triangles begin (or none), per triangle where its cells begin (0: none), per cell the
    /// density
    density_table: Vec<u32>,
    /// per instance: so much of this light comes from it that all light is computed anew when it moves
    pub(super) is_important_instance: Vec<bool>,
    place_count: u32,
    /// a good part of this light is the surfaces' own
    pub(super) emits_light: bool,
    /// found from pass 0; else after pass 1, for the later bounces
    is_from_first_pass: bool,
}

/// A triangle of an instance, and what was found for it: its light, or its brightness.
type TriangleAndValue = (usize, usize, f32);

struct BrightCell {
    instance_index: usize,
    triangle_index: usize,
    cell_index: u32,
    radiance: f32,
    area: f32,
}
impl BrightCell {
    fn emitted_power(&self) -> f64 {
        self.radiance as f64 * self.area as f64
    }
}

/// The scene state in which bright surfaces are looked for, and its light.
/// (plain lists, because several threads read them)
struct BrightSearch<'a> {
    positions: &'a [[f32; 3]],
    indices: &'a [u32],
    mesh_records: &'a [MeshRecord],
    triangle_grids: &'a [[u32; 2]],
    triangle_material_slots: &'a [u16],
    greatest_slot_strengths: &'a [f32],
    scene_state: SceneStateView<'a>,
    is_after_first_bounce: bool,
    point_records: &'a [[u32; 4]],
    first_pass_light: &'a [[u16; 4]],
    searched_pass_light: &'a [[u16; 4]],
    sun_and_lamp_light: &'a [[u16; 4]],
    direct_slot_light: &'a [[u16; 4]],
}

fn luminance_of_color(color: [f32; 3]) -> f32 {
    0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
}

impl BrightSearch<'_> {
    fn mesh_record(&self, instance_index: usize) -> &MeshRecord {
        &self.mesh_records[self.scene_state.instance_records[instance_index].mesh_index as usize]
    }

    /// What falls on a point. A lamp with a slot of its own counts with the most it ever gives.
    fn irradiance_at(&self, point_index: usize) -> f32 {
        if self.is_after_first_bounce {
            return luminance_of_color(color_from_halves(&self.searched_pass_light[point_index]));
        }
        let slot_light: f32 = self
            .greatest_slot_strengths
            .iter()
            .enumerate()
            .map(|(lamp_slot, greatest_strength)| {
                greatest_strength
                    * luminance_of_color(color_from_halves(
                        &self.direct_slot_light[lamp_slot * self.point_records.len() + point_index],
                    ))
            })
            .sum();
        luminance_of_color(color_from_halves(&self.first_pass_light[point_index]))
            + luminance_of_color(color_from_halves(&self.sun_and_lamp_light[point_index]))
            + slot_light
    }

    /// Calls `visit_point` with points of a triangle, about `least_points_per_side` on each side.
    fn for_points_of_triangle(
        &self,
        instance_index: usize,
        triangle_index: usize,
        least_points_per_side: usize,
        visit_point: &mut dyn FnMut(usize),
    ) {
        let mesh_record = self.mesh_record(instance_index);
        for side_index in 0..1 + (mesh_record.is_two_sided != 0) as usize {
            let first_point_of_side = self.first_point_of_side(instance_index, side_index);
            if mesh_record.has_points_at_vertices != 0 {
                (0..3).for_each(|corner_index| {
                    visit_point(first_point_of_side + self.vertex_in_mesh(mesh_record, triangle_index, corner_index))
                });
            } else {
                let [grid_start, grid_rows] = self.triangle_grids[mesh_record.first_triangle as usize + triangle_index];
                let grid_rows = (grid_rows & 0xffff) as usize;
                let points_on_side = (grid_rows + 1) * (grid_rows + 2) / 2;
                (0..points_on_side)
                    .step_by((points_on_side / least_points_per_side).max(1))
                    .for_each(|index_in_block| visit_point(first_point_of_side + grid_start as usize + index_in_block));
            }
        }
    }

    fn first_point_of_side(&self, instance_index: usize, side_index: usize) -> usize {
        self.scene_state.instance_records[instance_index].first_point as usize
            + side_index * self.mesh_record(instance_index).point_count_of_one_side as usize
    }

    /// Within its mesh.
    fn vertex_in_mesh(&self, mesh_record: &MeshRecord, triangle_index: usize, corner_index: usize) -> usize {
        self.indices[mesh_record.first_index as usize + 3 * triangle_index + corner_index] as usize
    }

    /// What a triangle throws back of the light that falls on it, and its own glow.
    fn reflectance_and_emission(&self, instance_index: usize, triangle_index: usize) -> (f32, f32) {
        let instance_record = &self.scene_state.instance_records[instance_index];
        let first_triangle = self.mesh_record(instance_index).first_triangle as usize;
        let material_slot = self.triangle_material_slots[first_triangle + triangle_index] as u32 & 0xfff;
        let material_slot = material_slot.min((instance_record.material_count_and_hit_bits & 0x1fff_ffff) - 1);
        let material_index =
            self.scene_state.material_indices[(instance_record.first_material + material_slot) as usize] as usize;
        let material_record = &self.scene_state.materials_and_lights.materials_for_light[material_index];
        let diffuse_part = if material_record.flags & MF_ABSORB != 0 {
            0.0
        } else {
            material_record.surface_weight
        };
        let [red, green, blue, _] = material_record.base_color;
        let [emission_red, emission_green, emission_blue] = [0, 1, 2].map(|channel| material_record.emission[channel]);
        (
            diffuse_part * luminance_of_color([red, green, blue]) / std::f32::consts::PI,
            if self.is_after_first_bounce {
                0.0
            } else {
                luminance_of_color([emission_red, emission_green, emission_blue])
            },
        )
    }

    fn corners_in_world(&self, instance_index: usize, triangle_index: usize) -> [Vec3; 3] {
        let (matrix_rows, mesh_record) = (
            &self.scene_state.instance_records[instance_index].to_world,
            self.mesh_record(instance_index),
        );
        [0, 1, 2].map(|corner_index| {
            let vertex_index =
                mesh_record.first_vertex as usize + self.vertex_in_mesh(mesh_record, triangle_index, corner_index);
            let position = self.positions[vertex_index];
            Vec3::from(matrix_rows.map(|matrix_row| {
                matrix_row[0] * position[0] + matrix_row[1] * position[1] + matrix_row[2] * position[2] + matrix_row[3]
            }))
        })
    }

    fn area_of_triangle(&self, instance_index: usize, triangle_index: usize) -> f32 {
        let corners = self.corners_in_world(instance_index, triangle_index);
        0.5 * (corners[1] - corners[0]).cross(corners[2] - corners[0]).length()
    }

    /// Into how many cells each edge of a triangle is cut.
    fn cells_per_edge(&self, instance_index: usize, triangle_index: usize) -> usize {
        let mesh_record = self.mesh_record(instance_index);
        if mesh_record.has_points_at_vertices != 0 {
            1
        } else {
            (self.triangle_grids[mesh_record.first_triangle as usize + triangle_index][1] & 0xffff) as usize
        }
    }

    /// All triangles that `value_of` gives a value for, among those that light from around can meet.
    fn triangles_with_value(&self, value_of: &(dyn Fn(usize, usize) -> Option<f32> + Sync)) -> Vec<TriangleAndValue> {
        const TRIANGLES_PER_BLOCK: usize = 20_000;
        let triangle_blocks: Vec<(usize, usize, usize)> = (0..self.scene_state.instance_records.len())
            .filter(|&instance_index| {
                self.scene_state.placed_structure_of_instance[instance_index].ray_mask & RAY_MASK_OF_INDIRECT_RAYS != 0
            })
            .flat_map(|instance_index| {
                let triangle_count = self.mesh_record(instance_index).triangle_count as usize;
                (0..triangle_count)
                    .step_by(TRIANGLES_PER_BLOCK)
                    .map(move |start_triangle| {
                        (
                            instance_index,
                            start_triangle,
                            (start_triangle + TRIANGLES_PER_BLOCK).min(triangle_count),
                        )
                    })
            })
            .collect();
        let next_block_index = std::sync::atomic::AtomicUsize::new(0);
        let take_block = || triangle_blocks.get(next_block_index.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        let mut triangle_values: Vec<TriangleAndValue> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..12)
                .map(|_| {
                    scope.spawn(|| {
                        let mut triangle_values = vec![];
                        while let Some(&(instance_index, start_triangle, end_triangle)) = take_block() {
                            triangle_values.extend((start_triangle..end_triangle).filter_map(|triangle_index| {
                                value_of(instance_index, triangle_index)
                                    .map(|triangle_value| (instance_index, triangle_index, triangle_value))
                            }));
                        }
                        triangle_values
                    })
                })
                .collect();
            threads.into_iter().flat_map(|thread| thread.join().unwrap()).collect()
        });
        triangle_values.sort_unstable_by_key(|&(instance_index, triangle_index, _)| (instance_index, triangle_index));
        triangle_values
    }

    /// The bright triangles, and the brightness of an average surface that is seen; none where nothing stands out.
    fn find_bright_triangles(&self, light_store: &LightStore) -> Option<(f32, Vec<TriangleAndValue>)> {
        let outstanding_factor = number_from_environment("REEVEE_HOT", 12.0);
        let needed_passes = light_store.needed_passes.borrow();
        let needed_passes: &[u8] = &needed_passes;
        let known_irradiance = |point_index: usize| {
            (self.point_records[point_index][0] != u32::MAX && needed_passes[point_index] != 0)
                .then(|| self.irradiance_at(point_index))
        };
        let seen_points = indices_where(self.point_records.len(), &|point_index| {
            self.point_records[point_index][0] != u32::MAX && self.point_records[point_index][0] & POINT_IS_SEEN != 0
        });
        let (irradiance_sum, counted_points) = seen_points
            .iter()
            .step_by(1 + seen_points.len() / 200_000)
            .filter_map(|&point_index| known_irradiance(point_index as usize))
            .fold((0f64, 0f64), |(irradiance_sum, counted_points), irradiance| {
                (irradiance_sum + irradiance as f64, counted_points + 1.0)
            });
        let mean_radiance = (irradiance_sum / counted_points.max(1.0)) as f32 * 0.5 / std::f32::consts::PI;
        if !self.is_after_first_bounce {
            light_store.mean_seen_brightness.set(mean_radiance);
            light_store.weighs_bright_places.set(seen_points.len() > 300_000);
        }
        // Does anything stand out? Without the points that are known only because the base frame's bright surfaces
        // wanted them: the answer must not depend on what shone there.
        let points_for_bright_places_only: &std::collections::HashSet<u32> =
            &light_store.points_needed_for_bright_places_only.read().unwrap();
        let outstanding_triangles = self.triangles_with_value(&|instance_index, triangle_index| {
            let (mut triangle_irradiance_sum, mut counted_triangle_points) = (0f32, 0f32);
            self.for_points_of_triangle(instance_index, triangle_index, 12, &mut |point_index| {
                if let (Some(irradiance), false) = (
                    known_irradiance(point_index),
                    points_for_bright_places_only.contains(&(point_index as u32)),
                ) {
                    triangle_irradiance_sum += irradiance;
                    counted_triangle_points += 1.0
                }
            });
            let (reflectance, emitted_light) = self.reflectance_and_emission(instance_index, triangle_index);
            let radiance = triangle_irradiance_sum / counted_triangle_points.max(1.0) * reflectance + emitted_light;
            (radiance > outstanding_factor * mean_radiance && radiance.is_finite())
                .then(|| radiance * self.area_of_triangle(instance_index, triangle_index))
        });
        let outstanding_power: f64 = outstanding_triangles
            .iter()
            .map(|&(_, _, triangle_power)| triangle_power as f64)
            .sum();
        if outstanding_power < number_from_environment("REEVEE_HOT_SUM", 0.05) as f64 * mean_radiance as f64
            || outstanding_power <= 0.0
        {
            return None;
        }
        let lowest_radiance = number_from_environment("REEVEE_HOT_LOW", 4.0) * mean_radiance;
        let bright_triangles = self.triangles_with_value(&|instance_index, triangle_index| {
            let mut greatest_irradiance = 0f32;
            self.for_points_of_triangle(instance_index, triangle_index, usize::MAX, &mut |point_index| {
                if let Some(irradiance) = known_irradiance(point_index) {
                    greatest_irradiance = greatest_irradiance.max(irradiance)
                }
            });
            let (reflectance, emitted_light) = self.reflectance_and_emission(instance_index, triangle_index);
            let radiance = greatest_irradiance * reflectance + emitted_light;
            (radiance > lowest_radiance && radiance.is_finite()).then_some(radiance)
        });
        Some((mean_radiance, bright_triangles))
    }

    /// Where the table has no room for all: the brightest.
    fn keep_brightest_that_fit(&self, bright_triangles: &mut Vec<TriangleAndValue>) {
        let cell_count_of = |instance_index, triangle_index| self.cells_per_edge(instance_index, triangle_index).pow(2);
        let total_cell_count: usize = bright_triangles
            .iter()
            .map(|&(instance_index, triangle_index, _)| cell_count_of(instance_index, triangle_index))
            .sum();
        if total_cell_count <= DENSITY_TABLE_CAPACITY {
            return;
        }
        bright_triangles.sort_unstable_by(|left, right| {
            right
                .2
                .total_cmp(&left.2)
                .then((left.0, left.1).cmp(&(right.0, right.1)))
        });
        let mut cells_left = DENSITY_TABLE_CAPACITY;
        bright_triangles.retain(|&(instance_index, triangle_index, _)| {
            let cell_count = cell_count_of(instance_index, triangle_index);
            let fits_into_table = cell_count <= cells_left;
            if fits_into_table {
                cells_left -= cell_count
            }
            fits_into_table
        });
        bright_triangles.sort_unstable_by_key(|&(instance_index, triangle_index, _)| (instance_index, triangle_index));
    }

    /// Marks every point of these triangles as needed. Out: those that were not needed before, in order.
    fn mark_points_as_needed(&self, bright_triangles: &[TriangleAndValue], needed_passes: &mut [u8]) -> Vec<u32> {
        let mut new_points = vec![];
        for &(instance_index, triangle_index, _) in bright_triangles {
            self.for_points_of_triangle(instance_index, triangle_index, usize::MAX, &mut |point_index| {
                let is_copy = self.point_records[point_index][0] != u32::MAX
                    && self.point_records[point_index][0] & POINT_IS_COPY != 0;
                let source_point = if is_copy {
                    source_of_copy(point_index as u32, &self.point_records[point_index]) as usize
                } else {
                    point_index
                };
                for needed_point in [point_index, source_point] {
                    if self.point_records[needed_point][0] != u32::MAX && needed_passes[needed_point] == 0 {
                        needed_passes[needed_point] = 1;
                        new_points.push(needed_point as u32);
                    }
                }
            });
        }
        new_points.sort_unstable();
        new_points
    }

    /// The light of every cell of these triangles: the mean of its corners over both sides, without buried ones. Also
    /// the table for their densities, with 0 in each cell.
    fn measure_bright_cells(&self, bright_triangles: &[TriangleAndValue]) -> (Vec<BrightCell>, Vec<u32>) {
        let mut density_table = vec![u32::MAX; self.scene_state.instance_records.len()];
        let mut bright_cells: Vec<BrightCell> = vec![];
        for &(instance_index, triangle_index, _) in bright_triangles {
            if density_table[instance_index] == u32::MAX {
                density_table[instance_index] = density_table.len() as u32;
                density_table.resize(
                    density_table.len() + self.mesh_record(instance_index).triangle_count as usize,
                    0,
                );
            }
            let cells_per_edge = self.cells_per_edge(instance_index, triangle_index);
            let (reflectance, emitted_light) = self.reflectance_and_emission(instance_index, triangle_index);
            let first_cell = density_table.len();
            let table_entry = density_table[instance_index] as usize + triangle_index;
            density_table[table_entry] = first_cell as u32;
            density_table.resize(first_cell + cells_per_edge * cells_per_edge, 0);
            let cell_area =
                self.area_of_triangle(instance_index, triangle_index) / (cells_per_edge * cells_per_edge) as f32;
            for row in 0..cells_per_edge {
                for column in 0..cells_per_edge - row {
                    // (a cell of the grid is two triangles, at the long edge only one)
                    for is_upper in 0..if column + row + 2 > cells_per_edge { 1 } else { 2 } {
                        let irradiance =
                            self.light_in_cell(instance_index, triangle_index, (column, row), is_upper == 1);
                        let radiance = irradiance * reflectance + emitted_light;
                        if radiance > 0.0 && radiance.is_finite() && cell_area > 0.0 {
                            let cell_index = (row * (2 * cells_per_edge - row) + 2 * column + is_upper) as u32;
                            bright_cells.push(BrightCell {
                                instance_index,
                                triangle_index,
                                cell_index,
                                radiance,
                                area: cell_area,
                            });
                        }
                    }
                }
            }
        }
        (bright_cells, density_table)
    }

    fn light_in_cell(
        &self,
        instance_index: usize,
        triangle_index: usize,
        (column, row): (usize, usize),
        is_upper: bool,
    ) -> f32 {
        // (1.0 and 3.0 as half floats: what a pass writes for a point that is not buried)
        const NOT_BURIED: [u16; 2] = [0x3c00, 0x4200];
        let mesh_record = self.mesh_record(instance_index);
        let cells_per_edge = self.cells_per_edge(instance_index, triangle_index);
        let cell_corners = if is_upper {
            [(column + 1, row + 1), (column + 1, row), (column, row + 1)]
        } else {
            [(column, row), (column + 1, row), (column, row + 1)]
        };
        let index_in_grid =
            |(column, row): (usize, usize)| column * (cells_per_edge + 1) - (column * column.wrapping_sub(1)) / 2 + row;
        let (mut irradiance_sum, mut counted_points, mut sum_with_buried_points) = (0f32, 0f32, 0f32);
        for side_index in 0..1 + (mesh_record.is_two_sided != 0) as usize {
            let first_point_of_side = self.first_point_of_side(instance_index, side_index);
            for (corner_index, &corner) in cell_corners.iter().enumerate() {
                let point_index = first_point_of_side
                    + if mesh_record.has_points_at_vertices != 0 {
                        self.vertex_in_mesh(mesh_record, triangle_index, corner_index)
                    } else {
                        self.triangle_grids[mesh_record.first_triangle as usize + triangle_index][0] as usize
                            + index_in_grid(corner)
                    };
                sum_with_buried_points += self.irradiance_at(point_index);
                if NOT_BURIED.contains(&self.first_pass_light[point_index][3]) {
                    irradiance_sum += self.irradiance_at(point_index);
                    counted_points += 1.0
                }
            }
        }
        if counted_points > 0.0 {
            irradiance_sum / counted_points
        } else {
            sum_with_buried_points / 3.0
        }
    }

    /// A place on a cell, the `number`-th of all.
    fn bright_place_on_cell(&self, bright_cell: &BrightCell, index_in_cell: usize, density: f32) -> LampRecord {
        let cells_per_edge = self.cells_per_edge(bright_cell.instance_index, bright_cell.triangle_index);
        let cell_index = bright_cell.cell_index as usize;
        let row = (0..cells_per_edge)
            .rev()
            .find(|&row| row * (2 * cells_per_edge - row) <= cell_index)
            .unwrap();
        let index_in_row = cell_index - row * (2 * cells_per_edge - row);
        let (column, is_upper) = (index_in_row / 2, index_in_row % 2 == 1);
        // (the R2 sequence, folded into the lower or the upper half of the grid's cell)
        let (share_of_first_edge, share_of_second_edge) = (
            (0.5 + 0.754_877_7 * index_in_cell as f32).fract(),
            (0.5 + 0.569_840_3 * index_in_cell as f32).fract(),
        );
        let (share_of_first_edge, share_of_second_edge) =
            if (share_of_first_edge + share_of_second_edge > 1.0) != is_upper {
                (1.0 - share_of_first_edge, 1.0 - share_of_second_edge)
            } else {
                (share_of_first_edge, share_of_second_edge)
            };
        let triangle_corners = self.corners_in_world(bright_cell.instance_index, bright_cell.triangle_index);
        let (first_corner, first_edge, second_edge) = (
            triangle_corners[0],
            triangle_corners[1] - triangle_corners[0],
            triangle_corners[2] - triangle_corners[0],
        );
        LampRecord {
            center_and_kind: (first_corner
                + first_edge * ((column as f32 + share_of_first_edge) / cells_per_edge as f32)
                + second_edge * ((row as f32 + share_of_second_edge) / cells_per_edge as f32))
                .extend(density)
                .into(),
            side_u_and_shadow: first_edge.cross(second_edge).normalize().extend(0.0).into(),
            ..Default::default()
        }
    }

    fn print_brightest_instances(&self, light_store: &LightStore, bright_cells: &[BrightCell], total_power: f64) {
        let mut sums_of_instances: std::collections::BTreeMap<usize, (f64, f64, f64)> = Default::default();
        for bright_cell in bright_cells {
            let power_share = bright_cell.emitted_power() / total_power;
            let emitted_light = self
                .reflectance_and_emission(bright_cell.instance_index, bright_cell.triangle_index)
                .1;
            let instance_sums = sums_of_instances.entry(bright_cell.instance_index).or_default();
            instance_sums.0 += power_share;
            instance_sums.1 += bright_cell.area as f64;
            instance_sums.2 += power_share * (emitted_light / bright_cell.radiance) as f64;
        }
        let mut instances_by_power: Vec<_> = sums_of_instances.into_iter().collect();
        instances_by_power.sort_by(|left, right| right.1.0.total_cmp(&left.1.0));
        let (scene, shot_objects) = (
            &light_store.loaded_scene.scene.description,
            &light_store.shot.shot_plan.shot_objects,
        );
        let instance_lines: Vec<String> = instances_by_power
            .iter()
            .take(12)
            .map(|(instance_index, (power_share, total_area, emitted_share))| {
                let object_name = &scene.objects[shot_objects.object_of_instance[*instance_index]].name;
                format!("{object_name} {power_share:.3} {total_area:.1} {emitted_share:.3}")
            })
            .collect();
        eprintln!(
            "  bright (share of the light, m2, of it its own): {}",
            instance_lines.join(", ")
        );
    }
}

impl LightStore<'_> {
    /// Gives the light passes these bright places, or none.
    pub(super) fn use_bright_places(&self, bright_places: Option<&BrightPlaces>) {
        let lamp_count = self.loaded_scene.lamps_and_changes.lamps_that_can_shine.len();
        if let Some(bright_places) = bright_places {
            let lamp_byte_count = lamp_count * std::mem::size_of::<LampRecord>();
            let table_start = (lamp_count + BRIGHT_PLACE_CAPACITY) * std::mem::size_of::<LampRecord>();
            // The table has a word for every triangle of every object with a bright one. In a scene full of leaves (18
            // million triangles are placed) that is more than the first size holds.
            let mut source_buffer = self.light_source_buffer.borrow_mut();
            let bytes_needed = table_start + bright_places.density_table.len() * 4;
            if objc2_metal::MTLBuffer::length(&**source_buffer) < bytes_needed {
                let larger_buffer = self.loaded_scene.gpu.new_shared_buffer(bytes_needed);
                Gpu::write_buffer(&larger_buffer, Gpu::read_buffer::<u8>(&source_buffer, lamp_byte_count));
                *source_buffer = larger_buffer;
            }
            Gpu::write_buffer_at(&source_buffer, lamp_count, &bright_places.place_records);
            Gpu::write_buffer_at(&source_buffer, table_start / 4, &bright_places.density_table);
            // (the look after pass 1 belongs to the same scene state)
            if bright_places.is_from_first_pass {
                let points_choose_places =
                    self.weighs_bright_places.get() && (bright_places.emits_light || self.emission_changes.get());
                self.emitter_ray_count.set(if points_choose_places {
                    self.emitter_ray_limit
                } else {
                    0
                });
            }
        }
        self.packed_bright_places
            .set(bright_places.map_or(0, |bright_places| (lamp_count as u32) << 16 | bright_places.place_count));
    }

    /// Looks for bright places in a scene state whose pass 0 is computed; `after_first_bounce`: once more after pass 1,
    /// for the later bounces, as what a glowing thing lights is known only then. `compute_light_of_points` computes the light at
    /// a list of points. Out: the places, and the points that were needed for them alone; they are marked in
    /// `needed_passes`.
    pub(super) fn find_bright_places(
        &self,
        after_first_bounce: bool,
        scene_state: SceneStateView,
        compute_light_of_points: &mut dyn FnMut(&[u32]),
    ) -> (Option<BrightPlaces>, Vec<u32>) {
        if self.ray_halvings_of_unseen_points == 0 || self.options.has_debug_word("no-hot") {
            return (None, vec![]);
        }
        let point_count = self.shot.shot_plan.point_count;
        let slot_count = self.loaded_scene.lamps_and_changes.lamp_slot_count;
        let bright_search = BrightSearch {
            positions: self.loaded_scene.positions(),
            indices: self.loaded_scene.indices(),
            mesh_records: &self.shot.mesh_records,
            triangle_grids: &self.shot.shot_plan.triangle_grids,
            triangle_material_slots: &self.shot.triangle_material_slots,
            greatest_slot_strengths: &self.greatest_slot_strengths,
            scene_state,
            is_after_first_bounce: after_first_bounce,
            point_records: self.point_records(),
            first_pass_light: Gpu::read_buffer(&self.pass_buffers[0], point_count),
            searched_pass_light: Gpu::read_buffer(&self.pass_buffers[after_first_bounce as usize], point_count),
            sun_and_lamp_light: Gpu::read_buffer(&self.sun_and_lamp_buffer, point_count),
            direct_slot_light: Gpu::read_buffer(&self.direct_slot_buffer, point_count * (slot_count + 1)),
        };
        let Some((mean_radiance, mut bright_triangles)) = bright_search.find_bright_triangles(self) else {
            return (None, vec![]);
        };
        bright_search.keep_brightest_that_fit(&mut bright_triangles);
        let new_points = bright_search.mark_points_as_needed(&bright_triangles, &mut self.needed_passes.borrow_mut());
        compute_light_of_points(&new_points);
        let (bright_cells, mut density_table) = bright_search.measure_bright_cells(&bright_triangles);
        let total_power: f64 = bright_cells.iter().map(|bright_cell| bright_cell.emitted_power()).sum();
        if total_power <= 0.0 {
            return (None, new_points);
        }
        let power_of_emitters: f64 = bright_cells
            .iter()
            .filter(|bright_cell| {
                bright_search
                    .reflectance_and_emission(bright_cell.instance_index, bright_cell.triangle_index)
                    .1
                    > 0.0
            })
            .map(|bright_cell| bright_cell.emitted_power())
            .sum();
        let emits_light = !after_first_bounce && power_of_emitters > 0.1 * total_power;
        let place_count = self.bright_place_count(after_first_bounce, emits_light);
        eprintln!(
            "cache: small bright surfaces: {} triangles, {} cells, light {:.3} m2 of the middle: {place_count} places on \
             them get rays",
            bright_triangles.len(),
            bright_cells.len(),
            total_power / mean_radiance as f64
        );
        if self.options.prints_timing {
            bright_search.print_brightest_instances(self, &bright_cells, total_power);
        }
        let place_density_on =
            |bright_cell: &BrightCell| (place_count as f64 * bright_cell.radiance as f64 / total_power) as f32;
        for bright_cell in &bright_cells {
            let first_cell =
                density_table[density_table[bright_cell.instance_index] as usize + bright_cell.triangle_index];
            density_table[(first_cell + bright_cell.cell_index) as usize] = place_density_on(bright_cell).to_bits();
        }
        let mut power_so_far = 0f64;
        let power_up_to_cell: Vec<f64> = bright_cells
            .iter()
            .map(|bright_cell| {
                power_so_far += bright_cell.emitted_power();
                power_so_far
            })
            .collect();
        let place_records = (0..place_count)
            .map(|place_index| {
                let power_before_place = (place_index as f64 + 0.5) / place_count as f64 * total_power;
                let cell_index = power_up_to_cell
                    .partition_point(|&power_at_cell_end| power_at_cell_end < power_before_place)
                    .min(bright_cells.len() - 1);
                bright_search.bright_place_on_cell(
                    &bright_cells[cell_index],
                    place_index,
                    place_density_on(&bright_cells[cell_index]),
                )
            })
            .collect();
        // Where a glow changes, a thing that gives a fiftieth of this light at most may move without all light being
        // computed anew: a fan in the shine of a pipe.
        let mut power_share_of_instance = vec![0f64; scene_state.instance_records.len()];
        for bright_cell in &bright_cells {
            power_share_of_instance[bright_cell.instance_index] += bright_cell.emitted_power() / total_power;
        }
        let every_share_is_important = !self.emission_changes.get() || !self.weighs_bright_places.get();
        let is_important = (0..scene_state.instance_records.len())
            .map(|instance_index| {
                density_table[instance_index] != u32::MAX
                    && (every_share_is_important || power_share_of_instance[instance_index] > 0.02)
            })
            .collect();
        let new_bright_places = BrightPlaces {
            place_records,
            density_table,
            is_important_instance: is_important,
            place_count: place_count as u32,
            emits_light,
            is_from_first_pass: !after_first_bounce,
        };
        (Some(new_bright_places), new_points)
    }

    /// Where each point chooses its rays among the places, there are more to choose from.
    fn bright_place_count(&self, after_first_bounce: bool, emits_light: bool) -> usize {
        let points_choose_places = self.emitter_ray_limit > 0
            && if after_first_bounce {
                self.emitter_ray_count.get() > 0
            } else {
                self.weighs_bright_places.get() && (emits_light || self.emission_changes.get())
            };
        let default_count = if points_choose_places {
            BRIGHT_PLACE_CAPACITY
        } else if self.options.bright_place_count > 0 {
            self.options.bright_place_count
        } else {
            MOST_USED_BRIGHT_PLACES
        };
        (number_from_environment("REEVEE_HOT_N", default_count as f32) as usize).clamp(1, BRIGHT_PLACE_CAPACITY)
    }
}
