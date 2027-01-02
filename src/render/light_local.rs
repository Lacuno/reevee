//! A local update: of the points that a change reaches, those are computed whose light really changes. Of the points
//! whose rays merely meet the change only every fourth is computed at first, and its neighbours follow where it changed
//! (a lamp that one ray in 128 sees far away changes nothing). Pass after pass one sample of every group is computed
//! whatever the test of the rays says; where it changed, its group and the groups beside it follow.
use super::*;

/// What is known of a point while the update runs (bits of `LocalUpdate::update_state_bits_of_point`).
const POINT_IS_SAVED: u8 = STATE_SAVED;
/// it is in a list whose bounce passes run
const POINT_BOUNCES: u8 = STATE_LISTED;
/// its rays meet the change, but whether its light changes enough to see is not known yet
const POINT_IS_UNSURE: u8 = 4;
/// a group's sample, which goes without its block of copies until its light changes
const SAMPLE_WITHOUT_COPIES: u8 = STATE_SAMPLE;

const POINT_IS_COMPUTED: u8 = POINT_IS_SAVED | POINT_BOUNCES;
const POINT_WAITS_FOR_NEIGHBOUR: u8 = POINT_IS_SAVED | POINT_IS_UNSURE;
/// computed first: it decides for the unsure points beside it
const POINT_DECIDES_FOR_NEIGHBOURS: u8 = POINT_IS_SAVED | POINT_BOUNCES | POINT_IS_UNSURE;

/// An unsure point is decided by the changes within its run of 16 points and the runs beside it.
const POINTS_PER_RUN: usize = 16;

pub(super) struct LocalUpdate<'a> {
    pub(super) light_store: &'a LightStore<'a>,
    pub(super) saved_points: &'a mut Vec<SavedPoints>,
    pub(super) sample_groups: &'a [SampleGroup],
    pub(super) base_sample_light: &'a SampleLight,
    pub(super) slot_strengths: &'a [[f32; 4]; LAMP_SLOT_LIMIT],
    pub(super) visible_light_floor: f32,
    pub(super) visible_light_share: f32,
    pub(super) point_records: &'a [[u32; 4]],
    pub(super) needed_passes: &'a [u8],
    /// every other point stays out of all that follows
    pub(super) needed_points: Vec<u32>,
    pub(super) update_state_bits_of_point: Vec<u8>,
    /// per pass: how many points followed when their neighbours changed
    pub(super) followers_by_pass: Vec<usize>,
    pub(super) gpu_ms: f64,
}

/// A list of points on the GPU whose bounce passes run.
struct PointList {
    point_buffer: GpuBuffer,
    point_count: usize,
}

impl LocalUpdate<'_> {
    pub(super) fn compute_reached_points(&mut self, change_reach_bits: &[u8], step_run: &mut StepRun) {
        self.set_update_states(change_reach_bits);
        let points_with_bounces = self.points_with_bounces();
        let first_pass_points = self.points_of_first_pass(change_reach_bits);
        let update_state_bits = &self.update_state_bits_of_point;
        let points_to_save = self.needed_points_where(&|point_index| update_state_bits[point_index] != 0);
        let saved_points = SavedPoints::save_points(self.light_store, &points_to_save);
        if !first_pass_points.is_empty() {
            step_run.compute_point_list(&first_pass_points, 0..1);
        }
        step_run.compute_point_list(&points_with_bounces, 1..2);
        self.gpu_ms += crate::profiler::wait_for_sent_ms();
        let changed_runs = self.find_changed_runs(&points_to_save, &saved_points);
        self.saved_points.push(saved_points);
        let is_near_change = |point_index: usize| {
            let run_index = point_index / POINTS_PER_RUN;
            changed_runs[run_index] || changed_runs[run_index + 1] || (run_index >= 1 && changed_runs[run_index - 1])
        };
        self.followers_by_pass[0] = self.compute_followers_in_first_bounce(&is_near_change, step_run);
        self.decide_unsure_points(&is_near_change);
        let points_with_bounces = self.points_with_bounces();
        let mut point_lists = vec![self.new_point_list(&points_with_bounces)];
        for pass_index in 1..self.light_store.pass_count {
            if pass_index > 1 {
                for point_list in &point_lists {
                    step_run.compute_points(
                        &point_list.point_buffer,
                        point_list.point_count,
                        pass_index..pass_index + 1,
                    );
                }
            }
            if let Some(point_list) = self.compute_followers_of_changed_groups(pass_index, step_run) {
                point_lists.push(point_list);
            }
        }
    }

    /// The needed points for which something holds, in order.
    fn needed_points_where(&self, condition: &(dyn Fn(usize) -> bool + Sync)) -> Vec<u32> {
        let needed_points = &self.needed_points;
        indices_where(needed_points.len(), &|needed_index| {
            condition(needed_points[needed_index] as usize)
        })
        .into_iter()
        .map(|needed_index| needed_points[needed_index as usize])
        .collect()
    }

    /// Adds the blocks of copies of a list's points to it; points that were not saved yet go to `unsaved_points`.
    fn with_blocks_of_copies(&mut self, point_indices: Vec<u32>, unsaved_points: &mut Vec<u32>) -> Vec<u32> {
        if self.treats_all_points_alike() {
            point_indices
        } else {
            add_whole_blocks(
                point_indices,
                self.point_records,
                self.needed_passes,
                &mut self.update_state_bits_of_point,
                unsaved_points,
            )
        }
    }

    fn points_with_bounces(&mut self) -> Vec<u32> {
        let update_state_bits = &self.update_state_bits_of_point;
        let point_indices =
            self.needed_points_where(&|point_index| update_state_bits[point_index] & POINT_BOUNCES != 0);
        self.with_blocks_of_copies(point_indices, &mut Vec::new())
    }

    /// (then there are no blocks of copies either)
    fn treats_all_points_alike(&self) -> bool {
        self.light_store.ray_halvings_of_unseen_points == 0
    }

    fn is_seen(&self, point_index: usize) -> bool {
        self.point_records[point_index][0] & POINT_IS_SEEN != 0
    }

    fn new_point_list(&self, point_indices: &[u32]) -> PointList {
        PointList {
            point_buffer: self.light_store.loaded_scene.gpu.new_buffer_with(point_indices),
            point_count: point_indices.len(),
        }
    }

    fn set_update_states(&mut self, change_reach_bits: &[u8]) {
        for needed_index in 0..self.needed_points.len() {
            let point_index = self.needed_points[needed_index] as usize;
            let bits_of_point = change_reach_bits[point_index];
            self.update_state_bits_of_point[point_index] = if bits_of_point & CHANGE_MEETS_OWN_SURFACE != 0 {
                POINT_IS_COMPUTED
            } else if bits_of_point & (CHANGE_MEETS_SKY_LIGHT | CHANGE_MEETS_BOUNCES) != 0 {
                // (every one that no camera sees: they have few rays, and others copy them)
                if point_index % 4 == 0 || (!self.treats_all_points_alike() && !self.is_seen(point_index)) {
                    POINT_DECIDES_FOR_NEIGHBOURS
                } else {
                    POINT_WAITS_FOR_NEIGHBOUR
                }
            } else if bits_of_point != 0 {
                POINT_IS_SAVED
            } else {
                0
            };
        }
        // Every run of 16 with such seen points has one that decides. If only a point whose number divides by four
        // does, that is often an unseen one (not tested for bounces), and the seen ones keep the base frame's light.
        if !self.treats_all_points_alike() {
            for run_of_points in self
                .needed_points
                .chunk_by(|left, right| *left as usize / POINTS_PER_RUN == *right as usize / POINTS_PER_RUN)
            {
                let first_point_with_state = |update_state: u8| {
                    run_of_points
                        .iter()
                        .find(|&&point_index| self.update_state_bits_of_point[point_index as usize] == update_state)
                };
                if first_point_with_state(POINT_DECIDES_FOR_NEIGHBOURS).is_none() {
                    if let Some(&point_index) = first_point_with_state(POINT_WAITS_FOR_NEIGHBOUR) {
                        self.update_state_bits_of_point[point_index as usize] = POINT_DECIDES_FOR_NEIGHBOURS;
                    }
                }
            }
        }
        // The samples of the groups. What no camera sees is sampled in every fourth group.
        for (group_index, sample_group) in self.sample_groups.iter().enumerate() {
            let sample_point = sample_group.sample_point as usize;
            let is_sampled = self.treats_all_points_alike() || group_index % 4 == 0 || self.is_seen(sample_point);
            if self.needed_passes[sample_point] != 0
                && is_sampled
                && self.update_state_bits_of_point[sample_point] & POINT_BOUNCES == 0
            {
                let goes_alone = !self.treats_all_points_alike()
                    && self.update_state_bits_of_point[sample_point] & POINT_IS_UNSURE == 0;
                self.update_state_bits_of_point[sample_point] |= if goes_alone {
                    POINT_IS_COMPUTED | SAMPLE_WITHOUT_COPIES
                } else {
                    POINT_IS_COMPUTED
                };
            }
        }
    }

    /// The points whose sky, sun or lamps change, with their blocks.
    fn points_of_first_pass(&mut self, change_reach_bits: &[u8]) -> Vec<u32> {
        let point_indices = self.needed_points_where(&|point_index| {
            change_reach_bits[point_index] & (CHANGE_MEETS_SKY_LIGHT | CHANGE_MEETS_DIRECT_LIGHT) != 0
        });
        if self.treats_all_points_alike() {
            return point_indices;
        }
        let mut is_listed = vec![false; self.update_state_bits_of_point.len()];
        for &point_index in &point_indices {
            for_each_in_block(point_index, self.point_records, |point_in_block| {
                if self.needed_passes[point_in_block] != 0 {
                    is_listed[point_in_block] = true;
                    self.update_state_bits_of_point[point_in_block] |= POINT_IS_SAVED;
                }
            });
        }
        self.needed_points_where(&|point_index| is_listed[point_index])
    }

    /// Where the points that decide changed visibly, or a point became buried or free (then its triangle shows another
    /// light). Out: per run of points.
    fn find_changed_runs(&self, saved_points: &[u32], saved_light: &SavedPoints) -> Vec<bool> {
        let light_store = self.light_store;
        let point_count = self.update_state_bits_of_point.len();
        let lamp_slot_count = light_store.loaded_scene.lamps_and_changes.lamp_slot_count;
        let mut changed_runs = vec![false; point_count / POINTS_PER_RUN + 2];
        let first_pass_before: &[[u16; 4]] = Gpu::read_buffer(&saved_light.saved_values[0], saved_light.point_count);
        let first_pass_now: &[[u16; 4]] = Gpu::read_buffer(&light_store.pass_buffers[0], point_count);
        for (&point_index, value_before) in saved_points.iter().zip(first_pass_before) {
            if value_before[3] != first_pass_now[point_index as usize][3] {
                changed_runs[point_index as usize / POINTS_PER_RUN] = true;
            }
        }
        let first_bounce_before: &[[u16; 4]] = Gpu::read_buffer(&saved_light.saved_values[1], saved_light.point_count);
        let first_bounce: &[[u16; 4]] = Gpu::read_buffer(&light_store.pass_buffers[1], point_count);
        let slot_values_before: &[[u16; 4]] = Gpu::read_buffer(
            &saved_light.saved_values[light_store.pass_count + 1],
            saved_light.point_count * lamp_slot_count,
        );
        let slot_values: &[[u16; 4]] = Gpu::read_buffer(
            &light_store.bounced_slot_buffer,
            point_count * light_store.saved_slot_count,
        );
        for (saved_index, &point_index) in saved_points.iter().enumerate() {
            let point_index = point_index as usize;
            if self.update_state_bits_of_point[point_index] != POINT_DECIDES_FOR_NEIGHBOURS {
                continue;
            }
            let value_before = self.light_with_slots(&first_bounce_before[saved_index], lamp_slot_count, |lamp_slot| {
                slot_values_before[lamp_slot * saved_light.point_count + saved_index]
            });
            let value_now = self.light_with_slots(&first_bounce[point_index], lamp_slot_count, |lamp_slot| {
                slot_values[lamp_slot * point_count + point_index]
            });
            changed_runs[point_index / POINTS_PER_RUN] |= self.differs_visibly(point_index, &value_before, &value_now);
        }
        changed_runs
    }

    /// A point's light with that of its lamp slots at this frame's strengths.
    fn light_with_slots(
        &self,
        light_value: &[u16; 4],
        lamp_slot_count: usize,
        light_of_slot: impl Fn(usize) -> [u16; 4],
    ) -> [f32; 3] {
        let mut color_sum = color_from_halves(light_value);
        for lamp_slot in 0..lamp_slot_count {
            let color = color_from_halves(&light_of_slot(lamp_slot));
            for channel in 0..3 {
                color_sum[channel] += self.slot_strengths[lamp_slot][channel] * color[channel];
            }
        }
        color_sum
    }

    /// Whether a point's light changed visibly. What no camera sees counts as changed at four times the difference.
    fn differs_visibly(&self, point_index: usize, color_before: &[f32; 3], color_now: &[f32; 3]) -> bool {
        let tolerance = if !self.treats_all_points_alike() && !self.is_seen(point_index) {
            4.0
        } else {
            1.0
        };
        (0..3).any(|channel| {
            let (color_before, color_now) = (color_before[channel], color_now[channel]);
            (color_before - color_now).abs()
                > tolerance * (self.visible_light_share * color_before.min(color_now) + self.visible_light_floor)
        })
    }

    /// Computes the first bounce of the unsure points beside a change. Out: how many they are.
    fn compute_followers_in_first_bounce(
        &mut self,
        is_near_change: &(dyn Fn(usize) -> bool + Sync),
        step_run: &mut StepRun,
    ) -> usize {
        let update_state_bits = &self.update_state_bits_of_point;
        let following_points = self.needed_points_where(&|point_index| {
            update_state_bits[point_index] == POINT_WAITS_FOR_NEIGHBOUR && is_near_change(point_index)
        });
        let mut unsaved_points = Vec::new();
        let following_points = self.with_blocks_of_copies(following_points, &mut unsaved_points);
        if !unsaved_points.is_empty() {
            // (their first pass is the base frame's: no ray test reached them)
            self.saved_points
                .push(SavedPoints::save_points(self.light_store, &unsaved_points));
        }
        if !following_points.is_empty() {
            self.light_store
                .thread_share_repeats
                .set(if self.treats_all_points_alike() { 1 } else { 2 });
            step_run.compute_point_list(&following_points, 1..2);
            self.light_store.thread_share_repeats.set(1);
        }
        for &point_index in &following_points {
            self.update_state_bits_of_point[point_index as usize] = POINT_IS_COMPUTED;
        }
        following_points.len()
    }

    /// From here on a point is computed or not; the samples always are.
    fn decide_unsure_points(&mut self, is_near_change: &dyn Fn(usize) -> bool) {
        let sample_points = self
            .sample_groups
            .iter()
            .map(|sample_group| sample_group.sample_point as usize);
        let deciding_samples: Vec<usize> = sample_points
            .filter(|&sample_point| self.update_state_bits_of_point[sample_point] == POINT_DECIDES_FOR_NEIGHBOURS)
            .collect();
        for &point_index in &self.needed_points {
            let point_index = point_index as usize;
            let update_state = self.update_state_bits_of_point[point_index];
            if update_state & POINT_IS_UNSURE != 0 {
                self.update_state_bits_of_point[point_index] =
                    if update_state == POINT_DECIDES_FOR_NEIGHBOURS && is_near_change(point_index) {
                        POINT_IS_COMPUTED
                    } else {
                        POINT_IS_SAVED
                    };
            }
        }
        for sample_point in deciding_samples {
            self.update_state_bits_of_point[sample_point] = POINT_IS_COMPUTED;
        }
    }

    /// Where the samples' light changed in a pass, their groups and the groups beside them are computed up to this
    /// pass. Out: the points that came in.
    fn compute_followers_of_changed_groups(&mut self, pass_index: usize, step_run: &mut StepRun) -> Option<PointList> {
        let has_changed = self.find_changed_groups(pass_index);
        // the blocks of the samples that went alone so far
        let mut following_points: Vec<u32> = Vec::new();
        for (sample_group, _) in self
            .sample_groups
            .iter()
            .zip(&has_changed)
            .filter(|(_, has_group_changed)| **has_group_changed)
        {
            let update_state = &mut self.update_state_bits_of_point[sample_group.sample_point as usize];
            if *update_state & SAMPLE_WITHOUT_COPIES != 0 {
                *update_state &= !SAMPLE_WITHOUT_COPIES;
                following_points.push(sample_group.sample_point);
            }
        }
        let sample_count = following_points.len();
        let mut unsaved_points = Vec::new();
        for (group_index, sample_group) in self.sample_groups.iter().enumerate() {
            let groups_beside = group_index.saturating_sub(1)..(group_index + 2).min(has_changed.len());
            if !has_changed[groups_beside].contains(&true) {
                continue;
            }
            for point_index in sample_group.first_point..sample_group.first_point + sample_group.point_count {
                let update_state = &mut self.update_state_bits_of_point[point_index as usize];
                if *update_state & POINT_BOUNCES == 0 && self.needed_passes[point_index as usize] != 0 {
                    if *update_state == 0 {
                        unsaved_points.push(point_index);
                    }
                    following_points.push(point_index);
                    *update_state = POINT_IS_COMPUTED;
                }
            }
        }
        // (the samples themselves have run)
        let following_points = self
            .with_blocks_of_copies(following_points, &mut unsaved_points)
            .split_off(sample_count);
        self.followers_by_pass[pass_index] = following_points.len();
        if !unsaved_points.is_empty() {
            self.saved_points
                .push(SavedPoints::save_points(self.light_store, &unsaved_points));
        }
        if following_points.is_empty() {
            return None;
        }
        let point_list = self.new_point_list(&following_points);
        step_run.compute_points(&point_list.point_buffer, point_list.point_count, 1..pass_index + 1);
        Some(point_list)
    }

    fn find_changed_groups(&self, pass_index: usize) -> Vec<bool> {
        let light_store = self.light_store;
        let point_count = self.update_state_bits_of_point.len();
        let pass_light: &[[u16; 4]] = Gpu::read_buffer(&light_store.pass_buffers[pass_index], point_count);
        let slot_values: &[[u16; 4]] = Gpu::read_buffer(
            &light_store.bounced_slot_buffer,
            point_count * light_store.saved_slot_count,
        );
        let lamp_slot_count = if light_store
            .loaded_scene
            .lamps_and_changes
            .lamp_group_brightest_track
            .is_some()
        {
            pass_index // (the group's: the passes up to this one)
        } else if pass_index + 1 == light_store.pass_count {
            light_store.loaded_scene.lamps_and_changes.lamp_slot_count
        } else {
            0
        };
        self.sample_groups
            .iter()
            .enumerate()
            .map(|(group_index, sample_group)| {
                let sample_point = sample_group.sample_point as usize;
                let base_light = self.base_sample_light;
                let value_before = self.light_with_slots(
                    &base_light.values_by_pass[pass_index][group_index],
                    lamp_slot_count,
                    |lamp_slot| base_light.values_by_slot[lamp_slot][group_index],
                );
                let pass_light = self.light_with_slots(&pass_light[sample_point], lamp_slot_count, |lamp_slot| {
                    slot_values[lamp_slot * point_count + sample_point]
                });
                self.update_state_bits_of_point[sample_point] & POINT_BOUNCES != 0
                    && self.differs_visibly(sample_point, &value_before, &pass_light)
            })
            .collect()
    }
}
