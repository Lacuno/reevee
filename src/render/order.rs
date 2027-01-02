//! In which order the pictures are made. With --tween only some are rendered in full; each other one takes its pixels
//! from one picture before it and one after it, which are made first.
use super::*;
use std::collections::HashMap;

pub(super) struct PictureOrder {
    /// frame numbers in the order in which they are made
    pub(super) frame_numbers: Vec<i32>,
    /// the same in the order of the film
    pub(super) frame_numbers_in_film_order: Vec<i32>,
    /// frame -> the two it is made from
    pub(super) source_frames_of: HashMap<i32, (i32, i32)>,
    /// frame -> the first and the last of its group
    pub(super) group_ends_of: HashMap<i32, (i32, i32)>,
    /// frame -> its place in `frames`
    pub(super) order_index_of: HashMap<i32, usize>,
    /// frame -> the turn of the last picture that takes something from it
    pub(super) last_use_as_source: HashMap<i32, usize>,
    /// light keyframe -> the turn of the last picture that is mixed from it
    pub(super) last_use_of_light_keyframe: HashMap<usize, usize>,
    /// Somebody fetches the pictures in the order of the film (--ahead), but they are made in another: finished ones
    /// wait for their turn, and what is written counts
    pub(super) writes_in_film_order: bool,
    /// why every picture of this run is rendered in full although --tween was given
    pub(super) why_no_tween: Option<String>,
}

impl PictureOrder {
    /// `frame_numbers`: in the order of the film. `switches_allow_tween`: the switches leave on what --tween needs.
    pub(super) fn new(
        options: &Options,
        loaded_scene: &LoadedScene,
        light_plan: &LightPlan,
        frame_numbers: Vec<i32>,
        switches_allow_tween: bool,
    ) -> PictureOrder {
        let why_no_tween = if options.tween_group < 2 || frame_numbers.len() < 3 {
            None
        } else if loaded_scene.sample_count != 16 {
            Some(format!(
                "it needs 16 samples a pixel, this run has {}",
                loaded_scene.sample_count
            ))
        } else if !switches_allow_tween {
            Some("one of the switches given turns off what it needs".to_string())
        } else {
            None
        };
        if let Some(reason) = &why_no_tween {
            eprintln!(
                "--tween {} brings nothing here, every frame is drawn in full: {reason}",
                options.tween_group
            )
        }
        let is_in_film = |frame_number: &i32| {
            loaded_scene
                .scene
                .tracks
                .iter()
                .any(|track| track.frame_number == *frame_number)
        };
        let mut picture_order = PictureOrder {
            frame_numbers_in_film_order: frame_numbers.iter().copied().filter(is_in_film).collect(),
            frame_numbers,
            source_frames_of: Default::default(),
            group_ends_of: Default::default(),
            order_index_of: Default::default(),
            last_use_as_source: Default::default(),
            last_use_of_light_keyframe: Default::default(),
            writes_in_film_order: options.tween_group > 1 && options.unfetched_picture_limit != usize::MAX,
            why_no_tween,
        };
        let makes_tween_frames =
            options.tween_group > 1 && picture_order.frame_numbers.len() > 2 && picture_order.why_no_tween.is_none();
        if makes_tween_frames {
            picture_order.arrange_in_groups(options.tween_group, light_plan);
        }
        picture_order.note_order_and_last_uses(light_plan);
        if makes_tween_frames && picture_order.source_frames_of.len() * 2 < picture_order.frame_numbers.len() {
            eprintln!(
                "--tween: only {} of {} frames can be taken from others: the light has to be computed anew at the \
                 rest (the sun or a lamp moves or is switched, or --cache-every is small)",
                picture_order.source_frames_of.len(),
                picture_order.frame_numbers.len()
            );
        }
        picture_order
    }

    /// Each group: its last frame, then the middle one from the two ends, then the middles of the halves, and so on. A
    /// group ends where the light is a light keyframe, so that no light keyframe is computed twice.
    fn arrange_in_groups(&mut self, group_size: usize, light_plan: &LightPlan) {
        let film_frames = std::mem::take(&mut self.frame_numbers);
        // for tests: row by row. The default, the first half as a whole and then the second, gives every picture the
        // same neighbours, but at most 6 pictures of a group of 16 are held instead of 17
        let goes_row_by_row = std::env::var("REEVEE_TW_ROWS").is_ok_and(|setting| setting == "1");
        self.frame_numbers.push(film_frames[0]);
        let mut first_index = 0;
        while first_index < film_frames.len() - 1 {
            let last_index = last_index_with_two_lights(
                &film_frames,
                first_index,
                (first_index + group_size).min(film_frames.len() - 1),
                light_plan,
            );
            let is_light_keyframe = |frame_index: &usize| {
                let keyframe_pair = light_plan.light_keyframes_of_frame.get(&film_frames[*frame_index]);
                keyframe_pair.is_some_and(|keyframe_pair| keyframe_pair.earlier_track == keyframe_pair.later_track)
            };
            let last_index = (first_index + 1..=last_index)
                .rev()
                .find(is_light_keyframe)
                .unwrap_or(last_index);
            self.frame_numbers.push(film_frames[last_index]);
            let mut open_gaps = std::collections::VecDeque::from([(first_index, last_index)]);
            while let Some((start_index, end_index)) = if goes_row_by_row {
                open_gaps.pop_front()
            } else {
                open_gaps.pop_back()
            } {
                if end_index - start_index > 1 {
                    let middle_index = (start_index + end_index) / 2;
                    self.source_frames_of.insert(
                        film_frames[middle_index],
                        (film_frames[start_index], film_frames[end_index]),
                    );
                    self.group_ends_of.insert(
                        film_frames[middle_index],
                        (film_frames[first_index], film_frames[last_index]),
                    );
                    self.frame_numbers.push(film_frames[middle_index]);
                    let (gap_before, gap_after) = ((start_index, middle_index), (middle_index, end_index));
                    open_gaps.extend(if goes_row_by_row {
                        [gap_before, gap_after]
                    } else {
                        [gap_after, gap_before]
                    });
                }
            }
            first_index = last_index;
        }
    }

    fn note_order_and_last_uses(&mut self, light_plan: &LightPlan) {
        for (order_index, &frame_number) in self.frame_numbers.iter().enumerate() {
            self.order_index_of.insert(frame_number, order_index);
            if let Some(keyframe_pair) = light_plan
                .light_keyframes_of_frame
                .get(&frame_number)
                .filter(|keyframe_pair| keyframe_pair.earlier_track != keyframe_pair.later_track)
            {
                self.last_use_of_light_keyframe
                    .insert(keyframe_pair.earlier_track, order_index);
                self.last_use_of_light_keyframe
                    .insert(keyframe_pair.later_track, order_index);
            }
        }
        for (frame_number, &(frame_before, frame_after)) in &self.source_frames_of {
            let (first_frame, last_frame) = self.group_ends_of[frame_number];
            for source_frame in [frame_before, frame_after, first_frame, last_frame] {
                let last_use = self.last_use_as_source.entry(source_frame).or_default();
                *last_use = (*last_use).max(self.order_index_of[frame_number]);
            }
        }
    }

    /// The frames of the groups that a frame belongs to (an end belongs to two).
    pub(super) fn frames_of_same_groups(&self, frame_number: i32) -> Vec<i32> {
        let groups_of_frame = || {
            let all_group_ends = self.group_ends_of.values().copied();
            all_group_ends
                .filter(|&(first_frame, last_frame)| first_frame <= frame_number && frame_number <= last_frame)
        };
        let first_frame = groups_of_frame()
            .map(|(first_frame, _)| first_frame)
            .min()
            .unwrap_or(frame_number);
        let last_frame = groups_of_frame()
            .map(|(_, last_frame)| last_frame)
            .max()
            .unwrap_or(frame_number);
        let all_frames = self.frame_numbers.iter().copied();
        all_frames
            .filter(|frame_number| (first_frame..=last_frame).contains(frame_number))
            .collect()
    }
}

/// How far a group may go: its last frame's light is computed first and stays loaded, the one before it is held. Two
/// lights at most, and no frame between that has the earlier one alone, or lights would be computed again and again as
/// the frames go back and forth.
fn last_index_with_two_lights(
    film_frames: &[i32],
    first_index: usize,
    last_index: usize,
    light_plan: &LightPlan,
) -> usize {
    let light_pair_of = |film_index: usize| {
        light_plan
            .light_keyframes_of_frame
            .get(&film_frames[film_index])
            .map_or((0, 0), |keyframe_pair| {
                (
                    light_plan.light_change_count_at_track[&keyframe_pair.earlier_track],
                    light_plan.light_change_count_at_track[&keyframe_pair.later_track],
                )
            })
    };
    let mut furthest_index = first_index + 1;
    for candidate_index in first_index + 2..=last_index {
        let last_light = light_pair_of(candidate_index).1;
        let other_earlier_lights: std::collections::BTreeSet<usize> = (first_index + 1..=candidate_index)
            .map(|film_index| light_pair_of(film_index).0)
            .filter(|&light_change_count| light_change_count != last_light)
            .collect();
        if other_earlier_lights.len() > 1
            || (first_index + 1..candidate_index).any(|film_index| light_pair_of(film_index).1 != last_light)
        {
            break;
        }
        furthest_index = candidate_index;
    }
    furthest_index
}
