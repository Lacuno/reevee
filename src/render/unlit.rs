//! Every place that a picture shows must have been given light points of its own. Asks some 4,000 places of each
//! picture, with the picture's own camera, and says so where the light store did not know what the camera sees.
use super::*;

/// From this share of a picture's places without light points of their own on the run says so, and from so many on:
/// where nearly all lies behind glass or leaves some 85 places of a picture are asked, and one of them is no fault
/// (good runs have single ones: 3 of 263,133).
const ALARM_UNLIT_SHARE: f32 = 0.005;
const ALARM_UNLIT_COUNT: usize = 20;

#[derive(Default)]
pub(super) struct UnlitCheck {
    checked_place_count: usize,
    unlit_place_count: usize,
    worst_picture: Option<WorstPicture>,
}

struct WorstPicture {
    frame_number: i32,
    unlit_share: f32,
}

fn deserves_alarm(unlit_count: usize, checked_count: usize) -> bool {
    unlit_count >= ALARM_UNLIT_COUNT && unlit_count as f32 > ALARM_UNLIT_SHARE * checked_count as f32
}

#[test]
fn a_few_places_are_no_alarm() {
    // (a hedge: 85 asked; a picture in the open: 4,128. 5 % of it dark; single ones)
    for (unlit_count, checked_count, expects_alarm) in [
        (0, 0, false),
        (1, 85, false),
        (4, 85, false),
        (40, 85, true),
        (85, 85, true),
        (1, 4128, false),
        (19, 4128, false),
        (25, 4128, true),
        (206, 4128, true),
        (0, 4128, false),
    ] {
        assert_eq!(
            deserves_alarm(unlit_count, checked_count),
            expects_alarm,
            "{unlit_count} of {checked_count}"
        );
    }
}

impl UnlitCheck {
    pub(super) fn check_picture(&mut self, light_store: &LightStore, picture: &Picture) {
        let options = light_store.options;
        let is_switched_on = number_from_environment("REEVEE_CHECK", 1.0) > 0.0;
        if !light_store.is_in_use()
            || light_store.ray_halvings_of_unseen_points == 0
            || options.has_debug_word("no-need")
            || !is_switched_on
        {
            return;
        }
        let answers_of_places = find_points_at_places(light_store, picture);
        let needed_passes = light_store.needed_passes.borrow();
        // (the points of things that grow were computed for this picture alone and given back since)
        let own_points = &picture.shown_scene_state.picture_light.points_of_picture_alone;
        let is_computed_for_picture =
            |point_index: u32| own_points.iter().any(|points| points.contains(&(point_index as usize)));
        let (mut checked_count, mut unlit_count) = (0usize, 0usize);
        for [first_point, second_point, third_point, packed_weights] in answers_of_places {
            if first_point == u32::MAX || is_computed_for_picture(first_point) {
                continue;
            }
            checked_count += 1;
            // the three points round the place, and how much each counts in thousandths
            let weight_without_light: u32 = [first_point, second_point, third_point]
                .iter()
                .enumerate()
                .filter(|&(_, &point_index)| {
                    needed_passes
                        .get(point_index as usize)
                        .is_some_and(|&computed_passes| (computed_passes as usize) < light_store.pass_count)
                })
                .map(|(corner_index, _)| packed_weights >> (10 * corner_index) & 1023)
                .sum();
            unlit_count += (weight_without_light > 500) as usize;
        }
        self.checked_place_count += checked_count;
        self.unlit_place_count += unlit_count;
        if !deserves_alarm(unlit_count, checked_count) {
            return;
        }
        let frame_number = picture.frame_number;
        let unlit_share = unlit_count as f32 / checked_count.max(1) as f32;
        // (at once, at the first such picture: a wrong window is not to be found out after the whole shot)
        if self.worst_picture.is_none() {
            eprintln!(
                "WARNING: frame {frame_number}: {unlit_count} of the {checked_count} places looked at have no light points of their own \
                 and are too dark or wrong. The light store does not know what the camera sees there \
                (src/geometry.rs, `CameraWindow`). --cache-full computes it all, slowly."
            );
        }
        if self
            .worst_picture
            .as_ref()
            .is_none_or(|worst_picture| unlit_share > worst_picture.unlit_share)
        {
            self.worst_picture = Some(WorstPicture {
                frame_number,
                unlit_share,
            });
        }
    }

    /// For the line at the end of the run.
    pub(super) fn summary_text(&self) -> String {
        let store_is_wrong = crate::geometry::HAS_WRONG_STORE_CAMERAS.load(std::sync::atomic::Ordering::SeqCst);
        if self.checked_place_count == 0 {
            let warning = " | WARNING: without light points, perhaps: see above";
            return if store_is_wrong { warning.into() } else { String::new() };
        }
        let warning = if self.worst_picture.is_some() || store_is_wrong {
            "WARNING: "
        } else {
            ""
        };
        format!(
            " | {warning}without light points: {} of {} places looked at",
            self.unlit_place_count, self.checked_place_count
        )
    }

    pub(super) fn print_worst_picture(&self) {
        if let Some(worst_picture) = &self.worst_picture {
            eprintln!(
                "WARNING: parts of the pictures have no light points of their own, most in frame {}: {:.1} % of what \
                 it shows",
                worst_picture.frame_number,
                worst_picture.unlit_share * 100.0
            );
        }
    }
}

/// Out: for each place the numbers of the three points round it (the first `u32::MAX`: nothing is there) and how much
/// each counts.
fn find_points_at_places(light_store: &LightStore, picture: &Picture) -> Vec<[u32; 4]> {
    let (loaded_scene, shot) = (light_store.loaded_scene, light_store.shot);
    let pixel_stride = ((loaded_scene.width as f32 * loaded_scene.height as f32 / 4096.0).sqrt() as u32).max(1);
    let (columns, rows) = (
        loaded_scene.width.div_ceil(pixel_stride),
        loaded_scene.height.div_ceil(pixel_stride),
    );
    let place_count = (columns * rows) as usize;
    let place_grid = [columns, pixel_stride];
    let nearby_points = loaded_scene.gpu.new_shared_buffer(place_count * 16);
    let mut buffers = shot.buffers_for_rays(&picture.shown_scene_state.scene_state_on_gpu);
    buffers.extend([(12, &picture.camera_samples.sample_buffer), (18, &nearby_points)]);
    let kernel_arguments = gpu::KernelArguments {
        top_structure: &picture.shown_scene_state.scene_state_on_gpu.top_structure.ray_structure,
        lower_structures: &shot.ray_structures.mesh_and_still_group_structures,
        material_textures: &[],
        buffers,
        small_records: vec![
            (13, bytemuck::bytes_of(&picture.frame_record)),
            (14, bytemuck::bytes_of(&place_grid)),
        ],
        slot_textures: vec![],
    };
    let command = loaded_scene.gpu.queue.commandBuffer().unwrap();
    gpu::encode_over_grid(
        &command,
        &loaded_scene.gpu.light_kernels.find_unlit_places,
        &kernel_arguments,
        gpu::thread_grid(columns as usize, rows as usize),
        gpu::thread_grid(8, 8),
    );
    crate::profiler::run_and_wait(&command, "compute");
    Gpu::read_buffer::<[u32; 4]>(&nearby_points, place_count).to_vec()
}
