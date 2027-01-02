//! A scene state: how everything stands and looks in one frame.
use super::*;

pub(super) struct SceneState {
    /// entry of `scene.tracks`
    pub(super) track_index: usize,
    pub(super) object_states: Vec<ObjectState>,
    pub(super) materials_and_lights: MaterialsAndLights,
    pub(super) instances: Instances,
}

impl ShotScene<'_> {
    pub(super) fn scene_state_at(&self, track_index: usize) -> Result<SceneState, String> {
        let object_states = self
            .timeline
            .object_states_at(&self.loaded_scene.scene.tracks[track_index]);
        let materials_and_lights = self
            .timeline
            .materials_and_lights_at(&self.loaded_scene.scene.tracks[track_index])?;
        let instances = self.instances_at(&object_states, &materials_and_lights);
        Ok(SceneState {
            track_index,
            object_states,
            materials_and_lights,
            instances,
        })
    }

    pub(super) fn put_on_gpu(&self, scene_state: SceneStateView) -> SceneStateOnGpu {
        SceneStateOnGpu {
            top_structure: self.top_structure(scene_state.placed_structure_of_instance),
            instance_buffer: self.loaded_scene.gpu.new_buffer_with(scene_state.instance_records),
            material_index_buffer: self.loaded_scene.gpu.new_buffer_with(scene_state.material_indices),
        }
    }

    pub(super) fn base_frame_view(&self) -> SceneStateView<'_> {
        SceneStateView {
            instance_records: &self.base_frame_instances.instance_records,
            placed_structure_of_instance: &self.base_frame_instances.placed_structure_of_instance,
            object_states: &self.shot_plan.shot_objects.base_frame_object_states,
            material_indices: &self.base_frame_instances.material_indices,
            materials_and_lights: &self.base_frame_materials_and_lights,
        }
    }
}

impl SceneState {
    pub(super) fn view(&self) -> SceneStateView<'_> {
        SceneStateView {
            instance_records: &self.instances.instance_records,
            placed_structure_of_instance: &self.instances.placed_structure_of_instance,
            object_states: &self.object_states,
            material_indices: &self.instances.material_indices,
            materials_and_lights: &self.materials_and_lights,
        }
    }
}
