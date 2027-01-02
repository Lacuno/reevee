//! tracks.json: the camera of every frame, and what differs in it from scene.json.
use super::load::check_numbers_are_sane;
use super::*;

/// The numbers of the things that scene.json names.
pub(super) struct IndexByName {
    pub(super) meshes: HashMap<String, usize>,
    pub(super) materials: HashMap<String, usize>,
    objects: HashMap<String, usize>,
}

impl IndexByName {
    pub(super) fn new(description: &SceneDescription) -> IndexByName {
        fn index_names<'a>(names: impl Iterator<Item = &'a String>) -> HashMap<String, usize> {
            names.enumerate().map(|(index, name)| (name.clone(), index)).collect()
        }
        IndexByName {
            meshes: index_names(description.meshes.iter().map(|mesh| &mesh.name)),
            materials: index_names(description.materials.iter().map(|material| &material.name)),
            objects: index_names(description.objects.iter().map(|object| &object.name)),
        }
    }
}

pub(super) fn read_tracks(
    scene_folder: &Path,
    index_by_name: &IndexByName,
    warnings: &mut Vec<String>,
) -> Result<Vec<FrameTrack>, String> {
    let tracks_text = std::fs::read_to_string(scene_folder.join("tracks.json"));
    let tracks_json: Value = tracks_text
        .map_err(|error| error.to_string())
        .and_then(|tracks_text| serde_json::from_str(&tracks_text).map_err(|error| error.to_string()))
        .map_err(|error| format!("tracks.json: {error}"))?;
    check_numbers_are_sane(&tracks_json, "tracks.json")?;
    let mut tracks = Vec::new();
    for (list_key, frame_json) in entries_of(find_frame_list(&tracks_json)) {
        let written_frame_number = frame_json["frame"].as_i64().map(|frame_number| frame_number as i32);
        let frame_number = written_frame_number
            .or(list_key.and_then(|list_key| list_key.parse().ok()))
            .unwrap_or(0);
        match read_frame_track(frame_json, frame_number, index_by_name, warnings) {
            Some(track) => tracks.push(track),
            None => warnings.push(format!("tracks: frame {frame_number} has no camera")),
        }
    }
    tracks.sort_by_key(|track| track.frame_number);
    Ok(tracks)
}

/// The frames stand under "per_frame", under "frames" (a list, or by number: {"208": {...}}), or are the whole file.
fn find_frame_list(json: &Value) -> &Value {
    let holds_frames = |frames: &&Value| match frames {
        Value::Array(entries) => entries.first().is_some_and(Value::is_object),
        frame_map => frame_map.is_object(),
    };
    json.get("per_frame")
        .or(json.get("frames").filter(holds_frames))
        .unwrap_or(json)
}

/// A list, or a dictionary with its keys.
fn entries_of(json: &Value) -> Vec<(Option<&String>, &Value)> {
    match json {
        Value::Array(entries) => entries.iter().map(|entry| (None, entry)).collect(),
        Value::Object(fields) => fields.iter().map(|(list_key, entry)| (Some(list_key), entry)).collect(),
        _ => vec![],
    }
}

fn read_frame_track(
    frame_json: &Value,
    frame_number: i32,
    index_by_name: &IndexByName,
    warnings: &mut Vec<String>,
) -> Option<FrameTrack> {
    let camera = frame_json.get("camera").and_then(read_camera)?;
    let first_camera_named = |camera_names: &[&str]| {
        camera_names
            .iter()
            .find_map(|name| camera_at_other_time(frame_json, name, &camera))
    };
    let camera_before = first_camera_named(&[
        "camera_prev",
        "camera_open",
        "camera_minus",
        "prev",
        "shutter_open",
        "matrix_prev",
    ]);
    let camera_after = first_camera_named(&[
        "camera_next",
        "camera_close",
        "camera_plus",
        "next",
        "shutter_close",
        "matrix_next",
    ]);
    let mut objects = Vec::new();
    for (list_key, object_json) in entries_of(&frame_json["objects"]) {
        match object_index_of(list_key, object_json, index_by_name) {
            Ok(object_index) => objects.push(read_object_change(object_index, object_json, index_by_name)),
            Err(name) => warnings.push(format!("tracks: frame {frame_number}: unknown object {name:?}")),
        }
    }
    let changes_by_number = |list_name: &str| -> Vec<(usize, Value)> {
        let changes_by_key = frame_json[list_name].as_object().into_iter().flatten();
        changes_by_key
            .filter_map(|(list_key, object_json)| Some((list_key.parse().ok()?, object_json.clone())))
            .collect()
    };
    Some(FrameTrack {
        frame_number,
        camera_before,
        camera_after,
        camera,
        objects,
        materials: changes_by_number("materials"),
        lights: changes_by_number("lights"),
    })
}

fn read_camera(json: &Value) -> Option<CameraDescription> {
    if json.is_array() {
        // its matrix alone: all else as in Blender's new camera
        return serde_json::from_value(serde_json::json!({ "matrix": json })).ok();
    }
    serde_json::from_value(json.clone()).ok()
}

/// The frame's camera when the shutter opens or closes: with another matrix, and maybe another lens.
fn camera_at_other_time(
    frame_json: &Value,
    camera_name: &str,
    camera: &CameraDescription,
) -> Option<CameraDescription> {
    let camera_json = frame_json.get(camera_name).or(frame_json["camera"].get(camera_name))?;
    let camera_matrix = if camera_json.is_array() {
        camera_json
    } else {
        camera_json.get("matrix")?
    };
    let camera_matrix: Matrix = serde_json::from_value(camera_matrix.clone()).ok()?;
    let lens_mm = camera_json["lens_mm"]
        .as_f64()
        .map_or(camera.lens_mm, |lens| lens as f32);
    Some(CameraDescription {
        matrix: camera_matrix,
        lens_mm,
        ..camera.clone()
    })
}

/// By its own word ("object", "index" or "name"), or by its key in the list. Out, where nothing fits: what it was
/// called.
fn object_index_of(
    list_key: Option<&String>,
    object_json: &Value,
    index_by_name: &IndexByName,
) -> Result<usize, Option<Value>> {
    let written_reference = object_json
        .get("object")
        .or(object_json.get("index"))
        .or(object_json.get("name"));
    let object_index = match (written_reference, list_key) {
        (Some(Value::Number(object_index)), _) => object_index.as_u64().map(|object_index| object_index as usize),
        (Some(Value::String(name)), _) => index_by_name.objects.get(name).copied(),
        (None, Some(list_key)) => list_key.parse().ok().or(index_by_name.objects.get(list_key).copied()),
        _ => None,
    };
    object_index.ok_or_else(|| {
        written_reference
            .cloned()
            .or(list_key.map(|list_key| Value::String(list_key.clone())))
    })
}

fn read_object_change(object_index: usize, object_json: &Value, index_by_name: &IndexByName) -> ObjectChange {
    let index_in = |json: &Value, index_of_name: &HashMap<String, usize>| match json {
        Value::Number(number) => number.as_u64().map(|number| number as usize),
        Value::String(name) => index_of_name.get(name).copied(),
        _ => None,
    };
    ObjectChange {
        object_index,
        matrix: object_json
            .get("matrix")
            .and_then(|matrix| serde_json::from_value(matrix.clone()).ok()),
        visible: object_json["visible"].as_bool(),
        mesh_index: index_in(&object_json["mesh"], &index_by_name.meshes),
        materials: object_json["materials"].as_array().map(|slots| {
            slots
                .iter()
                .map(|material| index_in(material, &index_by_name.materials))
                .collect()
        }),
    }
}
