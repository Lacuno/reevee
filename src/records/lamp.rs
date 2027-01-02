//! Lamps other than the sun.
use crate::scene::{LampDescription, Matrix};
use crate::types::LampRecord;
use glam::Vec3;
use serde_json::Value;
use std::f32::consts::{FRAC_PI_4, PI};

const KIND_RECTANGLE: f32 = 0.0;
const KIND_DISK: f32 = 1.0;
const KIND_POINT: f32 = 2.0;
const KIND_SPOT: f32 = 3.0;
/// in `direction_and_cone`, where no cone is
const NO_CONE: f32 = -2.0;
const NO_CONE_SEEN_IN_MIRRORS: f32 = -3.0;
/// in `slot_area_and_cutoff`
const NOT_IN_STORED_LIGHT: f32 = -2.0;

/// What the stored light sees of a lamp without bounces: nothing, and the same nothing in every picture. It throws no
/// shadow: the store would note it as "blocked" nearly everywhere, and the picture asks fewer rays of such a lamp. Its
/// place in the list stays taken, for lamps are known by their number.
pub(crate) fn lamp_without_stored_light() -> LampRecord {
    LampRecord {
        center_and_kind: [0.0, 0.0, -1000.0, KIND_POINT],
        direction_and_cone: [0.0, 0.0, -1.0, NO_CONE],
        slot_area_and_cutoff: [-1.0, 0.0, 0.0, 0.0],
        ..Default::default()
    }
}

/// A lamp as it is in one frame: its description with the frame's changes.
struct LampState {
    matrix: Matrix,
    color: [f32; 3],
    /// in watts
    power_w: f32,
    is_visible: bool,
    throws_shadows: bool,
    /// an area's sides, or the radius of a sphere, in metres
    size_m: Vec<f32>,
    /// the spot's whole angle, and how soft its edge is
    spot_angle_and_softness: Vec<f32>,
}

impl LampState {
    fn new(description: &LampDescription, lamp_change: Option<&Value>) -> LampState {
        let changed_value = |word: &str| lamp_change.and_then(|changed_fields| changed_fields.get(word));
        let switch_value =
            |word: &str, otherwise: bool| changed_value(word).and_then(Value::as_bool).unwrap_or(otherwise);
        fn read_value<T: serde::de::DeserializeOwned>(value: Option<&Value>) -> Option<T> {
            serde_json::from_value(value?.clone()).ok()
        }
        let numbers_of = |value: &Value| match value {
            Value::Number(number) => Some(vec![number.as_f64()? as f32]),
            Value::Array(numbers) => Some(
                numbers
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|number| number as f32)
                    .collect(),
            ),
            _ => None,
        };
        LampState {
            matrix: read_value(changed_value("matrix")).unwrap_or(description.matrix),
            color: read_value(changed_value("color")).unwrap_or(description.color),
            power_w: changed_value("energy")
                .and_then(Value::as_f64)
                .map_or(description.energy, |energy| energy as f32),
            is_visible: switch_value("visible", description.visible),
            throws_shadows: switch_value("shadow", description.shadow),
            size_m: changed_value("size")
                .and_then(numbers_of)
                .unwrap_or_else(|| description.size.clone()),
            spot_angle_and_softness: read_value(changed_value("spot"))
                .or_else(|| description.spot.clone())
                .unwrap_or_default(),
        }
    }

    /// A column of the matrix: one of the lamp's own axes in the world, as long as its scale.
    fn lamp_axis(&self, column: usize) -> Vec3 {
        Vec3::new(self.matrix[column], self.matrix[4 + column], self.matrix[8 + column])
    }
}

/// `light_threshold`: EEVEE's, to compare with its pictures (0: none, which is how light is). With it a lamp fades to
/// nothing at the distance R = sqrt(power x brightest colour x 0.01 / threshold) metres, by (1 - (d/R)^4)^2 at the
/// distance d from its middle. That law was fitted to renders of Blender 5.2.2: five points, two lamps, within 0.2 %.
pub(crate) fn new_lamp_record(
    description: &LampDescription,
    lamp_change: Option<&Value>,
    lamp_slot: i32,
    light_threshold: f32,
) -> LampRecord {
    let lamp_state = LampState::new(description, lamp_change);
    let direction = -lamp_state.lamp_axis(2).normalize_or(Vec3::Z);
    let mut lamp_record = LampRecord {
        center_and_kind: [lamp_state.matrix[3], lamp_state.matrix[7], lamp_state.matrix[11], 0.0],
        direction_and_cone: direction.extend(NO_CONE).into(),
        ..Default::default()
    };
    lamp_record.side_u_and_shadow[3] = lamp_state.throws_shadows as u32 as f32;
    lamp_record.slot_area_and_cutoff[0] = if description.bounces {
        lamp_slot as f32
    } else {
        NOT_IN_STORED_LIGHT
    };
    // radiance or intensity from each watt
    let light_per_watt = if description.kind.eq_ignore_ascii_case("AREA") {
        set_area_lamp(&mut lamp_record, &lamp_state, description)
    } else {
        set_sphere_lamp(
            &mut lamp_record,
            &lamp_state,
            description.kind.eq_ignore_ascii_case("SPOT"),
        )
    };
    let shown_power_w = if lamp_state.is_visible { lamp_state.power_w } else { 0.0 };
    for channel in 0..3 {
        lamp_record.radiance_and_blend[channel] = lamp_state.color[channel] * shown_power_w * light_per_watt;
    }
    if light_threshold > 0.0 {
        let brightest_channel = lamp_state.color.iter().cloned().fold(0f32, f32::max);
        let fade_distance_m = (lamp_state.power_w.max(0.0) * brightest_channel * 0.01 / light_threshold).sqrt();
        lamp_record.slot_area_and_cutoff[3] = fade_distance_m.max(1e-6);
    }
    lamp_record
}

fn set_area_lamp(lamp_record: &mut LampRecord, lamp_state: &LampState, description: &LampDescription) -> f32 {
    let shape = description.shape.as_deref().unwrap_or("SQUARE").to_ascii_uppercase();
    let width = lamp_state.size_m.first().copied().unwrap_or(1.0);
    let height = match shape.as_str() {
        "RECTANGLE" | "ELLIPSE" => lamp_state.size_m.get(1).copied().unwrap_or(width),
        _ => width,
    };
    let (half_u, half_v) = (
        lamp_state.lamp_axis(0) * (width * 0.5),
        lamp_state.lamp_axis(1) * (height * 0.5),
    );
    let is_round = shape == "DISK" || shape == "ELLIPSE";
    let area = 4.0 * half_u.length() * half_v.length() * if is_round { FRAC_PI_4 } else { 1.0 };
    lamp_record.center_and_kind[3] = if is_round { KIND_DISK } else { KIND_RECTANGLE };
    lamp_record.side_u_and_shadow[..3].copy_from_slice(&half_u.to_array());
    lamp_record.side_v_and_radius[..3].copy_from_slice(&half_v.to_array());
    lamp_record.slot_area_and_cutoff[1] = area;
    lamp_record.direction_and_cone[3] = if description.glossy {
        NO_CONE_SEEN_IN_MIRRORS
    } else {
        NO_CONE
    };
    1.0 / (PI * area.max(1e-8))
}

fn set_sphere_lamp(lamp_record: &mut LampRecord, lamp_state: &LampState, is_spot: bool) -> f32 {
    lamp_record.center_and_kind[3] = if is_spot { KIND_SPOT } else { KIND_POINT };
    lamp_record.side_v_and_radius[3] = lamp_state.size_m.first().copied().unwrap_or(0.0).max(0.0);
    if is_spot {
        // the softness of the edge widens it over that share of (1 - cosine of half the angle). (The curve within it is
        // not compared with Blender's; the cone and the unit are.)
        let half_angle = lamp_state.spot_angle_and_softness.first().copied().unwrap_or(FRAC_PI_4) * 0.5;
        let cosine = half_angle.cos();
        lamp_record.direction_and_cone[3] = cosine;
        lamp_record.radiance_and_blend[3] = lamp_state
            .spot_angle_and_softness
            .get(1)
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
            * (1.0 - cosine);
        // a stretched spot's cone is an ellipse: the lamp's scale along z over that along x and y
        let (axis_x, axis_y) = (lamp_state.lamp_axis(0), lamp_state.lamp_axis(1));
        let (length_x, length_y, length_z) = (axis_x.length(), axis_y.length(), lamp_state.lamp_axis(2).length());
        let differs_from_z = |length: f32| (length - length_z).abs() > 1e-4 * length_z;
        if length_x > 1e-8 && length_y > 1e-8 && (differs_from_z(length_x) || differs_from_z(length_y)) {
            let ellipse_x = axis_x * (length_z / (length_x * length_x));
            let ellipse_y = axis_y * (length_z / (length_y * length_y));
            lamp_record.side_u_and_shadow[..3].copy_from_slice(&ellipse_x.to_array());
            lamp_record.side_v_and_radius[..3].copy_from_slice(&ellipse_y.to_array());
        }
    }
    1.0 / (4.0 * PI)
}
