//! How much light a glossy surface (GGX) reflects in all, seen from one direction.
use crate::samples::radical_inverse;
use glam::Vec3;

/// As (A, B): the reflectance is f0 A + B with Schlick's Fresnel term, over the cosine between view and normal
/// (columns) and the roughness (rows), at the middles of 32 x 32 cells. The sum goes over 512 Hammersley points of the
/// normals' distribution, with alpha = roughness^2 and the height-correlated visibility of Smith, as in the shaders.
pub(crate) fn make_reflectance_table() -> Vec<[f32; 2]> {
    const CELLS_PER_SIDE: usize = 32;
    let middle_of_cell = |cell_index: usize| (cell_index as f32 + 0.5) / CELLS_PER_SIDE as f32;
    (0..CELLS_PER_SIDE * CELLS_PER_SIDE)
        .map(|cell_index| {
            reflectance_scale_and_offset(
                middle_of_cell(cell_index % CELLS_PER_SIDE),
                middle_of_cell(cell_index / CELLS_PER_SIDE),
            )
        })
        .collect()
}

/// The formula's letters: n the normal (z), v to the viewer, l to the light, h halfway between them.
fn reflectance_scale_and_offset(n_dot_v: f32, roughness: f32) -> [f32; 2] {
    const SAMPLE_COUNT: u32 = 512;
    let alpha_squared = (roughness * roughness).powi(2).max(1e-6);
    let view_direction = Vec3::new((1.0 - n_dot_v * n_dot_v).sqrt(), 0.0, n_dot_v);
    let smith_term = |cosine: f32| (cosine * cosine * (1.0 - alpha_squared) + alpha_squared).sqrt();
    let (mut scale, mut offset) = (0f64, 0f64);
    for sample_index in 0..SAMPLE_COUNT {
        let (random_1, random_2) = (
            (sample_index as f32 + 0.5) / SAMPLE_COUNT as f32,
            radical_inverse(sample_index),
        );
        let cosine = ((1.0 - random_1) / (1.0 + (alpha_squared - 1.0) * random_1)).sqrt();
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        let angle = std::f32::consts::TAU * random_2;
        let half_vector = Vec3::new(sine * angle.cos(), sine * angle.sin(), cosine);
        let v_dot_h = view_direction.dot(half_vector);
        let n_dot_l = 2.0 * v_dot_h * half_vector.z - view_direction.z;
        if n_dot_l <= 0.0 || v_dot_h <= 0.0 {
            continue;
        }
        let visibility_term = 0.5 / (n_dot_l * smith_term(n_dot_v) + n_dot_v * smith_term(n_dot_l));
        let weight = (4.0 * visibility_term * n_dot_l * v_dot_h / half_vector.z) as f64;
        let fresnel_term = (1.0 - v_dot_h).powi(5) as f64;
        scale += weight * (1.0 - fresnel_term);
        offset += weight * fresnel_term;
    }
    [
        (scale / SAMPLE_COUNT as f64) as f32,
        (offset / SAMPLE_COUNT as f64) as f32,
    ]
}
