//! Fills the records that the kernels read (types.rs) from the scene's own words: lamps, materials, and a table of how
//! glossy surfaces reflect.
mod lamp;
mod material;
mod reflectance_table;
pub(crate) use lamp::*;
pub(crate) use material::*;
pub(crate) use reflectance_table::*;
