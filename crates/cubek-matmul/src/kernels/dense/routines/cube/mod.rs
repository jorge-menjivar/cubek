//! Cube routines: a cube owns a box of the output and stages it for its planes
//! ([`CubeStagedMatmulRoutine`]), or every row of a run of the output's columns, its planes
//! splitting `K` ([`CubeShuffleMatmulRoutine`]); on a device without a matrix instruction, a box
//! staged for its units, each summing a block in its registers ([`CubeStagedUnitsMatmulRoutine`]).

mod shuffle;
mod staged;
mod staged_units;

pub use shuffle::*;
pub use staged::*;
pub use staged_units::*;
