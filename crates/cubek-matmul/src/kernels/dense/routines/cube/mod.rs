//! Cube routines: a cube owns a box of the output and stages it for its planes
//! ([`CubeStagedMatmulRoutine`]), or every row of a run of the output's columns, its planes
//! splitting `K` ([`CubeShuffleMatmulRoutine`]); for a product no plane contracts with a matrix
//! instruction, a box staged for its units, each summing a block in its registers
//! ([`CubeStagedRegistersMatmulRoutine`]).

mod shuffle;
mod staged;
mod staged_registers;

pub use shuffle::*;
pub use staged::*;
pub use staged_registers::*;
