//! The cube staged unit routine: a cube owns a box of the output and stages it for its units,
//! each summing a block of it in its registers
//! ([`CubeStagedUnitsMicrokernel`](cubek_microkernel::matmul::cube::CubeStagedUnitsMicrokernel)).
//! The staged product of a device that offers no matrix instruction.

mod base;
mod kernel;

pub use base::*;
