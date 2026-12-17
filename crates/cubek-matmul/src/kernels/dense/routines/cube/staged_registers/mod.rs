//! The cube staged register routine: a cube owns a box of the output and stages it for its units,
//! each summing a block of it in its registers
//! ([`CubeStagedRegistersMatmulMicrokernel`](cubek_microkernel::matmul::cube::CubeStagedRegistersMatmulMicrokernel)).
//! The staged product no plane of the device contracts with a matrix instruction.

mod base;
mod kernel;

pub use base::*;
