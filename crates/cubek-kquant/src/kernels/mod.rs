//! Products by a matrix of k-quant blocks: `out = lhs · wᵀ`, `lhs` `[m, k]` rows of a float and
//! `w` `[n, k]` held as GGUF's Q4_K or Q6_K blocks ([`KQuantFormat`]), accumulated in `f32` and
//! written in `lhs`'s element. The weight of a linear layer of a model shipped as a Q4_K_M GGUF,
//! times a prompt's rows.
//!
//! One row is a matrix-vector product, which reads every block once and is bound by memory: a
//! kernel of its own, outside this family. Many rows are bound by arithmetic, and the usual way
//! to run them, unpacking the matrix into the activations' element and running a dense matmul,
//! writes and reads the whole matrix again in sixteen or thirty-two bits a weight on every call.
//! This family's routines decode the blocks a stage at a time into shared memory instead, beside
//! the activations, and multiply from there.
//!
//! This module holds the routine problem, the call and its checked operands
//! ([`KQuantMatmulTensors`]), the blueprint, `launch` (the routine trait), the candidate that
//! launches a routine at a setting ([`KQuantMatmulRoutineCandidate`]), the microkernel a unit runs
//! ([`UnitKQuantMicrokernel`]), and `routines`, one routine a kernel, with the partitioning that
//! places their cubes ([`KQuantPartitioning`]).
//!
//! cubek measures nothing. A caller that does races every setting of the routine
//! ([`KQuantMatmulRoutineCandidate::list`]) on a call, keyed by [`KQuantMatmulKey`].

mod blueprint;
mod call;
mod candidate;
mod format;
mod key;
mod launch;
mod microkernel;
mod partitioning;
mod problem;
mod routines;
mod tensors;

pub use blueprint::*;
pub use call::*;
pub use candidate::*;
pub use format::*;
pub use key::*;
pub use launch::*;
pub use microkernel::*;
pub use partitioning::*;
pub use problem::*;
pub use routines::*;
pub use tensors::*;
