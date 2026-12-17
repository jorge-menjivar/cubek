//! The rotary position embedding family: `out = x · cos + rotate(x) · sin` over the last dim of
//! `x`, `[b, h, l, d]`, at the angles tables of cosines and sines, `[p, r / 2]`, hold for the
//! position `positions[b, l]` names, in `f32` whatever the rows' element.
//!
//! One dispatch reads each row once at full vector width beside the line of either table each of
//! its pairs takes, and writes it turned. The first `r` channels are turned, paired as
//! [`RopePairing`](cubek_microkernel::rope::RopePairing) says, and the rest copied.
//!
//! The positions are read on the device, so a launch is the same at every position: a decode step
//! recorded once replays at the next position by writing the positions' buffer.
//!
//! This module holds the routine problem, tensors, blueprint, `launch` (the routine trait), the
//! candidate that launches a routine at a setting, holding the launches it prepared
//! ([`RopeRoutineCandidate`]), and `routines`, one routine per scope of microkernel, with the
//! partitioning that places its rows ([`RopePartitioning`]). The microkernel, and what it reads
//! (the axes, operands and work item), are [`cubek_microkernel::rope`]'s. The work item is one
//! row, which a group of a cube's units deals between them; nothing meets, so the routine asks
//! nothing of the hardware and is the floor of a caller that measures the routines.
//!
//! **Traffic**, per row of `d` elements: `d` read and `d` written, and a row of either table,
//! `r / 2` each, read once a cube, which every head at that position shares. Nothing else crosses
//! the bus but the position, which is what makes the floor a calculation.
//!
//! cubek measures nothing. A caller that does races every setting of the routine
//! ([`RopeRoutineCandidate::list`]) on a call, keyed by [`RopeKey`], and reads the launch each
//! prepares for a key ([`RopeRoutinePrepared`]).

mod blueprint;
mod call;
mod candidate;
mod key;
mod launch;
mod partitioning;
mod problem;
mod routine_prepared;
mod routines;
mod tensors;

pub use blueprint::*;
pub use call::*;
pub use candidate::*;
pub use key::*;
pub use launch::*;
pub use partitioning::RopePartitioning;
pub use problem::*;
pub use routine_prepared::*;
pub use routines::*;
pub use tensors::*;
