//! The rotary position embedding microkernels, one folder per scope ([`cube`]), and what every one
//! of them shares: the axes, the operands, the pairing of the rotated channels, the turn of a pair
//! and the work item.
//!
//! `out = x · cos(θ) + rotate(x) · sin(θ)` over the last dim of `x`, `[b, h, l, d]`: each of the
//! first `r` channels is paired with another and the pair is turned by the angle its frequency
//! takes at the row's position, read off a table of cosines and one of sines, `[p, r / 2]`, at the
//! row of the position `positions[b, l]` holds. The channels past `r` are copied. The work item is
//! one row of `d`; its owner reads each line of it once, the two lines of a pair together with
//! the line of either table they share, turns the pair in `f32`, and writes both lines.
//!
//! Nothing meets: an owner's units each take their pairs of lines and share nothing, so a row is
//! dealt between as many units as it has pairs, and a cube holds as many rows as it has groups of
//! them.

pub mod cube;
mod dimensions;
mod operand;
mod pairing;
mod rotation;
mod work_item;

pub use dimensions::{B, D, H, L};
pub use operand::{RopeOperand, RopeOperands};
pub use pairing::RopePairing;
pub use rotation::{turned_first, turned_neighbours, turned_second};
pub use work_item::RopeWorkItem;
