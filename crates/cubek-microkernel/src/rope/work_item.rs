use crate::rope::RopePairing;
use cubecl::ir::ElemType;

/// A row of this kind as its microkernels see it: the element every operand is stored in, the
/// channels the row spans and how many of them are rotated, which of those are turned together,
/// whether the row is RMS-normalized before it is turned, and the width the operands bind at.
///
/// # Assumptions
///
/// - `rotary` is even and at most `dim`.
/// - `lane_count` is at least one and divides both `rotary / 2` and `dim - rotary`
///   ([`RopeOperand::require_along_row`](crate::rope::RopeOperand::require_along_row)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RopeWorkItem {
    pub element: ElemType,
    /// The channels of a row: the head dim.
    pub dim: usize,
    /// The channels rotated, the row's first: twice the tables' columns, at most `dim`.
    pub rotary: usize,
    pub pairing: RopePairing,
    /// Whether the row is first scaled by the inverse of its root mean square and by a weight, as
    /// an RMS norm over the head does: the query and key norm of Qwen3 and Gemma 3.
    pub norm: bool,
    /// The width the operands and both tables bind at, which a microkernel counts its slots at:
    /// what the routine's binding of its operands settles before a microkernel is chosen.
    pub lane_count: usize,
}
