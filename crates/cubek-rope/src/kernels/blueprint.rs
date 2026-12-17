//! A rotary embedding launch's compile-time decisions.

use crate::kernels::{RopePartitioning, RopeRoutineProblem};
use cubecl::tile::launch::Vectorization;
use cubek_microkernel::rope::RopeOperand;
use cubek_std::Hardware;

/// What a launch of this kind compiles: the microkernel, the partitioning that places its rows,
/// and the one width every operand and both tables bind at, each read a line at a time beside the
/// others.
///
/// One type for every routine of this kind, named per routine by an alias: what differs between
/// them is the microkernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopeBlueprint<M> {
    pub microkernel: M,
    pub partitioning: RopePartitioning,
    pub width: usize,
}

impl<M> RopeBlueprint<M> {
    /// `microkernel` placed by `partitioning`: the blueprint once its width is settled.
    ///
    /// To the requirements the routine and its microkernel enqueued in `vectorization`, the
    /// binding adds its own: each operand's buffer alignment and where its view starts. The
    /// operands then bind at the widest width this device reads their element in that they all
    /// admit. No tile overhangs a row, which every one spans whole, so nothing is masked.
    ///
    /// # Assumptions
    ///
    /// - `microkernel` was chosen at the problem's widest width
    ///   ([`widest_width`](crate::kernels::RopeRoutineProblem::widest_width)).
    ///
    /// # Guarantees
    ///
    /// - That width: the microkernel's requirements are the ones the widest width settles.
    pub fn new(
        hw: &Hardware,
        problem: &RopeRoutineProblem,
        microkernel: M,
        partitioning: RopePartitioning,
        mut vectorization: Vectorization<RopeOperand>,
    ) -> Self {
        for requirement in problem.binding_requirements() {
            vectorization.require(requirement);
        }
        let width = vectorization.width(RopeOperand::Input, |_| hw.vector_ceiling(problem.element));
        Self {
            microkernel,
            partitioning,
            width,
        }
    }
}
