//! The rotary embedding routine trait: what a routine states. The launches into a buffer are a
//! candidate's ([`RopeRoutineCandidate`](crate::kernels::RopeRoutineCandidate)), which holds what
//! it prepared.

use crate::kernels::{RopeBinding, RopeBlueprint, RopeRoutineProblem, RopeTensors};
use cubek_std::routine::{Grid, Routine};

/// A routine of this kind around microkernel `M`: it prepares a [`RopeBlueprint`] and launches it
/// on tensors.
///
/// # Assumptions
///
/// [`dispatch`](Self::dispatch) is handed the binding the tensors' `bind` returned for the same
/// blueprint and grid.
///
/// # Guarantees
///
/// [`dispatch`](Self::dispatch) launches whatever it is handed: every refusal of a launch is met
/// while binding, before its kernel launches.
pub trait RopeRoutine<M>:
    Routine<Problem = RopeRoutineProblem, Microkernel = M, Blueprint = RopeBlueprint<M>>
{
    /// Launch the kernel `blueprint` compiles, on `grid`, over `binding`.
    fn dispatch(
        &self,
        tensors: &RopeTensors,
        binding: RopeBinding,
        blueprint: RopeBlueprint<M>,
        grid: Grid,
    );
}
