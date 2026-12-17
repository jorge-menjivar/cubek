//! The routine trait of this family: what a routine states. The launches are a candidate's
//! ([`KQuantMatmulRoutineCandidate`](crate::kernels::KQuantMatmulRoutineCandidate)).

use crate::kernels::{KQuantMatmulBlueprint, KQuantMatmulRoutineProblem, KQuantMatmulTensors};
use cubek_std::routine::{Grid, Routine};

/// A routine of this family: it prepares a [`KQuantMatmulBlueprint`] and launches it on checked
/// operands.
///
/// # Guarantees
///
/// [`dispatch`](Self::dispatch) launches whatever it is handed: every refusal of a launch is met
/// while checking the operands or preparing, before its kernel launches.
pub trait KQuantMatmulRoutine:
    Routine<Problem = KQuantMatmulRoutineProblem, Blueprint = KQuantMatmulBlueprint>
{
    /// Launch the kernel `blueprint` compiles, on `grid`, over `tensors`.
    fn dispatch(&self, tensors: &KQuantMatmulTensors, blueprint: KQuantMatmulBlueprint, grid: Grid);
}
