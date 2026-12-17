//! A routine of this family at one of its settings ([`KQuantMatmulRoutineCandidate`]), as a
//! caller lists, launches and identifies it, and as a caller that measures the routines races it.

use crate::kernels::{
    CubeKQuantMatmulRoutine, CubeKQuantMatmulRoutineSettings, KQuantMatmulBlueprint,
    KQuantMatmulCall, KQuantMatmulKey, KQuantMatmulRoutine, KQuantMatmulRoutineProblem,
    KQuantMatmulTensors,
};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, PreparedLaunches, Routine};
use std::sync::Arc;

/// A routine of this family at one of its settings, for the device it was listed for, and the
/// launches of the product written once: each problem prepared once by every clone.
#[derive(Debug, Clone)]
pub struct KQuantMatmulRoutineCandidate<R: Routine> {
    routine: R,
    settings: R::Settings,
    hw: Hardware,
    /// The launches this candidate prepared, shared by its clones.
    prepared: Arc<PreparedLaunches<R>>,
}

impl<R: Routine> KQuantMatmulRoutineCandidate<R> {
    /// `routine` at `settings`, on `hw`, having prepared nothing yet.
    pub fn new(routine: R, settings: R::Settings, hw: &Hardware) -> Self {
        Self {
            routine,
            settings,
            hw: hw.clone(),
            prepared: Arc::default(),
        }
    }

    /// The setting this candidate launches the routine at.
    pub fn settings(&self) -> &R::Settings {
        &self.settings
    }
}

impl KQuantMatmulRoutineCandidate<CubeKQuantMatmulRoutine> {
    /// The cube routine at its floor ([`CubeKQuantMatmulRoutineSettings::floor`]), which serves
    /// every problem whose operands it reads on every device: the floor of a caller that measures
    /// the routines.
    pub fn floor(hw: &Hardware) -> Self {
        Self::new(
            CubeKQuantMatmulRoutine,
            CubeKQuantMatmulRoutineSettings::floor(hw),
            hw,
        )
    }
}

impl<R: Routine + Copy> KQuantMatmulRoutineCandidate<R> {
    /// Every setting `routine` lists on `hw`, as candidates, its default first.
    pub fn list(routine: R, hw: &Hardware) -> Vec<Self> {
        R::settings(hw)
            .into_iter()
            .map(|settings| Self::new(routine, settings, hw))
            .collect()
    }
}

impl<R> KQuantMatmulRoutineCandidate<R>
where
    R: KQuantMatmulRoutine,
{
    /// The product of `call`, launched on its device into an output it allocates.
    ///
    /// # Errors
    ///
    /// Why this device cannot run the product at this setting.
    pub fn launch(&self, call: &KQuantMatmulCall) -> Result<TensorHandle, Decline> {
        self.launch_on(KQuantMatmulTensors::new(call)?)
    }

    /// The product of [`launch`](Self::launch), written into `out`, a dense buffer the caller
    /// allocated ([`KQuantMatmulTensors::allocate_out`]), and handed back: what every candidate
    /// of a race writes into.
    ///
    /// # Errors
    ///
    /// Why this device cannot run the product at this setting.
    pub fn launch_contiguous(
        &self,
        call: &KQuantMatmulCall,
        out: TensorHandle,
    ) -> Result<TensorHandle, Decline> {
        self.launch_on(KQuantMatmulTensors::contiguous(call, out)?)
    }

    /// Whether this candidate prepares a launch for the problem `key` describes on the device it
    /// was listed for.
    pub fn prepares(&self, key: &KQuantMatmulKey) -> bool {
        self.prepare(&KQuantMatmulRoutineProblem::from(key)).is_ok()
    }

    /// The product on `tensors`, handed back. No outputs is no launch.
    fn launch_on(&self, tensors: KQuantMatmulTensors) -> Result<TensorHandle, Decline> {
        if !tensors.problem().is_empty() {
            let (blueprint, grid) = self.prepare(tensors.problem())?;
            self.routine.dispatch(&tensors, blueprint, grid);
        }
        Ok(tensors.into_out())
    }

    /// The launch this candidate prepared for `problem`, or prepares now and holds.
    fn prepare(
        &self,
        problem: &KQuantMatmulRoutineProblem,
    ) -> Result<(KQuantMatmulBlueprint, Grid), Decline> {
        self.prepared.prepare(&self.hw, problem, &self.settings)
    }
}

/// The candidate's name: its setting's, which is what a persisted winner is checksummed by.
impl<R: Routine<Settings: core::fmt::Display>> core::fmt::Display
    for KQuantMatmulRoutineCandidate<R>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.settings.fmt(f)
    }
}
