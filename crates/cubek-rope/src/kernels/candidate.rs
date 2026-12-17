//! A routine of the rotary embedding family at one of its settings ([`RopeRoutineCandidate`]), as
//! a caller lists, launches and identifies it, and as a caller that measures the routines races
//! it.

use crate::kernels::{
    CubeRopeRoutine, CubeRopeRoutineSettings, RopeBlueprint, RopeCall, RopeKey, RopeRoutine,
    RopeRoutinePrepared, RopeRoutineProblem, RopeTensors,
};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::routine::{Grid, PreparedLaunches, Routine};
use std::sync::Arc;

/// A routine of this kind at one of its settings, prepared for the device it was listed for, and
/// the launches of the rotation written once: each problem prepared once by every clone.
#[derive(Debug, Clone)]
pub struct RopeRoutineCandidate<R: Routine> {
    routine: R,
    settings: R::Settings,
    hw: Hardware,
    /// The launches this candidate prepared, shared by its clones: they launch the same routine
    /// at the same setting on the same device.
    prepared: Arc<PreparedLaunches<R>>,
}

impl<R: Routine> RopeRoutineCandidate<R> {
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

impl RopeRoutineCandidate<CubeRopeRoutine> {
    /// The cube routine at its default, which turns every float row on every device: the floor of
    /// a caller that measures the routines.
    pub fn floor(hw: &Hardware) -> Self {
        Self::new(CubeRopeRoutine, CubeRopeRoutineSettings::DEFAULT, hw)
    }
}

impl<R: Routine + Copy> RopeRoutineCandidate<R> {
    /// Every setting `routine` lists on `hw`, as candidates, its default first.
    pub fn list(routine: R, hw: &Hardware) -> Vec<Self> {
        R::settings(hw)
            .into_iter()
            .map(|settings| Self::new(routine, settings, hw))
            .collect()
    }
}

impl<R, M> RopeRoutineCandidate<R>
where
    R: RopeRoutine<M> + Routine<Microkernel = M, Blueprint = RopeBlueprint<M>>,
{
    /// The rotary embedding of `call`, in `f32`, launched on its device ([`RopeTensors::new`]).
    ///
    /// # Errors
    ///
    /// Why this device cannot run the rotation at this setting.
    pub fn launch(&self, call: &RopeCall) -> Result<TensorHandle, Decline> {
        self.launch_on(RopeTensors::new(&call.client, &self.hw, call)?)
    }

    /// The rotation of [`launch`](Self::launch), written into `out`, a contiguous buffer the
    /// caller allocated ([`RopeTensors::allocate_out`]), and handed back: what every candidate of
    /// a race writes into.
    ///
    /// # Errors
    ///
    /// Why this device cannot run the rotation at this setting, and
    /// [`ROPE_OUTPUT_UNREAD`](crate::kernels::ROPE_OUTPUT_UNREAD) for an `out` of another shape or
    /// element than the input's, or not dense.
    pub fn launch_contiguous(
        &self,
        call: &RopeCall,
        out: TensorHandle,
    ) -> Result<TensorHandle, Decline> {
        self.launch_on(RopeTensors::contiguous(&call.client, &self.hw, call, out)?)
    }

    /// The launch this candidate prepares for the problem `key` describes, or `None` where the
    /// routine declines it on the device it was listed for.
    pub fn prepared(&self, key: &RopeKey) -> Option<RopeRoutinePrepared<M>> {
        self.prepare(&RopeRoutineProblem::from(key))
            .ok()
            .map(|(blueprint, grid)| RopeRoutinePrepared::new(blueprint, grid))
    }

    /// The rotation on `tensors`, handed back. No elements is no launch: a grid of no cubes is one
    /// no device spawns.
    fn launch_on(&self, tensors: RopeTensors) -> Result<TensorHandle, Decline> {
        if !tensors.problem().is_empty() {
            let (blueprint, grid) = self.prepare(tensors.problem())?;
            let binding = tensors.bind(&blueprint, &grid)?;
            self.routine.dispatch(&tensors, binding, blueprint, grid);
        }
        Ok(tensors.into_out())
    }

    /// The launch this candidate prepared for `problem`, or prepares now and holds.
    fn prepare(&self, problem: &RopeRoutineProblem) -> Result<(RopeBlueprint<M>, Grid), Decline> {
        self.prepared.prepare(&self.hw, problem, &self.settings)
    }
}

/// The candidate's name: its setting's, which is what a persisted winner is checksummed by.
impl<R: Routine<Settings: core::fmt::Display>> core::fmt::Display for RopeRoutineCandidate<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.settings.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::rope::RopePairing;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// On devices a dev machine cannot show, every setting prepares: the routine is the floor, so a
    /// decline would leave a key with nothing to measure.
    #[test]
    fn every_device_prepares_every_setting() {
        for key in [false, true].into_iter().flat_map(|norm| {
            // A decode step's queries and keys, a prompt's queries, a partial rotation and a head
            // whose halves bind two channels at a line, each turned as read and normalized first.
            [
                RopeKey::new(F16, 128, 128, RopePairing::Halves, norm, 16, 1),
                RopeKey::new(F16, 128, 128, RopePairing::Halves, norm, 8, 1),
                RopeKey::new(F16, 128, 128, RopePairing::Interleaved, norm, 32, 4096),
                RopeKey::new(F16, 64, 32, RopePairing::Halves, norm, 12, 300),
                RopeKey::new(F16, 20, 12, RopePairing::Interleaved, norm, 3, 7),
            ]
        }) {
            for hw in [
                devices::rdna_range(),
                devices::cdna_wave64(),
                devices::h100(),
                devices::wgpu_no_subgroups(),
                devices::cpu_12(),
            ] {
                for candidate in RopeRoutineCandidate::list(CubeRopeRoutine, &hw) {
                    assert!(candidate.prepared(&key).is_some(), "{candidate} {key:?}");
                }
            }
        }
    }
}
