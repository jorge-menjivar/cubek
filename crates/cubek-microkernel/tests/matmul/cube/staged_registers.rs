//! The cube staged register microkernel alone: a cube's units fill its stages, and each sums its
//! block of every stage in its registers.

use crate::launch::Lines;
use crate::launch::matmul::{CubeStagedRegistersLaunch, MatmulElements};
use cubecl::tile::launch::Decline;
use cubecl::tile::stage::Pipelining;
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
};
use cubek_std::Hardware;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Matmul, MatmulCase, MatmulSettings};

impl MatmulSettings for CubeStagedRegistersMatmulMicrokernelSettings {
    type Microkernel = CubeStagedRegistersMatmulMicrokernel;
    type Launch = CubeStagedRegistersLaunch;

    fn launch(
        &self,
        hw: &Hardware,
        elements: MatmulElements,
        lines: Lines,
        steps: usize,
    ) -> Result<CubeStagedRegistersLaunch, Decline> {
        CubeStagedRegistersLaunch::new(hw, elements, self, lines, steps)
    }
}

/// Every cube staged register microkernel the test device runs, at each of its settings, over one
/// and three of its units' steps of `K`, for `f16` and `f32` inputs summed in `f32`. None on a
/// CPU, whose plane of one unit holds no row of the settings' units.
#[test]
fn cube_staged_registers_matmul_matches_the_cpu() {
    let matmul = Matmul::<CubeStagedRegistersMatmulMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    matmul.check(matmul.every_setting());
}

/// The default, two stages in flight, and the default one stage at a time, each with one unit
/// along `n`, which every plane holds, a CPU's of one unit among them, over the same steps and
/// elements.
#[test]
fn cube_staged_registers_matmul_one_unit_along_n_matches_the_cpu() {
    let matmul = Matmul::<CubeStagedRegistersMatmulMicrokernelSettings>::new(
        Hardware::from_client(&cubecl::test_device().client()),
    );
    let lead = CubeStagedRegistersMatmulMicrokernelSettings::DEFAULT.units_along_n(1);
    let cases: Vec<MatmulCase<_>> = [lead, lead.pipelined(Pipelining::SINGLE)]
        .into_iter()
        .flat_map(Matmul::cases_of)
        .collect();
    matmul.check(cases);
}
