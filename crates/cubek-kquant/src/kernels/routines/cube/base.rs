use super::kernel::cube_kquant_matmul_kernel;
use crate::kernels::{
    KQuantMatmulBlueprint, KQuantMatmulRoutine, KQuantMatmulRoutineProblem, KQuantMatmulTensors,
    KQuantOperand, KQuantPartitioning, KQuantTile, KQuantWorkItem, QK_K, UnitKQuantMicrokernel,
    UnitKQuantMicrokernelSettings,
};
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{Breakable, CubeResources, EstimatedProblem, Grid, Routine};

/// What a cube routine declines where its box is not whole lines of four, its units' boxes do not
/// divide it, or its stage does not divide a block.
pub const KQUANT_TILE_UNWHOLE: Decline = Decline::Unserved {
    why: "a cube's box is whole lines of four, divided by its units' boxes, and its stage divides \
          a 256-value block",
};

/// What should hold of the grid the cube routine prepared, and a launch is broken without.
const GRID_HOLDS_THE_UNITS: &str = "the grid spawns one unit for every unit's box of the cube";

/// The product with every box of `bm × bn` outputs taken by one cube, which walks the
/// contraction a stage of `bk` values at a time: its units stage that much of the activations,
/// and decode that much of the blocks, into shared memory as `f32`, then each adds the products
/// of its `tm × tn` outputs from the staged lines. It asks nothing of the hardware but shared
/// memory, so it runs everywhere: this family's floor.
///
/// The blocks are decoded once a stage for every box of rows, where a product by a dense matrix
/// unpacked first writes the whole matrix in the activations' element and reads it back: a
/// prompt reads `4.5` (Q4_K) or `6.6` (Q6_K) bits a weight per box of rows, rather than `16` or
/// `32`, plus `32` written and read once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeKQuantMatmulRoutine;

/// What a [`CubeKQuantMatmulRoutine`] launch is measured at: its units' box, and the cube's box
/// and stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeKQuantMatmulRoutineSettings {
    pub microkernel: UnitKQuantMicrokernelSettings,
    /// The cube's rows.
    pub bm: usize,
    /// The cube's columns.
    pub bn: usize,
    /// The values of a stage.
    pub bk: usize,
}

impl CubeKQuantMatmulRoutineSettings {
    /// A box of 64 rows by 128 columns, units of four rows by eight columns, 16 values a stage:
    /// 256 units and 12 KiB of shared memory, within the 16 KiB every device gives a cube, and
    /// enough cubes for a prompt of a few hundred rows to fill a device.
    pub const DEFAULT: Self = Self::new(UnitKQuantMicrokernelSettings::FOUR_BY_EIGHT, 64, 128, 16);

    /// A box of 16 by 16, sixteen units of four by four: a cube any device spawns, a CPU
    /// runtime's too, whose cubes hold a unit a core.
    pub const SMALL: Self = Self::new(UnitKQuantMicrokernelSettings::FOUR_BY_FOUR, 16, 16, 32);

    /// The setting every problem whose operands the routine reads prepares at on `hw`: the
    /// default, or [`SMALL`](Self::SMALL) where the device spawns no cube of the default's units.
    pub fn floor(hw: &Hardware) -> Self {
        let units = (Self::DEFAULT.bm / Self::DEFAULT.microkernel.tm)
            * (Self::DEFAULT.bn / Self::DEFAULT.microkernel.tn);
        match units <= hw.properties.hardware.max_units_per_cube as usize {
            true => Self::DEFAULT,
            false => Self::SMALL,
        }
    }

    /// `microkernel`'s units in a cube of `bm × bn`, `bk` values a stage.
    pub const fn new(
        microkernel: UnitKQuantMicrokernelSettings,
        bm: usize,
        bn: usize,
        bk: usize,
    ) -> Self {
        Self {
            microkernel,
            bm,
            bn,
            bk,
        }
    }

    /// The box this setting names, with `microkernel`'s.
    fn tile(&self, microkernel: &UnitKQuantMicrokernel) -> KQuantTile {
        KQuantTile {
            bm: self.bm,
            bn: self.bn,
            bk: self.bk,
            tm: microkernel.tm,
            tn: microkernel.tn,
        }
    }
}

impl core::fmt::Display for CubeKQuantMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-kquant {}x{}x{} unit={}",
            self.bm, self.bn, self.bk, self.microkernel
        )
    }
}

impl Routine for CubeKQuantMatmulRoutine {
    type Problem = KQuantMatmulRoutineProblem;
    type Microkernel = UnitKQuantMicrokernel;
    type Settings = CubeKQuantMatmulRoutineSettings;
    type Blueprint = KQuantMatmulBlueprint;
    type Partitioning = KQuantPartitioning;

    /// The default, then larger boxes for long prompts, whose every box of the blocks is decoded
    /// for fewer boxes of rows, then smaller ones for short prompts, which a box of many rows
    /// would mostly leave idle, each with columns enough to keep a cube's units busy.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        use UnitKQuantMicrokernelSettings as Unit;
        vec![
            Self::Settings::DEFAULT,
            Self::Settings::new(Unit::FOUR_BY_EIGHT, 64, 128, 32),
            Self::Settings::new(Unit::EIGHT_BY_EIGHT, 128, 128, 16),
            Self::Settings::new(Unit::EIGHT_BY_EIGHT, 64, 128, 32),
            Self::Settings::new(Unit::FOUR_BY_FOUR, 64, 64, 32),
            Self::Settings::new(Unit::FOUR_BY_EIGHT, 32, 128, 32),
            Self::Settings::new(Unit::FOUR_BY_FOUR, 16, 128, 32),
            Self::Settings::new(Unit::FOUR_BY_FOUR, 8, 128, 64),
            Self::Settings::new(Unit::FOUR_BY_FOUR, 4, 128, 64),
            Self::Settings::SMALL,
        ]
    }

    /// Nothing of its own: it binds every operand at a line of four.
    fn vectorize(
        microkernel: &UnitKQuantMicrokernel,
        _: &KQuantPartitioning,
        vectorization: &mut Vectorization<KQuantOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// What the problem asks for; the routine counts nothing finer yet.
    fn estimate(
        problem: &KQuantMatmulRoutineProblem,
        _blueprint: &KQuantMatmulBlueprint,
        _grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        estimate.demand = Some(problem.demand());
    }

    /// A cube of the setting's units, as planes of the width the device dispatches (or the cube's
    /// units, where fewer), its box's stage of either operand in its shared memory.
    fn prepare(
        hw: &Hardware,
        problem: &KQuantMatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let item = KQuantWorkItem {
            format: problem.format,
            element: problem.element,
        };
        let microkernel = UnitKQuantMicrokernel::best(hw, &item, &settings.microkernel)?;
        let tile = settings.tile(&microkernel);
        let whole = [tile.bm, tile.bn, tile.bk]
            .iter()
            .all(|size| *size > 0 && size.is_multiple_of(4))
            && tile.bm.is_multiple_of(tile.tm)
            && tile.bn.is_multiple_of(tile.tn)
            && QK_K.is_multiple_of(tile.bk);
        if !whole {
            return Err(KQUANT_TILE_UNWHOLE);
        }
        let plane_width = KQuantPartitioning::plane_width(&tile, hw.dispatch_plane_size() as usize);
        let partitioning = KQuantPartitioning::new(problem.space(), &tile, plane_width);
        let cube = CubeResources {
            plane_width: plane_width as u32,
            shared_memory: tile.shared_memory(),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        if grid.launch.units_per_cube() as usize != tile.units() {
            return Breakable::broken(GRID_HOLDS_THE_UNITS);
        }
        let blueprint = KQuantMatmulBlueprint {
            format: problem.format,
            tile,
        };
        Ok((blueprint, grid))
    }
}

impl KQuantMatmulRoutine for CubeKQuantMatmulRoutine {
    fn dispatch(
        &self,
        tensors: &KQuantMatmulTensors,
        blueprint: KQuantMatmulBlueprint,
        grid: Grid,
    ) {
        let problem = tensors.problem();
        let width = KQuantMatmulBlueprint::WIDTH;
        // SAFETY: the operands were checked ([`KQuantMatmulTensors::problem_of`]): the
        // activations are dense `[m, k]` rows starting on a line of four, `k` whole blocks, so a
        // line read at `(row, 4 q)` for `row < m` and `4 q < k` is inside them; the blocks are
        // the `n × k` matrix's words, read only for rows `< n` at a block `< k / 256`; the output
        // is dense `[m, n]`, `n` whole lines, written only at rows `< m` and lines `< n / 4`.
        // Every index into either stage is below its comptime length.
        unsafe {
            cube_kquant_matmul_kernel::launch_unchecked(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                width,
                width,
                tensors.lhs().binding().clone().into_tensor_arg(),
                tensors.blocks().binding().clone().into_tensor_arg(),
                tensors.out().clone().binding().into_tensor_arg(),
                problem.m as u32,
                problem.n as u32,
                problem.k as u32,
                blueprint,
                problem.element,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::KQuantFormat;
    use cubecl::CubeCount;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn problem(m: usize, n: usize, k: usize) -> KQuantMatmulRoutineProblem {
        KQuantMatmulRoutineProblem {
            m,
            n,
            k,
            format: KQuantFormat::Q4K,
            element: F16,
        }
    }

    /// A Voxtral prompt's 385 rows by a 3072-column projection take seven boxes of rows by
    /// twenty-four of columns at the default, 256 units a cube in planes of 32 on RDNA.
    #[test]
    fn a_prompt_takes_a_cube_a_box() {
        let hw = devices::rdna_range();
        let (blueprint, grid) = CubeKQuantMatmulRoutine::prepare(
            &hw,
            &problem(385, 3072, 3072),
            &CubeKQuantMatmulRoutineSettings::DEFAULT,
        )
        .unwrap();
        assert_eq!(blueprint.tile.units(), 256);
        assert_eq!(grid.launch.units_per_cube(), 256);
        assert!(
            matches!(grid.launch.cube_count, CubeCount::Static(24, 7, 1)),
            "{:?}",
            grid.launch.cube_count
        );
        assert!(grid.shared_memory <= 48 * 1024);
    }

    /// Every setting prepares on every device a dev machine cannot show, and stays within
    /// NVIDIA's 48 KiB of shared memory under Vulkan; on a device of 16 KiB a cube, a setting may
    /// decline for its shared memory alone, and the default, the floor, still prepares.
    #[test]
    fn every_device_prepares_every_setting() {
        for hw in [
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::h100(),
            devices::rtx_pro_6000(),
            devices::wgpu_no_subgroups(),
        ] {
            for settings in CubeKQuantMatmulRoutine::settings(&hw) {
                for (m, n, k) in [(2, 1024, 1024), (385, 3072, 8192), (4000, 131072, 3072)] {
                    match CubeKQuantMatmulRoutine::prepare(&hw, &problem(m, n, k), &settings) {
                        Ok((blueprint, grid)) => {
                            assert_eq!(
                                grid.launch.units_per_cube() as usize,
                                blueprint.tile.units()
                            );
                            assert!(grid.shared_memory <= 48 * 1024, "{settings}");
                        }
                        Err(Decline::SharedMemoryPastDevice { .. })
                            if settings != CubeKQuantMatmulRoutineSettings::DEFAULT => {}
                        Err(why) => panic!("{settings} {m}x{n}x{k}: {why}"),
                    }
                }
            }
        }
    }
}
