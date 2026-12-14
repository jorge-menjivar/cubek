use super::kernel::cube_staged_units_matmul_kernel;
use crate::kernels::{
    CUBE_STRIPS, MATMUL_GROUPED_ROWS_UNREAD, MatmulBinding, MatmulBlueprint, MatmulOutput,
    MatmulPartitioning, MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView,
    cube_order_name,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, DestinationLaunch, VectorRequirement, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::{BaseRegion, Launcher, Space, StageStorage, TileTensorLaunch, VectorRegion};
use cubek_microkernel::matmul::cube::{
    CubeStagedUnitsMicrokernel, CubeStagedUnitsMicrokernelSettings,
};
use cubek_microkernel::matmul::unit::UnitRegistersMicrokernelSettings;
use cubek_microkernel::matmul::{
    MatmulDimensions, MatmulMicrokernel, MatmulOperand, MatmulRowsKind,
};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// `out = lhs · rhs` with every cube owning a box of the output, staged in shared memory a step of
/// `K` at a time, and every unit of the cube summing a block of the box out of each stage in its
/// own registers ([`CubeStagedUnitsMicrokernel`]).
///
/// The staged product of a device whose planes run no matrix instruction: one that offers none,
/// as an RDNA2 GPU under Vulkan, or one whose plane width the driver picks at run time, which a
/// matrix instruction's fragments are laid out for. There the cube staged routine refuses every
/// float product, and the unit routine left reads both operands straight from global memory, each
/// value of the rhs once for every block of rows; here each is read once a cube. Its units issue
/// no plane operation, so it lists its settings only on such a device
/// ([`runs_no_plane_instruction`](Self::runs_no_plane_instruction)): where a plane runs a matrix
/// instruction the cube staged routine stages the same boxes for it.
///
/// The cubes cover the output, one batch each.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedUnitsMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedUnitsMatmulRoutineSettings {
    pub microkernel: CubeStagedUnitsMicrokernelSettings,
    /// The order the cubes take their boxes in.
    pub cube_order: CubeOrder,
}

impl CubeStagedUnitsMatmulRoutineSettings {
    pub const DEFAULT: Self = Self {
        microkernel: CubeStagedUnitsMicrokernelSettings::DEFAULT,
        cube_order: CubeOrder::RowMajor,
    };

    /// `microkernel`'s settings, its cubes in the grid's order.
    pub const fn on_grid(microkernel: CubeStagedUnitsMicrokernelSettings) -> Self {
        Self {
            microkernel,
            cube_order: CubeOrder::RowMajor,
        }
    }

    /// These settings, each unit's block one `region`: its rows and columns, and a step of `K`
    /// as deep as the region.
    fn counting(&self, region: &BaseRegion) -> Self {
        let along = |dimension| {
            NonZeroUsize::new(region.along(dimension)).expect("a region should reach a value")
        };
        Self {
            microkernel: CubeStagedUnitsMicrokernelSettings {
                block: UnitRegistersMicrokernelSettings {
                    rows: along(M),
                    columns: along(N),
                    depth: along(K),
                },
                ..self.microkernel
            },
            ..*self
        }
    }
}

impl core::fmt::Display for CubeStagedUnitsMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-units-matmul {}{}",
            self.microkernel,
            cube_order_name(self.cube_order)
        )
    }
}

pub type CubeStagedUnitsMatmulRoutineBlueprint =
    MatmulBlueprint<CubeStagedUnitsMicrokernel, StageStorage>;

impl CubeStagedUnitsMatmulRoutine {
    /// Whether `hw`'s planes run no matrix instruction: it offers none, or commits to no plane
    /// width, which a fragment's cells are laid out over. Where they run one, the cube staged
    /// routine stages the same boxes for its planes' fragments.
    pub fn runs_no_plane_instruction(hw: &Hardware) -> bool {
        !hw.offers_matrix_instruction() || hw.plane_dim().is_err()
    }

    /// The vector region of `problem`, over `space`, on `hw` read as `microkernel`'s units read
    /// it: each input a register at once, or the widest read below it that its buffer admits and
    /// that divides the problem, along the dimension it is bound innermost along.
    fn vector_region(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        space: &Space,
        microkernel: &CubeStagedUnitsMicrokernel,
    ) -> VectorRegion {
        let orders = microkernel.orders();
        let mut vectorization = Vectorization::new();
        problem.require_reads(orders, &mut vectorization);
        vectorization.require(microkernel.unit.lined());
        for operand in MatmulOperand::ALL {
            vectorization.require(VectorRequirement::masked(
                operand,
                space,
                MatmulDimensions::MNK.of(orders.innermost(operand)),
            ));
        }
        VectorRegion::new(MatmulOperand::INPUTS.map(|input| {
            let read = vectorization.width(input, |operand| {
                hw.register_values(problem.elements.get(operand))
            });
            Space::new(&[(MatmulDimensions::MNK.of(orders.innermost(input)), read)])
        }))
    }

    /// The boxes a cube stages, each listed once: the default, then larger blocks, which reuse
    /// each value a unit reads out of shared memory more, on as many units; boxes of more planes;
    /// deeper stages; and a second stage in flight.
    fn listed() -> Vec<CubeStagedUnitsMicrokernelSettings> {
        use cubecl::tile::stage::Pipelining;
        let lead = CubeStagedUnitsMicrokernelSettings::DEFAULT;
        let double = Pipelining::DOUBLE;
        let mut listed = Vec::new();
        let shapes = [
            lead,
            lead.block(4, 8),
            lead.block(8, 4),
            lead.block(8, 8),
            lead.on_planes(4, 1),
            lead.on_planes(2, 4),
            lead.on_planes(4, 2),
            lead.block(4, 8).on_planes(4, 1),
            lead.block(8, 4).on_planes(1, 4),
            lead.steps(4),
            lead.block(4, 8).steps(4),
            lead.units_along_n(16),
            lead.units_along_n(4),
            lead.pipelined(double),
            lead.block(4, 8).pipelined(double),
            lead.block(8, 8).pipelined(double),
            lead.with_partials(),
            lead.laid(cubek_std::microkernel::StageLayout::PaddedRows),
        ];
        for settings in shapes {
            if !listed.contains(&settings) {
                listed.push(settings);
            }
        }
        listed
    }
}

impl Routine for CubeStagedUnitsMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedUnitsMicrokernel;
    type Settings = CubeStagedUnitsMatmulRoutineSettings;
    type Blueprint = CubeStagedUnitsMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its boxes, each with its cubes in the grid's order, then the default in strips along `m`
    /// and `n`, those whose units along `n` fill whole rows of a plane of the width the device
    /// dispatches: none on a CPU, whose planes are one unit; and none at all on a device whose
    /// planes run a matrix instruction
    /// ([`runs_no_plane_instruction`](CubeStagedUnitsMatmulRoutine::runs_no_plane_instruction)).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        if !CubeStagedUnitsMatmulRoutine::runs_no_plane_instruction(hw) {
            return Vec::new();
        }
        let width = hw.dispatch_plane_size() as usize;
        let fits = |settings: &Self::Settings| {
            let along_n = settings.microkernel.units_along_n.get();
            width >= along_n && width.is_multiple_of(along_n)
        };
        let strips = CUBE_STRIPS.map(|cube_order| Self::Settings {
            cube_order,
            ..Self::Settings::DEFAULT
        });
        CubeStagedUnitsMatmulRoutine::listed()
            .into_iter()
            .map(Self::Settings::on_grid)
            .chain(strips)
            .filter(fits)
            .collect()
    }

    /// Nothing of its own: it walks the cubes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeStagedUnitsMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    /// Nothing of its own: it distributes the cubes, and its microkernel walks the whole of every
    /// cube's box.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeStagedUnitsMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let item = MatmulView::new(problem, CubeStagedUnitsMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item();
        blueprint.microkernel.estimate(
            &item,
            &blueprint.partitioning.cube_space(),
            grid.planes(),
            estimate,
        );
    }

    /// One cube a box of the output, its planes as wide as the device dispatches, each unit's
    /// block a whole number of its reads of each input.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_plain()?;
        if problem.grouped_rows().is_some() {
            return Err(MATMUL_GROUPED_ROWS_UNREAD);
        }
        let view = MatmulView::new(problem, CubeStagedUnitsMatmulRoutine::ROWS_KIND)?;
        let item = view.work_item();
        let microkernel = CubeStagedUnitsMicrokernel::best(hw, &item, &settings.microkernel)?;
        let settings = settings.counting(&BaseRegion::new(
            &CubeStagedUnitsMatmulRoutine::vector_region(hw, problem, &view.space(), &microkernel),
            microkernel.unit.region(),
        ));
        let microkernel = CubeStagedUnitsMicrokernel::best(hw, &item, &settings.microkernel)?;
        let partitioning = view.partitioning(
            microkernel.tiling(),
            &[item.dimensions.m, item.dimensions.n],
            settings.cube_order,
            MatmulView::ONE_CUBE_A_BOX,
        );
        let resolved = microkernel.resolve(hw, &item, &partitioning.cube_space());
        let cube = CubeResources {
            plane_width: resolved.microkernel.plane_width(),
            shared_memory: resolved.shared_memory_bytes,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&resolved.microkernel, &partitioning, &mut vectorization);
        let blueprint = MatmulBlueprint::new(
            hw,
            problem,
            resolved.microkernel,
            partitioning,
            vectorization,
            resolved.storage,
        );
        Ok((blueprint, grid))
    }
}

impl MatmulRoutine<CubeStagedUnitsMicrokernel, StageStorage> for CubeStagedUnitsMatmulRoutine {
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = ();

    fn bind_extras<Out: MatmulOutput>(
        &self,
        _: &MatmulTensors<Out>,
        _: &Launcher,
        _: &CubeStagedUnitsMatmulRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        &self,
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        _: (),
        blueprint: CubeStagedUnitsMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let [sum, _, _, out] = tensors.work_item().kernel_elements();
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Its shared memory is its ring's, laid out in the room `prepare` counted.
        unsafe {
            cube_staged_units_matmul_kernel::launch_unchecked::<O>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.widths.out,
                binding.lhs,
                binding.rhs,
                O::arg(binding.out),
                binding.launcher.partitioning_arg(),
                blueprint.microkernel.walk(),
                blueprint.shared_memory,
                [sum, out],
            );
        }
    }
}
