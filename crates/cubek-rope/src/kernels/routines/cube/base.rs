use super::kernel::cube_rope_kernel;
use crate::kernels::{
    RopeBinding, RopeBlueprint, RopePartitioning, RopeRoutine, RopeRoutineProblem, RopeTensors,
};
use core::num::NonZeroUsize;
use cubecl::tile::Levels;
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_microkernel::rope::cube::{CubeRopeMicrokernel, CubeRopeMicrokernelSettings};
use cubek_microkernel::rope::{D, H, L, RopeOperand};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// The rotation with every row taken by a group of units, a cube holding several groups side by
/// side, each a head of its own at one position. It asks nothing of the hardware, so it runs
/// everywhere: this kind's floor.
///
/// Each group reads its row where it lies, its units in turns along it, the line of either table
/// each pair takes beside it, and writes the row's lines; no unit waits on another. The heads of
/// a cube share their position, so its groups read the same row of the tables.
///
/// Where the rows are RMS-normalized first, a group's units hold the lines they read while the
/// group sums their squares, by plane instructions where the device commits to a plane width, else
/// through the cube's shared memory, then scale, weigh and turn them: the norm and the rotation in
/// one launch, the row read once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeRopeRoutine;

/// What a [`CubeRopeRoutine`] launch is measured at: its microkernel's group, and how many of its
/// groups a cube holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRopeRoutineSettings {
    pub microkernel: CubeRopeMicrokernelSettings,
    /// Groups a cube holds, a head each: a target, fewer where the cube's units or the heads run
    /// out.
    pub groups: NonZeroUsize,
}

impl CubeRopeRoutineSettings {
    /// Up to sixteen heads a cube, a row over as many units as it has slots: a decode step's
    /// query heads in one cube.
    pub const DEFAULT: Self = Self::new(CubeRopeMicrokernelSettings::DEFAULT, 16);

    /// `microkernel`'s groups, `groups` a cube.
    ///
    /// # Panics
    ///
    /// Where `groups` is zero.
    pub const fn new(microkernel: CubeRopeMicrokernelSettings, groups: usize) -> Self {
        Self {
            microkernel,
            groups: NonZeroUsize::new(groups).expect("a cube holds a group"),
        }
    }

    /// Groups a cube of `microkernel`'s groups holds on `hw` for `problem`: the target, as many as
    /// the cube's units allow, and no more than the heads.
    fn groups_of(
        &self,
        hw: &Hardware,
        microkernel: &CubeRopeMicrokernel,
        problem: &RopeRoutineProblem,
    ) -> usize {
        let hardware = &hw.properties.hardware;
        self.groups
            .get()
            .min((hardware.max_units_per_cube as usize / microkernel.units()).max(1))
            .min(problem.heads.max(1))
    }
}

impl core::fmt::Display for CubeRopeRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "cube-rope {} groups={}", self.microkernel, self.groups)
    }
}

pub type CubeRopeRoutineBlueprint = RopeBlueprint<CubeRopeMicrokernel>;

impl Routine for CubeRopeRoutine {
    type Problem = RopeRoutineProblem;
    type Microkernel = CubeRopeMicrokernel;
    type Settings = CubeRopeRoutineSettings;
    type Blueprint = CubeRopeRoutineBlueprint;
    type Partitioning = RopePartitioning;

    /// The default, then fewer heads a cube, which spreads a decode step's few heads over more
    /// cubes; then smaller groups, a prompt's many rows with several slots a unit; and last one
    /// unit a row alone in its cube, the fewest units a launch wakes.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        use CubeRopeMicrokernelSettings as Group;
        vec![
            Self::Settings::DEFAULT,
            Self::Settings::new(Group::DEFAULT, 4),
            Self::Settings::new(Group::DEFAULT, 1),
            Self::Settings::new(Group::FOUR, 16),
            Self::Settings::new(Group::ALONE, 64),
            Self::Settings::new(Group::ALONE, 1),
        ]
    }

    /// Nothing of its own: it walks cubes and groups, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeRopeMicrokernel,
        _: &RopePartitioning,
        vectorization: &mut Vectorization<RopeOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    /// Each cube reads its groups' rows once, straight from global memory, the row of either table
    /// once, and writes the rows once. Then its microkernel, for the work.
    fn estimate(
        problem: &RopeRoutineProblem,
        blueprint: &CubeRopeRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(problem.cube_staging(&blueprint.partitioning.cube_box()));
        let item = problem.work_item_at_width(blueprint.width);
        blueprint
            .microkernel
            .estimate(&item, &(), grid.planes(), estimate);
    }

    /// A group is launched as the cube's `x`, its units the group's, and the groups along `y`, a
    /// head each. A group's units are a power of two, so a group within a plane is a run of its
    /// lanes and a larger one whole planes.
    fn prepare(
        hw: &Hardware,
        problem: &RopeRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        let item = problem.work_item_at_width(problem.widest_width(hw));
        let microkernel = CubeRopeMicrokernel::best(hw, &item, &settings.microkernel)?;
        let groups = settings.groups_of(hw, &microkernel, problem);
        let row = [(H, 1), (L, 1), (D, problem.dim)];
        let partitioning =
            RopePartitioning::new(problem.space(), Levels::leaf(&row).planes(&[(H, groups)]));
        let cube = CubeResources {
            plane_width: microkernel.units() as u32,
            shared_memory: groups * microkernel.shared_memory(),
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&microkernel, &partitioning, &mut vectorization);
        let blueprint = RopeBlueprint::new(hw, problem, microkernel, partitioning, vectorization);
        Ok((blueprint, grid))
    }
}

impl RopeRoutine<CubeRopeMicrokernel> for CubeRopeRoutine {
    fn dispatch(
        &self,
        tensors: &RopeTensors,
        binding: RopeBinding,
        blueprint: CubeRopeRoutineBlueprint,
        grid: Grid,
    ) {
        let problem = tensors.problem();
        let positions = tensors.positions();
        let groups = blueprint.partitioning.cube_box().extent(H);
        let norm = tensors.norm();
        // SAFETY: the rows and the output are bound through the launcher, which masks the reads
        // and writes of a tile the problem's edge cuts short, and the kernel indexes them only
        // through their tiles. A cube's box is one batch entry at one position, so only its heads
        // overhang: a last cube the heads do not fill walks groups past them. The tables are
        // dense, `[p, r / 2]`, bound at the width that divides `r / 2`, and every line read is on
        // the row a position names, clamped to the last; the positions are read at `[b or 0, l]`
        // for a row at `(b, l)`, which their shape holds and which no cube overhangs. A norm's
        // weight is dense, `[1, d]` or `[h, d]`, bound at the same width, which divides `d`, and
        // read on the row of the group's head clamped to the last (row `0` of a `[1, d]` weight),
        // so a group past the heads reads the last row, not past it; its shared memory is the
        // groups' slots, indexed by group and by unit or plane.
        unsafe {
            cube_rope_kernel::launch_unchecked(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.width,
                binding.input.arg(),
                binding.out.arg(),
                tensors.cos().binding().clone().into_tensor_arg(),
                tensors.sin().binding().clone().into_tensor_arg(),
                positions.binding().clone().into_tensor_arg(),
                norm.map(|norm| norm.weight.binding().clone().into_tensor_arg())
                    .into(),
                norm.map(|norm| norm.epsilon).into(),
                binding.launcher.partitioning_arg(),
                blueprint.microkernel,
                groups,
                [problem.element, positions.elem()],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::rope::RopePairing;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// A decode step's sixteen query heads fit one cube of the default, sixteen units a head at a
    /// line of four `f16`; its eight key heads take half of one. Normalized first, they still do,
    /// a group's squares summed in shared memory on a device of no committed plane width.
    #[test]
    fn a_decode_steps_heads_fit_one_cube() {
        let hw = devices::rdna_range();
        for (heads, groups, norm) in [(16, 16, false), (8, 8, false), (16, 16, true), (8, 8, true)]
        {
            let problem = RopeRoutineProblem::dense(heads, 1, 128, 128, F16, RopePairing::Halves)
                .normalized(norm);
            let (blueprint, grid) =
                CubeRopeRoutine::prepare(&hw, &problem, &CubeRopeRoutineSettings::DEFAULT).unwrap();
            assert_eq!(blueprint.width, 4);
            assert_eq!(blueprint.microkernel.units(), 16);
            let shared = match norm {
                true => groups * 16 * size_of::<f32>(),
                false => 0,
            };
            assert_eq!(blueprint.microkernel.shared_memory() * groups, shared);
            assert_eq!(blueprint.partitioning.cube_box().extent(H), groups);
            assert!(
                matches!(grid.launch.cube_count, cubecl::CubeCount::Static(1, 1, 1)),
                "{:?}",
                grid.launch.cube_count
            );
        }
    }
}
