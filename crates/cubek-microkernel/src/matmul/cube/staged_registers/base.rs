use super::CubeStagedRegistersMatmulMicrokernelSettings;
use super::microkernel::CubeStagedRegistersMatmulResolved;
use crate::matmul::cube::staged::STAGE_ALIGNMENT_BYTES;
use crate::matmul::cube::{MatmulCubeSpace, MatmulPlaneLayout};
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use crate::matmul::{
    MatmulDimensions, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRows, MatmulStage,
    MatmulStagingCount, MatmulStatement, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::stage::{Pipelining, RingRoom, StagedOperands};
use cubecl::tile::{Levels, StageStorage};
use cubek_std::Hardware;
use cubek_std::layout::BindingOrder;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, OperandSource, RingLayout,
    StageLayout, StagedOperand, UnitWork,
};

/// A box of the output one cube owns, staged a step of `K` at a time for its units: the cube
/// stages the box's rows of the lhs and columns of the rhs in shared memory, and every unit of
/// every plane contracts a block of the box out of each stage in its own registers, with the
/// device's vector arithmetic ([`UnitRegistersMatmulMicrokernel`]).
///
/// The cube staged matmul for a product no plane contracts with a matrix instruction: the
/// [`CubeStagedMatmulMicrokernel`](crate::matmul::cube::CubeStagedMatmulMicrokernel)'s planes contract
/// fragments of one, and where the device has none for the product, the unit routine left reads
/// both operands straight from global memory, each value of the rhs once for every block of rows.
/// Here each is read once a cube, and the units reuse it out of shared memory.
///
/// Its units issue no plane operation and share nothing but the stages the cube fills, which a
/// cube barrier orders, so a plane here is only a row of the cube's units: as many as its
/// settings' planes leave each of the cube's units, no more than the device dispatches together
/// ([`Hardware::unit_plane_width`]). The width the driver runs them at never changes what a unit
/// computes. A plane holds whole rows of its units along `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulMicrokernel {
    /// What each unit runs on every step of `K` of the stage: its block, and the order it reads
    /// each operand in.
    unit: UnitRegistersMatmulMicrokernel,
    /// A plane's units along `m` and `n`.
    units: MatmulPlaneLayout,
    /// The cube's planes along `m` and `n`.
    planes: MatmulPlaneLayout,
    /// Steps of the unit's block along `K` one stage holds.
    steps: NonZeroUsize,
    /// Stages in flight while its units contract one, that one included.
    pipelining: Pipelining,
    /// How a stage lays out its rows over the shared memory banks.
    stage_layout: StageLayout,
    /// Whether a unit holds a run along `K` of a col rhs as one partial a lane, summed once as it
    /// drains ([`SoftwareMatmul::partials`](cubecl::tile::SoftwareMatmul::partials)).
    partials: bool,
    /// The room its ring is laid out in, as resolving counted the cube's shared memory in it.
    /// `None` until resolved ([`resolve`](Self::resolve)), and a kernel walks only a resolved
    /// microkernel.
    room: Option<RingRoom>,
}

/// A [`CubeStagedRegistersMatmulMicrokernel`] resolved against its box
/// ([`resolve`](CubeStagedRegistersMatmulMicrokernel::resolve)), and what resolving decided: the
/// walk its kernel runs, how its stages hold their cells, the width of its planes and the bytes of
/// shared memory one cube holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedRegistersMatmulResolution {
    /// The microkernel, its room counted: what a routine estimates.
    pub microkernel: CubeStagedRegistersMatmulMicrokernel,
    /// What its kernel runs.
    pub walk: CubeStagedRegistersMatmulResolved,
    /// How its stages hold their cells.
    pub storage: StageStorage,
    /// Units of each of its planes, which its launch's plane width must match.
    pub plane_width: u32,
    /// Bytes of shared memory one cube holds: its stages alone.
    pub shared_memory_bytes: usize,
}

impl CubeStagedRegistersMatmulMicrokernel {
    /// What a work item holding every row whole is declined with: a cube owns a box of the rows.
    pub const WHOLE_ROWS: Decline = Decline::Unserved {
        why: "the staged register microkernel owns a box of the rows, never every row whole",
    };

    /// What a packed work item is declined with: it stages plain inputs as they lie.
    pub const PACKED: Decline = Decline::Unserved {
        why: "the staged register microkernel stages plain inputs as they lie; a packed one runs on the packed routines",
    };

    /// The units of a plane at `settings` on `hw`, along `m` and `n`: the plane as wide as
    /// [`Hardware::unit_plane_width`] makes one beside the settings' other planes, its units
    /// along `n` the settings', the rest along `m`. `None` where that width holds no whole row
    /// of them, as a CPU's plane of one unit holds none of more than one.
    pub fn plane_units(
        hw: &Hardware,
        settings: &CubeStagedRegistersMatmulMicrokernelSettings,
    ) -> Option<MatmulPlaneLayout> {
        let width = hw.unit_plane_width(settings.planes.count()) as usize;
        let along_n = settings.units_along_n.get();
        (width >= along_n && width.is_multiple_of(along_n))
            .then(|| MatmulPlaneLayout::new(width / along_n, along_n))
    }

    /// The levels inside one cube's box: a unit's block, walked `steps` deep through a stage,
    /// dealt to a plane's units, then to the cube's planes, the whole walked a stage at a time
    /// through all of `K`.
    pub fn tiling(&self) -> Levels {
        let block = self.unit.step_tiling();
        let MatmulDimensions { m, n, k } = self.unit.dimensions();
        block
            .walk(&[(k, self.steps.get())])
            .units(&[(m, self.units.along_m.get()), (n, self.units.along_n.get())])
            .planes(&[
                (m, self.planes.along_m.get()),
                (n, self.planes.along_n.get()),
            ])
            .walk_every(&[k])
    }

    /// What each unit runs on every step of `K` of the stage.
    pub fn unit(&self) -> &UnitRegistersMatmulMicrokernel {
        &self.unit
    }

    /// A plane's units along `m` and `n`.
    pub fn units(&self) -> MatmulPlaneLayout {
        self.units
    }

    /// The cube's planes along `m` and `n`.
    pub fn planes(&self) -> MatmulPlaneLayout {
        self.planes
    }

    /// Stages in flight while its units contract one, that one included.
    pub fn pipelining(&self) -> Pipelining {
        self.pipelining
    }

    /// The room its ring is laid out in, once resolved ([`resolve`](Self::resolve)).
    pub fn room(&self) -> Option<RingRoom> {
        self.room
    }

    /// The order its units read each operand in: the unit microkernel's.
    fn orders(&self) -> MatmulOperands<BindingOrder> {
        self.unit.statement().orders
    }

    /// The cube's units along `m` and `n`.
    pub fn cube_units(&self) -> [usize; 2] {
        [
            self.units.along_m.get() * self.planes.along_m.get(),
            self.units.along_n.get() * self.planes.along_n.get(),
        ]
    }

    /// Units one plane holds: the width it is launched at.
    pub fn plane_width(&self) -> u32 {
        self.units.count() as u32
    }

    /// The stage one step of its walk through `K` holds, in the space `cube_space` its cube
    /// covers: the box, a stage of `K` deep.
    pub fn stage(&self, cube_space: &MatmulCubeSpace) -> MatmulStage {
        let walked = cube_space.dimensions_kind.walked();
        let mut enclosing = cube_space.space.clone();
        for level in self.tiling().build() {
            let tile = level.child(&enclosing);
            if level.coverage() == cubecl::tile::space::Coverage::Walk
                && level.tile(walked).is_some()
            {
                return MatmulStage::new(tile, cube_space.dimensions_kind.stage_dimensions());
            }
            enclosing = tile;
        }
        unreachable!("a staged cube's tiling walks `K`")
    }

    /// How a stage over `stage` holds its cells, as its layout says.
    pub fn stage_storage(&self, stage: &MatmulStage) -> StageStorage {
        let MatmulDimensions { m, n, k } = stage.dimensions();
        let tile = stage
            .beside()
            .map(|dimension| (dimension, 1))
            .chain([m, n, k].map(|dimension| (dimension, stage.extent(dimension))))
            .collect();
        self.stage_layout.storage(stage.space(), tile)
    }

    /// The operands one stage over `stage` holds of `item`, each copied as it lies by the units.
    fn staged_operands(&self, item: &MatmulWorkItem, stage: &MatmulStage) -> Vec<StagedOperand> {
        stage.operands(
            StagedOperands::Both,
            item.elements,
            self.orders(),
            MatmulOperands::AS_BOUND,
            MatmulOperands::all(None),
        )
    }

    /// The software matmul each unit's sum opens as.
    pub fn software_matmul(&self) -> cubecl::tile::SoftwareMatmul {
        match self.partials {
            true => self.unit.drained_software_matmul(),
            false => self.unit.software_matmul(),
        }
    }

    /// Whether its partials change what it builds: they hold a run along `K` of a col rhs, read
    /// in buffer order down `K`, and a row rhs has none.
    pub fn partials_apply(&self) -> bool {
        self.orders().rhs == BindingOrder::InBufferOrder
    }

    /// This microkernel as `hw` runs it for `item` in the box `cube_space`: how its stages hold
    /// their cells, the room its ring is laid out in and the bytes of shared memory a cube holds,
    /// its stages alone: each unit drains its own block out of its registers.
    pub fn resolve(
        self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
    ) -> CubeStagedRegistersMatmulResolution {
        let stage = self.stage(cube_space);
        let storage = self.stage_storage(&stage);
        let operands = self.staged_operands(item, &stage);
        let stage_bytes = operands
            .iter()
            .map(|operand| {
                operand
                    .bytes(hw, OperandSource::Direct, &storage)
                    .next_multiple_of(STAGE_ALIGNMENT_BYTES)
            })
            .sum();
        let room = RingRoom {
            stage_bytes,
            budget_bytes: hw.shared_memory_budget(),
        };
        let fill = StagedOperand::ring_fill(&operands);
        let bytes = RingLayout::new(room, self.pipelining, fill).bytes();
        let microkernel = Self {
            room: Some(room),
            ..self
        };
        CubeStagedRegistersMatmulResolution {
            walk: CubeStagedRegistersMatmulResolved::new(&microkernel, room),
            plane_width: microkernel.plane_width(),
            microkernel,
            storage,
            shared_memory_bytes: bytes,
        }
    }
}

impl core::fmt::Display for CubeStagedRegistersMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} units={}x{} {} steps={} stages={}{}",
            self.unit,
            self.units.along_m,
            self.units.along_n,
            self.planes,
            self.steps,
            self.pipelining.stage_count(),
            self.stage_layout,
        )?;
        if self.partials {
            write!(f, " partials")?;
        }
        Ok(())
    }
}

impl Microkernel for CubeStagedRegistersMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = CubeStagedRegistersMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = MatmulCubeSpace;

    const DECLINE: &'static str = "the staged register microkernel runs no unit block of these settings on this device: a plane it launches holds whole rows of the settings' units along n, beside the settings' other planes in a cube the device spawns";

    /// The default, then the boxes that with it come within 2% of the best of a wider race, on
    /// every product it was measured on: `f16` projections of 64 to 512 rows, `n` and `k` of 1024
    /// to 4096, on an RDNA2 GPU under Vulkan (a BC-250, planes of 64), against an rhs laid along
    /// `K` (a weight stored `[out, in]`) and along `n` (`[in, out]`). Taller blocks two stages in
    /// flight, which won the most products of a col rhs; the default with a col rhs's partials,
    /// which won most of those whose `k` is 2048 or 4096; wider blocks one stage at a time, twice
    /// as deep a stage, which won the largest products of a row rhs. The race also held the
    /// default's block one stage at a time, twice as deep, on half the units along `n` and on
    /// four planes along `m`, taller blocks one stage at a time and on four planes along `n`, and
    /// wider and larger blocks one stage at a time: none of those beats the best of these four by
    /// more than 2% on any product.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        let lead = Self::Settings::DEFAULT;
        vec![
            lead,
            lead.block(8, 4),
            lead.with_partials(),
            lead.block(4, 8).steps(4).pipelined(Pipelining::SINGLE),
        ]
    }

    /// An item of plain inputs, float or integer, along matmul's own dimensions, its rows
    /// tiled. Which items its routine leaves to a matrix instruction is the routine's.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        MatmulCubeSpace::admits(item)?;
        if item.blocks.is_some() {
            return Err(Self::PACKED);
        }
        match item.rows {
            MatmulRows::Tiled => Ok(()),
            MatmulRows::Whole(_) => Err(Self::WHOLE_ROWS),
        }
    }

    /// The unit microkernel at the settings' block, on planes of the units
    /// [`plane_units`](Self::plane_units) lays out, where it lays out any. It asks nothing else
    /// of the hardware.
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let units = Self::plane_units(hw, settings);
        units.into_iter().flat_map(move |units| {
            UnitRegistersMatmulMicrokernel::candidates(hw, item, &settings.block).map(move |unit| {
                Self {
                    unit,
                    units,
                    planes: settings.planes,
                    steps: settings.steps,
                    pipelining: settings.pipelining,
                    stage_layout: settings.stage_layout,
                    partials: settings.partials,
                    room: None,
                }
            })
        })
    }

    /// Its ring reads both operands out of their tiles a stage at a time, in stretches of the
    /// stage's extent along each one's contiguous dimension; its units then read their blocks out
    /// of the stage as the unit microkernel reads them.
    fn vectorize(
        &self,
        cube_space: &MatmulCubeSpace,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        let stage = self.stage(cube_space);
        for run in stage.runs(StagedOperands::Both, self.orders()) {
            vectorization.require(run);
        }
        self.unit.vectorize(&(), vectorization);
    }

    /// Its ring, staging a step of `K` at a time for all its units, each operand read once a
    /// cube, and its units writing their blocks out of their registers. Every unit reads its
    /// block's rows and columns of each stage out of shared memory. Its units' work is the unit
    /// microkernel's.
    ///
    /// # Panics
    ///
    /// Where the microkernel is not resolved: its ring's room is counted as it was resolved.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let stage = self.stage(cube_space);
        let operands = self.staged_operands(item, &stage);
        let room = self
            .room
            .expect("a microkernel should be estimated only once resolved");
        let ring = room.layout(self.pipelining, StagedOperand::ring_fill(&operands));
        let out_run = match self.orders().rhs {
            BindingOrder::InBufferOrder => 1,
            BindingOrder::Stated => self.unit.block().columns.get(),
        };
        let staging =
            MatmulStagingCount::new(&cube_space.space, &stage, self.orders(), ring, out_run);
        estimate.staging = Some(staging.staging(item, &cube_space.space));
        let boxes = staging.boxes(&cube_space.space);
        let [units_m, units_n] = self.cube_units();
        let size = |operand: MatmulOperand| item.elements.get(operand).size() as u64;
        if let Some(staged) = estimate.staging.as_mut() {
            let (lhs, rhs) = (
                boxes.lhs * size(MatmulOperand::Lhs),
                boxes.rhs * size(MatmulOperand::Rhs),
            );
            staged.shared_writes = lhs + rhs;
            staged.shared_reads = units_n as u64 * lhs + units_m as u64 * rhs;
        }
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.unit.registers_per_unit(item),
        });
    }
}

impl MatmulMicrokernel for CubeStagedRegistersMatmulMicrokernel {
    /// Its tiling is the levels inside one cube's box ([`tiling`](Self::tiling)); it binds each
    /// operand in the order its units read it, and its units fill its stages.
    fn statement(&self) -> MatmulStatement {
        MatmulStatement::new(self.tiling(), self.orders())
    }
}
