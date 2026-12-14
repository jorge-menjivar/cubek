use crate::matmul::cube::{CubeStagedUnitsWalk, MatmulCubeSpace, MatmulPlaneLayout};
use crate::matmul::unit::{UnitRegistersMicrokernel, UnitRegistersMicrokernelSettings};
use crate::matmul::{
    MatmulDimensions, MatmulMicrokernel, MatmulOperand, MatmulOperands, MatmulRows, MatmulStage,
    MatmulStagingCount, MatmulWorkItem,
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
/// device's vector arithmetic ([`UnitRegistersMicrokernel`]).
///
/// The cube staged matmul for a device that offers no matrix instruction: the
/// [`CubeStagedMicrokernel`](crate::matmul::cube::CubeStagedMicrokernel)'s planes contract
/// fragments of one, and where the device has none, the unit routine left reads both operands
/// straight from global memory, each value of the rhs once for every block of rows. Here each is
/// read once a cube, and the units reuse it out of shared memory.
///
/// Its units issue no plane operation: a plane is the units the device dispatches together, as
/// many as it reports at most ([`Hardware::dispatch_plane_size`]), and they share nothing but the
/// stage the cube fills, so the width the driver picks at run time never changes what a unit
/// computes. A plane holds whole rows of its units along `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedUnitsMicrokernel {
    /// What each unit runs on every step of `K` of the stage: its block, and the order it reads
    /// each operand in.
    pub unit: UnitRegistersMicrokernel,
    /// A plane's units along `m` and `n`.
    pub units: MatmulPlaneLayout,
    /// The cube's planes along `m` and `n`.
    pub planes: MatmulPlaneLayout,
    /// Steps of the unit's block along `K` one stage holds.
    pub steps: NonZeroUsize,
    /// Stages in flight while its units contract one, that one included.
    pub pipelining: Pipelining,
    /// How a stage lays out its rows over the shared memory banks.
    pub stage_layout: StageLayout,
    /// Whether a unit holds a run along `K` of a col rhs as one partial a lane, summed once as it
    /// drains ([`SoftwareMatmul::partials`](cubecl::tile::SoftwareMatmul::partials)).
    pub partials: bool,
    /// The room its ring is laid out in, as resolving counted the cube's shared memory in it.
    /// `None` until resolved ([`resolve`](Self::resolve)), and a kernel walks only a resolved
    /// microkernel.
    pub room: Option<RingRoom>,
}

/// The settings of a [`CubeStagedUnitsMicrokernel`]: each unit's block, the units of a plane
/// along `n`, the cube's planes, how deep a stage is and how many are in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedUnitsMicrokernelSettings {
    /// The block one unit sums in its registers, and the depth of one of its steps.
    pub block: UnitRegistersMicrokernelSettings,
    /// A plane's units side by side along `n`; the rest of the plane's units lie along `m`.
    pub units_along_n: NonZeroUsize,
    /// The cube's planes along `m` and `n`.
    pub planes: MatmulPlaneLayout,
    /// Steps of the block along `K` one stage holds.
    pub steps: NonZeroUsize,
    /// Stages in flight while its units contract one, that one included.
    pub pipelining: Pipelining,
    /// How a stage lays out its rows over the shared memory banks: in order, or each row one
    /// chunk longer, so units reading the same column of neighbouring rows read other banks.
    pub stage_layout: StageLayout,
    /// Whether a unit holds a run along `K` of a col rhs as one partial a lane.
    pub partials: bool,
}

impl CubeStagedUnitsMicrokernelSettings {
    /// Blocks of four by four, eight units along `n`, four planes along `m`, a stage of two steps
    /// of `K`, one stage at a time: on a plane of 32 units a `64 × 32` box, on one of 64 `128 ×
    /// 32`.
    pub const DEFAULT: Self = Self {
        block: UnitRegistersMicrokernelSettings::DEFAULT,
        units_along_n: NonZeroUsize::new(8).unwrap(),
        planes: MatmulPlaneLayout::new(2, 2),
        steps: NonZeroUsize::new(2).unwrap(),
        pipelining: Pipelining::SINGLE,
        stage_layout: StageLayout::Strided,
        partials: false,
    };

    /// These settings, each unit's block `rows × columns`.
    pub const fn block(self, rows: usize, columns: usize) -> Self {
        Self {
            block: UnitRegistersMicrokernelSettings {
                rows: NonZeroUsize::new(rows).unwrap(),
                columns: NonZeroUsize::new(columns).unwrap(),
                ..self.block
            },
            ..self
        }
    }

    /// These settings, `units` units of a plane along `n`.
    pub const fn units_along_n(self, units: usize) -> Self {
        Self {
            units_along_n: NonZeroUsize::new(units).unwrap(),
            ..self
        }
    }

    /// These settings on `along_m × along_n` planes.
    pub const fn on_planes(self, along_m: usize, along_n: usize) -> Self {
        Self {
            planes: MatmulPlaneLayout::new(along_m, along_n),
            ..self
        }
    }

    /// These settings, a stage `steps` steps of the block deep.
    pub const fn steps(self, steps: usize) -> Self {
        Self {
            steps: NonZeroUsize::new(steps).unwrap(),
            ..self
        }
    }

    /// These settings, `pipelining` stages in flight.
    pub const fn pipelined(self, pipelining: Pipelining) -> Self {
        Self { pipelining, ..self }
    }

    /// These settings, a stage laid out as `stage_layout`.
    pub const fn laid(self, stage_layout: StageLayout) -> Self {
        Self {
            stage_layout,
            ..self
        }
    }

    /// These settings, a col rhs held a partial a lane.
    pub const fn with_partials(self) -> Self {
        Self {
            partials: true,
            ..self
        }
    }
}

impl core::fmt::Display for CubeStagedUnitsMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} units_along_n={} {} steps={} stages={}{}",
            self.block,
            self.units_along_n,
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

/// A [`CubeStagedUnitsMicrokernel`] resolved against its box ([`resolve`](CubeStagedUnitsMicrokernel::resolve)):
/// how its stages hold their cells, and the bytes of shared memory one cube holds.
#[derive(Debug, Clone)]
pub struct CubeStagedUnitsResolved {
    pub microkernel: CubeStagedUnitsMicrokernel,
    pub storage: StageStorage,
    pub shared_memory_bytes: usize,
}

impl CubeStagedUnitsMicrokernel {
    /// Bytes a stage of one operand starts on: what the tile rounds each one up to.
    const STAGE_ALIGNMENT_BYTES: usize = 128;

    /// What a work item holding every row whole is declined with: a cube owns a box of the rows.
    pub const WHOLE_ROWS: Decline = Decline::Unserved {
        why: "the staged unit microkernel owns a box of the rows, never every row whole",
    };

    /// What a packed work item is declined with: it stages float inputs as they lie.
    pub const PACKED: Decline = Decline::Unserved {
        why: "the staged unit microkernel stages float inputs as they lie; a packed one runs on the packed routines",
    };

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
            self.unit.orders,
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

    /// What its kernel reads of it.
    ///
    /// # Panics
    ///
    /// Where the microkernel is not resolved.
    pub fn walk(&self) -> CubeStagedUnitsWalk {
        CubeStagedUnitsWalk {
            block: self.software_matmul(),
            pipelining: self.pipelining,
            room: self
                .room
                .expect("a kernel should walk only a resolved microkernel"),
        }
    }

    /// This microkernel as `hw` runs it for `item` in the box `cube_space`: how its stages hold
    /// their cells, the room its ring is laid out in and the bytes of shared memory a cube holds,
    /// its stages alone: each unit drains its own block out of its registers.
    pub fn resolve(
        self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
    ) -> CubeStagedUnitsResolved {
        let stage = self.stage(cube_space);
        let storage = self.stage_storage(&stage);
        let operands = self.staged_operands(item, &stage);
        let stage_bytes = operands
            .iter()
            .map(|operand| {
                operand
                    .bytes(hw, OperandSource::Direct, &storage)
                    .next_multiple_of(Self::STAGE_ALIGNMENT_BYTES)
            })
            .sum();
        let room = RingRoom {
            stage_bytes,
            budget_bytes: hw.shared_memory_budget(),
        };
        let fill = StagedOperand::ring_fill(&operands);
        let bytes = RingLayout::new(room, self.pipelining, fill).bytes();
        CubeStagedUnitsResolved {
            microkernel: Self {
                room: Some(room),
                ..self
            },
            storage,
            shared_memory_bytes: bytes,
        }
    }
}

impl core::fmt::Display for CubeStagedUnitsMicrokernel {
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

impl Microkernel for CubeStagedUnitsMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = CubeStagedUnitsMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = MatmulCubeSpace;

    const DECLINE: &'static str = "the staged unit microkernel needs the plane width the device dispatches to hold whole rows of its units along n";

    /// The default, then a star around it, one knob at a time: the blocks, the units along `n`,
    /// the planes, the depth of a stage, a second stage in flight, padded rows and partials.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        let lead = Self::Settings::DEFAULT;
        let blocks =
            [(8, 4), (4, 8), (8, 8), (2, 4)].map(|(rows, columns)| lead.block(rows, columns));
        let units = [4, 16].map(|units| lead.units_along_n(units));
        let planes = [(4, 1), (1, 4), (4, 2), (2, 4)].map(|(m, n)| lead.on_planes(m, n));
        let steps = [1, 4].map(|steps| lead.steps(steps));
        let others = [
            lead.pipelined(Pipelining::DOUBLE),
            lead.laid(StageLayout::PaddedRows),
            lead.with_partials(),
        ];
        let mut listed = vec![lead];
        for settings in blocks
            .into_iter()
            .chain(units)
            .chain(planes)
            .chain(steps)
            .chain(others)
        {
            if !listed.contains(&settings) {
                listed.push(settings);
            }
        }
        listed
    }

    /// A float item along matmul's own dimensions, its rows tiled.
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

    /// The unit microkernel at the settings' block, on planes as wide as the device dispatches,
    /// where that width holds whole rows of the settings' units along `n`. It asks nothing else
    /// of the hardware.
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let width = hw.dispatch_plane_size() as usize;
        let along_n = settings.units_along_n.get();
        let units = (width >= along_n && width.is_multiple_of(along_n))
            .then(|| MatmulPlaneLayout::new(width / along_n, along_n));
        units.into_iter().flat_map(move |units| {
            UnitRegistersMicrokernel::candidates(hw, item, &settings.block).map(move |unit| Self {
                unit,
                units,
                planes: settings.planes,
                steps: settings.steps,
                pipelining: settings.pipelining,
                stage_layout: settings.stage_layout,
                partials: settings.partials,
                room: None,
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
        self.stage(cube_space)
            .require_runs(StagedOperands::Both, self.unit.orders, vectorization);
        self.unit.vectorize(&(), vectorization);
    }

    /// Its ring, staging a step of `K` at a time for all its units, each operand read once a
    /// cube, and its units writing their blocks out of their registers. Every unit reads its
    /// block's rows and columns of each stage out of shared memory. Its units' work is the unit
    /// microkernel's.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        let stage = self.stage(cube_space);
        let operands = self.staged_operands(item, &stage);
        let room = self.room.unwrap_or(RingRoom {
            stage_bytes: 0,
            budget_bytes: 0,
        });
        let ring = room.layout(self.pipelining, StagedOperand::ring_fill(&operands));
        let out_run = match self.unit.orders.rhs {
            BindingOrder::InBufferOrder => 1,
            BindingOrder::Stated => self.unit.settings.columns.get(),
        };
        let staging =
            MatmulStagingCount::new(&cube_space.space, &stage, self.unit.orders, ring, out_run);
        staging.count(item, &cube_space.space, estimate);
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

impl MatmulMicrokernel for CubeStagedUnitsMicrokernel {
    /// The levels inside one cube's box: a unit's block, walked `steps` deep through a stage,
    /// dealt to a plane's units, then to the cube's planes, the whole walked a stage at a time
    /// through all of `K`.
    fn tiling(&self) -> Levels {
        let block = self.unit.step_tiling();
        let MatmulDimensions { m, n, k } = self.unit.dimensions;
        block
            .walk(&[(k, self.steps.get())])
            .units(&[(m, self.units.along_m.get()), (n, self.units.along_n.get())])
            .planes(&[
                (m, self.planes.along_m.get()),
                (n, self.planes.along_n.get()),
            ])
            .walk_every(&[k])
    }

    fn orders(&self) -> MatmulOperands<BindingOrder> {
        self.unit.orders
    }
}
