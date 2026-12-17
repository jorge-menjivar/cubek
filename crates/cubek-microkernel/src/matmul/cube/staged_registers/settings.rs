use crate::matmul::cube::MatmulPlaneLayout;
use crate::matmul::unit::UnitRegistersMatmulMicrokernelSettings;
use core::num::NonZeroUsize;
use cubecl::tile::stage::Pipelining;
use cubek_std::microkernel::StageLayout;

/// The settings of a
/// [`CubeStagedRegistersMatmulMicrokernel`](crate::matmul::cube::CubeStagedRegistersMatmulMicrokernel):
/// each unit's block, the units of a plane along `n`, the cube's planes, how deep a stage is and
/// how many are in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulMicrokernelSettings {
    /// The block one unit sums in its registers, and the depth of one of its steps.
    pub block: UnitRegistersMatmulMicrokernelSettings,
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
    /// Whether a unit holds a run along `K` of a col rhs as one partial a lane. A row rhs has no
    /// such run, and sums the same either way.
    pub partials: bool,
}

impl CubeStagedRegistersMatmulMicrokernelSettings {
    /// Blocks of four by four, eight units along `n`, two by two planes, a stage of two steps of
    /// `K`, two stages in flight: the setting nearest the best over both layouts of the rhs it
    /// was measured on ([`settings`](cubek_std::microkernel::Microkernel::settings)). As set, a box of 64 columns and as
    /// many rows as a plane has units, `64 × 64` on planes of 64 units and `32 × 64` on planes of
    /// 32; a routine that widens each unit's block to whole reads of its inputs widens the box
    /// with it.
    pub const DEFAULT: Self = Self {
        block: UnitRegistersMatmulMicrokernelSettings::DEFAULT,
        units_along_n: NonZeroUsize::new(8).unwrap(),
        planes: MatmulPlaneLayout::new(2, 2),
        steps: NonZeroUsize::new(2).unwrap(),
        pipelining: Pipelining::DOUBLE,
        stage_layout: StageLayout::Strided,
        partials: false,
    };

    /// These settings, each unit's block `rows × columns`.
    pub const fn block(self, rows: usize, columns: usize) -> Self {
        Self {
            block: UnitRegistersMatmulMicrokernelSettings {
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

impl core::fmt::Display for CubeStagedRegistersMatmulMicrokernelSettings {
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
