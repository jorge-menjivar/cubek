//! What one unit of the product runs ([`UnitKQuantMicrokernel`]): its outputs held in registers,
//! summed over each stage from lines of four of either operand.

use crate::kernels::KQuantFormat;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Vectorization;
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// How this family names its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KQuantOperand {
    /// The activations, `[m, k]`.
    Lhs,
    /// The matrix's words.
    Blocks,
    /// The output, `[m, n]`.
    Out,
}

/// What a unit is handed: the format it decodes and the element it reads and writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KQuantWorkItem {
    pub format: KQuantFormat,
    pub element: ElemType,
}

/// A unit's outputs: `tm` rows by `tn` columns, each a multiple of four, every row's columns in
/// lines of four.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitKQuantMicrokernelSettings {
    pub tm: usize,
    pub tn: usize,
}

impl UnitKQuantMicrokernelSettings {
    /// Eight by eight: sixteen products a line read from shared memory, the most a unit holds
    /// with room for the lines it reads.
    pub const EIGHT_BY_EIGHT: Self = Self { tm: 8, tn: 8 };
    /// Four rows by eight columns.
    pub const FOUR_BY_EIGHT: Self = Self { tm: 4, tn: 8 };
    /// Four by four: the least a unit holds, its rows and columns a line each.
    pub const FOUR_BY_FOUR: Self = Self { tm: 4, tn: 4 };
}

impl core::fmt::Display for UnitKQuantMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}x{}", self.tm, self.tn)
    }
}

/// What one unit of the cube routine runs: a `tm × tn` box of outputs in `f32` registers, each
/// step of a stage reading `tm / 4` lines of the staged activations and `tn / 4` of the staged
/// blocks and adding their `tm × tn` products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitKQuantMicrokernel {
    pub tm: usize,
    pub tn: usize,
}

impl UnitKQuantMicrokernel {
    /// The `f32` registers its outputs and the lines it reads take.
    pub const fn registers(&self) -> usize {
        self.tm * self.tn + self.tm + self.tn
    }
}

impl Microkernel for UnitKQuantMicrokernel {
    type WorkItem = KQuantWorkItem;
    type Settings = UnitKQuantMicrokernelSettings;
    type Operand = KQuantOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "a unit's box of outputs is lines of four rows and columns, held in its registers";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![
            UnitKQuantMicrokernelSettings::EIGHT_BY_EIGHT,
            UnitKQuantMicrokernelSettings::FOUR_BY_EIGHT,
            UnitKQuantMicrokernelSettings::FOUR_BY_FOUR,
        ]
    }

    /// The box the settings name, where it is whole lines of four and its outputs fit a quarter
    /// of the registers a unit holds, so that a cube of them still runs several planes at a time.
    fn candidates(
        hw: &Hardware,
        _item: &Self::WorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let microkernel = Self {
            tm: settings.tm,
            tn: settings.tn,
        };
        let whole = microkernel.tm > 0
            && microkernel.tn > 0
            && microkernel.tm.is_multiple_of(4)
            && microkernel.tn.is_multiple_of(4);
        let fits = microkernel.registers()
            <= hw
                .register_values(ElemType::Float(cubecl::ir::FloatKind::F32))
                .max(128);
        core::iter::once(microkernel).filter(move |_| whole && fits)
    }

    /// Nothing: the routine binds every operand at a line of four, which its own code reads.
    fn vectorize(&self, _cube_space: &(), _vectorization: &mut Vectorization<KQuantOperand>) {}

    /// Nothing of its own: the routine counts the stages it walks.
    fn estimate(
        &self,
        _item: &KQuantWorkItem,
        _cube_space: &(),
        _planes: CubePlanes,
        _estimate: &mut KernelEstimate,
    ) {
    }
}
