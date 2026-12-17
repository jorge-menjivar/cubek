//! A launch's compile-time decisions.

use crate::kernels::{KQuantFormat, UnitKQuantMicrokernel};

/// The box one cube computes, `bm × bn` outputs, walking the contraction `bk` values a stage, and
/// the `tm × tn` outputs each of its units holds.
///
/// # Guarantees
///
/// Held by a blueprint only once its routine checked it: every size a multiple of four, `tm`
/// dividing `bm`, `tn` dividing `bn`, and `bk` dividing the 256 values of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KQuantTile {
    pub bm: usize,
    pub bn: usize,
    pub bk: usize,
    pub tm: usize,
    pub tn: usize,
}

impl KQuantTile {
    /// The units of one cube: one for every unit's box.
    pub const fn units(&self) -> usize {
        (self.bm / self.tm) * (self.bn / self.tn)
    }

    /// Bytes of shared memory one cube holds: a stage of either operand in `f32`.
    pub const fn shared_memory(&self) -> usize {
        4 * self.bk * (self.bm + self.bn)
    }

    /// The microkernel each unit runs.
    pub const fn microkernel(&self) -> UnitKQuantMicrokernel {
        UnitKQuantMicrokernel {
            tm: self.tm,
            tn: self.tn,
        }
    }
}

/// What a launch of this family compiles: the format it decodes and the box of its cubes. The
/// operands bind at a line of four, which the kernel reads at; the problem's sizes are runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KQuantMatmulBlueprint {
    pub format: KQuantFormat,
    pub tile: KQuantTile,
}

impl KQuantMatmulBlueprint {
    /// The width every operand binds at: a line of four activations, outputs and staged values.
    pub const WIDTH: usize = 4;
}
