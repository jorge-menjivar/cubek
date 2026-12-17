use core::num::NonZeroUsize;

/// How many units share a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRopeMicrokernelSettings {
    /// Units sharing a row, a target, not a demand: snapped to a power of two, no larger than a
    /// cube holds, nor than the row has slots.
    pub units: NonZeroUsize,
}

impl CubeRopeMicrokernelSettings {
    /// A row over as many units as it has slots, up to 64: a head of 128 `f16` channels at a line
    /// of 4 is 16 slots, one a unit.
    pub const DEFAULT: Self = Self::with_units(64);
    /// Four units a row, each with several slots in flight.
    pub const FOUR: Self = Self::with_units(4);
    /// One unit a row, walking all of it: the fewest units a launch spawns, as a CPU's threads are
    /// woken a launch.
    pub const ALONE: Self = Self::with_units(1);

    /// The targets a round times: the default, then four units a row, then one.
    pub const TARGETS: [Self; 3] = [Self::DEFAULT, Self::FOUR, Self::ALONE];

    /// The most slots one unit unrolls: past it an unrolled walk takes longer to compile than the
    /// launch it serves takes to run, and a longer share is walked in a loop. A normalized row's
    /// units grow to keep within it, since an unrolled unit holds its lines in registers between
    /// the sum of their squares and their rotation.
    pub const MAX_UNROLLED_SLOTS: usize = 16;

    /// A target of `units` units a row.
    ///
    /// # Assumptions
    ///
    /// - `units` is at least one.
    ///
    /// # Panics
    ///
    /// Where `units` is zero, against its Assumption.
    pub const fn with_units(units: usize) -> Self {
        Self {
            units: NonZeroUsize::new(units).expect("a row needs a unit"),
        }
    }
}

impl core::fmt::Display for CubeRopeMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "units={}", self.units)
    }
}
