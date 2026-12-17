use super::CubeRopeMicrokernelSettings;
use super::microkernel::{cube_rope_microkernel, cube_rope_norm_microkernel};
use crate::rms_norm::cube::GroupSum;
use crate::rope::{RopeOperand, RopePairing, RopeWorkItem};
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// A cube's rows, each dealt across a group of its units: the row's slots are its pairs of lines,
/// each turned with the line of either table it shares, then its lines past the rotated channels,
/// each copied; unit `u` of a group takes slots `u + i · units`, so consecutive units read
/// consecutive lines, and no unit waits on another.
///
/// Where the rows are normalized first, each unit holds its slots' lines in registers while the
/// group sums their squares, as [`GroupSum`] says: by plane instructions where the device commits
/// to a plane width, else through the cube's shared memory, so it still runs everywhere. Then it
/// scales the lines it holds and turns them.
///
/// Otherwise it asks nothing of the hardware (no plane instruction, no width the device commits
/// to, no shared memory), so it runs everywhere.
///
/// It holds what it derived, not the settings it derived it from: two settings that derive one
/// launch are one candidate, which a round compiles and times once.
///
/// # Assumptions
///
/// - Its cube holds groups of [`units`](Self::units) units along `x`, one group a row, the groups
///   along `y`.
///
/// # Guarantees
///
/// - It counts its slots at its work item's width, which its operands and both tables bind at.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeRopeMicrokernel {
    #[cube(comptime)]
    units: usize,
    #[cube(comptime)]
    lane_count: usize,
    #[cube(comptime)]
    dim: usize,
    #[cube(comptime)]
    rotary: usize,
    #[cube(comptime)]
    pairing: RopePairing,
    #[cube(comptime)]
    norm: Option<GroupSum>,
}

impl CubeRopeMicrokernel {
    /// Units sharing a row.
    ///
    /// # Guarantees
    ///
    /// - The settings' target snapped to a power of two, no larger than a cube holds, nor than
    ///   the row has slots, so no unit holds nothing while the others hold several.
    pub fn units(&self) -> usize {
        self.units
    }

    /// The width the operands and the tables bind at ([`RopeWorkItem::lane_count`]), which the
    /// slots are counted in.
    pub fn lane_count(&self) -> usize {
        self.lane_count
    }

    /// The channels of a row, which the kernel compiles, as a key holds them exactly.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The channels rotated, the row's first.
    pub fn rotary(&self) -> usize {
        self.rotary
    }

    /// Which of the rotated channels are turned together.
    pub fn pairing(&self) -> RopePairing {
        self.pairing
    }

    /// Where each row is RMS-normalized before it is turned, how its group sums its squares;
    /// `None` where it is turned as it is read.
    pub fn norm(&self) -> Option<GroupSum> {
        self.norm
    }

    /// Bytes of shared memory one group's partials meet in, where its rows are normalized
    /// ([`GroupSum::bytes_for_units`]); none otherwise.
    ///
    /// # Guarantees
    ///
    /// - What the kernel allocates for one group.
    pub fn shared_memory(&self) -> usize {
        self.norm.map_or(0, |sum| sum.bytes_for_units(self.units))
    }

    /// Lines of either table a row reads, one a pair of the row's lines: the rotated channels'
    /// half.
    pub fn pair_lines(&self) -> usize {
        self.rotary / 2 / self.lane_count
    }

    /// Lines past the rotated channels, copied.
    pub fn kept_lines(&self) -> usize {
        (self.dim - self.rotary) / self.lane_count
    }

    /// What a row deals between its units: its pairs of lines, then its copied lines.
    pub fn slots(&self) -> usize {
        self.pair_lines() + self.kept_lines()
    }

    /// Slots one unit takes: every `units`-th of the row, the last units' share one short where
    /// the units do not divide it.
    pub fn slots_per_unit(&self) -> usize {
        self.slots().div_ceil(self.units)
    }

    /// Whether a unit's walk of its slots is unrolled: within
    /// [`MAX_UNROLLED_SLOTS`](CubeRopeMicrokernelSettings::MAX_UNROLLED_SLOTS).
    pub fn unrolled(&self) -> bool {
        self.slots_per_unit() <= CubeRopeMicrokernelSettings::MAX_UNROLLED_SLOTS
    }
}

#[cube]
impl CubeRopeMicrokernel {
    /// `out = input · cos + rotate(input) · sin` over the cube's rows, a group of its units each:
    /// `input` and `out` windowed to the cube's box, one row of `D` a head at one position of one
    /// batch entry, the angles read off `cos` and `sin`, `[p, r / 2]`, at the row
    /// `positions[b, l]` names, or `positions[0, l]` where the positions hold one batch entry for
    /// every one of the input's. `cube` is the cube's Region, which it walks group by group.
    ///
    /// The Scope Instance is one cube: every unit reads its lines of `input` and the line of
    /// either table each of its pairs takes, and writes its lines of `out`. Nothing meets, so it
    /// has no barrier.
    ///
    /// # Assumptions
    ///
    /// - `input` and `out` bind at the width of `cos` and `sin`, [`lane_count`](Self::lane_count).
    /// - `cos` and `sin` are dense, `[p, r / 2]`.
    ///
    /// # Guarantees
    ///
    /// - A position past the tables' last row reads the last, so a wrong position never reads
    ///   past them.
    pub fn rope<E: Float, N: Size, P: Int>(
        &self,
        cube: &Region,
        input: &Tile,
        out: &Tile,
        cos: &Tensor<Vector<E, N>>,
        sin: &Tensor<Vector<E, N>>,
        positions: &Tensor<P>,
    ) {
        cube_rope_microkernel::<E, N, P>(cube, input, out, cos, sin, positions, self.decisions())
    }

    /// [`rope`](Self::rope), every row first RMS-normalized over its `d` channels: scaled by
    /// `1 / sqrt(mean(x²) + epsilon)` in `f32`, rounded to the element, and multiplied by its line
    /// of `weight` in the element, as the RMS norm stores a row; then turned as it would be read.
    /// The cube's `groups` groups lie along `y`.
    ///
    /// The Scope Instance is one cube. Its barriers span the cube: none a row under a group of one
    /// or within a plane, two a row across planes, and one a step and two more when halving.
    ///
    /// # Assumptions
    ///
    /// - The microkernel normalizes ([`norm`](Self::norm)).
    /// - `weight` is dense, `[1, d]` for one weight every head shares or `[h, d]` for one a head,
    ///   bound at the operands' width.
    /// - Every unit of the cube calls it once, in uniform control flow, including the units of a
    ///   group past the heads' edge in a last cube the heads do not fill: they walk their row and
    ///   meet the cube with the others.
    ///
    /// # Guarantees
    ///
    /// - A group past the heads' edge reads the weight's last row, never one past it, and writes
    ///   nothing: its reads and writes of `input` and `out` are masked by their tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn normalized_rope<E: Float, N: Size, P: Int>(
        &self,
        cube: &Region,
        input: &Tile,
        out: &Tile,
        weight: &Tensor<Vector<E, N>>,
        epsilon: f32,
        cos: &Tensor<Vector<E, N>>,
        sin: &Tensor<Vector<E, N>>,
        positions: &Tensor<P>,
        #[comptime] groups: usize,
    ) {
        cube_rope_norm_microkernel::<E, N, P>(
            cube,
            input,
            out,
            weight,
            epsilon,
            cos,
            sin,
            positions,
            self.decisions(),
            groups,
        )
    }
}

#[cube]
impl CubeRopeMicrokernel {
    /// Its knobs, as one value known before its kernel compiles.
    fn decisions(&self) -> comptime_type!(CubeRopeMicrokernel) {
        comptime!(CubeRopeMicrokernel {
            units: self.units,
            lane_count: self.lane_count,
            dim: self.dim,
            rotary: self.rotary,
            pairing: self.pairing,
            norm: self.norm,
        })
    }
}

/// Its units, its width and its pairing.
impl core::fmt::Display for CubeRopeMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "units={} width={} {}",
            self.units, self.lane_count, self.pairing
        )?;
        match self.norm {
            Some(sum) => write!(f, " norm={sum:?}"),
            None => Ok(()),
        }
    }
}

impl Microkernel for CubeRopeMicrokernel {
    type WorkItem = RopeWorkItem;
    type Settings = CubeRopeMicrokernelSettings;
    type Operand = RopeOperand;
    type CubeSpace = ();

    const DECLINE: &'static str =
        "none: the cube's rows ask nothing of the device, so every device runs one";

    /// The default, then four units a row, then one
    /// ([`TARGETS`](CubeRopeMicrokernelSettings::TARGETS)).
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::TARGETS.into()
    }

    /// The group the settings target, a power of two no larger than a cube holds nor than the row
    /// has slots at the item's width; where the row is normalized, grown to as many as keep each
    /// unit's share unrolled
    /// ([`MAX_UNROLLED_SLOTS`](CubeRopeMicrokernelSettings::MAX_UNROLLED_SLOTS)), its squares
    /// summed as the device allows ([`GroupSum::of`]). Every device runs it.
    fn candidates(
        hw: &Hardware,
        item: &RopeWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let power_below = |count: usize| 1usize << count.max(1).ilog2();
        let mut microkernel = Self {
            units: 1,
            lane_count: item.lane_count,
            dim: item.dim,
            rotary: item.rotary,
            pairing: item.pairing,
            norm: None,
        };
        let ceiling = power_below(hw.properties.hardware.max_units_per_cube as usize)
            .min(power_below(microkernel.slots()));
        let needed = match item.norm {
            true => microkernel
                .slots()
                .div_ceil(CubeRopeMicrokernelSettings::MAX_UNROLLED_SLOTS)
                .next_power_of_two(),
            false => 1,
        };
        microkernel.units = power_below(settings.units.get()).max(needed).min(ceiling);
        if item.norm {
            microkernel.norm = Some(GroupSum::of(hw, microkernel.units));
        }
        core::iter::once(microkernel)
    }

    /// Every operand along the row's parts ([`RopeOperand::require_along_row`]).
    fn vectorize(&self, _: &(), vectorization: &mut Vectorization<RopeOperand>) {
        RopeOperand::require_along_row(self.dim, self.rotary, vectorization);
    }

    /// Each unit holds a pair of lines and a line of either table beside the two it writes,
    /// computed with the device's vector arithmetic; where the rows are normalized, it holds every
    /// pair of its share in registers until its group has summed their squares, beside its sum and
    /// a line of the weight for either line of a pair. The reads are its routine's to count.
    fn estimate(&self, item: &RopeWorkItem, _: &(), _: CubePlanes, estimate: &mut KernelEstimate) {
        let held = match self.norm {
            Some(_) => 2 * self.slots_per_unit() + 2,
            None => 0,
        };
        let bytes = (6 + held) * self.lane_count * item.element.size() + 4 * held.min(1);
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: bytes.div_ceil(4) as u32,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// A row of `f16` at the width its parts admit on `hw`, the device's widest read of 4.
    fn item(hw: &Hardware, dim: usize, rotary: usize) -> RopeWorkItem {
        let mut vectorization = Vectorization::new();
        RopeOperand::require_along_row(dim, rotary, &mut vectorization);
        RopeWorkItem {
            element: F16,
            dim,
            rotary,
            pairing: RopePairing::Halves,
            norm: false,
            lane_count: vectorization.width(RopeOperand::Input, |_| hw.vector_ceiling(F16)),
        }
    }

    /// A head of 128 `f16` channels at a line of 4 is 16 pairs of lines, one a unit; a quarter of
    /// it rotated leaves 24 lines to copy beside its 4 pairs, over 16 units.
    #[test]
    fn a_row_is_its_pairs_then_its_copied_lines() {
        let hw = devices::rdna_range();
        let best = |item| {
            CubeRopeMicrokernel::best(&hw, &item, &CubeRopeMicrokernelSettings::DEFAULT).unwrap()
        };
        let whole = best(item(&hw, 128, 128));
        assert_eq!(
            (whole.lane_count(), whole.pair_lines(), whole.kept_lines()),
            (4, 16, 0)
        );
        assert_eq!(whole.units(), 16);
        let partial = best(item(&hw, 128, 32));
        assert_eq!((partial.pair_lines(), partial.kept_lines()), (4, 24));
        assert_eq!(partial.units(), 16);
    }

    /// A normalized row sums within one plane by shuffles where the device commits to a plane
    /// width, and through shared memory where it does not; a row too long to hold sixteen slots a
    /// unit takes more units, whatever the setting's target.
    #[test]
    fn a_normalized_row_sums_its_group_as_the_device_allows() {
        let normed = |hw: &Hardware, dim, rotary| RopeWorkItem {
            norm: true,
            ..item(hw, dim, rotary)
        };
        let m2 = devices::m2_pro();
        let lanes = m2.plane_dim().unwrap() as usize;
        let decode = CubeRopeMicrokernel::best(
            &m2,
            &normed(&m2, 128, 128),
            &CubeRopeMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        assert_eq!(decode.units(), decode.slots());
        assert!(decode.units() <= lanes);
        assert_eq!(decode.norm(), Some(GroupSum::Shuffles));
        assert_eq!(decode.shared_memory(), 0);
        let alone = CubeRopeMicrokernel::best(
            &m2,
            &normed(&m2, 128, 128),
            &CubeRopeMicrokernelSettings::ALONE,
        )
        .unwrap();
        assert_eq!((alone.units(), alone.norm()), (1, Some(GroupSum::Alone)));

        let wgpu = devices::wgpu_no_subgroups();
        let halving = CubeRopeMicrokernel::best(
            &wgpu,
            &normed(&wgpu, 128, 128),
            &CubeRopeMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        assert_eq!(halving.norm(), Some(GroupSum::Halving));
        assert_eq!(halving.shared_memory(), halving.units() * 4);

        // 2048 channels: at most sixteen slots a unit, whatever the target.
        let long = CubeRopeMicrokernel::best(
            &m2,
            &normed(&m2, 2048, 2048),
            &CubeRopeMicrokernelSettings::ALONE,
        )
        .unwrap();
        assert_eq!(
            long.units(),
            long.slots()
                .div_ceil(CubeRopeMicrokernelSettings::MAX_UNROLLED_SLOTS)
                .next_power_of_two()
        );
        assert!(long.unrolled());
    }

    /// A width divides both parts of the row: a rotated half of 6 channels binds two at a line.
    #[test]
    fn the_width_divides_either_part() {
        let hw = devices::rdna_range();
        let odd = CubeRopeMicrokernel::best(
            &hw,
            &item(&hw, 20, 12),
            &CubeRopeMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        assert_eq!(odd.lane_count(), 2);
        assert_eq!((odd.pair_lines(), odd.kept_lines()), (3, 4));
    }
}
