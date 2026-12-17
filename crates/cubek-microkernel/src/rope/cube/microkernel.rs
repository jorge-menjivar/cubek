use super::base::CubeRopeMicrokernel;
use crate::rms_norm::RmsNormScale;
use crate::rms_norm::cube::group_sum;
use crate::rope::{B, H, L, RopePairing, turned_first, turned_neighbours, turned_second};
use cubecl::tile::{Monoid, Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// One cube's rows, a group of `microkernel.units()` units each: every pair of the row's rotated
/// lines turned by the line of `cos` and `sin` it shares, at the row of the tables its position
/// names, and every line past the rotated channels copied. `input` and `out` are windowed to the
/// cube's box, one row of `D` a head at one position of one batch entry.
///
/// The position of a row is `positions[b, l]`, or `positions[0, l]` where the positions hold one
/// batch entry for every one of the input's. The tables are dense, `[p, r / 2]`, bound at the
/// operands' width; a position past their last row reads the last, so a wrong position never
/// reads past them.
///
/// A unit's slots are `unit + i · units`; where the units do not divide the row, a unit's last
/// one lies past it and is neither read nor written.
#[cube]
pub fn cube_rope_microkernel<E: Float, N: Size, P: Int>(
    cube: &Region,
    input: &Tile,
    out: &Tile,
    cos: &Tensor<Vector<E, N>>,
    sin: &Tensor<Vector<E, N>>,
    positions: &Tensor<P>,
    #[comptime] microkernel: CubeRopeMicrokernel,
) {
    let units = microkernel.units();
    let pairs = microkernel.pair_lines();
    let slots = microkernel.slots();
    let unrolled = microkernel.unrolled();
    let last_position = cos.shape(0) - 1;

    for group in cube {
        // A group's units lie along `x`, as its resources state them.
        let unit = UNIT_POS_X as usize;
        let entry = select(positions.shape(0) == 1, 0, group.origin(B));
        let at = entry * positions.stride(0) + group.origin(L) * positions.stride(1);
        let position = usize::cast_from(positions[at]).min(last_position);
        let table = position * pairs;

        let row = input.at(&group);
        let x = row.flat::<E, N>();
        let mut row_out = out.at(&group);
        let mut o = row_out.flat_mut::<E, N>();

        #[unroll(unrolled)]
        for i in 0..microkernel.slots_per_unit() {
            let slot = unit + i * units;
            if slots.is_multiple_of(units) || slot < slots {
                if slot < pairs {
                    let (c, s) = (cos[table + slot], sin[table + slot]);
                    match (microkernel.pairing(), microkernel.lane_count()) {
                        // Neighbours a line of their own each: a pair of lines as halves are.
                        (RopePairing::Interleaved, 1) => {
                            let (first, second) = (2 * slot, 2 * slot + 1);
                            let (a, b) = (x.read(first), x.read(second));
                            o.write(first, turned_first::<E, N>(a, b, c, s));
                            o.write(second, turned_second::<E, N>(a, b, c, s));
                        }
                        // Two lines of neighbours, the first taking the table line's first half.
                        (RopePairing::Interleaved, _) => {
                            let (first, second) = (2 * slot, 2 * slot + 1);
                            let half = microkernel.lane_count() / 2;
                            o.write(
                                first,
                                turned_neighbours::<E, N>(x.read(first), c, s, half, 0usize),
                            );
                            o.write(
                                second,
                                turned_neighbours::<E, N>(x.read(second), c, s, half, half),
                            );
                        }
                        (RopePairing::Halves, _) => {
                            let (first, second) = (slot, slot + pairs);
                            let (a, b) = (x.read(first), x.read(second));
                            o.write(first, turned_first::<E, N>(a, b, c, s));
                            o.write(second, turned_second::<E, N>(a, b, c, s));
                        }
                    }
                } else {
                    // Past the pairs' slots, the lines past the rotated channels, in order.
                    let line = slot + pairs;
                    o.write(line, x.read(line));
                }
            }
        }
    }
}

/// [`cube_rope_microkernel`], every row first RMS-normalized over its `d` channels: scaled by
/// `1 / sqrt(mean(x²) + epsilon)` in `f32`, rounded to the element, and multiplied by its line of
/// `weight` in the element, as the RMS norm stores a row; then turned as it would be read.
///
/// `weight` is dense, `[1, d]` for one weight every head shares or `[h, d]` for one a head, bound
/// at the operands' width.
///
/// Each unit reads its slots' lines once and holds them in registers while its group sums their
/// squares ([`group_sum`]), where its share is unrolled; a share too long to unroll is read again
/// once the sum is known.
///
/// # Assumptions
///
/// - `microkernel` normalizes; the cube's groups lie along `y`, `groups` of them, each a group of
///   `microkernel.units()` units along `x`.
/// - Every unit of the cube walks as many rows as every other, since the group sum meets the cube.
///   So a group past the heads' edge walks its row too; it reads the weight's last row
///   ([`weight_row`]) and writes nothing.
#[cube]
pub fn cube_rope_norm_microkernel<E: Float, N: Size, P: Int>(
    cube: &Region,
    input: &Tile,
    out: &Tile,
    weight: &Tensor<Vector<E, N>>,
    epsilon: f32,
    cos: &Tensor<Vector<E, N>>,
    sin: &Tensor<Vector<E, N>>,
    positions: &Tensor<P>,
    #[comptime] microkernel: CubeRopeMicrokernel,
    #[comptime] groups: usize,
) {
    let units = microkernel.units();
    let pairs = microkernel.pair_lines();
    let slots = microkernel.slots();
    let unrolled = microkernel.unrolled();
    let pairing = microkernel.pairing();
    let sum = microkernel.norm().expect("a normalized row's group sum");
    let width = microkernel.lane_count();
    let row_lines = microkernel.dim() / microkernel.lane_count();
    let held = comptime!(if unrolled {
        microkernel.slots_per_unit()
    } else {
        1
    });
    let scale = RmsNormScale::new(epsilon, microkernel.dim());
    let last_position = cos.shape(0) - 1;

    for group in cube {
        // A group's units lie along `x` and the cube's groups along `y`, as its resources state
        // them.
        let (slot_of_group, unit) = (UNIT_POS_Y as usize, UNIT_POS_X as usize);
        let entry = select(positions.shape(0) == 1, 0, group.origin(B));
        let at = entry * positions.stride(0) + group.origin(L) * positions.stride(1);
        let position = usize::cast_from(positions[at]).min(last_position);
        let table = position * pairs;
        // A group past the heads' edge, in a last cube the heads do not fill, still walks its row:
        // the group sum meets the cube, so every unit must reach it. Its reads and writes of the
        // bound rows are masked, but the weight is not bound, so it reads the weight's last row.
        let weights = weight_row(group.origin(H), weight.shape(0)) * row_lines;

        let row = input.at(&group);
        let x = row.flat::<E, N>();
        let mut row_out = out.at(&group);
        let mut o = row_out.flat_mut::<E, N>();

        // The lines of every slot of the unit's share, read once and squared into its partial. A
        // unit's last slot, which lies past the row where the units do not divide it, is read
        // clamped onto the row's last and left out of the sum, so that every register holds a
        // line.
        let mut firsts = Array::<Vector<E, N>>::new(held);
        let mut seconds = Array::<Vector<E, N>>::new(held);
        let mut partial = 0.0f32;
        #[unroll(unrolled)]
        for i in 0..microkernel.slots_per_unit() {
            let slot = unit + i * units;
            let read = min(slot, slots - 1);
            let first = slot_first_line(read, pairs, pairing);
            let second = slot_second_line(read, pairs, pairing);
            let a = x.read(first);
            let b = x.read(second);
            if unrolled {
                firsts[i] = a;
                seconds[i] = b;
            }
            if slots.is_multiple_of(units) || slot < slots {
                let wide = Vector::<f32, N>::cast_from(a);
                partial += Monoid::reduce::<f32, N>(wide * wide, width, Monoid::Sum);
                // A copied line is its slot's only one.
                if read < pairs {
                    let wide = Vector::<f32, N>::cast_from(b);
                    partial += Monoid::reduce::<f32, N>(wide * wide, width, Monoid::Sum);
                }
            }
        }

        let total = group_sum(partial, slot_of_group, unit, units, groups, sum);
        let factor = Vector::<f32, N>::cast_from(scale.of_square_sum(total));

        #[unroll(unrolled)]
        for i in 0..microkernel.slots_per_unit() {
            let slot = unit + i * units;
            if slots.is_multiple_of(units) || slot < slots {
                let first = slot_first_line(slot, pairs, pairing);
                let second = slot_second_line(slot, pairs, pairing);
                let a = if unrolled { firsts[i] } else { x.read(first) };
                let b = if unrolled { seconds[i] } else { x.read(second) };
                // As the RMS norm stores a row: scaled in `f32`, rounded, then weighed.
                let a = Vector::<E, N>::cast_from(Vector::<f32, N>::cast_from(a) * factor)
                    * weight[weights + first];
                if slot < pairs {
                    let b = Vector::<E, N>::cast_from(Vector::<f32, N>::cast_from(b) * factor)
                        * weight[weights + second];
                    let (c, s) = (cos[table + slot], sin[table + slot]);
                    match (pairing, width) {
                        // Neighbours a line of their own each: a pair of lines as halves are.
                        (RopePairing::Interleaved, 1) => {
                            o.write(first, turned_first::<E, N>(a, b, c, s));
                            o.write(second, turned_second::<E, N>(a, b, c, s));
                        }
                        // Two lines of neighbours, the first taking the table line's first half.
                        (RopePairing::Interleaved, _) => {
                            let half = width / 2;
                            o.write(first, turned_neighbours::<E, N>(a, c, s, half, 0usize));
                            o.write(second, turned_neighbours::<E, N>(b, c, s, half, half));
                        }
                        (RopePairing::Halves, _) => {
                            o.write(first, turned_first::<E, N>(a, b, c, s));
                            o.write(second, turned_second::<E, N>(a, b, c, s));
                        }
                    }
                } else {
                    o.write(first, a);
                }
            }
        }
    }
}

/// The row of a `[rows, d]` weight that head `head` reads: its own, or the one row every head
/// shares where `rows` is one. A head past the last, which a group past the heads' edge walks,
/// reads the last row, so no read lies past the weight.
#[cube(harness)]
pub(crate) fn weight_row(head: usize, rows: usize) -> usize {
    head.min(rows - 1)
}

/// The first line of slot `slot` of a row of `pairs` pairs of lines: of a pair, the line of its
/// first channels, `slot` for halves and `2 · slot` for neighbours; past the pairs, the copied line
/// the slot names, `slot + pairs`.
#[cube]
fn slot_first_line(slot: usize, pairs: usize, #[comptime] pairing: RopePairing) -> usize {
    let mut line = slot + pairs;
    if slot < pairs {
        match pairing {
            RopePairing::Halves => line = slot,
            RopePairing::Interleaved => line = 2 * slot,
        }
    }
    line
}

/// The second line of slot `slot` ([`slot_first_line`]): of a pair, `slot + pairs` for halves and
/// `2 · slot + 1` for neighbours; past the pairs, the slot's one copied line again.
#[cube]
fn slot_second_line(slot: usize, pairs: usize, #[comptime] pairing: RopePairing) -> usize {
    let mut line = slot + pairs;
    if slot < pairs {
        match pairing {
            RopePairing::Halves => {}
            RopePairing::Interleaved => line = 2 * slot + 1,
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::TestRuntime;

    /// 24 heads at sixteen groups a cube leave the second cube's groups 8 to 15 past the heads'
    /// edge, heads 24 to 31: each reads the weight's last row, never one past it. A weight every
    /// head shares is read on its one row.
    #[test]
    fn a_head_past_the_edge_reads_the_weights_last_row() {
        for head in 0..32usize {
            let row = weight_row::harness::<TestRuntime>(head, 24);
            assert_eq!(row, head.min(23), "head {head} of a [24, d] weight");
            assert_eq!(
                weight_row::harness::<TestRuntime>(head, 1),
                0,
                "head {head}"
            );
        }
    }
}
