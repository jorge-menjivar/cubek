use super::PlaneSplitKeysMergeMicrokernel;
use crate::split_keys_merge::SlotBox;
use cubecl::tile::space::UnitShare;
use cubecl::tile::{Monoid, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The slots of `slot_box`'s queries, laid out as `slots` states, merged into those queries of
/// `out` by one plane, a query at a time (`MergedSlotRow::new`), the first `queries` of the box,
/// and each query's logsumexp written where the caller asks for it. A query whose every slot saw
/// nothing stays zero, its logsumexp the minimum value.
///
/// The slots lie as [`SlotBox`] states; `out` is the attention's output,
/// `[b, kv, g, q, dv]` at its own strides, and `logsumexp` `[b, kv, g, q]` at its own.
///
/// # Assumptions
///
/// - `active_splits <= slots.splits` and every slot in `0..active_splits` of `slot_box` has been
///   written before this microkernel runs.
/// - Called by one full plane of `slots.units` units (`UNIT_POS_PLANE < slots.units`).
///
/// # Guarantees
///
/// - Reads only slots `0..active_splits` and writes the normalized merged output (and `logsumexp`
///   when present) for `0..slot_box.seq_q.min(queries)`.
#[cube]
pub fn plane_split_keys_merge_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let plane_index = 0usize;
    let plane_count = 1usize;
    plane_strided_split_keys_merge_microkernel::<EA, E, N>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        slot_box,
        active_splits,
        plane_index,
        plane_count,
        slots,
    );
}

/// [`plane_split_keys_merge_microkernel`], each plane of a `plane_count`-plane cube merging every
/// `plane_count`-th query starting at `plane_index` in parallel across planes.
///
/// # Assumptions
///
/// - `active_splits <= slots.splits` and every slot in `0..active_splits` of `slot_box` has been
///   written before this microkernel runs.
/// - `plane_count >= 1`, `plane_index < plane_count`, and both are uniform across every unit of
///   the plane.
/// - Called by full hardware planes of `slots.units` units (`UNIT_POS_PLANE < slots.units`), with
///   every plane in `0..plane_count.min(queries)` participating.
///
/// # Guarantees
///
/// - Merges each row `r` in `0..slot_box.seq_q.min(queries)` with `r % plane_count == plane_index`
///   and writes its normalized output (and `logsumexp` when present).
#[cube]
pub fn plane_strided_split_keys_merge_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    plane_index: usize,
    plane_count: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let queries = slots.queries;
    let limit = slot_box.seq_q.min(queries);
    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => merge_strided_rows_with_logsumexp::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            logsumexp,
            slot_box,
            active_splits,
            plane_index,
            plane_count,
            limit,
            slots,
        ),
        ComptimeOption::None => merge_strided_rows::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            slot_box,
            active_splits,
            plane_index,
            plane_count,
            limit,
            slots,
        ),
    }
}

/// Merge this plane's strided rows in `0..limit` into `out` and `logsumexp`.
#[cube]
fn merge_strided_rows_with_logsumexp<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    logsumexp: &mut Tensor<EA>,
    slot_box: &SlotBox,
    active_splits: usize,
    plane_index: usize,
    plane_count: usize,
    limit: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let mut r = plane_index;
    while r < limit {
        let lse = merge_query_row::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            slot_box,
            active_splits,
            r,
            slots,
        );
        store_lane0_logsumexp::<EA>(logsumexp, slot_box, r, lse);
        r += plane_count;
    }
}

/// Merge this plane's strided rows in `0..limit` into `out` without writing `logsumexp`.
#[cube]
fn merge_strided_rows<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    slot_box: &SlotBox,
    active_splits: usize,
    plane_index: usize,
    plane_count: usize,
    limit: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let mut r = plane_index;
    while r < limit {
        let _ = merge_query_row::<EA, E, N>(
            slot_out,
            slot_max,
            slot_sum,
            out,
            slot_box,
            active_splits,
            r,
            slots,
        );
        r += plane_count;
    }
}

/// Merge a single query row `r` of `slot_box` across `0..active_splits`, write its normalized
/// output into `out`, and return its logsumexp.
#[cube]
fn merge_query_row<EA: Float, E: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    out: &mut Tensor<E>,
    slot_box: &SlotBox,
    active_splits: usize,
    r: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) -> EA {
    let mut row = MergedSlotRow::<EA, N>::new(
        slot_out,
        slot_max,
        slot_sum,
        slot_box.first_row + r,
        active_splits,
        slots,
    );
    let lse = row.logsumexp();
    let merged = row.normalized();
    write_merged_row::<EA, E, N>(out, slot_box, r, &merged, slot_out.vector_size(), slots);
    lse
}

/// [`plane_split_keys_merge_microkernel`], each query's row also attending the keys its sequence's
/// positions append past the cache, which no slot holds: the appended keys are attended first,
/// `head_dim` dims each, and the slots merged into them. Row `r` of `slot_box` is query
/// `q = slot_box.first_query + r`, and it sees the first `min(q + 1, a)` of the `a` appended keys
/// where `causal`, every one otherwise; each is one more step of the row's online softmax, its
/// score `scale · query · key` summed in `EA`.
///
/// `query` is the attention's query viewed `[b, kv, g, q, d]` as `out` is, and `key` and `value`
/// the appended keys and values, `[b, kv, a, d]` and `[b, kv, a, dv]`, each at its own strides.
///
/// # Assumptions
///
/// As [`plane_split_keys_merge_microkernel`]'s; and `slots.val_dim` is the values' `dv`.
///
/// # Guarantees
///
/// As [`plane_split_keys_merge_microkernel`]'s, every row's output and logsumexp counting the
/// appended keys it sees.
#[cube]
pub fn plane_split_keys_merge_appended_microkernel<
    EA: Float,
    E: Float,
    Q: Float,
    K: Float,
    V: Float,
    N: Size,
>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    query: &Tensor<Q>,
    key: &Tensor<K>,
    value: &Tensor<V>,
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_box: &SlotBox,
    active_splits: usize,
    scale: f32,
    #[comptime] causal: bool,
    #[comptime] head_dim: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let limit = slot_box.seq_q.min(slots.queries);
    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => {
            for r in 0..limit {
                let lse = merge_appended_row::<EA, E, Q, K, V, N>(
                    slot_out,
                    slot_max,
                    slot_sum,
                    query,
                    key,
                    value,
                    out,
                    slot_box,
                    active_splits,
                    r,
                    scale,
                    causal,
                    head_dim,
                    slots,
                );
                store_lane0_logsumexp::<EA>(logsumexp, slot_box, r, lse);
            }
        }
        ComptimeOption::None => {
            for r in 0..limit {
                let _ = merge_appended_row::<EA, E, Q, K, V, N>(
                    slot_out,
                    slot_max,
                    slot_sum,
                    query,
                    key,
                    value,
                    out,
                    slot_box,
                    active_splits,
                    r,
                    scale,
                    causal,
                    head_dim,
                    slots,
                );
            }
        }
    }
}

/// Row `r` of `slot_box`: the appended keys its query sees attended, then its slots across
/// `0..active_splits` merged in, its normalized output written into `out`; its logsumexp returned.
///
/// The appended keys go first: their reads do not wait on the slots', so the two are in flight
/// together, where attending them after the slots would add a round trip to memory to the merge.
#[cube]
fn merge_appended_row<EA: Float, E: Float, Q: Float, K: Float, V: Float, N: Size>(
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    query: &Tensor<Q>,
    key: &Tensor<K>,
    value: &Tensor<V>,
    out: &mut Tensor<E>,
    slot_box: &SlotBox,
    active_splits: usize,
    r: usize,
    scale: f32,
    #[comptime] causal: bool,
    #[comptime] head_dim: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) -> EA {
    let position = slot_box.first_query + r;
    let positions = key.shape(2);
    let mut seen = positions;
    if causal {
        seen = (position + 1).min(positions);
    }
    let query_row = read_row_offset(query, slot_box, r);
    let mut row = MergedSlotRow::<EA, N>::empty(slots);
    for appended in 0..seen {
        row.attend_appended::<Q, K, V>(
            query,
            query_row,
            key,
            value,
            slot_box,
            appended,
            EA::cast_from(scale),
            head_dim,
            slots,
        );
    }
    let cached = MergedSlotRow::<EA, N>::new(
        slot_out,
        slot_max,
        slot_sum,
        slot_box.first_row + r,
        active_splits,
        slots,
    );
    row.absorb(cached);
    let lse = row.logsumexp();
    let merged = row.normalized();
    write_merged_row::<EA, E, N>(out, slot_box, r, &merged, slot_out.vector_size(), slots);
    lse
}

/// Element offset of `(slot_box.batch, slot_box.kv, slot_box.head, slot_box.first_query + r)` in
/// a read-only tensor laid out with those leading axes.
#[cube]
fn read_row_offset<T: CubePrimitive>(tensor: &Tensor<T>, slot_box: &SlotBox, r: usize) -> usize {
    slot_box.batch * tensor.stride(0)
        + slot_box.kv * tensor.stride(1)
        + slot_box.head * tensor.stride(2)
        + (slot_box.first_query + r) * tensor.stride(3)
}

/// Element offset of `(slot_box.batch, slot_box.kv, slot_box.head, slot_box.first_query + r)` in
/// a 4D+ tensor laid out with those leading axes.
#[cube]
fn slot_row_offset<T: CubePrimitive>(
    tensor: &mut Tensor<T>,
    slot_box: &SlotBox,
    r: usize,
) -> usize {
    slot_box.batch * tensor.stride(0)
        + slot_box.kv * tensor.stride(1)
        + slot_box.head * tensor.stride(2)
        + (slot_box.first_query + r) * tensor.stride(3)
}

/// Store `value` at row `r` of `logsumexp` from lane 0.
#[cube]
fn store_lane0_logsumexp<EA: Float>(
    logsumexp: &mut Tensor<EA>,
    slot_box: &SlotBox,
    r: usize,
    value: EA,
) {
    let at = slot_row_offset(logsumexp, slot_box, r);
    if UNIT_POS_PLANE == 0 {
        logsumexp[at] = value;
    }
}

/// Write a plane's normalized output lines for row `r` of `slot_box` into `out`.
#[cube]
fn write_merged_row<EA: Float, E: Float, N: Size>(
    out: &mut Tensor<E>,
    slot_box: &SlotBox,
    r: usize,
    merged: &Array<Vector<EA, N>>,
    #[comptime] width: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let PlaneSplitKeysMergeMicrokernel { units, val_dim, .. } = slots;
    let lines = val_dim / width;
    let elements = lines.div_ceil(units);
    let lane = UNIT_POS_PLANE as usize;

    let row_start = slot_row_offset(out, slot_box, r);
    let element_stride = out.stride(4);

    #[unroll]
    for e in 0..elements {
        let line = lane + e * units;
        if line < lines {
            store_merged_line::<EA, E, N>(out, row_start, element_stride, line, merged[e], width);
        }
    }
}

/// Store one vector `values` at `line` of `out` starting at `row_start`.
#[cube]
fn store_merged_line<EA: Float, E: Float, N: Size>(
    out: &mut Tensor<E>,
    row_start: usize,
    element_stride: usize,
    line: usize,
    values: Vector<EA, N>,
    #[comptime] width: usize,
) {
    #[unroll]
    for j in 0..width {
        out[row_start + (line * width + j) * element_stride] = E::cast_from(values.extract(j));
    }
}

/// One plane's share of the rows a group of planes split the keys of, merged from the slots
/// they left (`MergedSlotRow::new`) and written into `out`, normalized: of the group's first
/// `queries` rows, which lie from row `first_row` of the slots as `slots` states, the plane
/// merges each `r` whose remainder by the planes splitting the keys is `split`, its place among
/// them. `out`, and `logsumexp` where the caller asks for each row's, are windowed to the group's
/// rows. A row whose every slot saw nothing writes zeros, and the minimum value as its logsumexp.
#[cube]
pub fn plane_merge_rows_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the cube holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    first_row: usize,
    split: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let queries = slots.queries;
    let splits = slots.splits;

    #[unroll]
    for r in 0..queries {
        if r % splits == split {
            merge_slot_row::<EA, E, N>(
                slot_out, slot_max, slot_sum, out, logsumexp, first_row, r, splits, slots,
            );
        }
    }
}

/// One plane's rows merged from the slots the cubes that shared their keys left and written into
/// `out`, normalized: the first `rows` of the plane's queries, which lie from row `first_row` of
/// the slots as `slots` states, each from its first `holders` slots (`MergedSlotRow::new`).
/// `out`, and `logsumexp` where the caller asks for each row's, are windowed to the plane's rows.
/// A row whose every slot saw nothing writes zeros, and the minimum value as its logsumexp.
#[cube]
pub fn plane_merge_slot_rows_microkernel<EA: Float, E: Float, N: Size>(
    // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    first_row: usize,
    rows: usize,
    holders: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let queries = slots.queries;
    #[unroll]
    for r in 0..queries {
        if r < rows {
            merge_slot_row::<EA, E, N>(
                slot_out, slot_max, slot_sum, out, logsumexp, first_row, r, holders, slots,
            );
        }
    }
}

/// Row `r` of a plane's rows merged from its first `row_slots` slots, which lie from row
/// `first_row` of the slots as `slots` states (`MergedSlotRow::new`), and written into row `r` of
/// `out` normalized, and its logsumexp into `logsumexp` where the caller asks for it. A row whose
/// every slot saw nothing writes zeros, and the minimum value as its logsumexp.
#[cube]
fn merge_slot_row<EA: Float, E: Float, N: Size>(
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    first_row: usize,
    r: usize,
    row_slots: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let PlaneSplitKeysMergeMicrokernel { units, val_dim, .. } = slots;
    let width = N::value();
    let lines_of_value = comptime!(val_dim / width);
    let lane = UNIT_POS_PLANE as usize;

    let mut out = out.clone();
    let mut lines = out.flat_mut::<E, N>();
    let mut row = MergedSlotRow::<EA, N>::new(
        slot_out,
        slot_max,
        slot_sum,
        first_row + r,
        row_slots,
        slots,
    );

    #[comptime]
    match logsumexp {
        ComptimeOption::Some(logsumexp) => {
            if lane == 0 {
                let mut logsumexp = logsumexp.clone();
                logsumexp
                    .flat_mut::<EA, Const<1>>()
                    .write(r, Vector::cast_from(row.logsumexp()));
            }
        }
        ComptimeOption::None => {}
    }

    let merged = row.normalized();

    #[unroll]
    for e in 0..lines_of_value.div_ceil(units) {
        let line = lane + e * units;
        if line < lines_of_value {
            lines.write(r * lines_of_value + line, Vector::cast_from(merged[e]));
        }
    }
}

/// [`plane_merge_rows_microkernel`], its merged rows left undivided in slots rather than written:
/// of the first `rows`, row `r`'s line `l` at slot `first_slot + r · row_stride` times the lines
/// of a value, plus `l`, of `out`, its merged max and sum at that slot of `max` and `sum`. What a
/// merge across cubes reads is one slot a cube, whatever its planes.
#[cube]
pub fn plane_merge_rows_partial_microkernel<EA: Float, N: Size>(
    // Read only, taken as the cube holds them: cube code passes no `&mut` where a `&` is asked.
    slot_out: &mut [Vector<EA, N>],
    slot_max: &mut [EA],
    slot_sum: &mut [EA],
    out: &mut [Vector<EA, N>],
    max: &mut [EA],
    sum: &mut [EA],
    first_row: usize,
    split: usize,
    first_slot: usize,
    row_stride: usize,
    rows: usize,
    #[comptime] slots: PlaneSplitKeysMergeMicrokernel,
) {
    let queries = slots.queries;
    let PlaneSplitKeysMergeMicrokernel {
        units,
        val_dim,
        splits,
        ..
    } = slots;
    let width = N::value();
    let lines_of_value = comptime!(val_dim / width);

    let lane = UNIT_POS_PLANE as usize;

    #[unroll]
    for r in 0..queries {
        if r % splits == split && r < rows {
            let merged = MergedSlotRow::<EA, N>::new(
                slot_out,
                slot_max,
                slot_sum,
                first_row + r,
                splits,
                slots,
            );

            let slot = first_slot + r * row_stride;
            #[unroll]
            for e in 0..lines_of_value.div_ceil(units) {
                let line = lane + e * units;
                if line < lines_of_value {
                    out[slot * lines_of_value + line] = merged.lines[e];
                }
            }

            if lane == 0 {
                max[slot] = merged.max;
                sum[slot] = merged.sum;
            }
        }
    }
}

/// One row's slots merged into one partial, as a plane holds it: each unit's lines of the row's
/// unnormalized output, line `e` the row's line `lane + e · units`, and the row's merged max and
/// sum, the same on every unit. Itself a partial of the row where the slots held only some of its
/// keys, and the row's output once [`normalized`](Self::normalized).
#[derive(CubeType)]
struct MergedSlotRow<EA: Float, N: Size> {
    lines: Array<Vector<EA, N>>,
    max: EA,
    sum: EA,
}

#[cube]
impl<EA: Float, N: Size> MergedSlotRow<EA, N> {
    /// Row `row`'s slots merged by one plane, sharing the row's work: every unit reads every
    /// `units`-th slot's max to find the row's merged max and weighs its slots by `exp(max − merged
    /// max)`, the plane sums the weighed running sums, and each unit adds slots' outputs into its
    /// lines of the row, weighed by the weight the unit holding that slot hands round. Every weight
    /// is handed round before any output is read, so the reads of a row's slots are in flight
    /// together. A row whose every slot saw nothing merges to a sum of zero.
    ///
    /// A row of fewer lines than the plane has units would leave the units past them idle while the
    /// rest read every slot: where its lines are a power of two, the plane's units form groups of
    /// that many, each group reading every `groups`-th slot, and the groups' sums meet once every
    /// slot is read. A unit past the row's lines then holds its group's copy of line `lane %
    /// lines`.
    ///
    /// The slots lie in any memory, laid out as [`PlaneSplitKeysMergeMicrokernel`] states: device memory where
    /// cubes meet, shared memory where a cube's planes do. Only the first `holders` of a row's
    /// slots hold parts of it, as many as cubes shared its keys; the rest are not read.
    fn new(
        // Read only, taken as the kernel holds them: cube code passes no `&mut` where a `&` is
        // asked.
        slot_out: &mut [Vector<EA, N>],
        slot_max: &mut [EA],
        slot_sum: &mut [EA],
        row: usize,
        holders: usize,
        #[comptime] shape: PlaneSplitKeysMergeMicrokernel,
    ) -> MergedSlotRow<EA, N> {
        let PlaneSplitKeysMergeMicrokernel {
            units,
            val_dim,
            splits,
            ..
        } = shape;
        let width = slot_out.vector_size();
        let lines = comptime!(val_dim / width);
        let groups = comptime!(if lines < units && lines.is_power_of_two() {
            units / lines
        } else {
            1
        });

        let elements = lines.div_ceil(units);
        let rounds = splits.div_ceil(units);
        let per_group = units.min(splits).div_ceil(groups);

        let lane = UNIT_POS_PLANE as usize;
        let (group, line_lane) = match groups {
            1 => (0usize, lane),
            _ => (lane / lines, lane % lines),
        };

        let first_slot = row * splits;

        // The row's merged max, each unit reading every `units`-th slot's.
        let mut own_max = EA::min_value();
        #[unroll]
        for round in 0..rounds {
            let own = round * units + lane;
            if own < holders {
                own_max = max(own_max, slot_max[first_slot + own]);
            }
        }

        let merged = plane_max(own_max);

        // Each slot weighed to the merged max: its sum into the row's, its output into the lines.
        let mut sums = Array::<Vector<EA, N>>::new(elements);
        #[unroll]
        for e in 0..elements {
            sums[e] = Vector::cast_from(0u32);
        }

        let log2_e = EA::new(core::f64::consts::LOG2_E);
        let mut total = EA::from_int(0);
        #[unroll]
        for round in 0..rounds {
            let own = round * units + lane;
            let mut weight = EA::from_int(0);
            if own < holders {
                weight = ((slot_max[first_slot + own] - merged) * log2_e).exp2();
                total += weight * slot_sum[first_slot + own];
            }

            // The weight of the `k`-th slot this unit's group reads in the round, from the unit
            // holding it.
            let mut handed = Array::<EA>::new(per_group);
            #[unroll]
            for k in 0..per_group {
                handed[k] = match groups {
                    1 => plane_broadcast(weight, k as u32),
                    _ => plane_shuffle(weight, (k * groups + group) as u32),
                };
            }

            #[unroll]
            for k in 0..per_group {
                let index = round * units + k * groups + group;
                if index < holders {
                    let slot = first_slot + index;
                    #[unroll]
                    for e in 0..elements {
                        let line = line_lane + e * units;
                        if line < lines {
                            sums[e] += Vector::cast_from(handed[k]) * slot_out[slot * lines + line];
                        }
                    }
                }
            }
        }

        if groups > 1 {
            let across_groups = comptime!(UnitShare::Group {
                unit_bits: (units - 1) & !(lines - 1)
            });

            sums[0] = across_groups.reduce::<Vector<EA, N>>(sums[0], Monoid::Sum);
        }

        MergedSlotRow::<EA, N> {
            lines: sums,
            max: merged,
            sum: plane_sum(total),
        }
    }

    /// A row that has seen no key: the minimum value as its max, no sum, zero lines.
    fn empty(#[comptime] shape: PlaneSplitKeysMergeMicrokernel) -> MergedSlotRow<EA, N> {
        let PlaneSplitKeysMergeMicrokernel { units, val_dim, .. } = shape;
        let width = N::value();
        let lines = comptime!(val_dim / width);
        let elements = lines.div_ceil(units);
        let mut zeros = Array::<Vector<EA, N>>::new(elements);
        #[unroll]
        for e in 0..elements {
            zeros[e] = Vector::cast_from(0u32);
        }
        MergedSlotRow::<EA, N> {
            lines: zeros,
            max: EA::min_value(),
            sum: EA::from_int(0),
        }
    }

    /// `other`, a partial of the same row over other keys, merged into this one: each weighed to
    /// their merged max. Two partials that saw nothing merge to a sum of zero.
    fn absorb(&mut self, other: MergedSlotRow<EA, N>) {
        let log2_e = EA::new(core::f64::consts::LOG2_E);
        let merged = max(self.max, other.max);
        let own = ((self.max - merged) * log2_e).exp2();
        let theirs = ((other.max - merged) * log2_e).exp2();
        self.max = merged;
        self.sum = self.sum * own + other.sum * theirs;
        #[unroll]
        for e in 0..self.lines.len() {
            self.lines[e] =
                self.lines[e] * Vector::cast_from(own) + other.lines[e] * Vector::cast_from(theirs);
        }
    }

    /// One more key folded into the row, its online softmax rescaled: appended key `appended` of
    /// the box's key head, scored against the row's query, which starts at `query_row`, and its
    /// value added into the unit's lines. The plane shares the dot product, each unit reading every
    /// `units`-th element of the head.
    #[allow(clippy::too_many_arguments)]
    fn attend_appended<Q: Float, K: Float, V: Float>(
        &mut self,
        query: &Tensor<Q>,
        query_row: usize,
        key: &Tensor<K>,
        value: &Tensor<V>,
        slot_box: &SlotBox,
        appended: usize,
        scale: EA,
        #[comptime] head_dim: usize,
        #[comptime] shape: PlaneSplitKeysMergeMicrokernel,
    ) {
        let PlaneSplitKeysMergeMicrokernel { units, val_dim, .. } = shape;
        let lane = UNIT_POS_PLANE as usize;
        let width = N::value();
        let lines = comptime!(val_dim / width);
        let groups = comptime!(if lines < units && lines.is_power_of_two() {
            units / lines
        } else {
            1
        });
        let line_lane = match groups {
            1 => lane,
            _ => lane % lines,
        };

        // The key's value read first, beside the query and the key: none waits on the score.
        let value_row = slot_box.batch * value.stride(0)
            + slot_box.kv * value.stride(1)
            + appended * value.stride(2);
        let element_stride = value.stride(3);
        let elements = lines.div_ceil(units);
        let mut read = Array::<Vector<EA, N>>::new(elements);
        #[unroll]
        for e in 0..elements {
            let line = line_lane + e * units;
            let mut cells = Vector::<EA, N>::empty();
            if line < lines {
                #[unroll]
                for j in 0..width {
                    cells.insert(
                        j,
                        EA::cast_from(value[value_row + (line * width + j) * element_stride]),
                    );
                }
            }
            read[e] = cells;
        }

        let key_row =
            slot_box.batch * key.stride(0) + slot_box.kv * key.stride(1) + appended * key.stride(2);
        let mut dot = EA::from_int(0);
        #[unroll]
        for step in 0..head_dim.div_ceil(units) {
            let d = step * units + lane;
            if d < head_dim {
                dot += EA::cast_from(query[query_row + d * query.stride(4)])
                    * EA::cast_from(key[key_row + d * key.stride(3)]);
            }
        }
        let score = plane_sum(dot) * scale;

        let log2_e = EA::new(core::f64::consts::LOG2_E);
        let merged = max(self.max, score);
        let kept = ((self.max - merged) * log2_e).exp2();
        let weight = ((score - merged) * log2_e).exp2();
        self.max = merged;
        self.sum = self.sum * kept + weight;
        #[unroll]
        for e in 0..elements {
            self.lines[e] =
                self.lines[e] * Vector::cast_from(kept) + read[e] * Vector::cast_from(weight);
        }
    }

    /// The row's logsumexp, `max + ln(sum)`: the minimum value where no slot saw a key.
    fn logsumexp(&self) -> EA {
        select(
            self.sum > EA::from_int(0),
            self.max + self.sum.ln(),
            EA::min_value(),
        )
    }

    /// The unit's lines divided by the row's sum: the row's output, zero where no slot saw a key.
    fn normalized(&mut self) -> Array<Vector<EA, N>> {
        let recip = select(
            self.sum > EA::from_int(0),
            EA::from_int(1) / self.sum,
            EA::from_int(0),
        );

        #[unroll]
        for e in 0..self.lines.len() {
            self.lines[e] *= Vector::cast_from(recip);
        }

        self.lines
    }
}
