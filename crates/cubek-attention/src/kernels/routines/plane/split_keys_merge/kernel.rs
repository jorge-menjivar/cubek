use cubecl::tile::Partitioning;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::attention::{B, G, KV, Q};
use cubek_microkernel::split_keys_merge::SlotBox;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;

/// A plane for every query merging the query's slots into the output, and into the query's
/// logsumexp where the launch binds one: the query, head of the group, key head and batch are the
/// origin of the cube's region of `partitioning`.
///
/// - `out`: the attention's output `[b, kv, g, q, dv]`, written.
/// - `logsumexp`: each query's logsumexp `[b, kv, g, q]`, written where bound.
/// - `slot_out`: every slot's unnormalized output `[b, kv, g, q, splits, dv]`, read.
/// - `slot_max`: every slot's running max `[b, kv, g, q, splits]`, read.
/// - `slot_sum`: every slot's running sum, beside the max, read.
#[cube(launch_unchecked)]
pub fn plane_split_keys_merge_attention_kernel<EA: Float, E: Float, N: Size>(
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    partitioning: Partitioning,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    // The cube level's walk holds one region a cube: its query of one head, key head and batch.
    let cube = partitioning.walk().region(0);
    let slot_box = SlotBox::new::<EA>(
        slot_max,
        cube.origin(B),
        cube.origin(KV),
        cube.origin(G),
        cube.origin(Q),
        merge.queries(),
    );

    merge.runtime().merge::<EA, E, N>(
        slot_out,
        slot_max,
        slot_sum,
        out,
        logsumexp,
        &slot_box,
        merge.splits(),
    );
}

/// [`plane_split_keys_merge_attention_kernel`], each query's merged row then attending the keys
/// its sequence's positions append past the cache
/// ([`AppendedKeys`](crate::kernels::AppendedKeys)), which no slot holds.
///
/// - `query`: the attention's query `[b, kv, g, q, d]`, viewed as `out` is, read.
/// - `key`, `value`: the appended keys `[b, kv, a, d]` and values `[b, kv, a, dv]`, read; a query
///   sees those up to its position where `causal`, every one otherwise.
/// - `scale`: what each dot product takes before the softmax.
/// - the others: as [`plane_split_keys_merge_attention_kernel`]'s.
#[cube(launch_unchecked)]
pub fn plane_split_keys_merge_attention_appended_kernel<
    EA: Float,
    E: Float,
    QE: Float,
    KE: Float,
    VE: Float,
    N: Size,
>(
    out: &mut Tensor<E>,
    logsumexp: ComptimeOption<&mut Tensor<EA>>,
    slot_out: &mut Tensor<Vector<EA, N>>,
    slot_max: &mut Tensor<EA>,
    slot_sum: &mut Tensor<EA>,
    query: &Tensor<QE>,
    key: &Tensor<KE>,
    value: &Tensor<VE>,
    scale: f32,
    partitioning: Partitioning,
    #[comptime] causal: bool,
    #[comptime] head_dim: usize,
    #[comptime] merge: PlaneSplitKeysMergeMicrokernel,
    #[define(EA, E, QE, KE, VE)] _elements: [ElemType; 5],
) {
    let cube = partitioning.walk().region(0);
    let slot_box = SlotBox::new::<EA>(
        slot_max,
        cube.origin(B),
        cube.origin(KV),
        cube.origin(G),
        cube.origin(Q),
        merge.queries(),
    );

    merge.runtime().merge_appended::<EA, E, QE, KE, VE, N>(
        slot_out,
        slot_max,
        slot_sum,
        query,
        key,
        value,
        out,
        logsumexp,
        &slot_box,
        merge.splits(),
        scale,
        causal,
        head_dim,
    );
}
