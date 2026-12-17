use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::CubeStagedRegistersMatmulResolved;

/// Every cube running its box, its units summing their blocks out of the stages the cube fills;
/// `O` is how the output is reached: a buffer, or a sink.
///
/// The walk is within the rhs, which it reads whole: its routine declines a product read through a
/// table.
///
/// # Operand Leaves
///
/// - `lhs`: plain `[batches.., M, K]` tile tensor bound through `partitioning`; overhanging
///   coordinates are zero-masked by its launcher spec.
/// - `rhs`: plain `[batches.., K, N]` tile tensor bound through `partitioning`; overhanging
///   coordinates are zero-masked by its launcher spec.
/// - `out`: destination operand `O::Arg<E>` served at vector width `VO` over `[batches.., M, N]`;
///   must not alias `lhs` or `rhs`, with overhanging writes masked by its spec.
#[cube(launch_unchecked)]
pub fn cube_staged_registers_matmul_kernel<EA: Numeric, E: Numeric, VO: Size, O: Destination>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedRegistersMatmulResolved,
    #[comptime] storage: StageStorage,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);

    for cube in &partitioning {
        let b = b.at(&cube);
        walk.runtime().matmul::<EA, O::Served<E>>(
            cube.walk_within(&b),
            &a.at(&cube),
            &b,
            &dest,
            &cube,
            storage.clone(),
        );
    }
    dest.finish();
}
