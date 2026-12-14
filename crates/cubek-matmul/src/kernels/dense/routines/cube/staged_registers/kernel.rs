use cubecl::tile::launch::{Destination, ServedDestination, ServedDestinationExpand};
use cubecl::tile::{Partitioning, StageStorage, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::matmul::cube::{CubeStagedRegistersWalk, cube_staged_registers_microkernel};

/// Every cube running its box, its units summing their blocks out of the stages the cube fills;
/// `O` is how the output is reached: a buffer, or a sink.
///
/// The walk is within the rhs: a batch whose entry of a table names no slab holds nothing, so its
/// cube takes no step and writes zeros.
#[cube(launch_unchecked)]
pub fn cube_staged_registers_matmul_kernel<EA: Numeric, E: Numeric, VO: Size, O: Destination>(
    lhs: &TileTensor<'_>,
    rhs: &TileTensor<'_>,
    out: &mut O::Arg<E>,
    partitioning: Partitioning,
    #[comptime] walk: CubeStagedRegistersWalk,
    #[comptime] storage: StageStorage,
    #[define(EA, E)] _elements: [ElemType; 2],
) {
    let a = lhs.tile(&partitioning);
    let b = rhs.tile(&partitioning);
    let dest = O::serve::<E, VO>(out, &partitioning);

    for cube in &partitioning {
        let b = b.at(&cube);
        cube_staged_registers_microkernel::<EA, O::Served<E>>(
            cube.walk_within(&b),
            &a.at(&cube),
            &b,
            &dest,
            &cube,
            walk,
            storage.clone(),
        );
    }
    dest.finish();
}
