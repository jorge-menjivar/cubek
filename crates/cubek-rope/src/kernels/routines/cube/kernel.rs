use cubecl::ir::ElemType;
use cubecl::tile::{Partitioning, TileTensor};
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_microkernel::rope::cube::CubeRopeMicrokernel;

/// Every cube, running its groups' rows, each RMS-normalized by `weight` and `epsilon` first where
/// the microkernel normalizes, which then holds both.
///
/// - `input`: the rows, `[b, h, l, d]`, read once.
/// - `out`: the turned rows, `[b, h, l, d]`, written once.
/// - `cos`, `sin`: the tables, dense, `[p, r / 2]`, at the operands' width.
/// - `positions`: the position of each row, `[b, l]` or `[1, l]`.
/// - `weight`: the norm's weight, dense, `[1, d]` or `[h, d]`, where the rows are normalized.
/// - `epsilon`: what the norm's mean square is offset by before its root.
/// - `partitioning`: the launch's cubes and the rows their groups own.
/// - `groups`: the groups of a cube, along `y`.
///
/// Only the rows and the output are operands of the launch's space, bound through its launcher
/// as `TileTensor`s. The tables are not: a row reads them at the row its position names, a value
/// read on the device, which no tile of the space states, so they are plain tensors indexed by
/// hand, as are the positions themselves. The norm's weight is read with them, as a plain
/// tensor on its head's row, clamped to the last so that a group past the heads' edge stays in
/// it. The output is written in place, not served through a `Destination`: nothing fuses into a
/// rotation's output yet.
#[cube(launch_unchecked)]
#[allow(
    clippy::clone_on_copy,
    reason = "the cube macro expands no dereference of a comptime option, only its clone"
)]
pub fn cube_rope_kernel<E: Float, N: Size, P: Int>(
    input: &TileTensor<'_>,
    out: &mut TileTensor<'_>,
    cos: &Tensor<Vector<E, N>>,
    sin: &Tensor<Vector<E, N>>,
    positions: &Tensor<P>,
    weight: ComptimeOption<&Tensor<Vector<E, N>>>,
    epsilon: ComptimeOption<f32>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeRopeMicrokernel,
    #[comptime] groups: usize,
    #[define(E, P)] _elements: [ElemType; 2],
) {
    let x = input.tile(&partitioning);
    let o = out.tile_mut(&partitioning);
    for cube in &partitioning {
        if microkernel.norm().is_some() {
            microkernel.runtime().normalized_rope::<E, N, P>(
                &cube,
                &x.at(&cube),
                &o.at(&cube),
                weight.clone().unwrap(),
                epsilon.clone().unwrap(),
                cos,
                sin,
                positions,
                groups,
            );
        } else {
            microkernel.runtime().rope::<E, N, P>(
                &cube,
                &x.at(&cube),
                &o.at(&cube),
                cos,
                sin,
                positions,
            );
        }
    }
}
