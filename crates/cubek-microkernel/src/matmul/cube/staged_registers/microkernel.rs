use cubecl::tile::Stages;
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::stage::{Pipelining, RingRoom};
use cubecl::tile::{Region, Semiring, SoftwareMatmul, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, cube, prelude::*};

/// The comptime decisions a cube's staged register walk reads: how its units' sums run, how many
/// stages are in flight and the room its ring is laid out in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersWalk {
    /// The software matmul each unit's block opens as.
    pub block: SoftwareMatmul,
    /// Stages in flight while its units contract one, that one included.
    pub pipelining: Pipelining,
    /// The room its ring is laid out in, as its kernel selection counted the cube's shared memory
    /// in it ([`CubeStagedRegistersMicrokernel::room`](super::CubeStagedRegistersMicrokernel::room)).
    pub room: RingRoom,
}

/// One cube's box of the output, `c = a · b` over `run`, its run of `K`: the cube stages both
/// operands a step of `K` at a time, every unit contracts its block out of each stage in its own
/// registers, and once the walk ends each unit hands its block to `dest` at `cube`. `storage` is
/// how the stages hold their cells.
///
/// # Assumptions
///
/// - `walk.room` counts each slot at no fewer bytes than its stages declare and gives the ring no
///   more shared memory than the cube holds.
#[cube]
pub fn cube_staged_registers_microkernel<EA: Numeric, D: ServedDestination>(
    run: Walk,
    a: &Tile,
    b: &Tile,
    dest: &D,
    cube: &Region,
    #[comptime] walk: CubeStagedRegistersWalk,
    #[comptime] storage: StageStorage,
) {
    let c = dest.tile().at(cube);
    let mut sum = c.register_accumulator::<EA>(a, b, walk.block, Semiring::SumProd);
    sum.zero();

    let mut stages = Stages::smem_in(&run, a, b, storage, walk.pipelining, walk.room, None);
    stages.walk(run, |slot, stage| {
        let sum_stage = sum.at(stage);
        slot.consume(|a_stage, b_stage| {
            for plane in stage {
                let (sum_plane, a_plane, b_plane) =
                    (sum_stage.at(&plane), a_stage.at(&plane), b_stage.at(&plane));
                for unit in plane {
                    let (sum_unit, a_unit, b_unit) =
                        (sum_plane.at(&unit), a_plane.at(&unit), b_plane.at(&unit));
                    for step in unit {
                        let mut sum_step = sum_unit.at(&step);
                        sum_step.mma(&a_unit.at(&step), &b_unit.at(&step));
                    }
                }
            }
        });
    });
    stages.free();

    sum.consumed_by::<D>(dest, cube);
}
