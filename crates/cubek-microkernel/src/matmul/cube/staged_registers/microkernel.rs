use super::base::CubeStagedRegistersMatmulMicrokernel;
use crate::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubecl::tile::Stages;
use cubecl::tile::launch::{ServedDestination, ServedDestinationExpand};
use cubecl::tile::stage::{Pipelining, RingRoom};
use cubecl::tile::{Region, Semiring, SoftwareMatmul, StageStorage, Tile, Walk};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};

/// A cube staged register microkernel as its kernel runs it: the unit microkernel each unit runs
/// on its block of every step of a stage, how its units' sums run, how many stages are in flight
/// and the room its ring is laid out in, as resolving counted it
/// ([`CubeStagedRegistersMatmulResolution`](super::CubeStagedRegistersMatmulResolution)).
///
/// # Assumptions
///
/// - Its room counts each slot at no fewer bytes than its stages declare and gives the ring no
///   more shared memory than the cube holds, as resolving counted it.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulResolved {
    /// What each unit runs on every step of `K` of a stage.
    #[cube(comptime)]
    unit: UnitRegistersMatmulMicrokernel,
    /// The software matmul each unit's block opens as.
    #[cube(comptime)]
    block: SoftwareMatmul,
    /// Stages in flight while its units contract one, that one included.
    #[cube(comptime)]
    pipelining: Pipelining,
    /// The room its ring is laid out in, as its kernel selection counted the cube's shared memory
    /// in it.
    #[cube(comptime)]
    room: RingRoom,
}

#[cube]
impl CubeStagedRegistersMatmulResolved {
    /// One cube's box of the output, `c = a · b` over `run`, its run of `K`: the cube stages both
    /// operands a step of `K` at a time, every unit contracts its block out of each stage in its
    /// own registers, and once the walk ends each unit hands its block to `dest` at `cube`.
    /// `storage` is how the stages hold their cells.
    ///
    /// # Assumptions
    ///
    /// - Every unit of the cube calls it with the same `run`, `cube` and `storage`.
    /// - A cube barrier comes between this call's last read of its ring and the next write into
    ///   that shared memory, such as the next box's first stage fill.
    ///
    /// # Guarantees
    ///
    /// - `dest` receives the cube's box at `cube` once, each unit handing over its own block out
    ///   of its registers.
    pub fn matmul<EA: Numeric, D: ServedDestination>(
        &self,
        run: Walk,
        a: &Tile,
        b: &Tile,
        dest: &D,
        cube: &Region,
        #[comptime] storage: StageStorage,
    ) {
        cube_staged_registers_microkernel::<EA, D>(run, a, b, dest, cube, self.decisions(), storage)
    }
}

#[cube]
impl CubeStagedRegistersMatmulResolved {
    /// The decisions it was compiled with, as one value known before its kernel compiles.
    fn decisions(&self) -> comptime_type!(CubeStagedRegistersMatmulResolved) {
        comptime!(CubeStagedRegistersMatmulResolved {
            unit: self.unit,
            block: self.block,
            pipelining: self.pipelining,
            room: self.room,
        })
    }
}

impl CubeStagedRegistersMatmulResolved {
    /// `microkernel`, resolved, its ring laid out in `room`.
    pub(crate) fn new(microkernel: &CubeStagedRegistersMatmulMicrokernel, room: RingRoom) -> Self {
        Self {
            unit: *microkernel.unit(),
            block: microkernel.software_matmul(),
            pipelining: microkernel.pipelining(),
            room,
        }
    }
}

/// The body of [`CubeStagedRegistersMatmulResolved::matmul`], its decisions `walk`.
#[cube]
fn cube_staged_registers_microkernel<EA: Numeric, D: ServedDestination>(
    run: Walk,
    a: &Tile,
    b: &Tile,
    dest: &D,
    cube: &Region,
    #[comptime] walk: CubeStagedRegistersMatmulResolved,
    #[comptime] storage: StageStorage,
) {
    let unit_microkernel = walk.unit;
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
                        unit_microkernel
                            .runtime()
                            .matmul(&step, &sum_unit, &a_unit, &b_unit);
                    }
                }
            }
        });
    });
    stages.free();

    sum.consumed_by::<D>(dest, cube);
}
