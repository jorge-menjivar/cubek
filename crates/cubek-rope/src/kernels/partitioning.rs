//! How a rotary embedding routine places its microkernel's rows over a problem.

use cubecl::tile::{Levels, Partitioning, Space, space::ComputeScope};
use cubek_microkernel::rope::{B, H, L};

/// How a routine of this kind places its microkernel's rows over a problem: a cube for every box
/// of heads at one position of one batch entry, and inside the cube's box the levels the routine
/// and its microkernel state.
///
/// # Assumptions
///
/// - The levels inside a box leave a row whole in one cube.
///
/// # Guarantees
///
/// - Every row of every batch entry falls in exactly one cube's box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopePartitioning {
    partitioning: Partitioning,
}

impl RopePartitioning {
    /// `space`, every dimension of the problem, partitioned with `inside` a cube's box: the boxes
    /// of heads ride the grid's `x`, the positions its `y` and the batch entries its `z`.
    pub fn new(space: Space, inside: Levels) -> Self {
        Self {
            partitioning: Partitioning::new(space, inside.cubes(&[H, L]).batches(&[B]).build()),
        }
    }

    /// The box one cube covers: its heads, at one position of one batch entry, all of `D`.
    pub fn cube_box(&self) -> Space {
        self.partitioning.box_of(ComputeScope::Cube)
    }

    /// The partitioning a kernel compiles against: the batch, the heads and the sequence left to
    /// the launch, the channels compiled in, since a model's head dim is fixed and a key holds it
    /// exactly.
    ///
    /// # Guarantees
    ///
    /// - The same levels over the same space, only the batch, the heads and the sequence dynamic.
    pub fn to_kernel(&self) -> Partitioning {
        Partitioning::new(
            self.partitioning.space().clone().with_dynamic(&[B, H, L]),
            self.partitioning.levels().to_vec(),
        )
    }

    /// The tile engine's partitioning, for the launch and the binding.
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }
}
