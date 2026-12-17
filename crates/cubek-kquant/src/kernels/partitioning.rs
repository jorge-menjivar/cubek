//! How the cube routine places its units' boxes over the output.

use crate::kernels::KQuantTile;
use cubecl::tile::{Levels, Partitioning, Space, space::ComputeScope};
use cubek_std::matmul_dimensions::{M, N};

/// How the cube routine places its units' boxes over the output: a cube for every box of
/// `bm × bn`, the column boxes along the grid's `x` and the row boxes along its `y`, and inside a
/// cube its units, a row of `plane_width` of them a plane.
///
/// The kernel interleaves a unit's rows and columns with the other units' a line of four apart,
/// which the levels do not state: they state how many units a cube holds and how many cubes the
/// output takes, which is all the launch reads off them.
///
/// # Assumptions
///
/// - `plane_width` divides the cube's units, along the columns first.
///
/// # Guarantees
///
/// - Every output falls in exactly one cube's box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KQuantPartitioning {
    partitioning: Partitioning,
}

impl KQuantPartitioning {
    /// `space`, the output's rows and columns, cut into `tile`'s boxes, a cube's units launched
    /// as planes of `plane_width`.
    pub fn new(space: Space, tile: &KQuantTile, plane_width: usize) -> Self {
        let (um, un) = (tile.bm / tile.tm, tile.bn / tile.tn);
        let along_n = un.min(plane_width);
        let along_m = plane_width / along_n;
        let levels = Levels::leaf(&[(M, tile.tm), (N, tile.tn)])
            .units(&[(M, along_m), (N, along_n)])
            .planes(&[(M, um / along_m), (N, un / along_n)])
            .cubes(&[N, M])
            .build();
        Self {
            partitioning: Partitioning::new(space, levels),
        }
    }

    /// The widest plane, at most `dispatched` units, that divides a cube of `tile` along its
    /// columns then its rows.
    pub fn plane_width(tile: &KQuantTile, dispatched: usize) -> usize {
        let (um, un) = (tile.bm / tile.tm, tile.bn / tile.tn);
        let mut width = dispatched.min(um * un).max(1).next_power_of_two();
        while width > 1 {
            let along_n = un.min(width);
            if width.is_multiple_of(along_n)
                && un.is_multiple_of(along_n)
                && um.is_multiple_of(width / along_n)
                && width <= dispatched
            {
                break;
            }
            width /= 2;
        }
        width
    }

    /// The box one cube covers.
    pub fn cube_box(&self) -> Space {
        self.partitioning.box_of(ComputeScope::Cube)
    }

    /// The tile engine's partitioning, for the grid.
    pub fn as_tile(&self) -> &Partitioning {
        &self.partitioning
    }
}
