//! The cube a unit routine groups its units in.

use core::num::NonZeroUsize;
use cubecl::tile::space::UnitCube;
use cubek_std::Hardware;
use cubek_std::routine::CubeResources;

/// The cube a unit routine groups `planes` planes in. The units cooperate on nothing, so each
/// plane is as wide as [`Hardware::unit_plane_width`] makes one: any width is correct.
pub(super) fn unit_cube(hw: &Hardware, planes: NonZeroUsize) -> (UnitCube, CubeResources) {
    let planes = planes.get();
    let plane_width = hw.unit_plane_width(planes);
    let cube = UnitCube {
        plane_unit_count: plane_width as usize,
        plane_count: planes,
    };
    let resources = CubeResources {
        plane_width,
        shared_memory: 0,
    };
    (cube, resources)
}
