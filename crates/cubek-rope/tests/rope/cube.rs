//! The cube routine: a group of a cube's units a row, the cube's groups heads at one position.

use cubek_rope::kernels::CubeRopeRoutine;
use cubek_test_utils::ScopeChecker;

use crate::rope::Rope;

/// Every setting turns every case: the routine is the floor, so it never declines.
#[test]
fn cube_routine_matches_the_reference() {
    let rope = Rope::new(CubeRopeRoutine);
    rope.check(rope.every_case());
}
