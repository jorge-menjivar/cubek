//! The cube staged register routine: a cube stages its box in shared memory a step of `K` at a
//! time, and every unit sums a block of it in its registers. What stages a product no plane of
//! the device contracts with a matrix instruction: it declines the others, and a setting whose
//! units along `n` fill no row of the plane the device launches, so every test takes its
//! refusals as it states them. The settings one unit along `n` run on a CPU's plane of one unit
//! too, which the routine never lists there.

use cubecl::tile::stage::Pipelining;
use cubecl::zspace::shape;
use cubek_matmul::kernels::{
    CubeStagedRegistersMatmulRoutine, CubeStagedRegistersMatmulRoutineSettings,
};
use cubek_microkernel::matmul::cube::CubeStagedRegistersMatmulMicrokernelSettings;
use cubek_std::microkernel::StageLayout;
use cubek_test_utils::ScopeChecker;

use crate::matmul::{Broadcast, Declines, F16, F32, Product};
use crate::tiled::ByRoutine;

const LEAD: CubeStagedRegistersMatmulMicrokernelSettings =
    CubeStagedRegistersMatmulMicrokernelSettings::DEFAULT;

/// The lead one stage at a time: what the other cuts vary.
const SINGLE: CubeStagedRegistersMatmulMicrokernelSettings = LEAD.pipelined(Pipelining::SINGLE);

/// The routine at `microkernel`, its cubes in the grid's order.
fn on_grid(
    microkernel: CubeStagedRegistersMatmulMicrokernelSettings,
) -> CubeStagedRegistersMatmulRoutineSettings {
    CubeStagedRegistersMatmulRoutineSettings::on_grid(microkernel)
}

/// The lead and the settings that change how a stage is cut: blocks of each shape, other units
/// along `n`, other planes, deeper and shallower stages, one or two in flight, padded rows,
/// partials, and the settings the routine lists. One unit along `n`, which a CPU's plane holds,
/// with each of two stages, partials, padded rows and other depths, so a CPU runs them too.
fn settings() -> Vec<CubeStagedRegistersMatmulRoutineSettings> {
    let one = SINGLE.units_along_n(1);
    [
        LEAD,
        SINGLE,
        SINGLE.block(4, 8),
        SINGLE.block(8, 4),
        SINGLE.block(8, 8),
        SINGLE.units_along_n(16),
        SINGLE.units_along_n(4),
        SINGLE.on_planes(4, 1),
        SINGLE.on_planes(1, 4),
        SINGLE.steps(1),
        SINGLE.steps(4),
        SINGLE.laid(StageLayout::PaddedRows),
        SINGLE.with_partials(),
        LEAD.with_partials(),
        LEAD.block(8, 4),
        LEAD.block(8, 8),
        SINGLE.block(4, 8).steps(4),
        one,
        one.pipelined(Pipelining::DOUBLE),
        one.block(8, 4).pipelined(Pipelining::DOUBLE),
        one.pipelined(Pipelining::DOUBLE).with_partials(),
        one.with_partials(),
        one.laid(StageLayout::PaddedRows),
        one.steps(1),
        one.steps(4),
    ]
    .into_iter()
    .map(on_grid)
    .collect()
}

/// The lead on every shape a product takes: boxes it divides and boxes it does not, a single
/// row or column, an lhs laid along `m`, an rhs either way, batches stated on both sides,
/// broadcast, and read through a stride of zero.
#[test]
fn the_staged_registers_lead_matches_the_host_on_every_shape() {
    let staged = ByRoutine::new(CubeStagedRegistersMatmulRoutine, Declines::AsItStates);
    let products = [
        Product::of(F32).m(128).n(64).k(64).rhs_along_k(),
        Product::of(F32).m(128).n(64).k(64),
        Product::of(F16).m(256).n(256).k(256).rhs_along_k(),
        Product::of(F16).m(256).n(256).k(256),
        Product::of(F32).m(37).n(41).k(53).rhs_along_k(),
        Product::of(F32).m(37).n(41).k(53),
        Product::of(F16).m(37).n(41).k(53).rhs_along_k(),
        Product::of(F32).m(1).n(64).k(64).rhs_along_k(),
        Product::of(F32).m(64).n(1).k(64),
        Product::of(F32).m(7).n(8).k(8).lhs_along_m(),
        Product::of(F16).m(256).n(128).k(64).lhs_along_m(),
        Product::of(F32)
            .m(33)
            .n(64)
            .k(64)
            .lhs_along_m()
            .batched(shape![2], shape![2]),
        Product::of(F32)
            .m(30)
            .n(20)
            .k(32)
            .rhs_along_k()
            .batched(shape![2], shape![2]),
        Product::of(F32)
            .m(16)
            .n(16)
            .k(32)
            .batched(shape![4, 1], shape![1, 3]),
        Product::of(F32)
            .m(64)
            .n(64)
            .k(128)
            .rhs_along_k()
            .batched(shape![2], shape![2])
            .broadcast(Broadcast::LhsBatch),
        Product::of(F32)
            .m(64)
            .n(64)
            .k(128)
            .batched(shape![2], shape![2])
            .broadcast(Broadcast::RhsBatch),
        // A model's projections: a weight laid along `K`, a box the rows do not fill.
        Product::of(F16).m(100).n(1024).k(2048).rhs_along_k(),
        Product::of(F16).m(64).n(512).k(1024).rhs_along_k(),
    ];
    staged.check(staged.at([on_grid(LEAD), on_grid(LEAD.units_along_n(1))], &products));
}

/// Every setting that cuts a stage another way, on the products of many rows and of few, an
/// rhs laid along `K` among them.
#[test]
fn every_staged_registers_cut_matches_the_host() {
    let staged = ByRoutine::new(CubeStagedRegistersMatmulRoutine, Declines::AsItStates);
    let products = [
        Product::many_rows(),
        Product::few_rows(),
        vec![
            Product::of(F16).m(256).n(256).k(256).rhs_along_k(),
            Product::of(F16).m(37).n(41).k(53).rhs_along_k(),
        ],
    ]
    .concat();
    staged.check(staged.at(settings(), &products));
}

/// Every setting the routine lists on this device: none on a CPU.
#[test]
fn every_staged_registers_setting_matches_the_host() {
    let staged = ByRoutine::new(CubeStagedRegistersMatmulRoutine, Declines::AsItStates);
    let products = [
        Product::many_rows(),
        vec![Product::of(F16).m(128).n(256).k(512).rhs_along_k()],
    ]
    .concat();
    staged.check(staged.at_every_setting(&products));
}

/// Every cut sums an `i32` product exactly, in `i32`.
#[test]
fn every_staged_registers_cut_sums_i32_exactly() {
    let staged = ByRoutine::new(CubeStagedRegistersMatmulRoutine, Declines::AsItStates);
    staged.check(staged.at(settings(), &Product::integers(32)));
}

/// `f16` inputs into an `f32` output: the sum is cast to the output's element as it drains.
#[test]
fn the_staged_registers_lead_writes_a_wider_output() {
    let staged = ByRoutine::new(CubeStagedRegistersMatmulRoutine, Declines::AsItStates);
    let product = Product::of(F16).m(64).n(48).k(96).writing(F32);
    let leads = [LEAD, LEAD.units_along_n(1)].map(on_grid);
    staged.check(staged.at(leads, &[product]));
}
