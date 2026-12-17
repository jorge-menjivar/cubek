use super::kernel::cube_staged_registers_matmul_kernel;
use crate::kernels::{
    CubeOrderLabel, MatmulBinding, MatmulBlueprint, MatmulOutput, MatmulPartitioning,
    MatmulRoutine, MatmulRoutineProblem, MatmulTensors, MatmulView, UnitRegistersMatmulRoutine,
};
use cubecl::tile::launch::{Decline, DestinationLaunch, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubecl::tile::{Launcher, StageStorage, TileTensorLaunch};
use cubek_microkernel::matmul::cube::{
    CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulMicrokernelSettings,
    CubeStagedRegistersMatmulResolved,
};
use cubek_microkernel::matmul::plane::PlaneFragmentMatmulMicrokernel;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulRowsKind, MatmulWorkItem};
use cubek_std::Hardware;
use cubek_std::microkernel::{KernelEstimate, Microkernel};
use cubek_std::routine::{CubeResources, Grid, Routine};

/// `out = lhs · rhs` with every cube owning a box of the output, staged in shared memory a step of
/// `K` at a time, and every unit of the cube summing a block of the box out of each stage in its
/// own registers ([`CubeStagedRegistersMatmulMicrokernel`]).
///
/// The staged product no plane contracts with a matrix instruction
/// ([`planes_contract`](Self::planes_contract)): every product of a device that offers none, as an
/// RDNA2 GPU under Vulkan, or that commits to no plane width, which a matrix instruction's
/// fragments are laid out for; and a product of elements none of a device's instructions take,
/// such as an `f32` or an `i32` one beside `16-bit` shapes alone. There the cube staged routine
/// refuses the product, and the unit routine left reads both operands straight from global memory,
/// each value of the rhs once for every block of rows; here each is read once a cube. Where a
/// plane does contract the product, the cube staged routine stages the same boxes for its
/// fragments, and this one declines it. A product the cube staged routine refuses for a reason of
/// its own, though a plane contracts its elements, is left to the unit routines.
///
/// Its units issue no plane operation and exchange nothing through their plane, so a plane is
/// only a row of the cube's units, sized as the unit registers routine sizes one
/// ([`Hardware::unit_plane_width`]): the width the driver runs it at never changes what a unit
/// computes.
///
/// The cubes cover the output, one batch each.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedRegistersMatmulRoutine;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersMatmulRoutineSettings {
    pub microkernel: CubeStagedRegistersMatmulMicrokernelSettings,
    /// The order the cubes take their boxes in.
    pub cube_order: CubeOrder,
}

impl CubeStagedRegistersMatmulRoutineSettings {
    pub const DEFAULT: Self = Self::on_grid(CubeStagedRegistersMatmulMicrokernelSettings::DEFAULT);

    /// `microkernel`'s settings, its cubes in the grid's order.
    pub const fn on_grid(microkernel: CubeStagedRegistersMatmulMicrokernelSettings) -> Self {
        Self {
            microkernel,
            cube_order: CubeOrder::RowMajor,
        }
    }
}

impl core::fmt::Display for CubeStagedRegistersMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "cube-staged-registers-matmul {}{}",
            self.microkernel,
            CubeOrderLabel(self.cube_order)
        )
    }
}

pub type CubeStagedRegistersMatmulRoutineBlueprint =
    MatmulBlueprint<CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulRoutineWalk>;

/// What a cube staged register kernel walks, as its microkernel's resolution settled it
/// ([`CubeStagedRegistersMatmulMicrokernel::resolve`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeStagedRegistersMatmulRoutineWalk {
    /// The walk each cube runs.
    pub walk: CubeStagedRegistersMatmulResolved,
    /// How a stage the walk holds lays its cells out.
    pub storage: StageStorage,
}

impl CubeStagedRegistersMatmulRoutine {
    /// What a product a plane contracts with a matrix instruction is declined with
    /// ([`planes_contract`](Self::planes_contract)).
    pub const PLANES_CONTRACT: Decline = Decline::Unserved {
        why: "a plane of this device contracts this product with a matrix instruction at a width it commits to: the cube staged routine stages the box for its fragments",
    };

    /// What a setting with partials is declined with against a row rhs, which has no run along
    /// `K` for them to hold: the setting without them builds the same kernel, and races alone.
    pub const PARTIALS_OF_A_ROW_RHS: Decline = Decline::Unserved {
        why: "partials hold a col rhs's runs along K; against a row rhs this setting builds the kernel of the one without them",
    };

    /// `settings` as the kernel runs them on `item` of `problem`: each unit's block a whole
    /// number of its reads of each input, as the unit registers routine counts it
    /// ([`counted_block`](UnitRegistersMatmulRoutine::counted_block)).
    ///
    /// # Errors
    ///
    /// Where no microkernel of `settings` runs on `hw`, or with
    /// [`PARTIALS_OF_A_ROW_RHS`](Self::PARTIALS_OF_A_ROW_RHS) for partials against a row rhs.
    fn counted(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        view: &MatmulView,
        item: &MatmulWorkItem,
        settings: &CubeStagedRegistersMatmulMicrokernelSettings,
    ) -> Result<CubeStagedRegistersMatmulMicrokernelSettings, Decline> {
        let microkernel = CubeStagedRegistersMatmulMicrokernel::best(hw, item, settings)?;
        if settings.partials && !microkernel.partials_apply() {
            return Err(Self::PARTIALS_OF_A_ROW_RHS);
        }
        let block = UnitRegistersMatmulRoutine::counted_block(
            hw,
            problem,
            &view.space(),
            microkernel.unit(),
        );
        Ok(CubeStagedRegistersMatmulMicrokernelSettings { block, ..*settings })
    }

    /// Whether a setting listed before `settings` ([`settings`](Routine::settings)) builds, on
    /// `problem`, the kernel `settings` builds: each unit's block widened to whole reads of its
    /// inputs, the two count to one setting. False for a setting it does not list, and for one
    /// `prepare` declines.
    ///
    /// What a race reads to time each kernel once (`MatmulCandidate::prepare` passes over such a
    /// setting), never what [`prepare`](Routine::prepare) reads: whether a setting repeats
    /// another depends on the list it sits in, and a caller that names one launches it.
    pub fn repeats_an_earlier_setting(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &CubeStagedRegistersMatmulRoutineSettings,
    ) -> bool {
        let Ok(view) = MatmulView::new(problem, Self::ROWS_KIND) else {
            return false;
        };
        let item = view.work_item();
        let count = |settings| Self::counted(hw, problem, &view, &item, settings);
        let Ok(counted) = count(&settings.microkernel) else {
            return false;
        };
        let listed = Self::settings(hw);
        let earlier = match listed.iter().position(|listed| listed == settings) {
            Some(at) => &listed[..at],
            None => &[],
        };
        earlier.iter().any(|earlier| {
            earlier.cube_order == settings.cube_order
                && count(&earlier.microkernel).is_ok_and(|earlier| earlier == counted)
        })
    }

    /// Whether a plane of `hw` contracts `item` with a matrix instruction: the device commits to a
    /// plane width and offers a shape for the item's inputs and sum, as stated or rounded for one
    /// ([`MatmulWorkItem::rounded`]). What the cube staged routine's planes need of a float
    /// product, read per product: a device whose instructions take only some elements leaves the
    /// others to this routine.
    pub fn planes_contract(hw: &Hardware, item: &MatmulWorkItem) -> bool {
        let shape = |lhs, rhs| PlaneFragmentMatmulMicrokernel::matrix_unit(hw, lhs, rhs, item.sum);
        let stated = || shape(item.elements.lhs, item.elements.rhs).is_some();
        let rounded = || {
            item.rounded()
                .is_some_and(|read| shape(read, read).is_some())
        };
        hw.plane_dim().is_ok() && (stated() || rounded())
    }
}

impl Routine for CubeStagedRegistersMatmulRoutine {
    type Problem = MatmulRoutineProblem;
    type Microkernel = CubeStagedRegistersMatmulMicrokernel;
    type Settings = CubeStagedRegistersMatmulRoutineSettings;
    type Blueprint = CubeStagedRegistersMatmulRoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    /// Its microkernel's settings ([`CubeStagedRegistersMatmulMicrokernel::settings`]), its cubes
    /// in the grid's order, those whose planes hold whole rows of their units along `n` on `hw`
    /// ([`plane_units`](CubeStagedRegistersMatmulMicrokernel::plane_units)): none on a CPU, whose
    /// planes are one unit. Its own knob, the order its cubes take their boxes in, is not raced: strips
    /// along `m` or `n` measured the same as the grid's order, or slower, on every product
    /// measured. Which products a plane leaves to it is read per product, by
    /// [`prepare`](Self::prepare).
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedRegistersMatmulMicrokernel::settings(hw)
            .into_iter()
            .filter(|settings| {
                CubeStagedRegistersMatmulMicrokernel::plane_units(hw, settings).is_some()
            })
            .map(Self::Settings::on_grid)
            .collect()
    }

    /// Nothing of its own: it walks the cubes, and its microkernel makes every access.
    fn vectorize(
        microkernel: &CubeStagedRegistersMatmulMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        microkernel.vectorize(&partitioning.cube_space(), vectorization);
    }

    /// Nothing of its own: it distributes the cubes, and its microkernel walks the whole of every
    /// cube's box.
    fn estimate(
        problem: &MatmulRoutineProblem,
        blueprint: &CubeStagedRegistersMatmulRoutineBlueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let item = MatmulView::new(problem, CubeStagedRegistersMatmulRoutine::ROWS_KIND)
            .expect(MatmulView::PREPARED)
            .work_item();
        blueprint.microkernel.estimate(
            &item,
            &blueprint.partitioning.cube_space(),
            grid.planes(),
            estimate,
        );
    }

    /// One cube a box of the output, a plain product of one column role read through no table
    /// and no plane contracts with a matrix instruction
    /// ([`planes_contract`](CubeStagedRegistersMatmulRoutine::planes_contract)), its planes as
    /// wide as [`plane_units`](CubeStagedRegistersMatmulMicrokernel::plane_units) makes them,
    /// each unit's block a whole number of its reads of each input, as the unit registers routine
    /// counts it. A setting with partials against a row rhs is declined: it builds the kernel of
    /// the setting without them. A setting is never declined for where it sits in the list
    /// ([`repeats_an_earlier_setting`](Self::repeats_an_earlier_setting)), so a caller that names
    /// a setting launches it.
    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        problem.check_plain()?;
        problem.check_single_role()?;
        problem.check_unindexed()?;
        let view = MatmulView::new(problem, CubeStagedRegistersMatmulRoutine::ROWS_KIND)?;
        let item = view.work_item();
        if CubeStagedRegistersMatmulRoutine::planes_contract(hw, &item) {
            return Err(CubeStagedRegistersMatmulRoutine::PLANES_CONTRACT);
        }
        let counted = CubeStagedRegistersMatmulRoutine::counted(
            hw,
            problem,
            &view,
            &item,
            &settings.microkernel,
        )?;
        let microkernel = CubeStagedRegistersMatmulMicrokernel::best(hw, &item, &counted)?;
        let partitioning = view.partitioning(
            microkernel.statement().tiling,
            &[item.dimensions.m, item.dimensions.n],
            settings.cube_order,
            MatmulView::ONE_CUBE_A_BOX,
        );
        let resolved = microkernel.resolve(hw, &item, &partitioning.cube_space());
        let cube = CubeResources {
            plane_width: resolved.plane_width,
            shared_memory: resolved.shared_memory_bytes,
        };
        let grid = Grid::new(hw, partitioning.as_tile(), cube)?;
        let mut vectorization = Vectorization::new();
        Self::vectorize(&resolved.microkernel, &partitioning, &mut vectorization);
        let blueprint = MatmulBlueprint::new(
            hw,
            problem,
            resolved.microkernel,
            partitioning,
            vectorization,
            CubeStagedRegistersMatmulRoutineWalk {
                walk: resolved.walk,
                storage: resolved.storage,
            },
        );
        Ok((blueprint, grid))
    }
}

impl MatmulRoutine<CubeStagedRegistersMatmulMicrokernel, CubeStagedRegistersMatmulRoutineWalk>
    for CubeStagedRegistersMatmulRoutine
{
    /// A cube owns a box of the rows.
    const ROWS_KIND: MatmulRowsKind = MatmulRowsKind::Tiled;

    type Extras = ();

    fn bind_extras<Out: MatmulOutput>(
        _: &MatmulTensors<Out>,
        _: &Launcher,
        _: &CubeStagedRegistersMatmulRoutineBlueprint,
    ) -> Result<(), Decline> {
        Ok(())
    }

    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        _: (),
        blueprint: CubeStagedRegistersMatmulRoutineBlueprint,
        grid: Grid,
    ) {
        let [sum, _, _, out] = tensors.work_item().kernel_elements();
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Its shared memory is its ring's, laid out in the room `prepare` counted.
        unsafe {
            cube_staged_registers_matmul_kernel::launch_unchecked::<O>(
                tensors.client(),
                grid.launch.cube_count,
                grid.launch.cube_dim,
                blueprint.widths.out,
                binding.lhs,
                binding.rhs,
                O::arg(binding.out),
                binding.launcher.partitioning_arg(),
                blueprint.shared_memory.walk,
                blueprint.shared_memory.storage,
                [sum, out],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{MATMUL_INDEX_UNREAD, MATMUL_ROLES_UNSUPPORTED, MatmulIndex, SlabRows};
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind, IntKind};
    use cubek_microkernel::matmul::{MatmulLayout, MatmulOperand, MatmulReading};
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn fixtures() -> [Hardware; 7] {
        [
            devices::strix_halo(),
            devices::wgpu_no_subgroups(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
            devices::cpu_12(),
        ]
    }

    /// The `16 × 16 × 16` `f16` instruction summed in `f32`, the only one `hw` then offers.
    fn offering_f16(hw: Hardware) -> Hardware {
        devices::offering_cmma(
            hw,
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    fn prepare(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
        settings: &CubeStagedRegistersMatmulRoutineSettings,
    ) -> Result<(CubeStagedRegistersMatmulRoutineBlueprint, Grid), Decline> {
        CubeStagedRegistersMatmulRoutine::prepare(hw, problem, settings)
    }

    /// The products the tests below prepare: an aligned one, a ragged one and a short one, each
    /// with an lhs and an rhs laid either way.
    fn products() -> Vec<MatmulRoutineProblem> {
        let shapes = [(1, 128, 256), (37, 29, 19), (512, 4096, 4096)];
        let layouts = [MatmulLayout::Col, MatmulLayout::Row];
        shapes
            .into_iter()
            .flat_map(|(m, n, k)| {
                layouts.into_iter().flat_map(move |lhs| {
                    layouts.map(|rhs| {
                        MatmulRoutineProblem::dense(m, n, k, F16)
                            .laid(MatmulOperand::Lhs, lhs)
                            .laid(MatmulOperand::Rhs, rhs)
                    })
                })
            })
            .collect()
    }

    /// Every setting it lists prepares on every device described, those offering no matrix
    /// instruction, on ragged shapes and a short one, against an rhs laid either way, wherever it
    /// sits in the list; only a setting with partials against a row rhs declines, as building
    /// the kernel of the one without them. It lists settings on every GPU described, and none on
    /// a CPU, whose plane of one unit holds no row of its units.
    #[test]
    fn every_setting_prepares_on_every_device() {
        for hw in fixtures() {
            let listed = CubeStagedRegistersMatmulRoutine::settings(&hw);
            let on_cpu = hw.properties.hardware.num_cpu_cores.is_some();
            assert_eq!(listed.is_empty(), on_cpu, "{hw:?}");
            for settings in listed {
                for (m, n, k) in [(1, 128, 256), (37, 29, 19), (512, 4096, 4096)] {
                    for rhs in [MatmulLayout::Col, MatmulLayout::Row] {
                        let problem =
                            MatmulRoutineProblem::dense(m, n, k, F16).laid(MatmulOperand::Rhs, rhs);
                        match prepare(&hw, &problem, &settings) {
                            Ok(_) => {}
                            Err(decline)
                                if settings.microkernel.partials && rhs == MatmulLayout::Row =>
                            {
                                assert_eq!(
                                    decline,
                                    CubeStagedRegistersMatmulRoutine::PARTIALS_OF_A_ROW_RHS
                                )
                            }
                            Err(decline) => panic!("{settings} on {hw:?}: {decline:?}"),
                        }
                    }
                }
            }
        }
    }

    /// No two settings a race times build one kernel for a product: on every device described,
    /// for each of [`products`], the settings that prepare it and repeat no earlier one
    /// (`repeats_an_earlier_setting`) resolve to distinct microkernels, a row rhs widening the
    /// blocks to its reads included, and a setting said to repeat one builds an earlier one's.
    /// (The four listed today repeat none on these products; the check guards a longer list.)
    #[test]
    fn no_two_raced_settings_build_one_kernel() {
        for hw in fixtures() {
            for problem in products() {
                let mut built = Vec::new();
                for settings in CubeStagedRegistersMatmulRoutine::settings(&hw) {
                    let Ok((blueprint, _)) = prepare(&hw, &problem, &settings) else {
                        continue;
                    };
                    let repeats = CubeStagedRegistersMatmulRoutine::repeats_an_earlier_setting(
                        &hw, &problem, &settings,
                    );
                    assert_eq!(
                        repeats,
                        built.contains(&blueprint.microkernel),
                        "{settings} on {hw:?}, {problem:?}: {}",
                        blueprint.microkernel
                    );
                    if !repeats {
                        built.push(blueprint.microkernel);
                    }
                }
                assert!(!built.is_empty() || hw.properties.hardware.num_cpu_cores.is_some());
            }
        }
    }

    /// A weight of paired column roles, whose `n` is one role's columns, is declined: the
    /// region-handoff routine serves it.
    #[test]
    fn it_declines_paired_column_roles() {
        let hw = devices::rdna_range();
        let problem = MatmulRoutineProblem::dense(64, 128, 64, F16).in_roles(ColumnRoles::Pairs);
        assert_eq!(
            prepare(
                &hw,
                &problem,
                &CubeStagedRegistersMatmulRoutineSettings::DEFAULT
            )
            .map(|_| ()),
            Err(MATMUL_ROLES_UNSUPPORTED)
        );
    }

    /// A product read through a table, routed slabs or runs of `K`, is declined: no test checks
    /// its kernel against one, and the unit routines left serve it.
    #[test]
    fn it_declines_a_product_read_through_a_table() {
        let hw = devices::rdna_range();
        let settings = CubeStagedRegistersMatmulRoutineSettings::DEFAULT;
        let slab = MatmulIndex::Slab {
            slabs: 4,
            rows: SlabRows::PerBatch,
        };
        for index in [slab, MatmulIndex::RunOfK] {
            let problem = MatmulRoutineProblem {
                index: Some(index),
                ..MatmulRoutineProblem::dense(64, 64, 64, F16)
            };
            assert_eq!(
                prepare(&hw, &problem, &settings).map(|_| ()),
                Err(MATMUL_INDEX_UNREAD)
            );
        }
    }

    /// Where a device's one instruction takes `tf32`, a plane contracts an `f32` product read
    /// rounded to it, as where the process allows `tf32`, and this routine declines it; read as
    /// stored, no plane contracts it, and this routine serves it.
    #[test]
    fn an_f32_product_is_contracted_only_where_it_is_read_rounded() {
        let tf32 = ElemType::Float(FloatKind::TF32);
        let hw = devices::offering_cmma(
            devices::h100(),
            [MmaConfig {
                a_type: tf32,
                b_type: tf32,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 8,
            }],
        );
        assert!(PlaneFragmentMatmulMicrokernel::matrix_unit(&hw, tf32, tf32, F32).is_some());
        let problem = MatmulRoutineProblem::dense(256, 256, 256, F32);
        let item = MatmulView::new(&problem, CubeStagedRegistersMatmulRoutine::ROWS_KIND)
            .expect("a dense product has a view")
            .work_item();
        let read = |reading| MatmulWorkItem { reading, ..item };
        assert!(CubeStagedRegistersMatmulRoutine::planes_contract(
            &hw,
            &read(MatmulReading::Rounded)
        ));
        assert!(!CubeStagedRegistersMatmulRoutine::planes_contract(
            &hw,
            &read(MatmulReading::AsStored)
        ));
    }

    /// The grid launches the plane the microkernel lays its units over: as wide as the device
    /// dispatches one and the cube's unit budget leaves each of its planes, never the `128` a
    /// WebGPU adapter without subgroups fabricates, whose cube holds `256` units.
    #[test]
    fn the_grid_launches_the_plane_its_units_fill() {
        let problem = MatmulRoutineProblem::dense(512, 4096, 4096, F16)
            .laid(MatmulOperand::Rhs, MatmulLayout::Col);
        for hw in fixtures() {
            for settings in CubeStagedRegistersMatmulRoutine::settings(&hw) {
                let (blueprint, grid) = prepare(&hw, &problem, &settings)
                    .unwrap_or_else(|why| panic!("{settings} on {hw:?}: {why:?}"));
                let planes = settings.microkernel.planes.count();
                let width = hw.unit_plane_width(planes) as usize;
                assert_eq!(grid.planes().width, width, "{settings} on {hw:?}");
                assert_eq!(grid.planes().count, planes, "{settings} on {hw:?}");
                assert_eq!(blueprint.microkernel.units().count(), width);
                assert!(width * planes <= hw.properties.hardware.max_units_per_cube as usize);
            }
        }
        let default = CubeStagedRegistersMatmulRoutineSettings::DEFAULT;
        let (_, grid) = prepare(&devices::wgpu_no_subgroups(), &problem, &default)
            .expect("the default prepares without subgroups");
        assert_eq!(grid.planes().width, 64);
    }

    /// Where a plane contracts the product with a matrix instruction it declines it, and the
    /// cube staged routine stages it; it serves the products of the same device none of its
    /// instructions takes, and every product where the device commits to no plane width.
    #[test]
    fn it_serves_the_products_no_plane_contracts() {
        let settings = CubeStagedRegistersMatmulRoutineSettings::DEFAULT;
        let of = |element| MatmulRoutineProblem::dense(256, 256, 256, element);
        let i32_ = ElemType::Int(IntKind::I32);
        for hw in [
            offering_f16(devices::h100()),
            offering_f16(devices::strix_halo()),
        ] {
            assert_eq!(
                prepare(&hw, &of(F16), &settings).map(|_| ()),
                Err(CubeStagedRegistersMatmulRoutine::PLANES_CONTRACT),
                "{hw:?}"
            );
            for element in [F32, i32_] {
                assert!(prepare(&hw, &of(element), &settings).is_ok(), "{hw:?}");
            }
        }
        let range = offering_f16(devices::rdna_range());
        for element in [F16, F32, i32_] {
            assert!(prepare(&range, &of(element), &settings).is_ok());
        }
    }

    /// A unit reads as widely as the device does where that divides the problem, its block a
    /// whole number of those reads, as the unit registers routine counts it; an extent the
    /// device's read does not divide narrows it.
    #[test]
    fn the_widths_are_what_the_accesses_and_the_binding_admit() {
        let hw = devices::strix_halo();
        let widths = |m, n, k| {
            let problem = MatmulRoutineProblem::dense(m, n, k, F16);
            let settings = CubeStagedRegistersMatmulRoutineSettings::DEFAULT;
            let (blueprint, _) = prepare(&hw, &problem, &settings).expect("the default prepares");
            let widths = blueprint.widths;
            (widths.lhs, widths.rhs, widths.out)
        };
        assert_eq!(widths(256, 512, 64), (8, 8, 8));
        // The lhs is read along `k`, at a width that divides it.
        assert_eq!(widths(256, 512, 22), (2, 8, 8));
        // The rhs and the output along `n`, likewise.
        assert_eq!(widths(256, 516, 64), (8, 4, 4));
        assert_eq!(widths(256, 514, 64), (8, 2, 2));
    }
}
