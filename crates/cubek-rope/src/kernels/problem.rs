//! The problem a routine computes.

use cubecl::ir::ElemType;
use cubecl::tile::Space;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tune::Work;
use cubek_microkernel::rope::{B, D, H, L, RopeOperand, RopeOperands, RopePairing, RopeWorkItem};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubeStaging, GlobalStream};
use cubek_std::routine::EstimatedProblem;

/// `out[b, h, l] = x[b, h, l] · cos[p] + rotate(x[b, h, l]) · sin[p]` with `p = positions[b, l]`,
/// over `batch` entries of `heads` heads at `seq` positions, rows of `dim` channels whose first
/// `rotary` are turned, each row RMS-normalized first where `norm` is set, as the host describes
/// it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopeRoutineProblem {
    pub batch: usize,
    pub heads: usize,
    pub seq: usize,
    /// The channels of a row.
    pub dim: usize,
    /// The channels turned, the row's first: twice the tables' columns.
    pub rotary: usize,
    /// The element the rows and the tables are stored in.
    pub element: ElemType,
    pub pairing: RopePairing,
    /// Whether each row is RMS-normalized over its `dim` channels before it is turned.
    pub norm: bool,
    /// The alignment of each operand's buffer in elements, over the dimensions this kind names.
    pub elem_alignments: RopeOperands<ElemAlignment>,
    /// Bytes each operand's view starts past its buffer's own start.
    pub start_bytes: RopeOperands<u64>,
}

impl RopeRoutineProblem {
    /// Whether the problem has no element to turn: no rows, or rows of no width.
    pub fn is_empty(&self) -> bool {
        self.batch * self.heads * self.seq * self.dim == 0
    }

    /// What every microkernel of this problem is handed, its operands bound at `width`.
    ///
    /// # Assumptions
    ///
    /// - `width` divides both parts of the row, as [`widest_width`](Self::widest_width) does.
    pub fn work_item_at_width(&self, width: usize) -> RopeWorkItem {
        RopeWorkItem {
            element: self.element,
            dim: self.dim,
            rotary: self.rotary,
            pairing: self.pairing,
            norm: self.norm,
            lane_count: width,
        }
    }

    /// The widest width the operands bind at on `hw`: what their binding requires
    /// ([`binding_requirements`](Self::binding_requirements)), each read along both parts of the
    /// row ([`RopeOperand::require_along_row`]), settled at the device's widest read.
    ///
    /// # Guarantees
    ///
    /// - At least one, at most the device's widest read of the element, and dividing both parts of
    ///   the row.
    pub fn widest_width(&self, hw: &Hardware) -> usize {
        let mut vectorization = Vectorization::new();
        RopeOperand::require_along_row(self.dim, self.rotary, &mut vectorization);
        for requirement in self.binding_requirements() {
            vectorization.require(requirement);
        }
        vectorization.width(RopeOperand::Input, |_| hw.vector_ceiling(self.element))
    }

    /// What binding the operands requires of their width: each buffer's alignment and where its
    /// view starts.
    ///
    /// # Guarantees
    ///
    /// - Two alignments for each operand: its buffer's, and its view's start.
    pub fn binding_requirements(
        &self,
    ) -> impl Iterator<Item = VectorRequirement<RopeOperand>> + '_ {
        RopeOperand::ALL.into_iter().flat_map(move |operand| {
            let start = ElemAlignment::at_start(self.start_bytes.get(operand), self.element.size());
            [self.elem_alignments.get(operand), start]
                .map(|alignment| VectorRequirement::Aligned { operand, alignment })
        })
    }

    /// Every dimension of the problem at its extent: what a routine partitions.
    pub fn space(&self) -> Space {
        Space::new(&[
            (B, self.batch),
            (H, self.heads),
            (L, self.seq),
            (D, self.dim),
        ])
    }

    /// How one cube walks its box, `cube_box`, heads at one position: each row read once and
    /// written once, and the row of either table its position names read once, in one stage held
    /// while it computes; where the rows are normalized, the weight's row read once too, and the
    /// norm's operations beside the rotation's.
    pub fn cube_staging(&self, cube_box: &Space) -> CubeStaging {
        let rows = cube_box.extent(H);
        let size = self.element.size();
        let rows_stream = GlobalStream {
            bytes: (rows * self.dim * size) as u64,
            run_bytes: self.dim * size,
        };
        let table = GlobalStream {
            bytes: (self.rotary / 2 * size) as u64,
            run_bytes: self.rotary / 2 * size,
        };
        let mut reads = vec![rows_stream, table, table];
        let mut operations = Self::OPERATIONS * rows * self.rotary;
        if self.norm {
            reads.push(GlobalStream {
                bytes: (self.dim * size) as u64,
                run_bytes: self.dim * size,
            });
            operations += Self::NORM_OPERATIONS * rows * self.dim;
        }
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: operations as f64,
            reads,
            writes: vec![rows_stream],
            stages: 1,
            slot_count: 1,
            pipelining: cubecl::tile::stage::Pipelining::SINGLE,
            engine: cubecl::tile::launch::CopyEngine::Units,
            fill: cubecl::tile::launch::MoveFill::AsStored,
            drain_atomics: 0,
        }
    }

    /// A problem of dense rows of `element`, starting where their buffer does: what a key
    /// describes, and what a routine's pure tests prepare against.
    pub fn dense(
        heads: usize,
        seq: usize,
        dim: usize,
        rotary: usize,
        element: ElemType,
        pairing: RopePairing,
    ) -> Self {
        let row = ElemAlignment::dense_rows(dim);
        Self {
            batch: 1,
            heads,
            seq,
            dim,
            rotary,
            element,
            pairing,
            norm: false,
            elem_alignments: RopeOperands {
                input: row,
                out: row,
            },
            start_bytes: RopeOperands { input: 0, out: 0 },
        }
    }

    /// This problem, its rows RMS-normalized first where `norm` is set.
    pub fn normalized(self, norm: bool) -> Self {
        Self { norm, ..self }
    }

    /// The operations a rotated channel costs ([`demand`](EstimatedProblem::demand) names them).
    const OPERATIONS: usize = 3;

    /// The operations a normalized channel costs: its square, its share of the sum, its scaling
    /// and its weight.
    const NORM_OPERATIONS: usize = 4;
}

impl EstimatedProblem for RopeRoutineProblem {
    /// Each row read once and written once, the row of either table read once a position, and
    /// three operations a rotated channel: its two products and their sum. Where the rows are
    /// normalized, the weight read once and four operations a channel more.
    fn demand(&self) -> Work {
        let rows = self.batch * self.heads * self.seq;
        let tables = self.batch * self.seq * self.rotary;
        let (norm_ops, weight) = match self.norm {
            true => (Self::NORM_OPERATIONS * rows * self.dim, self.dim),
            false => (0, 0),
        };
        Work {
            compute_ops: Self::OPERATIONS * rows * self.rotary + norm_ops,
            bytes: (2 * rows * self.dim + tables + weight) * self.element.size(),
        }
    }
}
