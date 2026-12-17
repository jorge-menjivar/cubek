//! The problem a routine computes.

use crate::kernels::KQuantFormat;
use cubecl::ir::ElemType;
use cubecl::tile::Space;
use cubecl::tune::Work;
use cubek_std::matmul_dimensions::{M, N};
use cubek_std::routine::EstimatedProblem;

/// `out[m, n] = Σ_k lhs[m, k] · w[n, k]`, `w` a matrix of `n` rows of `k` values held as blocks of
/// `format`, `lhs` and `out` dense rows of `element`, as the host describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KQuantMatmulRoutineProblem {
    /// Rows of activations.
    pub m: usize,
    /// Rows of the blocks' matrix: the output's columns.
    pub n: usize,
    /// Values of a row, a multiple of 256.
    pub k: usize,
    pub format: KQuantFormat,
    /// The element the activations and the output are stored in.
    pub element: ElemType,
}

impl KQuantMatmulRoutineProblem {
    /// Whether the problem has no output to write.
    pub fn is_empty(&self) -> bool {
        self.m * self.n == 0
    }

    /// The output's dimensions at their extents: what a routine partitions. The contraction is
    /// walked inside a cube, never cut between cubes.
    pub fn space(&self) -> Space {
        Space::new(&[(M, self.m), (N, self.n)])
    }
}

impl EstimatedProblem for KQuantMatmulRoutineProblem {
    /// Two operations a product, the activations and the output read and written once in their
    /// element, and the blocks read once in their words.
    fn demand(&self) -> Work {
        let size = self.element.size();
        Work {
            compute_ops: 2 * self.m * self.n * self.k,
            bytes: (self.m * self.k + self.m * self.n) * size
                + 4 * self.format.matrix_words(self.n, self.k),
        }
    }
}
