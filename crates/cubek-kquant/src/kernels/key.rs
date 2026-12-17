//! What tells two products apart for a caller that measures the routines ([`KQuantMatmulKey`]),
//! and the problem a key describes.

use crate::kernels::{KQuantFormat, KQuantMatmulCall, KQuantMatmulRoutineProblem};
use cubecl::ir::ElemType;
use cubecl::{self as cubecl, AutotuneKey};
use serde::{Deserialize, Serialize};

/// What makes two products by k-quant blocks want the same kernel.
///
/// The matrix's rows and columns are **exact**: a model's projection, fixed by its config. The
/// rows of activations are anchored, being what a caller varies: a prompt's length.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct KQuantMatmulKey {
    elem: ElemType,
    format: KQuantFormat,
    n: usize,
    k: usize,
    #[autotune(anchor(exp(min = 2, max = 16384, base = 2)))]
    m: usize,
}

/// The key of `call`'s activations, `[m, k]`, against its blocks.
impl From<&KQuantMatmulCall> for KQuantMatmulKey {
    fn from(call: &KQuantMatmulCall) -> Self {
        let shape = &call.lhs.binding().shape;
        let (m, k) = match shape[..] {
            [m, k] => (m, k),
            _ => (1, shape.last().copied().unwrap_or(0)),
        };
        Self::new(call.lhs.elem(), call.format, call.n, k, m)
    }
}

/// The problem a tuning key describes, at its bucket's rows.
impl From<&KQuantMatmulKey> for KQuantMatmulRoutineProblem {
    fn from(key: &KQuantMatmulKey) -> Self {
        Self {
            m: key.m,
            n: key.n,
            k: key.k,
            format: key.format,
            element: key.elem,
        }
    }
}
