//! What tells two rotary embeddings apart for a caller that measures the routines ([`RopeKey`]),
//! and the problem a key describes.

use crate::kernels::{RopeCall, RopeRoutineProblem};
use cubecl::ir::ElemType;
use cubecl::{self as cubecl, AutotuneKey};
use cubek_microkernel::rope::RopePairing;
use serde::{Deserialize, Serialize};

/// What makes two rotary embeddings want the same kernel.
///
/// The channels of a row and the channels turned are **exact**: a model's head dim and rotary
/// dim, fixed by its config, which the kernel compiles, and so is whether the rows are normalized
/// first. The heads and the positions are anchored, being what a caller varies: a decode step's
/// one position against a prompt's many.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct RopeKey {
    elem: ElemType,
    dim: usize,
    rotary: usize,
    pairing: RopePairing,
    norm: bool,
    #[autotune(anchor(exp(min = 1, max = 256, base = 2)))]
    heads: usize,
    /// The positions of every batch entry.
    #[autotune(anchor(exp(min = 1, max = 65536, base = 2)))]
    positions: usize,
}

/// The key of `call`'s input, `[b, h, l, d]`, against its tables.
impl From<&RopeCall> for RopeKey {
    fn from(call: &RopeCall) -> Self {
        let shape = &call.input.binding().shape;
        let (batch, heads, seq, dim) = match shape[..] {
            [batch, heads, seq, dim] => (batch, heads, seq, dim),
            _ => (1, 1, 1, shape.last().copied().unwrap_or(0)),
        };
        let rotary = 2 * call.cos.binding().shape.last().copied().unwrap_or(0);
        Self::new(
            call.input.elem(),
            dim,
            rotary,
            call.pairing,
            call.norm.is_some(),
            heads,
            batch * seq,
        )
    }
}

/// The problem a tuning key describes, at its buckets' heads and positions: dense rows of the
/// key's element, normalized first where the key says so.
impl From<&RopeKey> for RopeRoutineProblem {
    fn from(key: &RopeKey) -> Self {
        Self::dense(
            key.heads,
            key.positions,
            key.dim,
            key.rotary,
            key.elem,
            key.pairing,
        )
        .normalized(key.norm)
    }
}
