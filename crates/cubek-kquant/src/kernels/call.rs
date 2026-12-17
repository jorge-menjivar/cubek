//! One product as its launches read it ([`KQuantMatmulCall`]).

use crate::kernels::KQuantFormat;
use cubecl::client::Client;
use cubek_std::tensor::PlainTensor;

/// One product, as a launch reads it: `lhs`, `[m, k]` rows of a float, times the transpose of the
/// matrix `blocks` holds, `n` rows of `k` values as `format`'s blocks in `u32` words, all on
/// `client`'s device. The output is `[m, n]` in `lhs`'s element.
#[derive(Clone)]
pub struct KQuantMatmulCall {
    pub client: Client,
    pub lhs: PlainTensor,
    pub blocks: PlainTensor,
    pub n: usize,
    pub format: KQuantFormat,
}
