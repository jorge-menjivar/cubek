//! One rotary embedding as its launches read it ([`RopeCall`]).

use cubecl::client::Client;
use cubek_microkernel::rope::RopePairing;
use cubek_std::tensor::PlainTensor;

/// One rotary embedding, as a launch reads it: `input`, `[b, h, l, d]`, turned at the angles the
/// tables `cos` and `sin`, `[p, r / 2]` in the input's element, hold for the positions
/// `positions`, `[b, l]` or `[1, l]` integers, its first `r` channels paired as `pairing` says,
/// each row first RMS-normalized where `norm` is set, all on `client`'s device.
#[derive(Clone)]
pub struct RopeCall {
    pub client: Client,
    pub input: PlainTensor,
    pub cos: PlainTensor,
    pub sin: PlainTensor,
    pub positions: PlainTensor,
    pub pairing: RopePairing,
    pub norm: Option<RopeNorm>,
}

/// The RMS norm a row takes before it is turned: `x / sqrt(mean(x²) + epsilon) · weight` over its
/// `d` channels, the mean square in `f32`, the quotient rounded to the element and then multiplied
/// by `weight` in it, as the RMS norm stores a row. The query and key norm of Qwen3 and Gemma 3,
/// which those models apply to every head before its rotation. (OLMo 2 normalizes the whole
/// projection before it splits it into heads, which this is not.)
///
/// `weight` is `[d]`, one weight every head shares, or `[h, d]`, one a head: the heads of a
/// projection that packs queries and keys, each part with its own norm, turned in one launch.
#[derive(Clone)]
pub struct RopeNorm {
    /// `[d]` or `[h, d]`, in the input's element.
    pub weight: PlainTensor,
    pub epsilon: f32,
}
