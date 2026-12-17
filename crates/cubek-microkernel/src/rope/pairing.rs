use serde::{Deserialize, Serialize};

/// Which channels a rotary embedding turns together, of the `r` it rotates.
///
/// The tables hold one cosine and one sine for each pair, `r / 2` of them, whichever the pairing:
/// pair `i` turns by column `i` of either table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RopePairing {
    /// Channel `i` with channel `i + r / 2`: the first half of the rotated channels against the
    /// second, the `rotate_half` of GPT-NeoX, Llama and Qwen as Hugging Face writes them.
    Halves,
    /// Channel `2i` with channel `2i + 1`: neighbours, as GPT-J, RoFormer and Meta's Llama
    /// reference write them.
    Interleaved,
}

impl core::fmt::Display for RopePairing {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Halves => f.write_str("halves"),
            Self::Interleaved => f.write_str("interleaved"),
        }
    }
}
