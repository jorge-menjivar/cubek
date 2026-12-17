//! The block formats a routine of this family reads ([`KQuantFormat`]).

use serde::{Deserialize, Serialize};

/// Values in one k-quant block, a super-block in ggml's words.
pub const QK_K: usize = 256;

/// The k-quant formats the routine reads, each as 32-bit words, repacked from the bytes a GGUF
/// file holds so that every block takes a whole number of words and a kernel only shifts and
/// masks them:
///
/// - **Q4_K**, 38 words a block: words 0–1 are `d` and `dmin` as `f32` bits, words 2–3 the eight
///   six-bit sub-block scales and 4–5 the eight minimums, a byte each, least significant first,
///   and words 6–37 the 128 bytes of four-bit values as the file has them. Value `v` of the block
///   is `d · scale[s] · q - dmin · min[s]`, its sub-block `s = v / 32`.
/// - **Q6_K**, 53 words a block: words 0–31 the 128 bytes of low nibbles, words 32–47 the 64
///   bytes of high bit pairs, words 48–51 the sixteen signed eight-bit scales and word 52 `d` as
///   `f32` bits. Value `v` is `d · scale[v / 16] · (q - 32)`.
///
/// A matrix of `n` rows of `k` values is its rows one after the other, each `k / 256` blocks, the
/// layout of a GGUF tensor of shape `[n, k]`: the weight of a linear layer, which multiplies an
/// activation row by its transpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum KQuantFormat {
    Q4K,
    Q6K,
}

impl KQuantFormat {
    /// Both formats.
    pub const ALL: [Self; 2] = [Self::Q4K, Self::Q6K];

    /// The 32-bit words a block of [`QK_K`] values takes.
    pub const fn words(self) -> usize {
        match self {
            Self::Q4K => 38,
            Self::Q6K => 53,
        }
    }

    /// The format whose blocks take `words` words each.
    pub const fn of_words(words: usize) -> Option<Self> {
        match words {
            38 => Some(Self::Q4K),
            53 => Some(Self::Q6K),
            _ => None,
        }
    }

    /// The words a matrix of `n` rows of `k` values takes, `k` a multiple of [`QK_K`].
    pub const fn matrix_words(self, n: usize, k: usize) -> usize {
        n * (k / QK_K) * self.words()
    }
}

impl core::fmt::Display for KQuantFormat {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Q4K => "q4_k",
            Self::Q6K => "q6_k",
        })
    }
}
