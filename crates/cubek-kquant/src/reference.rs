//! The blocks decoded on the host, value by value as ggml decodes them: what a test checks a
//! launch against, and what a caller without a device that runs the routine multiplies instead.

use crate::kernels::{KQuantFormat, QK_K};

/// Byte `b` of `word`.
fn byte(word: u32, b: usize) -> u32 {
    (word >> (8 * b)) & 0xFF
}

/// The [`QK_K`] values of the block `block`, `format`'s words.
///
/// # Panics
///
/// Where `block` is not one block of `format`.
pub fn decode_block(format: KQuantFormat, block: &[u32]) -> [f32; QK_K] {
    assert_eq!(block.len(), format.words(), "one {format} block");
    let mut out = [0f32; QK_K];
    match format {
        KQuantFormat::Q4K => {
            let d = f32::from_bits(block[0]);
            let dmin = f32::from_bits(block[1]);
            for (v, out) in out.iter_mut().enumerate() {
                let s = v / 32;
                let scale = byte(block[2 + s / 4], s % 4) as f32;
                let min = byte(block[4 + s / 4], s % 4) as f32;
                // Each run of 64 values is 32 bytes: its first 32 values their low nibbles, the
                // next 32 their high nibbles.
                let (run, at) = (v / 64, v % 64);
                let (half, l) = (at / 32, at % 32);
                let q = (byte(block[6 + 8 * run + l / 4], l % 4) >> (4 * half)) & 0xF;
                *out = d * scale * q as f32 - dmin * min;
            }
        }
        KQuantFormat::Q6K => {
            let d = f32::from_bits(block[52]);
            for (v, out) in out.iter_mut().enumerate() {
                // Each half of 128 values: 64 bytes of low nibbles, 32 of high pairs. Values
                // `l`, `l + 32`, `l + 64` and `l + 96` of a half share the high byte `l`; the
                // first and third take low byte `l`, the second and fourth low byte `l + 32`.
                let (half, at) = (v / 128, v % 128);
                let (quarter, l) = (at / 32, at % 32);
                let low_byte = 64 * half + l + 32 * (quarter % 2);
                let low = (byte(block[low_byte / 4], low_byte % 4) >> (4 * (quarter / 2))) & 0xF;
                let high_byte = 128 + 32 * half + l;
                let high = (byte(block[high_byte / 4], high_byte % 4) >> (2 * quarter)) & 3;
                let q = (low | (high << 4)) as i32 - 32;
                let scale = byte(block[48 + v / 64], (v / 16) % 4) as u8 as i8;
                *out = d * f32::from(scale) * q as f32;
            }
        }
    }
    out
}

/// The matrix of `n` rows of `k` values `words` hold as `format`'s blocks, row-major.
///
/// # Panics
///
/// Where `k` is no multiple of [`QK_K`] or `words` is not that matrix.
pub fn decode_matrix(format: KQuantFormat, words: &[u32], n: usize, k: usize) -> Vec<f32> {
    assert!(k.is_multiple_of(QK_K), "rows of whole blocks");
    assert_eq!(
        words.len(),
        format.matrix_words(n, k),
        "an {n} × {k} {format} matrix"
    );
    words
        .chunks_exact(format.words())
        .flat_map(|block| decode_block(format, block))
        .collect()
}
