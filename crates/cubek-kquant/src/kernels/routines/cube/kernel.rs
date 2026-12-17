//! The cube routine's kernel ([`cube_kquant_matmul_kernel`]) and the decoding of a run of four
//! values of a block it stages.

// `#[cube(launch_unchecked)]` reads `_element`, and the decoding names its indices as ggml does.
#![allow(clippy::used_underscore_binding, clippy::many_single_char_names)]

use crate::kernels::{KQuantFormat, KQuantMatmulBlueprint};
use cubecl::ir::ElemType;
use cubecl::{self as cubecl, cube, prelude::*};

/// Byte `b` of `word`.
#[cube]
fn byte(word: u32, b: u32) -> u32 {
    (word >> (8 * b)) & 0xFF
}

/// Byte `b` of `word`, read as a signed value.
#[cube]
fn signed_byte(word: u32, b: u32) -> f32 {
    let v = byte(word, b);
    f32::cast_from(v) - select(v >= 128, 256.0f32, 0.0f32)
}

/// Values `4u .. 4u + 4` of the block at word `base` of `blocks`, decoded in `f32`.
///
/// Four consecutive values share their sub-block's scale (and, for Q4_K, its minimum), and their
/// four quants lie in one word of each part of the block, a byte each: one read of each word, and
/// four shifts.
#[cube]
fn decode_four(
    blocks: &Tensor<u32>,
    base: usize,
    u: u32,
    #[comptime] format: KQuantFormat,
) -> Vector<f32, Const<4>> {
    let mut out = Vector::<f32, Const<4>>::empty();
    match format {
        KQuantFormat::Q4K => {
            // Values 64j + 32 half + l0 .. + 4: sub-block 2j + half, the low nibbles of a run's
            // 32 bytes for its first half, the high ones for its second.
            let j = u / 16;
            let half = (u % 16) / 8;
            let l0 = (u % 8) * 4;
            let sb = 2 * j + half;
            let scale = f32::reinterpret(blocks[base])
                * f32::cast_from(byte(blocks[base + 2 + (sb / 4) as usize], sb % 4));
            let min = f32::reinterpret(blocks[base + 1])
                * f32::cast_from(byte(blocks[base + 4 + (sb / 4) as usize], sb % 4));
            let q = blocks[base + (6 + 8 * j + l0 / 4) as usize] >> (4 * half);
            #[unroll]
            for b in 0..4u32 {
                out.insert(
                    b as usize,
                    scale * f32::cast_from((q >> (8 * b)) & 0xF) - min,
                );
            }
        }
        KQuantFormat::Q6K => {
            // Values 128n + 32 quarter + l0 .. + 4: the low nibbles of bytes `l` (quarters 0
            // and 2) or `l + 32` (1 and 3) of the half, the high bit pair of byte `l` beside them.
            let d = f32::reinterpret(blocks[base + 52]);
            let n = u / 32;
            let quarter = (u % 32) / 8;
            let l0 = (u % 8) * 4;
            let ql = blocks[base + (16 * n + 8 * (quarter % 2) + l0 / 4) as usize];
            let qh = blocks[base + (32 + 8 * n + l0 / 4) as usize];
            let is = 8 * n + l0 / 16 + 2 * quarter;
            let scale = d * signed_byte(blocks[base + 48 + (is / 4) as usize], is % 4);
            let low_shift = 4 * (quarter / 2);
            #[unroll]
            for b in 0..4u32 {
                let q = ((byte(ql, b) >> low_shift) & 0xF)
                    | (((byte(qh, b) >> (2 * quarter)) & 3) << 4);
                out.insert(b as usize, scale * (f32::cast_from(q) - 32.0));
            }
        }
    }
    out
}

/// `out` (m, n) = `lhs` (m, k) times the transpose of `blocks`, `n` rows of `k / 256` blocks of
/// the blueprint's format, accumulated in `f32`.
///
/// Every cube computes a box of `bm × bn` outputs, walking `k` a stage of `bk` values at a time,
/// a stage always inside one block. Each stage the cube's units stage both operands in shared
/// memory as `f32`, each transposed so that a step of the product reads lines of four along its
/// rows:
///
/// - the activations, a unit taking a square of four rows by four values, read as a line of each
///   row and written as a line of each value;
/// - the blocks, decoded as they are staged, a unit taking four values of four rows (each run of
///   four values one read of each word it lies in, its sub-block's scale beside them).
///
/// Then every unit adds its `tm × tn` outputs' products over the stage, from lines of four of
/// either operand. A unit's rows and columns are interleaved with the other units', every unit a
/// line of four apart, so neighbouring units read and write neighbouring lines. Rows past `m` are
/// staged as zeros and never written, as are columns past `n`; a unit whose rows all lie past `m`
/// computes nothing.
///
/// - `lhs`: the activations, dense rows of `k` values, a line of `NX = 4` at a time.
/// - `blocks`: the matrix's words.
/// - `out`: dense rows of `n` values, a line of `NO = 4` at a time.
#[cube(launch_unchecked)]
pub fn cube_kquant_matmul_kernel<F: Float, NX: Size, NO: Size>(
    lhs: &Tensor<Vector<F, NX>>,
    blocks: &Tensor<u32>,
    out: &mut Tensor<Vector<F, NO>>,
    m: u32,
    n: u32,
    k: u32,
    #[comptime] blueprint: KQuantMatmulBlueprint,
    #[define(F)] _element: ElemType,
) {
    let tile = comptime!(blueprint.tile);
    let format = comptime!(blueprint.format);
    let words = comptime!(format.words());
    let (bm, bn, bk) = comptime!((tile.bm, tile.bn, tile.bk));
    let (tm, tn) = comptime!((tile.tm, tile.tn));
    // Lines of four rows and of four columns.
    let (bm4, bn4, tm4, tn4) = comptime!((bm / 4, bn / 4, tm / 4, tn / 4));
    // Units along the rows and along the columns of the box.
    let (um, un) = comptime!((bm / tm, bn / tn));
    let units = comptime!(um * un);
    // A stage's squares of four by four of either operand.
    let lhs_squares = comptime!(bm4 * (bk / 4));
    let rhs_squares = comptime!(bn4 * (bk / 4));

    let mut lhs_stage = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(bk * bm4));
    let mut rhs_stage = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(bk * bn4));

    let unit = UNIT_POS as usize;
    let unit_m = unit / un;
    let unit_n = unit % un;
    let row4_first = CUBE_POS_Y as usize * bm4;
    let col4_first = CUBE_POS_X as usize * bn4;
    let k_lines = (k / 4) as usize;
    let supers = (k / 256) as usize;
    let n_lines = (n / 4) as usize;
    // Its first row is its least: a unit past `m` there is past it everywhere.
    let computes = (row4_first + unit_m) * 4 < m as usize;

    let mut acc = Array::<Vector<f32, Const<4>>>::new(comptime!(tm * tn4));
    #[unroll]
    for i in 0..comptime!(tm * tn4) {
        acc[i] = Vector::<f32, Const<4>>::new(0.0);
    }

    for stage in 0..(k as usize / bk) {
        let k0 = stage * bk;
        let block = k0 / 256;
        let u_first = ((k0 % 256) / 4) as u32;

        // The activations: four rows by four values a square, the rows along the stage's lines.
        #[unroll]
        for pass in 0..comptime!(lhs_squares.div_ceil(units)) {
            let square = pass * units + unit;
            if comptime!(lhs_squares.is_multiple_of(units)) || square < lhs_squares {
                let r4 = square % bm4;
                let kq = square / bm4;
                let row = (row4_first + r4) * 4;
                let mut lines = Array::<Vector<f32, Const<4>>>::new(4usize);
                #[unroll]
                for e in 0..4usize {
                    lines[e] = Vector::<f32, Const<4>>::new(0.0);
                    if row + e < m as usize {
                        lines[e] = Vector::<f32, Const<4>>::cast_from(
                            lhs[(row + e) * k_lines + k0 / 4 + kq],
                        );
                    }
                }
                #[unroll]
                for j in 0..4usize {
                    let mut column = Vector::<f32, Const<4>>::empty();
                    #[unroll]
                    for e in 0..4usize {
                        column.insert(e, lines[e].extract(j));
                    }
                    lhs_stage[(kq * 4 + j) * bm4 + r4] = column;
                }
            }
        }

        // The blocks: four values of four rows a square, decoded as they are staged.
        #[unroll]
        for pass in 0..comptime!(rhs_squares.div_ceil(units)) {
            let square = pass * units + unit;
            if comptime!(rhs_squares.is_multiple_of(units)) || square < rhs_squares {
                let c4 = square % bn4;
                let kq = square / bn4;
                let col = (col4_first + c4) * 4;
                let mut lines = Array::<Vector<f32, Const<4>>>::new(4usize);
                #[unroll]
                for e in 0..4usize {
                    lines[e] = Vector::<f32, Const<4>>::new(0.0);
                    if col + e < n as usize {
                        let base = ((col + e) * supers + block) * words;
                        lines[e] = decode_four(blocks, base, u_first + kq as u32, format);
                    }
                }
                #[unroll]
                for j in 0..4usize {
                    let mut column = Vector::<f32, Const<4>>::empty();
                    #[unroll]
                    for e in 0..4usize {
                        column.insert(e, lines[e].extract(j));
                    }
                    rhs_stage[(kq * 4 + j) * bn4 + c4] = column;
                }
            }
        }
        sync_cube();

        if computes {
            #[unroll]
            for kk in 0..bk {
                let mut a = Array::<Vector<f32, Const<4>>>::new(tm4);
                let mut b = Array::<Vector<f32, Const<4>>>::new(tn4);
                #[unroll]
                for i4 in 0..tm4 {
                    a[i4] = lhs_stage[kk * bm4 + i4 * um + unit_m];
                }
                #[unroll]
                for j4 in 0..tn4 {
                    b[j4] = rhs_stage[kk * bn4 + j4 * un + unit_n];
                }
                #[unroll]
                for i4 in 0..tm4 {
                    #[unroll]
                    for e in 0..4usize {
                        let scalar = Vector::<f32, Const<4>>::new(a[i4].extract(e));
                        #[unroll]
                        for j4 in 0..tn4 {
                            let at = (i4 * 4 + e) * tn4 + j4;
                            acc[at] = fma(scalar, b[j4], acc[at]);
                        }
                    }
                }
            }
        }
        sync_cube();
    }

    #[unroll]
    for i4 in 0..tm4 {
        #[unroll]
        for e in 0..4usize {
            let row = (row4_first + i4 * um + unit_m) * 4 + e;
            if row < m as usize {
                #[unroll]
                for j4 in 0..tn4 {
                    let col4 = col4_first + j4 * un + unit_n;
                    if col4 < n_lines {
                        out[row * n_lines + col4] =
                            Vector::<F, NO>::cast_from(acc[(i4 * 4 + e) * tn4 + j4]);
                    }
                }
            }
        }
    }
}
