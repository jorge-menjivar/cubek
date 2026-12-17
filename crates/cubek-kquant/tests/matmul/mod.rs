//! What every routine of the family computes: the activations times the transpose of the decoded
//! blocks, for both formats, in `f32` and `f16`, at shapes chosen to be awkward: two rows, rows and
//! columns that fill no box, a single block a row, and a prompt's rows by a projection's columns.
//! Every setting of the cube routine, and the floor.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::zspace::Shape;
use cubek_kquant::kernels::{
    CubeKQuantMatmulRoutine, KQuantFormat, KQuantMatmulCall, KQuantMatmulRoutineCandidate, QK_K,
};
use cubek_kquant::reference::decode_matrix;
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;
use half::f16;

const F16: ElemType = ElemType::Float(FloatKind::F16);
const F32: ElemType = ElemType::Float(FloatKind::F32);

/// A xorshift stream, so a case's operands are the same on every run.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    /// A value in `[-1, 1)`.
    fn signed(&mut self) -> f32 {
        (self.next() % 65536) as f32 / 32768.0 - 1.0
    }
}

/// `n` rows of `k` values of `format`'s blocks, the scales the size a quantizer would give values
/// near one, so that every product is of the order of the activations.
fn blocks(format: KQuantFormat, n: usize, k: usize, stream: &mut Stream) -> Vec<u32> {
    let half_bits = |v: f32| f16::from_f32(v).to_f32().to_bits();
    let mut words = Vec::with_capacity(format.matrix_words(n, k));
    for _ in 0..n * (k / QK_K) {
        match format {
            KQuantFormat::Q4K => {
                words.push(half_bits(0.002 + 0.002 * (stream.next() % 8) as f32));
                words.push(half_bits(0.001 * (stream.next() % 16) as f32));
                for _ in 0..4 {
                    // Six-bit scales and minimums, a byte each.
                    words.push(stream.next() & 0x3F3F_3F3F);
                }
                for _ in 0..32 {
                    words.push(stream.next());
                }
            }
            KQuantFormat::Q6K => {
                for _ in 0..48 {
                    words.push(stream.next());
                }
                for _ in 0..4 {
                    // Signed scales in [-64, 63].
                    let bytes = [0; 4].map(|_: u8| ((stream.next() % 128) as i32 - 64) as i8 as u8);
                    words.push(u32::from_le_bytes(bytes));
                }
                words.push(half_bits(0.0005 + 0.0005 * (stream.next() % 4) as f32));
            }
        }
    }
    words
}

/// `values` uploaded as dense rows of `shape` in `element`, and the values as uploaded.
fn upload(
    client: &Client,
    values: &[f32],
    shape: [usize; 2],
    element: ElemType,
) -> (PlainTensor, Vec<f32>) {
    let (bytes, rounded): (Vec<u8>, Vec<f32>) = match element {
        F16 => {
            let halves: Vec<f16> = values.iter().map(|v| f16::from_f32(*v)).collect();
            (
                halves.iter().flat_map(|h| h.to_le_bytes()).collect(),
                halves.iter().map(|h| h.to_f32()).collect(),
            )
        }
        _ => (
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            values.to_vec(),
        ),
    };
    let handle = client.create_from_slice(&bytes);
    let tensor = TensorHandle::new_contiguous(Shape::from(shape.to_vec()), handle, element);
    (PlainTensor::from_handle(tensor), rounded)
}

/// What `out` holds, read back as `f32`.
fn read(client: &Client, out: TensorHandle, element: ElemType) -> Vec<f32> {
    let bytes = client.read_one(out.handle).expect("the output reads back");
    match element {
        F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16::from_le_bytes(*b).to_f32())
            .collect(),
        _ => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    }
}

/// One product: `m` rows of `k` activations by `n` rows of `format`'s blocks, in `element`.
#[derive(Debug, Clone, Copy)]
pub struct Case {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub format: KQuantFormat,
    pub element: ElemType,
}

impl Case {
    /// Every format and element at shapes that fill no box, and a prompt's.
    pub fn every() -> Vec<Case> {
        let shapes = [
            (2, 64, 256),
            (3, 36, 512),
            (37, 132, 768),
            (130, 260, 256),
            (385, 256, 1024),
            (64, 128, 2048),
        ];
        let mut cases = Vec::new();
        for format in KQuantFormat::ALL {
            for element in [F32, F16] {
                for (m, n, k) in shapes {
                    cases.push(Case {
                        m,
                        n,
                        k,
                        format,
                        element,
                    });
                }
            }
        }
        cases
    }

    /// Launches `candidate` on the case and checks it against the reference: each output within
    /// a relative `1e-4` of the sum of its products' magnitudes, plus the rounding of its element.
    pub fn check(
        &self,
        client: &Client,
        candidate: &KQuantMatmulRoutineCandidate<CubeKQuantMatmulRoutine>,
    ) {
        let Case {
            m,
            n,
            k,
            format,
            element,
        } = *self;
        let mut stream = Stream(0x9E37_79B9_7F4A_7C15 ^ (m * 131 + n * 7 + k) as u64);
        let words = blocks(format, n, k, &mut stream);
        let weights = decode_matrix(format, &words, n, k);
        let lhs_values: Vec<f32> = (0..m * k).map(|_| stream.signed()).collect();
        let (lhs, lhs_values) = upload(client, &lhs_values, [m, k], element);
        let call = KQuantMatmulCall {
            client: client.clone(),
            lhs,
            blocks: PlainTensor::from_u32s(client, &[words.len()], &words),
            n,
            format,
        };
        let out = candidate
            .launch(&call)
            .unwrap_or_else(|why| panic!("{candidate} {self:?}: {why}"));
        let got = read(client, out, element);
        assert_eq!(got.len(), m * n);
        let unit = match element {
            F16 => 1.0 / 1024.0,
            _ => 1.0 / 8_388_608.0,
        };
        for row in 0..m {
            for col in 0..n {
                let (mut sum, mut magnitude) = (0f64, 0f64);
                for i in 0..k {
                    let product =
                        f64::from(lhs_values[row * k + i]) * f64::from(weights[col * k + i]);
                    sum += product;
                    magnitude += product.abs();
                }
                let tolerance = 1e-4 * magnitude + 2.0 * unit * sum.abs() + 1e-6;
                let value = f64::from(got[row * n + col]);
                assert!(
                    (value - sum).abs() <= tolerance,
                    "{candidate} {self:?}: out[{row}, {col}] = {value}, expected {sum} (± {tolerance})"
                );
            }
        }
    }
}

/// Every setting of the cube routine computes every case the device gives it room for.
#[test]
fn cube_routine_matches_the_reference() {
    let client = cubecl::test_client();
    let hw = Hardware::from_client(&client);
    let shared = hw.shared_memory_budget();
    let units = hw.properties.hardware.max_units_per_cube as usize;
    for candidate in KQuantMatmulRoutineCandidate::list(CubeKQuantMatmulRoutine, &hw) {
        let settings = candidate.settings();
        let cube =
            (settings.bm / settings.microkernel.tm) * (settings.bn / settings.microkernel.tn);
        if 4 * settings.bk * (settings.bm + settings.bn) > shared || cube > units {
            continue;
        }
        for case in Case::every() {
            case.check(&client, &candidate);
        }
    }
}

/// The floor serves every case on every device.
#[test]
fn the_floor_matches_the_reference() {
    let client = cubecl::test_client();
    let floor = KQuantMatmulRoutineCandidate::floor(&Hardware::from_client(&client));
    for case in Case::every() {
        case.check(&client, &floor);
    }
}
