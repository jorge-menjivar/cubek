//! What every rotary embedding routine computes: each row's first `r` channels turned in pairs by
//! the angles the tables hold at the row's position, the rest copied, at shapes chosen to be
//! awkward: a decode step's query and key heads, a prompt's heads, a head-major view of a
//! position-major buffer, a partial rotation, a head whose halves bind two channels at a line,
//! neighbouring pairs, and batch entries at positions of their own or shared. Each again with its
//! rows RMS-normalized first, by one weight every head shares or by one a head, as a projection
//! packing queries and keys has them, including heads that leave a last cube part empty. Beside
//! them, rows the routine copies dense before it reads them, positions of signed and wider
//! integers, and positions past the tables' last row, which read it.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, metadata::Metadata, shape};
use cubek_microkernel::rope::RopePairing;
use cubek_rope::kernels::{RopeCall, RopeNorm, RopeRoutine, RopeRoutineCandidate};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};
use half::{bf16, f16};

pub(crate) const F16: ElemType = ElemType::Float(FloatKind::F16);
pub(crate) const F32: ElemType = ElemType::Float(FloatKind::F32);
pub(crate) const BF16: ElemType = ElemType::Float(FloatKind::BF16);
const U32: ElemType = ElemType::UInt(UIntKind::U32);
const I32: ElemType = ElemType::Int(IntKind::I32);
const I64: ElemType = ElemType::Int(IntKind::I64);

/// The rows of the tables every case reads from.
const TABLE_ROWS: usize = 64;

/// The epsilon a normalized case adds to its mean square.
const EPSILON: f32 = 1e-6;

/// How the input's rows lie in its buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// `[b, h, l, d]`, dense.
    HeadsOuter,
    /// A `[b, l, h, d]` buffer viewed as `[b, h, l, d]`: a projection's output split into heads.
    PositionsOuter,
    /// A `[b, h, d, l]` buffer viewed as `[b, h, l, d]`: rows that are not contiguous, which the
    /// routine copies dense before it reads them.
    Strided,
}

/// How many batch entries the positions hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Positions {
    /// One a batch entry.
    EachEntry,
    /// One every batch entry shares.
    Shared,
}

/// Whether a case's rows are RMS-normalized before they are turned, and by what weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    /// Turned as they are read.
    None,
    /// By one weight, `[d]`, every head shares.
    Shared,
    /// By one weight a head, `[h, d]`.
    EachHead,
}

/// `heads` heads of `dim` channels at `seq` positions in `batch` entries, the first `rotary`
/// channels turned as `pairing` says, the rows normalized first as `norm` says.
#[derive(Debug, Clone, Copy)]
pub struct Heads {
    pub batch: usize,
    pub heads: usize,
    pub seq: usize,
    pub dim: usize,
    pub rotary: usize,
    pub pairing: RopePairing,
    pub layout: Layout,
    pub positions: Positions,
    pub norm: Norm,
    /// The integer the positions are stored in.
    pub position_element: ElemType,
    /// Whether some positions lie past the tables' last row, which they read.
    pub past_tables: bool,
}

impl Heads {
    const fn new(heads: usize, seq: usize, dim: usize) -> Self {
        Self {
            batch: 1,
            heads,
            seq,
            dim,
            rotary: dim,
            pairing: RopePairing::Halves,
            layout: Layout::HeadsOuter,
            positions: Positions::EachEntry,
            norm: Norm::None,
            position_element: U32,
            past_tables: false,
        }
    }

    const fn normed(self, norm: Norm) -> Self {
        Self { norm, ..self }
    }

    const fn rotating(self, rotary: usize) -> Self {
        Self { rotary, ..self }
    }

    const fn interleaved(self) -> Self {
        Self {
            pairing: RopePairing::Interleaved,
            ..self
        }
    }

    const fn positions_outer(self) -> Self {
        Self {
            layout: Layout::PositionsOuter,
            ..self
        }
    }

    const fn strided(self) -> Self {
        Self {
            layout: Layout::Strided,
            ..self
        }
    }

    const fn positions_in(self, position_element: ElemType) -> Self {
        Self {
            position_element,
            ..self
        }
    }

    const fn past_tables(self) -> Self {
        Self {
            past_tables: true,
            ..self
        }
    }

    const fn in_batch(self, batch: usize, positions: Positions) -> Self {
        Self {
            batch,
            positions,
            ..self
        }
    }

    /// Every case a routine is held to: each awkward shape turned as read, then a run of them
    /// normalized first.
    pub(crate) fn awkward() -> Vec<Self> {
        let plain = [
            // A decode step's query and key heads.
            Self::new(16, 1, 128),
            Self::new(8, 1, 128),
            // A prompt's heads, and the same read where a projection's split left them.
            Self::new(4, 37, 128),
            Self::new(4, 9, 64).positions_outer(),
            // A quarter of a head turned, the rest copied.
            Self::new(3, 5, 64).rotating(16),
            // Halves of six channels, which bind two at a line, beside eight copied.
            Self::new(3, 2, 20).rotating(12),
            Self::new(3, 2, 20).rotating(12).interleaved(),
            // Neighbouring pairs over a whole head, a line holding several pairs.
            Self::new(6, 4, 128).interleaved(),
            Self::new(2, 3, 64).interleaved().positions_outer(),
            // Batch entries at positions of their own, and sharing one row of positions.
            Self::new(2, 3, 32).in_batch(2, Positions::EachEntry),
            Self::new(2, 3, 32).in_batch(3, Positions::Shared),
            // Rows that are not contiguous, copied dense first.
            Self::new(3, 5, 64).strided(),
            // Positions in signed and wider integers, and positions past the tables.
            Self::new(16, 1, 128).positions_in(I32),
            Self::new(2, 3, 32)
                .in_batch(2, Positions::EachEntry)
                .positions_in(I64),
            Self::new(4, 9, 64).past_tables(),
        ];
        let normed = [
            // A decode step's query and key heads, each part by its own norm, and the two packed
            // as one projection's, a weight a head.
            Self::new(16, 1, 128).normed(Norm::Shared),
            Self::new(8, 1, 128).normed(Norm::Shared),
            Self::new(24, 1, 128).normed(Norm::EachHead),
            // A prompt's heads, and a head-major view, a weight a head.
            Self::new(4, 37, 128).normed(Norm::Shared),
            Self::new(4, 9, 64).positions_outer().normed(Norm::EachHead),
            // The norm spans the channels a partial rotation copies.
            Self::new(3, 5, 64).rotating(16).normed(Norm::Shared),
            Self::new(3, 2, 20).rotating(12).normed(Norm::EachHead),
            Self::new(3, 2, 20)
                .rotating(12)
                .interleaved()
                .normed(Norm::Shared),
            Self::new(6, 4, 128).interleaved().normed(Norm::Shared),
            Self::new(2, 3, 32)
                .in_batch(3, Positions::Shared)
                .normed(Norm::EachHead),
            // Heads that leave the last cube of sixteen groups part empty: its groups past the
            // heads walk their rows, and must not read past the weight's.
            Self::new(20, 1, 128).normed(Norm::EachHead),
            Self::new(24, 3, 64)
                .in_batch(2, Positions::EachEntry)
                .normed(Norm::EachHead)
                .positions_in(I64),
            // Rows copied dense first, and positions past the tables.
            Self::new(3, 5, 64).strided().normed(Norm::EachHead),
            Self::new(4, 9, 64).past_tables().normed(Norm::Shared),
        ];
        plain.into_iter().chain(normed).collect()
    }

    fn entries(&self) -> usize {
        match self.positions {
            Positions::EachEntry => self.batch,
            Positions::Shared => 1,
        }
    }

    /// The input, `[b, h, l, d]` in row-major order.
    pub fn input(&self) -> Vec<f32> {
        (0..self.batch * self.heads * self.seq * self.dim)
            .map(|i| wobble(i, 1))
            .collect()
    }

    /// The norm's weight, `[d]` or `[h, d]`, in `[0.5, 1)`; none where the rows are not
    /// normalized.
    pub fn weight(&self) -> Option<Vec<f32>> {
        let rows = match self.norm {
            Norm::None => return None,
            Norm::Shared => 1,
            Norm::EachHead => self.heads,
        };
        Some(
            (0..rows * self.dim)
                .map(|i| 0.75 + wobble(i, 7) / 8.0)
                .collect(),
        )
    }

    /// The positions, `[entries, l]`: scattered over the tables, never in order; some past their
    /// last row, up to twice their rows, where the case asks.
    pub fn positions(&self) -> Vec<u32> {
        let span = match self.past_tables {
            true => 2 * TABLE_ROWS,
            false => TABLE_ROWS,
        };
        (0..self.entries() * self.seq)
            .map(|i| ((i * 37 + 11) % span) as u32)
            .collect()
    }

    /// The tables, `[p, r / 2]`: the cosines and sines of RoPE's angles at base 10000.
    pub fn tables(&self) -> (Vec<f32>, Vec<f32>) {
        let half = self.rotary / 2;
        let angle = |i: usize| {
            let (position, pair) = (i / half, i % half);
            position as f64 / 10000f64.powf(2.0 * pair as f64 / self.rotary as f64)
        };
        let cos = (0..TABLE_ROWS * half).map(|i| angle(i).cos() as f32);
        let sin = (0..TABLE_ROWS * half).map(|i| angle(i).sin() as f32);
        (cos.collect(), sin.collect())
    }

    /// The rows turned, `[b, h, l, d]`, every operand as `element` holds it, in `f64`. A
    /// normalized row is divided by its root mean square, then rounded to the element and
    /// multiplied by its weight there, as the RMS norm stores it, before it is turned.
    pub fn reference(&self, element: ElemType) -> HostData {
        let rounded = |value: f32| match element {
            F16 => f16::from_f32(value).to_f32() as f64,
            BF16 => bf16::from_f32(value).to_f32() as f64,
            _ => value as f64,
        };
        let stored = |value: f64| rounded(value as f32);
        let weight = self.weight();
        let (input, positions) = (self.input(), self.positions());
        let (cos, sin) = self.tables();
        let half = self.rotary / 2;
        let mut out = Vec::with_capacity(input.len());
        for row in 0..self.batch * self.heads * self.seq {
            let (b, l) = (row / (self.heads * self.seq), row % self.seq);
            let entry = match self.positions {
                Positions::EachEntry => b,
                Positions::Shared => 0,
            };
            let position = (positions[entry * self.seq + l] as usize).min(TABLE_ROWS - 1);
            let mut x: Vec<f64> = input[row * self.dim..(row + 1) * self.dim]
                .iter()
                .map(|&value| rounded(value))
                .collect();
            if let Some(weight) = &weight {
                let head = (row / self.seq) % self.heads;
                let first = match self.norm {
                    Norm::EachHead => head * self.dim,
                    _ => 0,
                };
                let squares: f64 = x.iter().map(|value| value * value).sum();
                let factor = 1.0 / (squares / self.dim as f64 + EPSILON as f64).sqrt();
                for (channel, value) in x.iter_mut().enumerate() {
                    *value = stored(stored(*value * factor) * rounded(weight[first + channel]));
                }
            }
            let mut turned = x.clone();
            for pair in 0..half {
                let (first, second) = match self.pairing {
                    RopePairing::Halves => (pair, pair + half),
                    RopePairing::Interleaved => (2 * pair, 2 * pair + 1),
                };
                let c = rounded(cos[position * half + pair]);
                let s = rounded(sin[position * half + pair]);
                turned[first] = x[first] * c - x[second] * s;
                turned[second] = x[second] * c + x[first] * s;
            }
            out.extend(turned.into_iter().map(|value| value as f32));
        }
        HostData::row_major(
            HostDataVec::F32(out),
            shape![self.batch, self.heads, self.seq, self.dim],
        )
    }
}

/// Values in `[-2, 2)`, not periodic in any extent a case uses.
fn wobble(i: usize, salt: usize) -> f32 {
    ((i.wrapping_mul(2654435761) + salt * 40503) % 2048) as f32 / 512.0 - 2.0
}

/// A routine at one of its settings, on one case, in one element.
#[derive(Clone)]
pub(crate) struct RopeCase<R: RopeRoutine<M>, M: Microkernel> {
    candidate: RopeRoutineCandidate<R>,
    element: ElemType,
    heads: Heads,
    microkernel: core::marker::PhantomData<M>,
}

impl<R: RopeRoutine<M>, M: Microkernel> core::fmt::Debug for RopeCase<R, M> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {:?} at {:?}",
            self.candidate.settings(),
            self.heads,
            self.element
        )
    }
}

/// A rotary embedding routine against the reference: the family's floor, which never declines.
pub(crate) struct Rope<R, M> {
    routine: R,
    microkernel: core::marker::PhantomData<M>,
}

impl<R: RopeRoutine<M> + Copy, M: Microkernel> Rope<R, M> {
    pub(crate) fn new(routine: R) -> Self {
        Self {
            routine,
            microkernel: core::marker::PhantomData,
        }
    }

    /// Every setting the routine lists on the test device, in `f32`, `f16` and `bf16`, on every
    /// case whose elements the device runs.
    pub(crate) fn every_case(&self) -> Vec<RopeCase<R, M>> {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let runs = |element| PlainTensor::elem_runs_on(&client, element);
        let elements: Vec<_> = [F32, F16, BF16].into_iter().filter(|e| runs(*e)).collect();
        let cases: Vec<_> = Heads::awkward()
            .into_iter()
            .filter(|heads| runs(heads.position_element))
            .collect();
        RopeRoutineCandidate::list(self.routine, &hw)
            .into_iter()
            .flat_map(|candidate| {
                let cases = cases.clone();
                elements.clone().into_iter().flat_map(move |element| {
                    let candidate = candidate.clone();
                    cases.clone().into_iter().map(move |heads| RopeCase {
                        candidate: candidate.clone(),
                        element,
                        heads,
                        microkernel: core::marker::PhantomData,
                    })
                })
            })
            .collect()
    }

    /// `values` stored as `element`, an integer, row-major in `shape`.
    fn integers(
        client: &Client,
        shape: &[usize],
        values: &[u32],
        element: ElemType,
    ) -> PlainTensor {
        let bytes: Vec<u8> = match element {
            I32 => values
                .iter()
                .flat_map(|&v| (v as i32).to_le_bytes())
                .collect(),
            I64 => values
                .iter()
                .flat_map(|&v| (v as i64).to_le_bytes())
                .collect(),
            _ => return PlainTensor::from_u32s(client, shape, values),
        };
        let strides = (0..shape.len())
            .map(|dim| shape[dim + 1..].iter().product::<usize>())
            .collect::<Vec<_>>();
        let meta = Metadata::new(Shape::from(shape.to_vec()), strides);
        PlainTensor::from_handle(TensorHandle::from_metadata(
            client.create_from_slice(&bytes),
            meta,
            element,
        ))
    }

    /// `values` uploaded as `element`, row-major in `shape`.
    fn tensor(client: &Client, values: Vec<f32>, shape: Shape, element: ElemType) -> PlainTensor {
        let handle = TestInput::builder(client.clone(), shape)
            .dtype(element)
            .custom(values)
            .generate_without_host_data();
        PlainTensor::from_handle(handle)
    }

    /// The case's input as `element`, `[b, h, l, d]`, laid out as its layout says.
    fn input(client: &Client, heads: &Heads, element: ElemType) -> PlainTensor {
        let (b, h, l, d) = (heads.batch, heads.heads, heads.seq, heads.dim);
        let values = heads.input();
        match heads.layout {
            Layout::HeadsOuter => Self::tensor(client, values, shape![b, h, l, d], element),
            Layout::PositionsOuter => {
                // Stored `[b, l, h, d]`: the value of `(b, h, l)` at its place in that order.
                let mut stored = vec![0.0; values.len()];
                for (i, value) in values.into_iter().enumerate() {
                    let (row, channel) = (i / d, i % d);
                    let (entry, head, position) = (row / (h * l), (row / l) % h, row % l);
                    stored[((entry * l + position) * h + head) * d + channel] = value;
                }
                Self::tensor(client, stored, shape![b, l, h, d], element)
                    .viewed(Metadata::new([b, h, l, d], [l * h * d, d, h * d, 1]))
            }
            Layout::Strided => {
                // Stored `[b, h, d, l]`: each row's channels a position apart.
                let mut stored = vec![0.0; values.len()];
                for (i, value) in values.into_iter().enumerate() {
                    let (row, channel) = (i / d, i % d);
                    let (head_row, position) = (row / l, row % l);
                    stored[(head_row * d + channel) * l + position] = value;
                }
                Self::tensor(client, stored, shape![b, h, d, l], element)
                    .viewed(Metadata::new([b, h, l, d], [h * d * l, d * l, 1, l]))
            }
        }
    }
}

impl<R: RopeRoutine<M> + Copy, M: Microkernel> ScopeChecker for Rope<R, M> {
    type Case = RopeCase<R, M>;

    /// # Panics
    ///
    /// Where the routine refuses a case, which the floor may not.
    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let heads = case.heads;
        let (cos, sin) = heads.tables();
        let table = |values| {
            Self::tensor(
                client,
                values,
                shape![TABLE_ROWS, heads.rotary / 2],
                case.element,
            )
        };
        let call = RopeCall {
            client: client.clone(),
            input: Self::input(client, &heads, case.element),
            cos: table(cos),
            sin: table(sin),
            positions: Self::integers(
                client,
                &[heads.entries(), heads.seq],
                &heads.positions(),
                heads.position_element,
            ),
            pairing: heads.pairing,
            norm: heads.weight().map(|weight| {
                let shape = match heads.norm {
                    Norm::EachHead => shape![heads.heads, heads.dim],
                    _ => shape![heads.dim],
                };
                RopeNorm {
                    weight: Self::tensor(client, weight, shape, case.element),
                    epsilon: EPSILON,
                }
            }),
        };
        let out = case
            .candidate
            .launch(&call)
            .unwrap_or_else(|why| panic!("{case:?} refused: {why:?}"));
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![case.heads.reference(case.element)]
    }

    /// `f16` keeps ten bits of each value it reads and writes, `bf16` seven.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F16 => 4e-3,
            BF16 => 3.2e-2,
            _ => 1e-5,
        }
    }
}
