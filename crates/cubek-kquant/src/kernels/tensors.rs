//! The operands of one product, checked against what the routine reads ([`KQuantMatmulTensors`]).

use crate::kernels::{
    KQuantFormat, KQuantMatmulBlueprint, KQuantMatmulCall, KQuantMatmulRoutineProblem, QK_K,
};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubek_std::tensor::PlainTensor;

/// What a launch declines for activations it does not read: not `[m, k]` dense rows of a half or
/// single precision float the device computes in, starting on a line of four.
pub const KQUANT_LHS_UNREAD: Decline = Decline::Unserved {
    why: "the activations are read as dense rows of f16, bf16 or f32, a line of four at a time",
};

/// What a launch declines for rows that are not whole blocks.
pub const KQUANT_ROWS_UNBLOCKED: Decline = Decline::Unserved {
    why: "a row of the blocks' matrix is a whole number of 256-value blocks",
};

/// What a launch declines for blocks it does not read: not one dense row of `u32` words holding
/// the `n × k` matrix in the call's format.
pub const KQUANT_BLOCKS_UNREAD: Decline = Decline::Unserved {
    why: "the blocks are one dense run of u32 words holding the n × k matrix in its format",
};

/// What a launch declines for an output of columns it does not write a line of four at a time.
pub const KQUANT_COLUMNS_UNALIGNED: Decline = Decline::Unserved {
    why: "the output is written a line of four columns at a time, so the columns are a multiple \
          of four",
};

/// What a launch declines for an output buffer it does not write: not dense `[m, n]` rows of the
/// activations' element.
pub const KQUANT_OUTPUT_UNREAD: Decline = Decline::Unserved {
    why: "the output is a dense [m, n] buffer of the activations' element",
};

/// The operands of one product on its device, checked, and the problem they describe.
pub struct KQuantMatmulTensors {
    client: Client,
    lhs: PlainTensor,
    blocks: PlainTensor,
    out: TensorHandle,
    problem: KQuantMatmulRoutineProblem,
}

impl KQuantMatmulTensors {
    /// `call`'s operands, its output allocated dense.
    ///
    /// # Errors
    ///
    /// Why the routine does not read the operands ([`problem_of`](Self::problem_of)).
    pub fn new(call: &KQuantMatmulCall) -> Result<Self, Decline> {
        let out = Self::allocate_out(&call.client, call)?;
        Self::contiguous(call, out)
    }

    /// `call`'s operands, writing into `out`.
    ///
    /// # Errors
    ///
    /// Why the routine does not read the operands, and [`KQUANT_OUTPUT_UNREAD`] for an `out` that
    /// is not dense `[m, n]` rows of the activations' element.
    pub fn contiguous(call: &KQuantMatmulCall, out: TensorHandle) -> Result<Self, Decline> {
        let problem = Self::problem_of(call)?;
        let dense = out.shape().to_vec() == [problem.m, problem.n]
            && out.dtype == problem.element
            && PlainTensor::from_handle(out.clone()).is_contiguous();
        if !dense {
            return Err(KQUANT_OUTPUT_UNREAD);
        }
        Ok(Self {
            client: call.client.clone(),
            lhs: call.lhs.clone(),
            blocks: call.blocks.clone(),
            out,
            problem,
        })
    }

    /// A dense output for `call`, `[m, n]` of its activations' element.
    ///
    /// # Errors
    ///
    /// Why the routine does not read the operands.
    pub fn allocate_out(client: &Client, call: &KQuantMatmulCall) -> Result<TensorHandle, Decline> {
        let problem = Self::problem_of(call)?;
        let (handle, _) = PlainTensor::empty_contiguous(
            client,
            Shape::from(vec![problem.m, problem.n]),
            problem.element,
        );
        Ok(handle)
    }

    /// The problem `call`'s operands describe.
    ///
    /// # Errors
    ///
    /// [`KQUANT_LHS_UNREAD`] for activations that are not dense `[m, k]` rows of a float the
    /// device computes in, starting on a line of four; [`KQUANT_ROWS_UNBLOCKED`] for a `k` of no
    /// whole blocks; [`KQUANT_BLOCKS_UNREAD`] for blocks that are not dense `u32` words of the
    /// matrix; [`KQUANT_COLUMNS_UNALIGNED`] for a `n` of no whole lines of four.
    pub fn problem_of(call: &KQuantMatmulCall) -> Result<KQuantMatmulRoutineProblem, Decline> {
        let element = call.lhs.elem();
        let shape = &call.lhs.binding().shape;
        let [m, k] = shape[..] else {
            return Err(KQUANT_LHS_UNREAD);
        };
        let line = KQuantMatmulBlueprint::WIDTH * element.size();
        let float = matches!(
            element,
            ElemType::Float(FloatKind::F16 | FloatKind::BF16 | FloatKind::F32)
        );
        if !float
            || !call.lhs.is_contiguous()
            || !call.lhs.start_bytes().is_multiple_of(line as u64)
            || !call.lhs.runs_on(&call.client)
        {
            return Err(KQUANT_LHS_UNREAD);
        }
        if k == 0 || !k.is_multiple_of(QK_K) {
            return Err(KQUANT_ROWS_UNBLOCKED);
        }
        let words = call.format.matrix_words(call.n, k);
        let blocks_shape = &call.blocks.binding().shape;
        if call.blocks.elem() != ElemType::UInt(UIntKind::U32)
            || blocks_shape.num_elements() != words
            || !call.blocks.is_contiguous()
        {
            return Err(KQUANT_BLOCKS_UNREAD);
        }
        if !call.n.is_multiple_of(KQuantMatmulBlueprint::WIDTH) {
            return Err(KQUANT_COLUMNS_UNALIGNED);
        }
        Ok(KQuantMatmulRoutineProblem {
            m,
            n: call.n,
            k,
            format: call.format,
            element,
        })
    }

    /// The problem the operands describe.
    pub fn problem(&self) -> &KQuantMatmulRoutineProblem {
        &self.problem
    }

    /// The device they live on.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The activations.
    pub fn lhs(&self) -> &PlainTensor {
        &self.lhs
    }

    /// The matrix's words.
    pub fn blocks(&self) -> &PlainTensor {
        &self.blocks
    }

    /// The output.
    pub fn out(&self) -> &TensorHandle {
        &self.out
    }

    /// The output, handed back.
    pub fn into_out(self) -> TensorHandle {
        self.out
    }

    /// The format of the blocks.
    pub fn format(&self) -> KQuantFormat {
        self.problem.format
    }
}
