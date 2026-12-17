//! How a rotary embedding launch reads its operands and binds them.

use crate::kernels::{RopeBlueprint, RopeCall, RopeNorm, RopeRoutineProblem};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::{Launcher, launch::Bound};
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::rope::{B, D, H, L, RopeOperand, RopeOperands, RopePairing};
use cubek_std::Hardware;
use cubek_std::layout::is_dense;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable, Grid};
use cubek_std::tensor::{ELEMENT_NOT_ON_DEVICE, Placement, PlainTensor};

/// What a launch of this kind declines before preparing anything: rows that are not floats.
pub const ROPE_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the rotary embedding turns float rows",
};

/// What a launch of this kind declines before preparing anything: an input that is not
/// `[batch, heads, positions, channels]`.
pub const ROPE_INPUT_NOT_HEADS: Decline = Decline::Unserved {
    why: "the rotary embedding turns an input of four dims, [batch, heads, positions, channels]",
};

/// What a launch of this kind declines before preparing anything: tables that are not two
/// `[positions, rotary / 2]` matrices of the input's element, of a row and a column at least, or
/// whose rotated channels outnumber the input's.
pub const ROPE_TABLES_UNREAD: Decline = Decline::Unserved {
    why: "the tables are two [positions, rotary / 2] matrices of the input's element, rotary <= d",
};

/// What a launch of this kind declines before preparing anything: positions that are not
/// integers, `[batch, positions]` or `[1, positions]` against the input's batch and positions.
pub const ROPE_POSITIONS_UNREAD: Decline = Decline::Unserved {
    why: "the positions are [batch or 1, positions] integers, one for each input position",
};

/// What a launch of this kind declines before preparing anything: a norm whose weight is not
/// `[d]` or `[h, d]` against the input's heads of `d` channels, in the input's element.
pub const ROPE_NORM_WEIGHT_UNREAD: Decline = Decline::Unserved {
    why: "the norm's weight is [head_dim] or [heads, head_dim] in the input's element",
};

/// What a launch into a buffer its caller allocated declines: an output of another shape or
/// element than the input's, or not dense.
pub const ROPE_OUTPUT_UNREAD: Decline = Decline::Unserved {
    why: "the output takes the input's element and shape, laid densely",
};

/// The tensors of one rotary embedding, its output among them, and the problem they state.
///
/// The rows are read where they lie, whatever the order of their heads and positions, as long as
/// each row is contiguous, starts on a whole read of the device and lies a whole number of lines
/// from the next: a head-major view of a projection's position-major output is read in place. A
/// view that is not is copied into a dense one ([`PlainTensor::make_dense_aligned`]), as are tables
/// that do not start on a read. So the operands bind at the one width a dense row does
/// ([`RopeRoutineProblem::widest_width`]), which is the width a tuning key prepares its candidates
/// at.
///
/// The output is allocated dense, `[b, h, l, d]`, or handed in by the caller. A norm's weight is
/// read dense too, as `[1, d]` or `[h, d]`.
#[derive(Clone)]
pub struct RopeTensors {
    client: Client,
    input: PlainTensor,
    cos: PlainTensor,
    sin: PlainTensor,
    positions: PlainTensor,
    norm: Option<RopeNorm>,
    out: TensorHandle,
    problem: RopeRoutineProblem,
}

impl core::fmt::Debug for RopeTensors {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RopeTensors")
            .field("input", &self.input)
            .field("cos", &self.cos)
            .field("positions", &self.positions)
            .field(
                "norm",
                &self.norm.as_ref().map(|norm| (&norm.weight, norm.epsilon)),
            )
            .field("problem", &self.problem)
            .finish_non_exhaustive()
    }
}

/// The operands of a launch bound under one launcher. Not `Debug`: cubecl's `Launcher` is not.
pub struct RopeBinding {
    pub launcher: Launcher,
    pub input: Bound,
    pub out: Bound,
}

/// The extents a call states, checked from its shapes and elements alone.
#[derive(Debug, Clone, Copy)]
struct RopeAdmitted {
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
    rotary: usize,
    pairing: RopePairing,
    /// Rows of the norm's weight, where there is a norm: one every head shares, or one a head.
    norm: Option<usize>,
}

impl RopeTensors {
    /// The rotary embedding of `call`, its output allocated, read at `hw`'s I/O width.
    ///
    /// # Errors
    ///
    /// [`ROPE_ELEMENT_UNVERIFIED`], [`ROPE_INPUT_NOT_HEADS`], [`ROPE_TABLES_UNREAD`] and
    /// [`ROPE_POSITIONS_UNREAD`] and [`ROPE_NORM_WEIGHT_UNREAD`], what the routines decline
    /// whatever the device, and [`ELEMENT_NOT_ON_DEVICE`]: an element this device's runtime does
    /// not run.
    pub fn new(client: &Client, hw: &Hardware, call: &RopeCall) -> Result<Self, Decline> {
        let out = Self::allocate_out(client, call)?;
        Self::contiguous(client, hw, call, out)
    }

    /// A contiguous output for the rotary embedding of `call`: the input's shape and element.
    ///
    /// # Errors
    ///
    /// As [`RopeTensors::new`].
    pub fn allocate_out(client: &Client, call: &RopeCall) -> Result<TensorHandle, Decline> {
        admit(client, call)?;
        let (handle, _) = PlainTensor::empty_contiguous(
            client,
            call.input.binding().shape.clone(),
            call.input.elem(),
        );
        Ok(handle)
    }

    /// [`RopeTensors::new`] into `out`, a contiguous buffer the caller allocated
    /// ([`allocate_out`](Self::allocate_out)): what every candidate of a race writes into.
    ///
    /// # Errors
    ///
    /// As [`RopeTensors::new`], and [`ROPE_OUTPUT_UNREAD`].
    pub fn contiguous(
        client: &Client,
        hw: &Hardware,
        call: &RopeCall,
        out: TensorHandle,
    ) -> Result<Self, Decline> {
        let admitted = admit(client, call)?;
        let shape = &call.input.binding().shape;
        let dense = is_dense(out.shape(), out.strides());
        if !out.shape().iter().eq(shape.iter()) || out.dtype != call.input.elem() || !dense {
            return Err(ROPE_OUTPUT_UNREAD);
        }
        let read_bytes = hw.properties.io_width() as u64 / 8;
        let width = row_width(hw, call.input.elem(), admitted.dim, admitted.rotary);
        let input = rows_in_lines(client, call.input.clone(), width, read_bytes);
        let table = |table: &PlainTensor| table.clone().make_dense_aligned(client, read_bytes);
        let (cos, sin) = (table(&call.cos), table(&call.sin));
        // The weight's rows, `[1, d]` or `[h, d]`, dense from a read on.
        let norm = call
            .norm
            .as_ref()
            .zip(admitted.norm)
            .map(|(norm, rows)| RopeNorm {
                weight: table(&norm.weight)
                    .viewed(Metadata::new([rows, admitted.dim], [admitted.dim, 1])),
                epsilon: norm.epsilon,
            });
        let out_view = PlainTensor::from_handle(out.clone());
        let problem = RopeRoutineProblem {
            batch: admitted.batch,
            heads: admitted.heads,
            seq: admitted.seq,
            dim: admitted.dim,
            rotary: admitted.rotary,
            element: call.input.elem(),
            pairing: admitted.pairing,
            norm: admitted.norm.is_some(),
            elem_alignments: RopeOperands {
                input: input.elem_alignment(),
                out: Placement::from(&out_view).elem_alignment,
            },
            start_bytes: RopeOperands {
                input: input.start_bytes(),
                out: out_view.start_bytes(),
            },
        };
        Ok(Self {
            client: client.clone(),
            input,
            cos,
            sin,
            positions: call.positions.clone(),
            norm,
            out,
            problem,
        })
    }

    /// The output, in the input's shape.
    pub fn into_out(self) -> TensorHandle {
        self.out
    }

    /// The rows and the output bound as `blueprint` states them, on `grid`: under its
    /// partitioning, at its width.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind<M>(
        &self,
        blueprint: &RopeBlueprint<M>,
        grid: &Grid,
    ) -> Result<RopeBinding, Decline> {
        let partitioning = &blueprint.partitioning;
        // The grid's launcher, settled over the extents on its first launch and cloned after.
        let launcher = grid.launcher(self.client(), || {
            (
                partitioning.to_kernel(),
                partitioning.as_tile().space().clone(),
            )
        })?;
        let bind = |tensor: &PlainTensor| {
            launcher
                .arg(tensor.binding().clone(), self.problem.element)
                .dimensions(&[B, H, L, D])
                .vectorize(blueprint.width)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)
        };
        let input = bind(&self.input)?;
        let out = bind(&PlainTensor::from_handle(self.out.clone()))?;
        Ok(RopeBinding {
            launcher,
            input,
            out,
        })
    }

    /// The client the operands live on, which a launch submits to.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The problem the tensors state.
    pub fn problem(&self) -> &RopeRoutineProblem {
        &self.problem
    }

    /// The table of cosines, dense, `[p, r / 2]`.
    pub fn cos(&self) -> &PlainTensor {
        &self.cos
    }

    /// The table of sines, dense, `[p, r / 2]`.
    pub fn sin(&self) -> &PlainTensor {
        &self.sin
    }

    /// The positions, `[b, l]` or `[1, l]`, where they lie.
    pub fn positions(&self) -> &PlainTensor {
        &self.positions
    }

    /// The norm each row takes before it is turned, where it takes one: its weight dense,
    /// `[1, d]` or `[h, d]`.
    pub fn norm(&self) -> Option<&RopeNorm> {
        self.norm.as_ref()
    }
}

/// `call`'s extents, checked from its shapes and elements alone, before any copy.
///
/// # Errors
///
/// As [`RopeTensors::new`].
fn admit(client: &Client, call: &RopeCall) -> Result<RopeAdmitted, Decline> {
    let input = &call.input;
    if !matches!(input.elem(), ElemType::Float(_)) {
        return Err(ROPE_ELEMENT_UNVERIFIED);
    }
    if !input.runs_on(client) {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    let [batch, heads, seq, dim] = input.binding().shape[..] else {
        return Err(ROPE_INPUT_NOT_HEADS);
    };
    let (cos, sin) = (&call.cos, &call.sin);
    let columns = match cos.binding().shape[..] {
        [rows, columns]
            if rows > 0
                && columns > 0
                && 2 * columns <= dim
                && cos.elem() == input.elem()
                && sin.elem() == input.elem()
                && sin.binding().shape[..] == cos.binding().shape[..] =>
        {
            columns
        }
        _ => return Err(ROPE_TABLES_UNREAD),
    };
    let positions = &call.positions;
    let integers = matches!(positions.elem(), ElemType::Int(_) | ElemType::UInt(_));
    match positions.binding().shape[..] {
        [entries, length] if integers && length == seq && (entries == 1 || entries == batch) => {}
        _ => return Err(ROPE_POSITIONS_UNREAD),
    }
    if !positions.runs_on(client) {
        return Err(ELEMENT_NOT_ON_DEVICE);
    }
    let norm = match &call.norm {
        None => None,
        Some(norm) => {
            let weight = &norm.weight;
            let rows = match weight.binding().shape[..] {
                [channels] if channels == dim => 1,
                [rows, channels] if channels == dim && (rows == 1 || rows == heads) => rows,
                _ => return Err(ROPE_NORM_WEIGHT_UNREAD),
            };
            if weight.elem() != input.elem() {
                return Err(ROPE_NORM_WEIGHT_UNREAD);
            }
            Some(rows)
        }
    };
    Ok(RopeAdmitted {
        batch,
        heads,
        seq,
        dim,
        rotary: 2 * columns,
        pairing: call.pairing,
        norm,
    })
}

/// The width a dense row of `dim` channels of `element`, its first `rotary` turned, binds at on
/// `hw`: what the operands' one requirement ([`RopeOperand::require_along_row`]) settles at the
/// device's widest read. A view of the rows whose rows step by whole lines of it is read in place.
fn row_width(hw: &Hardware, element: ElemType, dim: usize, rotary: usize) -> usize {
    let mut vectorization = Vectorization::new();
    RopeOperand::require_along_row(dim, rotary, &mut vectorization);
    vectorization.width(RopeOperand::Input, |_| hw.vector_ceiling(element))
}

/// `input`'s rows where they lie, where each is contiguous, starts on a read of `read_bytes` and
/// steps to every other by whole lines of `width`; a dense copy of them otherwise.
fn rows_in_lines(
    client: &Client,
    input: PlainTensor,
    width: usize,
    read_bytes: u64,
) -> PlainTensor {
    let (shape, strides) = (&input.binding().shape, &input.binding().strides);
    let rank = shape.len();
    let contiguous_rows = shape[rank - 1] <= 1 || strides[rank - 1] == 1;
    let whole_lines =
        (0..rank - 1).all(|dim| shape[dim] <= 1 || strides[dim].is_multiple_of(width));
    let starts_on_a_read = input.start_bytes().is_multiple_of(read_bytes.max(1));
    match contiguous_rows && whole_lines && starts_on_a_read && !input.is_tiled() {
        true => input,
        false => input.make_dense_aligned(client, read_bytes),
    }
}
