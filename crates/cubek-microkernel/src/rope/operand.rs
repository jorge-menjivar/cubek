use cubecl::tile::launch::{VectorRequirement, Vectorization};

/// One of the operands of `out = x · cos + rotate(x) · sin` a launch binds through the tile
/// engine. The tables and the positions are read at a row a position names, so they are bound as
/// plain tensors beside them, at the width the input settles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RopeOperand {
    /// `[b, h, l, d]`: the rows rotated.
    Input,
    /// `[b, h, l, d]`.
    Out,
}

impl RopeOperand {
    /// The two operands, in the order this kind names them.
    pub const ALL: [Self; 2] = [Self::Input, Self::Out];

    /// What every microkernel of this kind requires of the operands of rows of `dim` channels, the
    /// first `rotary` of them rotated: a line holds channels of one part of the row only, a half
    /// of the rotated channels or the channels copied past them, so the width divides both; the
    /// two operands share it, a line of the output for each line of the input.
    pub fn require_along_row(dim: usize, rotary: usize, vectorization: &mut Vectorization<Self>) {
        for operand in Self::ALL {
            vectorization.require(VectorRequirement::Access {
                operand,
                elements: rotary / 2,
            });
            if dim > rotary {
                vectorization.require(VectorRequirement::Access {
                    operand,
                    elements: dim - rotary,
                });
            }
        }
        vectorization.require(VectorRequirement::Together {
            operand: Self::Input,
            with: Self::Out,
        });
    }
}

/// One value per operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RopeOperands<T> {
    pub input: T,
    pub out: T,
}

impl<T: Copy> RopeOperands<T> {
    /// The value `operand` holds.
    pub fn get(&self, operand: RopeOperand) -> T {
        match operand {
            RopeOperand::Input => self.input,
            RopeOperand::Out => self.out,
        }
    }
}
