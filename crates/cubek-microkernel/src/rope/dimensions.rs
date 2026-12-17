use cubecl::tile::Dimension;

/// The batch the rows come in, which the positions are read along beside [`L`].
pub const B: Dimension = Dimension(0);
/// The heads: rows that share a position, and so a row of either table.
pub const H: Dimension = Dimension(1);
/// The sequence: the rows the positions name, one position each in every batch entry.
pub const L: Dimension = Dimension(2);
/// The channels of a row, the rotated ones first: every row spans them whole.
pub const D: Dimension = Dimension(3);
