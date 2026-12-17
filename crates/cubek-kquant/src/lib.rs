//! Products by matrices kept as GGUF k-quant blocks, Q4_K and Q6_K: the routine that multiplies
//! many rows of activations by such a matrix without unpacking it first ([`kernels`]), and the
//! host decoding a test or a caller checks it against ([`reference`]).

pub mod kernels;
pub mod reference;
