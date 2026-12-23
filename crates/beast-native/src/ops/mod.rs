//! Scalar reference ops for the beast-native deepseek41 forward pass (N1).
//!
//! Every op mirrors the frozen oracle's ggml CPU reference ONE-FOR-ONE
//! (beast-m5 @ 9083e4348) with file:line citations inline; operation order
//! and precision (f32 vs f64 accumulation, reciprocal-multiply vs divide)
//! are preserved. Known approximations (SIMD lane order, expf vs ggml_v_expf)
//! are tolerance-absorbed — see docs/research/n1-deepseek41-port-notes.md §4-5.
//!
//! Layout convention: activations are row-major f32 slices; `row` = contiguous
//! elements (ggml dim0). No SIMD, no unsafe (crate-level forbid).

pub mod act;
pub mod moe;
pub mod rmsnorm;
pub mod rope;
pub mod sinkhorn;
pub mod softmax;
pub mod threads;
pub mod topk;

pub use act::{sigmoid, silu, softplus, swiglu_clamp};
pub use rmsnorm::rms_norm_row;
pub use rope::{rope_apply, rope_apply_back, RopeRegime};
pub use sinkhorn::hc_sinkhorn;
pub use softmax::softmax_row_sinks;
pub use topk::{top_k_indices, top_k_indices_desc_tie_index};
