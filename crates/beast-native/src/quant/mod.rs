//! Quantization types present in DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS.
//!
//! The model's exact quant census is header-verified in
//! docs/native/deepseek41-tensors.json (1043 tensors). Types NOT present are
//! deliberately absent (no F16, no IQ4_NL, no IQ1_M, no Q4_K/Q5_K-attn —
//! DEEPSEEK41-SPEC.md §3/§9).
//!
//! Block layouts + dequant algorithms: ported from the frozen oracle's ggml
//! (beast-m5 @ 9083e4348): ggml/src/ggml-common.h (block structs, lines
//! 274-466) and ggml/src/ggml-quants.c (dequantize_row_*, lines 556-2788).
//! Bit-exactness is verified by tests against goldens captured from the frozen
//! ggml-base.dll (tools/n1-quant-golden).

mod dense_gemv;
mod dequant;
mod fp16;
mod gemv;
mod kv;
mod matmul;
mod q8k_gemv;
mod tables_gen;

pub use dense_gemv::{dense_matmul, quantize_act_q8_0_soa};
pub use dequant::{dequantize_row, QuantError};
pub use fp16::{f32_to_fp16, fp16_to_f32};
pub use gemv::{expert_matmul, expert_mgemm};
pub use kv::{
    accumulate_segment, decode_segment, dot_segment, encode_e2m1, encode_e4m3, encode_row,
    encode_segment, fp4_e2m1_table, fp8_e4m3_table, packed_row_len, packed_segment_len,
    packed_segment_offset, KvDtype, FP4_BLOCK, FP4_MAX, FP8_MAX,
};
pub use matmul::{
    bf16_bits_to_f32, dot_row, f32_to_bf16_bits, matmul, nearest_int, quantize_act,
    quantize_row_q8_0, quantize_row_q8_k, ActQ, MatmulError, Q8KBlock, Q8_0Block,
};
pub use q8k_gemv::{expert_matmul_q8k, expert_matmul_q8k_prequant, quantize_act_soa, ActSoa};
pub use tables_gen::{
    IQ1_S_GRID, IQ2_S_GRID, IQ2_XS_GRID, IQ2_XXS_GRID, IQ3_XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS,
    NGRID_IQ1S,
};

/// A quantization type present in our model, with its GGUF/ggml type index.
/// Indices verified against ggml/include/ggml.h:219-249 (beast-m5 @ 9083e4348).
/// Variant names mirror the GGUF/ggml type names exactly (contract alignment
/// with DEEPSEEK41-SPEC.md §3), hence the non-camel-case allow.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum QuantType {
    F32 = 0,
    Q2_K = 10,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ2_S = 22,
    Q8_0 = 8,
    BF16 = 30,
}

impl QuantType {
    /// Map a GGUF/ggml type index to a supported type.
    pub fn from_gguf_index(i: i64) -> Option<Self> {
        match i {
            0 => Some(Self::F32),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            16 => Some(Self::IQ2_XXS),
            17 => Some(Self::IQ2_XS),
            18 => Some(Self::IQ3_XXS),
            19 => Some(Self::IQ1_S),
            22 => Some(Self::IQ2_S),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ2_S => "IQ2_S",
            Self::BF16 => "BF16",
        }
    }

    /// Bytes per block (static_assert-verified layouts, ggml-common.h:274-466).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::BF16 => 2,
            Self::Q8_0 => 34,    // ggml_half d + int8 qs[32]
            Self::Q2_K => 84,    // scales[16] + qs[64] + d + dmin
            Self::Q5_K => 176,   // d + dmin + scales[12] + qh[32] + qs[128]
            Self::Q6_K => 210,   // ql[128] + qh[64] + scales[16] + d
            Self::IQ2_XXS => 66, // d + qs u16[32]
            Self::IQ2_XS => 74,  // d + qs u16[32] + scales[8]
            Self::IQ2_S => 82,   // d + qs[64] + qh[8] + scales[8]
            Self::IQ3_XXS => 98, // d + qs[96]
            Self::IQ1_S => 50,   // d + qs[32] + qh u16[8]
        }
    }

    /// Elements dequantized per block.
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::BF16 => 1,
            Self::Q8_0 => 32, // QK8_0
            _ => 256,         // QK_K
        }
    }

    /// True for the super-block (K-quant / IQ) family using QK_K = 256.
    pub const fn is_qk_k(self) -> bool {
        self.block_elems() == 256
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_bytes_match_tensor_census() {
        // Arithmetic identities cross-checked against the header-verified tensor
        // table (docs/native/deepseek41-tensors.json, 2026-12-20 scan). The
        // authoritative per-tensor check lives in the loader tests (which read the
        // real JSON); here we pin the block-size arithmetic.
        let experts = 5120usize * 2304 * 384 / 256; // blocks per [5120,2304,384] tensor
        assert_eq!(experts, 17_694_720);
        assert_eq!(66 * experts, 1_167_851_520); // IQ2_XXS gate/up (1113.75 MiB ~ census 1114)
        assert_eq!(50 * experts, 884_736_000); // IQ1_S gate/up (844 MiB class)
        assert_eq!(82 * experts, 1_450_967_040); // IQ2_S (1384 MiB class)
        assert_eq!(98 * experts, 1_734_082_560); // IQ3_XXS down (1654 MiB class)
        assert_eq!(74 * experts, 1_309_409_280); // IQ2_XS down (1249 MiB class)
        assert_eq!(84 * experts, 1_486_356_480); // Q2_K down L0 (1418 MiB class)
                                                 // Q5_K engram row: 256 elems = 1 block = 176 B (DEEPSEEK41-SPEC §3.2);
                                                 // 176 * 768_022_850 == tensors.json per_layer_token_embd nbytes exactly.
        assert_eq!(QuantType::Q5_K.block_bytes(), 176);
        assert_eq!(176u64 * 768_022_850, 135_172_021_600);
        // Q6_K attn_kv [5120,512] = 2.051 MiB; Q8_0 attn_kv = 2.656 MiB
        assert_eq!(210 * (5120 * 512 / 256), 2_150_400);
        assert_eq!(34 * (5120 * 512 / 32), 2_785_280);
    }

    #[test]
    fn census_byte_totals() {
        // Per-type GiB totals from the scan (DEEPSEEK41-SPEC §3), recomputed from
        // block arithmetic for the expert tensors:
        // IQ1_S census total 16.48 GiB = gate/up L0-9 only (20 tensors).
        let iq1s_total = 20u64 * 50 * 17_694_720;
        let gib = iq1s_total as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            (gib - 16.48).abs() < 0.05,
            "IQ1_S total {gib:.2} GiB vs census 16.48"
        );
        // IQ2_XXS: gate/up L10-24 (30) + down L2-4 (3) = 33 tensors -> 35.89 GiB
        let iqq = 33u64 * 66 * 17_694_720;
        let gib2 = iqq as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            (gib2 - 35.89).abs() < 0.05,
            "IQ2_XXS total {gib2:.2} GiB vs census 35.89"
        );
        // IQ2_S: gate/up L25-39 (30) + down L10-19,35-39 (15) = 45 -> 60.81 GiB
        let iq2s = 45u64 * 82 * 17_694_720;
        let gib3 = iq2s as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            (gib3 - 60.81).abs() < 0.05,
            "IQ2_S total {gib3:.2} GiB vs census 60.81"
        );
    }

    #[test]
    fn gguf_indices_round_trip() {
        for i in [0, 8, 10, 13, 14, 16, 17, 18, 19, 22, 30] {
            let qt = QuantType::from_gguf_index(i).expect("supported");
            assert_eq!(qt as i64, i);
        }
        assert!(QuantType::from_gguf_index(1).is_none()); // F16 not in model
        assert!(QuantType::from_gguf_index(20).is_none()); // IQ4_NL not in model
    }
}
