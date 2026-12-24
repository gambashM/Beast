//! Bit-exact IEEE half <-> float and BF16 conversions.
//!
//! Ports of `crates/beast-native/src/quant/fp16.rs` and the BF16 helpers in
//! `crates/beast-native/src/quant/matmul.rs` (ggml `ggml-impl.h` magic-number
//! methods, read-only reference). Kept local so this crate is self-contained
//! and does not depend on `beast-native`.

#[inline]
fn bits_to_f32(b: u32) -> f32 {
    f32::from_bits(b)
}

#[inline]
fn f32_to_bits(f: f32) -> u32 {
    f.to_bits()
}

/// ggml_compute_fp16_to_fp32 (ggml-impl.h:439-460).
#[inline]
pub fn fp16_to_f32(h: u16) -> f32 {
    let w = (h as u32) << 16;
    let sign = w & 0x8000_0000;
    let two_w = w.wrapping_add(w);
    let exp_offset: u32 = 0xE0 << 23;
    let exp_scale = bits_to_f32(0x0780_0000); // 2^-112
    let normalized_value = bits_to_f32((two_w >> 4).wrapping_add(exp_offset)) * exp_scale;
    let magic_mask: u32 = 126 << 23;
    let magic_bias = 0.5f32;
    let denormalized_value = bits_to_f32((two_w >> 17) | magic_mask) - magic_bias;
    let denormalized_cutoff: u32 = 1 << 27;
    let result = sign
        | (if two_w < denormalized_cutoff {
            f32_to_bits(denormalized_value)
        } else {
            f32_to_bits(normalized_value)
        });
    bits_to_f32(result)
}

/// ggml_compute_fp32_to_fp16 (ggml-impl.h:462-486), NaN handling follows the
/// x86 F16C instruction (`_cvtss_sh`) — same deviation as beast-native.
#[inline]
pub fn f32_to_fp16(f: f32) -> u16 {
    let w = f.to_bits();
    if (w & 0x7fff_ffff) > 0x7f80_0000 {
        let sign = w & 0x8000_0000;
        let mant = (w >> 13) & 0x3ff;
        return ((sign >> 16) | 0x7e00 | mant) as u16;
    }
    let scale_to_inf = bits_to_f32(0x7780_0000);
    let scale_to_zero = bits_to_f32(0x0880_0000);
    let base = (f.abs() * scale_to_inf) * scale_to_zero;
    let shl1_w = w.wrapping_add(w);
    let sign = w & 0x8000_0000;
    let mut bias = shl1_w & 0xFF00_0000;
    if bias < 0x7100_0000 {
        bias = 0x7100_0000;
    }
    let base = bits_to_f32((bias >> 1).wrapping_add(0x0780_0000)) + base;
    let bits = f32_to_bits(base);
    let exp_bits = (bits >> 13) & 0x0000_7C00;
    let mantissa_bits = bits & 0x0000_0FFF;
    let nonsign = exp_bits + mantissa_bits;
    ((sign >> 16)
        | (if shl1_w > 0xFF00_0000 {
            0x7E00
        } else {
            nonsign
        })) as u16
}

/// ggml_compute_fp32_to_bf16 (ggml-impl.h:726-739): RNE + quiet-NaN.
#[inline]
pub fn f32_to_bf16_bits(f: f32) -> u16 {
    let i = f.to_bits();
    if (i & 0x7fff_ffff) > 0x7f80_0000 {
        return ((i >> 16) | 64) as u16;
    }
    ((i.wrapping_add(0x7fff + ((i >> 16) & 1))) >> 16) as u16
}

/// BF16 bits -> f32 (exact: BF16 is the top 16 bits of f32).
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_known_values() {
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert_eq!(fp16_to_f32(0x3C00), 1.0);
        assert_eq!(fp16_to_f32(0xC000), -2.0);
        assert_eq!(fp16_to_f32(0x7BFF), 65504.0);
        assert_eq!(fp16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_fp16(1.0), 0x3C00);
        assert_eq!(f32_to_fp16(-2.0), 0xC000);
        assert_eq!(f32_to_fp16(65504.0), 0x7BFF);
    }

    #[test]
    fn fp16_roundtrip_finite_normals() {
        for h in 0u32..0x10000 {
            let f = fp16_to_f32(h as u16);
            if f.is_finite() {
                assert_eq!(f32_to_fp16(f), h as u16, "roundtrip failed for {h:#06x}");
            }
        }
    }

    #[test]
    fn bf16_rne_and_roundtrip() {
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        let halfway = f32::from_bits(1.0f32.to_bits() + (1 << 15));
        assert_eq!(f32_to_bf16_bits(halfway), 0x3F80); // tie-to-even
        for b in [0x3F80u16, 0xC000, 0x0000, 0x8000, 0x7F80] {
            assert_eq!(f32_to_bf16_bits(bf16_bits_to_f32(b)), b);
        }
    }
}
