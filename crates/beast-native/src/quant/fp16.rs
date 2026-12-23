//! Bit-exact IEEE half <-> float conversions, ported from the frozen oracle's
//! ggml: `ggml/src/ggml-impl.h:439-486` (beast-m5 @ 9083e4348):
//!   - `ggml_compute_fp16_to_fp32` (lines 439-460): magic-number bit method.
//!   - `ggml_compute_fp32_to_fp16` (lines 462-486): needed for F16 KV storage
//!     rounding (N1 design decision D4: mirror the oracle's `-ctk f16` window
//!     cache).
//!
//! Both are verified bit-exact against goldens captured from the frozen
//! ggml-base.dll (tools/n1-quant-golden): fp16_to_f32 for ALL 65536 half
//! patterns; f32_to_fp16 for deterministic PRNG samples + edge cases.
//!
//! All integer arithmetic uses wrapping operations to match C `uint32_t`
//! overflow semantics; all float arithmetic is single-op IEEE-754 (no FMA
//! contraction possible: each expression has one op).

/// f32 bit pattern <-> float helpers (safe: no transmute, via from_bits/to_bits).
#[inline]
fn bits_to_f32(b: u32) -> f32 {
    f32::from_bits(b)
}

#[inline]
fn f32_to_bits(f: f32) -> u32 {
    f.to_bits()
}

/// ggml_compute_fp16_to_fp32 (ggml-impl.h:439-460), bit-exact port.
#[inline]
pub fn fp16_to_f32(h: u16) -> f32 {
    let w = (h as u32) << 16;
    let sign = w & 0x8000_0000;
    let two_w = w.wrapping_add(w);

    let exp_offset: u32 = 0xE0 << 23;
    // 0x1.0p-112f: exponent field = 127 - 112 = 15 -> 15 << 23 = 0x07800000.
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

/// ggml_compute_fp32_to_fp16 (ggml-impl.h:462-486), ported — with ONE
/// documented deviation: NaN handling follows the x86 F16C instruction
/// (`_cvtss_sh`), which is what the frozen x86 ggml-base.dll actually uses
/// (simd-mappings.h maps GGML_CPU_FP32_TO_FP16 -> _cvtss_sh). The
/// ggml-impl.h magic-number converter differs from F16C ONLY on NaN
/// payloads: magic canonicalizes to 0x7E00/0xFE00 (payload dropped), F16C
/// keeps sign + quiet bit + top-10 mantissa bits (sign | 0x7E00 |
/// ((mant >> 13) & 0x3FF)). Measured: 0/65536 h2f and 0/16384 f2h
/// non-NaN mismatches; 70/16408 NaN-only mismatches
/// (tools/n1-quant-golden fp16_crosscheck golden). Non-NaN path is the
/// magic-number method, bit-identical to F16C on all sampled patterns.
#[inline]
pub fn f32_to_fp16(f: f32) -> u16 {
    let w = f.to_bits();
    if (w & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN: F16C semantics (sign + quiet + top-10 mantissa bits)
        let sign = w & 0x8000_0000;
        let mant = (w >> 13) & 0x3ff;
        return ((sign >> 16) | 0x7e00 | mant) as u16;
    }
    // 0x1.0p+112f = 239 << 23 (matches the fallback constant 0x77800000,
    // ggml-impl.h:467); 0x1.0p-110f = 17 << 23 = 0x08800000 (ggml-impl.h:468).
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_to_f32_known_values() {
        // Spot checks against IEEE-754 semantics (the full 65536-pattern golden
        // lives in tests/dequant_golden.rs, captured from the frozen DLL).
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert_eq!(fp16_to_f32(0x8000), -0.0);
        assert_eq!(fp16_to_f32(0x3C00), 1.0);
        assert_eq!(fp16_to_f32(0xC000), -2.0);
        assert_eq!(fp16_to_f32(0x7BFF), 65504.0); // max normal
        assert_eq!(fp16_to_f32(0x0001), 2f32.powi(-24)); // min subnormal
        assert_eq!(fp16_to_f32(0x0400), 2f32.powi(-14)); // min normal
        assert!(fp16_to_f32(0x7C00).is_infinite());
        assert!(fp16_to_f32(0x7E00).is_nan());
        // 0x6400 = 1.0 * 2^1? exp=25 -> 2^(25-15)=1024, mantissa 0 -> 1024
        assert_eq!(fp16_to_f32(0x6400), 1024.0);
    }

    #[test]
    fn f32_to_fp16_known_values() {
        assert_eq!(f32_to_fp16(0.0), 0x0000);
        assert_eq!(f32_to_fp16(-0.0), 0x8000);
        assert_eq!(f32_to_fp16(1.0), 0x3C00);
        assert_eq!(f32_to_fp16(-2.0), 0xC000);
        assert_eq!(f32_to_fp16(65504.0), 0x7BFF);
        assert_eq!(f32_to_fp16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_fp16(1.0 + 2e-8), 0x3C00); // rounds to 1.0
        assert_eq!(f32_to_fp16(1.0 + 1e-3), 0x3C01); // next representable
    }

    #[test]
    fn f32_to_fp16_nan_follows_f16c_payload_rule() {
        // F16C (_cvtss_sh, what the frozen x86 DLL uses): NaN -> sign | 0x7E00
        // | ((mant >> 13) & 0x3FF). The ggml-impl.h magic method canonicalizes
        // to 0x7E00/0xFE00 instead (payload dropped) — measured 70/16408
        // NaN-only mismatches (fp16_crosscheck golden). Patterns taken from the
        // cross-check capture.
        let n1 = f32::from_bits(0x7f90bbd3);
        assert_eq!(f32_to_fp16(n1), 0x7e85);
        let n2 = f32::from_bits(0xfff64606);
        assert_eq!(f32_to_fp16(n2), 0xffb2);
        let qnan = f32::from_bits(0x7fc00000);
        assert_eq!(f32_to_fp16(qnan), 0x7e00);
    }

    #[test]
    fn roundtrip_finite_normals() {
        // f16 -> f32 -> f16 must be identity for every finite f16 pattern
        // (the conversions are exact inverses on representable values).
        for h in 0u32..0x10000 {
            let f = fp16_to_f32(h as u16);
            if f.is_finite() {
                assert_eq!(f32_to_fp16(f), h as u16, "roundtrip failed for {h:#06x}");
            }
        }
    }
}
