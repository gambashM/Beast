//! RoPE (plain regime) — CPU reference for the GPU `rope` kernel.
//!
//! Port of `crates/beast-native/src/ops/rope.rs` restricted to the
//! ratio == 0 regime (`RopeRegime::plain`, deepseek41.cpp:598-605):
//! freq_scale 1.0, ext_factor 0, attn_factor 1.0, so the YaRN ramp /
//! corr_dims machinery is identity and the cache is the plain
//! `theta_j = pos * freq_base^(-2j/n_dims)` cos/sin pair sequence.
//! (L33-39 have compress ratio 1 in the real model — compressed YaRN —
//! but their compressed-KV/indexer state is built by earlier layers in
//! Stage-1; the Stage-2 runner executes the window path with the plain
//! regime, see NOTES_N3_4.md. The GPU `rope` kernel implements exactly
//! this cache, with `invert` for the post-attention `rope_apply_back`.)

use crate::fp16::{f32_to_fp16, fp16_to_f32};

/// cos/sin cache for one position: interleaved `[cos0, sin0, cos1, sin1, …]`
/// matching ggml's cache layout (ops.cpp:6365-6379).
pub fn rope_cache_plain(pos: usize, n_dims: usize, freq_base: f32) -> Vec<f32> {
    assert!(n_dims.is_multiple_of(2));
    let theta_scale = freq_base.powf(-2.0 / n_dims as f32);
    let mut cache = vec![0.0f32; n_dims];
    let mut theta = pos as f32;
    for j in 0..n_dims / 2 {
        cache[2 * j] = theta.cos();
        cache[2 * j + 1] = theta.sin();
        theta *= theta_scale;
    }
    cache
}

/// Forward rope: rotate consecutive pairs `(offset+2j, offset+2j+1)` by the
/// cache; everything outside `[offset, offset+n_dims)` is untouched.
pub fn rope_apply(row: &mut [f32], offset: usize, n_dims: usize, cache: &[f32]) {
    assert!(offset + n_dims <= row.len());
    assert_eq!(cache.len(), n_dims);
    for j in 0..n_dims / 2 {
        let c = cache[2 * j];
        let s = cache[2 * j + 1];
        let x0 = row[offset + 2 * j];
        let x1 = row[offset + 2 * j + 1];
        row[offset + 2 * j] = x0 * c - x1 * s;
        row[offset + 2 * j + 1] = x0 * s + x1 * c;
    }
}

/// Inverse rope (ROPE_BACK): sin negated.
pub fn rope_apply_back(row: &mut [f32], offset: usize, n_dims: usize, cache: &[f32]) {
    assert!(offset + n_dims <= row.len());
    assert_eq!(cache.len(), n_dims);
    for j in 0..n_dims / 2 {
        let c = cache[2 * j];
        let s = cache[2 * j + 1];
        let x0 = row[offset + 2 * j];
        let x1 = row[offset + 2 * j + 1];
        row[offset + 2 * j] = x0 * c + x1 * s;
        row[offset + 2 * j + 1] = -x0 * s + x1 * c;
    }
}

/// F16 round-trip used when storing KV rows in the oracle
/// (`f16_round`, attention.rs:701 — cpy_k `-ctk f16`).
pub fn f16_round(v: f32) -> f32 {
    fp16_to_f32(f32_to_fp16(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pos_zero_is_identity() {
        let cache = rope_cache_plain(0, 8, 10_000.0);
        let mut row = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope_apply(&mut row, 0, 8, &cache);
        assert_eq!(row, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn forward_then_back_roundtrips() {
        let cache = rope_cache_plain(7, 4, 10_000.0);
        let mut row = [0.3f32, -1.2, 2.5, 0.7, -0.4, 1.1, 0.9, -2.0];
        let orig = row;
        rope_apply(&mut row, 2, 4, &cache);
        assert_ne!(row, orig);
        assert_eq!(row[0], orig[0]);
        assert_eq!(row[1], orig[1]);
        rope_apply_back(&mut row, 2, 4, &cache);
        for (a, b) in row.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
    }
}
