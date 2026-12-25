//! RoPE — CPU reference / cache builder for the GPU `rope` kernel.
//!
//! Exact port of `crates/beast-native/src/ops/rope.rs` (ggml-cpu
//! ops.cpp:6341-6379, ggml.c:4523-4539, deepseek41.cpp:598-605):
//! ratio == 0 layers use the plain regime; ratio > 0 layers (L33-39,
//! compress ratio 1) use compressed YaRN: freq_base 160000,
//! freq_scale = 1/16, ext_factor 1.0, attn_factor cancelling ggml's
//! mscale, betas 32/1, n_ctx_orig 65536, which yields corr_dims
//! [15, 25] at n_dims = 64. The GPU `rope` kernel consumes the cache
//! built here verbatim, with `invert` for `rope_apply_back`.

use crate::fp16::{f32_to_fp16, fp16_to_f32};

/// Per-layer RoPE regime (beast-native `ops::rope::RopeRegime`).
#[derive(Debug, Clone, Copy)]
pub struct RopeRegime {
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub n_ctx_orig: i32,
}

impl RopeRegime {
    /// ratio == 0 layers: freq_scale 1.0, ext 0, attn 1.0.
    pub fn plain(freq_base: f32) -> Self {
        Self {
            freq_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 0.0,
            beta_slow: 0.0,
            n_ctx_orig: 0,
        }
    }

    /// ratio > 0 layers: freq_scale = 1/rope_scaling_factor, ext 1.0,
    /// attn_factor = 1/(1 + 0.1*ln(1/freq_scale)) cancelling mscale.
    pub fn compressed(
        freq_base: f32,
        rope_scaling_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        n_ctx_orig: i32,
    ) -> Self {
        let freq_scale = 1.0 / rope_scaling_factor;
        let attn_factor = if beta_fast != 0.0 || rope_scaling_factor != 1.0 {
            1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
        } else {
            1.0
        };
        Self {
            freq_base,
            freq_scale,
            ext_factor: 1.0,
            attn_factor,
            beta_fast,
            beta_slow,
            n_ctx_orig,
        }
    }

    /// corr_dims[2] (ggml.c:4527-4539, truncate = true).
    fn corr_dims(&self, n_dims: usize) -> [f32; 2] {
        let corr_dim = |n_rot: f32, base: f32| -> f32 {
            (n_dims as f32) * ((self.n_ctx_orig as f32) / (n_rot * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let mut start = corr_dim(self.beta_fast, self.freq_base).floor();
        let mut end = corr_dim(self.beta_slow, self.freq_base).ceil();
        start = start.max(0.0);
        end = end.min((n_dims as f32) - 1.0);
        [start, end]
    }

    /// cos/sin cache for one position: interleaved `[cos0, sin0, …]`,
    /// mscale folded in exactly as ggml does.
    pub fn cache(&self, pos: i32, n_dims: usize) -> Vec<f32> {
        assert!(n_dims.is_multiple_of(2));
        let n_pairs = n_dims / 2;
        let mut cache = vec![0.0f32; n_dims];
        let theta_scale = self.freq_base.powf(-2.0 / n_dims as f32);
        let dims = self.corr_dims(n_dims);
        let (low, high) = (dims[0], dims[1]);
        let mut theta = pos as f32;
        for j in 0..n_pairs {
            let i0 = 2 * j;
            let theta_extrap = theta;
            let theta_interp = self.freq_scale * theta_extrap;
            let mut theta_eff = theta_interp;
            let mut mscale = self.attn_factor;
            if self.ext_factor != 0.0 {
                let y = (j as f32 - low) / (high - low).max(0.001);
                let ramp_mix = (1.0 - y.clamp(0.0, 1.0)) * self.ext_factor;
                theta_eff = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                mscale *= 1.0 + 0.1 * (1.0 / self.freq_scale).ln();
            }
            cache[i0] = theta_eff.cos() * mscale;
            cache[i0 + 1] = theta_eff.sin() * mscale;
            theta *= theta_scale;
        }
        cache
    }
}

/// cos/sin cache for one position, plain regime.
pub fn rope_cache_plain(pos: usize, n_dims: usize, freq_base: f32) -> Vec<f32> {
    RopeRegime::plain(freq_base).cache(pos as i32, n_dims)
}

/// cos/sin cache for one position, compressed (YaRN) regime.
pub fn rope_cache_compressed(
    pos: usize,
    n_dims: usize,
    freq_base: f32,
    rope_scaling_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    n_ctx_orig: i32,
) -> Vec<f32> {
    RopeRegime::compressed(
        freq_base,
        rope_scaling_factor,
        beta_fast,
        beta_slow,
        n_ctx_orig,
    )
    .cache(pos as i32, n_dims)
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
    fn compressed_corr_dims_match_audit() {
        // floor(64*ln(65536/(32*2pi))/(2 ln 160000)) = 15,
        // ceil(64*ln(65536/(2pi))/(2 ln 160000)) = 25.
        let r = RopeRegime::compressed(160_000.0, 16.0, 32.0, 1.0, 65_536);
        assert_eq!(r.corr_dims(64), [15.0, 25.0]);
    }

    #[test]
    fn compressed_mscale_cancels() {
        let r = RopeRegime::compressed(160_000.0, 16.0, 32.0, 1.0, 65_536);
        let mscale = r.attn_factor * (1.0 + 0.1 * (1.0 / r.freq_scale).ln());
        assert!((mscale - 1.0).abs() < 1e-6, "mscale {mscale}");
    }

    #[test]
    fn compressed_ramp_extreme_pairs() {
        let r = RopeRegime::compressed(160_000.0, 16.0, 32.0, 1.0, 65_536);
        let cache = r.cache(100, 64);
        let ts = 160_000f32.powf(-2.0 / 64.0);
        // j=0 <= low: pure extrapolation, theta = 100.
        assert!((cache[0] - 100.0f32.cos()).abs() < 1e-4);
        // j=25 >= high: pure interpolation, theta = fs*100*ts^25.
        let theta_interp = (1.0 / 16.0) * 100.0 * ts.powi(25);
        assert!((cache[50] - theta_interp.cos()).abs() < 1e-4);
        // j=20 blend: between the two.
        let te = 100.0 * ts.powi(20);
        let ti = te / 16.0;
        let y: f32 = (20.0 - 15.0) / (25.0 - 15.0);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        let expect = ti * (1.0 - ramp) + te * ramp;
        assert!((cache[40] - expect.cos()).abs() < 1e-4);
    }

    #[test]
    fn compressed_long_positions_roundtrip() {
        let r = RopeRegime::compressed(160_000.0, 16.0, 32.0, 1.0, 65_536);
        for pos in [0, 17, 4096, 65_536] {
            let cache = r.cache(pos, 64);
            assert!(
                cache.iter().all(|v| v.is_finite()),
                "pos {pos}: non-finite cache"
            );
            let mut row: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 2.5).collect();
            let orig = row.clone();
            rope_apply(&mut row, 448, 64, &cache);
            rope_apply_back(&mut row, 448, 64, &cache);
            for (a, b) in row.iter().zip(orig.iter()) {
                assert!((a - b).abs() < 1e-5, "pos {pos}: {a} != {b}");
            }
        }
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
