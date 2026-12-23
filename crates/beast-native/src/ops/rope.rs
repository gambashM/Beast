//! RoPE / YaRN — exact port of the frozen oracle's rope path.
//!
//! Sources (beast-m5 @ 9083e4348):
//!   - rope_yarn_ramp:            ggml-cpu/ops.cpp:6341-6344
//!   - rope_yarn:                 ggml-cpu/ops.cpp:6348-6363
//!   - rope cache init:           ggml-cpu/ops.cpp:6365-6379
//!   - corr_dim / corr_dims: ggml.c:4523-4539 (truncate = true default,
//!     ggml.c:4393/4605-4608; deepseek41 never calls set_truncate)
//!   - rotate_pairs (NORMAL):     ggml-cpu/ops.cpp:6452-6469, 6596-6598
//!   - offset window:             ggml.c:4584-4595 (params[15]); kernel
//!     ops.cpp:6501, 6611-6624 (window-only rotate, rest copied verbatim)
//!   - inverse (ROPE_BACK):       ops.cpp:6658-6682 (sin_sign = -1)
//!   - per-layer regime:          models/deepseek41.cpp:598-605
//!   - attn_factor cancellation:  models/models.h:1361-1367
//!
//! Rope type = LLAMA_ROPE_TYPE_NORM (consecutive pairs) for deepseek4/41
//! (llama-model.cpp:3413-3501) — pairs (2j, 2j+1) inside [offset, offset+n_dims).

/// Per-layer RoPE regime (deepseek41.cpp:598-605).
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
    /// ratio == 0 layers (0, 1): base from metadata rope.freq_base (10000),
    /// freq_scale 1.0, ext 0, attn 1.0 (deepseek41.cpp:598-605).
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

    /// ratio > 0 layers (2..39): compress_rope_freq_base (160000),
    /// freq_scale = 1/rope.scaling.factor (1/16), ext_factor = 1.0 (yarn
    /// default — no ext key in this GGUF; llama-context.cpp:325-327),
    /// attn_factor = dsv4_rope_attn_factor (models.h:1361-1367) which cancels
    /// ggml's mscale, betas 32/1, n_ctx_orig 65536.
    pub fn compressed(
        freq_base: f32,
        rope_scaling_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        n_ctx_orig: i32,
    ) -> Self {
        let freq_scale = 1.0 / rope_scaling_factor;
        let attn_factor = if beta_fast != 0.0 || rope_scaling_factor != 1.0 {
            // dsv4_rope_attn_factor(freq_scale, ext=1): 1/(1 + 0.1*ln(1/fs))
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
            // n_dims * logf(ctx / (n_rot * 2 * PI_float)) / (2 * logf(base))
            let pi = std::f32::consts::PI; // (float)M_PI
            (n_dims as f32) * ((self.n_ctx_orig as f32) / (n_rot * 2.0 * pi)).ln()
                / (2.0 * base.ln())
        };
        let mut start = corr_dim(self.beta_fast, self.freq_base);
        let mut end = corr_dim(self.beta_slow, self.freq_base);
        start = start.floor();
        end = end.ceil();
        [start.max(0.0), end.min((n_dims as f32) - 1.0)]
    }

    /// cos/sin cache for one position: `n_pairs` pairs, interleaved
    /// [cos0, sin0, cos1, sin1, ...] matching ggml's cache layout
    /// (ops.cpp:6365-6379). mscale folded in exactly as ggml does.
    pub fn cache(&self, pos: i32, n_dims: usize) -> Vec<f32> {
        let n_pairs = n_dims / 2;
        let mut cache = vec![0.0f32; n_dims];
        let theta_scale = self.freq_base.powf(-2.0 / n_dims as f32); // powf(base, -2/n_dims)
        let dims = self.corr_dims(n_dims);
        let low = dims[0];
        let high = dims[1];
        let mut theta = pos as f32; // theta_base = position (ops.cpp:6369)
        for j in 0..n_pairs {
            let i0 = 2 * j;
            // rope_yarn (ops.cpp:6348-6363), freq_factors == nullptr -> ff = 1
            let theta_extrap = theta;
            let theta_interp = self.freq_scale * theta_extrap;
            let mut theta_eff = theta_interp;
            let mut mscale = self.attn_factor;
            if self.ext_factor != 0.0 {
                // rope_yarn_ramp (ops.cpp:6341-6344): y = (i0/2 - low)/max(0.001, high-low)
                let y = (j as f32 - low) / (high - low).max(0.001);
                let ramp_mix = (1.0 - y.clamp(0.0, 1.0)) * self.ext_factor;
                theta_eff = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                mscale *= 1.0 + 0.1 * (1.0 / self.freq_scale).ln(); // ops.cpp:6359
            }
            cache[i0] = theta_eff.cos() * mscale;
            cache[i0 + 1] = theta_eff.sin() * mscale;
            theta *= theta_scale; // ops.cpp:6377
        }
        cache
    }
}

/// Forward rope: rotate pairs (offset+2j, offset+2j+1) by the cache;
/// everything outside [offset, offset+n_dims) is left untouched
/// (ops.cpp:6596-6598, 6611-6624; rotate_pairs n_offset = 1 for NORMAL).
pub fn rope_apply(row: &mut [f32], offset: usize, n_dims: usize, cache: &[f32]) {
    assert!(offset + n_dims <= row.len());
    assert_eq!(cache.len(), n_dims);
    let n_pairs = n_dims / 2;
    for j in 0..n_pairs {
        let c = cache[2 * j];
        let s = cache[2 * j + 1];
        let x0 = row[offset + 2 * j];
        let x1 = row[offset + 2 * j + 1];
        // rotate_pairs (ops.cpp:6452-6469): dst0 = x0*c - x1*s; dst1 = x0*s + x1*c
        row[offset + 2 * j] = x0 * c - x1 * s;
        row[offset + 2 * j + 1] = x0 * s + x1 * c;
    }
}

/// Inverse rope (ROPE_BACK, ops.cpp:6658-6682): same cache, sin negated
/// (rotation by -theta = exact inverse).
pub fn rope_apply_back(row: &mut [f32], offset: usize, n_dims: usize, cache: &[f32]) {
    assert!(offset + n_dims <= row.len());
    assert_eq!(cache.len(), n_dims);
    let n_pairs = n_dims / 2;
    for j in 0..n_pairs {
        let c = cache[2 * j];
        let s = -cache[2 * j + 1];
        let x0 = row[offset + 2 * j];
        let x1 = row[offset + 2 * j + 1];
        row[offset + 2 * j] = x0 * c - x1 * s;
        row[offset + 2 * j + 1] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_regime_is_classic_rope() {
        // ratio-0: fs=1, ext=0 -> theta_j = pos * base^(-2j/64), mscale 1
        let r = RopeRegime::plain(10000.0);
        let cache = r.cache(1, 64);
        let ts = 10000f32.powf(-2.0 / 64.0);
        // pair 0: theta = 1 -> cos(1), sin(1)
        assert!((cache[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((cache[1] - 1.0f32.sin()).abs() < 1e-6);
        // pair 1: theta = ts
        assert!((cache[2] - ts.cos()).abs() < 1e-5);
        assert!((cache[3] - ts.sin()).abs() < 1e-5);
    }

    #[test]
    fn compressed_corr_dims_match_audit() {
        // Audit-derived: start = floor(64*ln(65536/(32*2pi))/(2 ln 160000)) = 15,
        // end = ceil(64*ln(65536/(2pi))/(2 ln 160000)) = 25 (port-notes §1).
        let r = RopeRegime::compressed(160000.0, 16.0, 32.0, 1.0, 65536);
        let dims = r.corr_dims(64);
        assert_eq!(dims, [15.0, 25.0], "corr_dims vs audit arithmetic");
    }

    #[test]
    fn compressed_mscale_cancels() {
        // attn_factor = 1/(1+0.1 ln 16); mscale = attn*(1+0.1 ln 16) ~= 1.0
        let r = RopeRegime::compressed(160000.0, 16.0, 32.0, 1.0, 65536);
        let mscale = r.attn_factor * (1.0 + 0.1 * (1.0 / r.freq_scale).ln());
        assert!((mscale - 1.0).abs() < 1e-6, "mscale {mscale}");
    }

    #[test]
    fn ramp_extreme_pairs() {
        // j <= low  -> ramp 1 -> pure extrapolation (theta = pos*ts^j, no fs)
        // j >= high -> ramp 0 -> pure interpolation (theta = fs*pos*ts^j)
        let r = RopeRegime::compressed(160000.0, 16.0, 32.0, 1.0, 65536);
        let cache = r.cache(100, 64);
        let ts = 160000f32.powf(-2.0 / 64.0);
        // pair 0 (j=0 <= 15): theta = 100 exactly (extrapolation)
        assert!((cache[0] - 100.0f32.cos()).abs() < 1e-4);
        // pair 25 (j=25 >= 25... high=25 -> ramp 0 at j=25): theta = fs*100*ts^25
        let theta_interp = (1.0 / 16.0) * 100.0 * ts.powi(25);
        assert!((cache[50] - theta_interp.cos()).abs() < 1e-4);
        // pair 20 (blend region 15 < 20 < 25): between the two
        let te = 100.0 * ts.powi(20);
        let ti = te / 16.0;
        let y: f32 = (20.0 - 15.0) / (25.0 - 15.0);
        let ramp = 1.0 - y.clamp(0.0, 1.0);
        let expect = ti * (1.0 - ramp) + te * ramp;
        assert!((cache[40] - expect.cos()).abs() < 1e-4);
    }

    #[test]
    fn apply_and_inverse_roundtrip() {
        let r = RopeRegime::plain(10000.0);
        let cache = r.cache(7, 64);
        let mut row: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 2.5).collect();
        let original = row.clone();
        rope_apply(&mut row, 448, 64, &cache);
        // outside the window untouched
        assert_eq!(&row[..448], &original[..448]);
        // window rotated (not identity for pos != 0)
        assert_ne!(&row[448..512], &original[448..512]);
        rope_apply_back(&mut row, 448, 64, &cache);
        for (a, b) in row.iter().zip(original.iter()) {
            assert!((a - b).abs() < 1e-5, "roundtrip {a} vs {b}");
        }
    }

    #[test]
    fn norm_preserves_window_norm() {
        // rotation preserves the 2-norm of each pair
        let r = RopeRegime::compressed(160000.0, 16.0, 32.0, 1.0, 65536);
        let cache = r.cache(1234, 64);
        let mut row = vec![0.0f32; 512];
        for j in 0..32 {
            row[448 + 2 * j] = 0.3 + j as f32 * 0.01;
            row[449 + 2 * j] = -0.7 + j as f32 * 0.02;
        }
        let before: f32 = row[448..512].iter().map(|v| v * v).sum();
        rope_apply(&mut row, 448, 64, &cache);
        let after: f32 = row[448..512].iter().map(|v| v * v).sum();
        assert!((before - after).abs() < 1e-4, "{before} vs {after}");
    }
}
