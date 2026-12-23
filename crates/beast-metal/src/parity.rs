//! Parity metrics shared by the GPU tests.
//!
//! Definition used throughout N3-4 (recorded in NOTES_N3_4.md):
//! - all values finite (no NaN/Inf);
//! - `max_rel = max_i |a_i - e_i| / max(1.0, max_j |e_j|)` — scale-normalized,
//!   so near-zero elements do not explode the metric (the same cancellation
//!   concern as beast-native's `check_dot_vs_dequant`, which normalizes by
//!   the sum of absolute term magnitudes);
//! - `cosine = (a·e) / (|a| |e|)`, with the zero-vector case requiring
//!   exact equality.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parity {
    pub max_rel: f32,
    pub max_abs: f32,
    pub cosine: f32,
}

pub fn parity(actual: &[f32], expected: &[f32]) -> Parity {
    assert_eq!(actual.len(), expected.len(), "parity: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_exp = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut ne = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        assert!(a.is_finite(), "actual contains non-finite {a}");
        assert!(e.is_finite(), "expected contains non-finite {e}");
        max_abs = max_abs.max((a - e).abs());
        max_exp = max_exp.max(e.abs());
        dot += a as f64 * e as f64;
        na += (a as f64) * (a as f64);
        ne += (e as f64) * (e as f64);
    }
    let cosine = if na == 0.0 || ne == 0.0 {
        if actual == expected {
            1.0
        } else {
            0.0
        }
    } else {
        (dot / (na.sqrt() * ne.sqrt())) as f32
    };
    Parity {
        max_rel: max_abs / max_exp.max(1.0),
        max_abs,
        cosine,
    }
}

/// Assert the N3-4 gate: `max_rel <= 1e-5`, `cosine >= 0.999999`, finite.
pub fn assert_parity(actual: &[f32], expected: &[f32], ctx: &str) {
    let p = parity(actual, expected);
    assert!(
        p.max_rel <= 1e-5,
        "{ctx}: max_rel {:.3e} > 1e-5 (max_abs {:.3e}, cosine {:.9})",
        p.max_rel,
        p.max_abs,
        p.cosine
    );
    assert!(
        p.cosine >= 0.999_999,
        "{ctx}: cosine {:.9} < 0.999999 (max_rel {:.3e})",
        p.cosine,
        p.max_rel
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_is_perfect() {
        let p = parity(&[1.0, -2.0, 3.0], &[1.0, -2.0, 3.0]);
        assert_eq!(p.max_rel, 0.0);
        assert_eq!(p.cosine, 1.0);
    }

    #[test]
    fn scale_normalized_metric() {
        // A 1e-6 absolute error on a vector with max 1000 is max_rel 1e-9,
        // not 1e-3 — the property the GPU parity tests rely on.
        let p = parity(&[1000.0 + 1e-6, 0.0], &[1000.0, 0.0]);
        assert!(p.max_rel < 1e-8, "max_rel {}", p.max_rel);
    }
}
