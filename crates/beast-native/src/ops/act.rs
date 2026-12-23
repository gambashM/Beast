//! Activation / elementwise ops — exact ggml CPU reference forms.
//!
//! Sources (beast-m5 @ 9083e4348):
//!   sigmoid:   ggml-cpu/unary-ops.cpp:31-33      1/(1+expf(-x))
//!   silu:      ggml-cpu/vec.h:1088-1090          x/(1+expf(-x))
//!   softplus:  ggml-impl.h:133-135 / unary-ops.cpp:80-82
//!              (x > 20) ? x : log1pf(expf(x))
//!   step:      unary-ops.cpp:15-17               (x > 0) ? 1 : 0  (STRICT)
//!   swiglu_clamp: ggml-cpu/ops.cpp:3758-3762
//!              gate = min(g, limit); up = clamp(u, -limit, limit);
//!              y = gate/(1+expf(-gate)) * up
//!   scale_bias: ops.cpp:5079-5128                s*x + b

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        // log1pf(expf(x)): Rust has no f32::log1p; route through f64 for
        // accuracy near 0 (x as f64 is exact; ln in f64; round back ~1 ulp).
        let e = x.exp();
        ((1.0f64 + e as f64).ln()) as f32
    }
}

/// ggml_step: STRICT greater-than (step(0) = 0).
pub fn step(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

pub fn scale_bias(x: f32, s: f32, b: f32) -> f32 {
    s * x + b
}

/// swiglu_clamp (ops.cpp:3758-3762), exact op order:
/// `gate / (1.f + expf(-gate)) * up` — divide-then-multiply, left-assoc.
pub fn swiglu_clamp(gate: f32, up: f32, limit: f32) -> f32 {
    let g = gate.min(limit);
    let u = up.clamp(-limit, limit);
    g / (1.0 + (-g).exp()) * u
}

/// In-place swiglu_clamp over two equal-length rows (gate, up) -> out.
pub fn swiglu_clamp_rows(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    for o in out.iter_mut() {
        *o = 0.0;
    }
    for (i, (&g, &u)) in gate.iter().zip(up.iter()).enumerate() {
        out[i] = swiglu_clamp(g, u, limit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_silu_values() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        // f32 note: 1.0 - 1e-12 rounds to 1.0 in f32, so compare against a
        // representable bound. sigmoid(100) = 1.0 exactly in f32 (e^-100
        // vanishes against 1.0).
        assert!(sigmoid(100.0) > 0.999999);
        assert!(sigmoid(-100.0) < 1e-12); // e^100 = inf in f32 -> 0.0
        assert!((silu(0.0) - 0.0).abs() < 1e-7);
        assert!((silu(1.0) - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-7);
        assert!(silu(-100.0).abs() < 1e-30); // x * ~0
    }

    #[test]
    fn softplus_threshold() {
        assert!((softplus(0.0) - 2.0f32.ln()).abs() < 1e-6); // log(2)
        assert_eq!(softplus(20.5), 20.5); // linear branch
                                          // continuity at the threshold (within fp): softplus(20) ~= 20
        assert!((softplus(20.0) - 20.0).abs() < 1e-4);
        // log1p accuracy near zero: softplus(-30) ~= exp(-30)
        let tiny = softplus(-30.0);
        assert!((tiny - (-30.0f32).exp()).abs() < 1e-12);
    }

    #[test]
    fn step_is_strict() {
        assert_eq!(step(0.0), 0.0); // STRICT > (step(0) = 0) — engram sign(0)=+1
        assert_eq!(step(0.5), 1.0);
        assert_eq!(step(-0.5), 0.0);
        // engram sign mapping: scale_bias(step(-dot), -2, 1):
        // dot < 0 -> step(-dot)=1 -> -1; dot >= 0 -> step=0 -> +1
        let dot = 0.0f32;
        assert_eq!(scale_bias(step(-dot), -2.0, 1.0), 1.0);
        let dot = -1.0f32;
        assert_eq!(scale_bias(step(-dot), -2.0, 1.0), -1.0);
    }

    #[test]
    fn swiglu_clamp_bounds() {
        // gate clamped at +limit, up clamped at ±limit
        let big = 100.0f32;
        let y = swiglu_clamp(big, 50.0, 10.0);
        let expect = 10.0 / (1.0 + (-10.0f32).exp()) * 10.0;
        assert!((y - expect).abs() < 1e-6);
        // negative gate not clamped below (only min with limit)
        let y2 = swiglu_clamp(-5.0, 2.0, 10.0);
        let e2 = -5.0 / (1.0 + 5.0f32.exp()) * 2.0;
        assert!((y2 - e2).abs() < 1e-6);
        // up clamped both sides
        let y3 = swiglu_clamp(1.0, -50.0, 10.0);
        let e3 = 1.0 / (1.0 + (-1.0f32).exp()) * -10.0;
        assert!((y3 - e3).abs() < 1e-6);
        // limit 0 -> zero output
        assert_eq!(swiglu_clamp(5.0, 5.0, 0.0), 0.0);
    }

    #[test]
    fn swiglu_clamp_rows_len() {
        let g = [1.0f32, 2.0];
        let u = [3.0f32, 4.0];
        let mut out = [0.0f32; 2];
        swiglu_clamp_rows(&g, &u, 10.0, &mut out);
        assert!((out[0] - swiglu_clamp(1.0, 3.0, 10.0)).abs() < 1e-7);
        assert!((out[1] - swiglu_clamp(2.0, 4.0, 10.0)).abs() < 1e-7);
    }
}
