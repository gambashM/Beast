//! Top-k / sort helpers.
//!
//! DIVERGENCE (documented, port-notes §5.1): ggml's top_k/argsort order is
//! UNSPECIFIED (ggml-cpu/ops.cpp:8874-8916 even swaps the first two entries
//! "to emphasize that the order is not important"; argsort is unstable).
//! beast-native uses a deterministic order: values DESCENDING, ties by INDEX
//! ASCENDING. Exact-tie divergence from the oracle is measure-zero for F32
//! activations; if greedy ever diverges, compare the top-2 margin at the
//! divergence point first (methodology: "a top-2 tie of 0.016 nats is not a
//! bug").
//!
//! The comp-row gather additionally needs ASCENDING id order to mirror the
//! oracle's gather determinism trick (deepseek41.cpp:837-844 sorts top-k ids
//! ASC before gathering) — `sort_ids_asc`.

/// Indices of the top-k values (values descending, ties by index ascending).
pub fn top_k_indices(scores: &[f32], k: usize) -> Vec<u32> {
    let k = k.min(scores.len());
    let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
    idx.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx
}

/// Alias documenting the tie-break contract (same function).
pub fn top_k_indices_desc_tie_index(scores: &[f32], k: usize) -> Vec<u32> {
    top_k_indices(scores, k)
}

/// Sort i32 ids ascending (oracle gather-path determinism, deepseek41.cpp:837-844).
pub fn sort_ids_asc(ids: &mut [i32]) {
    ids.sort_unstable();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_basic_and_ties() {
        let s = [1.0f32, 3.0, 2.0, 3.0, 0.5];
        let k = top_k_indices(&s, 3);
        // values desc: 3.0 (idx1, idx3 — tie -> index asc), 2.0, 1.0
        assert_eq!(k, vec![1, 3, 2]);
        let k1 = top_k_indices(&s, 1);
        assert_eq!(k1, vec![1]);
        // k > len clamps
        assert_eq!(top_k_indices(&s, 99).len(), 5);
    }

    #[test]
    fn top_k_negative_and_zero() {
        let s = [-1.0f32, -3.0, -2.0];
        assert_eq!(top_k_indices(&s, 2), vec![0, 2]); // -1 > -2 > -3
        let s2 = [0.0f32, 0.0, 0.0];
        assert_eq!(top_k_indices(&s2, 3), vec![0, 1, 2]); // all-tie -> index asc
    }

    #[test]
    fn sort_ids_asc_basic() {
        let mut ids = [5i32, -1, 3, 0, 3];
        sort_ids_asc(&mut ids);
        assert_eq!(ids, [-1, 0, 3, 3, 5]);
    }

    #[test]
    fn total_cmp_nan_ordering() {
        // NaN handling is deterministic (total_cmp: NaN > all) — the engine
        // must never feed NaN here (parity gate checks NaN separately), but
        // the sort itself must not panic or loop.
        let s = [f32::NAN, 1.0, f32::NAN];
        let k = top_k_indices(&s, 3);
        assert_eq!(k.len(), 3);
    }
}
