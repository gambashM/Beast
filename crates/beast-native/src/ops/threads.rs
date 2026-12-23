//! Row-parallel helper (safe-Rust threading for N1 scalar matmuls — owner
//! authorization 2026-12-20 adjustment 2).
//!
//! Determinism contract: work is split into CONTIGUOUS row ranges; each row's
//! reduction order is identical to the serial implementation (rows are
//! independent), so results are bit-identical to single-threaded execution
//! for any thread count. `std::thread::scope` only — no unsafe, no threads
//! leaking past the scope.

/// Run `f(row_start, row_end)` over row ranges covering `0..n_rows`,
/// split across up to `n_threads` scopes-joined threads.
///
/// `chunk` = rows per unit of work (caller decides granularity; e.g. 1 row
/// for GEMV, or a tile for GEMM). Ranges are assigned round-robin by chunk
/// so each thread gets a contiguous span (cache-friendlier and still
/// deterministic: per-row math is unchanged).
pub fn parallel_rows<F>(n_rows: usize, n_threads: usize, f: &F)
where
    F: Fn(usize, usize) + Sync,
{
    if n_rows == 0 {
        return;
    }
    let n_threads = n_threads.min(n_rows).max(1);
    if n_threads == 1 {
        f(0, n_rows);
        return;
    }
    std::thread::scope(|s| {
        let per = n_rows.div_ceil(n_threads);
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * per;
            if start >= n_rows {
                break;
            }
            let end = (start + per).min(n_rows);
            handles.push(s.spawn(move || f(start, end)));
        }
        for h in handles {
            h.join().expect("ops thread panicked");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    #[test]
    fn covers_all_rows_exactly_once() {
        let n = 1000;
        let seen = Mutex::new(vec![0u32; n]);
        parallel_rows(n, 8, &|a, b| {
            let mut s = seen.lock().unwrap();
            for i in a..b {
                s[i] += 1;
            }
        });
        assert!(seen.lock().unwrap().iter().all(|&c| c == 1));
    }

    #[test]
    fn serial_equivalence() {
        // per-row function applied via parallel_rows must equal serial map
        let n = 997; // prime: exercises uneven splits
        let serial: Vec<u64> = (0..n)
            .map(|i| (i as u64 * 2654435761) % 1_000_003)
            .collect();
        let par = Mutex::new(vec![0u64; n]);
        parallel_rows(n, 7, &|a, b| {
            let mut p = par.lock().unwrap();
            for i in a..b {
                p[i] = (i as u64 * 2654435761) % 1_000_003;
            }
        });
        assert_eq!(*par.lock().unwrap(), serial);
    }

    #[test]
    fn zero_rows_and_one_thread() {
        let c = AtomicUsize::new(0);
        parallel_rows(0, 4, &|_, _| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(c.load(Ordering::Relaxed), 0);
        parallel_rows(3, 1, &|a, b| {
            assert_eq!((a, b), (0, 3));
        });
    }
}
