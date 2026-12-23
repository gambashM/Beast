//! Engram n-gram hash — exact port of the frozen oracle's `engram_hash`
//! (beast-m5 @ 9083e4348, `src/models/deepseek41.cpp:242-280`).
//!
//! The engram (PLE) layers [1, 14] look up rows in a 768,022,850-row table
//! (Q5_K, 176 B/row, shard 6). Row ids come from a rolling u64 hash over the
//! token's 4-gram (self + 3 previous), per engram module `e`:
//!
//! ```text
//! toks[0] = blocked ? pad : cid(token)
//! toks[s] = blocked ? pad : cid(prev[pos - s])   (s = 1..n_gram; DEAD when pos-s < 0)
//! rolling = toks[0]*mult[0]
//! for o in 1..n_gram:
//!     rolling ^= toks[o]*mult[o]                 (u64 wrap)
//!     for h in 0..n_head:
//!         col = (o-1)*n_head + h
//!         out[col] = (i32)(rolling % primes[col] + offs[col])
//! ```
//!
//! `blocked` latches once any shift is DEAD (sequence start or an unmapped
//! token), padding every longer shift with `pad` (deepseek41.cpp:260-269).
//!
//! VALIDATED: 100% exact vs the Gate-0 capture
//! (`artifacts/native/gate0/engram-access.json`, 2048 tokens x 24 rows x 2
//! layers, zero mismatches) — see tests/engram_golden.rs. The algorithm was
//! first confirmed with a Python prototype before this port (PLAN.md ledger).
//!
//! N1 SCOPE: text-only ubatches — `is_embd` (deepseek41.cpp:261) is always
//! false here (no mixed/embedding tokens in the text parity path).

use crate::gguf::GgufMeta;

/// deepseek41.cpp:16 — sentinel for an unmapped / out-of-range token.
pub const DEAD: i64 = -1;

#[derive(Debug, thiserror::Error)]
pub enum EngramError {
    #[error("engram: {0}")]
    Msg(String),
    #[error(transparent)]
    Gguf(#[from] crate::gguf::GgufError),
}

/// PLE hash parameters, extracted from shard-1 GGUF metadata and validated
/// against the array geometry the oracle assumes (deepseek41.cpp:101-125).
pub struct EngramHash {
    /// ple.ngram_size (4)
    pub n_gram: usize,
    /// ple.heads_per_ngram (8)
    pub n_head: usize,
    /// (n_gram - 1) * n_head = ple_n_heads (24) — rows per token per module
    pub n_cols: usize,
    /// token_map[engram.pad_token_id] (2) — the n-gram pad row base
    pub pad: i64,
    /// ple.layer_multipliers: n_modules * n_gram u64 (8)
    pub mult: Vec<u64>,
    /// ple.head_vocab_sizes: n_modules * n_cols u32 primes (48)
    pub primes: Vec<u32>,
    /// ple.head_offsets: n_modules * n_cols u32 (48)
    pub offs: Vec<u32>,
    /// engram.token_map: vocab id -> engram row base (129280 -> < 99092)
    pub token_map: Vec<i32>,
}

/// cid: map a vocab token id to its engram row base, or DEAD (deepseek41.cpp:253-255).
fn cid(map: &[i32], t: i64) -> i64 {
    if t < 0 || t as usize >= map.len() {
        DEAD
    } else {
        map[t as usize] as i64
    }
}

impl EngramHash {
    /// Build from shard-1 metadata. Keys: deepseek41.ple.{ngram_size,
    /// heads_per_ngram, layer_multipliers, head_offsets, head_vocab_sizes,
    /// layers}, deepseek41.engram.{pad_token_id, token_map}.
    pub fn from_meta(meta: &GgufMeta) -> Result<Self, EngramError> {
        let n_gram = meta.require_i64("deepseek41.ple.ngram_size")? as usize;
        let n_head = meta.require_i64("deepseek41.ple.heads_per_ngram")? as usize;
        let pad_id = meta.require_i64("deepseek41.engram.pad_token_id")? as usize;
        let token_map: Vec<i32> = meta
            .require_i64_arr("deepseek41.engram.token_map")?
            .into_iter()
            .map(|v| v as i32)
            .collect();
        let mult = meta.require_u64_arr("deepseek41.ple.layer_multipliers")?;
        let offs = meta.require_u32_arr("deepseek41.ple.head_offsets")?;
        let primes = meta.require_u32_arr("deepseek41.ple.head_vocab_sizes")?;
        let ple_layers = meta.require_i64_arr("deepseek41.ple.layers")?;
        let n_modules = ple_layers.len();

        // geometry validation (deepseek41.cpp:101-125)
        if n_gram < 2 {
            return Err(EngramError::Msg(format!("ngram_size {n_gram} < 2")));
        }
        let n_cols = (n_gram - 1) * n_head;
        if mult.len() != n_modules * n_gram {
            return Err(EngramError::Msg(format!(
                "layer_multipliers len {} != {n_modules}*{n_gram}",
                mult.len()
            )));
        }
        if offs.len() != n_modules * n_cols || primes.len() != n_modules * n_cols {
            return Err(EngramError::Msg(format!(
                "head_offsets/vocab_sizes len {} / {} != {n_modules}*{n_cols}",
                offs.len(),
                primes.len()
            )));
        }
        if pad_id >= token_map.len() {
            return Err(EngramError::Msg(format!(
                "engram_pad_id {pad_id} >= token_map len {}",
                token_map.len()
            )));
        }

        Ok(Self {
            n_gram,
            n_head,
            n_cols,
            pad: token_map[pad_id] as i64,
            mult,
            primes,
            offs,
            token_map,
        })
    }

    /// Port of `engram_hash` (deepseek41.cpp:242-280) for engram module `e`.
    ///
    /// - `tokens[i]` / `pos[i]`: the ubatch's token ids + positions.
    /// - `prev`: length `n * (n_gram - 1)`; `prev[i*(n_gram-1) + j]` is the
    ///   token id at position `i - (n_gram-1) + j`. Entries with a negative
    ///   source position are never read (the `pos - s < 0` short-circuit), so
    ///   callers may fill them with anything.
    /// - `out`: length `n * n_cols`, written in C's column order.
    pub fn hash(&self, e: usize, tokens: &[i64], pos: &[i64], prev: &[i64], out: &mut [i32]) {
        let n_gram = self.n_gram;
        let n_prev = n_gram - 1;
        let n_head = self.n_head;
        let n_cols = self.n_cols;
        let n = tokens.len();
        assert_eq!(pos.len(), n, "tokens/pos length mismatch");
        assert_eq!(prev.len(), n * n_prev, "prev length mismatch");
        assert_eq!(out.len(), n * n_cols, "out length mismatch");

        let mult = &self.mult[e * n_gram..(e + 1) * n_gram];
        let primes = &self.primes[e * n_cols..(e + 1) * n_cols];
        let offs = &self.offs[e * n_cols..(e + 1) * n_cols];

        let mut toks = vec![0u64; n_gram];
        for i in 0..n {
            // N1 text-only: is_embd is always false (deepseek41.cpp:261)
            let mut c = cid(&self.token_map, tokens[i]);
            let mut blocked = c == DEAD;
            toks[0] = if blocked { self.pad as u64 } else { c as u64 };
            for s in 1..n_gram {
                c = if pos[i] - (s as i64) < 0 {
                    DEAD
                } else {
                    cid(&self.token_map, prev[i * n_prev + (n_prev - s)])
                };
                blocked = blocked || c == DEAD;
                toks[s] = if blocked { self.pad as u64 } else { c as u64 };
            }

            let mut rolling = toks[0].wrapping_mul(mult[0]);
            for o in 1..n_gram {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..n_head {
                    let col = (o - 1) * n_head + h;
                    // C: (int32_t)(rolling % primes[col] + offs[col]) — the sum
                    // is < 768,022,850 (table row count), fits i32.
                    let v = (rolling % primes[col] as u64) + offs[col] as u64;
                    out[i * n_cols + col] = v as i32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cid_boundaries() {
        let map = vec![10i32, 20, 30];
        assert_eq!(cid(&map, 0), 10);
        assert_eq!(cid(&map, 2), 30);
        assert_eq!(cid(&map, 3), DEAD); // >= len
        assert_eq!(cid(&map, -1), DEAD); // negative
    }

    #[test]
    fn hash_pads_when_blocked() {
        // minimal 2-gram, 1 head: n_gram=2, n_cols=1, 1 module
        let eh = EngramHash {
            n_gram: 2,
            n_head: 1,
            n_cols: 1,
            pad: 7,
            mult: vec![1_000_003, 1_000_033],
            primes: vec![101],
            offs: vec![1000],
            token_map: vec![5, 6, 7, 8], // vocab 0..3 -> bases 5..8
        };
        // token 2 at pos 0: s=1 -> pos-1 < 0 -> DEAD -> blocked -> toks[1]=pad
        // toks[0]=cid(2)=7, toks[1]=pad=7
        // rolling = 7*1000003 ^ 7*1000033 ; out = rolling % 101 + 1000
        let prev = vec![0i64; 1];
        let mut out = vec![0i32; 1];
        eh.hash(0, &[2], &[0], &prev, &mut out);
        let t0 = 7u64;
        let t1 = 7u64; // pad
        let rolling = t0.wrapping_mul(1_000_003) ^ t1.wrapping_mul(1_000_033);
        assert_eq!(out[0], ((rolling % 101) + 1000) as i32);
        // and it is in range
        assert!(out[0] >= 1000 && out[0] < 1101);
    }

    #[test]
    fn hash_uses_prev_window() {
        // 2-gram: token at pos 1 reads prev[0] (the token id at pos 0).
        // token_map = [1,2,3,4]: cid(1)=2, cid(3)=4. mult=[3,5], prime=1000, pad=99.
        let eh = EngramHash {
            n_gram: 2,
            n_head: 1,
            n_cols: 1,
            pad: 99,
            mult: vec![3, 5],
            primes: vec![1000],
            offs: vec![0],
            token_map: vec![1, 2, 3, 4],
        };
        // seq [1, 3], prev[0] = token id 1 (pos 0).
        // i=0 (tok 1, pos 0): toks=[cid(1)=2, pad=99] (pos-1<0 -> blocked)
        //   rolling = 2*3 ^ 99*5 = 6 ^ 495 = 489 -> 489 % 1000 = 489
        // i=1 (tok 3, pos 1): toks=[cid(3)=4, cid(prev[0]=1)=2]
        //   rolling = 4*3 ^ 2*5 = 12 ^ 10 = 6 -> 6 % 1000 = 6
        let prev = vec![1i64; 2]; // prev[1] = token id at pos 0 (read by i=1); prev[0] unread
        let mut out = vec![0i32; 2];
        eh.hash(0, &[1, 3], &[0, 1], &prev, &mut out);
        assert_eq!(out, vec![489, 6]);
    }
}
