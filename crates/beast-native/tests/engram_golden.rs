//! Engram hash golden parity vs the Gate-0 capture (100% exact).
//!
//! Ground truth: `artifacts/native/gate0/engram-access.json` — per-layer
//! `{token, pos, rows}` for 2048 tokens x 24 rows x 2 engram modules,
//! captured from the frozen oracle during the Gate-0 diag run. The Rust port
//! (`beast_native::engram::EngramHash`) must reproduce every row id exactly.
//!
//! Model dependency: the ple parameters live in GGUF shard 1; the capture
//! artifact is gitignored (local-only). Both are located like the tokenizer
//! golden test (BEAST_NATIVE_MODEL_DIR / default model dir) and the test
//! SKIPS gracefully when either is absent, so `cargo test --workspace` stays
//! green on machine-less setups. On the dev box both are present and the full
//! 98,304-assertion parity runs.
//!
//! The algorithm was first confirmed with a Python prototype against this
//! exact capture (zero mismatches) before the Rust port — PLAN.md ledger.

use std::path::PathBuf;

use beast_native::engram::EngramHash;
use beast_native::gguf;

fn model_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("BEAST_NATIVE_MODEL_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS")
}

fn shard1(dir: &std::path::Path) -> Option<PathBuf> {
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".gguf") && n.contains("-of-"))
        })
        .collect();
    shards.sort();
    shards.into_iter().next()
}

fn gate0_artifact() -> PathBuf {
    // CARGO_MANIFEST_DIR = <repo>/crates/beast-native
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/native/gate0/engram-access.json")
}

#[test]
fn engram_hash_golden_exact() {
    let dir = model_dir();
    let Some(shard) = shard1(&dir) else {
        eprintln!(
            "SKIP: no model shards under {} (set BEAST_NATIVE_MODEL_DIR)",
            dir.display()
        );
        return;
    };
    let artifact = gate0_artifact();
    if !artifact.exists() {
        eprintln!("SKIP: gate0 capture absent at {}", artifact.display());
        return;
    }

    let meta = gguf::read_meta(&shard).expect("shard-1 GGUF meta");
    let eh = EngramHash::from_meta(&meta).expect("EngramHash from meta");

    // structural sanity (Gate-0 audited values)
    assert_eq!(eh.n_gram, 4, "ngram_size");
    assert_eq!(eh.n_head, 8, "heads_per_ngram");
    assert_eq!(eh.n_cols, 24, "n_cols = (n_gram-1)*n_head");
    assert_eq!(eh.pad, 2, "pad = token_map[pad_id=2]");
    assert_eq!(eh.mult.len(), 2 * 4, "mult = n_modules*n_gram");
    assert_eq!(eh.primes.len(), 2 * 24, "primes = n_modules*n_cols");
    assert_eq!(eh.offs.len(), 2 * 24, "offs = n_modules*n_cols");
    assert_eq!(eh.token_map.len(), 129_280, "token_map vocab size");

    let text = std::fs::read_to_string(&artifact)
        .unwrap_or_else(|e| panic!("read {}: {e}", artifact.display()));
    let fx: serde_json::Value = serde_json::from_str(&text).expect("capture JSON");

    let per_layer = fx["per_layer"].as_array().expect("per_layer");
    assert_eq!(per_layer.len(), 2, "two engram modules");
    assert_eq!(fx["n_tokens"].as_u64(), Some(2048), "capture token count");

    let n_prev = eh.n_gram - 1;
    let mut total_checked = 0usize;
    for (e, layer) in per_layer.iter().enumerate() {
        assert_eq!(
            layer["engram_index"].as_u64().expect("engram_index") as usize,
            e,
            "module order"
        );
        let entries = layer["tokens"].as_array().expect("tokens");
        let n = entries.len();
        assert_eq!(n, 2048, "tokens per layer");

        // replay inputs straight from the capture
        let seq: Vec<i64> = entries
            .iter()
            .map(|t| t["token"].as_i64().expect("token id"))
            .collect();
        let pos: Vec<i64> = entries
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let p = t["pos"].as_i64().expect("pos");
                assert_eq!(p as usize, i, "pos must equal index");
                p
            })
            .collect();

        // prev[i*n_prev + j] = token id at position i - n_prev + j (negative
        // sources are never read by the hash; fill 0)
        let mut prev = vec![0i64; n * n_prev];
        for i in 0..n {
            for j in 0..n_prev {
                let src = i as isize - n_prev as isize + j as isize;
                if src >= 0 {
                    prev[i * n_prev + j] = seq[src as usize];
                }
            }
        }

        let mut out = vec![0i32; n * eh.n_cols];
        eh.hash(e, &seq, &pos, &prev, &mut out);

        for (i, ent) in entries.iter().enumerate() {
            let exp = ent["rows"]
                .as_array()
                .unwrap_or_else(|| panic!("rows at e={e} i={i}"));
            assert_eq!(exp.len(), eh.n_cols, "rows per token");
            for col in 0..eh.n_cols {
                let got = out[i * eh.n_cols + col];
                let want = exp[col].as_i64().expect("row id") as i32;
                assert_eq!(
                    got,
                    want,
                    "row mismatch e={e} (model layer {}) i={i} col={col}",
                    layer["layer"].as_i64().unwrap_or(-1)
                );
                total_checked += 1;
            }
        }
    }
    assert_eq!(total_checked, 2 * 2048 * 24, "all rows checked");
    eprintln!("[PASS] engram hash: {total_checked} row ids exact vs Gate-0 capture");
}
