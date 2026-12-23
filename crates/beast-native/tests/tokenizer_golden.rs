//! Golden tokenizer parity vs the frozen build-m5 llama-server fixture (D9).
//!
//! Fixture: tests/golden/tokenizer-golden.json — captured 2026-12-20 from
//! llama-server @ 9083e4348 (/tokenize + /detokenize, scripts/n1/
//! capture-tokenizer-golden.ps1). Ground truth for the joyai-llm GPT-2 BPE
//! path implemented in beast_native::tokenizer.
//!
//! Model dependency: the vocab/merges live in GGUF shard 1. The test locates
//! the model dir via BEAST_NATIVE_MODEL_DIR (default
//! C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS) and SKIPS gracefully when the
//! shards are absent, so `cargo test --workspace` stays green on model-less
//! machines. On the dev box the shards are present and the full parity runs.
//!
//! Flags: the capture's non-ASCII bodies arrived mangled to '?' (PS 5.1
//! Invoke-RestMethod ASCII-encodes string bodies — verified via tokens[63762]
//! being literal '?' chars), so special_text shows no partitioning and the
//! non-ASCII cases are ground truth for the '?'-mangled text; the test
//! reproduces the mangling (mangle_nonascii). The engine's `-f` parity path
//! (gate0 prompt, pure ASCII) is unaffected by the flag choice.

use std::path::PathBuf;

use beast_native::gguf;
use beast_native::tokenizer::Tokenizer;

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

fn fixture() -> serde_json::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/tokenizer-golden.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read fixture {}: {e}", path.display()));
    serde_json::from_str(&text).expect("fixture JSON")
}

fn ids_of(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .expect("ids array")
        .iter()
        .map(|x| x.as_u64().expect("u32 id") as u32)
        .collect()
}

// Reproduce the text the frozen server ACTUALLY received during the D9
// capture. PS 5.1's Invoke-RestMethod + ConvertTo-Json did not deliver the
// stored inputs verbatim; the observed transformation (verified 2026-12-20
// by decoding the expected ids: 30='<', 94='|', 33='?', 8277='begin', 818=
// 'Ġ<') is: U+FF5C FULLWIDTH VERTICAL LINE arrived as ASCII '|', and every
// other non-ASCII char arrived as '?'. The exact PS/HTTP mechanism is not
// reconstructable from here (candidate: PS 5.1 body encoding + best-fit
// fallback); the transformation itself is fixture-verified. ASCII-only cases
// pass through unchanged. A re-capture with explicit UTF-8 body bytes is
// optional follow-up; the N1 gate prompt (gate0_prompt) is pure ASCII and
// unaffected. PLAN.md issues log.
fn mangle_nonascii(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\u{FF5C}' => '|',
            c if c.is_ascii() => c,
            _ => '?',
        })
        .collect()
}

#[test]
fn tokenizer_golden_parity() {
    let dir = model_dir();
    let Some(shard) = shard1(&dir) else {
        eprintln!(
            "SKIP: no model shards under {} (set BEAST_NATIVE_MODEL_DIR)",
            dir.display()
        );
        return;
    };

    let fx = fixture();
    let meta = gguf::read_meta(&shard).expect("shard-1 GGUF meta");
    let tok = Tokenizer::from_meta(&meta).expect("tokenizer from meta");

    // ---- structural sanity (gate-0 hparams) ----
    assert_eq!(tok.tokens.len(), 129_280, "vocab size");
    assert_eq!(tok.bos, 0, "bos");
    assert_eq!(tok.eos, 1, "eos");
    assert!(
        !tok.add_bos && !tok.add_eos,
        "add_bos/add_eos must be false"
    );
    assert!(tok.is_eog(1), "eos is EOG");

    // ---- special-token census: text + attr behavior ----
    let census = fx["special_tokens"]["value"].as_array().expect("census");
    for s in census {
        let id = s["id"].as_u64().expect("census id") as u32;
        let text = s["text"].as_str().expect("census text");
        let typ = s["type"].as_u64().expect("census type");
        assert_eq!(tok.tokens[id as usize], text, "census text id={id}");
        // special=true renders everything as raw text
        let rendered = tok.decode(&[id], true);
        assert_eq!(rendered, text, "special=true renders id={id}");
        // special=false: UNKNOWN(2)/CONTROL(3) suppress; USER_DEFINED(4)
        // renders (llama-vocab.cpp:4147-4151 attr_special excludes it)
        let suppressed = tok.decode(&[id], false);
        if typ == 2 || typ == 3 {
            assert!(suppressed.is_empty(), "special=false suppresses id={id}");
        } else {
            assert_eq!(
                suppressed, text,
                "special=false renders USER_DEFINED id={id}"
            );
        }
    }

    // ---- tokenize cases (encode_with(false, false) = observed server flags) ----
    let inputs = fx["tokenize_inputs"].as_object().expect("tokenize_inputs");
    let expected = fx["tokenize"].as_object().expect("tokenize");
    assert_eq!(inputs.len(), expected.len(), "case count");
    for (name, exp) in expected {
        let input = inputs[name]
            .as_str()
            .unwrap_or_else(|| panic!("input {name}"));
        let exp_ids = ids_of(exp);
        let got = tok.encode_with(&mangle_nonascii(input), false, false);
        assert_eq!(
            got, exp_ids,
            "tokenize case {name}: input={input:?}\n  got  {got:?}\n  want {exp_ids:?}"
        );
    }

    // ---- detokenize cases (special=true, as observed on /detokenize) ----
    let id_lists = fx["detokenize_ids"].as_array().expect("detokenize_ids");
    let texts = fx["detokenize"].as_object().expect("detokenize");
    for (i, ids) in id_lists.iter().enumerate() {
        let v: Vec<u32> = ids
            .as_array()
            .expect("ids list")
            .iter()
            .map(|x| x.as_u64().expect("u32") as u32)
            .collect();
        let got = tok.decode(&v, true);
        let want = texts[&format!("case{i}")].as_str().expect("case text");
        assert_eq!(got, want, "detokenize case{i}");
    }

    // ---- round-trip: gate0 prompt ids -> text -> ids is stable ----
    let prompt = inputs["gate0_prompt"].as_str().expect("gate0 prompt");
    let ids = tok.encode(prompt);
    assert_eq!(ids.len(), 33, "gate0 prompt token count");
    let text = tok.decode(&ids, true);
    assert_eq!(text, prompt, "round-trip decode");
    let ids2 = tok.encode_with(&text, false, false);
    assert_eq!(ids, ids2, "round-trip re-encode");
}
