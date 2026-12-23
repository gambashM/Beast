//! Tokenizer facade — joyai-llm GPT-2 BPE for DeepSeek-V4.1-Flash-1214.
//!
//! Load order + semantics mirror llama-vocab.cpp impl::load (beast-m5 @
//! 9083e4348): tokens -> to_id (last-wins) -> scores/token_type -> attrs ->
//! text auto-detect (EOT/EOM/FIM/EOG + "unused" heuristic, CONTROL overrides)
//! -> special cache (CONTROL|USER_DEFINED|UNKNOWN, longest-text-first) ->
//! BPE ranks (first-wins).
//!
//! Encode path: st_partition (literal special matches, llama-vocab.cpp:3718-
//! 3834) -> per-fragment joyai 3-pass pre-tokenize -> GPT-2 byte-encode ->
//! BPE (bpe.rs). add_bos/add_eos = false for this model (nothing prepended/
//! appended even with add_special=true, :669-685, 3960-3989).
//!
//! Decode path: :4278-4397 + :4145-4272 (clean_spaces=false, no space prefix
//! for joyai; UNK_BYTE quirk reproduced at :3861-3880).
//!
//! DOCUMENTED DIVERGENCES (fixture-verified; PLAN.md issues log):
//! 1. C iterates `token_to_id` (unordered_map) for first-wins detection —
//!    iteration order is unspecified there; we use ascending id (deterministic;
//!    our vocab has exactly one match per detected text, so the choice is
//!    unobservable).
//! 2. Special-cache sort ties (equal text length): C's std::sort is unstable;
//!    we tie-break by ascending id (deterministic).
//! 3. o200k-harmony "<|end|>" EOG removal (:3415+) not implemented (no
//!    o200k tokens in this vocab; would be a no-op here).

pub mod bpe;
pub mod bytes;
pub mod cats;
pub mod pre;

use std::collections::{HashMap, HashSet};

use crate::gguf::GgufMeta;

// llama.h:104-113 attribute bits (u16: RSTRIP = 1<<8 exceeds u8)
pub const ATTR_UNDEFINED: u16 = 0;
pub const ATTR_UNKNOWN: u16 = 1 << 0;
pub const ATTR_UNUSED: u16 = 1 << 1;
pub const ATTR_NORMAL: u16 = 1 << 2;
pub const ATTR_CONTROL: u16 = 1 << 3;
pub const ATTR_USER_DEFINED: u16 = 1 << 4;
pub const ATTR_BYTE: u16 = 1 << 5;
pub const ATTR_LSTRIP: u16 = 1 << 7;
pub const ATTR_RSTRIP: u16 = 1 << 8;

// llama.h:94-100 GGUF token_type values (TT_UNDEFINED=0 falls to the `_` arm)
const TT_NORMAL: i64 = 1;
const TT_UNKNOWN: i64 = 2;
const TT_CONTROL: i64 = 3;
const TT_USER_DEFINED: i64 = 4;
const TT_UNUSED: i64 = 5;
const TT_BYTE: i64 = 6;

// EOT text list (llama-vocab.cpp:3137-3149)
const EOT_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>",
    "<end_of_utterance>",
];
// EOM text list (:3161-3163)
const EOM_TEXTS: &[&str] = &["<|eom_id|>"];
// FIM text lists (:3176-3184 pre, :3198-3206 suf, :3220-3228 mid,
// :3242-3246 pad, :3260-3264 rep, :3278-3279 sep)
const FIM_PRE: &[&str] = &[
    "<|fim_prefix|>",
    "<fim-prefix>",
    "<fim_prefix>",
    "<\u{FF5C}fim\u{2581}begin\u{FF5C}>",
    "<PRE>",
    "\u{2581}<PRE>",
    "<|code_prefix|>",
    "<|prefix|>",
    "<|plamo:fim_prefix|>",
];
const FIM_SUF: &[&str] = &[
    "<|fim_suffix|>",
    "<fim-suffix>",
    "<fim_suffix>",
    "<\u{FF5C}fim\u{2581}hole\u{FF5C}>",
    "<SUF>",
    "\u{2581}<SUF>",
    "<|code_suffix|>",
    "<|suffix|>",
    "<|plamo:fim_suffix|>",
];
const FIM_MID: &[&str] = &[
    "<|fim_middle|>",
    "<fim-middle>",
    "<fim_middle>",
    "<\u{FF5C}fim\u{2581}end\u{FF5C}>",
    "<MID>",
    "\u{2581}<MID>",
    "<|code_middle|>",
    "<|middle|>",
    "<|plamo:fim_middle|>",
];
const FIM_PAD: &[&str] = &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"];
const FIM_REP: &[&str] = &[
    "<|fim_repo|>",
    "<|repo_name|>",
    "<fim-repo>",
    "<REPO>",
    "<reponame>",
];
const FIM_SEP: &[&str] = &["<|file_sep|>", "<|plamo:file_separator|>"];
// EOG text-match list (:3337-3361)
const EOG_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<\u{FF5C}end\u{2581}of\u{2581}sentence\u{FF5C}>",
    "[e~[",
    "<|ifm|im_end|>",
];

#[derive(Debug, thiserror::Error)]
pub enum TokError {
    #[error("tokenizer: {0}")]
    Msg(String),
}

enum Fragment {
    Raw { off: usize, len: usize },
    Special(u32),
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    to_id: HashMap<String, u32>,
    bpe: bpe::Bpe,
    attrs: Vec<u16>,
    special_cache: Vec<u32>, // longest text first (ties: id asc)
    pub bos: u32,
    pub eos: u32,
    pub padding: u32,
    pub add_bos: bool,
    pub add_eos: bool,
    eog_ids: HashSet<u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

impl Tokenizer {
    /// Build from shard-1 GGUF metadata (keys per llama-arch.cpp:488-525).
    pub fn from_meta(meta: &GgufMeta) -> Result<Self, TokError> {
        let model = meta
            .require_str("tokenizer.ggml.model")
            .map_err(|e| TokError::Msg(e.to_string()))?;
        if model != "gpt2" {
            return Err(TokError::Msg(format!("model {model} != gpt2")));
        }
        let pre = meta.opt_str("tokenizer.ggml.pre").unwrap_or_default();
        if pre != "joyai-llm" {
            return Err(TokError::Msg(format!("pre {pre:?} != joyai-llm")));
        }
        let mut tokens = meta
            .require_str_arr("tokenizer.ggml.tokens")
            .map_err(|e| TokError::Msg(e.to_string()))?;
        // empty token strings renamed [EMPTY_i] (:2929-2932)
        for (i, t) in tokens.iter_mut().enumerate() {
            if t.is_empty() {
                *t = format!("[EMPTY_{i}]");
            }
        }
        let n = tokens.len();
        let mut to_id: HashMap<String, u32> = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            to_id.insert(t.clone(), i as u32); // last-wins (:2927-2934)
        }
        let token_types: Vec<i64> = meta
            .get("tokenizer.ggml.token_type")
            .map(|v| {
                v.as_arr()
                    .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
                    .unwrap_or_default()
            })
            .unwrap_or_default();
        if !token_types.is_empty() && token_types.len() < n {
            return Err(TokError::Msg("token_type shorter than vocab".into()));
        }
        let mut attrs = vec![ATTR_NORMAL; n];
        if !token_types.is_empty() {
            for (i, a) in attrs.iter_mut().enumerate() {
                *a = match token_types[i] {
                    TT_UNKNOWN => ATTR_UNKNOWN,
                    TT_UNUSED => ATTR_UNUSED,
                    TT_NORMAL => ATTR_NORMAL,
                    TT_CONTROL => ATTR_CONTROL,
                    TT_USER_DEFINED => ATTR_USER_DEFINED,
                    TT_BYTE => ATTR_BYTE,
                    _ => ATTR_UNDEFINED, // TT_UNDEFINED + default (:2956-2957)
                };
            }
        }

        // ---- text auto-detect (ascending-id order; divergence note 1) ----
        let mut eot_id: Option<u32> = None;
        let mut eom_id: Option<u32> = None;
        let mut fim_pad: Option<u32> = None;
        let mut fim_rep: Option<u32> = None;
        let mut fim_sep: Option<u32> = None;
        let mut eog: HashSet<u32> = HashSet::new();
        for id in 0..n as u32 {
            let text = tokens[id as usize].as_str();
            if eot_id.is_none() && EOT_TEXTS.contains(&text) {
                eot_id = Some(id);
                attrs[id as usize] |= ATTR_CONTROL; // :3151-3155
            }
            if eom_id.is_none() && EOM_TEXTS.contains(&text) {
                eom_id = Some(id);
                attrs[id as usize] |= ATTR_CONTROL;
            }
            if fim_pad.is_none() && FIM_PAD.contains(&text) {
                fim_pad = Some(id);
                attrs[id as usize] |= ATTR_CONTROL;
            }
            if fim_rep.is_none() && FIM_REP.contains(&text) {
                fim_rep = Some(id);
                attrs[id as usize] |= ATTR_CONTROL;
            }
            if fim_sep.is_none() && FIM_SEP.contains(&text) {
                fim_sep = Some(id);
                attrs[id as usize] |= ATTR_CONTROL;
            }
            // FIM pre/suf/mid are detected but only pad/rep/sep feed EOG;
            // detect them for attr override fidelity (:3187-3191 etc.)
            if FIM_PRE.contains(&text) || FIM_SUF.contains(&text) || FIM_MID.contains(&text) {
                attrs[id as usize] |= ATTR_CONTROL;
            }
            // "unused" heuristic (:3296-3312)
            if attrs[id as usize] & ATTR_CONTROL != 0 && text.contains("unused") {
                attrs[id as usize] |= ATTR_UNUSED;
            }
            // EOG text matches (:3336-3368): ALL matches join EOG + CONTROL
            if EOG_TEXTS.contains(&text) {
                eog.insert(id);
                attrs[id as usize] |= ATTR_CONTROL;
            }
            // gpt-oss hack (:3384-3389)
            if text == "<|channel|>"
                || text == "<|message|>"
                || text == "<|start|>"
                || text == "<|constrain|>"
            {
                attrs[id as usize] = ATTR_USER_DEFINED;
            }
        }
        // EOG sanity (:3321-3331, 3397-3410)
        for id in [fim_pad, fim_rep, fim_sep, eot_id, eom_id]
            .into_iter()
            .flatten()
        {
            eog.insert(id);
        }
        let eos = meta.opt_u32("tokenizer.ggml.eos_token_id").unwrap_or(11);
        if eos != u32::MAX {
            eog.insert(eos);
        }
        // (eot/eom already inserted above when detected)

        // ---- special cache (:3488-3503): CONTROL|USER_DEFINED|UNKNOWN,
        // longest text first, ties by id ascending (divergence note 2) ----
        let mut special_cache: Vec<u32> = (0..n as u32)
            .filter(|&id| {
                attrs[id as usize] & (ATTR_CONTROL | ATTR_USER_DEFINED | ATTR_UNKNOWN) != 0
            })
            .collect();
        special_cache.sort_by(|&a, &b| {
            tokens[b as usize]
                .len()
                .cmp(&tokens[a as usize].len())
                .then(a.cmp(&b))
        });

        let merges = meta
            .require_str_arr("tokenizer.ggml.merges")
            .map_err(|e| TokError::Msg(e.to_string()))?;
        let bpe = bpe::Bpe::from_merges(&merges);

        let byte_to_char = bytes::build_byte_to_char();
        let char_to_byte = bytes::build_char_to_byte(&byte_to_char);

        Ok(Self {
            tokens,
            to_id,
            bpe,
            attrs,
            special_cache,
            bos: meta.opt_u32("tokenizer.ggml.bos_token_id").unwrap_or(11),
            eos,
            padding: meta.opt_u32("tokenizer.ggml.padding_token_id").unwrap_or(0),
            add_bos: meta
                .opt_bool("tokenizer.ggml.add_bos_token")
                .unwrap_or(false),
            add_eos: meta
                .opt_bool("tokenizer.ggml.add_eos_token")
                .unwrap_or(false),
            eog_ids: eog,
            byte_to_char,
            char_to_byte,
        })
    }

    /// `--ignore-eos` parity: is this id EOG (would receive -inf logit bias,
    /// common/common.cpp:1826-1839)?
    pub fn is_eog(&self, id: u32) -> bool {
        self.eog_ids.contains(&id)
    }

    pub fn eog_count(&self) -> usize {
        self.eog_ids.len()
    }

    // ---------------------------------------------------------------- encode

    /// Encode with explicit flags. Fixture note (D9, verified 2026-12-20):
    /// the capture's non-ASCII request bodies arrived at the frozen server
    /// mangled to '?' (PS 5.1 Invoke-RestMethod ASCII-encodes string bodies),
    /// so the special_text case contains NO literal special-token text and
    /// shows no partitioning — parse_special was never exercised by the
    /// fixture. The engine's `-f` prompt path (common/arg.cpp:1402) defaults
    /// parse_special=true; unobservable for the gate0 prompt (ASCII, no
    /// special text). PLAN.md issues log.
    pub fn encode_with(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        if bytes.is_empty() {
            return out; // :3891-3894 (no fragments -> no output)
        }
        if add_special && self.add_bos {
            // (:3960-3962; add_bos false for this model -> nothing prepended)
            out.push(self.bos);
        }
        let mut fragments = vec![Fragment::Raw {
            off: 0,
            len: bytes.len(),
        }];
        if parse_special {
            self.st_partition(bytes, &mut fragments);
        }
        for frag in &fragments {
            match frag {
                Fragment::Special(id) => out.push(*id),
                Fragment::Raw { off, len } => {
                    let frag_text = String::from_utf8_lossy(&bytes[*off..*off + *len]).into_owned();
                    out.extend(self.encode_raw(&frag_text));
                }
            }
        }
        if add_special && self.add_eos {
            out.push(self.eos);
        }
        out
    }

    /// Convenience: the fixture-capture semantics (add_special=false,
    /// parse_special=false — see encode_with doc).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with(text, false, false)
    }

    /// Per-fragment BPE path: pre-tokenize -> byte-encode -> BPE.
    fn encode_raw(&self, text: &str) -> Vec<u32> {
        let cpts: Vec<char> = text.chars().collect();
        if cpts.is_empty() {
            return Vec::new();
        }
        let chunks = pre::pre_tokenize(&cpts);
        let mut out = Vec::new();
        for &(s, l) in &chunks {
            let word = pre::byte_encode(&cpts[s..s + l], &self.byte_to_char);
            out.extend(bpe::bpe_encode(&self.bpe, &self.to_id, &word));
        }
        out
    }

    /// Literal special-token partition (llama-vocab.cpp:3718-3834).
    /// LSTRIP/RSTRIP are not set for joyai (:3561-3594) — no trimming.
    /// For each special (cache order = longest-text-first), each Raw fragment
    /// is split around ALL its occurrences (C's inner right-side loop), and
    /// later specials see the split pieces (C's emplace_after + it++ walks
    /// inserted fragments).
    fn st_partition(&self, bytes: &[u8], fragments: &mut Vec<Fragment>) {
        for &special_id in &self.special_cache {
            let text = self.tokens[special_id as usize].as_bytes();
            if text.is_empty() {
                continue; // empty tokens are renamed [EMPTY_i] at load; defensive
            }
            let mut next: Vec<Fragment> = Vec::with_capacity(fragments.len() + 2);
            for frag in fragments.drain(..) {
                match frag {
                    Fragment::Special(id) => next.push(Fragment::Special(id)),
                    Fragment::Raw { off, len } => {
                        let mut cur_off = off;
                        let mut cur_len = len;
                        loop {
                            let rel = bytes[cur_off..cur_off + cur_len]
                                .windows(text.len())
                                .position(|w| w == text);
                            let Some(rel) = rel else {
                                if cur_len > 0 {
                                    next.push(Fragment::Raw {
                                        off: cur_off,
                                        len: cur_len,
                                    });
                                }
                                break;
                            };
                            let right_off = cur_off + rel + text.len();
                            let right_len = cur_off + cur_len - right_off;
                            if rel > 0 {
                                next.push(Fragment::Raw {
                                    off: cur_off,
                                    len: rel,
                                });
                            }
                            next.push(Fragment::Special(special_id));
                            cur_off = right_off;
                            cur_len = right_len;
                            // continue on the right side (C :3814-3816)
                        }
                    }
                }
            }
            *fragments = next;
        }
    }

    // ---------------------------------------------------------------- decode

    /// Detokenize (llama-vocab.cpp:4278-4397). `special`: render CONTROL/
    /// UNKNOWN/USER_DEFINED tokens as their raw text (true) vs suppress
    /// (:4147-4151). clean_spaces=false + no space prefix for joyai.
    pub fn decode(&self, ids: &[u32], special: bool) -> String {
        let mut start = 0;
        // remove_special && add_bos && ids[0]==bos -> drop first (:4297-4303)
        if !ids.is_empty() && self.add_bos && ids[0] == self.bos {
            start = 1;
        }
        let mut out_bytes: Vec<u8> = Vec::new();
        for &id in &ids[start..] {
            if (id as usize) >= self.tokens.len() {
                continue; // :4181 renders 0 chars
            }
            let attr = self.attrs[id as usize];
            let text = &self.tokens[id as usize];
            if !special && attr & (ATTR_UNKNOWN | ATTR_CONTROL) != 0 {
                continue; // :4147-4151
            }
            if attr & (ATTR_USER_DEFINED | ATTR_UNKNOWN | ATTR_CONTROL) != 0 {
                // :4206-4208 raw text (special==true path or USER_DEFINED)
                out_bytes.extend_from_slice(text.as_bytes());
            } else if attr & ATTR_BYTE != 0 {
                // :4222-4225 raw byte (GPT-2 vocabs have none)
                if let Some(b) = text.as_bytes().first() {
                    out_bytes.push(*b);
                }
            } else {
                // NORMAL -> llama_decode_text (:4209-4220, 3861-3880)
                self.decode_text_into(text, &mut out_bytes);
            }
        }
        String::from_utf8_lossy(&out_bytes).into_owned()
    }

    /// llama_decode_text (:3861-3880) including the UNK_BYTE quirk: an
    /// unmapped codepoint appends "[UNK_BYTE_0x<hex>" + the WHOLE token text
    /// + "]" (the :3875 `text` quirk), then continues with the next codepoint.
    fn decode_text_into(&self, text: &str, out: &mut Vec<u8>) {
        for cpt in text.chars() {
            match self.char_to_byte.get(&cpt) {
                Some(&b) => out.push(b),
                None => {
                    let mut s = String::from("[UNK_BYTE_0x");
                    for &hb in cpt.encode_utf8(&mut [0u8; 4]).as_bytes() {
                        s.push_str(&format!("{:02x}", hb));
                    }
                    s.push_str(text);
                    s.push(']');
                    out.extend_from_slice(s.as_bytes());
                }
            }
        }
    }
}

// Fixture-driven parity tests live in tests/tokenizer_golden.rs (hermetic;
// golden captured from the frozen build-m5 llama-server /tokenize +
// /detokenize — scripts/n1/capture-tokenizer-golden.ps1, D9).
