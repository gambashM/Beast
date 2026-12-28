//! BLAKE3 `TurnTokenCache`: in-memory LRU of incremental prefix hashes
//! over normalized rendered turns. Aligned with N3-3's prefix-keyed SSD
//! KV snapshots: the hash of a turn prefix identifies the exact rendered
//! prefix, so a multi-turn agent loop can skip redundant tokenization /
//! prefill for the longest cached prefix.
//!
//! Keying: `h_0 = blake3("ds41-turn-prefix-v1")`, then
//! `h_i = blake3(h_{i-1} || normalized_turn_i)` where a normalized turn
//! is `role \0 content \0 reasoning \0 tool_calls_json` with message
//! contents passed through `encoding::escape_special` first (so the
//! cache key is computed on the same text the renderer emits).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::encoding::{escape_special, ChatMessage};

pub const CACHE_KEY_VERSION: &str = "ds41-turn-prefix-v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixMatch {
    /// Number of leading turns whose prefix hash is cached.
    pub matched_turns: usize,
    /// Estimated tokens in the matched prefix (word count of the
    /// normalized turn texts).
    pub matched_prefix_tokens: usize,
    /// Hash of the longest cached prefix, if any turn matched.
    pub prefix_hash: Option<[u8; 32]>,
    pub hit: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
    pub capacity: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    hash: [u8; 32],
    turns: usize,
    prefix_tokens: usize,
}

pub struct TurnTokenCache {
    capacity: usize,
    entries: VecDeque<Entry>, // front = most recently used
    hits: u64,
    misses: u64,
}

fn normalized_turn(m: &ChatMessage) -> String {
    let mut s = String::new();
    s.push_str(&m.role);
    s.push('\0');
    s.push_str(&escape_special(&m.content));
    s.push('\0');
    if let Some(rc) = &m.reasoning_content {
        s.push_str(&escape_special(rc));
    }
    s.push('\0');
    let calls: Vec<_> = m
        .tool_calls
        .iter()
        .map(|c| serde_json::json!({"id": c.id, "name": c.name, "arguments": c.arguments}))
        .collect();
    s.push_str(&serde_json::to_string(&calls).unwrap_or_default());
    s.push('\0');
    if let Some(id) = &m.tool_call_id {
        s.push_str(id);
    }
    s.push('\0');
    if let Some(r) = &m.tool_result {
        s.push_str(&escape_special(r));
    }
    s
}

fn turn_tokens(m: &ChatMessage) -> usize {
    m.content.split_whitespace().count()
        + m.reasoning_content
            .as_deref()
            .unwrap_or_default()
            .split_whitespace()
            .count()
        + m.tool_result
            .as_deref()
            .unwrap_or_default()
            .split_whitespace()
            .count()
}

/// Compute the incremental prefix hashes for a conversation.
pub fn prefix_hashes(messages: &[ChatMessage]) -> Vec<([u8; 32], usize)> {
    let mut state = blake3::Hasher::new();
    state.update(CACHE_KEY_VERSION.as_bytes());
    let mut prev = *state.finalize().as_bytes();
    let mut out = Vec::with_capacity(messages.len());
    let mut tokens = 0usize;
    for m in messages {
        tokens += turn_tokens(m);
        let mut h = blake3::Hasher::new();
        h.update(&prev);
        h.update(normalized_turn(m).as_bytes());
        prev = *h.finalize().as_bytes();
        out.push((prev, tokens));
    }
    out
}

impl TurnTokenCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.entries.len(),
            capacity: self.capacity,
        }
    }

    /// Record every turn-boundary prefix of a conversation.
    pub fn record(&mut self, messages: &[ChatMessage]) {
        for (i, (hash, tokens)) in prefix_hashes(messages).into_iter().enumerate() {
            self.insert(hash, i + 1, tokens);
        }
    }

    fn insert(&mut self, hash: [u8; 32], turns: usize, prefix_tokens: usize) {
        if let Some(pos) = self.entries.iter().position(|e| e.hash == hash) {
            let entry = self.entries.remove(pos).unwrap();
            self.entries.push_front(entry);
            return;
        }
        self.entries.push_front(Entry {
            hash,
            turns,
            prefix_tokens,
        });
        while self.entries.len() > self.capacity {
            self.entries.pop_back();
        }
    }

    /// Longest cached token-prefix match for a conversation. A hit is
    /// any non-empty matched prefix; otherwise a miss.
    pub fn lookup(&mut self, messages: &[ChatMessage]) -> PrefixMatch {
        let mut best: Option<PrefixMatch> = None;
        for (i, (hash, tokens)) in prefix_hashes(messages).into_iter().enumerate() {
            if let Some(pos) = self.entries.iter().position(|e| e.hash == hash) {
                let entry = self.entries.remove(pos).unwrap();
                self.entries.push_front(entry);
                best = Some(PrefixMatch {
                    matched_turns: i + 1,
                    matched_prefix_tokens: tokens,
                    prefix_hash: Some(hash),
                    hit: true,
                });
            } else {
                break;
            }
        }
        match best {
            Some(m) => {
                self.hits += 1;
                m
            }
            None => {
                self.misses += 1;
                PrefixMatch {
                    matched_turns: 0,
                    matched_prefix_tokens: 0,
                    prefix_hash: None,
                    hit: false,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::ChatMessage;

    fn convo() -> Vec<ChatMessage> {
        vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("What is 2+2?"),
            ChatMessage::assistant("4."),
            ChatMessage::user("And 3+3?"),
        ]
    }

    #[test]
    fn identical_prefix_hits_on_turn_two() {
        let mut cache = TurnTokenCache::new(16);
        let mut first = convo();
        first.truncate(3);
        cache.record(&first);
        let m = cache.lookup(&convo());
        assert_eq!(m.matched_turns, 3);
        assert!(m.hit);
        assert!(m.matched_prefix_tokens > 0);
        assert!(m.prefix_hash.is_some());
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 0);
    }

    #[test]
    fn diverged_edit_falls_back_to_last_boundary() {
        let mut cache = TurnTokenCache::new(16);
        cache.record(&convo());
        let mut edited = convo();
        edited[2] = ChatMessage::assistant("Four.");
        edited.push(ChatMessage::user("Now 5+5?"));
        let m = cache.lookup(&edited);
        // Turns 0 and 1 still match; turn 2 diverged.
        assert_eq!(m.matched_turns, 2);
        assert!(m.hit);
    }

    #[test]
    fn unknown_prefix_misses() {
        let mut cache = TurnTokenCache::new(16);
        let m = cache.lookup(&[ChatMessage::user("Brand new")]);
        assert!(!m.hit);
        assert_eq!(m.matched_turns, 0);
        assert_eq!(cache.stats().misses, 1);
    }

    #[test]
    fn lru_eviction_bounded() {
        let mut cache = TurnTokenCache::new(2);
        for i in 0..5 {
            cache.record(&[ChatMessage::user(format!("turn {i}"))]);
        }
        assert!(cache.stats().entries <= 2);
        assert!(cache.lookup(&[ChatMessage::user("turn 4")]).hit);
        assert!(!cache.lookup(&[ChatMessage::user("turn 0")]).hit);
    }

    #[test]
    fn prefix_hashes_are_incremental_and_stable() {
        let a = prefix_hashes(&convo());
        let b = prefix_hashes(&convo());
        assert_eq!(a, b);
        let mut shorter = convo();
        shorter.truncate(2);
        assert_eq!(prefix_hashes(&shorter), a[..2].to_vec());
    }
}
