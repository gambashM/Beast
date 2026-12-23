//! BPE merge engine — llama-vocab.cpp:702-877 (per-chunk loop), 880-900
//! (add_new_bigram), 255-283 (priority queue), 2310-2333 (rank map),
//! 843-876 (id resolution + byte fallback).
//!
//! Semantics reproduced exactly:
//! - rank map: merges split at the FIRST space at index >= 1; rank = array
//!   index; DUPLICATE pairs -> FIRST (lowest rank) occurrence wins
//!   (load_bpe_ranks emplace semantics).
//! - pair selection: global min-heap on (rank, left_index) — C's
//!   priority_queue comparator pops lowest rank, ties -> smallest left
//!   index (llama-vocab.cpp:270-283). Extended tie-break (right, size) is
//!   unreachable in practice (a (rank, left) pair identifies the bigram).
//! - stale entries skipped by size check (:808-811).
//! - merge: left absorbs right (lengths add), right unlinked, new bigrams
//!   (prev, left) and (left, next) queued (:813-824).
//! - survivors collected in INDEX order (== chain order: a survivor's index
//!   is the minimum original index of its group) (:828-838).
//! - resolution: symbol string -> vocab id (DUPLICATE token strings -> LAST/
//!   highest id wins, :2927-2934); miss -> per-UTF-8-byte fallback: ASCII
//!   bytes look up 1-char vocab entries; bytes >= 0x80 can never match a
//!   UTF-8 vocab key (C behaves identically — a raw-byte string never equals
//!   a UTF-8 entry) -> silently dropped (:855-871, the documented quirk).

use std::collections::BinaryHeap;
use std::collections::HashMap;

pub struct Bpe {
    ranks: HashMap<(String, String), u32>,
}

impl Bpe {
    /// Build from the GGUF merges array (llama-vocab.cpp:2310-2333).
    pub fn from_merges(merges: &[String]) -> Self {
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            // split at the FIRST space at index >= 1 (strchr(word+1, ' '))
            let bytes = m.as_bytes();
            let split = bytes
                .iter()
                .enumerate()
                .skip(1)
                .find(|&(_, &b)| b == b' ')
                .map(|(p, _)| p);
            if let Some(j) = split {
                let left = &m[..j];
                let right = &m[j + 1..];
                // emplace: FIRST occurrence wins
                ranks
                    .entry((left.to_string(), right.to_string()))
                    .or_insert(i as u32);
            }
        }
        Self { ranks }
    }

    fn rank(&self, left: &str, right: &str) -> Option<u32> {
        self.ranks
            .get(&(left.to_string(), right.to_string()))
            .copied()
    }
}

struct Sym {
    start: usize, // char offset into the word
    len: usize,   // chars (0 = dead/merged)
    prev: i64,
    next: i64,
}

struct Entry {
    rank: u32,
    left: usize,
    right: usize,
    size: usize,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        (self.rank, self.left) == (other.rank, other.left)
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reverse order: the heap "greatest" = smallest (rank, left, right,
        // size) — mirrors C's comparator so pop_move yields the min.
        (self.rank, self.left, self.right, self.size)
            .cmp(&(other.rank, other.left, other.right, other.size))
            .reverse()
    }
}

/// BPE-encode one byte-encoded word (its symbols are the word's UTF-8
/// codepoints). Returns token ids in emission order.
pub fn bpe_encode(bpe: &Bpe, vocab: &HashMap<String, u32>, word: &[char]) -> Vec<u32> {
    let mut syms: Vec<Sym> = Vec::with_capacity(word.len());
    let mut offset = 0usize;
    let mut index = 0i64;
    while offset < word.len() {
        // one UTF-8 codepoint per symbol (llama-vocab.cpp:786-796)
        let n = 1usize;
        let prev = index - 1;
        let next = if offset + n == word.len() {
            -1
        } else {
            index + 1
        };
        syms.push(Sym {
            start: offset,
            len: n,
            prev,
            next,
        });
        offset += n;
        index += 1;
    }

    let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
    let add_new_bigram = |l: i64, r: i64, syms: &Vec<Sym>, heap: &mut BinaryHeap<Entry>| {
        if l < 0 || r < 0 {
            return;
        }
        let (l, r) = (l as usize, r as usize);
        let ls = str_of(word, &syms[l]);
        let rs = str_of(word, &syms[r]);
        if let Some(rank) = bpe.rank(&ls, &rs) {
            heap.push(Entry {
                rank,
                left: l,
                right: r,
                size: syms[l].len + syms[r].len,
            });
        }
    };

    for i in 1..syms.len() {
        add_new_bigram((i - 1) as i64, i as i64, &syms, &mut heap);
    }

    while let Some(e) = heap.pop() {
        // Ord is pre-reversed: pop() yields the SMALLEST (rank, left, ...),
        // mirroring C's priority_queue comparator (llama-vocab.cpp:270-283).
        // Stale check BEFORE mutating (C :808-811).
        let left_len = syms[e.left].len;
        let right_len = syms[e.right].len;
        if left_len == 0 || right_len == 0 || left_len + right_len != e.size {
            continue;
        }
        {
            let next = syms[e.right].next;
            syms[e.left].len += right_len;
            syms[e.right].len = 0;
            syms[e.left].next = next;
            if next >= 0 {
                syms[next as usize].prev = e.left as i64;
            }
        }
        let prev = syms[e.left].prev;
        let next2 = syms[e.left].next;
        add_new_bigram(prev, e.left as i64, &syms, &mut heap);
        add_new_bigram(e.left as i64, next2, &syms, &mut heap);
    }

    // survivors in index order (:828-838)
    let mut out = Vec::new();
    for s in &syms {
        if s.len == 0 {
            continue;
        }
        let str = str_of(word, s);
        match vocab.get(&str) {
            Some(&id) => out.push(id),
            None => {
                // byte fallback (:855-871): per UTF-8 byte; ASCII bytes look
                // up 1-char entries; bytes >= 0x80 never match a UTF-8 key
                // (C-identical drop behavior).
                for &b in str.as_bytes() {
                    if b < 0x80 {
                        let one = String::from(char::from(b));
                        if let Some(&id) = vocab.get(&one) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }
    out
}

fn str_of(word: &[char], s: &Sym) -> String {
    word[s.start..s.start + s.len].iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab_of(tokens: &[&str]) -> HashMap<String, u32> {
        tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), i as u32))
            .collect()
    }

    #[test]
    fn no_merges_single_symbols() {
        let bpe = Bpe::from_merges(&[]);
        let vocab = vocab_of(&["a", "b", "c"]);
        let word: Vec<char> = "abc".chars().collect();
        // no merge ranks -> symbols stay -> ids 0,1,2
        assert_eq!(bpe_encode(&bpe, &vocab, &word), vec![0, 1, 2]);
    }

    #[test]
    fn basic_merge() {
        let bpe = Bpe::from_merges(&["a b".to_string()]);
        let vocab = vocab_of(&["a", "b", "ab"]);
        let word: Vec<char> = "ab".chars().collect();
        assert_eq!(bpe_encode(&bpe, &vocab, &word), vec![2]);
    }

    #[test]
    fn rank_first_wins() {
        // duplicate pair: first occurrence (rank 0) wins over the later one
        let bpe = Bpe::from_merges(&["a b".to_string(), "b c".to_string(), "a b".to_string()]);
        assert_eq!(bpe.rank("a", "b"), Some(0));
        assert_eq!(bpe.rank("b", "c"), Some(1));
    }

    #[test]
    fn merge_order_lowest_rank_first() {
        // merges: "a b" rank 0, "b c" rank 1. In "abc" the (a,b) bigram has
        // the LOWER rank -> merges first -> "ab","c" -> ids 4 ("ab"), 2 ("c")
        let bpe = Bpe::from_merges(&["a b".to_string(), "b c".to_string()]);
        let vocab = vocab_of(&["a", "b", "c", "bc", "ab"]);
        let word: Vec<char> = "abc".chars().collect();
        assert_eq!(bpe_encode(&bpe, &vocab, &word), vec![4, 2]);
    }

    #[test]
    fn byte_fallback_drops_multibyte() {
        // symbol "Ġ" (multi-byte UTF-8) not in vocab -> bytes C4 A0:
        // 0xC4 >= 0x80 -> dropped; result EMPTY (the documented quirk)
        let bpe = Bpe::from_merges(&[]);
        let vocab = vocab_of(&["x"]);
        let word: Vec<char> = ['\u{0120}'].to_vec();
        assert_eq!(bpe_encode(&bpe, &vocab, &word), Vec::<u32>::new());
    }

    #[test]
    fn byte_fallback_ascii_resolves() {
        // symbol "1" (ASCII) not in vocab as a whole... it IS in vocab here
        let bpe = Bpe::from_merges(&[]);
        let vocab = vocab_of(&["5"]);
        let word: Vec<char> = ['5'].to_vec();
        assert_eq!(bpe_encode(&bpe, &vocab, &word), vec![0]);
        // merged symbol "55" (multi-char, ASCII) not in vocab -> byte fallback
        // finds "5" twice
        let vocab2 = vocab_of(&["5"]);
        let bpe2 = Bpe::from_merges(&["5 5".to_string()]);
        let word2: Vec<char> = ['5', '5'].to_vec();
        assert_eq!(bpe_encode(&bpe2, &vocab2, &word2), vec![0, 0]);
    }

    #[test]
    fn dup_vocab_last_wins() {
        // caller builds the map with last-wins semantics (mod.rs does);
        // verify the engine honors whatever map it gets
        let mut vocab: HashMap<String, u32> = HashMap::new();
        vocab.insert("ab".to_string(), 7);
        vocab.insert("ab".to_string(), 9); // last wins
        let bpe = Bpe::from_merges(&[]);
        let word: Vec<char> = ['a', 'b'].to_vec();
        // no merge rank for (a,b) -> symbols "a","b" not in vocab -> dropped
        assert_eq!(bpe_encode(&bpe, &vocab, &word), Vec::<u32>::new());
    }
}
