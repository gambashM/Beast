//! joyai-llm 3-pass pre-tokenizer (llama-vocab.cpp:339-348 + unicode.cpp).
//!
//! Pipeline (unicode.cpp:2102-2311): codepoints -> segments -> pass 1 (digits,
//! custom splitter unicode.cpp:1179-1221) -> pass 2 (CJK, custom splitter
//! unicode.cpp:1305-1349) -> pass 3 (main pattern, std::regex ECMAScript on
//! MSVC over the COLLAPSED byte representation, unicode.cpp:2161-2188 +
//! 2222-2266; match/gap chunking unicode_regex_split_stl 894-929) -> chunks
//! -> GPT-2 byte-encode per byte (unicode.cpp:210-222).
//!
//! Pass-3 scanner: hand-written leftmost-first simulation of the ECMAScript
//! alternation (the `regex` crate lacks lookahead; std::regex ECMAScript
//! semantics for these six specific alternatives are reproduced exactly,
//! including alt5's backtracking-to-W-1 behavior).

#[cfg(test)]
use super::bytes::build_byte_to_char;
use super::cats::collapse;

/// ASCII literal set of alt1 (llama-vocab.cpp:346 pattern 1: the char class
/// before [A-Za-z]+): !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
fn alt1_punct_set(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'"'
            | b'#'
            | b'$'
            | b'%'
            | b'&'
            | b'\''
            | b'('
            | b')'
            | b'*'
            | b'+'
            | b','
            | b'-'
            | b'.'
            | b'/'
            | b':'
            | b';'
            | b'<'
            | b'='
            | b'>'
            | b'?'
            | b'@'
            | b'['
            | b'\\'
            | b']'
            | b'^'
            | b'_'
            | b'`'
            | b'{'
            | b'|'
            | b'}'
            | b'~'
    )
}

fn is_alpha_ascii(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

/// \p{L} collapsed class: D2 (Lx) + D6 (Lu) + D7 (Ll) + A-Za-z
/// (k_ucat_map: L = UCAT_LU+UCAT_LL+UCAT_LX -> bytes D6 D7 D2 + A-Z a-z)
fn l_class(b: u8) -> bool {
    matches!(b, 0xD2 | 0xD6 | 0xD7) || b.is_ascii_alphabetic()
}

/// \p{M} collapsed class: D4 only (k_ucat_map: ACCENT_MARK -> "" sub-128)
fn m_class(b: u8) -> bool {
    b == 0xD4
}

/// \p{P} collapsed class: D3 + k_ucat_map PUNCTUATION ASCII set
/// "!-#%-*,-/:-;?-@\[-\]_\{\}" (unicode.cpp:2142)
fn p_class(b: u8) -> bool {
    b == 0xD3
        || matches!(
            b,
            b'!' | b'"'
                | b'#'
                | b'%'
                | b'&'
                | b'\''
                | b'('
                | b')'
                | b'*'
                | b','
                | b'-'
                | b'.'
                | b'/'
                | b':'
                | b';'
                | b'?'
                | b'@'
                | b'['
                | b'\\'
                | b']'
                | b'_'
                | b'{'
                | b'|'
                | b'}'
        )
}

/// \p{S} collapsed class: D5 + k_ucat_map SYMBOL ASCII set "$+<=>^`|~"
/// (unicode.cpp:2144)
fn s_class(b: u8) -> bool {
    b == 0xD5
        || matches!(
            b,
            b'$' | b'+' | b'<' | b'=' | b'>' | b'^' | b'`' | b'|' | b'~'
        )
}

/// \s class (C++ ECMAScript): [\t\n\v\f\r ] = 0x09-0x0D, 0x20. The 0x0B
/// non-ASCII-whitespace fallback IS \v -> included (unicode.cpp:2178-2181).
fn s_ws(b: u8) -> bool {
    (0x09..=0x0D).contains(&b) || b == 0x20
}

/// alt2 prefix exclusion: [^\r\n\p{L}\p{P}\p{S}] — NOT \r, NOT \n, NOT L,
/// NOT P, NOT S. (D4 marks are NOT excluded; digits are NOT excluded.)
fn alt2_prefix_ok(b: u8) -> bool {
    b != b'\r' && b != b'\n' && !l_class(b) && !p_class(b) && !s_class(b)
}

/// Try to match the six-variant alternation at position `i` (leftmost-first,
/// ECMAScript semantics per alternative). Returns Some(end) on match.
fn match_at(c: &[u8], i: usize) -> Option<usize> {
    let n = c.len();
    // alt1: [literal punct set][A-Za-z]+
    if i < n && alt1_punct_set(c[i]) {
        let mut j = i + 1;
        while j < n && is_alpha_ascii(c[j]) {
            j += 1;
        }
        if j > i + 1 {
            return Some(j);
        }
    }
    // alt2: [^\r\nLPS]?[LM]+
    {
        let mut start = i;
        // greedy optional prefix: try WITH prefix first (ECMAScript `?` greedy)
        if i < n && alt2_prefix_ok(c[i]) {
            start = i + 1;
        }
        let mut j = start;
        while j < n && (l_class(c[j]) || m_class(c[j])) {
            j += 1;
        }
        if j > start {
            return Some(j);
        }
        // backtrack: no prefix
        if start != i {
            let mut j = i;
            while j < n && (l_class(c[j]) || m_class(c[j])) {
                j += 1;
            }
            if j > i {
                return Some(j);
            }
        }
    }
    // alt3: ' ?[PS]+[\r\n]*
    {
        for with_space in [true, false] {
            let mut j = i;
            if with_space {
                if j < n && c[j] == b' ' {
                    j += 1;
                } else {
                    continue; // ' ?' cannot match without a space when trying with-space
                }
            }
            let mut k = j;
            while k < n && (p_class(c[k]) || s_class(c[k])) {
                k += 1;
            }
            if k > j {
                // [\r\n]* greedy
                while k < n && (c[k] == b'\r' || c[k] == b'\n') {
                    k += 1;
                }
                return Some(k);
            }
            if !with_space {
                break; // second attempt (no space) failed -> alt3 fails
            }
        }
    }
    // alt4: \s*[\r\n]+  — greedy \s* then backtrack for [\r\n]+
    {
        let mut w = i;
        while w < n && s_ws(c[w]) {
            w += 1;
        }
        // k = whitespace consumed, from max down to 0; need c[i+k] in {\r,\n}
        for k in (0..=(w - i)).rev() {
            let p = i + k;
            if p < n && (c[p] == b'\r' || c[p] == b'\n') {
                let mut m = p;
                while m < n && (c[m] == b'\r' || c[m] == b'\n') {
                    m += 1;
                }
                return Some(m);
            }
        }
    }
    // alt5: \s+(?!\S) — max run W; at end-of-input: full run; before \S: W-1
    // (backtrack); W==1 before \S: fail.
    {
        let mut w = i;
        while w < n && s_ws(c[w]) {
            w += 1;
        }
        if w > i {
            let run = w - i;
            if w == n {
                return Some(w); // end of input: (?!\S) succeeds at end
            }
            // c[w] is \S (run is maximal): need k <= run-1 with next char ws
            if run >= 2 {
                return Some(i + run - 1);
            }
            // run == 1: only k=1 possible, next is \S -> alt5 fails
        }
    }
    // alt6: \s+
    {
        let mut w = i;
        while w < n && s_ws(c[w]) {
            w += 1;
        }
        if w > i {
            return Some(w);
        }
    }
    None
}

/// Pass-3 chunking for one segment (unicode_regex_split_stl 894-929):
/// matches (leftmost-first) + gaps between/around them; no match at all ->
/// the whole segment is one chunk (trailing-gap case).
fn pass3_segment(c: &[u8], seg: (usize, usize)) -> Vec<(usize, usize)> {
    let (start, len) = seg;
    let mut matches: Vec<(usize, usize)> = Vec::new();
    let mut i = start;
    let end = start + len;
    while i < end {
        match match_at(&c[i..end], 0).map(|e| (i, i + e)) {
            Some(m) => {
                matches.push(m);
                i = m.1;
            }
            None => i += 1,
        }
    }
    // chunk list per unicode_regex_split_stl
    let mut chunks = Vec::new();
    let mut cursor = start;
    for (s, e) in matches {
        if s > cursor {
            chunks.push((cursor, s - cursor));
        }
        chunks.push((s, e - s));
        cursor = e;
    }
    if cursor < end {
        chunks.push((cursor, end - cursor));
    }
    chunks
}

/// The three joyai passes (llama-vocab.cpp:344-346). Returns chunks as
/// (start, len) ranges into the input codepoint array.
pub fn pre_tokenize(cpts: &[char]) -> Vec<(usize, usize)> {
    if cpts.is_empty() {
        return Vec::new();
    }
    // pass 1: \p{N}{1,3} (unicode.cpp:1179-1221)
    let mut segments = vec![(0usize, cpts.len())];
    {
        let mut out = Vec::new();
        for &(s, l) in &segments {
            let e = s + l;
            let mut prev = s;
            let mut pos = s;
            while pos < e {
                if !cpts[pos].is_numeric() {
                    pos += 1;
                    continue;
                }
                if pos > prev {
                    out.push((prev, pos - prev));
                }
                prev = pos;
                let mut run = pos;
                while run < e && cpts[run].is_numeric() {
                    run += 1;
                }
                while pos < run {
                    pos = (pos + 3).min(run);
                    out.push((prev, pos - prev));
                    prev = pos;
                }
            }
            if e > prev {
                out.push((prev, e - prev));
            }
        }
        segments = out;
    }
    // pass 2: CJK runs (unicode.cpp:1305-1349)
    {
        let is_cjk = |u: u32| {
            (0x4E00..=0x9FA5).contains(&u)
                || (0x3040..=0x309F).contains(&u)
                || (0x30A0..=0x30FF).contains(&u)
        };
        let mut out = Vec::new();
        for &(s, l) in &segments {
            let e = s + l;
            let mut prev = s;
            let mut pos = s;
            while pos < e {
                if !is_cjk(cpts[pos] as u32) {
                    pos += 1;
                    continue;
                }
                if pos > prev {
                    out.push((prev, pos - prev));
                }
                prev = pos;
                while pos < e && is_cjk(cpts[pos] as u32) {
                    pos += 1;
                }
                out.push((prev, pos - prev));
                prev = pos;
            }
            if e > prev {
                out.push((prev, e - prev));
            }
        }
        segments = out;
    }
    // pass 3: collapsed-text scanner
    let mut out = Vec::new();
    for &(s, l) in &segments {
        let collapsed: Vec<u8> = cpts[s..s + l].iter().map(|&c| collapse(c)).collect();
        for &(cs, cl) in &pass3_segment(&collapsed, (0, l)) {
            out.push((s + cs, cl));
        }
    }
    out
}

/// Byte-encode a chunk's codepoints (GPT-2 map): each UTF-8 byte -> mapped
/// char (unicode.cpp:210-222). Returns the mapped char sequence (the BPE
/// word's symbols are its UTF-8 codepoints).
pub fn byte_encode(cpts: &[char], map: &[char; 256]) -> Vec<char> {
    let mut out = Vec::new();
    for &c in cpts {
        for &b in c.encode_utf8(&mut [0u8; 4]).as_bytes() {
            out.push(map[b as usize]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_split_3_from_left() {
        // "12345678" -> "123","456","78" (unicode.cpp:1212-1215)
        let cpts: Vec<char> = "12345678".chars().collect();
        let chunks = pre_tokenize(&cpts);
        let words: Vec<String> = chunks
            .iter()
            .map(|&(s, l)| cpts[s..s + l].iter().collect())
            .collect();
        assert_eq!(words, vec!["123", "456", "78"]);
    }

    #[test]
    fn digits_with_prefix() {
        // "ab123cd" -> "ab", "123", "cd"
        let cpts: Vec<char> = "ab123cd".chars().collect();
        let chunks = pre_tokenize(&cpts);
        let words: Vec<String> = chunks
            .iter()
            .map(|&(s, l)| cpts[s..s + l].iter().collect())
            .collect();
        assert_eq!(words, vec!["ab", "123", "cd"]);
    }

    #[test]
    fn cjk_runs_isolated() {
        // "a中文b" -> "a", "中文", "b"
        let cpts: Vec<char> = "a中文b".chars().collect();
        let chunks = pre_tokenize(&cpts);
        let words: Vec<String> = chunks
            .iter()
            .map(|&(s, l)| cpts[s..s + l].iter().collect())
            .collect();
        assert_eq!(words, vec!["a", "中文", "b"]);
    }

    #[test]
    fn pass3_punct_letters() {
        // "foo-bar" -> pass1/2 no-op; pass3: "foo" (alt2), then "-bar"?
        // alt1 at '-': '-' in punct set + "bar" letters -> "-bar" one chunk.
        let cpts: Vec<char> = "foo-bar".chars().collect();
        let chunks = pre_tokenize(&cpts);
        let words: Vec<String> = chunks
            .iter()
            .map(|&(s, l)| cpts[s..s + l].iter().collect())
            .collect();
        assert_eq!(words, vec!["foo", "-bar"]);
    }

    #[test]
    fn pass3_no_match_whole_segment() {
        // "42" (digits pass makes it one segment "42"; pass3: no alternative
        // matches digits -> whole segment = ONE chunk, not per-digit gaps)
        let cpts: Vec<char> = "42".chars().collect();
        let chunks = pre_tokenize(&cpts);
        let words: Vec<String> = chunks
            .iter()
            .map(|&(s, l)| cpts[s..s + l].iter().collect())
            .collect();
        assert_eq!(words, vec!["42"]);
    }

    #[test]
    fn pass3_space_run_before_word() {
        // "a  b": at the first space alt5 backtracks to 1 char (next-next is
        // \S); at the second space alt2's optional prefix eats it and [LM]+
        // takes "b" -> chunks "a", " ", " b" (fixture whitespace case confirms:
        // " b"/"\tc" style prefix+letter chunks)
        let cpts: Vec<char> = "a  b".chars().collect();
        let chunks = pre_tokenize(&cpts);
        let words: Vec<String> = chunks
            .iter()
            .map(|&(s, l)| cpts[s..s + l].iter().collect())
            .collect();
        assert_eq!(words, vec!["a", " ", " b"]);
    }

    #[test]
    fn pass3_newline_run() {
        // "\n\nx": alt4 matches "\n\n" (one chunk), then "x"
        let cpts: Vec<char> = "\n\nx".chars().collect();
        let chunks = pre_tokenize(&cpts);
        let words: Vec<String> = chunks
            .iter()
            .map(|&(s, l)| cpts[s..s + l].iter().collect())
            .collect();
        assert_eq!(words, vec!["\n\n", "x"]);
    }

    #[test]
    fn byte_encode_space() {
        let map = build_byte_to_char();
        let out = byte_encode(&[' '], &map);
        assert_eq!(out, vec!['\u{0120}']);
    }
}
