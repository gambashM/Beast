//! Codepoint → collapsed-category byte for the joyai-llm pass-3 scanner
//! (unicode.cpp:2161-2188 + k_ucat_cpt/k_ucat_map 2127-2145).
//!
//! Collapse rules (verbatim):
//!   - cpt < 128            -> cpt as-is
//!   - non-ASCII whitespace -> 0x0B  (NOTE at unicode.cpp:2179-2181)
//!   - NUMBER               -> 0xD1
//!   - letter, not Lu/Ll    -> 0xD2  (Lt/Lm/Lo)
//!   - PUNCTUATION          -> 0xD3
//!   - ACCENT_MARK          -> 0xD4
//!   - SYMBOL               -> 0xD5
//!   - letter + uppercase   -> 0xD6  (Lu)
//!   - letter + lowercase   -> 0xD7  (Ll)
//!   - otherwise            -> 0xD0
//!
//! DOCUMENTED N1-SCOPE SIMPLIFICATIONS (fixture-verified; extend if parity
//! demands — PLAN.md issues log):
//! 1. P and S are MERGED into 0xD3. Verified behaviorally equivalent for the
//!    joyai pattern set: alt2's prefix exclusion drops both, alt3 accepts
//!    both, alt1 uses a literal ASCII set — no alternative distinguishes
//!    P from S. (ASCII split per k_ucat_map: P = !"#$%&'()*,-./:;?@[\]_{|},
//!    S = $+<=>^`|~ — merged here.)
//! 2. Category predicates: std char properties (is_numeric ≈ \p{N},
//!    is_whitespace ≈ White_Space, is_uppercase/is_lowercase ≈ Uppercase/
//!    Lowercase, is_alphabetic ≈ Alphabetic ⊇ L*) + a HAND-RANGE table for
//!    marks (0xD4) and non-ASCII punct/symbol (0xD3) covering the common
//!    blocks. Exotic scripts/marks fall to 0xD0 (C's generated table would
//!    classify them finer) — divergence possible outside fixture scope.
//! 3. C requires the LETTER flag for D2/D6/D7 (a non-letter uppercase char
//!    would fall to 0xD0); reproduced via the is_alphabetic gate.
//! 4. C's ucat lookup is on the EXACT flag combination; a char carrying
//!    NUMBER plus casing flags would fall to 0xD0 in C but maps to 0xD1 here
//!    (no such char exists in practice).

/// Hand-range table: combining marks (ACCENT_MARK, 0xD4). Common blocks;
/// Indic/SE-Asian partially covered (see header note 2).
fn is_mark(c: char) -> bool {
    let u = c as u32;
    (0x0300..=0x036F).contains(&u) // Combining Diacritical Marks
        || (0x0483..=0x0489).contains(&u)
        || (0x0591..=0x05C7).contains(&u) // Hebrew points (letters 0x5D0+ are alphabetic -> D2 first)
        || (0x0610..=0x061A).contains(&u)
        || (0x064B..=0x065F).contains(&u) // Arabic
        || (0x06D6..=0x06DC).contains(&u)
        || (0x06DF..=0x06E4).contains(&u)
        || (0x06E7..=0x06E8).contains(&u)
        || (0x06EA..=0x06ED).contains(&u)
        || u == 0x0711
        || (0x0730..=0x074A).contains(&u)
        || (0x07A6..=0x07B0).contains(&u)
        || (0x0900..=0x0903).contains(&u)
        || u == 0x093A
        || (0x0941..=0x0948).contains(&u)
        || u == 0x094D
        || (0x0951..=0x0957).contains(&u)
        || (0x0962..=0x0963).contains(&u)
        || (0x0E31..=0x0E31).contains(&u)
        || (0x0E34..=0x0E3A).contains(&u) // Thai
        || (0x0E47..=0x0E4E).contains(&u)
        || (0x0F71..=0x0F84).contains(&u) // Tibetan
        || (0x0F86..=0x0F87).contains(&u)
        || (0x1AB0..=0x1AFF).contains(&u)
        || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20F0).contains(&u)
        || (0xFE20..=0xFE2F).contains(&u)
        || (0x302A..=0x302F).contains(&u)
        || (0x3099..=0x309A).contains(&u) // kana marks
}

/// Hand-range table: non-ASCII punctuation/symbol (0xD3, merged per note 1).
/// ASCII is handled by the literal-set check in pre.rs (k_ucat_map split);
/// this table covers the common non-ASCII blocks.
fn is_punct_symbol_nonascii(c: char) -> bool {
    let u = c as u32;
    (0x00A1..=0x00BF).contains(&u) && u != 0x00AD // Latin-1 punct/symbol (soft hyphen = Cf -> 0xD0)
        || (0x2010..=0x205E).contains(&u) // dashes/quotes/graphics (Zs 0x2000-0x200A caught by whitespace first)
        || (0x2190..=0x2BFF).contains(&u) // arrows/misc symbols/dingbats (approx: includes some Cf/Co -> 0xD3 vs C finer; documented)
        || (0x3001..=0x3003).contains(&u) // CJK punctuation 、。〃 (0x3000 ideographic space = Zs -> whitespace first)
        || (0x3008..=0x3020).contains(&u) // CJK brackets
        || (0xFE10..=0xFE19).contains(&u) // vertical forms
        || (0xFE30..=0xFE52).contains(&u)
        || (0xFE54..=0xFE66).contains(&u)
        || (0xFE68..=0xFE6B).contains(&u)
        || (0xFF01..=0xFF03).contains(&u)
        || (0xFF05..=0xFF0A).contains(&u) // fullwidth punct/symbol (letters/digits caught by std props first)
        || (0xFF0C..=0xFF0F).contains(&u)
        || (0xFF1A..=0xFF1B).contains(&u)
        || (0xFF1F..=0xFF20).contains(&u)
        || (0xFF3B..=0xFF3D).contains(&u)
        || u == 0xFF3F
        || (0xFF5B..=0xFF5D).contains(&u)
        || (0xFF5F..=0xFF65).contains(&u)
}

/// Collapse one codepoint to its category byte (unicode.cpp:2168-2187).
/// Order: whitespace -> numeric -> MARK -> letter -> punct/symbol -> other.
/// MARK precedes letter because C's table assigns Mn/Mc/Me chars the
/// ACCENT_MARK flag regardless of the Unicode Alphabetic property (Rust's
/// is_alphabetic() is true for e.g. U+05B0 HEBREW POINT SHEVA, but C gives
/// it 0xD4, not 0xD2 — measured 2026-12-20).
pub fn collapse(c: char) -> u8 {
    let u = c as u32;
    if u < 128 {
        return u as u8;
    }
    if c.is_whitespace() {
        return 0x0B;
    }
    if c.is_numeric() {
        return 0xD1;
    }
    if is_mark(c) {
        return 0xD4;
    }
    if c.is_alphabetic() {
        if c.is_uppercase() {
            return 0xD6;
        }
        if c.is_lowercase() {
            return 0xD7;
        }
        return 0xD2; // Lt/Lm/Lo
    }
    if is_punct_symbol_nonascii(c) {
        return 0xD3;
    }
    0xD0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_passthrough() {
        assert_eq!(collapse('a'), b'a');
        assert_eq!(collapse(' '), b' ');
        assert_eq!(collapse('\n'), b'\n');
        assert_eq!(collapse('1'), b'1');
        assert_eq!(collapse('!'), b'!');
    }

    #[test]
    fn nonascii_whitespace_to_0b() {
        assert_eq!(collapse('\u{00A0}'), 0x0B); // NBSP
        assert_eq!(collapse('\u{3000}'), 0x0B); // ideographic space
        assert_eq!(collapse('\u{2028}'), 0x0B); // line separator
    }

    #[test]
    fn letters_cases() {
        assert_eq!(collapse('A'), b'A'); // ASCII passthrough
        assert_eq!(collapse('é'), 0xD7); // Ll (latin-1 lowercase)
        assert_eq!(collapse('É'), 0xD6); // Lu
                                         // CJK ideographs: Lo -> 0xD2
        assert_eq!(collapse('\u{4E2D}'), 0xD2); // 中
        assert_eq!(collapse('\u{3042}'), 0xD2); // あ (hiragana)
        assert_eq!(collapse('\u{30A2}'), 0xD2); // ア (katakana)
                                                // Hangul
        assert_eq!(collapse('\u{1100}'), 0xD2);
        // Arabic/Hebrew letters (Lo)
        assert_eq!(collapse('\u{0627}'), 0xD2);
        assert_eq!(collapse('\u{05D0}'), 0xD2);
    }

    #[test]
    fn numbers_and_marks() {
        assert_eq!(collapse('\u{0660}'), 0xD1); // arabic-indic digit zero (Nd)
        assert_eq!(collapse('\u{00BD}'), 0xD1); // ½ = No -> is_numeric -> 0xD1
        assert_eq!(collapse('\u{0301}'), 0xD4); // combining acute
        assert_eq!(collapse('\u{05B0}'), 0xD4); // hebrew point
    }

    #[test]
    fn punct_symbol_merge() {
        assert_eq!(collapse('\u{3001}'), 0xD3); // CJK 、
        assert_eq!(collapse('\u{FF01}'), 0xD3); // fullwidth !
        assert_eq!(collapse('\u{2014}'), 0xD3); // em dash
                                                // ASCII punct/symbol stay literal (pre.rs handles the literal sets)
        assert_eq!(collapse('$'), b'$');
        assert_eq!(collapse('|'), b'|');
    }

    #[test]
    fn fallback_other() {
        // CONTROL/format chars -> 0xD0
        assert_eq!(collapse('\u{00AD}'), 0xD0); // soft hyphen (Cf)
        assert_eq!(collapse('\u{200B}'), 0xD0); // ZWSP (Cf, not whitespace per std? verify)
    }
}
