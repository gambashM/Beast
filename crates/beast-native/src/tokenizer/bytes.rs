//! GPT-2 byte-level encoder tables — unicode.cpp:155-174 (byte→char map)
//! and 2050-2056 (inverse).
//!
//! Map rule: identity for 0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF; the 69 unmapped
//! bytes (0x00-0x20, 0x7F-0xA0, 0xAD) map to U+0100..U+017F in ascending
//! byte order (0x20 → U+0120 'Ġ', 0x0A → U+010A, 0x00 → U+0100, ...).

/// Build the 256-entry byte→char map (unicode.cpp:155-174).
pub fn build_byte_to_char() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0u16..256 {
        let mapped = if (0x21..=0x7E).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b)
        {
            b as u32
        } else {
            let c = 256 + n;
            n += 1;
            c
        };
        map[b as usize] = char::from_u32(mapped).expect("mapped value in U+0000..U+017F");
    }
    map
}

/// Inverse map image: char → byte (unicode_cpt_to_byte, unicode.cpp:2050-2056).
/// Returns None for codepoints outside the image (the UNK_BYTE path).
pub fn build_char_to_byte(map: &[char; 256]) -> std::collections::HashMap<char, u8> {
    let mut inv = std::collections::HashMap::new();
    for (b, &c) in map.iter().enumerate() {
        inv.entry(c).or_insert(b as u8);
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_map_known_values() {
        let map = build_byte_to_char();
        assert_eq!(map[0x20], '\u{0120}'); // space -> Ġ
        assert_eq!(map[0x0A], '\u{010A}'); // newline
        assert_eq!(map[0x00], '\u{0100}');
        assert_eq!(map[0x21], '!'); // identity start
        assert_eq!(map[0x7E], '~'); // identity end
        assert_eq!(map[0xA1], '\u{00A1}'); // identity (¡)
                                           // unmapped bytes ascending: 0x00-0x20 (33), 0x7F-0xA0 (34), then 0xAD.
                                           // 0xAD is the 68th unmapped (index 67) -> 256+67 = 323 = U+0143
        assert_eq!(map[0xAD], '\u{0143}');
        assert_eq!(map[0xFF], '\u{00FF}');
        // bijection over the image
        let mut seen = std::collections::HashSet::new();
        for &c in map.iter() {
            assert!(seen.insert(c), "duplicate {}", c);
        }
        assert_eq!(seen.len(), 256);
    }

    #[test]
    fn inverse_roundtrip() {
        let map = build_byte_to_char();
        let inv = build_char_to_byte(&map);
        for b in 0u16..256 {
            assert_eq!(inv.get(&map[b as usize]), Some(&(b as u8)));
        }
        // outside image -> None
        assert!(!inv.contains_key(&'\u{0180}'));
    }
}
