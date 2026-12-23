//! Native Windows exception classification for run envelopes.
//!
//! The runner records the ORIGINAL signed exit code from the OS (e.g.
//! -1073741571). This module adds a human-readable classification
//! (hex code + NTSTATUS-style name) WITHOUT replacing the signed value.
//! Only well-established codes are named; anything else is explicitly
//! UNKNOWN — a classification is never a root-cause claim (Phase D
//! 0xC00000FD owner guidance: do not attribute without evidence).

use serde_json::{json, Value};

/// Classify a native exit code. Returns None for non-negative (normal)
/// exit codes. `rc` is the signed code as reported by the OS.
pub fn classify_native_exit(rc: i32) -> Option<Value> {
    if rc >= 0 {
        return None;
    }
    let code = rc as u32; // two's-complement reinterpretation
    let name = match code {
        0xC0000005 => "STATUS_ACCESS_VIOLATION",
        0xC0000017 => "STATUS_NO_MEMORY",
        0xC000001D => "STATUS_ILLEGAL_INSTRUCTION",
        0xC0000025 => "STATUS_NONCONTINUABLE_EXCEPTION",
        0xC0000094 => "STATUS_INT_DIVIDE_BY_ZERO",
        0xC00000FD => "STATUS_STACK_OVERFLOW",
        0xC0000409 => "STATUS_STACK_BUFFER_OVERRUN",
        0x80000003 => "STATUS_BREAKPOINT",
        0x40010004 => "DBG_PRINTEXCEPTION_C",
        0xE06D7363 => "CPP_EXCEPTION_MSVC",
        _ => "UNKNOWN_NTSTATUS",
    };
    Some(json!({
        "signed": rc,
        "code_hex": format!("0x{code:08X}"),
        "name": name,
        "note": "classification only; not a root-cause determination",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_overflow_classification() {
        // Phase D attempt 2: signed -1073741571 == 0xC00000FD
        let v = classify_native_exit(-1073741571).unwrap();
        assert_eq!(v["signed"], -1073741571);
        assert_eq!(v["code_hex"], "0xC00000FD");
        assert_eq!(v["name"], "STATUS_STACK_OVERFLOW");
    }

    #[test]
    fn access_violation_classification() {
        let v = classify_native_exit(-1073741819).unwrap(); // 0xC0000005
        assert_eq!(v["code_hex"], "0xC0000005");
        assert_eq!(v["name"], "STATUS_ACCESS_VIOLATION");
    }

    #[test]
    fn unknown_code_is_explicit() {
        let v = classify_native_exit(-999).unwrap();
        assert_eq!(v["name"], "UNKNOWN_NTSTATUS");
        assert_eq!(v["code_hex"], "0xFFFFFC19");
    }

    #[test]
    fn normal_exit_not_classified() {
        assert!(classify_native_exit(0).is_none());
        assert!(classify_native_exit(1).is_none());
        assert!(classify_native_exit(4).is_none());
    }
}
