//! `--bisect` diffing against a `BMTBIS1\0` ground-truth dump produced by
//! `crates/beast-native/src/bin/parity.rs` (`replay2_bisect`).
//!
//! File format: magic `BMTBIS1\0` + version u32 + section-count u32, then
//! a section table (name_len u32, name, offset u64, len u64, crc32 u32,
//! l2_norm f32, first16 f32 bit patterns), then payloads in table order.
//! `top20` entries are `(id u32, score f32)` LE pairs; `argmax` is a
//! single u32. All other sections are raw f32 LE (u32 sections such as
//! `hca_topk32`/`hca_cand` are reinterpreted as u32 on read).
//!
//! The checkpoints are compared in execution order so the *first*
//! diverging op is unambiguous: `l33_attn` (wo_b) → `l33_router_sel`
//! (exact top-6 ids + weights) → `l33_ffn` (moe+shared, pre-hc_post) →
//! `l34_out`..`l39_out` (post-FFN hc_post residual) → `final_cur` →
//! `final_last` (post-output_norm) → `output.weight` top-20 / argmax.

use crate::error::MetalError;
use crate::parity::parity;
use crate::stage2::BisectTrace;
use crate::transport::crc32;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"BMTBIS1\0";
pub const VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub offset: u64,
    pub len: u64,
    pub crc: u32,
    pub payload: Vec<u8>,
}

#[derive(Debug)]
pub struct BisectDump {
    pub version: u32,
    pub sections: Vec<Section>,
}

fn take_u32(bytes: &[u8], off: &mut usize) -> Result<u32, MetalError> {
    let b = bytes
        .get(*off..*off + 4)
        .ok_or_else(|| MetalError::invalid("bisect dump: truncated section table"))?;
    *off += 4;
    Ok(u32::from_le_bytes(b.try_into().unwrap()))
}

fn take_u64(bytes: &[u8], off: &mut usize) -> Result<u64, MetalError> {
    let b = bytes
        .get(*off..*off + 8)
        .ok_or_else(|| MetalError::invalid("bisect dump: truncated section table"))?;
    *off += 8;
    Ok(u64::from_le_bytes(b.try_into().unwrap()))
}

impl BisectDump {
    pub fn load(path: &Path) -> Result<Self, MetalError> {
        let bytes = std::fs::read(path).map_err(|e| {
            MetalError::invalid(format!("bisect dump read {}: {e}", path.display()))
        })?;
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, MetalError> {
        if bytes.get(..8) != Some(&MAGIC[..]) {
            return Err(MetalError::invalid("bisect dump: bad magic (want BMTBIS1)"));
        }
        let mut off = 8usize;
        let version = take_u32(bytes, &mut off)?;
        if version != VERSION {
            return Err(MetalError::invalid(format!(
                "bisect dump: unsupported version {version} (want {VERSION})"
            )));
        }
        let count = take_u32(bytes, &mut off)? as usize;
        let mut meta: Vec<(String, u64, u64, u32)> = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = take_u32(bytes, &mut off)? as usize;
            let name_b = bytes
                .get(off..off + name_len)
                .ok_or_else(|| MetalError::invalid("bisect dump: truncated section name"))?;
            let name = String::from_utf8(name_b.to_vec())
                .map_err(|_| MetalError::invalid("bisect dump: non-UTF8 section name"))?;
            off += name_len;
            let offset = take_u64(bytes, &mut off)?;
            let len = take_u64(bytes, &mut off)?;
            let crc = take_u32(bytes, &mut off)?;
            // l2_norm (f32) + first16 (16 x f32 bit patterns) are advisory
            // only; skip them.
            if off + 4 + 16 * 4 > bytes.len() {
                return Err(MetalError::invalid("bisect dump: truncated table entry"));
            }
            off += 4 + 16 * 4;
            meta.push((name, offset, len, crc));
        }
        let mut sections = Vec::with_capacity(meta.len());
        for (name, offset, len, crc) in meta {
            let (start, end) = (offset as usize, offset as usize + len as usize);
            if end > bytes.len() {
                return Err(MetalError::invalid(format!(
                    "bisect dump: section {name} range {start}..{end} beyond EOF {}",
                    bytes.len()
                )));
            }
            let payload = bytes[start..end].to_vec();
            if crc32(&payload) != crc {
                return Err(MetalError::invalid(format!(
                    "bisect dump: CRC mismatch in section {name}"
                )));
            }
            sections.push(Section {
                name,
                offset,
                len,
                crc,
                payload,
            });
        }
        Ok(Self { version, sections })
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.sections
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.payload.as_slice())
    }

    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, MetalError> {
        let b = self
            .get(name)
            .ok_or_else(|| MetalError::invalid(format!("bisect dump: missing section {name}")))?;
        if !b.len().is_multiple_of(4) {
            return Err(MetalError::invalid(format!(
                "bisect dump: section {name} len {} not a multiple of 4",
                b.len()
            )));
        }
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub fn get_u32(&self, name: &str) -> Result<Vec<u32>, MetalError> {
        let b = self
            .get(name)
            .ok_or_else(|| MetalError::invalid(format!("bisect dump: missing section {name}")))?;
        if !b.len().is_multiple_of(4) {
            return Err(MetalError::invalid(format!(
                "bisect dump: section {name} len {} not a multiple of 4",
                b.len()
            )));
        }
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    pub fn get_u32_scalar(&self, name: &str) -> Result<u32, MetalError> {
        let v = self.get_u32(name)?;
        v.first()
            .copied()
            .ok_or_else(|| MetalError::invalid(format!("bisect dump: section {name} is empty")))
    }
}

/// One comparison row. `pass` uses the Task-1 gate for vector sections
/// (cosine >= 0.9999); router ids and argmax are exact-match gates.
#[derive(Debug)]
pub struct Comparison {
    pub name: String,
    pub status: String,
    pub pass: bool,
    pub detail: String,
}

impl Comparison {
    fn vec(name: &str, actual: Option<&[f32]>, expected: &[f32]) -> Self {
        let Some(a) = actual else {
            return Self {
                name: name.into(),
                status: "MISSING".into(),
                pass: false,
                detail: format!("expected len {}", expected.len()),
            };
        };
        if a.len() != expected.len() {
            return Self {
                name: name.into(),
                status: "LEN-MISMATCH".into(),
                pass: false,
                detail: format!("actual len {} != expected len {}", a.len(), expected.len()),
            };
        }
        let p = parity(a, expected);
        Self {
            name: name.into(),
            status: if p.cosine >= 0.9999 { "OK" } else { "DIVERGE" }.into(),
            pass: p.cosine >= 0.9999,
            detail: format!(
                "cosine={:.9} max_abs={:.3e} max_rel={:.3e}",
                p.cosine, p.max_abs, p.max_rel
            ),
        }
    }

    fn exact(name: &str, ok: bool, detail: String) -> Self {
        Self {
            name: name.into(),
            status: if ok { "OK" } else { "DIVERGE" }.into(),
            pass: ok,
            detail,
        }
    }
}

/// Compare a GPU `BisectTrace` + full logits against the dump, in
/// execution order. `full_logits` is the GPU output.weight result.
pub fn diff(
    trace: &BisectTrace,
    full_logits: &[f32],
    selected_token: u32,
    dump: &BisectDump,
    n_expert_used: usize,
) -> Result<Vec<Comparison>, MetalError> {
    let mut out = Vec::new();
    // l33 attention (wo_b output).
    out.push(Comparison::vec(
        "l33_attn",
        trace.l33_attn.as_deref(),
        &dump.get_f32("l33_attn")?,
    ));
    // Router: first `n_expert_used` entries are expert ids (as f32),
    // the rest are weights — in slot order (engine.rs trace dump).
    let sel_expected = dump.get_f32("l33_router_sel")?;
    let sel_actual = trace.l33_router_sel.as_deref();
    let (ids_ok, ids_detail, w_ok, w_detail) = match sel_actual {
        Some(a) if a.len() == sel_expected.len() && a.len() >= 2 * n_expert_used => {
            let ids_ok = a[..n_expert_used]
                .iter()
                .zip(&sel_expected[..n_expert_used])
                .all(|(&x, &y)| x == y && x.fract() == 0.0);
            let ids_detail = format!(
                "ids actual={:?} expected={:?}",
                &a[..n_expert_used],
                &sel_expected[..n_expert_used]
            );
            let p = parity(&a[n_expert_used..], &sel_expected[n_expert_used..]);
            (
                ids_ok,
                ids_detail,
                p.cosine >= 0.9999,
                format!("weights cosine={:.9} max_abs={:.3e}", p.cosine, p.max_abs),
            )
        }
        _ => (
            false,
            format!(
                "len actual={} expected={}",
                sel_actual.map_or(0, <[f32]>::len),
                sel_expected.len()
            ),
            false,
            "weights unavailable".into(),
        ),
    };
    out.push(Comparison::exact("l33_router_sel_ids", ids_ok, ids_detail));
    out.push(Comparison::exact("l33_router_sel_weights", w_ok, w_detail));
    // l33 FFN (moe + shared, pre-hc_post).
    out.push(Comparison::vec(
        "l33_ffn",
        trace.l33_ffn.as_deref(),
        &dump.get_f32("l33_ffn")?,
    ));
    // L34..L39 post-FFN hc_post residual. The dump has no `l33_out`:
    // L33 is covered by `l33_attn`/`l33_ffn` above (its `inp_out`
    // residual is not recorded), so only 34..=39 are looked up here.
    for il in 34..=39usize {
        let actual = trace.layer_outs.iter().find(|(l, _)| *l == il);
        match actual {
            Some((_, v)) => out.push(Comparison::vec(
                &format!("l{il}_out"),
                Some(v.as_slice()),
                &dump.get_f32(&format!("l{il}_out"))?,
            )),
            None => out.push(Comparison::exact(
                &format!("l{il}_out"),
                false,
                "GPU trace did not capture this layer".into(),
            )),
        }
    }
    out.push(Comparison::vec(
        "final_cur",
        Some(&trace.final_cur),
        &dump.get_f32("final_cur")?,
    ));
    out.push(Comparison::vec(
        "final_last",
        Some(&trace.final_last),
        &dump.get_f32("final_last")?,
    ));
    // output.weight: argmax + top-20 (id, score) pairs.
    let expected_argmax = dump.get_u32_scalar("argmax")?;
    out.push(Comparison::exact(
        "argmax",
        selected_token == expected_argmax,
        format!("actual={selected_token} expected={expected_argmax}"),
    ));
    let top20_b = dump
        .get("top20")
        .ok_or_else(|| MetalError::invalid("bisect dump: missing section top20"))?;
    let mut expected_top20: Vec<(u32, f32)> = Vec::new();
    for chunk in top20_b.as_chunks::<8>().0 {
        expected_top20.push((
            u32::from_le_bytes(chunk[..4].try_into().unwrap()),
            f32::from_le_bytes(chunk[4..].try_into().unwrap()),
        ));
    }
    let mut scored: Vec<(f32, u32)> = full_logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, i as u32))
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let actual_top20: Vec<(u32, f32)> = scored.iter().take(20).map(|&(v, id)| (id, v)).collect();
    let pos_match = actual_top20
        .iter()
        .zip(&expected_top20)
        .filter(|(a, e)| a.0 == e.0)
        .count();
    let max_score_diff = actual_top20
        .iter()
        .filter_map(|(id, v)| {
            expected_top20
                .iter()
                .find(|(e, _)| e == id)
                .map(|(_, s)| (v - s).abs())
        })
        .fold(0.0f32, f32::max);
    out.push(Comparison::exact(
        "top20",
        pos_match == expected_top20.len() && max_score_diff <= 1e-2,
        format!(
            "positional id matches {pos_match}/{} max shared-score diff {:.3e}",
            expected_top20.len(),
            max_score_diff
        ),
    ));
    Ok(out)
}

pub fn print_table(rows: &[Comparison]) {
    println!("bisect diff (first DIVERGE is the first diverging op):");
    for r in rows {
        println!("  {:24} {:10} {}", r.name, r.status, r.detail);
    }
    let first_bad = rows.iter().find(|r| !r.pass);
    match first_bad {
        Some(r) => println!("bisect: FIRST DIVERGENCE: {} ({})", r.name, r.detail),
        None => {
            println!("bisect: all checkpoints within gate (cosine >= 0.9999, ids/argmax exact)")
        }
    }
}

pub fn all_pass(rows: &[Comparison]) -> bool {
    rows.iter().all(|r| r.pass)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_dump() -> Vec<u8> {
        let f32le = |xs: &[f32]| -> Vec<u8> {
            let mut b = Vec::new();
            for &x in xs {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let u32le = |xs: &[u32]| -> Vec<u8> {
            let mut b = Vec::new();
            for &x in xs {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let mut sections: Vec<(String, Vec<u8>)> = vec![
            ("hidden".into(), f32le(&[1.0, 2.0])),
            ("hca_topk32".into(), u32le(&[7, 9])),
            ("l33_attn".into(), f32le(&[1.0, 2.0, 3.0])),
            ("l33_ffn".into(), f32le(&[4.0, 5.0, 6.0])),
            ("l33_router_sel".into(), f32le(&[10.0, 11.0, 0.5, 0.25])),
            ("final_cur".into(), f32le(&[1.0, 1.0])),
            ("final_last".into(), f32le(&[1.0, 1.0])),
        ];
        for il in 34..=39usize {
            sections.push((format!("l{il}_out"), f32le(&[il as f32; 2])));
        }
        let mut top20 = Vec::new();
        for (id, v) in [(201u32, 3.0f32), (5, 2.0), (6, 1.0)] {
            top20.extend_from_slice(&id.to_le_bytes());
            top20.extend_from_slice(&v.to_le_bytes());
        }
        sections.push(("top20".into(), top20));
        sections.push(("argmax".into(), 201u32.to_le_bytes().to_vec()));
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        let table_start = out.len();
        for (name, bytes) in &sections {
            let vals: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let norm: f32 = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&crc32(bytes).to_le_bytes());
            out.extend_from_slice(&norm.to_le_bytes());
            for i in 0..16 {
                out.extend_from_slice(&vals.get(i).copied().unwrap_or(0.0).to_le_bytes());
            }
        }
        let mut off = out.len() as u64;
        let mut table_off = table_start;
        for (_name, bytes) in &sections {
            let name_len =
                u32::from_le_bytes(out[table_off..table_off + 4].try_into().unwrap()) as usize;
            let offset_field = table_off + 4 + name_len;
            out[offset_field..offset_field + 8].copy_from_slice(&off.to_le_bytes());
            table_off = offset_field + 8 + 8 + 4 + 4 + 16 * 4;
            out.extend_from_slice(bytes);
            off += bytes.len() as u64;
        }
        out
    }

    #[test]
    fn parse_roundtrip_and_crc() {
        let dump = BisectDump::parse(&build_dump()).unwrap();
        assert_eq!(dump.version, 1);
        assert_eq!(dump.sections.len(), 15);
        assert_eq!(dump.get_f32("l33_attn").unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(dump.get_u32("hca_topk32").unwrap(), vec![7, 9]);
        assert_eq!(dump.get_u32_scalar("argmax").unwrap(), 201);
        let mut bad = build_dump();
        let n = bad.len();
        bad[n - 1] ^= 0xFF;
        assert!(BisectDump::parse(&bad).is_err());
    }

    #[test]
    fn diff_flags_first_divergence() {
        let dump = BisectDump::parse(&build_dump()).unwrap();
        let mut trace = BisectTrace {
            l33_attn: Some(vec![1.0, 2.0, 3.0]),
            l33_ffn: Some(vec![0.0, 0.0, 0.0]), // diverges here
            l33_router_sel: Some(vec![10.0, 11.0, 0.5, 0.25]),
            ..Default::default()
        };
        for il in 34..=39usize {
            trace.layer_outs.push((il, vec![il as f32; 2]));
        }
        trace.final_cur = vec![1.0, 1.0];
        trace.final_last = vec![1.0, 1.0];
        let logits = vec![0.0; 202];
        let mut l = logits.clone();
        l[201] = 3.0;
        l[5] = 2.0;
        l[6] = 1.0;
        let rows = diff(&trace, &l, 201, &dump, 2).unwrap();
        assert!(rows[0].pass, "l33_attn should pass: {:?}", rows[0]);
        assert!(!rows.iter().find(|r| r.name == "l33_ffn").unwrap().pass);
        assert!(all_pass(&rows[..1]));
        assert!(!all_pass(&rows));
    }

    #[test]
    fn diff_ignores_layer33_layer_outs() {
        // The real dump has no `l33_out` section (L33 is covered by
        // `l33_attn`/`l33_ffn` only); a layer-33 entry in `layer_outs`
        // must not trigger a bogus lookup.
        let dump = BisectDump::parse(&build_dump()).unwrap();
        let mut trace = BisectTrace {
            l33_attn: Some(vec![1.0, 2.0, 3.0]),
            l33_ffn: Some(vec![4.0, 5.0, 6.0]),
            l33_router_sel: Some(vec![10.0, 11.0, 0.5, 0.25]),
            ..Default::default()
        };
        trace.layer_outs.push((33, vec![999.0; 2]));
        for il in 34..=39usize {
            trace.layer_outs.push((il, vec![il as f32; 2]));
        }
        trace.final_cur = vec![1.0, 1.0];
        trace.final_last = vec![1.0, 1.0];
        let mut logits = vec![0.0; 202];
        logits[201] = 3.0;
        logits[5] = 2.0;
        logits[6] = 1.0;
        let rows = diff(&trace, &logits, 201, &dump, 2).unwrap();
        assert!(!rows.iter().any(|r| r.name == "l33_out"));
        assert!(all_pass(&rows), "rows: {rows:?}");
    }
}
