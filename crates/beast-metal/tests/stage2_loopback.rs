//! End-to-end TCP loopback: spawn the real `beast-stage2` binary in
//! `--synthetic` mode, drive 4 sequential decode steps over the wire, and
//! check responses against the pure-Rust CPU reference. Exercises the
//! 60-byte CRC32 framing, KV progression (positions 0..3), deterministic
//! token IDs, reconnect/pos-0 reset, and full-logit debug mode.

use beast_metal::quant::QuantType;
use beast_metal::stage2::{forward_cpu, synthetic_hidden, HcaStep, Stage2Config, Stage2Weights};
use beast_metal::transport::{
    decode_response_into, encode_request_into, encode_request_with_hca, read_frame, send_frame,
    Dtype, HcaState, HEADER_LEN,
};
use std::net::TcpStream;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

const SEED: u64 = 42;

fn spawn_server(port: u16, full_logits: bool) -> Result<Child, Box<dyn std::error::Error>> {
    let bin = env!("CARGO_BIN_EXE_beast-stage2");
    let mut cmd = Command::new(bin);
    cmd.args([
        "--synthetic",
        "--listen",
        &format!("127.0.0.1:{port}"),
        "--seed",
        &SEED.to_string(),
        "--k",
        "8",
    ]);
    if full_logits {
        cmd.arg("--full-logits");
    }
    let mut child = cmd.spawn()?;
    // Wait until the listener accepts (server warmup takes a few seconds).
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        if child.try_wait()?.is_some() {
            return Err("server exited during startup".into());
        }
        if TcpStream::connect(format!("127.0.0.1:{port}")).is_ok() {
            return Ok(child);
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let _ = child.kill();
    Err("server did not start listening".into())
}

#[allow(clippy::type_complexity)]
fn one_step(
    stream: &mut TcpStream,
    cfg: &Stage2Config,
    pos: usize,
    seq_id: u32,
) -> Result<(u32, Vec<u32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>), Box<dyn std::error::Error>> {
    let hidden = synthetic_hidden(cfg, pos);
    let need = HEADER_LEN + hidden.len() * 4 + 4;
    let mut frame = vec![0u8; need];
    let n = encode_request_into(
        &mut frame,
        &hidden,
        None,
        1,
        cfg.n_embd as u32,
        0,
        seq_id,
        pos as u32,
        Dtype::F32,
        0,
    )?;
    frame.truncate(n);
    send_frame(stream, &frame)?;
    let resp = read_frame(stream)?;
    // Peek header for k / full-logit presence.
    let hdr = beast_metal::transport::Header::decode(&resp)?;
    let k = hdr.k as usize;
    let mut ids = vec![0u32; k];
    let mut logits = vec![0.0f32; k];
    let mut logprobs = vec![0.0f32; k];
    let mut full: Option<Vec<f32>> = if hdr.flags & 1 != 0 {
        Some(vec![0.0f32; cfg.vocab])
    } else {
        None
    };
    let (_, selected) = decode_response_into(
        &resp,
        &mut ids,
        &mut logits,
        &mut logprobs,
        full.as_mut().map(|v| &mut v[..]),
    )?;
    Ok((selected, ids, logits, logprobs, full))
}

#[test]
fn loopback_four_decode_steps() -> Result<(), Box<dyn std::error::Error>> {
    let mut child = spawn_server(17_701, false)?;
    let result = run_loopback(&mut child, 17_701);
    let _ = child.kill();
    let _ = child.wait();
    result
}

fn run_loopback(child: &mut Child, port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = Stage2Config::synthetic();
    let weights = Stage2Weights::synthetic(&cfg, SEED);
    let mut kv: Vec<Vec<f32>> = (0..cfg.n_layers)
        .map(|_| vec![0.0f32; cfg.max_seq * cfg.head_dim])
        .collect();
    let mut pre_prev: Option<Vec<f32>> = None;
    let mut first_ids: Option<Vec<u32>> = None;
    let mut comp_cache: Vec<f32> = Vec::new();

    let mut stream = TcpStream::connect(format!("127.0.0.1:{port}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    for pos in 0..4 {
        let (selected, ids, logits, logprobs, full) = one_step(&mut stream, &cfg, pos, 1)?;
        assert!(full.is_none(), "full-logit flag must be off");
        let hidden = synthetic_hidden(&cfg, pos);
        let (cpu_logits, next_pre) = forward_cpu(
            &cfg,
            &weights,
            &hidden,
            None,
            &mut kv,
            pos,
            pre_prev.as_deref(),
            None,
            &mut comp_cache,
        )?;
        pre_prev = Some(next_pre);
        let cpu_argmax = cpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(selected, cpu_argmax, "pos {pos}: selected token mismatch");
        let mut idx: Vec<u32> = (0..cfg.vocab as u32).collect();
        idx.sort_by(|&a, &b| {
            cpu_logits[b as usize]
                .total_cmp(&cpu_logits[a as usize])
                .then(a.cmp(&b))
        });
        idx.truncate(8);
        assert_eq!(ids, idx, "pos {pos}: top-k ids");
        for (j, &id) in ids.iter().enumerate() {
            let want = cpu_logits[id as usize];
            assert!(
                (logits[j] - want).abs() <= 1e-4 * want.abs().max(1.0),
                "pos {pos} logit {j}"
            );
            let m = cpu_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = m + cpu_logits.iter().map(|&v| (v - m).exp()).sum::<f32>().ln();
            assert!(
                (logprobs[j] - (want - lse)).abs() < 1e-4,
                "pos {pos} logprob {j}"
            );
        }
        if pos == 0 {
            first_ids = Some(ids.clone());
        }
        eprintln!("loopback pos {pos}: token={selected} ids={ids:?}");
    }
    drop(stream);

    // Reconnect and replay pos 0: deterministic, KV reset.
    let mut stream2 = TcpStream::connect(format!("127.0.0.1:{port}"))?;
    stream2.set_read_timeout(Some(Duration::from_secs(120)))?;
    let (selected2, ids2, _, _, _) = one_step(&mut stream2, &cfg, 0, 2)?;
    assert_eq!(
        ids2,
        first_ids.unwrap(),
        "reconnect pos 0 must reproduce first step"
    );
    let _ = selected2;
    let _ = child;
    Ok(())
}

fn hca_cfg() -> Stage2Config {
    let mut cfg = Stage2Config::synthetic_hca();
    cfg.n_embd = 256;
    cfg.n_ff = 256;
    cfg
}

fn hca_comp_row(pos: usize, comp_dim: usize) -> Vec<f32> {
    (0..comp_dim)
        .map(|i| (((pos * 31 + i * 17) % 23) as f32 - 11.0) * 0.05)
        .collect()
}

#[allow(clippy::type_complexity)]
fn one_hca_step(
    stream: &mut TcpStream,
    cfg: &Stage2Config,
    pos: usize,
    seq_id: u32,
) -> Result<(u32, Vec<u32>, Vec<f32>), Box<dyn std::error::Error>> {
    let hidden = synthetic_hidden(cfg, pos);
    let comp_dim = cfg.head_dim + cfg.indexer_head_dim;
    let hca = HcaState {
        comp_rows: hca_comp_row(pos, comp_dim),
        comp_dim,
        topk32: (0..=pos as u32).collect(),
        cand: (0..=pos as u32 / 8).collect(),
    };
    let need = HEADER_LEN + hidden.len() * 4 + hca.wire_bytes(Dtype::F32) + 4;
    let mut frame = vec![0u8; need];
    let n = encode_request_with_hca(
        &mut frame,
        &hidden,
        None,
        Some(&hca),
        1,
        cfg.n_embd as u32,
        0,
        seq_id,
        pos as u32,
        Dtype::F32,
        0,
    )?;
    frame.truncate(n);
    send_frame(stream, &frame)?;
    let resp = read_frame(stream)?;
    let hdr = beast_metal::transport::Header::decode(&resp)?;
    let k = hdr.k as usize;
    let mut ids = vec![0u32; k];
    let mut logits = vec![0.0f32; k];
    let mut logprobs = vec![0.0f32; k];
    let (_, selected) = decode_response_into(&resp, &mut ids, &mut logits, &mut logprobs, None)?;
    Ok((selected, ids, logits))
}

#[test]
fn loopback_hca_iq_experts() -> Result<(), Box<dyn std::error::Error>> {
    let bin = env!("CARGO_BIN_EXE_beast-stage2");
    let mut child = Command::new(bin)
        .args([
            "--synthetic",
            "--hca",
            "--listen",
            "127.0.0.1:17703",
            "--seed",
            &SEED.to_string(),
            "--k",
            "8",
        ])
        .spawn()?;
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        if child.try_wait()?.is_some() {
            return Err("hca server exited during startup".into());
        }
        if TcpStream::connect("127.0.0.1:17703").is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let result = (|| {
        let cfg = hca_cfg();
        let weights = Stage2Weights::synthetic_with_expert_quant(&cfg, SEED, QuantType::IQ2_S);
        let mut kv: Vec<Vec<f32>> = (0..cfg.n_layers)
            .map(|_| vec![0.0f32; cfg.max_seq * cfg.head_dim])
            .collect();
        let mut comp_cache: Vec<f32> = Vec::new();
        let mut pre_prev: Option<Vec<f32>> = None;
        let mut stream = TcpStream::connect("127.0.0.1:17703")?;
        stream.set_read_timeout(Some(Duration::from_secs(120)))?;
        let mut first_ids: Option<Vec<u32>> = None;
        for pos in 0..4 {
            let (selected, ids, logits) = one_hca_step(&mut stream, &cfg, pos, 1)?;
            let hidden = synthetic_hidden(&cfg, pos);
            let comp_dim = cfg.head_dim + cfg.indexer_head_dim;
            let rows = hca_comp_row(pos, comp_dim);
            let topk32: Vec<u32> = (0..=pos as u32).collect();
            let cand: Vec<u32> = (0..=pos as u32 / 8).collect();
            let hca = HcaStep {
                rows: &rows,
                comp_dim,
                topk32: &topk32,
                cand: &cand,
            };
            let (cpu_logits, next_pre) = forward_cpu(
                &cfg,
                &weights,
                &hidden,
                None,
                &mut kv,
                pos,
                pre_prev.as_deref(),
                Some(&hca),
                &mut comp_cache,
            )?;
            pre_prev = Some(next_pre);
            let cpu_argmax = cpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            assert_eq!(selected, cpu_argmax, "hca pos {pos}: selected mismatch");
            let mut idx: Vec<u32> = (0..cfg.vocab as u32).collect();
            idx.sort_by(|&a, &b| {
                cpu_logits[b as usize]
                    .total_cmp(&cpu_logits[a as usize])
                    .then(a.cmp(&b))
            });
            idx.truncate(8);
            assert_eq!(ids, idx, "hca pos {pos}: top-k ids");
            for (j, &id) in ids.iter().enumerate() {
                assert!(
                    (logits[j] - cpu_logits[id as usize]).abs()
                        <= 1e-4 * cpu_logits[id as usize].abs().max(1.0),
                    "hca pos {pos} logit {j}"
                );
            }
            if pos == 0 {
                first_ids = Some(ids.clone());
            }
            eprintln!("hca loopback pos {pos}: token={selected}");
        }
        drop(stream);
        // Reconnect + pos 0: HCA cache reset reproduces the first step.
        let mut stream2 = TcpStream::connect("127.0.0.1:17703")?;
        stream2.set_read_timeout(Some(Duration::from_secs(120)))?;
        let (_, ids2, _) = one_hca_step(&mut stream2, &cfg, 0, 2)?;
        assert_eq!(ids2, first_ids.unwrap(), "hca reconnect pos 0");
        Ok(())
    })();
    let _ = child.kill();
    let _ = child.wait();
    result
}

#[test]
fn loopback_full_logits_debug() -> Result<(), Box<dyn std::error::Error>> {
    let mut child = spawn_server(17_702, true)?;
    let result = (|| {
        let cfg = Stage2Config::synthetic();
        let mut stream = TcpStream::connect("127.0.0.1:17702")?;
        stream.set_read_timeout(Some(Duration::from_secs(120)))?;
        let (_, ids, _, _, full) = one_step(&mut stream, &cfg, 0, 99)?;
        let full = full.ok_or("expected full-logit debug payload")?;
        assert_eq!(full.len(), cfg.vocab);
        assert!(full.iter().all(|v| v.is_finite()));
        let best = full
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        assert_eq!(ids[0], best);
        Ok(())
    })();
    let _ = child.kill();
    let _ = child.wait();
    result
}
