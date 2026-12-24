//! `beast-stage2` — TCP Stage-2 server (layers 33–39 + output head).
//!
//! Protocol: `transport.rs` 60-byte `BMT1` framing with CRC32.
//! One request = hidden state `[m, n]` (+ optional HC residual) at
//! `position`; one response = selected token + top-k logits/logprobs
//! (+ optional full-logit debug payload).
//!
//! Timing: per-request `recv_us` / `compute_us` / `topk_us` / `total_us`
//! are logged to stderr. On the wire, `Header.t_compute_us` carries the
//! runner's compute time (which already includes the top-k dispatch) and
//! `Header.t_serialize_us` the encode time; the header has no separate
//! recv/top-k fields (see transport.rs).
//!
//! Usage:
//!   beast-stage2 --synthetic [--listen 127.0.0.1:7701] [--k 8] [--seed 42]
//!   beast-stage2 --model /path/to/shards.gguf --start-layer 33 --end-layer 40
//!                [--max-seq 1024] [--full-logits]

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("beast-stage2: Metal backend requires macOS (Apple Silicon)");
    std::process::ExitCode::FAILURE
}

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    use beast_metal::error::MetalError;
    use beast_metal::stage2::{HcaStep, Stage2Config, Stage2Runner};
    use beast_metal::transport::{
        decode_request_with_hca, encode_response_into, read_frame, send_frame, HcaState, Header,
        FLAG_HCA_STATE_PRESENT, FLAG_HC_RESIDUAL_PRESENT, HEADER_LEN,
    };
    use beast_metal::{gguf_stage2, warmup, MetalContext};
    use std::net::{TcpListener, TcpStream};
    use std::path::PathBuf;
    use std::time::Instant;

    fn err(e: MetalError) -> std::process::ExitCode {
        eprintln!("beast-stage2: {e}");
        std::process::ExitCode::FAILURE
    }

    let mut listen = "127.0.0.1:7701".to_string();
    let mut model: Option<PathBuf> = None;
    let mut synthetic = false;
    let mut hca_synthetic = false;
    let mut start_layer: u32 = 33;
    let mut end_layer: u32 = 40;
    let mut max_seq: usize = 1024;
    let mut full_logits = false;
    let mut k: usize = 8;
    let mut seed: u64 = 42;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut next = || {
            args.next().unwrap_or_else(|| {
                eprintln!("beast-stage2: missing value for {a}");
                std::process::exit(2);
            })
        };
        match a.as_str() {
            "--listen" => listen = next(),
            "--model" => model = Some(PathBuf::from(next())),
            "--synthetic" => synthetic = true,
            "--hca" => hca_synthetic = true,
            "--start-layer" => {
                start_layer = next().parse().unwrap_or_else(|_| {
                    eprintln!("bad --start-layer");
                    std::process::exit(2);
                })
            }
            "--end-layer" => {
                end_layer = next().parse().unwrap_or_else(|_| {
                    eprintln!("bad --end-layer");
                    std::process::exit(2);
                })
            }
            "--max-seq" => {
                max_seq = next().parse().unwrap_or_else(|_| {
                    eprintln!("bad --max-seq");
                    std::process::exit(2);
                })
            }
            "--full-logits" => full_logits = true,
            "--k" => {
                k = next().parse().unwrap_or_else(|_| {
                    eprintln!("bad --k");
                    std::process::exit(2);
                })
            }
            "--seed" => {
                seed = next().parse().unwrap_or_else(|_| {
                    eprintln!("bad --seed");
                    std::process::exit(2);
                })
            }
            "-h" | "--help" => {
                println!("beast-stage2 --synthetic | --model <path> [--listen ADDR] [--start-layer 33] [--end-layer 40] [--max-seq N] [--full-logits] [--k N] [--seed N]");
                return std::process::ExitCode::SUCCESS;
            }
            other => {
                eprintln!("beast-stage2: unknown argument {other}");
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    if k == 0 || k > 16 {
        eprintln!("beast-stage2: --k must be 1..=16");
        return std::process::ExitCode::FAILURE;
    }

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => return err(e),
    };
    let snap = match warmup::run_warmup(&ctx) {
        Ok(s) => s,
        Err(e) => return err(e),
    };
    eprintln!(
        "beast-stage2: device={} phys_footprint={:?} metal_allocated={} recommended_max_working_set={} unified={} apple9={}",
        ctx.device_name(),
        snap.phys_footprint,
        snap.metal_allocated,
        snap.recommended_max_working_set,
        snap.unified_memory,
        snap.apple9
    );

    let mut runner = if synthetic {
        let mut cfg = if hca_synthetic {
            let mut c = Stage2Config::synthetic_hca();
            // IQ blocks are 256 elems wide.
            c.n_embd = 256;
            c.n_ff = 256;
            c
        } else {
            Stage2Config::synthetic()
        };
        cfg.max_seq = max_seq.clamp(1, 1024);
        let result = if hca_synthetic {
            Stage2Runner::new(
                ctx,
                cfg,
                beast_metal::stage2::Stage2Weights::synthetic_with_expert_quant(
                    &cfg,
                    seed,
                    beast_metal::quant::QuantType::IQ2_S,
                ),
            )
        } else {
            Stage2Runner::new_synthetic(ctx, cfg, seed)
        };
        match result {
            Ok(r) => r,
            Err(e) => return err(e),
        }
    } else {
        let Some(path) = model else {
            eprintln!("beast-stage2: need --model <path> or --synthetic");
            return std::process::ExitCode::FAILURE;
        };
        // MemoryGuard pre-flight: executable Stage-2 bytes + KV footprint
        // must fit under 90% of the recommended working set.
        let budget = snap.recommended_max_working_set.saturating_mul(9) / 10;
        let loaded = match gguf_stage2::load_stage2(&path, start_layer, end_layer, budget) {
            Ok(l) => l,
            Err(e) => return err(e),
        };
        let mut cfg = Stage2Config::real();
        cfg.n_layers = (end_layer - start_layer) as usize;
        cfg.max_seq = max_seq;
        let kv_bytes = cfg.n_layers as u64 * cfg.max_seq as u64 * cfg.head_dim as u64 * 4;
        eprintln!(
            "beast-stage2: model={} layers {}..{} executable_bytes={} inventoried_only_bytes={} kv_bytes={} budget={}",
            path.display(),
            start_layer,
            end_layer,
            loaded.buffered_bytes,
            loaded.inventoried_only_bytes,
            kv_bytes,
            budget
        );
        if loaded.buffered_bytes + kv_bytes > budget {
            eprintln!("beast-stage2: weights + KV exceed 90% working-set budget");
            return std::process::ExitCode::FAILURE;
        }
        match Stage2Runner::new_from_loaded(ctx, &loaded, cfg) {
            Ok(r) => r,
            Err(e) => return err(e),
        }
    };
    eprintln!("beast-stage2: runner ready: n_layers={} vocab={} weight_bytes={} kv_len={} listening on {listen}",
        runner.config().n_layers, runner.config().vocab, runner.weight_bytes(), runner.kv_len());

    let listener = match TcpListener::bind(&listen) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("beast-stage2: bind {listen}: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("beast-stage2: accept: {e}");
                continue;
            }
        };
        if let Err(e) = handle_conn(&mut stream, &mut runner, k, full_logits) {
            eprintln!("beast-stage2: connection error: {e}");
        }
    }
    return std::process::ExitCode::SUCCESS;

    fn handle_conn(
        stream: &mut TcpStream,
        runner: &mut Stage2Runner,
        k: usize,
        full_logits: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use beast_metal::error::MetalError;
        stream.set_nodelay(true)?;
        loop {
            let t_recv = Instant::now();
            let frame = read_frame(stream)?;
            if frame.len() < HEADER_LEN {
                return Err("short frame".into());
            }
            let header = Header::decode(&frame).map_err(|e: MetalError| e.to_string())?;
            let _ = header.dtype; // dtype validated by Header::decode
            let mut hidden = vec![0.0f32; header.m as usize * header.n as usize];
            let has_hc = header.flags & FLAG_HC_RESIDUAL_PRESENT != 0;
            let hc_len = if has_hc {
                header.m as usize * header.hc_count as usize * header.n as usize
            } else {
                0
            };
            let mut hc_buf = vec![0.0f32; hc_len];
            let has_hca = header.flags & FLAG_HCA_STATE_PRESENT != 0;
            let mut hca_buf = HcaState::default();
            let hdr = decode_request_with_hca(
                &frame,
                &mut hidden,
                if has_hc { Some(&mut hc_buf) } else { None },
                if has_hca { Some(&mut hca_buf) } else { None },
            )
            .map_err(|e: MetalError| e.to_string())?;
            let recv_us = t_recv.elapsed().as_micros() as u64;
            let hca_step = has_hca.then(|| HcaStep {
                rows: &hca_buf.comp_rows,
                comp_dim: hca_buf.comp_dim,
                topk32: &hca_buf.topk32,
                cand: &hca_buf.cand,
            });

            let t_step = Instant::now();
            let out = runner
                .step(
                    &hidden,
                    if has_hc { Some(&hc_buf) } else { None },
                    hdr.position as usize,
                    k,
                    full_logits,
                    hca_step.as_ref(),
                )
                .map_err(|e: MetalError| e.to_string())?;
            let step_us = t_step.elapsed().as_micros() as u64;

            let t_ser = Instant::now();
            let payload = if full_logits {
                HEADER_LEN + 4 + k * 4 * 3 + runner.config().vocab * 4 + 4
            } else {
                HEADER_LEN + 4 + k * 4 * 3 + 4
            };
            let mut buf = vec![0u8; payload];
            let n = encode_response_into(
                &mut buf,
                out.selected_token,
                &out.ids,
                &out.logits,
                &out.logprobs,
                out.full_logits.as_deref(),
                hdr.seq_id,
                hdr.position,
                out.compute_us,
                0, // patched below with measured serialize time
            )
            .map_err(|e: MetalError| e.to_string())?;
            buf.truncate(n);
            let serialize_us = t_ser.elapsed().as_micros() as u64;
            // Re-stamp t_serialize_us in the header (offset 52, LE u64).
            buf[52..60].copy_from_slice(&serialize_us.to_le_bytes());
            send_frame(stream, &buf)?;
            eprintln!(
                "beast-stage2: seq={} pos={} recv_us={} compute_us={} topk_us={} serialize_us={} total_us={} token={} kv_len={}",
                hdr.seq_id,
                hdr.position,
                recv_us,
                out.compute_us,
                out.topk_us,
                serialize_us,
                recv_us + step_us + serialize_us,
                out.selected_token,
                runner.kv_len()
            );
        }
    }
}
