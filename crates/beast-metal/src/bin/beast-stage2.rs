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
//!   beast-stage2 --model <shards> --bisect /tmp/stage2_bisect_pos0.bin
//!                (pos=0 diff vs a BMTBIS1 ground-truth dump, then per-op
//!                timing over 2 further steps; exits instead of listening)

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
        decode_request_batch, decode_request_with_pre_prev, encode_response_batch,
        encode_response_into, read_frame, send_frame, HcaState, Header, TopKResult,
        FLAG_HAS_PRE_PREV, FLAG_HCA_STATE_PRESENT, FLAG_HC_RESIDUAL_PRESENT,
        FLAG_RETURN_ALL_LOGITS, HEADER_LEN,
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
    let mut bench_batch = false;
    let mut k: usize = 8;
    let mut seed: u64 = 42;
    let mut bisect: Option<PathBuf> = None;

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
            "--bisect" => bisect = Some(PathBuf::from(next())),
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
            "--bench-batch" => bench_batch = true,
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
        match Stage2Runner::new_from_loaded(ctx, loaded, cfg) {
            Ok(r) => r,
            Err(e) => return err(e),
        }
    };
    eprintln!("beast-stage2: runner ready: n_layers={} vocab={} weight_bytes={} kv_len={} listening on {listen}",
        runner.config().n_layers, runner.config().vocab, runner.weight_bytes(), runner.kv_len());
    if bench_batch {
        return run_bench_batch(&mut runner, k);
    }
    if let Some(path) = bisect {
        return run_bisect(&mut runner, &path, k);
    }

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
        // Clean EOF disconnects return Ok(()) from handle_conn (logged
        // there); anything reaching the arm above is a real error.
    }
    return std::process::ExitCode::SUCCESS;

    /// `--bench-batch`: memory-safe chunked-prefill benchmark on a
    /// single real layer (`--start-layer 33 --end-layer 34` only).
    /// Times `step_batch` at nt = 1, 33, 128 with `return_all_logits
    /// == false` (LM head on the last token only), printing total
    /// ms, ms/tok, tok/s and the per-bucket `StepTiming` breakdown
    /// (attn/router/routed/shared/hc/head). One warmup chunk per nt,
    /// then the median of 8 (nt=1) / 4 (nt=33) / 3 (nt=128) reps.
    fn run_bench_batch(runner: &mut Stage2Runner, k: usize) -> std::process::ExitCode {
        use beast_metal::stage2::synthetic_hidden;
        let cfg = *runner.config();
        if cfg.n_layers != 1 {
            eprintln!(
                "beast-stage2 --bench-batch: requires exactly 1 layer (--start-layer 33 --end-layer 34); got n_layers={}",
                cfg.n_layers
            );
            return std::process::ExitCode::FAILURE;
        }
        let comp_dim = cfg.head_dim + cfg.indexer_head_dim;
        for (nt, reps) in [(1usize, 8usize), (33, 4), (128, 3)] {
            if nt > cfg.max_seq {
                eprintln!(
                    "beast-stage2 --bench-batch: nt {nt} > max_seq {}",
                    cfg.max_seq
                );
                return std::process::ExitCode::FAILURE;
            }
            let mut hidden = Vec::with_capacity(nt * cfg.n_embd);
            let mut rows_all = Vec::with_capacity(nt * comp_dim);
            for pos in 0..nt {
                hidden.extend_from_slice(&synthetic_hidden(&cfg, pos));
                rows_all.extend_from_slice(
                    &(0..comp_dim)
                        .map(|i| (((pos * 31 + i * 17) % 23) as f32 - 11.0) * 0.05)
                        .collect::<Vec<_>>(),
                );
            }
            const BASE: [f32; 4] = [0.6467422, 0.90569234, 0.30016974, 0.87129784];
            let pre_prev_in: Vec<f32> = (0..cfg.hc * nt)
                .map(|i| {
                    let (h, t) = (i / nt, i % nt);
                    BASE[h % 4] * (1.0 + 0.05 * t as f32) + 0.01 * t as f32 + 0.003 * h as f32
                })
                .collect();
            let topk32: Vec<u32> = (0..nt as u32).collect();
            let cand: Vec<u32> = (0..=nt as u32 / 8).collect();
            let hca = HcaStep {
                rows: &rows_all,
                comp_dim,
                topk32: &topk32,
                cand: &cand,
            };
            // Warmup.
            runner.reset();
            if let Err(e) = runner.step_batch(
                &hidden,
                None,
                0,
                nt,
                k,
                false,
                Some(&hca),
                Some(&pre_prev_in),
            ) {
                eprintln!("beast-stage2 --bench-batch: warmup nt={nt}: {e}");
                return std::process::ExitCode::FAILURE;
            }
            let mut wall_ms: Vec<f64> = Vec::with_capacity(reps);
            let mut buckets = [0u64; 7];
            for _ in 0..reps {
                runner.reset();
                let t0 = Instant::now();
                let outputs = match runner.step_batch(
                    &hidden,
                    None,
                    0,
                    nt,
                    k,
                    false,
                    Some(&hca),
                    Some(&pre_prev_in),
                ) {
                    Ok(o) => o,
                    Err(e) => {
                        eprintln!("beast-stage2 --bench-batch: nt={nt}: {e}");
                        return std::process::ExitCode::FAILURE;
                    }
                };
                wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                let tm = outputs.last().expect("bench: empty outputs").timing;
                buckets[0] += tm.attn_us;
                buckets[1] += tm.router_us;
                buckets[2] += tm.routed_us;
                buckets[3] += tm.shared_us;
                buckets[4] += tm.hc_us;
                buckets[5] += tm.head_us;
                buckets[6] += tm.attn_decode_us;
            }
            wall_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = wall_ms[wall_ms.len() / 2];
            let per = |i: usize| buckets[i] as f64 / reps as f64 / 1000.0;
            eprintln!(
                "bench nt={nt}: total {med:.3} ms  {:.3} ms/tok  {:.1} tok/s  attn={:.3} (proj {:.3} + decode {:.3}) router={:.3} routed={:.3} shared={:.3} hc={:.3} head={:.3} (bucket ms, mean of {reps})",
                med / nt as f64,
                1000.0 * nt as f64 / med,
                per(0),
                per(0) - per(6),
                per(6),
                per(1),
                per(2),
                per(3),
                per(4),
                per(5)
            );
        }
        std::process::ExitCode::SUCCESS
    }

    /// `--bisect <PATH>`: replay the dump's pos=0 payload through a traced
    /// step, diff every checkpoint in execution order, then run 2 further
    /// steps (reusing the dump's HCA inputs — timing only) and print the
    /// per-op `compute_us` breakdown. Exits non-zero on any divergence.
    fn run_bisect(
        runner: &mut Stage2Runner,
        path: &std::path::Path,
        k: usize,
    ) -> std::process::ExitCode {
        use beast_metal::bisect::{self, BisectDump};
        let dump = match BisectDump::load(path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let hidden = match dump.get_f32("hidden") {
            Ok(v) => v,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let hc_residual = match dump.get_f32("hc_residual") {
            Ok(v) => v,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let comp = match dump.get_f32("hca_comp") {
            Ok(v) => v,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let topk32 = match dump.get_u32("hca_topk32") {
            Ok(v) => v,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let cand = match dump.get_u32("hca_cand") {
            Ok(v) => v,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let cfg = *runner.config();
        let comp_dim = cfg.head_dim + cfg.indexer_head_dim;
        let hca_step = HcaStep {
            rows: &comp,
            comp_dim,
            topk32: &topk32,
            cand: &cand,
        };
        // First-layer pre_prev (Stage-1 L32 FFN pre-mix): a `pre_prev`
        // section when the dump carries one, else the diagnostic
        // BEAST_BISECT_PRE_PREV="w0,w1,w2,w3" override, else None (the
        // layer-0 identity fallback, which diverges on real shards).
        let pre_prev: Option<Vec<f32>> = match dump.get_f32("pre_prev") {
            Ok(v) => {
                if v.len() != cfg.hc {
                    eprintln!(
                        "beast-stage2 --bisect: pre_prev len {} != hc {}",
                        v.len(),
                        cfg.hc
                    );
                    return std::process::ExitCode::FAILURE;
                }
                Some(v)
            }
            Err(_) => match std::env::var("BEAST_BISECT_PRE_PREV") {
                Ok(s) => {
                    let v: Vec<f32> = s.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                    if v.len() == cfg.hc {
                        eprintln!("beast-stage2 --bisect: diagnostic pre_prev {v:?} from env");
                        Some(v)
                    } else {
                        None
                    }
                }
                Err(_) => None,
            },
        };
        let (out, trace) = match runner.step_traced_with_pre_prev(
            &hidden,
            Some(&hc_residual),
            0,
            k,
            true,
            Some(&hca_step),
            pre_prev.as_deref(),
        ) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: traced pos=0 step failed: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        let Some(full_logits) = out.full_logits.clone() else {
            eprintln!("beast-stage2 --bisect: no full logits");
            return std::process::ExitCode::FAILURE;
        };
        let rows = match bisect::diff(
            &trace,
            &full_logits,
            out.selected_token,
            &dump,
            cfg.n_expert_used,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("beast-stage2 --bisect: diff failed: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };
        bisect::print_table(&rows);
        println!(
            "bisect: pos=0 token={} compute_us={} topk_us={} (timing buckets: attn={} router={} routed={} shared={} hc={} head={} us)",
            out.selected_token,
            out.compute_us,
            out.topk_us,
            out.timing.attn_us,
            out.timing.router_us,
            out.timing.routed_us,
            out.timing.shared_us,
            out.timing.hc_us,
            out.timing.head_us,
        );
        // Per-op telemetry: 2 further steps (pos 1, 2), dump HCA inputs
        // reused — timing only, correctness was checked at pos 0 above.
        let mut acc = beast_metal::stage2::StepTiming::default();
        let mut compute_sum: u64 = 0;
        for pos in 1..=2usize {
            // Idle-gap probe: BEAST_BISECT_GAP_MS sleeps before pos=2 so a
            // residency-eviction penalty on the next step is observable.
            if pos == 2 {
                if let Ok(gap) = std::env::var("BEAST_BISECT_GAP_MS") {
                    if let Ok(ms) = gap.parse::<u64>() {
                        if ms > 0 {
                            eprintln!("bisect telemetry: sleeping {ms} ms before pos=2");
                            std::thread::sleep(std::time::Duration::from_millis(ms));
                        }
                    }
                }
            }
            match runner.step(&hidden, Some(&hc_residual), pos, k, false, Some(&hca_step)) {
                Ok(o) => {
                    acc.attn_us += o.timing.attn_us;
                    acc.router_us += o.timing.router_us;
                    acc.routed_us += o.timing.routed_us;
                    acc.shared_us += o.timing.shared_us;
                    acc.hc_us += o.timing.hc_us;
                    acc.head_us += o.timing.head_us;
                    compute_sum += o.compute_us;
                    eprintln!(
                        "bisect telemetry: pos={pos} compute_us={} attn={} router={} routed={} shared={} hc={} head={} (us)",
                        o.compute_us,
                        o.timing.attn_us,
                        o.timing.router_us,
                        o.timing.routed_us,
                        o.timing.shared_us,
                        o.timing.hc_us,
                        o.timing.head_us,
                    );
                }
                Err(e) => {
                    eprintln!("beast-stage2 --bisect: telemetry pos={pos} failed: {e}");
                    return std::process::ExitCode::FAILURE;
                }
            }
        }
        println!(
            "per-op breakdown (mean of 2 steps, ms): attn={:.3} router={:.3} routed_iq={:.3} shared={:.3} hc+norms={:.3} head={:.3} (bucket sum {:.3} ms vs compute {:.3} ms/tok)",
            acc.attn_us as f64 / 2000.0,
            acc.router_us as f64 / 2000.0,
            acc.routed_us as f64 / 2000.0,
            acc.shared_us as f64 / 2000.0,
            acc.hc_us as f64 / 2000.0,
            acc.head_us as f64 / 2000.0,
            acc.total_us() as f64 / 2000.0,
            compute_sum as f64 / 2000.0,
        );
        if bisect::all_pass(&rows) {
            std::process::ExitCode::SUCCESS
        } else {
            std::process::ExitCode::FAILURE
        }
    }

    /// `header.m > 1`: batched prefill via `Stage2Runner::step_batch`.
    /// `pre_prev` arrives token-major `[m, 4]` on the wire and is
    /// transposed to `step_batch`'s `[hc, m]` layout; per-token HCA
    /// selections are unioned (the batch attention kernel enforces
    /// per-token visibility `j < pos + b + 1` itself). With
    /// `FLAG_RETURN_ALL_LOGITS` unset, only token `m - 1` is encoded
    /// (the exact v1 record); with it set, `m` consecutive records
    /// are sent in one frame.
    fn handle_batch_frame(
        stream: &mut TcpStream,
        runner: &mut Stage2Runner,
        k: usize,
        full_logits: bool,
        frame: &[u8],
        header: Header,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use beast_metal::error::MetalError;
        let m = header.m as usize;
        let t_recv = Instant::now();
        let mut hidden = vec![0.0f32; m * header.n as usize];
        let has_hc = header.flags & FLAG_HC_RESIDUAL_PRESENT != 0;
        let hc_len = if has_hc {
            m * header.hc_count as usize * header.n as usize
        } else {
            0
        };
        let mut hc_buf = vec![0.0f32; hc_len];
        let has_hca = header.flags & FLAG_HCA_STATE_PRESENT != 0;
        let mut hca_buf = HcaState::default();
        let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
        let mut pre_prev_wire = vec![0.0f32; 4 * m];
        let hdr = decode_request_batch(
            frame,
            &mut hidden,
            if has_hc { Some(&mut hc_buf) } else { None },
            if has_hca { Some(&mut hca_buf) } else { None },
            if has_pre_prev {
                Some(&mut pre_prev_wire)
            } else {
                None
            },
        )
        .map_err(|e: MetalError| e.to_string())?;
        let recv_us = t_recv.elapsed().as_micros() as u64;
        // Wire [m, 4] -> step_batch [hc, m]: weights[h * m + t].
        let mut pre_prev_in = vec![0.0f32; 4 * m];
        if has_pre_prev {
            for t in 0..m {
                for h in 0..4 {
                    pre_prev_in[h * m + t] = pre_prev_wire[t * 4 + h];
                }
            }
        }
        let mut topk_union: Vec<u32> = Vec::new();
        let mut cand_union: Vec<u32> = Vec::new();
        for rec in &hca_buf.per_token {
            for &id in &rec.topk32 {
                if !topk_union.contains(&id) {
                    topk_union.push(id);
                }
            }
            for &id in &rec.cand {
                if !cand_union.contains(&id) {
                    cand_union.push(id);
                }
            }
        }
        let hca_step = has_hca.then(|| HcaStep {
            rows: &hca_buf.comp_rows,
            comp_dim: hca_buf.comp_dim,
            topk32: &topk_union,
            cand: &cand_union,
        });
        let return_all_logits = header.flags & FLAG_RETURN_ALL_LOGITS != 0;
        let t_step = Instant::now();
        let outputs = runner
            .step_batch(
                &hidden,
                if has_hc { Some(&hc_buf) } else { None },
                hdr.position as usize,
                m,
                k,
                return_all_logits,
                hca_step.as_ref(),
                if has_pre_prev {
                    Some(&pre_prev_in)
                } else {
                    None
                },
            )
            .map_err(|e: MetalError| e.to_string())?;
        let step_us = t_step.elapsed().as_micros() as u64;
        let last = outputs.last().expect("step_batch: empty outputs");
        let t_ser = Instant::now();
        let n = if return_all_logits {
            let results: Vec<TopKResult> = outputs
                .iter()
                .map(|o| TopKResult {
                    selected_token: o.selected_token,
                    ids: o.ids.clone(),
                    logits: o.logits.clone(),
                    logprobs: o.logprobs.clone(),
                    full_logits: if full_logits {
                        o.full_logits.clone()
                    } else {
                        None
                    },
                })
                .collect();
            let mut buf = vec![
                0u8;
                HEADER_LEN
                    + m * (4
                        + k * 4 * 3
                        + if full_logits {
                            runner.config().vocab * 4
                        } else {
                            0
                        })
                    + 4
            ];
            let n = encode_response_batch(
                &mut buf,
                &results,
                hdr.seq_id,
                hdr.position,
                last.compute_us,
                0,
            )
            .map_err(|e: MetalError| e.to_string())?;
            buf.truncate(n);
            let serialize_us = t_ser.elapsed().as_micros() as u64;
            buf[52..60].copy_from_slice(&serialize_us.to_le_bytes());
            send_frame(stream, &buf)?;
            serialize_us
        } else {
            let payload = if full_logits {
                HEADER_LEN + 4 + k * 4 * 3 + runner.config().vocab * 4 + 4
            } else {
                HEADER_LEN + 4 + k * 4 * 3 + 4
            };
            let mut buf = vec![0u8; payload];
            let n = encode_response_into(
                &mut buf,
                last.selected_token,
                &last.ids,
                &last.logits,
                &last.logprobs,
                if full_logits {
                    last.full_logits.as_deref()
                } else {
                    None
                },
                hdr.seq_id,
                hdr.position,
                last.compute_us,
                0,
            )
            .map_err(|e: MetalError| e.to_string())?;
            buf.truncate(n);
            let serialize_us = t_ser.elapsed().as_micros() as u64;
            buf[52..60].copy_from_slice(&serialize_us.to_le_bytes());
            send_frame(stream, &buf)?;
            serialize_us
        };
        eprintln!(
            "beast-stage2: batch seq={} m={} pos={} recv_us={} compute_us={} serialize_us={} total_us={} attn={} router={} routed={} shared={} hc={} head={} (us) token={} kv_len={}",
            hdr.seq_id,
            m,
            hdr.position,
            recv_us,
            last.compute_us,
            n,
            recv_us + step_us + n,
            last.timing.attn_us,
            last.timing.router_us,
            last.timing.routed_us,
            last.timing.shared_us,
            last.timing.hc_us,
            last.timing.head_us,
            last.selected_token,
            runner.kv_len()
        );
        Ok(())
    }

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
            let frame = match read_frame(stream) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    eprintln!("beast-stage2: client disconnected (EOF)");
                    return Ok(());
                }
                Err(e) => return Err(e.into()),
            };
            if frame.len() < HEADER_LEN {
                return Err("short frame".into());
            }
            let header = Header::decode(&frame).map_err(|e: MetalError| e.to_string())?;
            let _ = header.dtype; // dtype validated by Header::decode
            if header.m > 1 {
                handle_batch_frame(stream, runner, k, full_logits, &frame, header)?;
                continue;
            }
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
            let has_pre_prev = header.flags & FLAG_HAS_PRE_PREV != 0;
            let mut pre_prev_buf: [f32; 4] = [0.0; 4];
            let hdr = decode_request_with_pre_prev(
                &frame,
                &mut hidden,
                if has_hc { Some(&mut hc_buf) } else { None },
                if has_hca { Some(&mut hca_buf) } else { None },
                if has_pre_prev {
                    Some(&mut pre_prev_buf)
                } else {
                    None
                },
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
                .step_with_pre_prev(
                    &hidden,
                    if has_hc { Some(&hc_buf) } else { None },
                    hdr.position as usize,
                    k,
                    full_logits,
                    hca_step.as_ref(),
                    if has_pre_prev {
                        Some(&pre_prev_buf)
                    } else {
                        None
                    },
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
                "beast-stage2: seq={} pos={} recv_us={} compute_us={} topk_us={} serialize_us={} total_us={} attn={} router={} routed={} shared={} hc={} head={} (us) token={} kv_len={}",
                hdr.seq_id,
                hdr.position,
                recv_us,
                out.compute_us,
                out.topk_us,
                serialize_us,
                recv_us + step_us + serialize_us,
                out.timing.attn_us,
                out.timing.router_us,
                out.timing.routed_us,
                out.timing.shared_us,
                out.timing.hc_us,
                out.timing.head_us,
                out.selected_token,
                runner.kv_len()
            );
        }
    }
}
