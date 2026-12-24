//! beast-native-parity — N1 oracle-parity harness (Replay 1 / Replay 2).
//!
//! Parity process (ENGINE-DESIGN.md §6):
//!   Replay 2 FIRST (fast-fail): tokenize `scripts/native/gate0-prompt.txt`
//!     (one trailing '\n' popped, common/arg.cpp:1840-1851), one 33-token
//!     prefill, then 32 dense-recompute greedy steps (--temp 0 semantics:
//!     strict `>` first-max argmax; --ignore-eos = -inf EOG bias,
//!     common/common.cpp:1826-1839). Emits the diag JSON + the greedy text
//!     (prompt + detokenized generation — the golden-completion.txt shape).
//!   Replay 1 after: the 2048 input_tokens of the frozen gate0 capture
//!     (`artifacts/native/gate0/diag-bench.json`), single full prefill
//!     (positions 0..N-1), diag JSON out.
//!
//! Both emit the LLAMA_BEAST_DIAG schema (engine::DiagCapture) that
//! `beast-check oracle` consumes. Comparison itself is done by that gate
//! (declared tolerances: score_delta_max 1e-2, topk_overlap_min 0.9).
//!
//! Exit codes: 0 = ran (or graceful SKIP when the model is absent);
//!             2 = usage / IO / model-load / NOT-WIRED agent error.
//!
//! NOTE: attention (Agent A) + engram inject (Agent B) are wired via
//! `engine::SublayerBackend`: both replays run against
//! `beast_native::wired::WiredBackend` (the integration adapter over
//! `crate::attention::build_attention41` + the D1 engram gather /
//! `engram_inject::engram_inject`). `engine::UnwiredBackend` remains as the
//! fail-loud placeholder for unwired test harnesses.

use std::path::{Path, PathBuf};
use std::time::Instant;

use beast_native::engine::{
    apply_eog_bias, diag_from_logits, greedy_argmax, run_forward, run_forward_at, Engine,
    EngineError, DIAG_TOPK_K,
};
use beast_native::wired::WiredBackend;
use clap::{Parser, Subcommand};

/// Default model dir (overridable: BEAST_NATIVE_MODEL_DIR env or --model-dir).
const DEFAULT_MODEL_DIR: &str = r"C:\Beast\models\DeepSeek-1214\UD-IQ2_XXS";

fn default_table() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/native/deepseek41-tensors.json")
}

fn model_dir(arg: &Option<PathBuf>) -> PathBuf {
    if let Some(p) = arg {
        return p.clone();
    }
    match std::env::var("BEAST_NATIVE_MODEL_DIR") {
        Ok(d) if !d.is_empty() => PathBuf::from(d),
        _ => PathBuf::from(DEFAULT_MODEL_DIR),
    }
}

fn default_node() -> String {
    std::env::var("COMPUTERNAME").unwrap_or_else(|_| "native".into())
}

#[derive(Parser)]
#[command(
    name = "beast-native-parity",
    about = "N1 oracle-parity replays (beast-native)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Replay 1: forward the diag-bench input_tokens (single full prefill),
    /// emit the diag capture for `beast-check oracle`.
    Replay1 {
        /// Frozen oracle capture (reads its input_tokens; e.g.
        /// artifacts/native/gate0/diag-bench.json).
        #[arg(long)]
        diag: PathBuf,
        /// Output diag JSON (default: stdout).
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        table: Option<PathBuf>,
        /// Diag node id (default: COMPUTERNAME).
        #[arg(long)]
        node: Option<String>,
        /// Dev iteration: use only the FIRST N input tokens (D10 prefix runs;
        /// the oracle comparison then does not apply).
        #[arg(long)]
        max_tokens: Option<usize>,
        /// N3-C: force N GPU-resident dense layers (bypasses the WDDM budget
        /// query; env mirror: BEAST_NATIVE_GPU_DENSE_LAYERS).
        #[arg(long)]
        gpu_dense_layers: Option<usize>,
        /// Opt-in FAST kernel pack (investigation/benchmark mode): selects
        /// the fast reorder-tolerant CUDA pack instead of the bit-exact
        /// DEFAULT (the fast pack failed the G1v2 end-to-end gate as a
        /// default on 2026-12-22). Env mirror: BEAST_NATIVE_FAST_KERNELS.
        #[arg(long)]
        fast_kernels: bool,
        /// N3-2 Step 3: routed-expert slab capacity in GiB (default 32;
        /// env mirror: BEAST_NATIVE_SLAB_GB; BEAST_NATIVE_NO_SLAB=1 disables).
        #[arg(long)]
        slab_gb: Option<usize>,
        /// Cross-check the tensor table against live shard headers.
        #[arg(long)]
        validate: bool,
    },
    /// Replay 2: golden prompt prefill + N greedy steps (dense recompute),
    /// emit diag JSON + greedy text.
    Replay2 {
        /// Prompt file (e.g. scripts/native/gate0-prompt.txt).
        #[arg(long)]
        prompt: PathBuf,
        /// Greedy steps (gate0: 32).
        #[arg(long, default_value_t = 32)]
        gen: usize,
        /// --ignore-eos parity: -inf bias on all EOG ids (gate0 flag set).
        #[arg(long)]
        ignore_eos: bool,
        /// N2-1 incremental decode: 1 dense prefill + N single-token
        /// append-only steps (bit-identical logits to the dense path; the
        /// dense path stays the default).
        #[arg(long)]
        incr: bool,
        /// Append every forward's raw logits (f32 LE, n_vocab per forward:
        /// prefill + each step) to this file — byte-compare dense vs
        /// incremental runs to PROVE delta 0.0.
        #[arg(long)]
        dump_logits: Option<PathBuf>,
        /// Output diag JSON (default: stdout).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Output greedy text: prompt + detokenized generation (default:
        /// stdout). This is the file `beast-check oracle --native-text`
        /// consumes against golden-completion.txt.
        #[arg(long)]
        out_text: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        table: Option<PathBuf>,
        #[arg(long)]
        node: Option<String>,
        /// N3-C: force N GPU-resident dense layers (bypasses the WDDM budget
        /// query; env mirror: BEAST_NATIVE_GPU_DENSE_LAYERS).
        #[arg(long)]
        gpu_dense_layers: Option<usize>,
        /// Opt-in FAST kernel pack (investigation/benchmark mode): selects
        /// the fast reorder-tolerant CUDA pack instead of the bit-exact
        /// DEFAULT (the fast pack failed the G1v2 end-to-end gate as a
        /// default on 2026-12-22). Env mirror: BEAST_NATIVE_FAST_KERNELS.
        #[arg(long)]
        fast_kernels: bool,
        /// N3-2 Step 3: routed-expert slab capacity in GiB (default 32;
        /// env mirror: BEAST_NATIVE_SLAB_GB; BEAST_NATIVE_NO_SLAB=1 disables).
        #[arg(long)]
        slab_gb: Option<usize>,
        #[arg(long)]
        validate: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    let code = match cli.cmd {
        Cmd::Replay1 {
            diag,
            out,
            model_dir: md,
            table,
            node,
            max_tokens,
            gpu_dense_layers,
            fast_kernels,
            slab_gb,
            validate,
        } => {
            if fast_kernels {
                select_fast_kernels_pack();
            }
            replay1(
                &diag,
                out.as_deref(),
                &md,
                table.as_deref(),
                node,
                max_tokens,
                gpu_dense_layers,
                slab_gb,
                validate,
            )
        }
        Cmd::Replay2 {
            prompt,
            gen,
            ignore_eos,
            incr,
            dump_logits,
            out,
            out_text,
            model_dir: md,
            table,
            node,
            gpu_dense_layers,
            fast_kernels,
            slab_gb,
            validate,
        } => {
            if fast_kernels {
                select_fast_kernels_pack();
            }
            replay2(
                &prompt,
                gen,
                ignore_eos,
                incr,
                dump_logits.as_deref(),
                out.as_deref(),
                out_text.as_deref(),
                &md,
                table.as_deref(),
                node,
                gpu_dense_layers,
                slab_gb,
                validate,
            )
        }
    };
    std::process::exit(code);
}

/// Opt-in FAST kernel pack (N3-1 Step 2 owner decision 2026-12-22): select
/// the fast reorder-tolerant CUDA pack process-wide (BEAST_NATIVE_FAST_KERNELS
/// is honoured inside gpu::attach; this flag is the direct CLI selection).
/// The DEFAULT (no flag) is the bit-exact pack — the A728EC0B... anchor.
fn select_fast_kernels_pack() {
    beast_ffi::cuda::set_bit_exact(false);
    eprintln!(
        "gpu-dense: --fast-kernels selected (investigation/benchmark: fast reorder-tolerant pack; FAILED G1v2 end-to-end as default 2026-12-22)"
    );
}

/// Graceful skip: model absent → message + exit 0 (model-less CI machines).
fn model_absent(dir: &Path) -> bool {
    !dir.exists()
}

fn report_err(e: &EngineError) -> i32 {
    match e {
        EngineError::NotWired(msg) => {
            eprintln!("beast-native-parity: agent module not integrated: {msg}");
            eprintln!("  (TODO(integration): implement engine::SublayerBackend over");
            eprintln!(
                "   crate::attention (Agent A) + engram inject (Agent B), then pass it here)"
            );
            2
        }
        other => {
            eprintln!("beast-native-parity: {other}");
            2
        }
    }
}

fn write_out(path: Option<&Path>, text: &str) -> std::io::Result<()> {
    match path {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).ok();
                }
            }
            std::fs::write(p, text)
        }
        None => {
            println!("{text}");
            Ok(())
        }
    }
}

fn load_engine(
    md: &Option<PathBuf>,
    table: Option<&Path>,
    validate: bool,
) -> Result<Engine, EngineError> {
    let dir = model_dir(md);
    let tp = table.map(|p| p.to_path_buf()).unwrap_or_else(default_table);
    if model_absent(&dir) || !tp.exists() {
        return Err(EngineError::Shape(format!(
            "model/table absent (dir {}, table {})",
            dir.display(),
            tp.display()
        )));
    }
    Ok(Engine::load(&dir, &tp, validate)?)
}

/// The integration adapter (attention Agent A + engram inject Agent B) for
/// `run_forward`. Owns a dedicated shard handle for the engram table's
/// offset preads (wired.rs gap-2 solution (b)).
fn build_backend(md: &Option<PathBuf>, table: Option<&Path>) -> Result<WiredBackend, EngineError> {
    let dir = model_dir(md);
    let tp = table.map(|p| p.to_path_buf()).unwrap_or_else(default_table);
    WiredBackend::for_model(&dir, &tp)
}

// ------------------------------------------------------- N2-2 Step 2 (GPU)

/// nvidia-smi VRAM line (used/total-free) for the G2-d before/after log.
fn nvidia_smi_vram() -> String {
    match std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader",
        ])
        .output()
    {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "nvidia-smi unavailable".into(),
    }
}

/// Attach the resident GPU dense stack (unless BEAST_NATIVE_NO_GPU_DENSE) and
/// log the budget decision + nvidia-smi before/after (owner G2-d requirement).
/// `force_layers`: the `--gpu-dense-layers` CLI override, or the
/// BEAST_NATIVE_GPU_DENSE_LAYERS env mirror when the flag is absent (N3-C).
fn attach_gpu(eng: &mut Engine, force_layers: Option<usize>) {
    if beast_native::gpu::disabled_by_env() {
        eprintln!("gpu-dense: OFF (BEAST_NATIVE_NO_GPU_DENSE) — CPU dense path");
        return;
    }
    let force = force_layers.or_else(beast_native::gpu::layers_override_from_env);
    eprintln!("gpu-dense: nvidia-smi before init: {}", nvidia_smi_vram());
    match eng.attach_gpu_dense(force) {
        Ok(r) => {
            let gib = (1u64 << 30) as f64;
            eprintln!(
                "gpu-dense: n_gpu_dense_layers={}/{} output_pinned={} tensors_uploaded={} bytes_pinned={:.3} GiB spilled_layers={} headroom={:.2} GiB cuda-free {:.0} -> {:.0} MiB{}{}",
                r.n_gpu_dense_layers,
                r.n_layers_total,
                r.output_pinned,
                r.tensors_uploaded,
                r.bytes_pinned as f64 / gib,
                r.spilled_layers,
                r.headroom as f64 / gib,
                r.vram_free_before as f64 / 1048576.0,
                r.vram_free_after as f64 / 1048576.0,
                if r.forced_layers { " FORCED" } else { "" },
                if r.shrunk_after_upload {
                    " SHRUNK-after-upload (post-upload free was below the scratch reserve)"
                } else {
                    ""
                },
            );
            eprintln!("gpu-dense: nvidia-smi after init: {}", nvidia_smi_vram());
        }
        Err(e) => eprintln!("gpu-dense: unavailable ({e}) — CPU dense path"),
    }
    if std::env::var_os("BEAST_NATIVE_GPU_STATS").is_some() {
        beast_ffi::cuda_reset_gpu_stats();
    }
}

/// N3-2 Step 3: attach the routed-expert slab (failure degrades to the
/// Direct I/O batch path — never fail a run on slab construction).
fn attach_slab(eng: &mut Engine, slab_gb: Option<usize>) {
    if let Err(e) = eng.attach_slab(slab_gb) {
        eprintln!("slab: attach failed ({e}) — Direct I/O batch expert path");
    }
}

/// End-of-run slab telemetry (hits/misses/promotions/evictions/hit_rate/
/// occupancy), when a slab was attached.
fn dump_slab_stats(eng: &Engine) {
    if let Some(s) = eng.slab_stats() {
        eprintln!(
            "slab-stats: hits={} misses={} loads={} prefetch_loads={} promotions={} evictions={} bytes_loaded={} hit_rate={:.4} resident_entries={} resident_bytes={} allocated_bytes={} capacity_bytes={}",
            s.hits,
            s.misses,
            s.loads,
            s.prefetch_loads,
            s.promotions,
            s.evictions,
            s.bytes_loaded,
            eng.slab.as_ref().map(|st| st.slab.hit_rate()).unwrap_or(0.0),
            s.resident_entries,
            s.resident_bytes,
            s.allocated_bytes,
            eng.slab.as_ref().map(|st| st.slab.capacity_bytes()).unwrap_or(0),
        );
    }
}

/// Dump the CUDA phase counters + engine ms/forward split (BEAST_NATIVE_GPU_STATS).
fn dump_gpu_stats() {
    if std::env::var_os("BEAST_NATIVE_GPU_STATS").is_none() {
        return;
    }
    let s = beast_ffi::cuda_gpu_stats();
    let n = s.calls.max(1) as f64;
    eprintln!(
        "gpu-stats: cuda gemv calls={} avg h2d={:.1}us quant={:.1}us gemv={:.1}us d2h={:.1}us | upload {:.2}s, h2d {:.0} MiB d2h {:.0} MiB total",
        s.calls,
        s.h2d_ns as f64 / n / 1e3,
        s.quant_ns as f64 / n / 1e3,
        s.gemv_ns as f64 / n / 1e3,
        s.d2h_ns as f64 / n / 1e3,
        s.upload_ns as f64 / 1e9,
        s.h2d_bytes as f64 / 1048576.0,
        s.d2h_bytes as f64 / 1048576.0,
    );
    if s.blocks > 0 {
        let nb = s.blocks as f64;
        eprintln!(
            "gpu-stats: fused blocks={} syncs={} avg block={:.1}us avg syncs/block={:.2}",
            s.blocks,
            s.syncs,
            s.block_ns as f64 / nb / 1e3,
            s.syncs as f64 / nb,
        );
    }
    beast_native::gpu::dump_phases();
}

#[allow(clippy::too_many_arguments)] // CLI flag bundle (parsed by clap)
fn replay1(
    diag_in: &Path,
    out: Option<&Path>,
    md: &Option<PathBuf>,
    table: Option<&Path>,
    node: Option<String>,
    max_tokens: Option<usize>,
    gpu_dense_layers: Option<usize>,
    slab_gb: Option<usize>,
    validate: bool,
) -> i32 {
    let dir = model_dir(md);
    let tp = table.map(|p| p.to_path_buf()).unwrap_or_else(default_table);
    if model_absent(&dir) {
        eprintln!("SKIP: model dir absent {}", dir.display());
        return 0;
    }
    if !tp.exists() {
        eprintln!("SKIP: tensor table absent {}", tp.display());
        return 0;
    }

    // input tokens from the frozen capture
    let text = match std::fs::read_to_string(diag_in) {
        Ok(t) => t,
        Err(e) => {
            eprintln!(
                "beast-native-parity: cannot read {}: {e}",
                diag_in.display()
            );
            return 2;
        }
    };
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!(
                "beast-native-parity: cannot parse {}: {e}",
                diag_in.display()
            );
            return 2;
        }
    };
    let mut tokens: Vec<u32> = match v["input_tokens"].as_array() {
        Some(a) => a
            .iter()
            .filter_map(|x| x.as_i64())
            .map(|x| x as u32)
            .collect(),
        None => {
            eprintln!(
                "beast-native-parity: {} has no input_tokens array",
                diag_in.display()
            );
            return 2;
        }
    };
    let full_len = tokens.len();
    if let Some(n) = max_tokens {
        tokens.truncate(n);
    }
    eprintln!(
        "replay1: {} input tokens (capture {})",
        tokens.len(),
        full_len
    );

    let mut eng = match load_engine(md, table, validate) {
        Ok(e) => e,
        Err(e) => return report_err(&e),
    };
    attach_gpu(&mut eng, gpu_dense_layers);
    attach_slab(&mut eng, slab_gb);
    let mut backend = match build_backend(md, table) {
        Ok(b) => b,
        Err(e) => return report_err(&e),
    };
    let hp = eng.model.hparams.clone();
    let node = node.unwrap_or_else(default_node);

    let t0 = Instant::now();
    let logits = match run_forward(&mut eng, &tokens, &mut backend) {
        Ok(l) => l,
        Err(e) => return report_err(&e),
    };
    // timing check (ENGINE-DESIGN.md §6.2): wall time of the prefill pass
    eprintln!("replay1: prefill wall {:.1}s", t0.elapsed().as_secs_f64());
    dump_gpu_stats();
    dump_slab_stats(&eng);

    let cap = diag_from_logits(&node, &tokens, &logits, hp.eos_id, DIAG_TOPK_K);
    let json = serde_json::to_string_pretty(&cap.to_json()).expect("serialize diag");
    match write_out(out, &json) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("beast-native-parity: write failed: {e}");
            2
        }
    }
}

#[allow(clippy::too_many_arguments)] // CLI flag bundle (parsed by clap)
fn replay2(
    prompt_path: &Path,
    gen_count: usize,
    ignore_eos: bool,
    incr: bool,
    dump_logits: Option<&Path>,
    out: Option<&Path>,
    out_text: Option<&Path>,
    md: &Option<PathBuf>,
    table: Option<&Path>,
    node: Option<String>,
    gpu_dense_layers: Option<usize>,
    slab_gb: Option<usize>,
    validate: bool,
) -> i32 {
    let dir = model_dir(md);
    let tp = table.map(|p| p.to_path_buf()).unwrap_or_else(default_table);
    if model_absent(&dir) {
        eprintln!("SKIP: model dir absent {}", dir.display());
        return 0;
    }
    if !tp.exists() {
        eprintln!("SKIP: tensor table absent {}", tp.display());
        return 0;
    }

    // prompt: read whole, pop EXACTLY ONE trailing '\n' (common/arg.cpp:1840-1851)
    let mut prompt = match std::fs::read_to_string(prompt_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!(
                "beast-native-parity: cannot read {}: {e}",
                prompt_path.display()
            );
            return 2;
        }
    };
    if prompt.ends_with('\n') {
        prompt.pop();
    }

    let mut eng = match load_engine(md, table, validate) {
        Ok(e) => e,
        Err(e) => return report_err(&e),
    };
    attach_gpu(&mut eng, gpu_dense_layers);
    attach_slab(&mut eng, slab_gb);
    let tok = match eng.tokenizer() {
        Ok(t) => t,
        Err(e) => return report_err(&e),
    };
    let mut backend = match build_backend(md, table) {
        Ok(b) => b,
        Err(e) => return report_err(&e),
    };
    let hp = eng.model.hparams.clone();
    let node = node.unwrap_or_else(default_node);

    // -f path tokenization: parse_special=true (common/arg.cpp:1402), no BOS/EOS
    let mut tokens = tok.encode_with(&prompt, false, true);
    if tokens.len() != 33 {
        eprintln!(
            "replay2: WARNING: prompt tokenized to {} tokens (gate0 expects 33)",
            tokens.len()
        );
    }
    eprintln!(
        "replay2: {} prompt tokens, gen {gen_count}, ignore_eos {ignore_eos}, mode {}",
        tokens.len(),
        if incr { "incremental" } else { "dense" }
    );

    // N2-1: incremental mode keeps the backend state persistent across
    // forwards (dense prefill first, then append-only single-token steps).
    backend.set_streaming(incr);

    // raw logits dump (f32 LE, appended per forward) — byte-compare dense vs
    // incremental runs to prove delta exactly 0.0.
    let dump = |logits: &[f32]| -> std::io::Result<()> {
        use std::io::Write;
        let Some(p) = dump_logits else {
            return Ok(());
        };
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)?;
        for &v in logits {
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    };

    // first prefill: its final-position logits predict token #1 and feed the
    // diag capture (llama-bench.cpp:2186-2199 semantics)
    let t0 = Instant::now();
    let logits0 = match run_forward(&mut eng, &tokens, &mut backend) {
        Ok(l) => l,
        Err(e) => return report_err(&e),
    };
    let prefill_s = t0.elapsed().as_secs_f64();
    eprintln!("replay2: prefill wall {prefill_s:.1}s (timing check, ENGINE-DESIGN.md §6.2)");
    if let Err(e) = dump(&logits0) {
        eprintln!("replay2: logits dump failed: {e}");
        return 2;
    }
    let mut cap = diag_from_logits(&node, &tokens, &logits0, hp.eos_id, DIAG_TOPK_K);

    // greedy decode. DENSE: full-sequence recompute per step (step 0
    // redundantly re-derives the prefill logits). INCREMENTAL: step 0 reuses
    // the prefill logits; every later step runs ONE single-token forward on
    // the just-appended token at its position (bit-identical logits — see
    // engine::run_forward_at / attention::build_attention41_step).
    let mut gen_ids: Vec<u32> = Vec::with_capacity(gen_count);
    let mut pending: Option<Vec<f32>> = if incr { Some(logits0) } else { None };
    // N3-1 Step 3: STEP-ONLY phase split (the dump_phases averages mix the
    // nt>1 prefill forward in; the dense ms/tok target is the nt=1 decode
    // step). Snapshot around the step loop; forwards counted below.
    let ph0 = beast_native::gpu::phase_snapshot();
    let cs0 = beast_ffi::cuda_gpu_stats();
    let t_steps = Instant::now();
    let mut step_forwards = 0usize;
    for step in 0..gen_count {
        let logits = match pending.take() {
            Some(l) => l,
            None => {
                step_forwards += 1;
                let r = if incr {
                    let p = tokens.len() as i64 - 1;
                    let tok = tokens[p as usize];
                    run_forward_at(&mut eng, &[tok], &[p], &mut backend)
                } else {
                    run_forward(&mut eng, &tokens, &mut backend)
                };
                match r {
                    Ok(l) => l,
                    Err(e) => return report_err(&e),
                }
            }
        };
        if let Err(e) = dump(&logits) {
            eprintln!("replay2: logits dump failed: {e}");
            return 2;
        }
        let mut logits = logits;
        if ignore_eos {
            apply_eog_bias(&mut logits, |i| tok.is_eog(i as u32));
        }
        let next = greedy_argmax(&logits) as u32;
        if !ignore_eos && tok.is_eog(next) {
            eprintln!("replay2: EOG at step {step} — stopping");
            break;
        }
        tokens.push(next);
        gen_ids.push(next);
        if step == 0 {
            // fast-fail hook (ENGINE-DESIGN.md §6.1): token #1 must equal
            // golden-completion.txt[0..first-token]; text compare happens in
            // `beast-check oracle --golden-text/--native-text`.
            eprintln!("replay2: token #1 = {next}");
        }
    }
    let steps_wall = t_steps.elapsed().as_secs_f64();
    let ph1 = beast_native::gpu::phase_snapshot();
    let cs1 = beast_ffi::cuda_gpu_stats();
    if step_forwards > 0 {
        let n = step_forwards as f64;
        let d = |a: u64, b: u64| (b.saturating_sub(a)) as f64 / n / 1e6;
        eprintln!(
            "replay2: steps wall {:.3}s over {step_forwards} forward(s) = {:.1} ms/tok",
            steps_wall,
            steps_wall * 1e3 / n
        );
        eprintln!(
            "replay2: steps phases ms/tok: total {:.1} | dense(total-routed) {:.1} | routed {:.1} | attn {:.1} | ffn {:.1} | hc {:.1} | head {:.1}",
            d(ph0.total_ns, ph1.total_ns),
            d(ph0.total_ns, ph1.total_ns) - d(ph0.ffn_routed_ns, ph1.ffn_routed_ns),
            d(ph0.ffn_routed_ns, ph1.ffn_routed_ns),
            d(ph0.attn_ns, ph1.attn_ns),
            d(ph0.ffn_ns, ph1.ffn_ns),
            d(ph0.hc_ns, ph1.hc_ns),
            d(ph0.head_ns, ph1.head_ns),
        );
        // N3-2 three-way split: routed (above) / spilled CPU dense /
        // GPU dense (residual of total after routed + CPU dense + non-dense
        // host phases attn/hc/head/ffn-overhead approx — reported as
        // total - routed - dense_cpu for the dense budget split).
        eprintln!(
            "replay2: steps dense-split ms/tok: routed {:.1} | cpu_dense {:.1} | gpu_dense_residual {:.1}",
            d(ph0.ffn_routed_ns, ph1.ffn_routed_ns),
            d(ph0.dense_cpu_ns, ph1.dense_cpu_ns),
            d(ph0.total_ns, ph1.total_ns)
                - d(ph0.ffn_routed_ns, ph1.ffn_routed_ns)
                - d(ph0.dense_cpu_ns, ph1.dense_cpu_ns),
        );
        // S3-c: per-step CUDA-side counters (the sync-elimination evidence).
        let c = |a: u64, b: u64| b.saturating_sub(a);
        eprintln!(
            "replay2: steps cuda/tok: gemv_calls {:.0} h2d {:.2} MiB d2h {:.2} MiB | h2d {:.2} quant {:.2} gemv {:.2} d2h {:.2} ms | blocks {:.0} syncs {:.0} block {:.2} ms",
            c(cs0.calls, cs1.calls) as f64 / n,
            c(cs0.h2d_bytes, cs1.h2d_bytes) as f64 / n / 1048576.0,
            c(cs0.d2h_bytes, cs1.d2h_bytes) as f64 / n / 1048576.0,
            c(cs0.h2d_ns, cs1.h2d_ns) as f64 / n / 1e6,
            c(cs0.quant_ns, cs1.quant_ns) as f64 / n / 1e6,
            c(cs0.gemv_ns, cs1.gemv_ns) as f64 / n / 1e6,
            c(cs0.d2h_ns, cs1.d2h_ns) as f64 / n / 1e6,
            c(cs0.blocks, cs1.blocks) as f64 / n,
            c(cs0.syncs, cs1.syncs) as f64 / n,
            c(cs0.block_ns, cs1.block_ns) as f64 / n / 1e6,
        );
    }
    let greedy: Vec<i32> = gen_ids.iter().map(|&t| t as i32).collect();
    cap = cap.with_greedy(greedy);

    // greedy TEXT: prompt (newline popped) + detokenized generation — the
    // golden-completion.txt shape (prompt echo + completion, -no-cnv)
    let text = format!("{}{}", prompt, tok.decode(&gen_ids, false));
    if let Err(e) = write_out(out_text, &text) {
        eprintln!("beast-native-parity: text write failed: {e}");
        return 2;
    }
    dump_gpu_stats();
    dump_slab_stats(&eng);

    let json = serde_json::to_string_pretty(&cap.to_json()).expect("serialize diag");
    match write_out(out, &json) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("beast-native-parity: write failed: {e}");
            2
        }
    }
}
