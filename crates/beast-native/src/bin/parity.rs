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
        /// Slab capacity in GiB (alias, higher precedence than --slab-gb;
        /// env mirror: BEAST_SLAB_GIB; default 32 GiB unchanged).
        #[arg(long)]
        slab_gib: Option<usize>,
        /// N3-3 Step 1: KV storage dtype — fp16 (default, bit-exact) |
        /// fp8 (E4M3) | fp4 (E2M1, RoPE-protected). Env mirror:
        /// BEAST_NATIVE_KV_DTYPE.
        #[arg(long)]
        kv_dtype: Option<String>,
        /// N3-3 Step 3: KV-snapshot cache dir (default: BEAST_NATIVE_KV_SNAPSHOT_DIR
        /// else temp_dir()/beast-kv-cache). Replay 1 is dense recompute, so
        /// snapshots are not used there (accepted for CLI symmetry).
        #[arg(long)]
        kv_snapshot_dir: Option<PathBuf>,
        /// Disable KV snapshots (env mirror: BEAST_NATIVE_NO_KV_SNAPSHOT=1).
        #[arg(long)]
        no_kv_snapshot: bool,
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
        /// Slab capacity in GiB (alias, higher precedence than --slab-gb;
        /// env mirror: BEAST_SLAB_GIB; default 32 GiB unchanged).
        #[arg(long)]
        slab_gib: Option<usize>,
        /// N3-3 Step 1: KV storage dtype — fp16 (default, bit-exact) |
        /// fp8 (E4M3) | fp4 (E2M1, RoPE-protected). Env mirror:
        /// BEAST_NATIVE_KV_DTYPE.
        #[arg(long)]
        kv_dtype: Option<String>,
        /// N3-3 Step 3: KV-snapshot cache dir (default: BEAST_NATIVE_KV_SNAPSHOT_DIR
        /// else temp_dir()/beast-kv-cache). Used with --incr only: save after
        /// the dense prefill, warm-restore (skip prefill) on the next run.
        #[arg(long)]
        kv_snapshot_dir: Option<PathBuf>,
        /// Disable KV snapshots (env mirror: BEAST_NATIVE_NO_KV_SNAPSHOT=1).
        #[arg(long)]
        no_kv_snapshot: bool,
        #[arg(long)]
        validate: bool,
        /// N3-4 Step 1: Stage-2 server address (HOST:PORT, e.g.
        /// 192.0.2.10:7701). When set, L0..start_layer run locally
        /// per-token and L33..39 + head run on beast-stage2; when
        /// omitted, execution is 100% local (SHA-exact default).
        #[arg(long)]
        stage2_addr: Option<String>,
        /// Stage-2 entry layer (default 33; only 33 supported).
        #[arg(long, default_value_t = 33)]
        stage2_start_layer: usize,
        /// N3-4 bisect diagnostic (local only): capture the Stage-1 payload
        /// at pos 0 plus local reference vectors (L33 attention/FFN,
        /// L34..L39 outputs, output_norm, output.weight top-20 + argmax)
        /// into this binary dump file and exit. Requires a single-token
        /// prompt; mutually exclusive with --stage2-addr.
        #[arg(long)]
        stage2_bisect_pos0: Option<PathBuf>,
        /// Chunked Stage-1 prefill (Pass 1): compute L0..start_layer in
        /// batches of N prompt tokens via `forward_stage1_batch`, then
        /// ship each captured payload nt=1 on the wire. Default 128;
        /// 1 forces the legacy per-token `run_forward_at_stage2` path.
        /// No effect without --stage2-addr.
        #[arg(long, default_value_t = 128)]
        prefill_chunk: usize,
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
            slab_gib,
            kv_dtype,
            kv_snapshot_dir,
            no_kv_snapshot,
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
                slab_gib,
                kv_dtype,
                validate,
                kv_snapshot_dir,
                no_kv_snapshot,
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
            slab_gib,
            kv_dtype,
            kv_snapshot_dir,
            no_kv_snapshot,
            validate,
            stage2_addr,
            stage2_start_layer,
            stage2_bisect_pos0,
            prefill_chunk,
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
                slab_gib,
                kv_dtype,
                validate,
                kv_snapshot_dir,
                no_kv_snapshot,
                stage2_addr.as_deref(),
                stage2_start_layer,
                stage2_bisect_pos0.as_deref(),
                prefill_chunk,
            )
        }
    };
    std::process::exit(code);
}

/// Resolve `--kv-dtype` (flag wins) or `BEAST_NATIVE_KV_DTYPE`; default
/// fp16. Unknown values are a usage error (exit 2), never a silent fallback.
fn resolve_kv_dtype(arg: &Option<String>) -> Result<beast_native::quant::KvDtype, i32> {
    let raw = arg.clone().or_else(|| {
        std::env::var("BEAST_NATIVE_KV_DTYPE")
            .ok()
            .filter(|s| !s.is_empty())
    });
    match raw {
        None => Ok(beast_native::quant::KvDtype::Fp16),
        Some(s) => match beast_native::quant::KvDtype::from_name(&s) {
            Some(dt) => Ok(dt),
            None => {
                eprintln!("beast-native-parity: --kv-dtype {s:?}: expected fp16|fp8|fp4");
                Err(2)
            }
        },
    }
}

/// N3-3 Step 3: model/hparams/kv-dtype digest for KV snapshots — hparams
/// plus shard layout identity from the tensor table (shards, tensor count,
/// total bytes, model-dir leaf name; never a full path).
fn kv_digest(eng: &Engine, dt: beast_native::quant::KvDtype) -> u64 {
    let t = &eng.model.table;
    let leaf = eng
        .model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    beast_native::kv_snapshot::digest(
        &eng.model.hparams,
        dt,
        &format!(
            "{}|{}|{}|{}",
            t.shards.join(","),
            t.n_tensors,
            t.total_tensor_bytes,
            leaf
        ),
    )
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
/// `layer_limit`: exclusive layer scope for split mode
/// (`Some(stage2_start_layer)` — L>=limit + `output.weight` never upload);
/// `None` = unscoped full-forward attach.
fn attach_gpu(eng: &mut Engine, force_layers: Option<usize>, layer_limit: Option<usize>) {
    if beast_native::gpu::disabled_by_env() {
        eprintln!("gpu-dense: OFF (BEAST_NATIVE_NO_GPU_DENSE) — CPU dense path");
        return;
    }
    let force = force_layers.or_else(beast_native::gpu::layers_override_from_env);
    eprintln!("gpu-dense: nvidia-smi before init: {}", nvidia_smi_vram());
    match eng.attach_gpu_dense_limited(force, layer_limit) {
        Ok(r) => {
            let gib = (1u64 << 30) as f64;
            eprintln!(
                "gpu-dense: n_gpu_dense_layers={}/{} output_pinned={} tensors_uploaded={} bytes_pinned={:.3} GiB spilled_layers={} headroom={:.2} GiB cuda-free {:.0} -> {:.0} MiB{}{}{}",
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
                match r.layer_limit {
                    Some(lim) => format!(" L{lim}-only (Stage-2 owns L{lim}.. + head)"),
                    None => String::new(),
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
fn attach_slab(eng: &mut Engine, slab_gib: Option<usize>, slab_gb: Option<usize>) {
    if let Err(e) = eng.attach_slab(slab_gib, slab_gb) {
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
    if let Some(p) = eng.prefetch_stats() {
        eprintln!(
            "prefetch-stats: submitted={} completed={} dropped={} taken={} staging_evicted={} staging_entries={} staging_bytes={}",
            p.submitted,
            p.completed,
            p.dropped,
            p.taken,
            p.staging_evicted,
            p.staging_entries,
            p.staging_bytes
        );
    }
    if let Some(g) = eng.pregate_stats() {
        let rate = if g.predicted == 0 {
            0.0
        } else {
            g.hit as f64 / g.predicted as f64
        };
        eprintln!(
            "pregate-stats: predicted={} hit={} hit_rate={:.4} submitted_keys={} staged_used={}",
            g.predicted, g.hit, rate, g.submitted, g.staged_used
        );
    }
}

/// Stage-1 per-bucket breakdown (default summary, always on): phase
/// deltas divided by the actual forward count between two snapshots
/// (split mode records TOTAL/forwards at the Stage-1 boundary, so this
/// is a true ms/tok there too). The top-level buckets partition total:
/// `total = gpu_dense_residual + cpu_spilled_dense + routed`, where
/// `gpu_dense_residual = total - routed - cpu_spilled_dense` (GPU
/// dense + attn/HC/head host overhead, same definition as the
/// dense-split line) and `cpu_spilled_dense` is PHASE_DENSE_CPU.
/// `router`, `slab_wait`, `cpu_moe_compute`, `pregate` are sub-buckets
/// (slab_wait + cpu_moe_compute decompose `routed`) — annotations,
/// not additional terms.
fn print_stage1_breakdown(
    ph0: &beast_native::gpu::PhaseSnapshot,
    ph1: &beast_native::gpu::PhaseSnapshot,
) {
    // Per-TOKEN denominator (chunked prefill: one forward = many tokens).
    let tokens = ph1.tokens.saturating_sub(ph0.tokens);
    let denom = if tokens > 0 {
        tokens as f64
    } else {
        ph1.forwards.saturating_sub(ph0.forwards).max(1) as f64
    };
    let d = |a: u64, b: u64| (b.saturating_sub(a)) as f64 / denom / 1e6;
    let total = d(ph0.total_ns, ph1.total_ns);
    let routed = d(ph0.ffn_routed_ns, ph1.ffn_routed_ns);
    let cpu_dense = d(ph0.dense_cpu_ns, ph1.dense_cpu_ns);
    let gpu_dense_cuda = d(ph0.cuda_stream_ns, ph1.cuda_stream_ns);
    let attn_compute = d(ph0.attn_compute_ns, ph1.attn_compute_ns);
    let engram = d(ph0.engram_ns, ph1.engram_ns);
    let gpu_resid = total - routed - cpu_dense;
    let other = gpu_resid
        - (gpu_dense_cuda
            + d(ph0.attn_glue_ns, ph1.attn_glue_ns)
            + attn_compute
            + d(ph0.hc_norms_ns, ph1.hc_norms_ns)
            + d(ph0.shexp_ns, ph1.shexp_ns)
            + engram);
    eprintln!(
        "stage1-breakdown ms/tok ({} tokens): total {:.1} | gpu_dense_cuda {:.1} | attn_compute {:.1} | slab_wait {:.1} | cpu_moe_compute {:.1} | engram/other {:.1} | gpu_dense_residual {:.1} | cpu_spilled_dense {:.1} | router {:.1} | pregate {:.1} | routed {:.1}",
        tokens,
        total,
        gpu_dense_cuda,
        attn_compute,
        d(ph0.slab_wait_ns, ph1.slab_wait_ns),
        d(ph0.moe_compute_ns, ph1.moe_compute_ns),
        engram + other,
        gpu_resid,
        cpu_dense,
        d(ph0.router_ns, ph1.router_ns),
        d(ph0.pregate_ns, ph1.pregate_ns),
        routed,
    );
    // Sub-decomposition of gpu_dense_residual: cuda_stream (dense-stream
    // run/fetch host time incl. GPU compute + sync), attn_glue (host
    // norms/rope/attend/indexer/comp pooling), hc_norms (hc_pre/post,
    // norms, hc mixes), shexp (host swiglu), engram. `other` is the
    // uninstrumented remainder (read_f32 preads, aggregation, misc).
    let cuda_stream = d(ph0.cuda_stream_ns, ph1.cuda_stream_ns);
    let attn_glue = d(ph0.attn_glue_ns, ph1.attn_glue_ns);
    let hc_norms = d(ph0.hc_norms_ns, ph1.hc_norms_ns);
    let shexp = d(ph0.shexp_ns, ph1.shexp_ns);
    let engram = d(ph0.engram_ns, ph1.engram_ns);
    let gpu_resid = total - routed - cpu_dense;
    eprintln!(
        "gpu_dense_sub ms/tok: cuda_stream {:.1} | attn_glue {:.1} | hc_norms {:.1} | shexp {:.1} | engram {:.1} | other {:.1} (residual {:.1})",
        cuda_stream,
        attn_glue,
        hc_norms,
        shexp,
        engram,
        gpu_resid - (cuda_stream + attn_glue + hc_norms + shexp + engram),
        gpu_resid,
    );
}

/// End-of-run N3-3 Step 2 slot-keeping telemetry. `kv_bytes_vram` is the
/// pinned resident tier's logical fp16 bytes (no separate VRAM KV tier
/// exists — KV is CPU-resident); `kv_bytes_ddr5` is the cold tier bytes.
fn dump_kv_stats(backend: &WiredBackend) {
    let s = backend.kv_stats();
    eprintln!(
        "kv-stats: dtype={} kv_bytes_vram={} kv_bytes_ddr5={} kv_hit_rate={:.4} attn_ms_per_tok={:.4} hits={} misses={} prefetch_loads={} prefetches_queued={} evictions={} pinned_rows_per_layer={} cold_layers={}",
        s.dtype.name(),
        s.kv_bytes_vram,
        s.kv_bytes_ddr5,
        s.kv_hit_rate,
        s.attn_ms_per_tok,
        s.hits,
        s.misses,
        s.prefetch_loads,
        s.prefetches_queued,
        s.evictions,
        s.pinned_rows_per_layer,
        s.cold_rows,
    );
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

/// N3-4 Step 1: distributed replay2. Stage-2 `step` is one token per
/// call, so the prompt is shipped PER-TOKEN (L0..32 locally + one
/// request per position, in order) — a batched L0..32 prefill cannot
/// be shipped because the server appends one KV/comp row per request.
/// Greedy token = response `selected_token` (full-logits debug mode
/// allows --ignore-eos biasing + diag/dump; token-only mode hard-
/// errors on --ignore-eos instead of guessing the next-best token).
#[allow(clippy::too_many_arguments)]
/// N3-4 bisect diagnostic: capture the Stage-1 payload at `pos = 0` (what
/// would be shipped to `beast-stage2`, incl. the Layer-32 FFN `pre_prev`
/// as a `pre_prev` section) plus local reference vectors from a
/// full local forward at `pos = 0` (L33 attention / FFN, L34..L39 final
/// outputs, output_norm, output.weight top-20 + argmax) into one binary
/// dump file. Format: magic `BMTBIS1\0` + version u32 + section-count
/// u32, then a section table (name_len u32, name, offset u64, len u64,
/// crc32 u32, l2_norm f32, first16 = first 16 elements as f32 LE bit
/// patterns), then the payload sections concatenated in table order.
/// The Mac side parses the table and compares each section against its
/// own L33-39 computation. Local-only; exits without generation.
fn replay2_bisect(
    eng: &mut Engine,
    _tok: &beast_native::tokenizer::Tokenizer,
    backend: &mut WiredBackend,
    tokens: &[u32],
    out_path: &Path,
) -> i32 {
    use beast_native::engine::run_forward_at_stage2_capture;
    if tokens.is_empty() {
        eprintln!("stage2-bisect: empty prompt");
        return 2;
    }
    let tok0 = tokens[0];
    // Capture the wire payload (single-token split forward, pos 0).
    backend.set_streaming(true);
    let payload = match run_forward_at_stage2_capture(eng, &[tok0], &[0], backend, 33) {
        Ok(p) => p,
        Err(e) => return report_err(&e),
    };
    // Full local forward at pos 0 with trace dumps enabled so the
    // reference vectors come from the same engine path as a normal run.
    let trace_dir =
        std::env::temp_dir().join(format!("beast_stage2_bisect_{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&trace_dir) {
        eprintln!(
            "stage2-bisect: cannot create trace dir {}: {e}",
            trace_dir.display()
        );
        return 2;
    }
    std::env::set_var("BEAST_NATIVE_TRACE", &trace_dir);
    let logits = match beast_native::engine::run_forward_at(eng, &[tok0], &[0], backend) {
        Ok(l) => l,
        Err(e) => {
            std::env::remove_var("BEAST_NATIVE_TRACE");
            return report_err(&e);
        }
    };
    std::env::remove_var("BEAST_NATIVE_TRACE");
    let read_trace = |name: &str| -> Result<Vec<f32>, i32> {
        let path = trace_dir.join(format!("{name}.f32bin"));
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!(
                    "stage2-bisect: cannot read trace dump {}: {e}",
                    path.display()
                );
                return Err(2);
            }
        };
        if bytes.len() % 4 != 0 {
            eprintln!(
                "stage2-bisect: trace dump {} len {} not a multiple of 4",
                path.display(),
                bytes.len()
            );
            return Err(2);
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    };
    // Reference vectors (trace dumps, all 40 layers ran in the full forward).
    let l32_out = match read_trace("l32_inp_out") {
        Ok(v) => v,
        Err(c) => return c,
    };
    let l33_attn = match read_trace("l33_attn_out") {
        Ok(v) => v,
        Err(c) => return c,
    };
    let l33_ffn = match read_trace("l33_ffn_out") {
        Ok(v) => v,
        Err(c) => return c,
    };
    let l33_router_sel = match read_trace("l33_router_sel") {
        Ok(v) => v,
        Err(c) => return c,
    };
    let mut layer_outs: Vec<(String, Vec<f32>)> = Vec::new();
    for il in 34..=39usize {
        let v = match read_trace(&format!("l{il:02}_inp_out")) {
            Ok(v) => v,
            Err(c) => return c,
        };
        layer_outs.push((format!("l{il}_out"), v));
    }
    let final_cur = match read_trace("final_cur") {
        Ok(v) => v,
        Err(c) => return c,
    };
    let final_last = match read_trace("final_last") {
        Ok(v) => v,
        Err(c) => return c,
    };
    let _ = std::fs::remove_dir_all(&trace_dir);

    // top-20 of the full-forward logits (score desc, id asc on ties).
    let mut scored: Vec<(f32, u32)> = logits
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
    let argmax = scored.first().map(|&(_, id)| id).unwrap_or(0);
    let top20: Vec<(u32, f32)> = scored.iter().take(20).map(|&(v, id)| (id, v)).collect();

    // Assemble sections: (name, bytes).
    let mut sections: Vec<(String, Vec<u8>)> = Vec::new();
    let f32le = |xs: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };
    let u32le = |xs: &[u32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    };
    sections.push(("hidden".to_string(), f32le(&payload.hidden)));
    sections.push(("hc_residual".to_string(), f32le(&payload.hc_residual)));
    // Layer-32 FFN pre-mix shipped as the trailing `pre_prev` field
    // (FLAG_HAS_PRE_PREV): exact 4 x f32, no fitting needed on the
    // Mac `--bisect` side (bisect.rs reads it by name).
    sections.push(("pre_prev".to_string(), f32le(&payload.pre_prev)));
    sections.push(("l32_out".to_string(), f32le(&l32_out)));
    sections.push(("hca_comp".to_string(), f32le(&payload.hca.comp_rows)));
    sections.push(("hca_topk32".to_string(), u32le(&payload.hca.topk32)));
    sections.push(("hca_cand".to_string(), u32le(&payload.hca.cand)));
    sections.push(("l33_attn".to_string(), f32le(&l33_attn)));
    sections.push(("l33_ffn".to_string(), f32le(&l33_ffn)));
    sections.push(("l33_router_sel".to_string(), f32le(&l33_router_sel)));
    for (name, v) in layer_outs {
        sections.push((name, f32le(&v)));
    }
    sections.push(("final_cur".to_string(), f32le(&final_cur)));
    sections.push(("final_last".to_string(), f32le(&final_last)));
    let mut top20_bytes = Vec::new();
    for &(id, v) in &top20 {
        top20_bytes.extend_from_slice(&id.to_le_bytes());
        top20_bytes.extend_from_slice(&v.to_le_bytes());
    }
    sections.push(("top20".to_string(), top20_bytes));
    sections.push(("argmax".to_string(), argmax.to_le_bytes().to_vec()));

    // Header + section table.
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"BMTBIS1\0");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    let table_start = out.len();
    for (name, bytes) in &sections {
        let mut entry = Vec::new();
        entry.extend_from_slice(&(name.len() as u32).to_le_bytes());
        entry.extend_from_slice(name.as_bytes());
        entry.extend_from_slice(&0u64.to_le_bytes()); // offset, patched below
        entry.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        entry.extend_from_slice(&beast_native::stage2_client::crc32(bytes).to_le_bytes());
        // L2 norm + first 16 elements (f32 bit patterns; u32 sections read
        // as their raw bits, matching the on-disk layout).
        let vals: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let norm: f32 = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
        entry.extend_from_slice(&norm.to_le_bytes());
        for i in 0..16 {
            entry.extend_from_slice(&vals.get(i).copied().unwrap_or(0.0).to_le_bytes());
        }
        out.extend_from_slice(&entry);
    }
    // Patch offsets: payload starts after the table.
    let mut off = out.len() as u64;
    let mut table_off = table_start;
    for (_name, bytes) in &sections {
        // walk the table entry for this section to patch its offset field
        let name_len =
            u32::from_le_bytes(out[table_off..table_off + 4].try_into().unwrap()) as usize;
        let offset_field = table_off + 4 + name_len;
        out[offset_field..offset_field + 8].copy_from_slice(&off.to_le_bytes());
        table_off = offset_field + 8 + 8 + 4 + 4 + 16 * 4; // offset(8) len(8) crc(4) norm(4) first16(64)
        out.extend_from_slice(bytes);
        off += bytes.len() as u64;
    }
    if let Err(e) = std::fs::write(out_path, &out) {
        eprintln!("stage2-bisect: cannot write {}: {e}", out_path.display());
        return 2;
    }
    eprintln!(
        "stage2-bisect: wrote {} ({} bytes, {} sections) argmax={argmax} top20={top20:?}",
        out_path.display(),
        out.len(),
        sections.len()
    );
    for (name, bytes) in &sections {
        let norm: f32 = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .map(|v| v * v)
            .sum::<f32>()
            .sqrt();
        eprintln!(
            "  {name}: len={} crc32={:08X} l2_norm={norm:.4}",
            bytes.len(),
            beast_native::stage2_client::crc32(bytes)
        );
    }
    0
}

#[allow(clippy::too_many_arguments)] // CLI dispatch: explicit flag plumbing
fn replay2_stage2(
    eng: &mut Engine,
    tok: &beast_native::tokenizer::Tokenizer,
    backend: &mut WiredBackend,
    prompt: &str,
    addr: &str,
    start_layer: usize,
    gen_count: usize,
    ignore_eos: bool,
    dump_logits: Option<&Path>,
    out: Option<&Path>,
    out_text: Option<&Path>,
    node: &str,
    hp: &beast_native::loader::Deepseek41Hparams,
    prefill_chunk: usize,
) -> i32 {
    use beast_native::engine::run_forward_at_stage2;
    use beast_native::stage2_client::{Stage2Client, Stage2Response};
    let mut tokens = tok.encode_with(prompt, false, true);
    eprintln!(
        "stage2: {addr} start_layer={start_layer} prompt={} tokens gen={gen_count}",
        tokens.len()
    );
    let mut client = match Stage2Client::connect(addr, start_layer) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("beast-native-parity: stage2 connect {addr}: {e}");
            return 2;
        }
    };
    backend.set_streaming(true);
    let ph0 = beast_native::gpu::phase_snapshot();
    let cs0 = beast_ffi::cuda_gpu_stats();
    let step = |eng: &mut Engine,
                backend: &mut WiredBackend,
                client: &mut Stage2Client,
                tok_id: u32,
                pos: usize|
     -> Result<Stage2Response, EngineError> {
        run_forward_at_stage2(eng, &[tok_id], &[pos as i64], backend, client, start_layer)
    };
    let mut pending: Option<Stage2Response> = None;
    let mut first_full_logits: Option<Vec<f32>> = None;
    let prompt_len = tokens.len();
    // Wall-clock decode timing + inter-step gap: `last_step_returned`
    // is stamped when each step() returns; the gap to the next step()
    // invocation is recorded so overhead between steps can never
    // hide inside Mac `recv_us` again.
    let mut last_step_returned: Option<std::time::Instant> = None;
    let mut inter_step_ms: Vec<f64> = Vec::new();
    let mut t_decode: Option<std::time::Instant> = None;
    // Prompt: `--prefill-chunk` > 1 computes Stage-1 in batched chunks
    // (forward_stage1_batch) and ships ONE BMT1 batch frame per chunk
    // (FLAG_RETURN_ALL_LOGITS=0; only the last token's record returns).
    // chunk == 1 (or single-token prompt) is the legacy nt=1 path.
    let chunk = prefill_chunk.max(1);
    let t_prompt = std::time::Instant::now();
    if chunk > 1 && prompt_len > 1 {
        // Pass 3C: Tensor Core GEMM for batched Stage-1 prefill only
        // (split mode). Local cold gate / bisect / decode stay on the
        // bit-exact path. BEAST_NATIVE_EXACT_PREFILL_CUDA=1 disables.
        beast_ffi::cuda::set_fast_gemm_enabled(true);
        let mut start = 0usize;
        while start < prompt_len {
            let end = (start + chunk).min(prompt_len);
            let t_stage1 = std::time::Instant::now();
            let payloads =
                match eng.forward_stage1_batch(backend, &tokens[start..end], start, start_layer) {
                    Ok(p) => p,
                    Err(e) => return report_err(&e),
                };
            let stage1_ms = t_stage1.elapsed().as_secs_f64() * 1e3;
            let batch: Vec<beast_native::stage2_client::BatchPayload> = payloads
                .iter()
                .map(beast_native::engine::to_batch_payload)
                .collect();
            let m = batch.len();
            match client.step_batch(&batch, start, false) {
                Ok(resp) => {
                    let last = resp
                        .responses
                        .into_iter()
                        .next_back()
                        .expect("batch response");
                    eprintln!(
                        "stage2: prefill chunk start={start} m={m} stage1_ms={stage1_ms:.3} lan_rtt_ms={:.3} stage2_compute_ms={:.3} stage2_serialize_ms={:.3} total_ms={:.3} token={}",
                        resp.rtt_us as f64 / 1e3,
                        last.t_compute_us as f64 / 1e3,
                        last.t_serialize_us as f64 / 1e3,
                        stage1_ms + resp.rtt_us as f64 / 1e3,
                        last.selected_token,
                    );
                    last_step_returned = Some(std::time::Instant::now());
                    if end == prompt_len {
                        if last.full_logits.is_some() {
                            first_full_logits = last.full_logits.clone();
                        }
                        pending = Some(last);
                        t_decode = Some(std::time::Instant::now());
                    }
                }
                Err(e) => {
                    eprintln!("beast-native-parity: stage2 batch ship start={start} m={m}: {e}");
                    return 2;
                }
            }
            start = end;
        }
        beast_ffi::cuda::set_fast_gemm_enabled(false);
    } else {
        for (pos, &tok_id) in tokens[..prompt_len].iter().enumerate() {
            let result = step(eng, backend, &mut client, tok_id, pos);
            last_step_returned = Some(std::time::Instant::now());
            match result {
                Ok(r) => {
                    if pos + 1 == prompt_len {
                        if r.full_logits.is_some() {
                            first_full_logits = r.full_logits.clone();
                        }
                        pending = Some(r);
                        t_decode = Some(std::time::Instant::now());
                    }
                }
                Err(e) => return report_err(&e),
            }
        }
    }
    {
        let wall_ms = t_prompt.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "stage2: prefill wall {wall_ms:.1} ms over {prompt_len} prompt tokens = {:.1} ms/tok ({:.3} tok/s, prefill-chunk {chunk})",
            wall_ms / prompt_len.max(1) as f64,
            1000.0 / (wall_ms / prompt_len.max(1) as f64),
        );
    }
    let mut gen_ids: Vec<u32> = Vec::with_capacity(gen_count);
    for step_idx in 0..gen_count {
        let Some(resp) = pending.take() else {
            eprintln!("stage2: no pending response at step {step_idx}");
            return 2;
        };
        let next: u32 = if ignore_eos {
            match resp.full_logits.as_ref() {
                Some(logits) => {
                    let mut logits = logits.clone();
                    apply_eog_bias(&mut logits, |i| tok.is_eog(i as u32));
                    greedy_argmax(&logits) as u32
                }
                None => {
                    eprintln!(
                        "stage2: --ignore-eos requires server --full-logits \
                         (selected_token alone cannot re-rank EOG ids)"
                    );
                    return 2;
                }
            }
        } else {
            resp.selected_token
        };
        if !ignore_eos && tok.is_eog(next) {
            eprintln!("replay2: EOG at step {step_idx} — stopping");
            break;
        }
        gen_ids.push(next);
        if step_idx == 0 {
            eprintln!("replay2: token #1 = {next}");
        }
        if step_idx + 1 < gen_count {
            if let Some(t0) = last_step_returned {
                inter_step_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            tokens.push(next);
            let pos = tokens.len() - 1;
            let result = step(eng, backend, &mut client, next, pos);
            last_step_returned = Some(std::time::Instant::now());
            match result {
                Ok(r) => {
                    if dump_logits.is_some() {
                        if let Some(full) = &r.full_logits {
                            if let Err(e) = write_logits_dump(dump_logits, full) {
                                eprintln!("replay2: logits dump failed: {e}");
                                return 2;
                            }
                        }
                    }
                    pending = Some(r);
                }
                Err(e) => return report_err(&e),
            }
        }
    }
    if let Some(t0) = t_decode {
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n = gen_ids.len().max(1) as f64;
        // Decode forward passes = generated tokens minus the pending
        // prefill response (its step already ran during prefill).
        let passes = gen_ids.len().saturating_sub(1).max(1) as f64;
        eprintln!(
            "stage2: decode wall-clock {wall_ms:.1} ms over {} generated token(s) = {:.1} ms/tok ({:.3} TG tok/s); decode forward passes {} = {:.1} ms/pass ({:.3} tok/s); inter_step_ms={inter_step_ms:?}",
            gen_ids.len(),
            wall_ms / n,
            1000.0 / (wall_ms / n),
            gen_ids.len().saturating_sub(1),
            wall_ms / passes,
            1000.0 / (wall_ms / passes),
        );
    }
    if let Some(full) = &first_full_logits {
        if let Err(e) = write_logits_dump(dump_logits, full) {
            eprintln!("replay2: logits dump failed: {e}");
            return 2;
        }
    }
    let text = format!("{}{}", prompt, tok.decode(&gen_ids, false));
    if let Err(e) = write_out(out_text, &text) {
        eprintln!("beast-native-parity: text write failed: {e}");
        return 2;
    }
    let ph1 = beast_native::gpu::phase_snapshot();
    print_stage1_breakdown(&ph0, &ph1);
    let cs1 = beast_ffi::cuda_gpu_stats();
    let n = ph1.forwards.saturating_sub(ph0.forwards).max(1) as f64;
    let c = |a: u64, b: u64| b.saturating_sub(a) as f64 / n;
    eprintln!(
        "stage2: steps cuda/tok: gemv_calls {:.0} h2d {:.2} MiB d2h {:.2} MiB | h2d {:.2} quant {:.2} gemv_launch {:.2} d2h_wait {:.2} ms | blocks {:.0} syncs {:.0} block {:.2} ms",
        c(cs0.calls, cs1.calls),
        c(cs0.h2d_bytes, cs1.h2d_bytes) / 1048576.0,
        c(cs0.d2h_bytes, cs1.d2h_bytes) / 1048576.0,
        c(cs0.h2d_ns, cs1.h2d_ns) / 1e6,
        c(cs0.quant_ns, cs1.quant_ns) / 1e6,
        c(cs0.gemv_ns, cs1.gemv_ns) / 1e6,
        c(cs0.d2h_ns, cs1.d2h_ns) / 1e6,
        c(cs0.blocks, cs1.blocks),
        c(cs0.syncs, cs1.syncs),
        c(cs0.block_ns, cs1.block_ns) / 1e6,
    );
    dump_gpu_stats();
    dump_slab_stats(eng);
    dump_kv_stats(backend);
    match &first_full_logits {
        Some(logits) => {
            let mut cap = diag_from_logits(
                node,
                &tokens[..tokens.len() - gen_ids.len().min(tokens.len())],
                logits,
                hp.eos_id,
                DIAG_TOPK_K,
            );
            cap = cap.with_greedy(gen_ids.iter().map(|&t| t as i32).collect());
            let json = serde_json::to_string_pretty(&cap.to_json()).expect("serialize diag");
            match write_out(out, &json) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("beast-native-parity: write failed: {e}");
                    2
                }
            }
        }
        None => {
            eprintln!(
                "stage2: no full logits from server — diag JSON skipped \
                 (token-only mode; rerun with server --full-logits for diag)"
            );
            0
        }
    }
}

fn write_logits_dump(dump_logits: Option<&Path>, logits: &[f32]) -> std::io::Result<()> {
    use std::io::Write;
    let Some(p) = dump_logits else {
        return Ok(());
    };
    // One buffer + one write_all: the old per-float write_all loop was
    // 129,280 syscalls per forward (~400 ms/tok inter-step gap in
    // --stage2-addr decode with --dump-logits).
    let mut buf = Vec::with_capacity(logits.len() * 4);
    for &v in logits {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)?;
    f.write_all(&buf)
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
    slab_gib: Option<usize>,
    kv_dtype: Option<String>,
    validate: bool,
    _kv_snapshot_dir: Option<PathBuf>,
    _no_kv_snapshot: bool,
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
    // Dense recompute rewrites every KV buffer from `cur`, so a snapshot
    // restore cannot skip any work here; the flag is accepted for CLI
    // symmetry with replay2 --incr.
    eprintln!("kv-snapshot: replay1 dense — snapshots not used");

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
    attach_gpu(&mut eng, gpu_dense_layers, None);
    attach_slab(&mut eng, slab_gib, slab_gb);
    let mut backend = match build_backend(md, table) {
        Ok(b) => b,
        Err(e) => return report_err(&e),
    };
    let dt = match resolve_kv_dtype(&kv_dtype) {
        Ok(dt) => dt,
        Err(code) => return code,
    };
    backend.set_kv_dtype(dt);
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
    dump_kv_stats(&backend);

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
    slab_gib: Option<usize>,
    kv_dtype: Option<String>,
    validate: bool,
    kv_snapshot_dir: Option<PathBuf>,
    no_kv_snapshot: bool,
    stage2_addr: Option<&str>,
    stage2_start_layer: usize,
    stage2_bisect_pos0: Option<&Path>,
    prefill_chunk: usize,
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
    // Distributed mode: GPU-dense attach scoped to L0..stage2_start_layer
    // (Stage-2 owns L>=start_layer + output head, so those never upload);
    // the slab stays lazy (L33+ experts are never fetched locally).
    if beast_native::stage2_client::stage2_enabled(stage2_addr) {
        if let Err(e) = beast_native::stage2_client::validate_start_layer(stage2_start_layer) {
            eprintln!("beast-native-parity: {e}");
            return 2;
        }
        attach_gpu(&mut eng, gpu_dense_layers, Some(stage2_start_layer));
    } else {
        attach_gpu(&mut eng, gpu_dense_layers, None);
    }
    attach_slab(&mut eng, slab_gib, slab_gb);
    let tok = match eng.tokenizer() {
        Ok(t) => t,
        Err(e) => return report_err(&e),
    };
    let mut backend = match build_backend(md, table) {
        Ok(b) => b,
        Err(e) => return report_err(&e),
    };
    let dt = match resolve_kv_dtype(&kv_dtype) {
        Ok(dt) => dt,
        Err(code) => return code,
    };
    backend.set_kv_dtype(dt);
    let hp = eng.model.hparams.clone();
    let node = node.unwrap_or_else(default_node);

    // N3-4 Step 1: distributed mode takes over from here (per-token
    // Stage-1 L0..32 + Stage-2 ship). Local path below is untouched.
    if beast_native::stage2_client::stage2_enabled(stage2_addr) {
        let Some(addr) = stage2_addr else {
            unreachable!()
        };
        if let Err(e) = beast_native::stage2_client::validate_start_layer(stage2_start_layer) {
            eprintln!("beast-native-parity: {e}");
            return 2;
        }
        return replay2_stage2(
            &mut eng,
            &tok,
            &mut backend,
            &prompt,
            addr,
            stage2_start_layer,
            gen_count,
            ignore_eos,
            dump_logits,
            out,
            out_text,
            &node,
            &hp,
            prefill_chunk,
        );
    }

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
    // N3-4 bisect diagnostic: capture the Stage-1 payload at pos 0 plus
    // local reference vectors, then exit (local-only; no generation).
    if let Some(bisect_path) = stage2_bisect_pos0 {
        if stage2_addr.is_some() {
            eprintln!(
                "stage2-bisect: --stage2-bisect-pos0 is local-only; \
                 drop --stage2-addr"
            );
            return 2;
        }
        return replay2_bisect(&mut eng, &tok, &mut backend, &tokens, bisect_path);
    }
    // N3-3 Step 3: KV snapshots only in --incr mode (see kv_snapshot.rs:
    // dense recompute rewrites KV per layer, so restore cannot help there).
    if incr {
        if let Some(sdir) = beast_native::kv_snapshot::resolve_snapshot_dir(
            kv_snapshot_dir.as_deref(),
            no_kv_snapshot,
        ) {
            backend.set_kv_snapshot(sdir, kv_digest(&eng, dt));
        }
    }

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
    // diag capture (llama-bench.cpp:2186-2199 semantics). N3-3 Step 3 warm
    // restore: on a snapshot hit the dense prefill is skipped and step 0 of
    // the loop below replays the last prompt token as a single-token step
    // over the restored KV (bit-identical logits); `first_logits` captures
    // it for the diag capture either way.
    let warm = incr && backend.try_restore_kv_snapshot(&tokens);
    let mut first_logits: Option<Vec<f32>> = None;
    if !warm {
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
        if incr {
            if let Err(e) = backend.save_kv_snapshot(&tokens) {
                eprintln!("kv-snapshot: save failed ({e}) — continuing without cache");
            }
        }
        first_logits = Some(logits0);
    } else {
        eprintln!("replay2: warm restore — dense prefill skipped");
    }

    // greedy decode. DENSE: full-sequence recompute per step (step 0
    // redundantly re-derives the prefill logits). INCREMENTAL: step 0 reuses
    // the prefill logits; every later step runs ONE single-token forward on
    // the just-appended token at its position (bit-identical logits — see
    // engine::run_forward_at / attention::build_attention41_step).
    let mut gen_ids: Vec<u32> = Vec::with_capacity(gen_count);
    let mut pending: Option<Vec<f32>> = if incr && !warm {
        first_logits.clone()
    } else {
        None
    };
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
        if first_logits.is_none() {
            first_logits = Some(logits.clone());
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
        print_stage1_breakdown(&ph0, &ph1);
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
    let mut cap = match first_logits {
        Some(l) => diag_from_logits(
            &node,
            &tokens[..tokens.len() - gen_ids.len().min(tokens.len())],
            &l,
            hp.eos_id,
            DIAG_TOPK_K,
        ),
        None => {
            eprintln!("replay2: no logits produced (gen 0?)");
            return 2;
        }
    };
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
    dump_kv_stats(&backend);

    let json = serde_json::to_string_pretty(&cap.to_json()).expect("serialize diag");
    match write_out(out, &json) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("beast-native-parity: write failed: {e}");
            2
        }
    }
}
