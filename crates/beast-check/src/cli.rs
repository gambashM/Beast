//! CLI (port of Python cli.py). Exit codes match the Python reference:
//! 0 ok, 1 error/unavailable, 2 validation/authorization refusal,
//! 3 preflight blocking, 4 model incomplete.

use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use serde_json::{json, Map, Value};

use crate::config::load_config;
use crate::discovery;
use crate::engines;
use crate::inventory;
use crate::metrics;
use crate::models;
use crate::preflight as pf;
use crate::report;

#[derive(Parser)]
#[command(
    name = "beast-check",
    version,
    about = "Beast benchmark/check harness (Rust)"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Hardware inventory
    Inventory {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Verify GGUF shards against a manifest
    VerifyModels {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        no_magic: bool,
        #[arg(long)]
        checksums: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Build a Beast tensor manifest (.json + .tsv sidecars) from GGUF shard(s)
    /// (M3). Parses the GGUF v2/v3 header directly, streams each tensor's bytes
    /// into SHA-256, and writes `<prefix>.beast-manifest.json` +
    /// `<prefix>.beast-manifest.tsv` (the exact format beast_manifest() reads).
    Manifest {
        /// GGUF file, or a directory of *.gguf shards
        #[arg(long)]
        model: PathBuf,
        /// Directory for the sidecars (default: alongside the model)
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Full output path prefix (sidecars = <prefix>.beast-manifest.{json,tsv});
        /// overrides the --out-dir base name
        #[arg(long)]
        out_prefix: Option<PathBuf>,
    },
    /// M4: split/bounce/RTT anatomy from a PAIRED sched+rpc telemetry capture
    /// (<base>.sched.jsonl + <base>.rpc.jsonl). Per-token: splits, device
    /// transitions, RPC0<->CPU bounces, RPC transfer counts, RTT ms/token and
    /// % of wall. --compare prints a before/after delta table.
    Anatomy {
        /// Scheduler telemetry JSONL (the <base>.sched.jsonl capture)
        #[arg(long)]
        sched: PathBuf,
        /// RPC telemetry JSONL (the <base>.rpc.jsonl capture)
        #[arg(long)]
        rpc: PathBuf,
        /// Decode tokens for the run (-n / timing log); enables per-token metrics
        #[arg(long)]
        tokens: Option<i64>,
        /// Wall time seconds (timing log); enables rpc_rtt_pct_of_wall
        #[arg(long)]
        wall_s: Option<f64>,
        /// RPC device name counted for bounces (default RPC0)
        #[arg(long, default_value = "RPC0")]
        rpc_device: String,
        /// Baseline capture dir or prefix; prints a compact delta table
        #[arg(long)]
        compare: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// M4: contiguous full-layer stage placement planner. Computes the
    /// RPC0/CUDA0/CPU assignment under device budgets and emits the exact
    /// first-match-wins -ot override flags (zero engine code) plus a
    /// baseline-vs-planned split/bounce estimate.
    Plan {
        /// Model GGUF file or shard directory (header-only scan; never reads
        /// the tensor data section)
        #[arg(long)]
        gguf: Option<PathBuf>,
        /// Manual mode: layer count (mutually exclusive with --gguf)
        #[arg(long)]
        layers: Option<usize>,
        /// Manual mode: uniform per-layer total MiB
        #[arg(long)]
        layer_mib: Option<f64>,
        /// Manual mode: per-layer attention MiB (experts = layer - attn)
        #[arg(long)]
        attn_mib: Option<f64>,
        /// Mac RPC0 budget (MiB) for the contiguous full-layer stage
        #[arg(long)]
        rpc_mib: f64,
        /// Exact stage size: contiguous TOP N layers (capped by --rpc-mib /
        /// pins with an advisory note; sweep arms use this for N=5 / N=8)
        #[arg(long)]
        stage_layers: Option<usize>,
        /// Windows CUDA0 budget (MiB), attention-only placement
        #[arg(long)]
        cuda_mib: f64,
        /// Advisory Windows CPU MiB budget for CPU-resident experts
        #[arg(long)]
        cpu_mib: Option<f64>,
        /// Layers pinned to CPU, comma list (e.g. engram "1,14")
        #[arg(long, default_value = "")]
        pin_cpu_layers: String,
        /// Buffer-type names (must match runtime device buft names)
        #[arg(long, default_value = "RPC0")]
        rpc_buft: String,
        #[arg(long, default_value = "CUDA0")]
        cuda_buft: String,
        #[arg(long, default_value = "CPU")]
        cpu_buft: String,
        /// -ts passed through to the recommended command fragment
        #[arg(long, default_value = "1,5")]
        ts: String,
        /// Baseline -ngl for the reduction estimate (default: all layers)
        #[arg(long)]
        baseline_ngl: Option<usize>,
        /// Baseline -ts for the reduction estimate
        #[arg(long, default_value = "1,5")]
        baseline_ts: String,
        /// Baseline -ncmoe for the reduction estimate (default: stage start)
        #[arg(long)]
        baseline_ncmoe: Option<usize>,
        /// RPC endpoint shown in the recommended command fragment
        #[arg(long, default_value = "HOST:PORT")]
        rpc_endpoint: String,
        /// Verbatim extra -ot entries appended after the generated ones
        #[arg(long, default_value = "")]
        extra_ot: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Discover local GGUF models (read-only)
    Models {
        #[arg(long)]
        snapshot_glob: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Discover reference binaries + Strata install status + local models
    Discover {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Validate a benchmark config file
    ValidateConfig {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Resource preflight checks
    Preflight {
        #[arg(long)]
        model: Vec<String>,
        #[arg(long)]
        binary: Vec<String>,
        #[arg(long)]
        no_omlx_probe: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run (or dry-run) a benchmark config
    Run {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        profile: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        model_dir: Option<String>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        no_omlx_probe: bool,
        #[arg(long)]
        no_magic: bool,
        #[arg(long)]
        owner_approved: bool,
        #[arg(long)]
        timeout: Option<f64>,
        #[arg(long)]
        results_dir: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// A/B compare two result envelopes
    Compare {
        a: PathBuf,
        b: PathBuf,
        #[arg(long)]
        label_a: Option<String>,
        #[arg(long)]
        label_b: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Metric availability schema
    MetricsSchema {
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Terminate ONLY owned, still-verified PIDs from an owned-PID file
    CleanupOwned {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value = "10")]
        tolerance_s: i64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Generate a run-specific config from a template (typed patching,
    /// validated, UTF-8 without BOM). Fail-closed: no output on error.
    GenRunConfig {
        #[arg(long)]
        template: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        prompt: Option<PathBuf>,
        #[arg(long)]
        owned_pids: Option<PathBuf>,
        #[arg(long)]
        monitor_csv: Option<PathBuf>,
        /// Build the controlled llama-bench workload instead of completion
        #[arg(long)]
        bench: bool,
        #[arg(long)]
        name_suffix: Option<String>,
    },
    /// Ingest + validate a Beast native telemetry JSONL file (M2-0)
    Telemetry {
        #[arg(long)]
        file: PathBuf,
        /// M2-1: RPC telemetry JSONL file (the <file>.rpc.jsonl sibling). When
        /// given, ingests + consistency-validates the RPC counters and includes
        /// a machine-readable per-node RPC summary in the output.
        #[arg(long)]
        rpc_file: Option<PathBuf>,
        /// M2-2: scheduler/execution telemetry JSONL file (the <file>.sched
        /// .jsonl sibling). When given, ingests + consistency-validates the
        /// scheduler summary, splits, and fused-op diagnostics.
        #[arg(long)]
        sched_file: Option<PathBuf>,
        /// M2-3: expert/engram/SSD-IO telemetry JSONL file (the <file>.expert
        /// .jsonl sibling). When given, ingests + consistency-validates the
        /// expert I/O phases, layer histograms, and computes expert-locality.
        #[arg(long)]
        expert_file: Option<PathBuf>,
        /// Validate detailed placement records against a controlled split
        /// expectation: n_layer, -ngl, tensor split a,b, -ncmoe, device names
        #[arg(long, num_args = 0..=6, value_names = ["N_LAYER", "NGL", "TS_A", "TS_B", "NCMOE", "DEVICES"])]
        placement: Vec<String>,
        /// Compare a diag snapshot against another file's diag (declared
        /// tolerances); pass --diag-tolerance score_delta and --diag-overlap
        #[arg(long)]
        compare_diag: Option<PathBuf>,
        #[arg(long)]
        diag_tolerance: Option<f64>,
        #[arg(long)]
        diag_overlap: Option<f64>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// N1 oracle-parity gate (G1v2, ADR-0005): compare two diag-schema JSON
    /// captures (frozen oracle reference vs beast-native output). CHAOS-
    /// TOLERANT end-to-end: window-logit cosine >= 0.985 + symmetrized KL over
    /// the shared top-k window <= 1.0 (bounded logit drift) are ENFORCED only
    /// for multi-token references (nt >= 8) and reported-but-not-gated below
    /// it; topk overlap / score delta are INFORMATIONAL (the near-tie roulette,
    /// demoted by ADR-0005); zero NaN/Inf is always enforced; coherent
    /// generation is human-verified. --bit-exact switches to the debug/bisection
    /// strict mode (bit-identical top-k window vs the scalar reference).
    /// Prints raw comparison numbers; exit 0 pass, 1 gate failure, 2 error.
    Oracle {
        /// Reference (oracle) diag capture: the LLAMA_BEAST_DIAG JSON object
        /// (e.g. artifacts/native/gate0/diag-bench.json) or a telemetry
        /// JSONL file containing a kind:"diag" record. With --bit-exact this
        /// is the scalar-reference capture the got must match bit-identically.
        reference: std::path::PathBuf,
        /// beast-native diag capture (same schema).
        got: std::path::PathBuf,
        /// Max per-token score delta (INFORMATIONAL under G1v2; G1-era default
        /// 4.0, kept for report labeling only)
        #[arg(long)]
        diag_tolerance: Option<f64>,
        /// Min top-k overlap fraction (INFORMATIONAL under G1v2; G1-era
        /// default 0.6, kept for report labeling only)
        #[arg(long)]
        diag_overlap: Option<f64>,
        /// Min window-logit cosine over shared top-k ids (G1v2 default: 0.985)
        #[arg(long)]
        cosine_min: Option<f64>,
        /// Max symmetrized KL over the shared-window softmax (G1v2 default:
        /// 1.0 — calibrated >= 2x the worst cached chaos pair, 0.475)
        #[arg(long)]
        kl_max: Option<f64>,
        /// Enforce the numeric criteria only at nt >= this token count (G1 default: 8)
        #[arg(long)]
        min_tokens: Option<usize>,
        /// Debug/bisection mode (ADR-0005 §3): require a BIT-IDENTICAL top-k
        /// window (ids + order + scores) against the reference instead of the
        /// chaos-tolerant cloud check. Never a shipping gate.
        #[arg(long)]
        bit_exact: bool,
        /// Golden greedy text (e.g. gate0 golden-completion.txt); requires
        /// --native-text; enables the (informational) text replay compare
        #[arg(long)]
        golden_text: Option<std::path::PathBuf>,
        /// beast-native greedy text compared against --golden-text
        #[arg(long)]
        native_text: Option<std::path::PathBuf>,
        #[arg(long)]
        out: Option<std::path::PathBuf>,
    },
    /// Hidden: internal test hooks
    #[command(hide = true)]
    Selftest {
        mode: String,
        /// Trailing engine-style flags (ignored by fixtures; lets generated
        /// run configs invoke fixtures with realistic argv).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = false)]
        rest: Vec<String>,
    },
}

fn emit(obj: &Value, out: &Option<PathBuf>) {
    let text = serde_json::to_string_pretty(obj).unwrap_or_else(|_| "{}".into());
    match out {
        Some(p) => {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            std::fs::write(p, text).unwrap_or_else(|e| eprintln!("write failed: {e}"));
            println!("wrote {}", p.display());
        }
        None => println!("{text}"),
    }
}

fn default_results_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/beast-check/results")
}

pub fn main_cli(cli: Cli) -> i32 {
    match cli.command {
        Command::Inventory { out } => {
            let mut inv = inventory::collect();
            let digest = inventory::digest(inv.get("inventory").unwrap());
            inv.as_object_mut()
                .unwrap()
                .insert("digest".into(), json!(digest));
            emit(&inv, &out);
            0
        }
        Command::VerifyModels {
            manifest,
            dir,
            no_magic,
            checksums,
            out,
        } => match models::verify(&manifest, &dir, !no_magic, checksums) {
            Ok(res) => {
                emit(&serde_json::to_value(&res).unwrap(), &out);
                if res.complete {
                    0
                } else {
                    1
                }
            }
            Err(e) => {
                eprintln!("{e}");
                1
            }
        },
        Command::Manifest {
            model,
            out_dir,
            out_prefix,
        } => match crate::gguf_manifest::build(&model, out_dir.as_deref(), out_prefix.as_deref()) {
            Ok(out) => {
                let m = &out.manifest;
                let summary = json!({
                    "tensors": m.tensor_count,
                    "total_tensor_bytes": m.total_tensor_bytes,
                    "shards": m.shards,
                    "gguf_version": m.gguf_version,
                    "alignment": m.alignment,
                    "json": out.json_path.display().to_string(),
                    "tsv": out.tsv_path.display().to_string(),
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&summary).unwrap_or_default()
                );
                0
            }
            Err(e) => {
                eprintln!("manifest: {e}");
                1
            }
        },
        Command::Anatomy {
            sched,
            rpc,
            tokens,
            wall_s,
            rpc_device,
            compare,
            out,
        } => {
            let opts = crate::anatomy::AnatomyOptions {
                tokens,
                wall_s,
                rpc_device: rpc_device.clone(),
            };
            match crate::anatomy::anatomy_from_files(&sched, &rpc, &opts) {
                Ok(v) => {
                    if let Some(base) = &compare {
                        match crate::anatomy::resolve_capture_pair(base) {
                            Ok((bs, br)) => {
                                // Baseline uses the same token count (runs share
                                // -n); its wall time is unknown here, so the
                                // RTT% row stays null for the baseline column.
                                let bopts = crate::anatomy::AnatomyOptions {
                                    tokens,
                                    wall_s: None,
                                    rpc_device,
                                };
                                match crate::anatomy::anatomy_from_files(&bs, &br, &bopts) {
                                    Ok(bv) => {
                                        let cmp = crate::anatomy::compare_anatomy(&bv, &v);
                                        println!("{}", crate::anatomy::format_compare_table(&cmp));
                                        emit(&json!({ "anatomy": v, "compare": cmp }), &out);
                                    }
                                    Err(e) => {
                                        eprintln!("anatomy: baseline ingest failed: {e}");
                                        return 2;
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("anatomy: {e}");
                                return 2;
                            }
                        }
                    } else {
                        emit(&v, &out);
                    }
                    0
                }
                Err(e) => {
                    eprintln!("anatomy: {e}");
                    2
                }
            }
        }
        Command::Plan {
            gguf,
            layers,
            layer_mib,
            attn_mib,
            rpc_mib,
            stage_layers,
            cuda_mib,
            cpu_mib,
            pin_cpu_layers,
            rpc_buft,
            cuda_buft,
            cpu_buft,
            ts,
            baseline_ngl,
            baseline_ts,
            baseline_ncmoe,
            rpc_endpoint,
            extra_ot,
            out,
        } => {
            let pins = match crate::plan::parse_pins(&pin_cpu_layers) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("plan: {e}");
                    return 2;
                }
            };
            let opts = crate::plan::PlanOptions {
                rpc_mib,
                stage_layers,
                cuda_mib,
                cpu_mib,
                pin_cpu_layers: pins,
                rpc_buft,
                cuda_buft,
                cpu_buft,
                baseline_ngl,
                baseline_ts,
                baseline_ncmoe,
                ts,
                extra_ot,
                rpc_endpoint,
            };
            let manual = match (&gguf, layers, layer_mib, attn_mib) {
                (Some(_), Some(_), ..) => {
                    eprintln!("plan: --gguf and manual mode (--layers/--layer-mib) are mutually exclusive");
                    return 2;
                }
                (Some(_), None, None, None) => None, // GGUF mode
                (None, None, None, _) => {
                    eprintln!("plan: provide --gguf <path> or manual mode (--layers + --layer-mib + --attn-mib)");
                    return 2;
                }
                (None, Some(l), Some(m), Some(a)) => Some((l, m, a)),
                _ => {
                    eprintln!("plan: manual mode needs --layers AND --layer-mib AND --attn-mib");
                    return 2;
                }
            };
            let tensors = match &gguf {
                Some(g) => match crate::gguf_manifest::scan_headers(g) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("plan: header scan failed: {e}");
                        return 2;
                    }
                },
                None => Vec::new(),
            };
            match crate::plan::plan(&tensors, manual, &opts) {
                Ok(v) => {
                    if let Some(cmd) = v.get("recommended_cmd_fragment").and_then(Value::as_str) {
                        println!("# stage boundary (live-verified recipe): {cmd}");
                    }
                    if let Some(ot) = v.get("ot_flags").and_then(Value::as_str) {
                        println!("# informational -ot (RPC0 stage via -ot INVALIDATED live; see ot_live_status): -ot {ot}");
                    }
                    emit(&v, &out);
                    0
                }
                Err(e) => {
                    eprintln!("plan: {e}");
                    1
                }
            }
        }
        Command::Models { snapshot_glob, out } => {
            let mut obj = Map::new();
            if let Some(glob) = snapshot_glob {
                obj.insert(
                    "snapshots".into(),
                    json!(discovery::find_hf_snapshot(&glob)),
                );
            } else {
                obj.insert(
                    "local_models".into(),
                    json!(discovery::find_local_models(&[])),
                );
            }
            emit(&Value::Object(obj), &out);
            0
        }
        Command::Discover { out } => {
            emit(&discovery::discover_all(), &out);
            0
        }
        Command::ValidateConfig { config, out } => match load_config(&config) {
            Ok(cfg) => {
                let mut names: Vec<_> = cfg.profiles.keys().cloned().collect();
                names.sort();
                emit(
                    &json!({
                        "valid": true, "name": cfg.name, "engine": cfg.engine,
                        "profiles": names, "binary": cfg.binary,
                        "model_manifest": cfg.model_manifest
                    }),
                    &out,
                );
                0
            }
            Err(e) => {
                emit(&json!({"valid": false, "errors": e.to_string()}), &out);
                2
            }
        },
        Command::Preflight {
            model,
            binary,
            no_omlx_probe,
            out,
        } => {
            let result = pf::run_preflight(&model, &binary, 8.0, !no_omlx_probe);
            emit(&result.to_value(), &out);
            if result.ok {
                0
            } else {
                3
            }
        }
        Command::Run {
            config,
            profile,
            model,
            model_dir,
            dry_run,
            no_omlx_probe,
            no_magic,
            owner_approved,
            timeout,
            results_dir,
            out,
        } => {
            let cfg = match load_config(&config) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("config error: {e}");
                    return 2;
                }
            };

            let manifest_path = cfg.manifest_path();
            let mut model_path = model.clone();
            if let Some(mp) = &manifest_path {
                if model_path.is_none() {
                    // Resolve against the VERIFIED installation directory —
                    // the same identity the model gate below verifies (Phase D
                    // defect: previously joined onto "." = CWD-relative).
                    match models::load_manifest(mp)
                        .and_then(|man| models::resolve_first_shard(&man, mp, model_dir.as_deref()))
                    {
                        Ok(abs) => model_path = Some(abs.display().to_string()),
                        Err(e) if !dry_run => {
                            // Fail closed: reject BEFORE creating any process.
                            eprintln!("model resolution failed (refusing before spawn): {e}");
                            return 2;
                        }
                        Err(e) => eprintln!("warning (dry run): {e}"),
                    }
                }
            }
            // An explicitly passed --model is validated too (before spawn).
            if let Some(mp) = &model_path {
                if !dry_run && !Path::new(mp).is_file() {
                    eprintln!("model path does not exist (refusing before spawn): {mp}");
                    return 2;
                }
            }

            let logdir = results_dir.unwrap_or_else(default_results_dir);

            // Model gate (M1A review): incomplete => refuse to launch.
            let mut model_gate: Option<Value> = None;
            if let Some(mp) = &manifest_path {
                let man_src = models::load_manifest(mp)
                    .map(|m| m.get("source").cloned().unwrap_or(Value::Null))
                    .unwrap_or(Value::Null);
                let default_dir = man_src
                    .get("local_path")
                    .and_then(Value::as_str)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| mp.parent().unwrap_or(Path::new(".")).to_path_buf());
                let vdir = model_dir.as_ref().map(PathBuf::from).unwrap_or(default_dir);
                if let Ok(vr) = models::verify(mp, &vdir, !no_magic, false) {
                    let gate_val = serde_json::to_value(&vr).unwrap();
                    let complete = vr.complete;
                    model_gate = Some(gate_val.clone());
                    if !complete && !dry_run {
                        let mut env = report::new_envelope("run", &cfg.name, &cfg.engine);
                        env.as_object_mut()
                            .unwrap()
                            .insert("status".into(), json!("model_incomplete"));
                        env.as_object_mut().unwrap().insert(
                            "error".into(),
                            json!("model verification failed; refusing to launch (see model_gate); beast-check never downloads or repairs"),
                        );
                        env.as_object_mut()
                            .unwrap()
                            .insert("model_gate".into(), gate_val);
                        let out_path = out
                            .clone()
                            .unwrap_or_else(|| logdir.join(format!("{}.envelope.json", cfg.name)));
                        report::save(&out_path, &env).ok();
                        eprintln!("model incomplete — launch refused: {:?}", vr.notes);
                        return 4;
                    }
                }
            }

            // Owner-authorization gate (M1A review).
            if !dry_run && !owner_approved {
                eprintln!(
                    "refusing to run: real benchmark execution requires explicit owner authorization (--owner-approved). Use --dry-run to plan."
                );
                return 2;
            }

            if dry_run {
                match engines::run_config(
                    &cfg,
                    profile.as_deref(),
                    model_path.as_deref(),
                    true,
                    None,
                    timeout,
                    None,
                ) {
                    Ok(outcome) => {
                        let pre = pf::run_preflight(&[], &[], 8.0, !no_omlx_probe);
                        let mut plan = outcome.raw;
                        let obj = plan.as_object_mut().unwrap();
                        obj.insert("preflight".into(), pre.to_value());
                        if let Some(g) = model_gate {
                            obj.insert("model_gate".into(), g);
                        }
                        emit(&plan, &out);
                        if pre.ok {
                            0
                        } else {
                            3
                        }
                    }
                    Err(e) => {
                        emit(&json!({"dry_run": true, "error": e.to_string()}), &out);
                        1
                    }
                }
            } else {
                let inv = inventory::collect();
                match engines::run_config(
                    &cfg,
                    profile.as_deref(),
                    model_path.as_deref(),
                    false,
                    Some(&logdir),
                    timeout,
                    Some(crate::cancel::global()),
                ) {
                    Err(e) => {
                        let mut env = report::new_envelope("run", &cfg.name, &cfg.engine);
                        env.as_object_mut()
                            .unwrap()
                            .insert("status".into(), json!("unavailable"));
                        env.as_object_mut()
                            .unwrap()
                            .insert("error".into(), json!(e.to_string()));
                        let out_path = out
                            .clone()
                            .unwrap_or_else(|| logdir.join(format!("{}.envelope.json", cfg.name)));
                        report::save(&out_path, &env).ok();
                        eprintln!("engine unavailable: {e}");
                        1
                    }
                    Ok(outcome) => {
                        let run_res = outcome.run.clone().unwrap();
                        let mut env = report::run_envelope(
                            &cfg,
                            profile.as_deref(),
                            &run_res,
                            &outcome.metrics,
                            &outcome.engine_status,
                            model_path.as_deref(),
                        );
                        let obj = env.as_object_mut().unwrap();
                        obj.insert(
                            "host".into(),
                            json!({"digest": inventory::digest(inv.get("inventory").unwrap()),
                                   "hostname": inv.get("hostname")}),
                        );
                        obj.insert("raw".into(), outcome.raw.clone());
                        if let Some(g) = model_gate {
                            obj.insert("model_gate".into(), g);
                        }
                        if let Some(st) = &outcome.state {
                            obj.insert("state".into(), serde_json::to_value(st).unwrap());
                            eprintln!(
                                "state: process={} metrics_valid={} correctness={}",
                                st.process_state, st.metrics_valid, st.output_correctness
                            );
                        }
                        // Native exception classification (retains the
                        // original signed exit code in run.returncode).
                        if let Some(exc) = run_res
                            .returncode
                            .and_then(crate::native_exc::classify_native_exit)
                        {
                            eprintln!(
                                "native exception: {} ({})",
                                exc["code_hex"].as_str().unwrap_or("?"),
                                exc["name"].as_str().unwrap_or("?")
                            );
                            obj.insert("native_exception".into(), exc);
                        }
                        let out_path = out
                            .clone()
                            .unwrap_or_else(|| logdir.join(format!("{}.envelope.json", cfg.name)));
                        report::save(&out_path, &env).ok();
                        eprintln!("wrote {} (status={})", out_path.display(), env["status"]);
                        // Parity with the Python reference: also emit the
                        // envelope to stdout when --out was given.
                        if out.is_some() {
                            emit(&env, &None);
                        }
                        // Fail-closed exit codes: the tri-field state decides.
                        // A zero process exit with invalid metrics (e.g.
                        // immediate EOS), a resource abort, or an unknown
                        // state NEVER exits 0 — callers (wrapper) must not
                        // proceed to benchmarking on those.
                        match &outcome.state {
                            Some(st) if st.process_state == "resource-aborted" => 4,
                            Some(st) if st.process_state != "success" || !st.metrics_valid => 1,
                            _ => {
                                if env["status"] == "ok" {
                                    0
                                } else {
                                    1
                                }
                            }
                        }
                    }
                }
            }
        }
        Command::Compare {
            a,
            b,
            label_a,
            label_b,
            out,
        } => {
            let (ja, jb) = match (report::load(&a), report::load(&b)) {
                (Ok(x), Ok(y)) => (x, y),
                (Err(e), _) | (_, Err(e)) => {
                    eprintln!("compare error: {e}");
                    return 2;
                }
            };
            let _ = (label_a, label_b); // labels fixed A/B in schema v1 (parity with Python default labels)
            let result = report::compare(&ja, &jb);
            emit(&result, &out);
            0
        }
        Command::MetricsSchema { out } => {
            emit(
                &json!({
                    "available": metrics::available_metrics(),
                    "unavailable": metrics::unavailable_metrics(),
                    "schema": metrics::schema_dict(),
                }),
                &out,
            );
            0
        }
        Command::CleanupOwned {
            file,
            tolerance_s,
            out,
        } => {
            // Terminate ONLY owned, still-verified PIDs (name + creation time).
            let killed = crate::owned::cleanup(&file, tolerance_s);
            emit(
                &json!({"file": file.display().to_string(), "killed": killed}),
                &out,
            );
            0
        }
        Command::GenRunConfig {
            template,
            out,
            prompt,
            owned_pids,
            monitor_csv,
            bench,
            name_suffix,
        } => {
            let args = crate::genconfig::GenArgs {
                template,
                out: out.clone(),
                prompt,
                owned_pids,
                monitor_csv,
                bench,
                name_suffix,
            };
            match crate::genconfig::generate(&args) {
                Ok(()) => {
                    eprintln!("wrote {}", out.display());
                    0
                }
                Err(e) => {
                    eprintln!("gen-run-config FAILED (fail-closed, no output written): {e}");
                    2
                }
            }
        }
        Command::Telemetry {
            file,
            rpc_file,
            sched_file,
            expert_file,
            placement,
            compare_diag,
            diag_tolerance,
            diag_overlap,
            out,
        } => {
            let text = match std::fs::read_to_string(&file) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("telemetry: cannot read {}: {e}", file.display());
                    return 2;
                }
            };
            let ingested = match crate::telemetry::ingest(&text) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("telemetry: ingest failed: {e}");
                    return 2;
                }
            };
            let phases = crate::telemetry::validate_phases(&ingested);
            let mut result = json!({
                "file": file.display().to_string(),
                "schema": ingested.schema,
                "node": ingested.node,
                "line_count": ingested.line_count,
                "schema_mismatch": ingested.schema_mismatch,
                "phases": phases,
                "counters": ingested.counters,
                "placement_detail_count": ingested.placements.len(),
            });
            let mut rc = 0;
            if !ingested.schema_mismatch.is_empty() {
                rc = 1;
            }
            // M2-1: RPC telemetry ingestion + consistency validation (optional).
            if let Some(rpc_path) = &rpc_file {
                let rpc_text = match std::fs::read_to_string(rpc_path) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!(
                            "telemetry: cannot read rpc file {}: {e}",
                            rpc_path.display()
                        );
                        return 2;
                    }
                };
                match crate::telemetry::ingest_rpc(&rpc_text) {
                    Ok(rpc) => {
                        let issues = crate::telemetry::validate_rpc_consistency(&rpc);
                        result
                            .as_object_mut()
                            .unwrap()
                            .insert("rpc".into(), crate::telemetry::rpc_benchmark_summary(&rpc));
                        if !issues.is_empty() {
                            rc = 1;
                            eprintln!("telemetry: {} RPC consistency issue(s)", issues.len());
                        }
                    }
                    Err(e) => {
                        eprintln!("telemetry: rpc ingest failed: {e}");
                        return 2;
                    }
                }
            }
            // M2-2: scheduler/execution telemetry ingestion + validation.
            if let Some(sched_path) = &sched_file {
                let sched_text = match std::fs::read_to_string(sched_path) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!(
                            "telemetry: cannot read sched file {}: {e}",
                            sched_path.display()
                        );
                        return 2;
                    }
                };
                match crate::telemetry::ingest_sched(&sched_text) {
                    Ok(sched) => {
                        let issues = crate::telemetry::validate_sched_consistency(&sched);
                        result.as_object_mut().unwrap().insert(
                            "sched".into(),
                            crate::telemetry::sched_benchmark_summary(&sched),
                        );
                        if !issues.is_empty() {
                            rc = 1;
                            eprintln!("telemetry: {} scheduler consistency issue(s)", issues.len());
                        }
                    }
                    Err(e) => {
                        eprintln!("telemetry: sched ingest failed: {e}");
                        return 2;
                    }
                }
            }
            // M2-3: expert/engram/SSD-IO telemetry ingestion + validation.
            if let Some(expert_path) = &expert_file {
                let expert_text = match std::fs::read_to_string(expert_path) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!(
                            "telemetry: cannot read expert file {}: {e}",
                            expert_path.display()
                        );
                        return 2;
                    }
                };
                match crate::telemetry::ingest_expert(&expert_text) {
                    Ok(expert) => {
                        let issues = crate::telemetry::validate_expert_consistency(&expert);
                        result.as_object_mut().unwrap().insert(
                            "expert".into(),
                            crate::telemetry::expert_benchmark_summary(&expert),
                        );
                        if !issues.is_empty() {
                            rc = 1;
                            eprintln!("telemetry: {} expert consistency issue(s)", issues.len());
                        }
                    }
                    Err(e) => {
                        eprintln!("telemetry: expert ingest failed: {e}");
                        return 2;
                    }
                }
            }
            // placement validation (optional)
            if placement.len() >= 5 {
                let parse = placement
                    .iter()
                    .take(5)
                    .filter_map(|s| s.parse::<i32>().ok())
                    .collect::<Vec<_>>();
                if parse.len() == 5 {
                    let devs: Vec<String> = if placement.len() >= 6 {
                        placement[5].split(',').map(|s| s.to_string()).collect()
                    } else {
                        vec!["CUDA0".to_string(), "RPC0".to_string()]
                    };
                    let exp = crate::telemetry::PlacementExpectation {
                        n_layer: parse[0],
                        n_gpu_layers: parse[1],
                        ts: [parse[2] as f64, parse[3] as f64],
                        ncmoe: parse[4],
                        device_names: [
                            devs.first().cloned().unwrap_or_default(),
                            devs.get(1).cloned().unwrap_or_default(),
                        ],
                    };
                    let mismatches = crate::telemetry::validate_placement(&ingested, &exp);
                    result
                        .as_object_mut()
                        .unwrap()
                        .insert("placement_mismatches".into(), json!(mismatches));
                    if !mismatches.is_empty() {
                        rc = 1;
                    }
                } else {
                    eprintln!(
                        "telemetry: --placement needs 5 integers (n_layer ngl ts_a ts_b ncmoe)"
                    );
                    rc = 2;
                }
            }
            // diag comparison (optional)
            if let Some(other) = &compare_diag {
                let other_text = match std::fs::read_to_string(other) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("telemetry: cannot read {}: {e}", other.display());
                        return 2;
                    }
                };
                let other_ing = match crate::telemetry::ingest(&other_text) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("telemetry: ingest failed for {}: {e}", other.display());
                        return 2;
                    }
                };
                match (&ingested.diag, &other_ing.diag) {
                    (Some(a), Some(b)) => {
                        let mut tol = crate::telemetry::DiagTolerances::default();
                        if let Some(d) = diag_tolerance {
                            tol.score_delta_max = d;
                        }
                        if let Some(o) = diag_overlap {
                            tol.topk_overlap_min = o;
                        }
                        let cmp = crate::telemetry::compare_diag(a, b, &tol);
                        result.as_object_mut().unwrap().insert(
                            "diag_comparison".into(),
                            serde_json::to_value(&cmp).unwrap(),
                        );
                        if !cmp.pass {
                            rc = 1;
                        }
                    }
                    _ => {
                        eprintln!(
                            "telemetry: diag comparison requested but one file has no diag record"
                        );
                        rc = 1;
                    }
                }
            }
            // missing required phases are reported unavailable, not fatal by
            // themselves (a partial run legitimately lacks some phases).
            emit(&result, &out);
            rc
        }
        Command::Oracle {
            reference,
            got,
            diag_tolerance,
            diag_overlap,
            cosine_min,
            kl_max,
            min_tokens,
            bit_exact,
            golden_text,
            native_text,
            out,
        } => {
            let args = crate::oracle::OracleArgs {
                reference,
                got,
                diag_tolerance,
                diag_overlap,
                cosine_min,
                kl_max,
                min_tokens,
                bit_exact,
                golden_text,
                native_text,
                out,
            };
            crate::oracle::run(&args)
        }
        Command::Selftest { mode, .. } => {
            // Internal test hooks used by the test-suite fake engines.
            match mode.as_str() {
                // Phase D wrapper functional tests: fixture "engines" that
                // exercise the real runner/monitor/classifier paths without
                // any model loading.
                "phase-d-ok" => {
                    // informational native stderr + valid perf lines, exit 0;
                    // stdout carries valid llama-bench JSON so the same
                    // fixture serves completion AND bench workflow tests
                    eprintln!("0.00.000 I common_perf_print:        load time =    123.45 ms");
                    eprintln!("0.00.001 I common_perf_print: prompt eval time =    500.00 ms /   227 tokens (   2.20 ms per token,   454.55 tokens per second)");
                    eprintln!("0.00.002 I common_perf_print:        eval time =   1000.00 ms /    31 runs   (  32.26 ms per token,    31.00 tokens per second)");
                    println!(
                        "[{{\"model_filename\":\"fixture\",\"n_prompt\":512,\"n_gen\":0,\"avg_ts\":5.0,\"stddev_ts\":0.1}},{{\"model_filename\":\"fixture\",\"n_prompt\":0,\"n_gen\":64,\"avg_ts\":2.0,\"stddev_ts\":0.05}}]"
                    );
                    0
                }
                "phase-d-eos" => {
                    // immediate EOS: exit 0 but INVALID metrics (fail-closed)
                    eprintln!("0.00.000 I common_perf_print:        load time =     99.00 ms");
                    eprintln!("0.00.001 I common_perf_print: prompt eval time =    100.00 ms /    10 tokens (  10.00 ms per token,   100.00 tokens per second)");
                    eprintln!("0.00.002 I common_perf_print:        eval time =      0.00 ms /     1 runs   (   0.00 ms per token,      inf tokens per second)");
                    0
                }
                "phase-d-fail" => {
                    eprintln!("fixture informational stderr before failing");
                    2
                }
                "phase-d-bench" => {
                    // minimal valid llama-bench JSON on stdout
                    println!(
                        "[{{\"model_filename\":\"fixture\",\"n_prompt\":512,\"n_gen\":0,\"avg_ts\":5.0,\"stddev_ts\":0.1}},{{\"model_filename\":\"fixture\",\"n_prompt\":0,\"n_gen\":64,\"avg_ts\":2.0,\"stddev_ts\":0.05}}]"
                    );
                    0
                }
                "bench" => {
                    println!("FakeGPU test fixture");
                    0
                }
                "slow" => {
                    std::thread::sleep(std::time::Duration::from_secs(30));
                    0
                }
                "fail" => 3,
                _ => 2,
            }
        }
    }
}

pub fn run() -> i32 {
    // Install the Ctrl+C handler once per process; a second install attempt
    // (e.g. nested invocation) is ignored — the global token still works.
    let _ = crate::cancel::install_global_handler();
    let cli = Cli::parse();
    main_cli(cli)
}
