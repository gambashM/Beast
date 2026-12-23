//! Beast M4: contiguous full-layer stage placement planner (`beast-check plan`).
//!
//! Computes the contiguous stage assignment for a distributed llama.cpp run
//! (RPC0 = Mac Metal stage + output, CUDA0/CPU = Windows remainder) and emits
//! the LIVE-VERIFIED primary recipe (2026-12-18 sweep, M4-COMPLETE.md):
//!
//!   **pure 2-stage boundary placement** `-ngl <n+1-stage_start> --device
//!   CUDA0,RPC0 -sm layer -ts 0,1` - ZERO `-ot`, ZERO `-ncmoe`. `i_gpu_start =
//!   n_layers + 1 - ngl` (llama-model.cpp:1964), so `-ngl` alone moves the
//!   stage boundary: layers `stage_start..n-1` (+ output) land on the RPC
//!   device as FULL contiguous layers (experts included), everything else on
//!   Windows CPU; `-ts 0,1` gives CUDA0 zero GPU layers.
//!
//! Why not `-ot` (live finding): (1) RPC0 is not registered at `-ot` parse
//! time (available buffer types: CPU, CUDA0); (2) `-ot` moves weight tensors
//! ONLY - never `layer_dev` or the KV cache - so layers keep their `-ts`
//! device and the scheduler explodes (live: 472 splits/tok, TG 0.57). The
//! `-ot` machinery itself is real (first-match-wins,
//! `src/llama-model-loader.cpp:1425-1451`) and stays emitted as INFORMATIONAL
//! output for CPU/CUDA0-only weight moves, flagged by `ot_live_status`.
//!
//! Capacity model (deterministic, documented in the output):
//!   * per-layer sizes come from GGUF headers (`--gguf`, header-only scan -
//!     never touches the tensor data section) or uniform manual estimates
//!     (`--layers/--layer-mib/--attn-mib`);
//!   * the RPC0 stage is the maximal contiguous TOP layer range whose full
//!     per-layer totals (attention + ALL experts + shared) fit `--rpc-mib`
//!     (or exactly `--stage-layers N`), stopping at any `--pin-cpu-layers`
//!     entry (e.g. engram layers 1,14);
//!   * CUDA0 attention sizing is advisory (the live winner uses no CUDA0).
//!
//! The estimate simulates the per-token device sequence (attn+exps per layer,
//! consecutive same-device collapsed, output on the RPC device) for both the
//! planned map and a stock `-ngl/-ts/-ncmoe` baseline (replicating the
//! `upper_bound` split of `src/llama-model.cpp:1964-1976`) and reports
//! transitions + RPC0<->CPU bounces for each (DIRECTED counts; a per-layer
//! round trip = 2).

use regex::Regex;
use serde_json::{json, Value};

use crate::gguf_manifest::HeaderTensor;

const MIB: u64 = 1024 * 1024;

/// Mirrors LLM_FFN_EXPS_REGEX (`common/common.h:1310`):
/// `\.ffn_(up|down|gate|gate_up)_(ch|)exps` - routed AND shared experts.
const EXPS_REGEX: &str = r"\.ffn_(up|down|gate|gate_up)_(ch)?exps";

#[derive(Debug, Clone)]
pub struct PlanOptions {
    pub rpc_mib: f64,
    pub cuda_mib: f64,
    pub cpu_mib: Option<f64>,
    pub pin_cpu_layers: Vec<usize>,
    pub rpc_buft: String,
    pub cuda_buft: String,
    pub cpu_buft: String,
    /// Stock baseline for the reduction estimate: `-ngl` value.
    pub baseline_ngl: Option<usize>,
    /// Stock baseline `-ts` ratios (comma list, default "1,5").
    pub baseline_ts: String,
    /// Stock baseline `-ncmoe` (default: every non-stage layer's experts on
    /// CPU = stage_start, i.e. the same expert split as the plan).
    pub baseline_ncmoe: Option<usize>,
    /// `-ts` passed through to the recommended command (affects only non-blk
    /// tensors: embeddings/output).
    pub ts: String,
    /// Exact desired stage size (contiguous top layers). When set, the stage
    /// takes exactly this many layers unless a pin or the RPC budget caps it
    /// (an advisory note is emitted when capped). Sweep arms use this to hit
    /// N=5 / N=8 without hand-computing budgets.
    pub stage_layers: Option<usize>,
    /// Verbatim extra `-ot` entries appended after the generated ones.
    pub extra_ot: String,
    /// Endpoint for the recommended `--rpc` flag (informational).
    pub rpc_endpoint: String,
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            rpc_mib: 0.0,
            cuda_mib: 0.0,
            cpu_mib: None,
            pin_cpu_layers: Vec::new(),
            rpc_buft: "RPC0".to_string(),
            cuda_buft: "CUDA0".to_string(),
            cpu_buft: "CPU".to_string(),
            baseline_ngl: None,
            baseline_ts: "1,5".to_string(),
            baseline_ncmoe: None,
            ts: "1,5".to_string(),
            stage_layers: None,
            extra_ot: String::new(),
            rpc_endpoint: "HOST:PORT".to_string(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LayerStat {
    pub total: u64,
    pub attn: u64,
    pub exps: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct OtEntry {
    pub pattern: String,
    pub buft: String,
    pub note: String,
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB as f64
}

pub fn parse_pins(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let n: usize = part
            .parse()
            .map_err(|_| format!("invalid --pin-cpu-layers entry '{part}'"))?;
        if !out.contains(&n) {
            out.push(n);
        }
    }
    Ok(out)
}

fn parse_ts(s: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let f: f64 = part
            .parse()
            .map_err(|_| format!("invalid -ts entry '{part}'"))?;
        if f < 0.0 {
            return Err(format!("negative -ts ratio {f}"));
        }
        out.push(f);
    }
    if out.is_empty() {
        return Err("empty -ts".to_string());
    }
    Ok(out)
}

/// Aggregated non-blk tensors (name, bytes) - type alias keeps the
/// aggregate_layers signature readable (clippy type_complexity).
type NonBlkTensors = Vec<(String, u64)>;

/// Aggregate header tensors into per-layer stats + a non-blk remainder list.
pub fn aggregate_layers(
    tensors: &[HeaderTensor],
) -> Result<(Vec<LayerStat>, NonBlkTensors, usize), String> {
    let layer_re = Regex::new(r"^blk\.(\d+)\.").map_err(|e| e.to_string())?;
    let exps_re = Regex::new(EXPS_REGEX).map_err(|e| e.to_string())?;
    let mut max_layer: Option<usize> = None;
    let mut per_layer: Vec<(usize, LayerStat)> = Vec::new();
    let mut non_blk: Vec<(String, u64)> = Vec::new();
    for t in tensors {
        if let Some(c) = layer_re.captures(&t.name) {
            let l: usize = c[1]
                .parse()
                .map_err(|e| format!("bad layer in {}: {e}", t.name))?;
            let is_exps = exps_re.is_match(&t.name);
            per_layer.push((
                l,
                LayerStat {
                    total: t.nbytes,
                    attn: if is_exps { 0 } else { t.nbytes },
                    exps: if is_exps { t.nbytes } else { 0 },
                },
            ));
            max_layer = Some(max_layer.map_or(l, |m: usize| m.max(l)));
        } else {
            non_blk.push((t.name.clone(), t.nbytes));
        }
    }
    let n = max_layer.map(|m| m + 1).unwrap_or(0);
    if n == 0 {
        return Err("no blk.<L>.* tensors found - cannot infer layer count".to_string());
    }
    let mut stats = vec![LayerStat::default(); n];
    for (l, st) in per_layer {
        let s = &mut stats[l];
        s.total += st.total;
        s.attn += st.attn;
        s.exps += st.exps;
    }
    non_blk.sort();
    Ok((stats, non_blk, n))
}

/// Simulate the per-token device sequence for a placement map and count
/// transitions + RPC<->CPU bounces. `seq` = one entry per graph node segment
/// in execution order (consecutive duplicates collapsed by the caller's data).
pub fn simulate(seq: &[String], rpc_device: &str) -> (i64, i64) {
    let mut transitions = 0;
    let mut rpc_cpu = 0;
    for w in seq.windows(2) {
        if w[0] == w[1] {
            continue;
        }
        transitions += 1;
        if (w[0] == rpc_device && w[1] == "CPU") || (w[0] == "CPU" && w[1] == rpc_device) {
            rpc_cpu += 1;
        }
    }
    (transitions, rpc_cpu)
}

/// Per-layer node sequence for a placement map: [attn_dev, exps_dev] per layer
/// (deduplicated when equal), then the output layer on `rpc_device`.
fn layer_sequence(
    n: usize,
    attn_dev: &[String],
    exps_dev: &[String],
    rpc_device: &str,
) -> Vec<String> {
    let mut seq = Vec::new();
    for l in 0..n {
        for d in [&attn_dev[l], &exps_dev[l]] {
            if seq.last() != Some(d) {
                seq.push(d.clone());
            }
        }
    }
    if seq.last().map(String::as_str) != Some(rpc_device) {
        seq.push(rpc_device.to_string());
    }
    seq
}

/// Replicate the stock llama.cpp layer->device split
/// (`src/llama-model.cpp:1964-1976`): i_gpu_start + upper_bound on the
/// normalized cumulative -ts ratios. Returns per-layer device names.
pub fn baseline_layer_devices(
    n_layers: usize,
    ngl: usize,
    ts: &[f64],
    rpc_device: &str,
    cuda_device: &str,
) -> Vec<String> {
    let n_layer_all = n_layers;
    let i_gpu_start = n_layer_all.saturating_add(1).saturating_sub(ngl);
    let act_gpu_layers = ngl.min(n_layer_all + 1);
    // normalized cumulative splits (llama-model.cpp:1954-1962)
    let sum: f64 = ts.iter().sum();
    let mut cum = Vec::with_capacity(ts.len());
    let mut acc = 0.0;
    for t in ts {
        acc += t;
        cum.push(if sum != 0.0 {
            acc / sum
        } else {
            (cum.len() + 1) as f64 / ts.len() as f64
        });
    }
    let gpu_devices: Vec<&str> = cum
        .iter()
        .enumerate()
        .map(|(i, _)| {
            // device order: last -ts entry = the RPC device (matches
            // --device CUDA0,RPC0 + -ts 1,5); earlier entries = CUDA0.
            if i + 1 == cum.len() {
                rpc_device
            } else {
                cuda_device
            }
        })
        .collect();
    let mut devs = vec!["CPU".to_string(); n_layer_all];
    for (il, dev) in devs.iter_mut().enumerate() {
        if il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers {
            continue; // CPU
        }
        let frac = (il - i_gpu_start) as f64 / act_gpu_layers as f64;
        // upper_bound(cum, frac): first index with cum > frac
        let idx = cum.iter().position(|c| *c > frac).unwrap_or(cum.len() - 1);
        *dev = gpu_devices[idx.min(gpu_devices.len() - 1)].to_string();
    }
    devs
}

/// The planner entry point. `tensors` = header scan results (GGUF mode) or
/// empty (manual mode, where `manual` supplies uniform layer stats).
pub fn plan(
    tensors: &[HeaderTensor],
    manual: Option<(usize, f64, f64)>, // (layers, layer_mib, attn_mib)
    opts: &PlanOptions,
) -> Result<Value, String> {
    let (stats, non_blk, n) = match manual {
        Some((layers, layer_mib, attn_mib)) => {
            if layers == 0 {
                return Err("--layers must be > 0".to_string());
            }
            if attn_mib > layer_mib {
                return Err("--attn-mib cannot exceed --layer-mib".to_string());
            }
            let total = (layer_mib * MIB as f64) as u64;
            let attn = (attn_mib * MIB as f64) as u64;
            (
                vec![
                    LayerStat {
                        total,
                        attn,
                        exps: total - attn,
                    };
                    layers
                ],
                Vec::new(),
                layers,
            )
        }
        None => aggregate_layers(tensors)?,
    };
    // pins arrive pre-parsed from the CLI; library callers set the vec directly.
    let pins = opts.pin_cpu_layers.clone();

    let rpc_budget = opts.rpc_mib * MIB as f64;
    let cuda_budget = opts.cuda_mib * MIB as f64;
    // advisory notes (budget caps, pins, empty stage, CPU residency)
    let mut cpu_note: Vec<String> = Vec::new();

    // 1. contiguous TOP stage on RPC0 (stop at pins / budget / --stage-layers).
    let mut stage: Vec<usize> = Vec::new();
    let mut remaining = rpc_budget;
    let mut l = n.saturating_sub(1) as isize;
    while l >= 0 {
        let li = l as usize;
        if let Some(want) = opts.stage_layers {
            if stage.len() >= want {
                break;
            }
        }
        if pins.contains(&li) {
            break;
        }
        let need = stats[li].total as f64;
        if need > remaining {
            break;
        }
        remaining -= need;
        stage.push(li);
        l -= 1;
    }
    stage.reverse(); // ascending
    let stage_start = stage.first().copied().unwrap_or(n);
    if let Some(want) = opts.stage_layers {
        if stage.len() < want {
            cpu_note.push(format!(
                "--stage-layers {want} capped to {} layer(s) by --rpc-mib {:.0} / pins \
                 {:?} (stage = {})",
                stage.len(),
                opts.rpc_mib,
                pins,
                if stage.is_empty() {
                    "empty".to_string()
                } else {
                    format!("{}-{}", stage.first().unwrap(), stage.last().unwrap())
                }
            ));
        }
    }

    // 2. CUDA0 attention for remaining layers (top-down greedy, first-fit).
    let mut cuda: Vec<usize> = Vec::new();
    let mut cuda_remaining = cuda_budget;
    let mut l = stage_start as isize - 1;
    while l >= 0 {
        let li = l as usize;
        if pins.contains(&li) {
            l -= 1;
            continue; // pinned layers stay fully CPU
        }
        let need = stats[li].attn as f64;
        if need <= cuda_remaining {
            cuda_remaining -= need;
            cuda.push(li);
        }
        l -= 1;
    }
    cuda.sort();

    // 3. CPU = everything else (incl. layer 0, pins, non-cuda layers).
    let cpu: Vec<usize> = (0..n)
        .filter(|li| !stage.contains(li) && !cuda.contains(li))
        .collect();

    // 4. per-layer device maps.
    let mut attn_dev = vec![opts.cpu_buft.clone(); n];
    let mut exps_dev = vec![opts.cpu_buft.clone(); n];
    for li in &cuda {
        attn_dev[*li] = opts.cuda_buft.clone();
        // experts stay CPU
    }
    for li in &stage {
        attn_dev[*li] = opts.rpc_buft.clone();
        exps_dev[*li] = opts.rpc_buft.clone();
    }

    // 5. -ot entries, ordered for first-match-wins (llama-model-loader.cpp:1427-1451).
    let alt = |v: &[usize]| -> String {
        v.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join("|")
    };
    let mut entries: Vec<OtEntry> = Vec::new();
    if !cuda.is_empty() {
        // ORDER MATTERS (first-match-wins): the CUDA0-layers' experts->CPU
        // entry must precede the CUDA0-layers all->CUDA0 entry, otherwise the
        // all-layer pattern would shadow the expert override.
        entries.push(OtEntry {
            pattern: format!(
                r"blk\.({})\.ffn_(up|down|gate|gate_up)_(ch)?exps",
                alt(&cuda)
            ),
            buft: opts.cpu_buft.clone(),
            note: "CUDA0 layers: routed+shared experts stay on CPU".into(),
        });
        entries.push(OtEntry {
            pattern: format!(r"blk\.({})\.", alt(&cuda)),
            buft: opts.cuda_buft.clone(),
            note: "CUDA0 layers: attention + norms on Windows GPU".into(),
        });
    }
    if !stage.is_empty() {
        entries.push(OtEntry {
            pattern: format!(r"blk\.({})\.", alt(&stage)),
            buft: opts.rpc_buft.clone(),
            note: "Mac stage: FULL layers (attention + ALL experts) contiguous on MTL0".into(),
        });
    }
    if !cpu.is_empty() {
        entries.push(OtEntry {
            pattern: format!(r"blk\.({})\.", alt(&cpu)),
            buft: opts.cpu_buft.clone(),
            note: "Windows CPU layers (attention + experts; includes pins + layer 0)".into(),
        });
    }
    let ot_string = {
        let mut s = entries
            .iter()
            .map(|e| format!("{}={}", e.pattern, e.buft))
            .collect::<Vec<_>>()
            .join(",");
        if !opts.extra_ot.trim().is_empty() {
            if !s.is_empty() {
                s.push(',');
            }
            s.push_str(opts.extra_ot.trim());
        }
        s
    };

    // 6. estimates: planned vs stock baseline.
    let planned_seq = layer_sequence(n, &attn_dev, &exps_dev, &opts.rpc_buft);
    let (p_trans, p_bounces) = simulate(&planned_seq, &opts.rpc_buft);

    let base_ngl = opts.baseline_ngl.unwrap_or(n);
    let base_ts = parse_ts(&opts.baseline_ts)?;
    // baseline device list needs >= as many GPU devices as -ts entries
    let base_devs = baseline_layer_devices(n, base_ngl, &base_ts, &opts.rpc_buft, &opts.cuda_buft);
    let base_ncmoe = opts.baseline_ncmoe.unwrap_or(stage_start);
    let b_attn = base_devs.clone();
    let mut b_exps = vec![opts.cpu_buft.clone(); n];
    for li in 0..n {
        if li >= base_ncmoe {
            b_exps[li] = base_devs[li].clone();
        }
    }
    let base_seq = layer_sequence(n, &b_attn, &b_exps, &opts.rpc_buft);
    let (b_trans, b_bounces) = simulate(&base_seq, &opts.rpc_buft);

    // 7. advisory CPU-residency check.
    let cpu_experts_mib: f64 = cpu
        .iter()
        .chain(cuda.iter())
        .map(|li| mib(stats[*li].exps))
        .sum();
    if let Some(cm) = opts.cpu_mib {
        if cpu_experts_mib > cm {
            cpu_note.push(format!(
                "CPU-resident expert bytes {:.0} MiB exceed --cpu-mib {:.0} MiB: experts \
                 will be mmap/SSD-paged (the §2a regime; M6/M7 hot-expert cache is the \
                 follow-on)",
                cpu_experts_mib, cm
            ));
        }
    }
    if stage.is_empty() {
        cpu_note.push(
            "--rpc-mib too small for even the top layer: EMPTY stage (no Mac \
                       placement); check budgets"
                .to_string(),
        );
    }
    for pin in &pins {
        if *pin >= n {
            cpu_note.push(format!(
                "--pin-cpu-layers entry {pin} >= n_layers {n} (ignored)"
            ));
        }
    }

    let layers_json: Vec<Value> = (0..n)
        .map(|li| {
            json!({
                "layer": li,
                "total_mib": (mib(stats[li].total) * 100.0).round() / 100.0,
                "attn_mib": (mib(stats[li].attn) * 100.0).round() / 100.0,
                "exps_mib": (mib(stats[li].exps) * 100.0).round() / 100.0,
                "device": attn_dev[li],
                "experts_device": exps_dev[li],
                "pinned_cpu": pins.contains(&li),
            })
        })
        .collect();

    let stage_mib: f64 = stage.iter().map(|li| mib(stats[*li].total)).sum();

    // LIVE-VERIFIED primary recipe (2026-12-18 sweep, M4-COMPLETE.md): pure
    // 2-stage boundary placement via -ngl + -ts. i_gpu_start = n+1-ngl, so
    // -ngl (n+1-stage_start) puts exactly layers stage_start..n-1 (+ output)
    // on the RPC device as FULL layers (experts included - no -ncmoe), the
    // rest on Windows CPU; -ts 0,1 gives CUDA0 zero GPU layers. The -ot route
    // to an RPC0 stage is INVALIDATED live (RPC0 unregistered at -ot parse
    // time; -ot never moves layer_dev/KV) - ot_* fields are informational.
    let recipe_ngl = n.saturating_add(1).saturating_sub(stage_start);
    let recipe_flags = format!(
        "-ngl {ngl} --device {cuda},{rpc} -sm layer -ts 0,1",
        ngl = recipe_ngl,
        cuda = opts.cuda_buft,
        rpc = opts.rpc_buft
    );
    let recommended = format!(
        "-ngl {ngl} --device {cuda},{rpc} --rpc {ep} -sm layer -ts 0,1",
        ngl = recipe_ngl,
        cuda = opts.cuda_buft,
        rpc = opts.rpc_buft,
        ep = opts.rpc_endpoint
    );

    Ok(json!({
        "n_layers": n,
        "mode": if manual.is_some() { "manual" } else { "gguf" },
        "budgets_mib": { "rpc": opts.rpc_mib, "cuda": opts.cuda_mib, "cpu": opts.cpu_mib },
        "pins": pins,
        "stage": {
            "layers": stage,
            "range": if stage.is_empty() { Value::Null } else {
                json!(format!("{}-{}", stage.first().unwrap(), stage.last().unwrap()))
            },
            "total_mib": (stage_mib * 100.0).round() / 100.0,
            "rpc_budget_mib": opts.rpc_mib,
        },
        "cuda0_attention_layers": cuda,
        "cpu_layers": cpu,
        "layers": layers_json,
        "non_blk_tensors": non_blk.iter().map(|(name, b)| json!({
            "name": name, "mib": (mib(*b) * 100.0).round() / 100.0
        })).collect::<Vec<_>>(),
        "ot_entries": entries.iter().map(|e| json!({
            "pattern": e.pattern, "buft": e.buft, "note": e.note
        })).collect::<Vec<_>>(),
        "ot_flags": ot_string,
        "ot_live_status": "ot_entries/ot_flags are INFORMATIONAL for stage placement - \
                           the -ot route to an RPC0 stage was INVALIDATED by the \
                           2026-12-18 live sweep: (1) RPC0 is not registered at -ot \
                           parse time (available buffer types: CPU, CUDA0); (2) -ot moves \
                           weight tensors ONLY, not layer_dev/KV cache - layers keep their \
                           -ts device and the scheduler explodes (live: 472 splits/tok, \
                           TG 0.57). Use stage_boundary_recipe. -ot remains valid for \
                           CPU/CUDA0-only weight moves.",
        "stage_boundary_recipe": {
            "ngl": recipe_ngl,
            "device": format!("{},{}", opts.cuda_buft, opts.rpc_buft),
            "ts": "0,1",
            "flags": recipe_flags,
            "explanation": format!(
                "layers {start}..{last} + output on {rpc} as FULL contiguous layers \
                 (attention + ALL experts; no -ncmoe); layers 0..{start} on Windows CPU; \
                 -ts 0,1 gives {cuda} zero GPU layers. i_gpu_start = n_layers + 1 - ngl, \
                 hence ngl = {ngl}. LIVE-VERIFIED WINNER 2026-12-18: -ngl 8 (stage 33-39) \
                 -> TG 2.16 tok/s, 6 splits/tok, ~0 RPC<->CPU bounces/tok, load 86 s.",
                start = stage_start,
                last = n.saturating_sub(1),
                rpc = opts.rpc_buft,
                cuda = opts.cuda_buft,
                ngl = recipe_ngl
            ),
        },
        "recommended_cmd_fragment": recommended,
        "estimate": {
            "baseline_recipe": format!("-ngl {base_ngl} -ts {} -ncmoe {base_ncmoe}", opts.baseline_ts),
            "baseline": { "transitions_per_tok": b_trans, "rpc_cpu_bounces_per_tok": b_bounces },
            "planned": { "transitions_per_tok": p_trans, "rpc_cpu_bounces_per_tok": p_bounces },
            "delta": {
                "transitions": p_trans - b_trans,
                "rpc_cpu_bounces": p_bounces - b_bounces,
            },
            "assumption": "per-token device sequence = [attn_dev, exps_dev] per layer \
                           (consecutive duplicates collapsed) + output on the RPC device; \
                           splits ~= transitions + 1; rpc_cpu_bounces counts DIRECTED \
                           transitions (a per-layer CPU->RPC0->CPU round trip = 2; the \
                           archived M2 §2b '32x bounces' counted round trips)",
        },
        "notes": {
            "layer0": "layer 0 is forced to CPU by the loader (llama-model.cpp:1978-1980) \
                       regardless of -ot",
            "non_blk": "non-blk tensors (token_embd/output/norms) follow -ts; keep output \
                        on the RPC device (stage-adjacent) and consider pinning \
                        token_embd to CPU via --extra-ot to collapse the bottom seam",
            "m3": "with ggml-rpc-server --model-dir pointing at local shards, M3 LOAD_TENSOR \
                   makes stage (re)provisioning cheap; without it the stock RPC -c hash \
                   cache serves repeat runs",
            "precedence": "-ot entries are first-match-wins in emitted order \
                           (llama-model-loader.cpp:1427-1451); do not reorder",
            "cpu_advisory": cpu_note,
        },
    }))
}

/// Parse the emitted `-ot` string back into (pattern, buft) pairs - used by
/// tests and the sweep harness to validate syntax without launching anything.
pub fn parse_ot_flags(ot: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for part in ot.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let pos = part
            .find('=')
            .ok_or_else(|| format!("invalid -ot entry (no '='): '{part}'"))?;
        let pattern = part[..pos].to_string();
        let buft = part[pos + 1..].to_string();
        if pattern.is_empty() || buft.is_empty() {
            return Err(format!("invalid -ot entry (empty pattern/buft): '{part}'"));
        }
        // validate the pattern compiles (same ECMAScript flavor as std::regex)
        Regex::new(&pattern).map_err(|e| format!("invalid -ot regex '{pattern}': {e}"))?;
        out.push((pattern, buft));
    }
    Ok(out)
}

/// First-match-wins resolution of a tensor name against ordered -ot entries
/// (mirrors llama-model-loader.cpp:1427-1451). Returns the winning buft or
/// None (tensor follows the stock split).
pub fn resolve_ot(name: &str, entries: &[(String, String)]) -> Option<String> {
    for (pattern, buft) in entries {
        let re = Regex::new(pattern).ok()?;
        if re.is_match(name) {
            return Some(buft.clone());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ht(name: &str, nbytes: u64) -> HeaderTensor {
        HeaderTensor {
            name: name.to_string(),
            shard: "s0.gguf".into(),
            nbytes,
            offset: 0,
        }
    }

    fn opts_with(rpc: f64, cuda: f64, pins: &str) -> PlanOptions {
        PlanOptions {
            rpc_mib: rpc,
            cuda_mib: cuda,
            pin_cpu_layers: parse_pins(pins).unwrap_or_default(),
            ..Default::default()
        }
    }

    #[test]
    fn pins_parse() {
        assert_eq!(parse_pins("1,14").unwrap(), vec![1, 14]);
        assert_eq!(parse_pins("").unwrap(), Vec::<usize>::new());
        assert_eq!(parse_pins(" 3 , 3 ").unwrap(), vec![3]);
        assert!(parse_pins("x").is_err());
    }

    #[test]
    fn manual_mode_stage_cuda_cpu_split() {
        // 40 layers x 100 MiB (attn 30 / exps 70); rpc 400 -> stage [36..39]
        // (4 x 100 exactly); cuda 100 -> attn 30 fits for 35,34,33 (90), 32
        // would need 120 > 100 -> skipped (and nothing smaller fits since all
        // attn are equal).
        let v = plan(&[], Some((40, 100.0, 30.0)), &opts_with(400.0, 100.0, "")).unwrap();
        assert_eq!(v["n_layers"], 40);
        assert_eq!(v["stage"]["layers"], json!([36, 37, 38, 39]));
        assert_eq!(v["stage"]["total_mib"], 400.0);
        assert_eq!(v["cuda0_attention_layers"], json!([33, 34, 35]));
        // cpu = 0..32 inclusive (33 layers)
        assert_eq!(v["cpu_layers"].as_array().unwrap().len(), 33);
        assert_eq!(v["cpu_layers"][0], 0);
        assert_eq!(v["cpu_layers"][32], 32);
        // -ot entries: cuda-exps first, then cuda-all, then stage, then cpu-all
        let ents = v["ot_entries"].as_array().unwrap();
        assert_eq!(ents.len(), 4);
        assert!(ents[0]["pattern"].as_str().unwrap().contains("ffn_"));
        assert_eq!(ents[0]["buft"], "CPU");
        assert_eq!(ents[1]["buft"], "CUDA0");
        assert_eq!(ents[2]["buft"], "RPC0");
        assert!(ents[2]["pattern"].as_str().unwrap().contains("36|37|38|39"));
        assert_eq!(ents[3]["buft"], "CPU");
        // ot string round-trips through the parser
        let ot = v["ot_flags"].as_str().unwrap();
        let parsed = parse_ot_flags(ot).unwrap();
        assert_eq!(parsed.len(), 4);
    }

    #[test]
    fn first_match_wins_resolution_with_real_names() {
        // Realistic DeepSeek-style tensor names against the emitted entries.
        let v = plan(
            &[],
            Some((40, 100.0, 30.0)),
            &opts_with(400.0, 100.0, "1,14"),
        )
        .unwrap();
        let ents: Vec<(String, String)> = parse_ot_flags(v["ot_flags"].as_str().unwrap()).unwrap();
        // stage = 36..39 minus pins (1,14 not in range) -> [36..39]; pin 14 is
        // in the cpu set regardless.
        let cases = [
            ("blk.39.ffn_down_exps.weight", "RPC0"),  // stage experts
            ("blk.36.attn_q.weight", "RPC0"),         // stage attention
            ("blk.35.ffn_up_exps.weight", "CPU"),     // cuda layer experts (entry 1 wins)
            ("blk.33.ffn_gate_chexps.weight", "CPU"), // shared experts, cuda layer
            ("blk.35.attn_output.weight", "CUDA0"),   // cuda layer attention
            ("blk.14.ffn_up_exps.weight", "CPU"),     // pinned engram layer
            ("blk.14.attn_q.weight", "CPU"),          // pinned layer attention
            ("blk.0.attn_q.weight", "CPU"),           // layer 0
            ("blk.32.attn_q.weight", "CPU"),          // skipped-for-budget layer
        ];
        for (name, expect) in cases {
            assert_eq!(
                resolve_ot(name, &ents).as_deref(),
                Some(expect),
                "wrong buft for {name}"
            );
        }
        // non-blk tensors: no -ot match -> stock split decides (planner notes it)
        assert_eq!(resolve_ot("token_embd.weight", &ents), None);
        assert_eq!(resolve_ot("output.weight", &ents), None);
        assert_eq!(resolve_ot("output_norm.weight", &ents), None);
        // expert regex covers routed AND shared forms only
        let exps_re = Regex::new(EXPS_REGEX).unwrap();
        assert!(exps_re.is_match("blk.1.ffn_up_exps.weight"));
        assert!(exps_re.is_match("blk.1.ffn_gate_chexps.weight"));
        assert!(!exps_re.is_match("blk.1.attn_q.weight"));
        assert!(!exps_re.is_match("blk.1.ffn_norm.weight"));
    }

    #[test]
    fn pin_blocks_stage_contiguity() {
        // 20 layers x 100 MiB; huge rpc budget; pin 14 -> stage must stop at
        // 15 (contiguous top range cannot span the pinned layer).
        let v = plan(
            &[],
            Some((20, 100.0, 30.0)),
            &opts_with(5000.0, 0.0, "1,14"),
        )
        .unwrap();
        assert_eq!(v["stage"]["layers"], json!([15, 16, 17, 18, 19]));
        assert!(v["cpu_layers"].as_array().unwrap().contains(&json!(14)));
        assert!(v["cpu_layers"].as_array().unwrap().contains(&json!(1)));
    }

    #[test]
    fn estimate_baseline_vs_planned_small_case() {
        // 6 layers x 100 MiB; rpc 200 -> stage [4,5]; cuda 0 -> layers 0-3 CPU.
        // Planned sequence: CPU CPU CPU CPU RPC0 RPC0 (out) -> 1 transition,
        // 1 RPC<->CPU bounce.
        // Baseline (-ngl 6 -ts 1,5 -ncmoe 4): layer 0 CPU; layers 1..5 GPU with
        // CUDA0 = layer 1 (frac 0 < 1/6), RPC0 = layers 2-5; experts CPU for
        // layers < 4. Sequence: CPU | CUDA0 CPU | RPC0 CPU | RPC0 CPU | RPC0 |
        // RPC0 | out RPC0 -> 7 transitions, 5 RPC<->CPU bounces.
        let v = plan(&[], Some((6, 100.0, 30.0)), &opts_with(200.0, 0.0, "")).unwrap();
        let est = &v["estimate"];
        assert_eq!(est["planned"]["transitions_per_tok"], 1);
        assert_eq!(est["planned"]["rpc_cpu_bounces_per_tok"], 1);
        assert_eq!(est["baseline"]["transitions_per_tok"], 7);
        assert_eq!(est["baseline"]["rpc_cpu_bounces_per_tok"], 5);
        assert_eq!(est["delta"]["rpc_cpu_bounces"], -4);
    }

    #[test]
    fn gguf_mode_classifies_experts_and_layers() {
        // synthetic 2-shard model: blk.0 (attn + routed exps) + blk.1 (attn +
        // shared exps) + a non-blk tensor.
        let tensors = vec![
            ht("blk.0.attn_q.weight", 30 * MIB),
            ht("blk.0.ffn_up_exps.weight", 70 * MIB),
            ht("blk.1.attn_q.weight", 30 * MIB),
            ht("blk.1.ffn_gate_chexps.weight", 70 * MIB),
            ht("token_embd.weight", 10 * MIB),
        ];
        let v = plan(&tensors, None, &opts_with(100.0, 0.0, "")).unwrap();
        assert_eq!(v["n_layers"], 2);
        assert_eq!(v["mode"], "gguf");
        // layer totals: 100 MiB each; rpc 100 -> stage takes layer 1 only
        assert_eq!(v["stage"]["layers"], json!([1]));
        assert_eq!(v["layers"][0]["exps_mib"], 70.0);
        assert_eq!(v["layers"][0]["attn_mib"], 30.0);
        assert_eq!(v["layers"][1]["exps_mib"], 70.0);
        // non-blk reported, not placed
        let nb = v["non_blk_tensors"].as_array().unwrap();
        assert_eq!(nb.len(), 1);
        assert_eq!(nb[0]["name"], "token_embd.weight");
    }

    #[test]
    fn empty_stage_when_budget_too_small() {
        let v = plan(&[], Some((40, 100.0, 30.0)), &opts_with(50.0, 0.0, "")).unwrap();
        assert_eq!(v["stage"]["layers"], json!([]));
        assert!(v["stage"]["range"].is_null());
        let notes = v["notes"]["cpu_advisory"].as_array().unwrap();
        assert!(notes
            .iter()
            .any(|n| n.as_str().unwrap().contains("EMPTY stage")));
    }

    #[test]
    fn stage_layers_exact_count_and_cap() {
        // 40 layers x 100 MiB; want exactly 5 with ample budget
        let v = plan(
            &[],
            Some((40, 100.0, 30.0)),
            &PlanOptions {
                stage_layers: Some(5),
                rpc_mib: 10000.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(v["stage"]["layers"], json!([35, 36, 37, 38, 39]));
        // budget cap: 250 MiB fits only 2 -> advisory note
        let v2 = plan(
            &[],
            Some((40, 100.0, 30.0)),
            &PlanOptions {
                stage_layers: Some(5),
                rpc_mib: 250.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(v2["stage"]["layers"], json!([38, 39]));
        let notes = v2["notes"]["cpu_advisory"].as_array().unwrap();
        assert!(notes
            .iter()
            .any(|n| n.as_str().unwrap().contains("capped to 2")));
        // pin inside the wanted range stops contiguity below the pin
        let v3 = plan(
            &[],
            Some((40, 100.0, 30.0)),
            &PlanOptions {
                stage_layers: Some(6),
                rpc_mib: 10000.0,
                pin_cpu_layers: vec![37],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(v3["stage"]["layers"], json!([38, 39]));
    }

    #[test]
    fn stage_boundary_recipe_is_primary() {
        // 40 layers, top-5 stage (35-39) -> i_gpu_start must be 35 ->
        // ngl = n + 1 - stage_start = 6.
        let v = plan(
            &[],
            Some((40, 100.0, 30.0)),
            &PlanOptions {
                stage_layers: Some(5),
                rpc_mib: 10000.0,
                ..Default::default()
            },
        )
        .unwrap();
        let r = &v["stage_boundary_recipe"];
        assert_eq!(r["ngl"], 6);
        assert_eq!(r["flags"], "-ngl 6 --device CUDA0,RPC0 -sm layer -ts 0,1");
        let rec = v["recommended_cmd_fragment"].as_str().unwrap();
        assert!(rec.contains("-ngl 6"));
        assert!(rec.contains("-ts 0,1"));
        assert!(!rec.contains("-ot"), "primary recipe carries zero -ot");
        assert!(v["ot_live_status"]
            .as_str()
            .unwrap()
            .contains("INVALIDATED"));

        // live-winner arithmetic: top-7 stage (33-39) -> ngl = 8 (the
        // 2026-12-18 sweep winner ran exactly `-ngl 8 -ts 0,1`).
        let v2 = plan(
            &[],
            Some((40, 100.0, 30.0)),
            &PlanOptions {
                stage_layers: Some(7),
                rpc_mib: 10000.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(v2["stage"]["layers"], json!([33, 34, 35, 36, 37, 38, 39]));
        assert_eq!(v2["stage_boundary_recipe"]["ngl"], 8);
    }

    #[test]
    fn scan_headers_rejects_garbage() {
        let dir = std::env::temp_dir().join(format!("beast_m4_plan_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("bad.gguf");
        std::fs::write(&bad, b"NOTGUF").unwrap();
        assert!(crate::gguf_manifest::scan_headers(&bad).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
