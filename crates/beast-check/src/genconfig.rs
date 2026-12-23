//! Run-specific config generation (Phase D execution-defect correction).
//!
//! Replaces textual JSON path substitution in the PowerShell wrapper:
//! templates are DESERIALIZED, typed fields are patched, the result is
//! validated with the same validator `run` uses, and written as UTF-8
//! WITHOUT BOM (PowerShell 5.1 `Set-Content -Encoding UTF8` writes a BOM
//! which serde_json rejects: "invalid JSON: expected value at line 1
//! column 1"; raw Windows paths substituted into JSON text produce invalid
//! escape sequences such as \B or \s).
//!
//! Fail-closed: any error is returned as a message; NO output file is
//! written on error.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

pub struct GenArgs {
    pub template: PathBuf,
    pub out: PathBuf,
    pub prompt: Option<PathBuf>,
    pub owned_pids: Option<PathBuf>,
    pub monitor_csv: Option<PathBuf>,
    /// Rebuild model_args as a controlled llama-bench workload (-p 512 -n 64
    /// -r 3 -o json) from the template's typed placement flags, guaranteeing
    /// both arms carry identical device/split/layer/batch settings.
    pub bench: bool,
    pub name_suffix: Option<String>,
}

fn absolute(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Keys whose values are copied verbatim from the template into the bench
/// workload (owner correction: arms identical except CPU MoE placement).
const BENCH_PASSTHROUGH: &[&str] = &[
    "--rpc", "--device", "-sm", "-ts", "-ngl", "-ncmoe", "-lzm", "-c", "-b", "-ub",
];

pub fn generate(args: &GenArgs) -> Result<(), String> {
    // Read template; strip a UTF-8 BOM defensively (templates are ours, but
    // a stray BOM must not break generation).
    let bytes = std::fs::read(&args.template)
        .map_err(|e| format!("read template {}: {e}", args.template.display()))?;
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
    let text = std::str::from_utf8(bytes).map_err(|e| format!("template not valid UTF-8: {e}"))?;
    let mut data: Value =
        serde_json::from_str(text).map_err(|e| format!("template invalid JSON: {e}"))?;
    let obj = data
        .as_object_mut()
        .ok_or_else(|| "template root is not a JSON object".to_string())?;

    // name (+ optional suffix)
    if let Some(suffix) = &args.name_suffix {
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "template missing 'name'".to_string())?;
        obj.insert("name".into(), json!(format!("{name}-{suffix}")));
    }

    // model_manifest: absolutize relative to the TEMPLATE directory so the
    // generated config keeps resolving after relocation into run directories.
    let template_dir = args
        .template
        .parent()
        .ok_or_else(|| "template has no parent directory".to_string())?;
    if let Some(m) = obj.get("model_manifest").and_then(Value::as_str) {
        let mp = Path::new(m);
        let resolved = if mp.is_absolute() {
            absolute(mp)
        } else {
            absolute(&template_dir.join(mp))
        };
        if !resolved.is_file() {
            return Err(format!(
                "model_manifest '{}' does not resolve to an existing file (resolved: {})",
                m,
                resolved.display()
            ));
        }
        obj.insert(
            "model_manifest".into(),
            json!(resolved.display().to_string()),
        );
    }

    // model_args: typed patching (serde performs correct JSON escaping)
    let mut model_args: Vec<String> = obj
        .get("model_args")
        .and_then(Value::as_array)
        .ok_or_else(|| "template missing 'model_args' array".to_string())?
        .iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "model_args contains a non-string entry".to_string())?;

    if args.bench {
        obj.insert("engine".into(), json!("llama-bench"));
        let mut bench: Vec<String> = vec!["-m".into(), "{model}".into()];
        for key in BENCH_PASSTHROUGH {
            let idx = model_args
                .iter()
                .position(|a| a == key)
                .ok_or_else(|| format!("template model_args missing required flag {key}"))?;
            let val = model_args
                .get(idx + 1)
                .ok_or_else(|| format!("flag {key} has no value in template"))?;
            bench.push(key.to_string());
            bench.push(val.clone());
        }
        bench.extend(
            ["-p", "512", "-n", "64", "-r", "3", "-o", "json"]
                .iter()
                .map(|s| s.to_string()),
        );
        model_args = bench;
    }

    if let Some(prompt) = &args.prompt {
        let idx = model_args.iter().position(|a| a == "-f").ok_or_else(|| {
            "template model_args missing '-f' (required with --prompt)".to_string()
        })?;
        let pp = absolute(prompt);
        if !pp.is_file() {
            return Err(format!("prompt file does not exist: {}", pp.display()));
        }
        model_args[idx + 1] = pp.display().to_string();
    }

    obj.insert("model_args".into(), json!(model_args));

    // owned_pids_file / monitor.csv: absolutize
    if let Some(f) = &args.owned_pids {
        obj.insert(
            "owned_pids_file".into(),
            json!(absolute(f).display().to_string()),
        );
    }
    if let Some(csv) = &args.monitor_csv {
        let csv_abs = absolute(csv).display().to_string();
        if !obj.get("monitor").map(|v| v.is_object()).unwrap_or(false) {
            obj.insert(
                "monitor".into(),
                json!({"proc": "llama-completion", "max_minutes": 45}),
            );
        }
        obj.get_mut("monitor")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| "monitor is not an object".to_string())?
            .insert("csv".into(), json!(csv_abs));
    }

    // Fail-closed validation with the SAME validator `run` uses, against the
    // OUTPUT path (so relative-path semantics match the relocated file).
    crate::config::validate(&data, Some(&args.out))
        .map_err(|e| format!("generated config invalid: {e}"))?;

    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let out_text = serde_json::to_string_pretty(&data).map_err(|e| format!("serialize: {e}"))?;
    std::fs::write(&args.out, out_text.as_bytes())
        .map_err(|e| format!("write {}: {e}", args.out.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template() -> Value {
        json!({
            "name": "tpl",
            "engine": "llama-completion",
            "model_args": [
                "-m", "{model}",
                "--rpc", "192.0.2.1:50052",
                "--device", "CUDA0,RPC0",
                "-sm", "layer",
                "-ts", "1,5",
                "-ngl", "40",
                "-ncmoe", "40",
                "-lzm", "on",
                "-c", "2048", "-b", "128", "-ub", "32",
                "-f", "PLACEHOLDER"
            ],
            "profiles": {"cold": {"repetitions": 1, "settle_s": 0, "pre_actions": []}},
            "timeout_s": 60,
            "env": {},
            "monitor": {"proc": "llama-completion", "csv": "X", "max_minutes": 5},
            "owned_pids_file": "Y"
        })
    }

    fn setup(dir: &Path) -> (PathBuf, PathBuf) {
        std::fs::create_dir_all(dir).unwrap();
        let t = dir.join("tpl.json");
        std::fs::write(&t, serde_json::to_string_pretty(&template()).unwrap()).unwrap();
        (t, dir.join("out.json"))
    }

    #[test]
    fn patch_prompt_spaces_unicode_no_bom() {
        let dir = std::env::temp_dir().join(format!("beast-gen-unicode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // prompt path with spaces AND Unicode AND backslashes
        let prompt = dir.join("ünï prompt dir").join("short-coding promp.txt");
        std::fs::create_dir_all(prompt.parent().unwrap()).unwrap();
        std::fs::write(&prompt, b"prompt bytes").unwrap();

        let (t, out) = setup(&dir);
        generate(&GenArgs {
            template: t,
            out: out.clone(),
            prompt: Some(prompt.clone()),
            owned_pids: Some(dir.join("owned pids.json")),
            monitor_csv: Some(dir.join("mon itor.csv")),
            bench: false,
            name_suffix: Some("run-x".into()),
        })
        .unwrap();

        let bytes = std::fs::read(&out).unwrap();
        assert_ne!(&bytes[0..3], &[0xEF, 0xBB, 0xBF], "output must have NO BOM");
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let args = v["model_args"].as_array().unwrap();
        let i = args.iter().position(|a| a == "-f").unwrap();
        assert_eq!(Path::new(args[i + 1].as_str().unwrap()), prompt);
        assert_eq!(v["name"], "tpl-run-x");
        assert_eq!(
            Path::new(v["monitor"]["csv"].as_str().unwrap()),
            dir.join("mon itor.csv")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn manifest_absolutized_and_validated() {
        let dir = std::env::temp_dir().join(format!("beast-gen-manifest-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("m.json"), "{}").unwrap();
        let t = dir.join("sub").join("tpl.json");
        let mut tpl = template();
        tpl.as_object_mut()
            .unwrap()
            .insert("model_manifest".into(), json!("../m.json"));
        std::fs::write(&t, serde_json::to_string_pretty(&tpl).unwrap()).unwrap();

        let out = dir.join("relocated").join("out.json");
        generate(&GenArgs {
            template: t,
            out: out.clone(),
            prompt: None,
            owned_pids: None,
            monitor_csv: None,
            bench: false,
            name_suffix: None,
        })
        .unwrap();
        // manifest must be absolute and exist from the NEW location
        let v: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
        let m = Path::new(v["model_manifest"].as_str().unwrap());
        assert!(m.is_absolute());
        assert!(m.is_file());
        // and the generated config must load with the standard loader
        let cfg = crate::config::load_config(&out).unwrap();
        assert_eq!(cfg.manifest_path().unwrap(), m);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn bench_args_built_from_template_flags() {
        let dir = std::env::temp_dir().join(format!("beast-gen-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (t, out) = setup(&dir);
        generate(&GenArgs {
            template: t,
            out: out.clone(),
            prompt: None,
            owned_pids: None,
            monitor_csv: None,
            bench: true,
            name_suffix: None,
        })
        .unwrap();
        let v: Value = serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
        assert_eq!(v["engine"], "llama-bench");
        let args: Vec<&str> = v["model_args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_str().unwrap())
            .collect();
        assert_eq!(args[0], "-m");
        for flag in BENCH_PASSTHROUGH {
            assert!(args.contains(flag), "missing {flag}");
        }
        let ts = args[args.iter().position(|a| *a == "-ts").unwrap() + 1];
        assert_eq!(ts, "1,5");
        assert!(args.windows(2).any(|w| w == ["-p", "512"]));
        assert!(args.windows(2).any(|w| w == ["-o", "json"]));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn invalid_template_fails_closed_no_output() {
        let dir = std::env::temp_dir().join(format!("beast-gen-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t = dir.join("tpl.json");
        std::fs::write(&t, "{\"engine\": \"llama-bench\"}").unwrap(); // no name/args
        let out = dir.join("out.json");
        let err = generate(&GenArgs {
            template: t,
            out: out.clone(),
            prompt: None,
            owned_pids: None,
            monitor_csv: None,
            bench: false,
            name_suffix: None,
        })
        .unwrap_err();
        assert!(!err.is_empty());
        assert!(!out.exists(), "no output file on failure");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn template_with_bom_accepted() {
        let dir = std::env::temp_dir().join(format!("beast-gen-bom-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (t, out) = setup(&dir);
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend(std::fs::read(&t).unwrap());
        std::fs::write(&t, &bytes).unwrap();
        generate(&GenArgs {
            template: t,
            out: out.clone(),
            prompt: None,
            owned_pids: None,
            monitor_csv: None,
            bench: false,
            name_suffix: None,
        })
        .unwrap();
        assert!(out.is_file());
        std::fs::remove_dir_all(&dir).ok();
    }
}
