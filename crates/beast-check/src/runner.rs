//! Subprocess orchestration with full command/environment recording,
//! timeout handling (port of Python runner.py).
//!
//! Cancellation note (M1A-R, documented limitation): Windows console Ctrl+C
//! is delivered by the OS to every process attached to the console, so the
//! child benchmark exits with the harness. The Python reference additionally
//! caught KeyboardInterrupt to kill the child and write a `cancelled`
//! envelope; that path was untested there and is not reproduced here —
//! timeouts are enforced in-process instead.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

pub const RECORDED_ENV_KEYS: &[&str] = &[
    "PATH",
    "CUDA_VISIBLE_DEVICES",
    "GGML_CUDA_FORCE_MMQ",
    "GGML_CUDA_FORCE_CUBLAS",
    "CUDA_LAUNCH_BLOCKING",
    "LLAMA_ARG_RPC",
    "GGML_RPC_NO_RDMA",
    "HWTHREADPOOL",
    "ZES_ENABLE_SYSMAN",
];

#[derive(Debug, Clone, serde::Serialize)]
pub struct RunResult {
    pub argv: Vec<String>,
    pub cwd: Option<String>,
    /// OS pid of the spawned child (None if spawn failed). Owned-PID
    /// tracking and cancellation re-verification key on this.
    pub pid: Option<u32>,
    pub env: std::collections::BTreeMap<String, String>,
    pub started_utc: String,
    pub finished_utc: Option<String>,
    pub duration_s: Option<f64>,
    pub returncode: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub stdout_path: Option<String>,
    pub stderr_path: Option<String>,
    pub exit_reason: String, // completed | timeout | cancelled | spawn_error
    pub error: Option<String>,
    pub extra: Value,
}

impl RunResult {
    pub fn ok(&self) -> bool {
        self.exit_reason == "completed" && self.returncode == Some(0)
    }
}

pub fn recorded_env(
    overrides: &std::collections::BTreeMap<String, String>,
) -> std::collections::BTreeMap<String, String> {
    let mut env = std::collections::BTreeMap::new();
    for k in RECORDED_ENV_KEYS {
        if let Ok(v) = std::env::var(k) {
            env.insert((*k).to_string(), v);
        }
    }
    for (k, v) in overrides {
        env.insert(k.clone(), v.clone());
    }
    env
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    argv: &[String],
    cwd: Option<&Path>,
    env: &std::collections::BTreeMap<String, String>,
    timeout_s: Option<f64>,
    logdir: Option<&Path>,
    label: &str,
    cancel: Option<&crate::cancel::CancelToken>,
) -> RunResult {
    run_with_spawn_hook(argv, cwd, env, timeout_s, logdir, label, cancel, &|_| {})
}

/// Like [`run`], but invokes `on_spawn(child_pid)` immediately after the
/// child is spawned and BEFORE waiting. The Phase D resource monitor uses
/// this to start watching the exact owned pid while the child is alive
/// (spawning the monitor after the run returns would miss short runs and
/// could never abort a running child).
#[allow(clippy::too_many_arguments)]
pub fn run_with_spawn_hook(
    argv: &[String],
    cwd: Option<&Path>,
    env: &std::collections::BTreeMap<String, String>,
    timeout_s: Option<f64>,
    logdir: Option<&Path>,
    label: &str,
    cancel: Option<&crate::cancel::CancelToken>,
    on_spawn: &dyn Fn(u32),
) -> RunResult {
    let started = crate::inventory::utc_now();
    let t0 = Instant::now();
    let mut res = RunResult {
        argv: argv.to_vec(),
        cwd: cwd.map(|p| p.display().to_string()),
        pid: None,
        env: env.clone(),
        started_utc: started.clone(),
        finished_utc: None,
        duration_s: None,
        returncode: None,
        timed_out: false,
        cancelled: false,
        stdout_path: None,
        stderr_path: None,
        exit_reason: "completed".into(),
        error: None,
        extra: json!({}),
    };

    let logdir = logdir.map(Path::to_path_buf);
    let (stdout_path, stderr_path) = match &logdir {
        Some(d) => {
            std::fs::create_dir_all(d).ok();
            let stamp = started
                .replace(['-', ':'], "")
                .split('+')
                .next()
                .unwrap_or("")
                .to_string();
            (
                Some(
                    d.join(format!("{label}.{stamp}.stdout.log"))
                        .display()
                        .to_string(),
                ),
                Some(
                    d.join(format!("{label}.{stamp}.stderr.log"))
                        .display()
                        .to_string(),
                ),
            )
        }
        None => (None, None),
    };
    res.stdout_path = stdout_path.clone();
    res.stderr_path = stderr_path.clone();

    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]);
    if let Some(c) = cwd {
        cmd.current_dir(c);
    }
    // Merge recorded env into the inherited environment (same semantics as
    // the Python reference: {**os.environ, **overrides}).
    for (k, v) in env {
        cmd.env(k, v);
    }
    if let Some(p) = &stdout_path {
        match std::fs::File::create(p) {
            Ok(f) => {
                cmd.stdout(Stdio::from(f));
            }
            Err(e) => {
                res.exit_reason = "spawn_error".into();
                res.error = Some(e.to_string());
                cmd.stdout(Stdio::null());
            }
        }
    } else {
        cmd.stdout(Stdio::null());
    }
    if let Some(p) = &stderr_path {
        match std::fs::File::create(p) {
            Ok(f) => {
                cmd.stderr(Stdio::from(f));
            }
            Err(e) => {
                res.exit_reason = "spawn_error".into();
                res.error = Some(e.to_string());
                cmd.stderr(Stdio::null());
            }
        }
    } else {
        cmd.stderr(Stdio::null());
    }
    cmd.stdin(Stdio::null());
    // Unix: own process group so cancellation can signal the whole tree
    // (group kill). No effect on Windows (taskkill /T covers descendants).
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        cmd.process_group(0);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            res.exit_reason = "spawn_error".into();
            res.error = Some(e.to_string());
            res.duration_s = Some(t0.elapsed().as_secs_f64());
            res.finished_utc = Some(crate::inventory::utc_now());
            return res;
        }
    };

    let pid = child.id();
    res.pid = Some(pid);
    on_spawn(pid);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let status = child.wait().map(|s| s.code().unwrap_or(-1)).unwrap_or(-1);
        let _ = tx.send(status);
    });

    // Wait loop: polls the cancellation token while enforcing the timeout.
    // On cancel or timeout the child AND its descendant tree are terminated
    // and reaped (see cancel::kill_tree); captured stdout/stderr files are
    // preserved (never truncated by us).
    let deadline = timeout_s.map(|t| Instant::now() + Duration::from_secs_f64(t));
    let mut cancelled = false;
    let mut timed_out = false;
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(code) => {
                res.returncode = Some(code);
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some(c) = cancel {
                    if c.is_triggered() {
                        cancelled = true;
                        break;
                    }
                }
                if let Some(d) = deadline {
                    if Instant::now() >= d {
                        timed_out = true;
                        break;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                res.exit_reason = "spawn_error".into();
                res.error = Some("waiter disconnected".into());
                break;
            }
        }
    }

    if cancelled || timed_out {
        crate::cancel::kill_tree(pid, Duration::from_secs(2));
        // Reap: the waiter thread reports the (post-kill) exit status.
        if let Ok(code) = rx.recv_timeout(Duration::from_secs(30)) {
            res.returncode = Some(code);
        }
        if cancelled {
            res.cancelled = true;
            res.exit_reason = "cancelled".into();
        } else {
            res.timed_out = true;
            res.exit_reason = "timeout".into();
        }
    }

    res.duration_s = Some(t0.elapsed().as_secs_f64().round_precision());
    res.finished_utc = Some(crate::inventory::utc_now());
    res
}

trait RoundPrecision {
    fn round_precision(self) -> f64;
}
impl RoundPrecision for f64 {
    fn round_precision(self) -> f64 {
        (self * 1000.0).round() / 1000.0
    }
}

pub fn write_envelope(path: &Path, envelope: &Value) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(serde_json::to_string_pretty(envelope)?.as_bytes())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fake engines via the system shell — hermetic, no Python, no model
    /// files, no GPU (M1A-R test constraint).
    fn self_cmd(mode: &str) -> Vec<String> {
        let inner = match mode {
            "bench" => "echo FakeGPU test fixture",
            "slow" => {
                if cfg!(windows) {
                    "ping -n 31 127.0.0.1 >NUL"
                } else {
                    "sleep 30"
                }
            }
            "fail" => "exit 3",
            other => panic!("unknown mode {other}"),
        };
        if cfg!(windows) {
            vec!["cmd".into(), "/C".into(), inner.into()]
        } else {
            vec!["sh".into(), "-c".into(), inner.into()]
        }
    }

    #[test]
    fn successful_run_records_everything() {
        let dir = std::env::temp_dir().join(format!("beast-check-runner-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut env: std::collections::BTreeMap<String, String> = Default::default();
        env.insert("BEAST_TEST".into(), "1".into());
        let res = run(
            &self_cmd("bench"),
            None,
            &env,
            Some(30.0),
            Some(&dir.join("logs")),
            "t",
            None,
        );
        assert!(res.ok());
        assert!(!res.timed_out);
        assert_eq!(res.exit_reason, "completed");
        assert!(res.duration_s.unwrap() >= 0.0);
        assert_eq!(res.env["BEAST_TEST"], "1");
        let stdout = std::fs::read_to_string(res.stdout_path.clone().unwrap()).unwrap();
        assert!(stdout.contains("FakeGPU"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn timeout_kills_and_flags() {
        let dir =
            std::env::temp_dir().join(format!("beast-check-runner-to-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let env: std::collections::BTreeMap<String, String> = Default::default();
        let t0 = Instant::now();
        let res = run(
            &self_cmd("slow"),
            None,
            &env,
            Some(1.0),
            Some(&dir),
            "t",
            None,
        );
        assert!(res.timed_out);
        assert_eq!(res.exit_reason, "timeout");
        assert!(t0.elapsed().as_secs() < 20);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cancellation_terminates_records_and_preserves_logs() {
        let dir = std::env::temp_dir().join(format!("beast-check-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let token = std::sync::Arc::new(crate::cancel::CancelToken::new());
        let t = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(700));
            t.request();
        });
        let env: std::collections::BTreeMap<String, String> = Default::default();
        let t0 = Instant::now();
        let res = run(
            &self_cmd("slow"),
            None,
            &env,
            None,
            Some(&dir),
            "t",
            Some(token.as_ref()),
        );
        assert!(res.cancelled, "expected cancelled envelope");
        assert_eq!(res.exit_reason, "cancelled");
        assert!(!res.ok());
        assert!(t0.elapsed().as_secs() < 20);
        // captured stdout/stderr preserved (files exist; never truncated by us)
        assert!(std::path::Path::new(res.stdout_path.as_ref().unwrap()).exists());
        assert!(std::path::Path::new(res.stderr_path.as_ref().unwrap()).exists());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(windows)]
    #[test]
    fn cancellation_kills_descendant_tree() {
        // Harmless fake bench: a background ping to TEST-NET-1 (192.0.2.77,
        // non-routable) plus a foreground ping. The tree-kill must remove
        // BOTH; verified via a CIM query for ping.exe on that address.
        let dir =
            std::env::temp_dir().join(format!("beast-check-canceltree-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let batch = dir.join("bench.bat");
        std::fs::write(
            &batch,
            "@echo off\r\nstart \"\" /B cmd /C ping -n 120 192.0.2.77 >NUL\r\nping -n 120 127.0.0.1 >NUL\r\n",
        )
        .unwrap();
        let env: std::collections::BTreeMap<String, String> = Default::default();
        let token = std::sync::Arc::new(crate::cancel::CancelToken::new());
        let t = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1500));
            t.request();
        });
        let res = run(
            &[
                "cmd".to_string(),
                "/C".to_string(),
                batch.display().to_string(),
            ],
            None,
            &env,
            None,
            None,
            "t",
            Some(token.as_ref()),
        );
        assert!(res.cancelled);
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(
            ping_on_testnet_count(),
            0,
            "descendant ping survived cancellation"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(windows)]
    fn ping_on_testnet_count() -> u32 {
        let script = "Get-CimInstance Win32_Process -Filter \"Name='ping.exe'\" | Where-Object { $_.CommandLine -like '*192.0.2.77*' } | Measure-Object | Select-Object -ExpandProperty Count";
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .output();
        match out {
            Ok(o) => String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse()
                .unwrap_or(0),
            Err(_) => 0,
        }
    }

    #[test]
    fn spawn_error() {
        let env: std::collections::BTreeMap<String, String> = Default::default();
        let res = run(
            &[r"C:\definitely\no-such-binary.exe".to_string()],
            None,
            &env,
            Some(5.0),
            None,
            "t",
            None,
        );
        assert_eq!(res.exit_reason, "spawn_error");
        assert!(!res.ok());
    }

    #[test]
    fn failure_returncode() {
        let env: std::collections::BTreeMap<String, String> = Default::default();
        let res = run(&self_cmd("fail"), None, &env, Some(10.0), None, "t", None);
        assert_eq!(res.returncode, Some(3));
        assert!(!res.ok());
        assert_eq!(res.exit_reason, "completed");
    }

    #[test]
    fn recorded_env_allowlist() {
        std::env::set_var("BEAST_SECRET_SHOULD_NOT_APPEAR", "x");
        let env: std::collections::BTreeMap<String, String> = Default::default();
        let env2 = recorded_env(&env);
        assert!(!env2.contains_key("BEAST_SECRET_SHOULD_NOT_APPEAR"));
        std::env::remove_var("BEAST_SECRET_SHOULD_NOT_APPEAR");
    }
}
