//! Functional (process-level) tests for owned-PID cleanup and cancellation
//! (Phase D runner correction, owner corrections 7-8). Pure unit tests are
//! NOT sufficient: these spawn real processes, including an UNRELATED
//! process with an identical executable name, and assert it survives.

use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use beast_check::owned;

fn spawn_same_name_pair() -> (u32, u32, std::process::Child, std::process::Child) {
    // two processes with identical executable name (powershell)
    let a = Command::new("powershell")
        .args(["-NoProfile", "-Command", "Start-Sleep 60"])
        .spawn()
        .expect("spawn owned-like");
    let b = Command::new("powershell")
        .args(["-NoProfile", "-Command", "Start-Sleep 60"])
        .spawn()
        .expect("spawn unrelated");
    std::thread::sleep(Duration::from_millis(1500));
    let (aid, bid) = (a.id(), b.id());
    (aid, bid, a, b)
}

fn alive(pid: u32) -> bool {
    Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ 'y' }} else {{ 'n' }}"
            ),
        ])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "y")
        .unwrap_or(false)
}

#[test]
fn cleanup_kills_tracked_and_spares_same_name_unrelated() {
    let (tracked, unrelated, mut ca, mut cb) = spawn_same_name_pair();
    let dir = std::env::temp_dir().join(format!("beast-owned-fn-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("owned.json");
    owned::append(
        &f,
        &[serde_json::json!({
            "id": tracked, "name": "powershell", "role": "bench",
            "started_unix": owned::now_unix(), "run": "test"
        })],
    )
    .unwrap();

    let killed = owned::cleanup(&f, 10);
    assert!(
        killed.iter().any(|(id, _)| *id == tracked),
        "tracked pid must be killed"
    );
    std::thread::sleep(Duration::from_millis(1500));
    assert!(!alive(tracked), "tracked process must be gone");
    assert!(alive(unrelated), "unrelated same-name process MUST survive");

    // reap both handles so the test leaves nothing behind
    let _ = ca.kill();
    let _ = ca.wait();
    let _ = cb.kill();
    let _ = cb.wait();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cancellation_stops_child_and_preserves_logs() {
    use beast_check::runner;
    // the CLI binary (with its hidden _selftest hooks), NOT the test harness
    let exe = PathBuf::from(env!("CARGO_BIN_EXE_beast-check"));
    let dir = std::env::temp_dir().join(format!("beast-cancel-fn-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let token = std::sync::Arc::new(beast_check::cancel::CancelToken::new());
    let t = std::sync::Arc::clone(&token);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(1000));
        t.request();
    });
    let env: std::collections::BTreeMap<String, String> = Default::default();
    let t0 = Instant::now();
    let res = runner::run(
        &[exe.display().to_string(), "selftest".into(), "slow".into()],
        None,
        &env,
        None,
        Some(&dir),
        "cancel-test",
        Some(token.as_ref()),
    );
    eprintln!(
        "DBG cancel: cancelled={} exit_reason={} rc={:?} elapsed={:.1}s pid={:?}",
        res.cancelled,
        res.exit_reason,
        res.returncode,
        t0.elapsed().as_secs_f64(),
        res.pid
    );
    assert!(res.cancelled, "run must report cancelled");
    assert_eq!(res.exit_reason, "cancelled");
    assert!(
        t0.elapsed().as_secs() < 25,
        "cancel must not wait for the 30s sleep"
    );
    // captured stdout/stderr preserved (files exist even if empty)
    assert!(std::path::Path::new(res.stdout_path.as_ref().unwrap()).exists());
    assert!(std::path::Path::new(res.stderr_path.as_ref().unwrap()).exists());
    std::fs::remove_dir_all(&dir).ok();
}
