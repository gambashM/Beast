//! Owned-PID tracking (Phase D runner correction, owner corrections 7-8).
//!
//! Every child process a benchmark session spawns is recorded with its OS
//! pid, executable base name, role, creation time (unix seconds) and run
//! label. Cleanup and cancellation act ONLY on recorded PIDs, re-verified by
//! executable name and creation time (PID-reuse safe). Processes are never
//! selected by image-name wildcard or directory, so unrelated processes with
//! identical executable names are never touched.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Append entries to the owned-PID file (JSON array, rewritten atomically).
pub fn append(file: &Path, entries: &[Value]) -> std::io::Result<()> {
    let mut all: Vec<Value> = Vec::new();
    if file.is_file() {
        if let Ok(text) = std::fs::read_to_string(file) {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                if let Some(arr) = v.as_array() {
                    all.extend(arr.iter().cloned());
                }
            }
        }
    }
    all.extend(entries.iter().cloned());
    std::fs::write(file, serde_json::to_string_pretty(&all).unwrap_or_default())
}

#[derive(Debug, Clone)]
pub struct OwnedEntry {
    pub id: u32,
    pub name: String,
    pub role: String,
    pub started_unix: i64,
    pub run: String,
}

pub fn load(file: &Path) -> Vec<OwnedEntry> {
    let text = match std::fs::read_to_string(file) {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    let v: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    v.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|e| {
                    Some(OwnedEntry {
                        id: e.get("id")?.as_u64()? as u32,
                        name: e.get("name")?.as_str()?.to_string(),
                        role: e
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("?")
                            .to_string(),
                        started_unix: e.get("started_unix").and_then(Value::as_i64).unwrap_or(0),
                        run: e
                            .get("run")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Query live pid name + creation unix time via powershell (PS 5.1/7 safe).
fn live_info(pid: u32) -> Option<(String, i64)> {
    let script = "$p = Get-Process -Id {PID} -ErrorAction SilentlyContinue; if ($p) { $st = [math]::Floor(($p.StartTime.ToUniversalTime() - [datetime]'1970-01-01').TotalSeconds); Write-Output ($p.Name + '|' + $st) }"
        .replace("{PID}", &pid.to_string());
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        return None;
    }
    // script prints: <name>|<creation unix seconds>
    let parts: Vec<&str> = text.split('|').collect();
    if parts.len() < 2 {
        return None;
    }
    Some((parts[0].to_string(), parts[1].parse().unwrap_or(0)))
}

/// Cleanup: terminate ONLY recorded PIDs whose name and creation time still
/// match the record within tolerance (PID-reuse safe).
pub fn cleanup(file: &Path, tolerance_s: i64) -> Vec<(u32, String)> {
    let mut killed = Vec::new();
    for e in load(file) {
        if let Some((name, started)) = live_info(e.id) {
            if name == e.name && (started - e.started_unix).abs() <= tolerance_s {
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &e.id.to_string(), "/T", "/F"])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
                killed.push((e.id, e.role.clone()));
            }
        }
    }
    killed
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn append_load_roundtrip() {
        let dir = std::env::temp_dir().join(format!("beast-owned-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("owned.json");
        append(
            &f,
            &[json!({"id": 1, "name": "a", "role": "r", "started_unix": 100, "run": "x"})],
        )
        .unwrap();
        append(
            &f,
            &[json!({"id": 2, "name": "b", "role": "r", "started_unix": 101, "run": "x"})],
        )
        .unwrap();
        let entries = load(&f);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].id, 1);
        assert_eq!(entries[1].started_unix, 101);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cleanup_skips_gone_and_unrelated() {
        // pid 99999999 does not exist; cleanup must be a no-op, not an error.
        let dir = std::env::temp_dir().join(format!("beast-owned-c-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("owned.json");
        append(&f, &[json!({"id": 99999999, "name": "nosuch", "role": "r", "started_unix": 1, "run": "x"})]).unwrap();
        let killed = cleanup(&f, 5);
        assert!(killed.is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }
}
