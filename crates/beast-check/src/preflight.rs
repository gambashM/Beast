//! Resource preflight checks (port of Python preflight.py).
//! Tri-state oMLX probe; Mac memory always UNKNOWN from this node.

use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

use serde_json::Value;

use crate::inventory;

pub const OMLX_HOST: &str = "192.168.50.193";
pub const OMLX_PORT: u16 = 8080;

#[derive(Debug, Clone, serde::Serialize)]
pub struct Check {
    pub name: String,
    pub status: String, // pass | warn | fail | skipped | unknown
    pub detail: String,
    pub severity: String, // info | warn | blocking
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PreflightResult {
    pub ok: bool,
    pub checks: Vec<Check>,
}

impl PreflightResult {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap()
    }
}

pub fn check_ram_free(min_gb: f64) -> Check {
    match inventory::ram_free_gb() {
        None => Check {
            name: "ram_free".into(),
            status: "skipped".into(),
            detail: "RAM query unavailable on this platform".into(),
            severity: "info".into(),
        },
        Some(free) if free >= min_gb => Check {
            name: "ram_free".into(),
            status: "pass".into(),
            detail: format!("{free:.1} GiB available (min {min_gb})"),
            severity: "info".into(),
        },
        Some(free) => Check {
            name: "ram_free".into(),
            status: "warn".into(),
            detail: format!("{free:.1} GiB available < {min_gb} GiB recommended"),
            severity: "warn".into(),
        },
    }
}

pub fn check_disk_free(path: &Path, min_gb: f64) -> Check {
    match inventory::disk_free_gb(path) {
        None => Check {
            name: "disk_free".into(),
            status: "skipped".into(),
            detail: "disk query unavailable on this platform".into(),
            severity: "info".into(),
        },
        Some(free) if free >= min_gb => Check {
            name: "disk_free".into(),
            status: "pass".into(),
            detail: format!("{free:.1} GiB free on {} (min {min_gb})", path.display()),
            severity: "info".into(),
        },
        Some(free) => Check {
            name: "disk_free".into(),
            status: "warn".into(),
            detail: format!("{free:.1} GiB free on {} < {min_gb}", path.display()),
            severity: "warn".into(),
        },
    }
}

pub fn check_download_active(path: &Path) -> Check {
    if !path.is_dir() {
        return Check {
            name: "download_active".into(),
            status: "skipped".into(),
            detail: format!("{} not present", path.display()),
            severity: "info".into(),
        };
    }
    let mut count = 0usize;
    let mut stack = vec![path.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                    if ext == "lock" || ext == "incomplete" {
                        count += 1;
                    }
                }
            }
        }
    }
    if count > 0 {
        Check {
            name: "download_active".into(),
            status: "warn".into(),
            detail: format!(
                "{count} download artifact(s) under {} — do not interrupt; heavy I/O benchmarks contend with it",
                path.display()
            ),
            severity: "warn".into(),
        }
    } else {
        Check {
            name: "download_active".into(),
            status: "pass".into(),
            detail: "no download artifacts detected".into(),
            severity: "info".into(),
        }
    }
}

/// Tri-state probe (M1A review): reachable -> warn; unreachable -> UNKNOWN.
pub fn check_omlx(host: &str, port: u16, timeout_s: f64) -> Check {
    let addr = format!("{host}:{port}");
    match TcpStream::connect_timeout(
        &addr.parse().unwrap_or_else(|_| {
            // resolve hostname
            use std::net::ToSocketAddrs;
            (host, port)
                .to_socket_addrs()
                .ok()
                .and_then(|mut it| it.next())
                .unwrap_or(([127, 0, 0, 1], port).into())
        }),
        Duration::from_secs_f64(timeout_s),
    ) {
        Ok(_) => Check {
            name: "omlx_reachable".into(),
            status: "warn".into(),
            detail: format!(
                "{addr} accepted a connection — oMLX may be active; avoid GPU/Mac-heavy workloads"
            ),
            severity: "warn".into(),
        },
        Err(_) => Check {
            name: "omlx_reachable".into(),
            status: "unknown".into(),
            detail: format!(
                "{addr} not reachable — UNKNOWN: oMLX state and Mac free memory cannot be \
                 inferred from this; owner must confirm idle state before Mac-side or \
                 interfering workloads"
            ),
            severity: "info".into(),
        },
    }
}

pub fn check_mac_memory() -> Check {
    Check {
        name: "mac_memory".into(),
        status: "unknown".into(),
        detail: "UNKNOWN: no Mac-side channel from this node; owner must confirm \
                 oMLX stopped + free memory before Mac-side benchmarks"
            .into(),
        severity: "info".into(),
    }
}

pub fn run_preflight(
    model_paths: &[String],
    binaries: &[String],
    min_ram_gb: f64,
    omlx_probe: bool,
) -> PreflightResult {
    let mut checks = Vec::new();
    checks.push(check_ram_free(min_ram_gb));
    checks.push(check_disk_free(Path::new("."), 5.0));
    checks.push(check_download_active(Path::new(
        r"C:\Beast\models\DeepSeek-1214",
    )));
    if omlx_probe {
        checks.push(check_omlx(OMLX_HOST, OMLX_PORT, 2.0));
        checks.push(check_mac_memory());
    }
    for mp in model_paths {
        checks.push(if Path::new(mp).exists() {
            Check {
                name: format!("model:{mp}"),
                status: "pass".into(),
                detail: "path exists".into(),
                severity: "info".into(),
            }
        } else {
            Check {
                name: format!("model:{mp}"),
                status: "fail".into(),
                detail: "model path does not exist".into(),
                severity: "blocking".into(),
            }
        });
    }
    for b in binaries {
        // PATH presence check
        let found = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).any(|d| d.join(b).is_file()))
            .unwrap_or(false);
        checks.push(if found {
            Check {
                name: format!("binary:{b}"),
                status: "pass".into(),
                detail: "on PATH".into(),
                severity: "info".into(),
            }
        } else {
            Check {
                name: format!("binary:{b}"),
                status: "warn".into(),
                detail: format!("'{b}' not on PATH (may be discovered elsewhere)"),
                severity: "warn".into(),
            }
        });
    }
    let ok = !checks
        .iter()
        .any(|c| c.status == "fail" && c.severity == "blocking");
    PreflightResult { ok, checks }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream as ClientStream};
    use std::thread;

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("beast-check-pf-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn download_activity_detected() {
        let d = tmpdir("dl");
        std::fs::write(d.join("shard.lock"), b"").unwrap();
        let c = check_download_active(&d);
        assert_eq!(c.status, "warn");
        assert!(c.detail.contains("do not interrupt"));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn no_download_activity() {
        let d = tmpdir("nodl");
        assert_eq!(check_download_active(&d).status, "pass");
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn missing_dir_skipped() {
        assert_eq!(
            check_download_active(Path::new("Z:/no/such/dir")).status,
            "skipped"
        );
    }

    #[test]
    fn disk_free_current_dir() {
        assert_eq!(check_disk_free(Path::new("."), 0.0001).status, "pass");
    }

    #[test]
    fn run_preflight_no_probe() {
        let d = tmpdir("rp");
        let m = d.join("m.gguf");
        std::fs::write(&m, b"GGUF").unwrap();
        let result = run_preflight(&[m.display().to_string()], &[], 8.0, false);
        let names: Vec<_> = result.checks.iter().map(|c| c.name.clone()).collect();
        assert!(names.contains(&format!("model:{}", m.display())));
        assert!(!names.iter().any(|n| n == "omlx_reachable"));
        std::fs::remove_dir_all(&d).ok();
    }

    #[test]
    fn missing_model_blocks() {
        let result = run_preflight(&["Z:/no/such/model.gguf".into()], &[], 8.0, false);
        assert!(!result.ok);
    }

    #[test]
    fn omlx_probe_unreachable_is_unknown() {
        // 192.0.2.0/24 = TEST-NET-1 (RFC 5737), guaranteed non-routable.
        let c = check_omlx("192.0.2.1", 8080, 1.0);
        assert_eq!(c.status, "unknown");
        assert!(c.detail.contains("UNKNOWN"));
    }

    #[test]
    fn omlx_probe_reachable_warns() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            if let Ok((conn, _)) = listener.accept() {
                drop(conn);
            }
        });
        let c = check_omlx("127.0.0.1", port, 2.0);
        assert_eq!(c.status, "warn");
        let _ = ClientStream::connect(("127.0.0.1", port));
        handle.join().ok();
    }

    #[test]
    fn mac_memory_always_unknown() {
        assert_eq!(check_mac_memory().status, "unknown");
    }

    #[test]
    fn preflight_includes_mac_memory_with_probe() {
        let result = run_preflight(&[], &[], 8.0, false);
        assert!(!result.checks.iter().any(|c| c.name == "mac_memory"));
        let result2 = run_preflight(&[], &[], 8.0, true);
        assert!(result2.checks.iter().any(|c| c.name == "mac_memory"));
    }
}
