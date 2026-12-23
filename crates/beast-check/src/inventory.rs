//! Hardware inventory (port of Python inventory.py). Windows via CIM/
//! nvidia-smi; other platforms best-effort with explicit "unavailable" marks.

use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

fn run(cmd: &mut Command) -> Option<String> {
    let out = cmd
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).to_string())
    } else {
        None
    }
}

fn powershell_json(script: &str) -> Option<Value> {
    let raw = run(Command::new("powershell").args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        script,
    ]))?;
    serde_json::from_str(&raw).ok()
}

fn as_list(v: Value) -> Value {
    match v {
        Value::Array(a) => Value::Array(a),
        Value::Null => Value::Array(vec![]),
        other => Value::Array(vec![other]),
    }
}

pub fn collect_windows() -> Value {
    let mut inv = serde_json::Map::new();
    inv.insert("platform".into(), json!("windows"));

    let cpu = powershell_json(
        "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json");
    inv.insert(
        "cpu".into(),
        cpu.map(as_list)
            .unwrap_or(json!("unavailable: CIM query failed")),
    );

    let ram = powershell_json(
        "$os=Get-CimInstance Win32_OperatingSystem; [pscustomobject]@{TotalGB=[math]::Round($os.TotalVisibleMemorySize/1MB,1); FreeGB=[math]::Round($os.FreePhysicalMemory/1MB,1)} | ConvertTo-Json");
    inv.insert(
        "ram".into(),
        ram.map(as_list)
            .unwrap_or(json!("unavailable: CIM query failed")),
    );

    let mem = powershell_json(
        "Get-CimInstance Win32_PhysicalMemory | Select-Object Manufacturer,Capacity,Speed,ConfiguredClockSpeed | ConvertTo-Json");
    inv.insert(
        "memory_modules".into(),
        mem.map(as_list)
            .unwrap_or(json!("unavailable: CIM query failed")),
    );

    let gpus = run(Command::new("nvidia-smi").args([
        "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader",
    ]));
    inv.insert(
        "gpu".into(),
        match gpus {
            Some(t) if !t.trim().is_empty() => json!(t
                .trim()
                .lines()
                .map(|l| l.trim().to_string())
                .collect::<Vec<_>>()),
            _ => json!("unavailable: nvidia-smi not found or failed"),
        },
    );

    let disks = powershell_json(
        "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,Size | ConvertTo-Json",
    );
    inv.insert(
        "disks".into(),
        disks
            .map(as_list)
            .unwrap_or(json!("unavailable: CIM query failed")),
    );

    let nics = powershell_json(
        "Get-NetAdapter -Physical | Select-Object Name,LinkSpeed,Status | ConvertTo-Json",
    );
    inv.insert(
        "nics".into(),
        nics.map(as_list)
            .unwrap_or(json!("unavailable: CIM query failed")),
    );

    let os = powershell_json(
        "Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber | ConvertTo-Json");
    inv.insert(
        "os".into(),
        os.map(as_list)
            .unwrap_or(json!("unavailable: CIM query failed")),
    );

    Value::Object(inv)
}

pub fn collect_other() -> Value {
    let mut inv = serde_json::Map::new();
    inv.insert("platform".into(), json!(std::env::consts::OS));
    inv.insert("machine".into(), json!(std::env::consts::ARCH));
    inv.insert("note".into(), json!(
        "full inventory for non-Windows platforms is best-effort; missing fields are marked unavailable"));
    for (field, cmd, args) in [
        ("cpu", "sysctl", vec!["-n", "machdep.cpu.brand_string"]),
        ("mem_bytes", "sysctl", vec!["-n", "hw.memsize"]),
        ("os", "sw_vers", vec!["-productVersion"]),
    ] {
        let out = run(Command::new(cmd).args(&args));
        inv.insert(
            field.into(),
            out.map(|s| json!(s.trim()))
                .unwrap_or(json!(format!("unavailable: {cmd} not on PATH or failed"))),
        );
    }
    Value::Object(inv)
}

pub fn collect() -> Value {
    let inventory = if cfg!(windows) {
        collect_windows()
    } else {
        collect_other()
    };
    json!({
        "collected_at": utc_now(),
        "runtime": format!("rust-{}", env!("CARGO_PKG_VERSION")),
        "hostname": hostname(),
        "inventory": inventory,
    })
}

pub fn digest(inventory: &Value) -> String {
    // Deterministic digest: recursive key sort + sha256 (DefaultHasher is not
    // guaranteed stable across runs/versions).
    let v = sort_value(inventory);
    let canon = serde_json::to_string(&v).unwrap_or_default();
    crate::sha256::sha256_hex(canon.as_bytes())
        .chars()
        .take(16)
        .collect()
}

fn sort_value(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut entries: Vec<_> = map
                .iter()
                .map(|(k, val)| (k.clone(), sort_value(val)))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(entries.into_iter().collect())
        }
        Value::Array(a) => Value::Array(a.iter().map(sort_value).collect()),
        other => other.clone(),
    }
}

pub fn utc_now() -> String {
    // RFC3339-ish UTC timestamp without chrono dep: use system time via
    // std::time + manual formatting.
    use std::time::{SystemTime, UNIX_EPOCH};
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (y, mo, da, h, mi, s) = civil_from_unix(secs);
    format!("{y:04}-{mo:02}-{da:02}T{h:02}:{mi:02}:{s:02}+00:00")
}

/// Days-from-civil algorithm (Howard Hinnant), pure arithmetic, no deps.
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let h = (rem / 3600) as u32;
    let mi = ((rem % 3600) / 60) as u32;
    let s = (rem % 60) as u32;
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d, h, mi, s)
}

fn hostname() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "unknown".into())
}

/// Free physical RAM in GiB (Windows via CIM). None elsewhere.
pub fn ram_free_gb() -> Option<f64> {
    if !cfg!(windows) {
        return None;
    }
    let v = powershell_json(
        "$os=Get-CimInstance Win32_OperatingSystem; [pscustomobject]@{FreeGB=[math]::Round($os.FreePhysicalMemory/1MB,1)} | ConvertTo-Json")?;
    v.as_object()?.get("FreeGB")?.as_f64()
}

/// Free disk GB for the path's drive (Windows via CIM LogicalDisk). None elsewhere.
pub fn disk_free_gb(path: &Path) -> Option<f64> {
    if !cfg!(windows) {
        return None;
    }
    let abs = std::fs::canonicalize(path).ok()?;
    let drive = abs.components().next()?;
    let mut letter = drive
        .as_os_str()
        .to_string_lossy()
        .trim_end_matches(':')
        .to_string();
    // Windows canonicalize yields verbatim paths (\\?\C:\...); strip the prefix.
    if let Some(rest) = letter.strip_prefix(r"\\?\") {
        letter = rest.to_string();
    }
    // Single quotes only inside the PS script: double quotes get stripped by
    // the Windows command-line parser when powershell -Command takes the
    // script as one argv element.
    let v = powershell_json(&format!(
        "Get-CimInstance Win32_LogicalDisk | Where-Object {{ $_.DeviceID -eq '{letter}:' }} | Select-Object FreeSpace | ConvertTo-Json"))?;
    Some(v.as_object()?.get("FreeSpace")?.as_f64()? / 1e9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_deterministic() {
        let inv = json!({"a": 1, "b": [1, 2]});
        assert_eq!(digest(&inv), digest(&json!({"b": [1, 2], "a": 1})));
        assert_ne!(digest(&inv), digest(&json!({"a": 2})));
    }

    #[test]
    fn collect_top_level() {
        let inv = collect();
        for key in ["collected_at", "runtime", "hostname", "inventory"] {
            assert!(inv.get(key).is_some(), "missing {key}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn collect_windows_structure() {
        let inv = collect_windows();
        for key in ["cpu", "ram", "gpu", "disks", "nics", "os"] {
            assert!(inv.get(key).is_some(), "missing inventory section: {key}");
        }
        // values are data or explicit "unavailable: ..." strings — never None
        for (_, val) in inv.as_object().unwrap() {
            assert!(!val.is_null());
        }
    }

    #[test]
    fn civil_dates() {
        // 2026-12-17T00:00:00Z = 1797552000? verify against known: 2024-02-29T00:00:00Z = 1709164800
        assert_eq!(civil_from_unix(1709164800), (2024, 2, 29, 0, 0, 0));
        assert_eq!(civil_from_unix(0), (1970, 1, 1, 0, 0, 0));
    }
}
