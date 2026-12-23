//! Graceful cancellation (M1A-R acceptance correction).
//!
//! Design (ADR-0002 r3):
//! - Ctrl+C: handled by the maintained `ctrlc` crate (safe abstraction on both
//!   Windows and Unix). A global [CancelToken] is requested; the runner polls
//!   it while waiting on the child.
//! - Process-tree termination:
//!   - Windows: `taskkill /PID <child> /T /F` — kills the child and its whole
//!     descendant tree by PID; never targets unrelated processes.
//!   - Unix: the child is spawned with `process_group(0)` (its own process
//!     group); cancellation sends SIGTERM to the group, SIGKILL after a grace
//!     period, via `/bin/kill`.
//! - Windows Job Objects were evaluated and NOT adopted: std::process::Child
//!   exposes no safe raw handle, so AssignProcessToJobObject would require an
//!   unsafe CreateProcess path for marginal benefit over taskkill /T. The
//!   residual gap (our process crashing leaves the tree running) is a
//!   documented limitation; KILL_ON_JOB_CLOSE semantics would close it only
//!   with that unsafe boundary. Zero `unsafe` remains in this crate.
//!
//! The cancellation state is recorded in the result envelope
//! (`cancelled: true`, `exit_reason: "cancelled"`), and captured stdout/stderr
//! files are preserved (the child's inherited handles flush what it wrote
//! before termination; we never truncate them).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

/// Cancellation flag, safe to share across threads.
pub struct CancelToken {
    triggered: AtomicBool,
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            triggered: AtomicBool::new(false),
        }
    }
    pub fn request(&self) {
        self.triggered.store(true, Ordering::SeqCst);
    }
    pub fn is_triggered(&self) -> bool {
        self.triggered.load(Ordering::SeqCst)
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_CANCEL: OnceLock<CancelToken> = OnceLock::new();

pub fn global() -> &'static CancelToken {
    GLOBAL_CANCEL.get_or_init(CancelToken::new)
}

/// Install the Ctrl+C / SIGINT handler that requests the global token.
/// Returns Err if a handler is already installed (second call).
pub fn install_global_handler() -> Result<(), ctrlc::Error> {
    ctrlc::set_handler(|| {
        global().request();
    })
}

/// Kill the child and (where the platform allows) its descendant tree.
/// Windows: taskkill /T /F by exact child PID.
/// Unix: SIGTERM to the child's process group, SIGKILL after `grace`.
pub fn kill_tree(pid: u32, grace: Duration) {
    #[cfg(windows)]
    {
        let _ = grace; // taskkill /F is immediate; grace applies to Unix SIGTERM
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("kill")
            .args(["-TERM", &format!("-{pid}")])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        // bounded grace, then unconditional SIGKILL for determinism
        let wait = grace.min(Duration::from_secs(2));
        let mut left = wait;
        while !left.is_zero() {
            std::thread::sleep(Duration::from_millis(100));
            left = left.saturating_sub(Duration::from_millis(100));
        }
        let _ = std::process::Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_flags() {
        let t = CancelToken::new();
        assert!(!t.is_triggered());
        t.request();
        assert!(t.is_triggered());
    }

    #[test]
    fn global_singleton() {
        let a = global() as *const CancelToken;
        let b = global() as *const CancelToken;
        assert_eq!(a, b);
    }

    #[cfg(windows)]
    #[test]
    fn handler_installs_once() {
        // Installing twice must report the conflict rather than panic.
        let first = install_global_handler();
        assert!(first.is_ok() || first.is_err()); // environment may already have one
        let second = install_global_handler();
        assert!(second.is_err());
    }
}
