//! `beast-server` — standalone OpenAI / Anthropic API server.
//!
//! Usage:
//!   beast-server [--listen 0.0.0.0:8080] [--model-id deepseek-v4.1-flash]
//!                [--api-key SECRET]
//!
//! Defaults to the deterministic `MockBackend` (no GGUF needed) so the
//! full HTTP/SSE surface can be exercised standalone; the production
//! backend plugs into `InferenceBackend` when available. Graceful
//! shutdown on SIGINT / SIGTERM.

use std::net::SocketAddr;
use std::sync::Arc;

use beast_server::backend::MockBackend;
use beast_server::routes::{router, AppState};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut listen: SocketAddr = "0.0.0.0:8080".parse()?;
    let mut model_id = "deepseek-v4.1-flash".to_string();
    let mut api_key: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => {
                listen = args.next().ok_or("--listen requires an address")?.parse()?;
            }
            "--model-id" => {
                model_id = args.next().ok_or("--model-id requires a value")?;
            }
            "--api-key" => {
                api_key = Some(args.next().ok_or("--api-key requires a value")?);
            }
            "-h" | "--help" => {
                println!("beast-server [--listen 0.0.0.0:8080] [--model-id ID] [--api-key KEY]");
                return Ok(());
            }
            other => {
                eprintln!("beast-server: unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let backend = MockBackend::new(model_id.clone());
    let state = Arc::new(AppState::new(backend, api_key, model_id));
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(listen).await?;
    eprintln!("beast-server: listening on {listen}");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).expect("install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => eprintln!("beast-server: SIGINT, shutting down"),
            _ = sigterm.recv() => eprintln!("beast-server: SIGTERM, shutting down"),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
