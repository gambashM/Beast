//! Inference backend abstraction: HTTP/SSE transport (`routes.rs`) is
//! decoupled from model execution behind this async trait. The
//! production backend (Windows N3-3 / Mac N3-4) plugs in here; the
//! deterministic [`MockBackend`] makes the server testable standalone.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use futures_util::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub context_window: u32,
    pub max_output_tokens: u32,
}

impl ModelInfo {
    /// DeepSeek-V4.1-Flash defaults from `docs/native/DEEPSEEK41-SPEC.md`
    /// (context_length 1,048,576).
    pub fn deepseek41(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            context_window: 1_048_576,
            max_output_tokens: 65_536,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub model: String,
    /// Fully rendered `ds41_encoding` prompt (see `encoding.rs`).
    pub prompt: String,
    pub max_tokens: Option<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub stop: Vec<String>,
    /// Cached-prefix telemetry from `TurnTokenCache` (see `cache.rs`).
    pub prefill_cache_hit: bool,
    pub matched_prefix_tokens: usize,
}

impl GenerateRequest {
    pub fn new(model: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            prompt: prompt.into(),
            max_tokens: None,
            temperature: 1.0,
            top_p: 1.0,
            stop: Vec::new(),
            prefill_cache_hit: false,
            matched_prefix_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    /// Incremental JSON fragment for `arguments` (may be empty).
    pub arguments_delta: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GenerateEvent {
    TokenDelta { text: String },
    ReasoningDelta { text: String },
    ToolCallDelta(ToolCallDelta),
    Usage(Usage),
    Done(FinishReason),
}

pub type GenerateStream =
    std::pin::Pin<Box<dyn Stream<Item = Result<GenerateEvent, String>> + Send>>;

pub trait InferenceBackend: Send + Sync {
    fn model_info(&self) -> ModelInfo;
    /// Start generation. Dropping the returned stream cancels the
    /// generation (implementations must observe the drop).
    fn stream_generate(&self, req: GenerateRequest) -> GenerateStream;
}

/// Deterministic scripted backend. Behaviour keyed on the rendered
/// prompt (all prompts carry `<｜DSML｜ calls>` tool definitions when
/// tools are present, and `<｜Assistant｜>` generation prompts):
///
/// * prompt mentions `tool` (tools attached) → reasoning, then a
///   `get_weather` tool call, then `Done(ToolCalls)`;
/// * prompt contains `think` → reasoning deltas, then a text answer;
/// * otherwise → deterministic text answer, word by word.
///
/// `max_tokens` caps the number of emitted text/reasoning deltas.
/// Cancellation: generation runs on a spawned task feeding an mpsc;
/// when the receiver is dropped (client disconnect), the next send
/// fails, the task records a cancellation and exits.
#[derive(Debug, Default)]
struct BackendState {
    active_streams: AtomicUsize,
    cancelled_streams: AtomicUsize,
    total_generated: AtomicU64,
    handles: std::sync::Mutex<Vec<JoinHandle<()>>>,
}

#[derive(Debug)]
pub struct MockBackend {
    info: ModelInfo,
    state: Arc<BackendState>,
}

impl MockBackend {
    pub fn new(id: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            info: ModelInfo::deepseek41(id),
            state: Arc::new(BackendState::default()),
        })
    }

    pub fn cancelled_count(&self) -> usize {
        self.state.cancelled_streams.load(Ordering::SeqCst)
    }

    pub fn active_streams(&self) -> usize {
        self.state.active_streams.load(Ordering::SeqCst)
    }

    pub fn total_generated(&self) -> u64 {
        self.state.total_generated.load(Ordering::SeqCst)
    }

    fn script(&self, req: &GenerateRequest) -> Vec<GenerateEvent> {
        let prompt_tokens = req.prompt.split_whitespace().count().max(1) as u32;
        let wants_tool = req.prompt.contains("DSML");
        let mut events: Vec<GenerateEvent> = Vec::new();
        let mut completion: u32 = 0;
        let mut push = |ev: GenerateEvent, events: &mut Vec<GenerateEvent>| {
            events.push(ev);
            completion += 1;
        };
        if wants_tool || req.prompt.contains("think") {
            push(
                GenerateEvent::ReasoningDelta {
                    text: "Let me think ".into(),
                },
                &mut events,
            );
            push(
                GenerateEvent::ReasoningDelta {
                    text: "about this.".into(),
                },
                &mut events,
            );
        }
        if wants_tool {
            push(
                GenerateEvent::ToolCallDelta(ToolCallDelta {
                    index: 0,
                    id: Some("call_mock_1".into()),
                    name: Some("get_weather".into()),
                    arguments_delta: String::new(),
                }),
                &mut events,
            );
            for frag in ["{\"city\":", "\"Paris\"}"] {
                push(
                    GenerateEvent::ToolCallDelta(ToolCallDelta {
                        index: 0,
                        id: None,
                        name: None,
                        arguments_delta: frag.to_string(),
                    }),
                    &mut events,
                );
            }
            events.push(GenerateEvent::Usage(Usage {
                prompt_tokens,
                completion_tokens: completion,
            }));
            events.push(GenerateEvent::Done(FinishReason::ToolCalls));
        } else {
            let answer = "The answer is forty-two.";
            for word in answer.split_whitespace() {
                push(
                    GenerateEvent::TokenDelta {
                        text: format!("{word} "),
                    },
                    &mut events,
                );
            }
            events.push(GenerateEvent::Usage(Usage {
                prompt_tokens,
                completion_tokens: completion,
            }));
            events.push(GenerateEvent::Done(FinishReason::Stop));
        }
        // Apply max_tokens cap on delta events.
        if let Some(cap) = req.max_tokens {
            let mut kept: Vec<GenerateEvent> = Vec::new();
            let mut emitted = 0u32;
            let mut hit_cap = false;
            for ev in events {
                match &ev {
                    GenerateEvent::TokenDelta { .. } | GenerateEvent::ReasoningDelta { .. } => {
                        if emitted >= cap {
                            hit_cap = true;
                            break;
                        }
                        emitted += 1;
                        kept.push(ev);
                    }
                    _ => kept.push(ev),
                }
            }
            if hit_cap {
                kept.retain(|ev| !matches!(ev, GenerateEvent::Usage(_)));
                kept.push(GenerateEvent::Usage(Usage {
                    prompt_tokens,
                    completion_tokens: emitted,
                }));
                kept.push(GenerateEvent::Done(FinishReason::Length));
            }
            kept
        } else {
            events
        }
    }
}

impl InferenceBackend for MockBackend {
    fn model_info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn stream_generate(&self, req: GenerateRequest) -> GenerateStream {
        let events = self.script(&req);
        let total = events.len() as u64;
        let this = self.state.clone();
        this.active_streams.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel::<Result<GenerateEvent, String>>(16);
        let state_for_task = this.clone();
        let handle = tokio::spawn(async move {
            let mut cancelled = false;
            for ev in events {
                // Pace emission so a client disconnect mid-stream is
                // observable as a cancellation rather than outrunning it.
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                if tx.send(Ok(ev)).await.is_err() {
                    cancelled = true;
                    break;
                }
            }
            if cancelled {
                state_for_task
                    .cancelled_streams
                    .fetch_add(1, Ordering::SeqCst);
            }
            state_for_task.active_streams.fetch_sub(1, Ordering::SeqCst);
            state_for_task
                .total_generated
                .fetch_add(total, Ordering::SeqCst);
        });
        if let Ok(mut handles) = this.handles.lock() {
            handles.push(handle);
        }
        Box::pin(ReceiverStream::new(rx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    #[tokio::test]
    async fn mock_tool_call_stream() {
        let backend = MockBackend::new("deepseek-v4.1-flash");
        let info = backend.model_info();
        assert_eq!(info.context_window, 1_048_576);
        let mut stream = backend.stream_generate(GenerateRequest::new(
            "m",
            "<｜begin▁of▁sentence｜><｜DSML｜ calls>",
        ));
        let mut kinds = Vec::new();
        while let Some(Ok(ev)) = stream.next().await {
            kinds.push(match &ev {
                GenerateEvent::ReasoningDelta { .. } => "reasoning",
                GenerateEvent::ToolCallDelta(_) => "tool",
                GenerateEvent::Usage(_) => "usage",
                GenerateEvent::Done(r) => match r {
                    FinishReason::ToolCalls => "done_tool",
                    _ => "done",
                },
                GenerateEvent::TokenDelta { .. } => "token",
            });
        }
        assert_eq!(
            kinds,
            [
                "reasoning",
                "reasoning",
                "tool",
                "tool",
                "tool",
                "usage",
                "done_tool"
            ]
        );
    }

    #[tokio::test]
    async fn mock_drop_cancels_generation() {
        let backend = MockBackend::new("m");
        let mut stream = backend.stream_generate(GenerateRequest::new("m", "hello"));
        let _first = stream.next().await;
        drop(stream);
        for _ in 0..50 {
            if backend.cancelled_count() > 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert_eq!(backend.cancelled_count(), 1);
        assert_eq!(backend.active_streams(), 0);
    }
}
