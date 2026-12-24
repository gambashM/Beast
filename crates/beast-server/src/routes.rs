//! HTTP + SSE API surface: OpenAI (`/v1/chat/completions`, `/v1/models`)
//! and Anthropic (`/v1/messages`), plus `/health` and `/metrics`.
//! Transport only: prompts are rendered by `encoding::ds41_encoding`
//! and generation is delegated to `InferenceBackend`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::backend::{FinishReason, GenerateEvent, GenerateRequest, InferenceBackend};
use crate::cache::{PrefixMatch, TurnTokenCache};
use crate::encoding::{render_openai, ChatMessage, ToolDef};

#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct Metrics {
    pub requests: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub active_streams: u64,
}

pub struct AppState {
    pub backend: Arc<dyn InferenceBackend>,
    pub cache: Arc<Mutex<TurnTokenCache>>,
    pub api_key: Option<String>,
    pub model_id: String,
    pub metrics: Arc<Mutex<Metrics>>,
    pub started_at: Instant,
}

impl AppState {
    pub fn new(
        backend: Arc<dyn InferenceBackend>,
        api_key: Option<String>,
        model_id: impl Into<String>,
    ) -> Self {
        Self {
            backend,
            cache: Arc::new(Mutex::new(TurnTokenCache::new(1024))),
            api_key,
            model_id: model_id.into(),
            metrics: Arc::new(Mutex::new(Metrics::default())),
            started_at: Instant::now(),
        }
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .layer(middleware::from_fn_with_state(state.clone(), require_auth))
        .with_state(state)
}

async fn require_auth(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    req: axum::http::Request<axum::body::Body>,
    next: Next,
) -> Response {
    if let Some(key) = &state.api_key {
        let ok = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(|v| v == key)
            .unwrap_or(false)
            || headers
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .map(|v| v == key)
                .unwrap_or(false);
        if !ok {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"error": "invalid api key"})),
            )
                .into_response();
        }
    }
    next.run(req).await
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let info = state.backend.model_info();
    Json(json!({
        "status": "ok",
        "model": state.model_id,
        "backend": "ready",
        "context_window": info.context_window,
        "max_output_tokens": info.max_output_tokens,
    }))
}

#[derive(Deserialize)]
struct MetricsQuery {
    format: Option<String>,
}

async fn metrics(
    State(state): State<Arc<AppState>>,
    Query(q): Query<MetricsQuery>,
    headers: HeaderMap,
) -> Response {
    let m = *state.metrics.lock().unwrap();
    let want_prom = q.format.as_deref() == Some("prometheus")
        || headers
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|a| a.contains("text/plain"));
    if want_prom {
        let body = format!(
            "beast_requests_total {requests}\n\
             beast_cache_hits_total {hits}\n\
             beast_cache_misses_total {misses}\n\
             beast_prompt_tokens_total {prompt}\n\
             beast_completion_tokens_total {completion}\n\
             beast_active_streams {active}\n\
             beast_uptime_seconds {uptime}\n",
            requests = m.requests,
            hits = m.cache_hits,
            misses = m.cache_misses,
            prompt = m.prompt_tokens,
            completion = m.completion_tokens,
            active = m.active_streams,
            uptime = state.started_at.elapsed().as_secs(),
        );
        return ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], body).into_response();
    }
    Json(json!({
        "beast_requests_total": m.requests,
        "beast_cache_hits_total": m.cache_hits,
        "beast_cache_misses_total": m.cache_misses,
        "beast_prompt_tokens_total": m.prompt_tokens,
        "beast_completion_tokens_total": m.completion_tokens,
        "beast_active_streams": m.active_streams,
        "uptime_seconds": state.started_at.elapsed().as_secs(),
        "model": state.model_id,
    }))
    .into_response()
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": now_secs(),
            "owned_by": "beast"
        }]
    }))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn bad_request(msg: impl Into<String>) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": msg.into()}))).into_response()
}

fn count_request(state: &AppState) {
    state.metrics.lock().unwrap().requests += 1;
}

fn record_usage(state: &AppState, prompt: u32, completion: u32) {
    let mut m = state.metrics.lock().unwrap();
    m.prompt_tokens += u64::from(prompt);
    m.completion_tokens += u64::from(completion);
}

/// Render + cache-lookup + record; returns (prompt, GenerateRequest).
fn prepare(
    state: &AppState,
    messages: &[ChatMessage],
    tools: &[ToolDef],
    max_tokens: Option<u32>,
    temperature: f32,
    top_p: f32,
    stop: Vec<String>,
) -> Result<(String, GenerateRequest, PrefixMatch), Response> {
    for m in messages {
        if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
            return Err(bad_request(format!("unsupported role: {}", m.role)));
        }
    }
    let prompt = render_openai(messages, tools);
    let match_ = {
        let mut cache = state.cache.lock().unwrap();
        let m = cache.lookup(messages);
        cache.record(messages);
        m
    };
    {
        let mut met = state.metrics.lock().unwrap();
        if match_.hit {
            met.cache_hits += 1;
        } else {
            met.cache_misses += 1;
        }
    }
    let req = GenerateRequest {
        model: state.model_id.clone(),
        prompt: prompt.clone(),
        max_tokens,
        temperature,
        top_p,
        stop,
        prefill_cache_hit: match_.hit,
        matched_prefix_tokens: match_.matched_prefix_tokens,
    };
    Ok((prompt, req, match_))
}

// ---------------- OpenAI ----------------

#[derive(Deserialize)]
struct ChatMessageReq {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallReq>>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
struct ToolCallReq {
    #[serde(default)]
    id: String,
    function: ToolCallFunctionReq,
}

#[derive(Deserialize)]
struct ToolCallFunctionReq {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct ToolDefReq {
    #[serde(default)]
    function: Option<ToolDefFunctionReq>,
    #[serde(flatten)]
    rest: HashMap<String, Value>,
}

#[derive(Deserialize)]
struct ToolDefFunctionReq {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    parameters: Value,
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageReq>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop: Option<Vec<Value>>,
    #[serde(default)]
    tools: Option<Vec<ToolDefReq>>,
}

fn content_blocks_to_messages(role: &str, content: &Value) -> Vec<ChatMessage> {
    if let Some(text) = content.as_str() {
        return vec![ChatMessage {
            role: role.to_string(),
            content: text.to_string(),
            ..Default::default()
        }];
    }
    let mut out = Vec::new();
    if let Some(blocks) = content.as_array() {
        for b in blocks {
            match b.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let text = b.get("text").and_then(Value::as_str).unwrap_or_default();
                    if role == "user" {
                        out.push(ChatMessage::user(text));
                    } else {
                        out.push(ChatMessage::assistant(text));
                    }
                }
                Some("tool_result") => {
                    let id = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                    let text = b
                        .get("content")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    out.push(ChatMessage::tool(id, text));
                }
                Some("thinking") => {
                    let mut m = ChatMessage::assistant("");
                    m.reasoning_content = Some(
                        b.get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .into(),
                    );
                    out.push(m);
                }
                Some("tool_use") => {
                    let mut m = ChatMessage::assistant("");
                    m.tool_calls.push(crate::encoding::ToolCall {
                        id: b
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .into(),
                        name: b
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .into(),
                        arguments: b.get("input").cloned().unwrap_or(Value::Null),
                    });
                    out.push(m);
                }
                _ => {}
            }
        }
    }
    out
}

fn to_chat_messages(reqs: &[ChatMessageReq]) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    for r in reqs {
        if r.role == "tool" {
            let text = r.content.as_str().unwrap_or_default().to_string();
            out.push(ChatMessage::tool(
                r.tool_call_id.clone().unwrap_or_default(),
                text,
            ));
            continue;
        }
        if r.role == "assistant" && r.content.is_string() {
            let mut m = ChatMessage::assistant(r.content.as_str().unwrap_or_default().to_string());
            m.reasoning_content = r.reasoning_content.clone();
            if let Some(calls) = &r.tool_calls {
                m.tool_calls = calls
                    .iter()
                    .map(|c| crate::encoding::ToolCall {
                        id: c.id.clone(),
                        name: c.function.name.clone(),
                        arguments: c.function.arguments.clone(),
                    })
                    .collect();
            }
            out.push(m);
            continue;
        }
        out.extend(content_blocks_to_messages(&r.role, &r.content));
    }
    out
}

fn to_tool_defs(reqs: Option<&[ToolDefReq]>) -> Vec<ToolDef> {
    reqs.map(|v| {
        v.iter()
            .filter_map(|t| {
                t.function.as_ref().map(|f| ToolDef {
                    name: f.name.clone(),
                    description: f.description.clone(),
                    parameters: f.parameters.clone(),
                })
            })
            .collect()
    })
    .unwrap_or_default()
}

fn stop_strings(req: &ChatCompletionRequest) -> Vec<String> {
    req.stop
        .as_ref()
        .map(|v| {
            v.iter()
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn finish_reason_str(r: &FinishReason) -> &'static str {
    match r {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
    }
}

#[derive(Default)]
struct Collected {
    content: String,
    reasoning: String,
    tool_calls: Vec<(usize, String, String, String)>, // index, id, name, args
    usage: Option<crate::backend::Usage>,
    finish: Option<FinishReason>,
}

fn collect_event(acc: &mut Collected, ev: GenerateEvent) {
    match ev {
        GenerateEvent::TokenDelta { text } => acc.content.push_str(&text),
        GenerateEvent::ReasoningDelta { text } => acc.reasoning.push_str(&text),
        GenerateEvent::ToolCallDelta(d) => {
            if let Some(slot) = acc.tool_calls.iter_mut().find(|t| t.0 == d.index) {
                if let Some(id) = d.id {
                    slot.1 = id;
                }
                if let Some(name) = d.name {
                    slot.2 = name;
                }
                slot.3.push_str(&d.arguments_delta);
            } else {
                acc.tool_calls.push((
                    d.index,
                    d.id.unwrap_or_default(),
                    d.name.unwrap_or_default(),
                    d.arguments_delta,
                ));
            }
        }
        GenerateEvent::Usage(u) => acc.usage = Some(u),
        GenerateEvent::Done(r) => acc.finish = Some(r),
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    count_request(&state);
    let messages = to_chat_messages(&req.messages);
    let tools = to_tool_defs(req.tools.as_deref());
    let (_prompt, gen_req, _match) = match prepare(
        &state,
        &messages,
        &tools,
        req.max_tokens,
        req.temperature.unwrap_or(1.0),
        req.top_p.unwrap_or(1.0),
        stop_strings(&req),
    ) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if req.stream {
        return sse_openai(
            state,
            gen_req,
            req.stream_options.map(|o| o.include_usage).unwrap_or(false),
        );
    }
    let mut acc = Collected::default();
    let mut stream = state.backend.stream_generate(gen_req);
    while let Some(item) = stream.next().await {
        match item {
            Ok(ev) => collect_event(&mut acc, ev),
            Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"error": e}))).into_response(),
        }
    }
    if let Some(u) = acc.usage {
        record_usage(&state, u.prompt_tokens, u.completion_tokens);
    }
    let mut message = json!({"role": "assistant", "content": acc.content});
    if !acc.reasoning.is_empty() {
        message["reasoning_content"] = json!(acc.reasoning);
    }
    if !acc.tool_calls.is_empty() {
        message["tool_calls"] = json!(acc
            .tool_calls
            .iter()
            .map(|(_, id, name, args)| {
                json!({"id": id, "type": "function",
                   "function": {"name": name, "arguments": args}})
            })
            .collect::<Vec<_>>());
    }
    Json(json!({
        "id": format!("chatcmpl-{}", state.metrics.lock().unwrap().requests),
        "object": "chat.completion",
        "created": now_secs(),
        "model": state.model_id,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason_str(&acc.finish.unwrap_or(FinishReason::Stop)),
        }],
        "usage": {
            "prompt_tokens": acc.usage.map(|u| u.prompt_tokens).unwrap_or(0),
            "completion_tokens": acc.usage.map(|u| u.completion_tokens).unwrap_or(0),
            "total_tokens": acc.usage.map(|u| u.prompt_tokens + u.completion_tokens).unwrap_or(0),
        },
    }))
    .into_response()
}

struct StreamGuard(Arc<Mutex<Metrics>>);

impl Drop for StreamGuard {
    fn drop(&mut self) {
        if let Ok(mut m) = self.0.lock() {
            m.active_streams = m.active_streams.saturating_sub(1);
        }
    }
}

fn sse_openai(state: Arc<AppState>, gen_req: GenerateRequest, include_usage: bool) -> Response {
    state.metrics.lock().unwrap().active_streams += 1;
    let guard = StreamGuard(state.metrics.clone());
    let stream = state.backend.stream_generate(gen_req);
    let id = format!("chatcmpl-{}", state.metrics.lock().unwrap().requests);
    let model = state.model_id.clone();
    let metrics = state.metrics.clone();
    let s = stream::unfold(
        (
            stream,
            Some(guard),
            false, // role chunk sent
            include_usage,
            id,
            model,
            metrics,
        ),
        move |st| async move {
            let (mut inner, guard, role_sent, include_usage, id, model, metrics) = st;
            if !role_sent {
                return Some((
                    Event::default().data(
                        serde_json::to_string(&json!({
                            "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                            "model": model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
                        }))
                        .unwrap(),
                    ),
                    (inner, guard, true, include_usage, id, model, metrics),
                ));
            }
            match inner.next().await {
                Some(Ok(GenerateEvent::TokenDelta { text })) => Some((
                    Event::default().data(
                        serde_json::to_string(&json!({
                            "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
                        }))
                        .unwrap(),
                    ),
                    (inner, guard, true, include_usage, id, model, metrics),
                )),
                Some(Ok(GenerateEvent::ReasoningDelta { text })) => Some((
                    Event::default().data(
                        serde_json::to_string(&json!({
                            "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                            "model": model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": null}]
                        }))
                        .unwrap(),
                    ),
                    (inner, guard, true, include_usage, id, model, metrics),
                )),
                Some(Ok(GenerateEvent::ToolCallDelta(d))) => {
                    let mut fn_obj = serde_json::Map::new();
                    if let Some(name) = d.name {
                        fn_obj.insert("name".into(), json!(name));
                    }
                    if !d.arguments_delta.is_empty() {
                        fn_obj.insert("arguments".into(), json!(d.arguments_delta));
                    }
                    let mut tc = serde_json::Map::new();
                    tc.insert("index".into(), json!(d.index));
                    if let Some(id) = d.id {
                        tc.insert("id".into(), json!(id));
                    }
                    tc.insert("type".into(), json!("function"));
                    tc.insert("function".into(), Value::Object(fn_obj));
                    Some((
                        Event::default().data(
                            serde_json::to_string(&json!({
                                "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                                "model": model,
                                "choices": [{"index": 0, "delta": {"tool_calls": [tc]}, "finish_reason": null}]
                            }))
                            .unwrap(),
                        ),
                        (inner, guard, true, include_usage, id, model, metrics),
                    ))
                }
                Some(Ok(GenerateEvent::Usage(u))) => {
                    if let Ok(mut m) = metrics.lock() {
                        m.prompt_tokens += u64::from(u.prompt_tokens);
                        m.completion_tokens += u64::from(u.completion_tokens);
                    }
                    if include_usage {
                        Some((
                            Event::default().data(
                                serde_json::to_string(&json!({
                                    "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                                    "model": model,
                                    "choices": [],
                                    "usage": {"prompt_tokens": u.prompt_tokens,
                                              "completion_tokens": u.completion_tokens,
                                              "total_tokens": u.prompt_tokens + u.completion_tokens}
                                }))
                                .unwrap(),
                            ),
                            (inner, guard, true, include_usage, id, model, metrics),
                        ))
                    } else {
                        // Drop usage silently, keep going.
                        Some((
                            Event::default().data(serde_json::to_string(&json!({
                                "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                                "model": model,
                                "choices": [], "usage": null
                            })).unwrap()),
                            (inner, guard, true, include_usage, id, model, metrics),
                        ))
                    }
                }
                Some(Ok(GenerateEvent::Done(reason))) => {
                    drop(guard);
                    let frames = vec![
                        Event::default().data(
                            serde_json::to_string(&json!({
                                "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                                "model": model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason_str(&reason)}]
                            }))
                            .unwrap(),
                        ),
                        Event::default().data("[DONE]"),
                    ];
                    // unfold yields one item at a time; stash the DONE
                    // frame by returning it via a second unfold pass is
                    // awkward, so return finish chunk and let the
                    // wrapper below append [DONE] via a chained stream.
                    let _ = frames;
                    Some((
                        Event::default().data(
                            serde_json::to_string(&json!({
                                "id": id, "object": "chat.completion.chunk", "created": now_secs(),
                                "model": model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason_str(&reason)}]
                            }))
                            .unwrap(),
                        ),
                        (inner, None, true, include_usage, id, model, metrics),
                    ))
                }
                _ => None, // stream ended / error: guard drops with state
            }
        },
    );
    // Append the terminal `data: [DONE]` frame after the stream ends.
    let done =
        stream::once(async { Ok::<_, std::convert::Infallible>(Event::default().data("[DONE]")) });
    Sse::new(s.map(Ok).chain(done))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ---------------- Anthropic ----------------

#[derive(Deserialize)]
#[allow(dead_code)]
struct AnthropicRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<Value>,
    max_tokens: u32,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<AnthropicTool>>,
}

#[derive(Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Value,
}

#[derive(Deserialize)]
struct AnthropicTool {
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    input_schema: Value,
}

fn anthropic_to_chat(req: &AnthropicRequest) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(sys) = &req.system {
        for m in content_blocks_to_messages("system", sys) {
            out.push(m);
        }
    }
    for m in &req.messages {
        out.extend(content_blocks_to_messages(&m.role, &m.content));
    }
    out
}

fn anthropic_tools(req: &AnthropicRequest) -> Vec<ToolDef> {
    req.tools
        .as_ref()
        .map(|v| {
            v.iter()
                .map(|t| ToolDef {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: t.input_schema.clone(),
                })
                .collect()
        })
        .unwrap_or_default()
}

fn stop_reason_str(r: &FinishReason) -> &'static str {
    match r {
        FinishReason::Stop => "end_turn",
        FinishReason::Length => "max_tokens",
        FinishReason::ToolCalls => "tool_use",
    }
}

async fn messages(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AnthropicRequest>,
) -> Response {
    count_request(&state);
    let chat_messages = anthropic_to_chat(&req);
    let tools = anthropic_tools(&req);
    let (_prompt, gen_req, _match) = match prepare(
        &state,
        &chat_messages,
        &tools,
        Some(req.max_tokens),
        req.temperature.unwrap_or(1.0),
        req.top_p.unwrap_or(1.0),
        Vec::new(),
    ) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if req.stream {
        return anthropic_sse(state, gen_req);
    }
    let mut acc = Collected::default();
    let mut stream = state.backend.stream_generate(gen_req);
    while let Some(item) = stream.next().await {
        match item {
            Ok(ev) => collect_event(&mut acc, ev),
            Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"error": e}))).into_response(),
        }
    }
    if let Some(u) = acc.usage {
        record_usage(&state, u.prompt_tokens, u.completion_tokens);
    }
    let mut content = Vec::new();
    if !acc.reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": acc.reasoning}));
    }
    if !acc.content.is_empty() {
        content.push(json!({"type": "text", "text": acc.content}));
    }
    for (_idx, id, name, args) in &acc.tool_calls {
        let input: Value = serde_json::from_str(args).unwrap_or(Value::Null);
        content.push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    Json(json!({
        "id": format!("msg_{}", state.metrics.lock().unwrap().requests),
        "type": "message",
        "role": "assistant",
        "model": state.model_id,
        "content": content,
        "stop_reason": stop_reason_str(&acc.finish.unwrap_or(FinishReason::Stop)),
        "stop_sequence": null,
        "usage": {
            "input_tokens": acc.usage.map(|u| u.prompt_tokens).unwrap_or(0),
            "output_tokens": acc.usage.map(|u| u.completion_tokens).unwrap_or(0),
        },
    }))
    .into_response()
}

fn anthropic_sse(state: Arc<AppState>, gen_req: GenerateRequest) -> Response {
    state.metrics.lock().unwrap().active_streams += 1;
    let guard = StreamGuard(state.metrics.clone());
    let inner = state.backend.stream_generate(gen_req);
    let id = format!("msg_{}", state.metrics.lock().unwrap().requests);
    let model = state.model_id.clone();
    let metrics = state.metrics.clone();

    #[derive(Clone, Copy, PartialEq)]
    enum BlockKind {
        Thinking,
        Text,
        ToolUse,
    }

    struct AnthropicSse {
        inner: crate::backend::GenerateStream,
        guard: Option<StreamGuard>,
        pending: std::collections::VecDeque<Event>,
        started: bool,
        open_block: Option<BlockKind>,
        next_index: usize,
        usage: Option<crate::backend::Usage>,
        metrics: Arc<Mutex<Metrics>>,
        id: String,
        model: String,
    }

    fn frame(event: &str, payload: Value) -> Event {
        Event::default()
            .event(event)
            .data(serde_json::to_string(&payload).unwrap())
    }

    let s = AnthropicSse {
        inner,
        guard: Some(guard),
        pending: std::collections::VecDeque::new(),
        started: false,
        open_block: None,
        next_index: 0,
        usage: None,
        metrics,
        id,
        model,
    };

    let s = stream::unfold(s, |mut st| async move {
        if let Some(ev) = st.pending.pop_front() {
            return Some((ev, st));
        }
        if !st.started {
            st.started = true;
            st.pending.push_back(frame(
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": st.id, "type": "message", "role": "assistant",
                        "content": [], "model": st.model,
                        "stop_reason": null, "stop_sequence": null,
                        "usage": {"input_tokens": 0, "output_tokens": 0}
                    }
                }),
            ));
            return st.pending.pop_front().map(|ev| (ev, st));
        }
        loop {
            let item = st.inner.as_mut().next().await?;
            let is_reasoning = matches!(item, Ok(GenerateEvent::ReasoningDelta { .. }));
            match item {
                Ok(GenerateEvent::Usage(u)) => {
                    if let Ok(mut m) = st.metrics.lock() {
                        m.prompt_tokens += u64::from(u.prompt_tokens);
                        m.completion_tokens += u64::from(u.completion_tokens);
                    }
                    st.usage = Some(u);
                    // No frame for usage alone; poll the next event.
                    continue;
                }
                Ok(GenerateEvent::Done(reason)) => {
                    if st.open_block.take().is_some() {
                        st.pending.push_back(frame(
                            "content_block_stop",
                            json!({"type": "content_block_stop", "index": st.next_index - 1}),
                        ));
                    }
                    st.pending.push_back(frame(
                    "message_delta",
                    json!({
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason_str(&reason), "stop_sequence": null},
                        "usage": {"output_tokens": st.usage.map(|u| u.completion_tokens).unwrap_or(0)}
                    }),
                ));
                    st.pending
                        .push_back(frame("message_stop", json!({"type": "message_stop"})));
                    drop(st.guard.take());
                    break;
                }
                Ok(GenerateEvent::TokenDelta { text })
                | Ok(GenerateEvent::ReasoningDelta { text }) => {
                    let kind = if is_reasoning {
                        BlockKind::Thinking
                    } else {
                        BlockKind::Text
                    };
                    if st.open_block != Some(kind) {
                        if st.open_block.take().is_some() {
                            st.pending.push_back(frame(
                                "content_block_stop",
                                json!({"type": "content_block_stop", "index": st.next_index - 1}),
                            ));
                        }
                        let start = match kind {
                            BlockKind::Thinking => json!({"type": "thinking", "thinking": ""}),
                            BlockKind::Text => json!({"type": "text", "text": ""}),
                            BlockKind::ToolUse => unreachable!(),
                        };
                        st.pending.push_back(frame(
                        "content_block_start",
                        json!({"type": "content_block_start", "index": st.next_index, "content_block": start}),
                    ));
                        st.open_block = Some(kind);
                        st.next_index += 1;
                    }
                    let delta = match kind {
                        BlockKind::Thinking => json!({"type": "thinking_delta", "thinking": text}),
                        _ => json!({"type": "text_delta", "text": text}),
                    };
                    st.pending.push_back(frame(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": st.next_index - 1, "delta": delta}),
                ));
                }
                Ok(GenerateEvent::ToolCallDelta(d)) => {
                    if st.open_block != Some(BlockKind::ToolUse) || d.id.is_some() {
                        if st.open_block.take().is_some() {
                            st.pending.push_back(frame(
                                "content_block_stop",
                                json!({"type": "content_block_stop", "index": st.next_index - 1}),
                            ));
                        }
                        st.pending.push_back(frame(
                            "content_block_start",
                            json!({"type": "content_block_start", "index": st.next_index,
                               "content_block": {"type": "tool_use",
                                                 "id": d.id.unwrap_or_default(),
                                                 "name": d.name.unwrap_or_default(),
                                                 "input": {}}}),
                        ));
                        st.open_block = Some(BlockKind::ToolUse);
                        st.next_index += 1;
                        if !d.arguments_delta.is_empty() {
                            st.pending.push_back(frame(
                            "content_block_delta",
                            json!({"type": "content_block_delta", "index": st.next_index - 1,
                                   "delta": {"type": "input_json_delta", "partial_json": d.arguments_delta}}),
                        ));
                        }
                    } else if !d.arguments_delta.is_empty() {
                        st.pending.push_back(frame(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": st.next_index - 1,
                               "delta": {"type": "input_json_delta", "partial_json": d.arguments_delta}}),
                    ));
                    }
                }
                Err(e) => {
                    st.pending.push_back(frame("error", json!({"error": e})));
                }
            }
            break;
        }
        st.pending.pop_front().map(|ev| (ev, st))
    });
    Sse::new(s.map(Ok::<_, std::convert::Infallible>))
        .keep_alive(KeepAlive::default())
        .into_response()
}
