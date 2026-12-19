mod bench_tools;
mod cache;
mod eval_mode;
mod evaluator;
mod logger;
mod sandbox;
mod scaffold;
mod state;
mod tools;

use clap::Parser;
use eval_mode::{ContinueContextMode, EvalMode};
use serde::{Deserialize, Serialize};
use std::net::ToSocketAddrs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use logger::{AgentLogger, LlmUsageLog, RequestPrefixLog};
use scaffold::{
    tool_names, validate_dsh_fixtures, ScaffoldMode, ScaffoldPhase, DSH_ADAPTER_POLICY,
    DSH_FIXTURE_SYSTEM_SHA256, DSH_FIXTURE_TOOLS_SHA256, DSH_HARNESS_COMMIT,
};
use state::AgentState;
use tools::{dispatch_tool_call, BenchmarkResult, ToolCall, ToolResult};

/// Vector DB Agent - Tool Call Agent for LLM evaluation
#[derive(Parser, Debug)]
#[command(name = "vector-db-agent")]
struct Args {
    /// LLM API endpoint URL (OpenAI compatible)
    #[arg(long, required_unless_present = "validate_perf")]
    api_url: Option<String>,

    /// API key for authentication
    #[arg(long, required_unless_present = "validate_perf")]
    api_key: Option<String>,

    /// User-Agent header for API requests
    #[arg(long, env = "USER_AGENT")]
    user_agent: Option<String>,

    /// Model name to use
    #[arg(long, required_unless_present = "validate_perf")]
    model: Option<String>,

    /// Human-readable model name used in logs/leaderboard rebuilds.
    /// Falls back to --model when not provided.
    #[arg(long)]
    model_name: Option<String>,

    /// Path to system prompt file
    #[arg(long, required_unless_present = "validate_perf")]
    system_prompt: Option<String>,

    /// Working directory (skeleton project path)
    #[arg(long)]
    work_dir: String,

    /// Enable model thinking/reasoning mode.
    /// Values: "false" (default), "true"/"openai", "kimi", "gemini",
    /// "reasoning"/"openai-reasoning", "doubao", "deepseek"
    #[arg(long, default_value = "false")]
    thinking_mode: String,

    /// Reasoning effort level for models that support configurable reasoning depth.
    /// Common values include: "minimal", "low", "medium", "high", "xhigh", "max".
    /// Only used by thinking modes that send an effort-style reasoning field.
    #[arg(long, default_value = "medium")]
    reasoning_effort: String,

    /// Minimum interval (milliseconds) between LLM API calls to avoid rate limiting.
    /// 0 means no delay (default: 0).
    #[arg(long, default_value = "0")]
    api_interval_ms: u64,

    /// Request SSE streaming (`stream: true`) from the LLM API.
    /// Accepts true/false/1/0 via `--stream` or the `STREAM` environment variable.
    /// Default: false (one-shot JSON response).
    #[arg(
        long,
        env = "STREAM",
        default_value_t = false,
        value_parser = parse_bool_flag,
        action = clap::ArgAction::Set
    )]
    stream: bool,

    /// Total timeout in seconds for each LLM HTTP request, including the response body.
    /// Env: `API_TIMEOUT_SECS`. Default: 600. Connect timeout stays at 15s.
    #[arg(long, env = "API_TIMEOUT_SECS", default_value_t = 600)]
    api_timeout_secs: u64,

    /// Path to data directory containing base_vectors, query_vectors, ground_truth
    #[arg(long)]
    data_dir: Option<String>,

    /// Path to benchmark binary
    #[arg(long)]
    benchmark_bin: Option<String>,

    /// Validate perf profiling: build, start server, run perf record, report results, then exit.
    /// Does not require LLM API credentials.
    #[arg(long, default_value_t = false)]
    validate_perf: bool,

    /// Pin the server process to specific CPU cores via taskset.
    /// Accepts taskset -c format: "0-3", "4-7", "0,2,4,6", etc.
    /// Prevents the model's code from consuming all CPUs on the machine.
    /// Default: "0-3" (4 cores). Set to empty string "" to disable.
    #[arg(long, default_value = "0-3")]
    cpu_cores: String,

    /// Maximum number of tool calls allowed per session.
    /// Default: 50. The model auto-finishes when this limit is reached.
    #[arg(long, default_value = "50")]
    max_tool_calls: u32,

    /// Enable debug output (e.g. dump full LLM request body to stderr).
    #[arg(long, default_value_t = false)]
    debug: bool,

    /// Resume from a previously saved session context.
    /// If a session_context.json exists in work_dir and the session has not
    /// reached max_tool_calls, the agent will restore messages and state
    /// from that file and continue where it left off.
    #[arg(long, default_value_t = false)]
    resume: bool,

    /// Model-independent validation scenario applied as a user instruction.
    #[arg(long, default_value = "default")]
    eval_mode: EvalMode,

    /// API-visible scaffold used for the initial request.
    #[arg(long, default_value = "current")]
    scaffold_mode: ScaffoldMode,

    /// Read a completed parent session context and start a new validation phase.
    #[arg(long)]
    continue_context: Option<String>,

    /// How much parent conversation history to inherit: fresh or full.
    #[arg(long, default_value = "fresh")]
    continue_context_mode: ContinueContextMode,

    /// Parent work directory recorded as provenance for continuation runs.
    #[arg(long, default_value = "")]
    parent_work_dir: String,

    /// Parent source selection recorded as provenance: best or current.
    #[arg(long, default_value = "")]
    continuation_source: String,

    /// Optional validation batch identifier.
    #[arg(long, default_value = "")]
    batch_id: String,

    /// Optional run identifier within a validation batch.
    #[arg(long, default_value = "")]
    run_id: String,

    /// Stable OpenRouter sticky-routing key for this eval run.
    /// Defaults to the work_dir folder name. Resume reuses the persisted value.
    #[arg(long, env = "SESSION_ID")]
    session_id: Option<String>,

    /// Send top-level `session_id` on Chat Completions requests.
    /// Accepts true/false/1/0 via `--enable-session-id` or `ENABLE_SESSION_ID`.
    /// Default: true. Set false for gateways that reject the field.
    #[arg(
        long,
        env = "ENABLE_SESSION_ID",
        default_value_t = true,
        value_parser = parse_bool_flag,
        action = clap::ArgAction::Set
    )]
    enable_session_id: bool,
}

// ─── OpenAI API types ────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallMessage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    /// Reasoning/thinking content — must be echoed back for Kimi thinking mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ToolCallMessage {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FunctionCall {
    name: String,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    tools: Vec<serde_json::Value>,
    tool_choice: String,
    /// Omitted when false so non-streaming requests stay byte-compatible.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
    #[serde(flatten)]
    extra_body: std::collections::BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<cache::TokenUsage>,
}

#[derive(Debug)]
struct LlmOutput {
    message: ChatResponseMessage,
    usage: Option<cache::TokenUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatResponseMessage,
}

#[derive(Debug, Deserialize)]
struct ChatResponseMessage {
    #[allow(dead_code)]
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallMessage>>,
    /// Reasoning/thinking content (OpenAI/Kimi: reasoning_content)
    #[serde(default)]
    reasoning_content: Option<String>,
    /// Reasoning/thinking content (Gemini via OpenRouter: reasoning)
    #[serde(default)]
    reasoning: Option<String>,
}

// ─── LLM API client ─────────────────────────────────────────────────────────

/// Maximum number of retries for LLM API calls.
const MAX_RETRIES: u32 = 5;

/// Normalize thinking mode aliases into a stable matching key.
fn normalize_thinking_mode(thinking_mode: &str) -> String {
    thinking_mode.trim().to_ascii_lowercase().replace('_', "-")
}

/// Build extra body fields based on thinking mode setting.
fn build_thinking_extra(
    thinking_mode: &str,
    reasoning_effort: &str,
) -> std::collections::BTreeMap<String, serde_json::Value> {
    let mut extra = std::collections::BTreeMap::new();
    match normalize_thinking_mode(thinking_mode).as_str() {
        "false" | "off" | "none" => {}
        "true" | "openai" => {
            extra.insert(
                "thinking".to_string(),
                serde_json::json!({"type": "enabled"}),
            );
        }
        "thinking" | "openai-thinking" => {
            extra.insert(
                "thinking".to_string(),
                serde_json::json!({"type": "enabled"}),
            );
        }
        "kimi" => {
            extra.insert("enable_thinking".to_string(), serde_json::json!(true));
        }
        "gemini" => {
            extra.insert(
                "reasoning".to_string(),
                serde_json::json!({"enabled": true}),
            );
        }
        "reasoning" | "openai-reasoning" | "reasoning-effort" | "openrouter-openai" => {
            extra.insert(
                "reasoning".to_string(),
                serde_json::json!({"effort": reasoning_effort}),
            );
        }
        "doubao" => {
            extra.insert(
                "reasoning_effort".to_string(),
                serde_json::json!(reasoning_effort),
            );
        }
        "deepseek" => {
            // DeepSeek requires both thinking toggle and reasoning_effort
            extra.insert(
                "thinking".to_string(),
                serde_json::json!({"type": "enabled"}),
            );
            extra.insert(
                "reasoning_effort".to_string(),
                serde_json::json!(reasoning_effort),
            );
        }
        _ => {} // "false" or anything else — no extra fields
    }
    extra
}

fn build_request_extra(
    thinking_mode: &str,
    reasoning_effort: &str,
    session_id: &str,
    session_id_enabled: bool,
    cache_control_enabled: bool,
) -> std::collections::BTreeMap<String, serde_json::Value> {
    let mut extra = build_thinking_extra(thinking_mode, reasoning_effort);
    cache::apply_gateway_extra(
        &mut extra,
        session_id,
        session_id_enabled,
        cache_control_enabled,
    );
    extra
}

fn chat_completions_url(api_url: &str) -> String {
    let base = api_url.trim().trim_end_matches('/');
    if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    }
}

fn format_reqwest_error(err: &reqwest::Error) -> String {
    let mut msg = err.to_string();
    let mut current = std::error::Error::source(err);
    while let Some(source) = current {
        msg.push_str(" :: ");
        msg.push_str(&source.to_string());
        current = source.source();
    }
    if err.is_connect() {
        msg.push_str(" [connect]");
    }
    if err.is_timeout() {
        msg.push_str(" [timeout]");
    }
    if err.is_request() {
        msg.push_str(" [request]");
    }
    msg
}

fn retry_backoff_ms(attempt: u32, api_interval_ms: u64, connect_error: bool) -> u64 {
    if connect_error {
        // Connect/TLS EOF is usually IPv6 or handshake flake — retry quickly.
        500u64.saturating_mul(1u64 << attempt.min(4)).min(8_000)
    } else {
        (2u64.pow(attempt) * 1000).max(api_interval_ms)
    }
}

fn pin_ipv4_host(
    builder: reqwest::ClientBuilder,
    api_url: &str,
) -> reqwest::ClientBuilder {
    let Ok(parsed) = reqwest::Url::parse(api_url) else {
        return builder;
    };
    let Some(host) = parsed.host_str() else {
        return builder;
    };
    if host.parse::<std::net::IpAddr>().is_ok() {
        return builder;
    }
    let port = parsed.port_or_known_default().unwrap_or(443);
    match (host, port).to_socket_addrs() {
        Ok(addrs) => {
            if let Some(v4) = addrs.filter(|addr| addr.is_ipv4()).next() {
                eprintln!("[agent] Pinning {host} to IPv4 {v4}");
                return builder.resolve(host, v4);
            }
            eprintln!("[agent] No IPv4 address found for {host}");
        }
        Err(error) => {
            eprintln!("[agent] DNS lookup failed for {host}: {error}");
        }
    }
    builder
}

fn build_http_client(api_url: &str, timeout_secs: u64) -> reqwest::Client {
    let timeout = std::time::Duration::from_secs(timeout_secs);
    let connect_timeout = std::time::Duration::from_secs(15);
    let builder = reqwest::Client::builder()
        .use_rustls_tls()
        .connect_timeout(connect_timeout)
        .timeout(timeout)
        .tcp_nodelay(true)
        .tls_sni(true);
    let builder = pin_ipv4_host(builder, api_url);
    builder.build().unwrap_or_else(|error| {
        eprintln!("[agent] rustls/IPv4 client failed ({error}), falling back");
        reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

/// Parse `STREAM` / `--stream` values. Accepts true/false/1/0 (case-insensitive).
fn parse_bool_flag(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => Err(format!("expected true/false/1/0, got '{other}'")),
    }
}

/// Ask the gateway to include token usage on the final SSE chunk.
fn apply_stream_request_options(
    extra_body: &mut std::collections::BTreeMap<String, serde_json::Value>,
    stream: bool,
) {
    if stream {
        extra_body.insert(
            "stream_options".to_string(),
            serde_json::json!({"include_usage": true}),
        );
    }
}

#[derive(Default)]
struct StreamingToolCall {
    id: String,
    call_type: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct SseAccumulator {
    role: String,
    content: String,
    has_content: bool,
    reasoning_content: String,
    has_reasoning_content: bool,
    reasoning: String,
    has_reasoning: bool,
    tool_calls: Vec<StreamingToolCall>,
    usage: Option<cache::TokenUsage>,
}

fn append_stream_text(buf: &mut String, seen: &mut bool, value: Option<&serde_json::Value>) {
    if let Some(text) = value.and_then(|item| item.as_str()) {
        buf.push_str(text);
        *seen = true;
    }
}

fn merge_stream_tool_call(slots: &mut Vec<StreamingToolCall>, call: &serde_json::Value) {
    let index = call
        .get("index")
        .and_then(|value| value.as_u64())
        .unwrap_or(0) as usize;
    if slots.len() <= index {
        slots.resize_with(index + 1, StreamingToolCall::default);
    }
    let slot = &mut slots[index];
    if let Some(id) = call.get("id").and_then(|value| value.as_str()) {
        if !id.is_empty() && slot.id.is_empty() {
            slot.id = id.to_string();
        }
    }
    if let Some(call_type) = call.get("type").and_then(|value| value.as_str()) {
        if !call_type.is_empty() && slot.call_type.is_empty() {
            slot.call_type = call_type.to_string();
        }
    }
    if let Some(function) = call.get("function") {
        if let Some(name) = function.get("name").and_then(|value| value.as_str()) {
            if !name.is_empty() {
                slot.name.push_str(name);
            }
        }
        if let Some(arguments) = function.get("arguments").and_then(|value| value.as_str()) {
            slot.arguments.push_str(arguments);
        }
    }
}

fn apply_sse_chunk(acc: &mut SseAccumulator, value: &serde_json::Value) {
    if let Some(usage) = value.get("usage").filter(|usage| !usage.is_null()) {
        if let Ok(parsed) = serde_json::from_value::<cache::TokenUsage>(usage.clone()) {
            acc.usage = Some(parsed);
        }
    }
    let Some(choices) = value.get("choices").and_then(|choices| choices.as_array()) else {
        return;
    };
    for choice in choices {
        let delta = choice
            .get("delta")
            .or_else(|| choice.get("message"))
            .unwrap_or(&serde_json::Value::Null);
        if let Some(role) = delta.get("role").and_then(|role| role.as_str()) {
            if !role.is_empty() {
                acc.role = role.to_string();
            }
        }
        append_stream_text(&mut acc.content, &mut acc.has_content, delta.get("content"));
        append_stream_text(
            &mut acc.reasoning_content,
            &mut acc.has_reasoning_content,
            delta.get("reasoning_content"),
        );
        append_stream_text(
            &mut acc.reasoning,
            &mut acc.has_reasoning,
            delta.get("reasoning"),
        );
        if let Some(calls) = delta.get("tool_calls").and_then(|calls| calls.as_array()) {
            for call in calls {
                merge_stream_tool_call(&mut acc.tool_calls, call);
            }
        }
    }
}

/// Parse an OpenAI-compatible SSE body into one assistant message plus usage.
fn assemble_sse_chat_response(
    body: &str,
) -> Result<(ChatResponseMessage, Option<cache::TokenUsage>), String> {
    let mut acc = SseAccumulator::default();
    let mut saw_data = false;
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            break;
        }
        let value: serde_json::Value =
            serde_json::from_str(data).map_err(|error| format!("invalid SSE JSON: {error}"))?;
        saw_data = true;
        apply_sse_chunk(&mut acc, &value);
    }
    if !saw_data {
        return Err("SSE stream contained no data chunks".to_string());
    }

    let tool_calls: Vec<ToolCallMessage> = acc
        .tool_calls
        .into_iter()
        .filter(|call| !call.id.is_empty() || !call.name.is_empty() || !call.arguments.is_empty())
        .map(|call| ToolCallMessage {
            id: call.id,
            call_type: if call.call_type.is_empty() {
                "function".to_string()
            } else {
                call.call_type
            },
            function: FunctionCall {
                name: call.name,
                arguments: call.arguments,
            },
        })
        .collect();
    let has_message = acc.has_content
        || acc.has_reasoning_content
        || acc.has_reasoning
        || !tool_calls.is_empty();
    if !has_message {
        return Err("SSE stream produced an empty assistant message".to_string());
    }

    Ok((
        ChatResponseMessage {
            role: if acc.role.is_empty() {
                "assistant".to_string()
            } else {
                acc.role
            },
            content: acc.has_content.then_some(acc.content),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            reasoning_content: acc.has_reasoning_content.then_some(acc.reasoning_content),
            reasoning: acc.has_reasoning.then_some(acc.reasoning),
        },
        acc.usage,
    ))
}

async fn read_response_bytes(mut resp: reqwest::Response) -> Result<Vec<u8>, reqwest::Error> {
    let mut body = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Call the LLM API with retry logic and exponential backoff.
/// `api_interval_ms` is used as the minimum retry backoff for 429 errors.
#[allow(clippy::too_many_arguments)]
async fn call_llm(
    client: &reqwest::Client,
    api_url: &str,
    api_key: &str,
    user_agent: Option<&str>,
    model: &str,
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    mut extra_body: std::collections::BTreeMap<String, serde_json::Value>,
    api_interval_ms: u64,
    debug: bool,
    stream: bool,
) -> Result<LlmOutput, String> {
    let url = chat_completions_url(api_url);
    apply_stream_request_options(&mut extra_body, stream);
    let request_body = ChatRequest {
        model: model.to_string(),
        messages: messages.to_vec(),
        tools: tools.to_vec(),
        tool_choice: "auto".to_string(),
        stream,
        extra_body,
    };

    if debug {
        match serde_json::to_string_pretty(&request_body) {
            Ok(json_str) => {
                eprintln!("[agent][DEBUG] === LLM REQUEST BODY START ===");
                eprintln!("{}", json_str);
                eprintln!("[agent][DEBUG] === LLM REQUEST BODY END ===");
            }
            Err(e) => {
                eprintln!("[agent][DEBUG] Failed to serialize request body: {}", e);
            }
        }
    }

    for attempt in 0..MAX_RETRIES {
        let mut request = client
            .post(&url)
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json");

        if let Some(ua) = user_agent {
            request = request.header("User-Agent", ua);
        }

        let response = request.json(&request_body).send().await;

        match response {
            Ok(resp) => {
                let status = resp.status();
                if !status.is_success() {
                    let body = resp.text().await.unwrap_or_default();
                    eprintln!(
                        "[agent] LLM API error (status {}): {}",
                        status,
                        &body[..body.len().min(2000)]
                    );
                    if attempt < MAX_RETRIES - 1 {
                        let backoff_ms = retry_backoff_ms(attempt + 1, api_interval_ms, false);
                        eprintln!(
                            "[agent] Retry attempt {}/{} after {}ms",
                            attempt + 2,
                            MAX_RETRIES,
                            backoff_ms,
                        );
                        tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
                        continue;
                    }
                    return Err(format!("LLM API error (status {}): {}", status, body));
                }

                if stream {
                    match read_response_bytes(resp).await {
                        Ok(bytes) => {
                            let text = String::from_utf8_lossy(&bytes);
                            match assemble_sse_chat_response(&text) {
                                Ok((message, usage)) => {
                                    return Ok(LlmOutput { message, usage });
                                }
                                Err(e) => {
                                    eprintln!("[agent] Failed to parse SSE response: {}", e);
                                    if attempt < MAX_RETRIES - 1 {
                                        let backoff_ms =
                                            retry_backoff_ms(attempt + 1, api_interval_ms, false);
                                        eprintln!(
                                            "[agent] Retry attempt {}/{} after {}ms",
                                            attempt + 2,
                                            MAX_RETRIES,
                                            backoff_ms,
                                        );
                                        tokio::time::sleep(std::time::Duration::from_millis(
                                            backoff_ms,
                                        ))
                                        .await;
                                        continue;
                                    }
                                    return Err(format!("Failed to parse SSE response: {}", e));
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!(
                                "[agent] LLM API stream read failed ({url}): {}",
                                format_reqwest_error(&e)
                            );
                            if attempt < MAX_RETRIES - 1 {
                                let backoff_ms =
                                    retry_backoff_ms(attempt + 1, api_interval_ms, e.is_connect());
                                eprintln!(
                                    "[agent] Retry attempt {}/{} after {}ms",
                                    attempt + 2,
                                    MAX_RETRIES,
                                    backoff_ms,
                                );
                                tokio::time::sleep(std::time::Duration::from_millis(backoff_ms))
                                    .await;
                                continue;
                            }
                            return Err(format!(
                                "LLM API stream read failed after {} retries ({url}): {}",
                                MAX_RETRIES,
                                format_reqwest_error(&e)
                            ));
                        }
                    }
                }

                match resp.json::<ChatResponse>().await {
                    Ok(chat_resp) => {
                        if let Some(choice) = chat_resp.choices.into_iter().next() {
                            return Ok(LlmOutput {
                                message: choice.message,
                                usage: chat_resp.usage,
                            });
                        }
                        return Err("LLM API returned empty choices".to_string());
                    }
                    Err(e) => {
                        eprintln!("[agent] Failed to parse LLM response: {}", e);
                        if attempt < MAX_RETRIES - 1 {
                            let backoff_ms = retry_backoff_ms(attempt + 1, api_interval_ms, false);
                            eprintln!(
                                "[agent] Retry attempt {}/{} after {}ms",
                                attempt + 2,
                                MAX_RETRIES,
                                backoff_ms,
                            );
                            tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
                            continue;
                        }
                        return Err(format!("Failed to parse LLM response: {}", e));
                    }
                }
            }
            Err(e) => {
                eprintln!(
                    "[agent] LLM API request failed ({url}): {}",
                    format_reqwest_error(&e)
                );
                if attempt < MAX_RETRIES - 1 {
                    let backoff_ms =
                        retry_backoff_ms(attempt + 1, api_interval_ms, e.is_connect());
                    eprintln!(
                        "[agent] Retry attempt {}/{} after {}ms",
                        attempt + 2,
                        MAX_RETRIES,
                        backoff_ms,
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(backoff_ms)).await;
                    continue;
                }
                return Err(format!(
                    "LLM API request failed after {} retries ({url}): {}",
                    MAX_RETRIES,
                    format_reqwest_error(&e)
                ));
            }
        }
    }

    Err("LLM API call failed after all retries".to_string())
}

// ─── Tool call parsing ──────────────────────────────────────────────────────

/// Parse a ToolCall from the function name and JSON arguments string.
fn parse_tool_call(name: &str, arguments: &str) -> Result<ToolCall, String> {
    match name {
        "bash" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::Bash {
                command: v["command"]
                    .as_str()
                    .ok_or("Missing 'command' field")?
                    .to_string(),
            })
        }
        "str_replace_editor" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::StrReplaceEditor {
                command: v["command"]
                    .as_str()
                    .ok_or("Missing 'command' field")?
                    .to_string(),
                path: v["path"]
                    .as_str()
                    .ok_or("Missing 'path' field")?
                    .to_string(),
                file_text: v["file_text"].as_str().map(ToOwned::to_owned),
                insert_line: v["insert_line"].as_i64(),
                new_str: v["new_str"].as_str().map(ToOwned::to_owned),
                old_str: v["old_str"].as_str().map(ToOwned::to_owned),
                view_range: v["view_range"].as_array().map(|values| {
                    values
                        .iter()
                        .filter_map(serde_json::Value::as_i64)
                        .collect()
                }),
            })
        }
        "read_file" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::ReadFile {
                path: v["path"]
                    .as_str()
                    .ok_or("Missing 'path' field")?
                    .to_string(),
            })
        }
        "write_file" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::WriteFile {
                path: v["path"]
                    .as_str()
                    .ok_or("Missing 'path' field")?
                    .to_string(),
                content: v["content"]
                    .as_str()
                    .ok_or("Missing 'content' field")?
                    .to_string(),
            })
        }
        "list_files" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::ListFiles {
                path: v["path"]
                    .as_str()
                    .ok_or("Missing 'path' field")?
                    .to_string(),
            })
        }
        "run_benchmark" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::RunBenchmark {
                concurrency: v["concurrency"].as_u64().map(|n| n as usize),
                warmup: v["warmup"].as_u64().map(|n| n as usize),
                max_queries: v["max_queries"].as_u64().map(|n| n as usize),
            })
        }
        "run_profiling" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::RunProfiling {
                duration: v["duration"].as_u64(),
            })
        }
        "run_correctness_test" => Ok(ToolCall::RunCorrectnessTest),
        "build_project" => Ok(ToolCall::BuildProject),
        "get_status" => Ok(ToolCall::GetStatus),
        "finish" => {
            let v: serde_json::Value =
                serde_json::from_str(arguments).map_err(|e| format!("Invalid JSON: {}", e))?;
            Ok(ToolCall::Finish {
                summary: v["summary"]
                    .as_str()
                    .ok_or("Missing 'summary' field")?
                    .to_string(),
            })
        }
        _ => Err(format!("Unknown tool: {}", name)),
    }
}

// ─── Message builders ────────────────────────────────────────────────────────

/// Build a system message.
fn build_system_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: "system".to_string(),
        content: Some(content.to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }
}

/// Build an assistant message with tool calls (from LLM response).
fn build_assistant_tool_calls_message(
    tool_calls: Vec<ToolCallMessage>,
    reasoning_content: Option<String>,
) -> ChatMessage {
    ChatMessage {
        role: "assistant".to_string(),
        content: None,
        tool_calls: Some(tool_calls),
        tool_call_id: None,
        reasoning_content,
    }
}

/// Build an assistant message with text content (no tool calls).
fn build_assistant_content_message(
    content: &str,
    reasoning_content: Option<String>,
) -> ChatMessage {
    ChatMessage {
        role: "assistant".to_string(),
        content: Some(content.to_string()),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content,
    }
}

/// Build a tool result message.
fn build_tool_result_message(tool_call_id: &str, result: &ToolResult) -> ChatMessage {
    let content = serde_json::to_string(result).unwrap_or_else(|_| "{}".to_string());
    ChatMessage {
        role: "tool".to_string(),
        content: Some(content),
        tool_calls: None,
        tool_call_id: Some(tool_call_id.to_string()),
        reasoning_content: None,
    }
}

fn build_continuation_messages(
    eval_mode: EvalMode,
    context_mode: ContinueContextMode,
    system_prompt: &str,
    mut parent_messages: Vec<ChatMessage>,
    parent_summary: &str,
) -> Vec<ChatMessage> {
    let user_message = ChatMessage {
        role: "user".to_string(),
        content: Some(eval_mode.continuation_user_message(parent_summary)),
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    };
    match context_mode {
        ContinueContextMode::Full => {
            parent_messages.push(user_message);
            parent_messages
        }
        ContinueContextMode::Fresh => {
            vec![build_system_message(system_prompt), user_message]
        }
    }
}

fn request_prefix_log(check: &cache::PrefixCheck) -> RequestPrefixLog {
    RequestPrefixLog {
        messages_sha256: Some(check.snapshot.messages_sha256.clone()),
        tools_sha256: Some(check.snapshot.tools_sha256.clone()),
        extra_sha256: Some(check.snapshot.extra_sha256.clone()),
        prefix_match_prev: check.prefix_match_prev,
        tools_match_prev: check.tools_match_prev,
        extra_match_prev: check.extra_match_prev,
    }
}

fn usage_log_from_sample(sample: &cache::CacheSample) -> LlmUsageLog {
    LlmUsageLog {
        prompt_tokens: sample.prompt_tokens,
        completion_tokens: sample.completion_tokens,
        prompt_cache_hit_tokens: sample.prompt_cache_hit_tokens,
        prompt_cache_miss_tokens: sample.prompt_cache_miss_tokens,
        hit_rate: sample.hit_rate,
        gap_since_prev_s: sample.gap_since_prev_s,
        diagnosis: Some(sample.diagnosis.clone()),
    }
}

fn inspect_request_prefix(
    cache_stats: &cache::CacheStats,
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    extra_body: &std::collections::BTreeMap<String, serde_json::Value>,
) -> cache::PrefixCheck {
    let prev_len = cache_stats
        .last_prefix
        .as_ref()
        .map(|prev| prev.message_count)
        .unwrap_or(0);
    cache::check_prefix(
        cache_stats.last_prefix.as_ref(),
        messages.len(),
        cache::stable_json_sha256(&messages),
        cache::stable_json_sha256(&tools),
        cache::stable_json_sha256(extra_body),
        cache::messages_prefix_sha256(messages, prev_len),
    )
}

fn record_llm_round(
    cache_stats: &mut cache::CacheStats,
    logger: &mut AgentLogger,
    iteration: u32,
    has_tool_calls: bool,
    tool_call_count: usize,
    content: Option<&str>,
    thinking_content: Option<&str>,
    duration_ms: u64,
    usage: Option<&cache::TokenUsage>,
    gap_since_prev_s: Option<f64>,
    prefix: &cache::PrefixCheck,
) {
    let sample = cache::build_sample(iteration, usage, gap_since_prev_s, prefix);
    logger.log_llm_response(
        has_tool_calls,
        tool_call_count,
        content,
        thinking_content,
        duration_ms,
        &usage_log_from_sample(&sample),
    );
    cache_stats.record(sample, prefix.snapshot.clone());
}

fn promote_scaffold_after_response(
    phase: ScaffoldPhase,
    metadata: &mut RunMetadata,
    llm_request_index: u32,
) -> ScaffoldPhase {
    if phase == ScaffoldPhase::Bootstrap {
        metadata.scaffold_phase = ScaffoldPhase::Promoted.as_str().to_string();
        metadata.promoted_after_llm_request = Some(llm_request_index);
        ScaffoldPhase::Promoted
    } else {
        phase
    }
}

// ─── Eval log ────────────────────────────────────────────────────────────────

/// Save the evaluation log to a JSON file.
fn save_eval_log(
    work_dir: &Path,
    state: &AgentState,
    model: &str,
    model_name: &str,
    thinking_mode: &str,
    reasoning_effort: &str,
    metadata: &RunMetadata,
    cache_stats: &cache::CacheStats,
    session_id: &str,
    cache_control_enabled: bool,
) {
    let cache_summary = cache_stats.summarize();
    let cache_control = if cache_control_enabled {
        cache::cache_control_value()
    } else {
        serde_json::Value::Null
    };
    let log = serde_json::json!({
        "model": model,
        "model_name": model_name,
        "session_id": session_id,
        "cache_control_enabled": cache_control_enabled,
        "cache_control": cache_control,
        "thinking_mode": thinking_mode,
        "reasoning_effort": reasoning_effort,
        "eval_mode": metadata.eval_mode,
        "scaffold_mode": metadata.scaffold_mode,
        "scaffold_phase": metadata.scaffold_phase,
        "initial_tool_names": metadata.initial_tool_names,
        "initial_tool_count": metadata.initial_tool_names.len(),
        "promoted_tool_names": metadata.promoted_tool_names,
        "promoted_tool_count": metadata.promoted_tool_names.len(),
        "promoted_after_llm_request": metadata.promoted_after_llm_request,
        "llm_requests_made": metadata.llm_requests_made,
        "dsh_harness_commit": metadata.dsh_harness_commit,
        "dsh_fixture_system_sha256": metadata.dsh_fixture_system_sha256,
        "dsh_fixture_tools_sha256": metadata.dsh_fixture_tools_sha256,
        "scaffold_adapter_policy": metadata.scaffold_adapter_policy,
        "parent_work_dir": metadata.parent_work_dir,
        "continuation_source": metadata.continuation_source,
        "continuation_context": metadata.continuation_context,
        "batch_id": metadata.batch_id,
        "run_id": metadata.run_id,
        "inherited_best_benchmark": metadata.inherited_best_benchmark,
        "tool_calls_used": state.tool_calls_used,
        "tool_calls_total": state.tool_calls_total,
        "call_log": state.call_log,
        "last_benchmark": state.last_benchmark,
        "best_benchmark": state.best_benchmark,
        "cache_hit_tokens_total": cache_summary.cache_hit_tokens_total,
        "cache_miss_tokens_total": cache_summary.cache_miss_tokens_total,
        "cache_hit_rate": cache_summary.cache_hit_rate,
        "cache": cache_summary,
    });

    let log_path = work_dir.join("eval_log.json");
    match std::fs::write(
        &log_path,
        serde_json::to_string_pretty(&log).unwrap_or_default(),
    ) {
        Ok(()) => eprintln!("[agent] Eval log saved to {}", log_path.display()),
        Err(e) => eprintln!("[agent] Failed to save eval log: {}", e),
    }
}

// ─── Session context persistence ─────────────────────────────────────────────

const SESSION_CONTEXT_FILE: &str = "session_context.json";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RunMetadata {
    #[serde(default)]
    eval_mode: String,
    #[serde(default)]
    scaffold_mode: String,
    #[serde(default)]
    scaffold_phase: String,
    #[serde(default)]
    initial_tool_names: Vec<String>,
    #[serde(default)]
    promoted_tool_names: Vec<String>,
    #[serde(default)]
    promoted_after_llm_request: Option<u32>,
    #[serde(default)]
    llm_requests_made: u32,
    #[serde(default)]
    dsh_harness_commit: String,
    #[serde(default)]
    dsh_fixture_system_sha256: String,
    #[serde(default)]
    dsh_fixture_tools_sha256: String,
    #[serde(default)]
    scaffold_adapter_policy: String,
    #[serde(default)]
    parent_work_dir: String,
    #[serde(default)]
    continuation_source: String,
    #[serde(default)]
    continuation_context: String,
    #[serde(default)]
    batch_id: String,
    #[serde(default)]
    run_id: String,
    #[serde(default)]
    inherited_best_benchmark: Option<BenchmarkResult>,
}

/// Persisted session context for crash recovery / resume.
#[derive(Debug, Serialize, Deserialize)]
struct SessionContext {
    /// Metadata
    tool_calls_used: u32,
    tool_calls_total: u32,
    #[serde(default)]
    model_name: String,
    #[serde(default)]
    thinking_mode: String,
    #[serde(default)]
    reasoning_effort: String,
    #[serde(default)]
    metadata: RunMetadata,
    /// Conversation messages (the full LLM context window)
    messages: Vec<ChatMessage>,
    /// Best benchmark seen so far
    #[serde(default)]
    last_benchmark: Option<BenchmarkResult>,
    #[serde(default)]
    best_benchmark: Option<BenchmarkResult>,
    /// Per-call log entries (mirrors AgentState.call_log)
    #[serde(default)]
    call_log: Vec<state::ToolCallLog>,
    /// Prompt-cache samples accumulated so resume keeps a complete series.
    #[serde(default)]
    cache_stats: cache::CacheStats,
    /// Sticky routing key persisted so resume keeps the same OpenRouter session.
    #[serde(default)]
    session_id: String,
}

/// Save session context to `<work_dir>/session_context.json`.
fn save_session_context(
    work_dir: &Path,
    messages: &[ChatMessage],
    state: &AgentState,
    model_name: &str,
    thinking_mode: &str,
    reasoning_effort: &str,
    metadata: &RunMetadata,
    cache_stats: &cache::CacheStats,
    session_id: &str,
) {
    let ctx = SessionContext {
        tool_calls_used: state.tool_calls_used,
        tool_calls_total: state.tool_calls_total,
        model_name: model_name.to_string(),
        thinking_mode: thinking_mode.to_string(),
        reasoning_effort: reasoning_effort.to_string(),
        metadata: metadata.clone(),
        messages: messages.to_vec(),
        last_benchmark: state.last_benchmark.clone(),
        best_benchmark: state.best_benchmark.clone(),
        call_log: state.call_log.clone(),
        cache_stats: cache_stats.clone(),
        session_id: session_id.to_string(),
    };
    let path = work_dir.join(SESSION_CONTEXT_FILE);
    match serde_json::to_string(&ctx) {
        Ok(json) => {
            if let Err(e) = std::fs::write(&path, json) {
                eprintln!("[agent] Failed to save session context: {}", e);
            }
        }
        Err(e) => eprintln!("[agent] Failed to serialize session context: {}", e),
    }
}

/// Try to load a previously saved session context.
/// Returns `None` if the file doesn't exist or can't be parsed.
fn load_session_context(work_dir: &Path) -> Option<SessionContext> {
    let path = work_dir.join(SESSION_CONTEXT_FILE);
    load_session_context_file(&path)
}

fn load_session_context_file(path: &Path) -> Option<SessionContext> {
    if !path.exists() {
        return None;
    }
    match std::fs::read_to_string(path) {
        Ok(data) => match serde_json::from_str::<SessionContext>(&data) {
            Ok(ctx) => Some(ctx),
            Err(e) => {
                eprintln!("[agent] Failed to parse session context: {}", e);
                None
            }
        },
        Err(e) => {
            eprintln!("[agent] Failed to read session context: {}", e);
            None
        }
    }
}

// ─── Main ────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let work_dir = PathBuf::from(&args.work_dir);

    // Canonicalize work_dir to absolute path
    let work_dir = work_dir.canonicalize().unwrap_or_else(|e| {
        eprintln!(
            "[agent] ERROR: Cannot resolve work_dir '{}': {}",
            args.work_dir, e
        );
        std::process::exit(1);
    });

    // Resolve data_dir and benchmark_bin with defaults
    let data_dir = match &args.data_dir {
        Some(d) => PathBuf::from(d),
        None => work_dir.join("data"),
    };
    let benchmark_bin = match &args.benchmark_bin {
        Some(b) => PathBuf::from(b),
        None => work_dir.join("benchmark/target/release/vector-db-benchmark"),
    };

    // Validate paths exist
    if !data_dir.exists() {
        eprintln!(
            "[agent] ERROR: Data directory not found: {}. Use --data-dir to specify the correct path.",
            data_dir.display()
        );
        std::process::exit(1);
    }
    if !benchmark_bin.exists() {
        eprintln!(
            "[agent] ERROR: Benchmark binary not found: {}. Use --benchmark-bin to specify the correct path.",
            benchmark_bin.display()
        );
        std::process::exit(1);
    }

    // Canonicalize all paths to absolute
    let data_dir = data_dir.canonicalize().unwrap_or_else(|e| {
        eprintln!("[agent] ERROR: Cannot resolve data_dir: {}", e);
        std::process::exit(1);
    });
    let benchmark_bin = benchmark_bin.canonicalize().unwrap_or_else(|e| {
        eprintln!("[agent] ERROR: Cannot resolve benchmark_bin: {}", e);
        std::process::exit(1);
    });

    let bench_config = bench_tools::BenchConfig {
        benchmark_bin: benchmark_bin.clone(),
        data_dir: data_dir.clone(),
        cpu_cores: if args.cpu_cores.is_empty() {
            None
        } else {
            Some(args.cpu_cores.clone())
        },
    };

    // ── validate-perf mode: build, start server, run perf, report, exit ──
    if args.validate_perf {
        eprintln!("[validate-perf] Starting perf validation...");
        eprintln!("[validate-perf] Work dir: {}", work_dir.display());

        let result = bench_tools::run_profiling(&work_dir, &bench_config, Some(5)).await;
        match &result {
            ToolResult::RunProfiling {
                flamegraph_svg_path,
                top_functions,
                total_samples,
            } => {
                eprintln!("[validate-perf] ✓ perf profiling succeeded!");
                eprintln!("[validate-perf] Total samples: {}", total_samples);
                if !top_functions.is_empty() {
                    eprintln!("[validate-perf] Top functions:");
                    for f in top_functions.iter().take(5) {
                        eprintln!("  {:.2}%  {}", f.percentage, f.function);
                    }
                } else {
                    eprintln!("[validate-perf] (no function samples captured — profiling duration may be too short)");
                }
                if !flamegraph_svg_path.is_empty() {
                    eprintln!("[validate-perf] Flamegraph: {}", flamegraph_svg_path);
                } else {
                    eprintln!("[validate-perf] Flamegraph: skipped (stackcollapse-perf.pl / flamegraph.pl not found)");
                }
                eprintln!("[validate-perf] Validation PASSED.");
            }
            ToolResult::Error { message } => {
                eprintln!("[validate-perf] ✗ perf profiling FAILED: {}", message);
                eprintln!("[validate-perf] Validation FAILED.");
                std::process::exit(1);
            }
            _ => {
                eprintln!("[validate-perf] Unexpected result type: {:?}", result);
                std::process::exit(1);
            }
        }
        return;
    }

    // ── Normal agent mode — unwrap required args (clap guarantees presence) ──
    let api_url = args.api_url.unwrap();
    let api_key = args.api_key.unwrap();
    let user_agent = args.user_agent.as_deref();
    let model = args.model.unwrap();
    let display_model_name = args.model_name.clone().unwrap_or_else(|| model.clone());
    let system_prompt_path = args.system_prompt.unwrap();

    // Load system prompt
    let system_prompt = match std::fs::read_to_string(&system_prompt_path) {
        Ok(content) => content,
        Err(e) => {
            eprintln!(
                "[agent] Failed to read system prompt '{}': {}",
                system_prompt_path, e
            );
            std::process::exit(1);
        }
    };
    if args.scaffold_mode == ScaffoldMode::DshAligned {
        if let Err(error) = validate_dsh_fixtures() {
            eprintln!("[agent] ERROR: {error}");
            std::process::exit(1);
        }
    }
    if args.scaffold_mode == ScaffoldMode::DshAligned && args.continue_context.is_some() {
        eprintln!(
            "[agent] ERROR: dsh-aligned is supported for fresh runs and interrupted-session resume, not continuation runs"
        );
        std::process::exit(1);
    }

    let resumed_session_id = if args.resume {
        load_session_context(&work_dir).and_then(|ctx| {
            if ctx.session_id.is_empty() {
                None
            } else {
                Some(ctx.session_id)
            }
        })
    } else {
        None
    };
    let session_id = cache::resolve_session_id(
        args.session_id.as_deref(),
        &work_dir,
        resumed_session_id.as_deref(),
    );
    let cache_control_enabled = cache::is_anthropic_model(&model);

    eprintln!("[agent] Starting agent loop");
    eprintln!("[agent] Model ID: {}", model);
    eprintln!("[agent] Display model name: {}", display_model_name);
    eprintln!("[agent] Work dir: {}", work_dir.display());
    eprintln!("[agent] Thinking mode: {}", args.thinking_mode);
    eprintln!("[agent] Reasoning effort: {}", args.reasoning_effort);
    eprintln!("[agent] Stream: {}", args.stream);
    eprintln!("[agent] API timeout: {}s", args.api_timeout_secs);
    eprintln!("[agent] Eval mode: {}", args.eval_mode);
    eprintln!("[agent] Scaffold mode: {}", args.scaffold_mode);
    if args.enable_session_id {
        eprintln!("[agent] session_id={} (sent)", session_id);
    } else {
        eprintln!("[agent] session_id={} (not sent)", session_id);
    }
    if cache_control_enabled {
        eprintln!(
            "[agent] cache_control enabled (Anthropic model detected in model id: {})",
            model
        );
    } else {
        eprintln!("[agent] cache_control disabled");
    }

    if args.resume && args.continue_context.is_some() {
        eprintln!("[agent] ERROR: --resume and --continue-context are mutually exclusive");
        std::process::exit(1);
    }

    let initial_phase = args.scaffold_mode.initial_phase();
    let initial_definitions = args
        .scaffold_mode
        .tool_definitions(initial_phase)
        .unwrap_or_else(|error| {
            eprintln!("[agent] ERROR: {error}");
            std::process::exit(1);
        });
    let promoted_definitions = args
        .scaffold_mode
        .tool_definitions(ScaffoldPhase::Promoted)
        .unwrap_or_else(|error| {
            eprintln!("[agent] ERROR: {error}");
            std::process::exit(1);
        });
    let mut metadata = RunMetadata {
        eval_mode: args.eval_mode.as_str().to_string(),
        scaffold_mode: args.scaffold_mode.as_str().to_string(),
        scaffold_phase: initial_phase.as_str().to_string(),
        initial_tool_names: tool_names(&initial_definitions),
        promoted_tool_names: tool_names(&promoted_definitions),
        promoted_after_llm_request: None,
        llm_requests_made: 0,
        dsh_harness_commit: if args.scaffold_mode == ScaffoldMode::DshAligned {
            DSH_HARNESS_COMMIT.to_string()
        } else {
            String::new()
        },
        dsh_fixture_system_sha256: if args.scaffold_mode == ScaffoldMode::DshAligned {
            DSH_FIXTURE_SYSTEM_SHA256.to_string()
        } else {
            String::new()
        },
        dsh_fixture_tools_sha256: if args.scaffold_mode == ScaffoldMode::DshAligned {
            DSH_FIXTURE_TOOLS_SHA256.to_string()
        } else {
            String::new()
        },
        scaffold_adapter_policy: if args.scaffold_mode == ScaffoldMode::DshAligned {
            DSH_ADAPTER_POLICY.to_string()
        } else {
            String::new()
        },
        parent_work_dir: args.parent_work_dir.clone(),
        continuation_source: args.continuation_source.clone(),
        continuation_context: if args.continue_context.is_some() {
            args.continue_context_mode.as_str().to_string()
        } else {
            String::new()
        },
        batch_id: args.batch_id.clone(),
        run_id: args.run_id.clone(),
        inherited_best_benchmark: None,
    };

    // Initialize real-time logger
    let mut logger = match AgentLogger::new(&work_dir) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[agent] Failed to initialize logger: {}", e);
            std::process::exit(1);
        }
    };
    eprintln!("[agent] Real-time log: {}", logger.path().display());
    logger.log_session_start(
        &display_model_name,
        &args.work_dir,
        &args.thinking_mode,
        &args.reasoning_effort,
        args.eval_mode.as_str(),
        args.scaffold_mode.as_str(),
        &args.parent_work_dir,
        &args.batch_id,
        &args.run_id,
        &session_id,
        cache_control_enabled,
    );

    let client = build_http_client(&api_url, args.api_timeout_secs);
    eprintln!("[agent] LLM endpoint: {}", chat_completions_url(&api_url));
    let mut state = AgentState::new(Some(args.max_tool_calls));
    let mut cache_stats = cache::CacheStats::default();

    // ── Resume an interrupted session or continue from a completed parent ──
    let (mut messages, initialized) = if args.resume {
        match load_session_context(&work_dir) {
            Some(ctx) if ctx.tool_calls_used < ctx.tool_calls_total => {
                eprintln!(
                    "[agent] Resuming session: {}/{} tool calls used",
                    ctx.tool_calls_used, ctx.tool_calls_total
                );
                state.tool_calls_used = ctx.tool_calls_used;
                state.tool_calls_total = ctx.tool_calls_total;
                state.last_benchmark = ctx.last_benchmark;
                state.best_benchmark = ctx.best_benchmark;
                state.call_log = ctx.call_log;
                cache_stats = ctx.cache_stats;
                metadata = ctx.metadata;
                if metadata.eval_mode.is_empty() {
                    metadata.eval_mode = args.eval_mode.as_str().to_string();
                }
                if metadata.scaffold_mode.is_empty() {
                    metadata.scaffold_mode = args.scaffold_mode.as_str().to_string();
                    metadata.scaffold_phase = ScaffoldPhase::Promoted.as_str().to_string();
                }
                (ctx.messages, true)
            }
            Some(ctx) => {
                eprintln!(
                    "[agent] Session context found but already completed ({}/{} tool calls). Starting fresh.",
                    ctx.tool_calls_used, ctx.tool_calls_total
                );
                (vec![], false)
            }
            None => {
                eprintln!("[agent] No session context found. Starting fresh.");
                (vec![], false)
            }
        }
    } else if let Some(context_path) = &args.continue_context {
        let context_path = PathBuf::from(context_path);
        let parent = load_session_context_file(&context_path).unwrap_or_else(|| {
            eprintln!(
                "[agent] ERROR: Cannot load continuation context: {}",
                context_path.display()
            );
            std::process::exit(1);
        });
        let inherited_best = parent
            .best_benchmark
            .clone()
            .or_else(|| parent.last_benchmark.clone());
        state.best_benchmark = inherited_best.clone();
        metadata.inherited_best_benchmark = inherited_best.clone();
        let summary = inherited_best
            .as_ref()
            .map(|benchmark| {
                format!(
                    "Best valid full/recorded benchmark: QPS {:.2}, recall {:.4}. \
                     The source code was inherited from '{}'.",
                    benchmark.qps,
                    benchmark.recall,
                    args.parent_work_dir
                )
            })
            .unwrap_or_else(|| {
                format!(
                    "No valid parent benchmark was recorded. The source code was inherited from '{}'.",
                    args.parent_work_dir
                )
            });
        let continued_messages = build_continuation_messages(
            args.eval_mode,
            args.continue_context_mode,
            &system_prompt,
            parent.messages,
            &summary,
        );
        eprintln!(
            "[agent] Continuing from parent context with a fresh {}/{} budget",
            state.tool_calls_used, state.tool_calls_total
        );
        (continued_messages, true)
    } else {
        (vec![], false)
    };

    let scaffold_mode = metadata
        .scaffold_mode
        .parse::<ScaffoldMode>()
        .unwrap_or_else(|error| {
            eprintln!("[agent] ERROR: invalid persisted scaffold mode: {error}");
            std::process::exit(1);
        });
    let mut scaffold_phase = metadata
        .scaffold_phase
        .parse::<ScaffoldPhase>()
        .unwrap_or_else(|error| {
            eprintln!("[agent] ERROR: invalid persisted scaffold phase: {error}");
            std::process::exit(1);
        });
    if initialized && scaffold_mode != args.scaffold_mode {
        eprintln!(
            "[agent] Resume uses persisted scaffold '{}' instead of requested '{}'",
            scaffold_mode, args.scaffold_mode
        );
    }
    if metadata.initial_tool_names.is_empty() {
        metadata.initial_tool_names = tool_names(
            &scaffold_mode
                .tool_definitions(scaffold_mode.initial_phase())
                .unwrap_or_default(),
        );
    }
    if metadata.promoted_tool_names.is_empty() {
        metadata.promoted_tool_names = tool_names(
            &scaffold_mode
                .tool_definitions(ScaffoldPhase::Promoted)
                .unwrap_or_default(),
        );
    }

    if !initialized {
        let initial_system = scaffold_mode.initial_system_prompt(&system_prompt);
        let initial_user = scaffold_mode
            .initial_user_message(&system_prompt, &args.eval_mode.initial_user_message());
        messages = vec![
            build_system_message(initial_system),
            ChatMessage {
                role: "user".to_string(),
                content: Some(initial_user),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];
    }
    let mut finished = false;
    let api_interval = std::time::Duration::from_millis(args.api_interval_ms);
    let mut last_llm_call: Option<Instant> = None;
    let mut llm_request_index: u32 = metadata.llm_requests_made;

    if args.api_interval_ms > 0 {
        eprintln!("[agent] API interval: {}ms", args.api_interval_ms);
    }

    loop {
        // Check tool call limit
        if state.is_limit_reached() {
            eprintln!(
                "[agent] Tool call limit reached ({}/{}). Auto-triggering finish.",
                state.tool_calls_used, state.tool_calls_total
            );
            let finish_call = ToolCall::Finish {
                summary: "Tool call limit reached - auto finish".to_string(),
            };
            let result =
                dispatch_tool_call(&finish_call, &work_dir, &bench_config, &mut state).await;
            eprintln!("[agent] Final result: {:?}", result);
            logger.log_session_end(
                state.tool_calls_used,
                state.tool_calls_total,
                state.get_status().elapsed_time_secs,
                "tool_call_limit",
                &session_id,
                cache_control_enabled,
            );
            break;
        }

        let request_phase = scaffold_phase;
        let request_tool_defs = scaffold_mode
            .tool_definitions(request_phase)
            .unwrap_or_else(|error| {
                eprintln!("[agent] ERROR: {error}");
                std::process::exit(1);
            });
        let request_tool_names = tool_names(&request_tool_defs);
        let context_policy = scaffold_mode.context_policy(request_phase);
        llm_request_index += 1;
        metadata.llm_requests_made = llm_request_index;

        let extra_body = build_request_extra(
            &args.thinking_mode,
            &args.reasoning_effort,
            &session_id,
            args.enable_session_id,
            cache_control_enabled,
        );
        let prefix_check =
            inspect_request_prefix(&cache_stats, &messages, &request_tool_defs, &extra_body);
        logger.log_llm_request(
            messages.len(),
            request_phase.as_str(),
            &request_tool_names,
            context_policy,
            &request_prefix_log(&prefix_check),
        );

        // Rate limit: wait if needed to respect api_interval_ms
        if let Some(last) = last_llm_call {
            let elapsed = last.elapsed();
            if elapsed < api_interval {
                let wait = api_interval - elapsed;
                eprintln!(
                    "[agent] Rate limit: waiting {}ms before next API call",
                    wait.as_millis()
                );
                tokio::time::sleep(wait).await;
            }
        }

        let gap_since_prev_s = last_llm_call.map(|last| last.elapsed().as_secs_f64());

        // Call LLM
        let llm_start = Instant::now();
        let llm_result = call_llm(
            &client,
            &api_url,
            &api_key,
            user_agent,
            &model,
            &messages,
            &request_tool_defs,
            extra_body.clone(),
            args.api_interval_ms,
            args.debug,
            args.stream,
        )
        .await;
        let llm_duration_ms = llm_start.elapsed().as_millis() as u64;
        // Record when the LLM response came back, so the interval is measured
        // from "response received" to "next request sent".
        last_llm_call = Some(Instant::now());

        let LlmOutput {
            message: response_msg,
            usage,
        } = match llm_result {
            Ok(output) => output,
            Err(e) => {
                eprintln!("[agent] LLM API error: {}. Ending session.", e);
                logger.log_error(&format!("LLM API error: {}", e));
                save_session_context(
                    &work_dir,
                    &messages,
                    &state,
                    &display_model_name,
                    &args.thinking_mode,
                    &args.reasoning_effort,
                    &metadata,
                    &cache_stats,
                    &session_id,
                );
                logger.log_session_end(
                    state.tool_calls_used,
                    state.tool_calls_total,
                    state.get_status().elapsed_time_secs,
                    "llm_error",
                    &session_id,
                    cache_control_enabled,
                );
                break;
            }
        };

        if scaffold_phase == ScaffoldPhase::Bootstrap {
            scaffold_phase =
                promote_scaffold_after_response(scaffold_phase, &mut metadata, llm_request_index);
            eprintln!(
                "[agent] Scaffold promoted after LLM request {}",
                llm_request_index
            );
        }

        // Process response
        // Merge reasoning fields: OpenAI/Kimi use "reasoning_content", Gemini uses "reasoning"
        let reasoning_content = response_msg
            .reasoning_content
            .clone()
            .or_else(|| response_msg.reasoning.clone());
        if let Some(tool_calls) = response_msg.tool_calls {
            if tool_calls.is_empty() {
                // No tool calls in response, treat as content-only
                record_llm_round(
                    &mut cache_stats,
                    &mut logger,
                    llm_request_index,
                    false,
                    0,
                    response_msg.content.as_deref(),
                    reasoning_content.as_deref(),
                    llm_duration_ms,
                    usage.as_ref(),
                    gap_since_prev_s,
                    &prefix_check,
                );
                if let Some(content) = &response_msg.content {
                    eprintln!(
                        "[agent] Assistant (no tools): {}",
                        &content[..content.len().min(200)]
                    );
                    messages.push(build_assistant_content_message(content, reasoning_content));
                    save_session_context(
                        &work_dir,
                        &messages,
                        &state,
                        &display_model_name,
                        &args.thinking_mode,
                        &args.reasoning_effort,
                        &metadata,
                        &cache_stats,
                        &session_id,
                    );
                } else {
                    eprintln!("[agent] Empty response from LLM, ending session.");
                    logger.log_session_end(
                        state.tool_calls_used,
                        state.tool_calls_total,
                        state.get_status().elapsed_time_secs,
                        "empty_response",
                        &session_id,
                        cache_control_enabled,
                    );
                    break;
                }
                continue;
            }

            record_llm_round(
                &mut cache_stats,
                &mut logger,
                llm_request_index,
                true,
                tool_calls.len(),
                response_msg.content.as_deref(),
                reasoning_content.as_deref(),
                llm_duration_ms,
                usage.as_ref(),
                gap_since_prev_s,
                &prefix_check,
            );

            // Append assistant message with tool calls
            messages.push(build_assistant_tool_calls_message(
                tool_calls.clone(),
                reasoning_content,
            ));

            for tc in &tool_calls {
                let tool_name = &tc.function.name;
                let tool_args = &tc.function.arguments;
                let tool_call_id = &tc.id;

                eprintln!(
                    "[agent] Tool call [{}/{}]: {} (id: {})",
                    state.tool_calls_used + 1,
                    state.tool_calls_total,
                    tool_name,
                    tool_call_id
                );

                // Log tool call before execution
                logger.log_tool_call(
                    state.tool_calls_used + 1,
                    tool_name,
                    tool_args,
                    tool_call_id,
                );

                // Parse the tool call
                let parsed = if request_tool_names.iter().any(|name| name == tool_name) {
                    parse_tool_call(tool_name, tool_args)
                } else {
                    Err(format!(
                        "Tool '{}' was not published in scaffold phase '{}'",
                        tool_name,
                        request_phase.as_str()
                    ))
                };
                let start = Instant::now();

                let (result, call_for_log) = match parsed {
                    Ok(call) => {
                        let result =
                            dispatch_tool_call(&call, &work_dir, &bench_config, &mut state).await;
                        (result, call)
                    }
                    Err(e) => {
                        eprintln!("[agent] Parse error for tool '{}': {}", tool_name, e);
                        logger.log_error(&format!("Parse error for tool '{}': {}", tool_name, e));
                        let result = ToolResult::Error {
                            message: format!("Failed to parse tool call: {}", e),
                        };
                        (
                            result,
                            ToolCall::GetStatus, // placeholder for logging
                        )
                    }
                };

                let duration_ms = start.elapsed().as_millis() as u64;

                // Record in state
                let input_json = serde_json::to_value(&call_for_log).unwrap_or_default();
                let output_json = serde_json::to_value(&result).unwrap_or_default();
                state.record_call(
                    tool_name.clone(),
                    input_json,
                    output_json.clone(),
                    duration_ms,
                );

                // Log tool result after execution
                logger.log_tool_result(
                    state.tool_calls_used,
                    tool_name,
                    tool_call_id,
                    &output_json,
                    duration_ms,
                );

                // Append tool result message
                messages.push(build_tool_result_message(tool_call_id, &result));

                // Persist session context after each tool call for crash recovery
                save_session_context(
                    &work_dir,
                    &messages,
                    &state,
                    &display_model_name,
                    &args.thinking_mode,
                    &args.reasoning_effort,
                    &metadata,
                    &cache_stats,
                    &session_id,
                );

                // Check if this was a finish call
                if tool_name == "finish" {
                    eprintln!("[agent] Finish tool called. Ending session.");
                    logger.log_session_end(
                        state.tool_calls_used,
                        state.tool_calls_total,
                        state.get_status().elapsed_time_secs,
                        "finish_called",
                        &session_id,
                        cache_control_enabled,
                    );
                    finished = true;
                    break;
                }

                // Check limit after each tool call
                if state.is_limit_reached() {
                    eprintln!(
                        "[agent] Tool call limit reached after executing '{}'. Auto-triggering finish.",
                        tool_name
                    );
                    let finish_call = ToolCall::Finish {
                        summary: "Tool call limit reached - auto finish".to_string(),
                    };
                    let finish_result =
                        dispatch_tool_call(&finish_call, &work_dir, &bench_config, &mut state)
                            .await;
                    eprintln!("[agent] Final result: {:?}", finish_result);
                    logger.log_session_end(
                        state.tool_calls_used,
                        state.tool_calls_total,
                        state.get_status().elapsed_time_secs,
                        "tool_call_limit",
                        &session_id,
                        cache_control_enabled,
                    );
                    finished = true;
                    break;
                }
            }

            if finished {
                break;
            }
        } else if let Some(content) = response_msg.content {
            // Assistant responded with text only (no tool calls)
            record_llm_round(
                &mut cache_stats,
                &mut logger,
                llm_request_index,
                false,
                0,
                Some(&content),
                reasoning_content.as_deref(),
                llm_duration_ms,
                usage.as_ref(),
                gap_since_prev_s,
                &prefix_check,
            );
            eprintln!("[agent] Assistant: {}", &content[..content.len().min(200)]);
            messages.push(build_assistant_content_message(&content, reasoning_content));
            save_session_context(
                &work_dir,
                &messages,
                &state,
                &display_model_name,
                &args.thinking_mode,
                &args.reasoning_effort,
                &metadata,
                &cache_stats,
                &session_id,
            );
        } else {
            // Unexpected: no tool calls and no content
            record_llm_round(
                &mut cache_stats,
                &mut logger,
                llm_request_index,
                false,
                0,
                None,
                reasoning_content.as_deref(),
                llm_duration_ms,
                usage.as_ref(),
                gap_since_prev_s,
                &prefix_check,
            );
            eprintln!("[agent] Unexpected empty response from LLM. Ending session.");
            logger.log_session_end(
                state.tool_calls_used,
                state.tool_calls_total,
                state.get_status().elapsed_time_secs,
                "empty_response",
                &session_id,
                cache_control_enabled,
            );
            break;
        }
    }

    // Save evaluation log
    save_eval_log(
        &work_dir,
        &state,
        &model,
        &display_model_name,
        &args.thinking_mode,
        &args.reasoning_effort,
        &metadata,
        &cache_stats,
        &session_id,
        cache_control_enabled,
    );

    // Print final status
    let status = state.get_status();
    eprintln!("[agent] Session complete.");
    if args.enable_session_id {
        eprintln!("[agent] session_id={} (sent)", session_id);
    } else {
        eprintln!("[agent] session_id={} (not sent)", session_id);
    }
    if cache_control_enabled {
        eprintln!("[agent] cache_control enabled");
    } else {
        eprintln!("[agent] cache_control disabled");
    }
    let cache_summary = cache_stats.summarize();
    if let Some(rate) = cache_summary.cache_hit_rate {
        eprintln!(
            "[agent] Prompt cache: hit={} miss={} hit_rate={:.1}% (short_gap={} long_gap>={}s {})",
            cache_summary.cache_hit_tokens_total,
            cache_summary.cache_miss_tokens_total,
            rate * 100.0,
            cache_summary.short_gap.requests,
            cache_summary.long_gap_threshold_s as u64,
            cache_summary.long_gap.requests
        );
    } else {
        eprintln!("[agent] Prompt cache: no usage fields in API responses");
    }
    eprintln!(
        "[agent] Tool calls: {}/{}",
        status.tool_calls_used, status.tool_calls_total
    );
    eprintln!("[agent] Elapsed: {:.1}s", status.elapsed_time_secs);
    if let Some(ref bench) = status.last_benchmark {
        eprintln!(
            "[agent] Final benchmark - QPS: {:.2}, Recall: {:.4}, Passed: {}",
            bench.qps, bench.recall, bench.recall_passed
        );
    }
    if let Some(ref best) = status.best_benchmark {
        eprintln!(
            "[agent] Best benchmark - QPS: {:.2}, Recall: {:.4}, Passed: {}",
            best.qps, best.recall, best.recall_passed
        );
    }
    eprintln!(
        "[agent] Real-time log saved to: {}",
        logger.path().display()
    );
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_dsh_tool_calls() {
        let bash = parse_tool_call("bash", r#"{"command":"pwd"}"#).unwrap();
        assert!(matches!(bash, ToolCall::Bash { command } if command == "pwd"));

        let editor = parse_tool_call(
            "str_replace_editor",
            r#"{"command":"view","path":"src/db.rs","view_range":[1,10]}"#,
        )
        .unwrap();
        assert!(matches!(
            editor,
            ToolCall::StrReplaceEditor {
                command,
                path,
                view_range: Some(range),
                ..
            } if command == "view" && path == "src/db.rs" && range == vec![1, 10]
        ));
    }

    #[test]
    fn test_scaffold_promotes_after_first_durable_response() {
        let mut metadata = RunMetadata {
            scaffold_mode: "anchored-rw".to_string(),
            scaffold_phase: "bootstrap".to_string(),
            ..RunMetadata::default()
        };
        let phase = promote_scaffold_after_response(ScaffoldPhase::Bootstrap, &mut metadata, 1);
        assert_eq!(phase, ScaffoldPhase::Promoted);
        assert_eq!(metadata.scaffold_phase, "promoted");
        assert_eq!(metadata.promoted_after_llm_request, Some(1));

        let phase = promote_scaffold_after_response(phase, &mut metadata, 2);
        assert_eq!(phase, ScaffoldPhase::Promoted);
        assert_eq!(metadata.promoted_after_llm_request, Some(1));
    }

    #[tokio::test]
    async fn test_mock_llm_observes_catalog_promotion() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        for (mode, expected_counts) in [
            (ScaffoldMode::AnchoredRw, [2usize, 9usize]),
            (ScaffoldMode::DshAligned, [2usize, 11usize]),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
            let server = tokio::spawn(async move {
                for _ in 0..2 {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    let header_end = loop {
                        let mut chunk = [0u8; 4096];
                        let read = socket.read(&mut chunk).await.unwrap();
                        assert!(read > 0);
                        request.extend_from_slice(&chunk[..read]);
                        if let Some(position) =
                            request.windows(4).position(|window| window == b"\r\n\r\n")
                        {
                            break position + 4;
                        }
                    };
                    let headers = String::from_utf8_lossy(&request[..header_end]);
                    let content_length = headers
                        .lines()
                        .find_map(|line| {
                            line.strip_prefix("content-length: ")
                                .or_else(|| line.strip_prefix("Content-Length: "))
                        })
                        .unwrap()
                        .trim()
                        .parse::<usize>()
                        .unwrap();
                    while request.len() < header_end + content_length {
                        let mut chunk = [0u8; 4096];
                        let read = socket.read(&mut chunk).await.unwrap();
                        assert!(read > 0);
                        request.extend_from_slice(&chunk[..read]);
                    }
                    let body: serde_json::Value =
                        serde_json::from_slice(&request[header_end..header_end + content_length])
                            .unwrap();
                    let names = body["tools"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
                        .collect::<Vec<_>>();
                    sender.send(names).await.unwrap();

                    let response =
                        r#"{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#;
                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        response.len(),
                        response
                    );
                    socket.write_all(http.as_bytes()).await.unwrap();
                }
            });

            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let messages = vec![build_system_message("system")];
            let mut phase = mode.initial_phase();
            for request_index in 1..=2 {
                let definitions = mode.tool_definitions(phase).unwrap();
                call_llm(
                    &client,
                    &format!("http://{address}"),
                    "test-key",
                    None,
                    "test-model",
                    &messages,
                    &definitions,
                    std::collections::BTreeMap::new(),
                    0,
                    false,
                    false,
                )
                .await
                .unwrap();
                let observed = receiver.recv().await.unwrap();
                assert_eq!(observed.len(), expected_counts[request_index - 1]);
                if request_index == 1 {
                    let mut metadata = RunMetadata {
                        scaffold_mode: mode.as_str().to_string(),
                        scaffold_phase: phase.as_str().to_string(),
                        ..RunMetadata::default()
                    };
                    phase = promote_scaffold_after_response(phase, &mut metadata, 1);
                }
            }
            server.await.unwrap();
        }
    }

    // ─── Message building tests ──────────────────────────────────────────────

    #[test]
    fn test_build_system_message() {
        let msg = build_system_message("You are a helpful assistant.");
        assert_eq!(msg.role, "system");
        assert_eq!(msg.content.as_deref(), Some("You are a helpful assistant."));
        assert!(msg.tool_calls.is_none());
        assert!(msg.tool_call_id.is_none());
    }

    #[test]
    fn test_build_assistant_content_message() {
        let msg = build_assistant_content_message("Hello!", None);
        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.content.as_deref(), Some("Hello!"));
        assert!(msg.tool_calls.is_none());
        assert!(msg.tool_call_id.is_none());
        assert!(msg.reasoning_content.is_none());

        // With reasoning content
        let msg = build_assistant_content_message("Hi!", Some("thinking...".to_string()));
        assert_eq!(msg.reasoning_content.as_deref(), Some("thinking..."));
    }

    #[test]
    fn test_build_assistant_tool_calls_message() {
        let tool_calls = vec![ToolCallMessage {
            id: "call_123".to_string(),
            call_type: "function".to_string(),
            function: FunctionCall {
                name: "read_file".to_string(),
                arguments: r#"{"path": "src/main.rs"}"#.to_string(),
            },
        }];
        let msg =
            build_assistant_tool_calls_message(tool_calls.clone(), Some("reasoning".to_string()));
        assert_eq!(msg.role, "assistant");
        assert!(msg.content.is_none());
        assert_eq!(msg.reasoning_content.as_deref(), Some("reasoning"));
        let tcs = msg.tool_calls.unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].id, "call_123");
        assert_eq!(tcs[0].function.name, "read_file");
    }

    #[test]
    fn test_build_tool_result_message() {
        let result = ToolResult::ReadFile {
            content: "fn main() {}".to_string(),
        };
        let msg = build_tool_result_message("call_456", &result);
        assert_eq!(msg.role, "tool");
        assert_eq!(msg.tool_call_id.as_deref(), Some("call_456"));
        assert!(msg.content.is_some());
        let content = msg.content.unwrap();
        assert!(content.contains("ReadFile"));
        assert!(content.contains("fn main() {}"));
    }

    #[test]
    fn test_tool_result_message_serializes_error() {
        let result = ToolResult::Error {
            message: "file not found".to_string(),
        };
        let msg = build_tool_result_message("call_err", &result);
        let content = msg.content.unwrap();
        assert!(content.contains("file not found"));
    }

    // ─── parse_tool_call tests ───────────────────────────────────────────────

    #[test]
    fn test_parse_read_file() {
        let call = parse_tool_call("read_file", r#"{"path": "src/db.rs"}"#).unwrap();
        match call {
            ToolCall::ReadFile { path } => assert_eq!(path, "src/db.rs"),
            _ => panic!("Expected ReadFile"),
        }
    }

    #[test]
    fn test_parse_write_file() {
        let call =
            parse_tool_call("write_file", r#"{"path": "out.rs", "content": "hello"}"#).unwrap();
        match call {
            ToolCall::WriteFile { path, content } => {
                assert_eq!(path, "out.rs");
                assert_eq!(content, "hello");
            }
            _ => panic!("Expected WriteFile"),
        }
    }

    #[test]
    fn test_parse_list_files() {
        let call = parse_tool_call("list_files", r#"{"path": "src"}"#).unwrap();
        match call {
            ToolCall::ListFiles { path } => assert_eq!(path, "src"),
            _ => panic!("Expected ListFiles"),
        }
    }

    #[test]
    fn test_parse_run_benchmark_with_params() {
        let call =
            parse_tool_call("run_benchmark", r#"{"concurrency": 8, "warmup": 500}"#).unwrap();
        match call {
            ToolCall::RunBenchmark {
                concurrency,
                warmup,
                max_queries,
            } => {
                assert_eq!(concurrency, Some(8));
                assert_eq!(warmup, Some(500));
                assert!(max_queries.is_none());
            }
            _ => panic!("Expected RunBenchmark"),
        }
    }

    #[test]
    fn test_parse_run_benchmark_empty() {
        let call = parse_tool_call("run_benchmark", r#"{}"#).unwrap();
        match call {
            ToolCall::RunBenchmark {
                concurrency,
                warmup,
                max_queries,
            } => {
                assert!(concurrency.is_none());
                assert!(warmup.is_none());
                assert!(max_queries.is_none());
            }
            _ => panic!("Expected RunBenchmark"),
        }
    }

    #[test]
    fn test_parse_run_profiling() {
        let call = parse_tool_call("run_profiling", r#"{"duration": 60}"#).unwrap();
        match call {
            ToolCall::RunProfiling { duration } => assert_eq!(duration, Some(60)),
            _ => panic!("Expected RunProfiling"),
        }
    }

    #[test]
    fn test_parse_run_correctness_test() {
        let call = parse_tool_call("run_correctness_test", r#"{}"#).unwrap();
        assert!(matches!(call, ToolCall::RunCorrectnessTest));
    }

    #[test]
    fn test_parse_get_status() {
        let call = parse_tool_call("get_status", r#"{}"#).unwrap();
        assert!(matches!(call, ToolCall::GetStatus));
    }

    #[test]
    fn test_parse_build_project() {
        let call = parse_tool_call("build_project", r#"{}"#).unwrap();
        assert!(matches!(call, ToolCall::BuildProject));
    }

    #[test]
    fn test_parse_finish() {
        let call = parse_tool_call("finish", r#"{"summary": "Optimized search"}"#).unwrap();
        match call {
            ToolCall::Finish { summary } => assert_eq!(summary, "Optimized search"),
            _ => panic!("Expected Finish"),
        }
    }

    #[test]
    fn test_parse_unknown_tool() {
        let result = parse_tool_call("unknown_tool", r#"{}"#);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Unknown tool"));
    }

    #[test]
    fn test_parse_invalid_json() {
        let result = parse_tool_call("read_file", "not json");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid JSON"));
    }

    #[test]
    fn test_parse_missing_required_field() {
        let result = parse_tool_call("read_file", r#"{"wrong_field": "value"}"#);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Missing"));
    }

    // ─── ChatMessage serialization tests ─────────────────────────────────────

    #[test]
    fn test_system_message_serialization() {
        let msg = build_system_message("test prompt");
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(json["role"], "system");
        assert_eq!(json["content"], "test prompt");
        // Optional fields should be absent (skip_serializing_if)
        assert!(json.get("tool_calls").is_none());
        assert!(json.get("tool_call_id").is_none());
    }

    #[test]
    fn test_tool_result_message_serialization() {
        let result = ToolResult::ListFiles {
            files: vec!["a.rs".to_string(), "b.rs".to_string()],
        };
        let msg = build_tool_result_message("call_789", &result);
        let json = serde_json::to_value(&msg).unwrap();
        assert_eq!(json["role"], "tool");
        assert_eq!(json["tool_call_id"], "call_789");
        assert!(json["content"].is_string());
    }

    #[test]
    fn test_chat_request_serialization() {
        let messages = vec![build_system_message("hello")];
        let tools = crate::tools::get_tool_definitions();
        let req = ChatRequest {
            model: "gpt-4".to_string(),
            messages,
            tools,
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: std::collections::BTreeMap::new(),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["model"], "gpt-4");
        assert_eq!(json["tool_choice"], "auto");
        assert!(json.get("stream").is_none());
        assert!(json["messages"].is_array());
        assert!(json["tools"].is_array());
        assert_eq!(json["tools"].as_array().unwrap().len(), 9);
    }

    #[test]
    fn test_chat_request_includes_stream_when_true() {
        let req = ChatRequest {
            model: "mimo-v2.6-pro".to_string(),
            messages: vec![build_system_message("hello")],
            tools: Vec::new(),
            tool_choice: "auto".to_string(),
            stream: true,
            extra_body: {
                let mut extra = std::collections::BTreeMap::new();
                apply_stream_request_options(&mut extra, true);
                extra
            },
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["stream"], true);
        assert_eq!(json["stream_options"]["include_usage"], true);
    }

    #[test]
    fn test_parse_bool_flag() {
        assert_eq!(parse_bool_flag("true").unwrap(), true);
        assert_eq!(parse_bool_flag("1").unwrap(), true);
        assert_eq!(parse_bool_flag("YES").unwrap(), true);
        assert_eq!(parse_bool_flag("false").unwrap(), false);
        assert_eq!(parse_bool_flag("0").unwrap(), false);
        assert_eq!(parse_bool_flag(" OFF ").unwrap(), false);
        assert!(parse_bool_flag("maybe").is_err());
    }

    #[test]
    fn test_assemble_sse_content() {
        let body = "\
data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Hello\"}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\
\n\
data: [DONE]\n";
        let (msg, usage) = assemble_sse_chat_response(body).unwrap();
        assert_eq!(msg.role, "assistant");
        assert_eq!(msg.content.as_deref(), Some("Hello world"));
        assert!(msg.tool_calls.is_none());
        assert!(usage.is_none());
    }

    #[test]
    fn test_assemble_sse_reasoning_content() {
        let body = "\
data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"The user\"}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"reasoning_content\":\" wants both\"}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\
\n\
data: [DONE]\n";
        let (msg, _) = assemble_sse_chat_response(body).unwrap();
        assert_eq!(
            msg.reasoning_content.as_deref(),
            Some("The user wants both")
        );
        assert_eq!(msg.content.as_deref(), Some("done"));
    }

    #[test]
    fn test_assemble_sse_tool_calls() {
        let body = "\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_abc\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"\"}}]}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"command\\\":\"}}]}}]}\n\
\n\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"ls\\\"}\"}}]}}]}\n\
\n\
data: [DONE]\n";
        let (msg, _) = assemble_sse_chat_response(body).unwrap();
        let calls = msg.tool_calls.expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].call_type, "function");
        assert_eq!(calls[0].function.name, "bash");
        assert_eq!(calls[0].function.arguments, "{\"command\":\"ls\"}");
    }

    #[test]
    fn test_assemble_sse_usage() {
        let body = "\
data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\
\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":2,\"total_tokens\":13}}\n\
\n\
data: [DONE]\n";
        let (msg, usage) = assemble_sse_chat_response(body).unwrap();
        assert_eq!(msg.content.as_deref(), Some("ok"));
        let usage = usage.expect("usage");
        assert_eq!(usage.prompt_tokens, Some(11));
        assert_eq!(usage.completion_tokens, Some(2));
    }

    // ─── save_eval_log test ──────────────────────────────────────────────────

    // ─── response reasoning field tests ──────────────────────────────────────

    #[test]
    fn test_response_reasoning_content_field() {
        // OpenAI / Kimi style: "reasoning_content"
        let json = r#"{"role":"assistant","content":"hello","reasoning_content":"thinking..."}"#;
        let msg: ChatResponseMessage = serde_json::from_str(json).unwrap();
        assert_eq!(msg.reasoning_content.as_deref(), Some("thinking..."));
        assert!(msg.reasoning.is_none());
    }

    #[test]
    fn test_response_reasoning_field_gemini() {
        // Gemini via OpenRouter style: "reasoning"
        let json = r#"{"role":"assistant","content":"hello","reasoning":"gemini thinking..."}"#;
        let msg: ChatResponseMessage = serde_json::from_str(json).unwrap();
        assert!(msg.reasoning_content.is_none());
        assert_eq!(msg.reasoning.as_deref(), Some("gemini thinking..."));
    }

    #[test]
    fn test_response_no_reasoning_fields() {
        let json = r#"{"role":"assistant","content":"hello"}"#;
        let msg: ChatResponseMessage = serde_json::from_str(json).unwrap();
        assert!(msg.reasoning_content.is_none());
        assert!(msg.reasoning.is_none());
    }

    // ─── thinking mode tests ─────────────────────────────────────────────────

    #[test]
    fn test_chat_completions_url_appends_path() {
        assert_eq!(
            chat_completions_url("https://api.deepseek.com"),
            "https://api.deepseek.com/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://api.deepseek.com/"),
            "https://api.deepseek.com/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://api.deepseek.com/v1"),
            "https://api.deepseek.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://api.deepseek.com/chat/completions"),
            "https://api.deepseek.com/chat/completions"
        );
    }

    #[test]
    fn test_connect_errors_retry_faster_than_api_interval() {
        assert_eq!(retry_backoff_ms(1, 10_000, true), 1000);
        assert_eq!(retry_backoff_ms(2, 10_000, true), 2000);
        assert!(retry_backoff_ms(1, 10_000, false) >= 10_000);
    }

    #[test]
    fn test_thinking_mode_false() {
        let extra = build_thinking_extra("false", "medium");
        assert!(extra.is_empty());
    }

    #[test]
    fn test_thinking_mode_off_alias() {
        let extra = build_thinking_extra("off", "medium");
        assert!(extra.is_empty());
    }

    #[test]
    fn test_thinking_mode_true() {
        let extra = build_thinking_extra("true", "medium");
        assert_eq!(extra["thinking"], serde_json::json!({"type": "enabled"}));
    }

    #[test]
    fn test_thinking_mode_openai() {
        let extra = build_thinking_extra("openai", "medium");
        assert_eq!(extra["thinking"], serde_json::json!({"type": "enabled"}));
    }

    #[test]
    fn test_thinking_mode_openai_thinking_alias() {
        let extra = build_thinking_extra("openai-thinking", "medium");
        assert_eq!(extra["thinking"], serde_json::json!({"type": "enabled"}));
    }

    #[test]
    fn test_thinking_mode_kimi() {
        let extra = build_thinking_extra("kimi", "medium");
        assert_eq!(extra["enable_thinking"], serde_json::json!(true));
    }

    #[test]
    fn test_thinking_mode_gemini() {
        let extra = build_thinking_extra("gemini", "medium");
        assert_eq!(extra["reasoning"], serde_json::json!({"enabled": true}));
    }

    #[test]
    fn test_thinking_mode_doubao() {
        let extra = build_thinking_extra("doubao", "high");
        assert_eq!(extra["reasoning_effort"], serde_json::json!("high"));
    }

    #[test]
    fn test_thinking_mode_reasoning_effort() {
        let extra = build_thinking_extra("reasoning", "xhigh");
        assert_eq!(extra["reasoning"], serde_json::json!({"effort": "xhigh"}));
    }

    #[test]
    fn test_thinking_mode_openai_reasoning_alias() {
        let extra = build_thinking_extra("openai-reasoning", "high");
        assert_eq!(extra["reasoning"], serde_json::json!({"effort": "high"}));
    }

    #[test]
    fn test_thinking_mode_deepseek() {
        let extra = build_thinking_extra("deepseek", "max");
        assert_eq!(extra["thinking"], serde_json::json!({"type": "enabled"}));
        assert_eq!(extra["reasoning_effort"], serde_json::json!("max"));
        assert_eq!(extra.len(), 2);
        let json = serde_json::to_string(&extra).unwrap();
        assert!(
            json.find("reasoning_effort").unwrap() < json.find("thinking").unwrap(),
            "extra_body keys must be byte-stable (BTreeMap alphabetical order)"
        );
        assert_eq!(
            cache::stable_json_sha256(&extra),
            cache::stable_json_sha256(&build_thinking_extra("deepseek", "max"))
        );
    }

    #[test]
    fn test_chat_response_parses_deepseek_usage() {
        let json = r#"{
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 30,
                "prompt_cache_hit_tokens": 900,
                "prompt_cache_miss_tokens": 300
            }
        }"#;
        let resp: ChatResponse = serde_json::from_str(json).unwrap();
        let usage = resp.usage.expect("usage should parse");
        assert_eq!(usage.prompt_tokens, Some(1200));
        assert_eq!(usage.cache_hit_tokens(), Some(900));
        assert_eq!(usage.cache_miss_tokens(), Some(300));
    }

    #[test]
    fn test_chat_response_usage_optional() {
        let json = r#"{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#;
        let resp: ChatResponse = serde_json::from_str(json).unwrap();
        assert!(resp.usage.is_none());
    }

    #[test]
    fn test_save_eval_log_includes_cache_groups() {
        let dir = std::env::temp_dir().join(format!("agent_cache_eval_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = AgentState::new(None);
        let mut stats = cache::CacheStats::default();
        let prefix = cache::PrefixCheck {
            snapshot: cache::PrefixSnapshot {
                message_count: 2,
                messages_sha256: "m".to_string(),
                tools_sha256: "t".to_string(),
                extra_sha256: "e".to_string(),
            },
            prefix_match_prev: Some(true),
            tools_match_prev: Some(true),
            extra_match_prev: Some(true),
        };
        let usage = cache::TokenUsage {
            prompt_tokens: Some(1000),
            completion_tokens: Some(10),
            prompt_cache_hit_tokens: Some(50),
            prompt_cache_miss_tokens: Some(950),
            prompt_tokens_details: None,
        };
        let sample = cache::build_sample(3, Some(&usage), Some(500.0), &prefix);
        stats.record(sample, prefix.snapshot);
        save_eval_log(
            &dir,
            &state,
            "deepseek-v4-flash",
            "deepseek-v4-flash",
            "deepseek",
            "max",
            &RunMetadata::default(),
            &stats,
            "deepseek-v4-flash-turn-1",
            false,
        );
        let log: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("eval_log.json")).unwrap())
                .unwrap();
        assert_eq!(log["cache"]["long_gap"]["requests"], 1);
        assert_eq!(log["cache"]["per_request"][0]["diagnosis"], "likely_full_prefix_miss");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_thinking_mode_gemini_flattened_in_request() {
        let req = ChatRequest {
            model: "test".to_string(),
            messages: vec![],
            tools: vec![],
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: build_thinking_extra("gemini", "medium"),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["reasoning"]["enabled"], true);
        assert!(json.get("extra_body").is_none());
    }

    #[test]
    fn test_thinking_mode_flattened_in_request() {
        let req = ChatRequest {
            model: "test".to_string(),
            messages: vec![],
            tools: vec![],
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: build_thinking_extra("openai", "medium"),
        };
        let json = serde_json::to_value(&req).unwrap();
        // "thinking" should be at the top level, not nested under "extra_body"
        assert_eq!(json["thinking"]["type"], "enabled");
        assert!(json.get("extra_body").is_none());
    }

    #[test]
    fn test_thinking_mode_kimi_flattened_in_request() {
        let req = ChatRequest {
            model: "test".to_string(),
            messages: vec![],
            tools: vec![],
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: build_thinking_extra("kimi", "medium"),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["enable_thinking"], true);
        assert!(json.get("extra_body").is_none());
    }

    #[test]
    fn test_thinking_mode_reasoning_flattened_in_request() {
        let req = ChatRequest {
            model: "test".to_string(),
            messages: vec![],
            tools: vec![],
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: build_thinking_extra("reasoning", "xhigh"),
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["reasoning"]["effort"], "xhigh");
        assert!(json.get("extra_body").is_none());
    }

    #[test]
    fn test_request_extra_flattens_session_id_and_cache_control() {
        let extra = build_request_extra("reasoning", "high", "claude-fable-5-turn-1", true, true);
        let req = ChatRequest {
            model: "anthropic/claude-fable-5".to_string(),
            messages: vec![],
            tools: vec![],
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: extra,
        };
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["session_id"], "claude-fable-5-turn-1");
        assert_eq!(json["cache_control"]["type"], "ephemeral");
        assert_eq!(json["reasoning"]["effort"], "high");
        assert!(json.get("extra_body").is_none());

        let gpt = build_request_extra("reasoning", "high", "gpt-turn-1", true, false);
        let gpt_json = serde_json::to_value(&ChatRequest {
            model: "openai/gpt-5.4-pro".to_string(),
            messages: vec![],
            tools: vec![],
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: gpt,
        })
        .unwrap();
        assert_eq!(gpt_json["session_id"], "gpt-turn-1");
        assert!(gpt_json.get("cache_control").is_none());

        let omitted = build_request_extra("openai", "max", "longcat-turn-1", false, false);
        let omitted_json = serde_json::to_value(&ChatRequest {
            model: "LongCat-2.6-Flash-Preview".to_string(),
            messages: vec![],
            tools: vec![],
            tool_choice: "auto".to_string(),
            stream: false,
            extra_body: omitted,
        })
        .unwrap();
        assert!(omitted_json.get("session_id").is_none());
        assert_eq!(omitted_json["thinking"]["type"], "enabled");
    }

    #[test]
    fn test_save_eval_log_includes_anthropic_cache_control() {
        let dir = std::env::temp_dir().join(format!("agent_cc_eval_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        save_eval_log(
            &dir,
            &AgentState::new(None),
            "anthropic/claude-fable-5",
            "claude-fable-5",
            "reasoning",
            "high",
            &RunMetadata::default(),
            &cache::CacheStats::default(),
            "claude-fable-5-turn-1",
            true,
        );
        let log: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("eval_log.json")).unwrap())
                .unwrap();
        assert_eq!(log["model"], "anthropic/claude-fable-5");
        assert_eq!(log["session_id"], "claude-fable-5-turn-1");
        assert_eq!(log["cache_control_enabled"], true);
        assert_eq!(log["cache_control"]["type"], "ephemeral");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_eval_log_creates_file() {
        let dir = std::env::temp_dir().join(format!("agent_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut state = AgentState::new(None);
        state.record_call(
            "read_file".to_string(),
            serde_json::json!({"path": "test.rs"}),
            serde_json::json!({"content": "hello"}),
            10,
        );

        let metadata = RunMetadata {
            eval_mode: "continuous-opt".to_string(),
            batch_id: "batch-1".to_string(),
            ..RunMetadata::default()
        };
        save_eval_log(
            &dir,
            &state,
            "openai/gpt-5.4-pro",
            "test-model",
            "reasoning",
            "xhigh",
            &metadata,
            &cache::CacheStats::default(),
            "test-model-turn-1",
            false,
        );

        let log_path = dir.join("eval_log.json");
        assert!(log_path.exists());

        let content = std::fs::read_to_string(&log_path).unwrap();
        let log: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert_eq!(log["model"], "openai/gpt-5.4-pro");
        assert_eq!(log["model_name"], "test-model");
        assert_eq!(log["session_id"], "test-model-turn-1");
        assert_eq!(log["cache_control_enabled"], false);
        assert!(log["cache_control"].is_null());
        assert_eq!(log["thinking_mode"], "reasoning");
        assert_eq!(log["reasoning_effort"], "xhigh");
        assert_eq!(log["eval_mode"], "continuous-opt");
        assert_eq!(log["batch_id"], "batch-1");
        assert_eq!(log["tool_calls_used"], 1);
        assert_eq!(log["tool_calls_total"], 50);
        assert_eq!(log["call_log"].as_array().unwrap().len(), 1);
        assert_eq!(log["cache_hit_tokens_total"], 0);
        assert_eq!(log["cache_miss_tokens_total"], 0);
        assert!(log["cache_hit_rate"].is_null());
        assert_eq!(log["cache"]["long_gap_threshold_s"], 120.0);

        // Cleanup
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ─── session context tests ───────────────────────────────────────────────

    #[test]
    fn test_session_context_save_and_load() {
        let dir = std::env::temp_dir().join(format!("agent_ctx_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut state = AgentState::new(Some(50));
        state.record_call(
            "read_file".to_string(),
            serde_json::json!({"path": "test.rs"}),
            serde_json::json!({"content": "hello"}),
            10,
        );

        let messages = vec![
            build_system_message("system prompt"),
            ChatMessage {
                role: "user".to_string(),
                content: Some("Begin.".to_string()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
        ];

        let metadata = RunMetadata {
            eval_mode: "hnsw".to_string(),
            parent_work_dir: "/tmp/parent".to_string(),
            ..RunMetadata::default()
        };
        save_session_context(
            &dir,
            &messages,
            &state,
            "test-model",
            "reasoning",
            "xhigh",
            &metadata,
            &cache::CacheStats::default(),
            "test-session",
        );

        let ctx = load_session_context(&dir).expect("should load session context");
        assert_eq!(ctx.tool_calls_used, 1);
        assert_eq!(ctx.tool_calls_total, 50);
        assert_eq!(ctx.model_name, "test-model");
        assert_eq!(ctx.thinking_mode, "reasoning");
        assert_eq!(ctx.reasoning_effort, "xhigh");
        assert_eq!(ctx.metadata.eval_mode, "hnsw");
        assert_eq!(ctx.metadata.parent_work_dir, "/tmp/parent");
        assert_eq!(ctx.messages.len(), 2);
        assert_eq!(ctx.messages[0].role, "system");
        assert_eq!(ctx.messages[1].role, "user");
        assert_eq!(ctx.call_log.len(), 1);
        assert_eq!(ctx.session_id, "test-session");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_context_load_nonexistent() {
        let dir = std::env::temp_dir().join(format!("agent_ctx_none_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let ctx = load_session_context(&dir);
        assert!(ctx.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_old_session_context_defaults_new_metadata() {
        let json = r#"{
            "tool_calls_used": 1,
            "tool_calls_total": 50,
            "messages": [],
            "last_benchmark": null,
            "best_benchmark": null,
            "call_log": []
        }"#;
        let ctx: SessionContext = serde_json::from_str(json).unwrap();
        assert_eq!(ctx.metadata.eval_mode, "");
        assert_eq!(ctx.metadata.parent_work_dir, "");
        assert_eq!(ctx.session_id, "");
    }

    #[test]
    fn test_fresh_continuation_discards_parent_history() {
        let parent_messages = vec![
            build_system_message("old system"),
            build_assistant_content_message("finished", None),
        ];
        let messages = build_continuation_messages(
            EvalMode::FailureRecovery,
            ContinueContextMode::Fresh,
            "new system",
            parent_messages,
            "QPS 500",
        );
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content.as_deref(), Some("new system"));
        assert!(messages[1].content.as_deref().unwrap().contains("QPS 500"));
    }

    #[test]
    fn test_full_continuation_appends_to_parent_history() {
        let parent_messages = vec![
            build_system_message("old system"),
            build_assistant_content_message("finished", None),
        ];
        let messages = build_continuation_messages(
            EvalMode::FailureRecovery,
            ContinueContextMode::Full,
            "unused system",
            parent_messages,
            "QPS 500",
        );
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1].content.as_deref(), Some("finished"));
        assert_eq!(messages[2].role, "user");
        assert!(messages[2].content.as_deref().unwrap().contains("retry"));
    }
}
