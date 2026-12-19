// Real-time JSONL logger for agent sessions.
//
// Appends one JSON object per line to `agent_log.jsonl` in the work directory.
// Each line is flushed immediately so the log survives crashes.

use chrono::Utc;
use serde::Serialize;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Event types written to the log.
#[derive(Debug, Serialize)]
#[serde(tag = "event")]
pub enum LogEvent<'a> {
    #[serde(rename = "session_start")]
    SessionStart {
        model: &'a str,
        work_dir: &'a str,
        thinking_mode: &'a str,
        reasoning_effort: &'a str,
        eval_mode: &'a str,
        scaffold_mode: &'a str,
        parent_work_dir: &'a str,
        batch_id: &'a str,
        run_id: &'a str,
        session_id: &'a str,
        cache_control_enabled: bool,
        timestamp: String,
    },
    #[serde(rename = "llm_request")]
    LlmRequest {
        iteration: u32,
        message_count: usize,
        scaffold_phase: &'a str,
        tool_names: Vec<String>,
        tool_count: usize,
        context_policy: &'a str,
        messages_sha256: Option<String>,
        tools_sha256: Option<String>,
        extra_sha256: Option<String>,
        prefix_match_prev: Option<bool>,
        tools_match_prev: Option<bool>,
        extra_match_prev: Option<bool>,
        timestamp: String,
    },
    #[serde(rename = "llm_response")]
    LlmResponse {
        iteration: u32,
        has_tool_calls: bool,
        tool_call_count: usize,
        content: Option<String>,
        thinking_content: Option<String>,
        duration_ms: u64,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        prompt_cache_hit_tokens: Option<u64>,
        prompt_cache_miss_tokens: Option<u64>,
        hit_rate: Option<f64>,
        gap_since_prev_s: Option<f64>,
        diagnosis: Option<String>,
        timestamp: String,
    },
    #[serde(rename = "tool_call")]
    ToolCallEvent {
        index: u32,
        tool: &'a str,
        arguments: &'a str,
        tool_call_id: &'a str,
        timestamp: String,
    },
    #[serde(rename = "tool_result")]
    ToolResultEvent {
        index: u32,
        tool: &'a str,
        tool_call_id: &'a str,
        result: serde_json::Value,
        duration_ms: u64,
        timestamp: String,
    },
    #[serde(rename = "session_end")]
    SessionEnd {
        tool_calls_used: u32,
        tool_calls_total: u32,
        elapsed_secs: f64,
        reason: &'a str,
        session_id: &'a str,
        cache_control_enabled: bool,
        timestamp: String,
    },
    #[serde(rename = "error")]
    Error { message: String, timestamp: String },
}

/// Prefix hashes recorded on each LLM request for cache-stability analysis.
#[derive(Debug, Clone, Default)]
pub struct RequestPrefixLog {
    pub messages_sha256: Option<String>,
    pub tools_sha256: Option<String>,
    pub extra_sha256: Option<String>,
    pub prefix_match_prev: Option<bool>,
    pub tools_match_prev: Option<bool>,
    pub extra_match_prev: Option<bool>,
}

/// Token / cache usage recorded on each LLM response. Null when the API
/// omitted `usage` (non-DeepSeek or parse failure).
#[derive(Debug, Clone, Default)]
pub struct LlmUsageLog {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub prompt_cache_hit_tokens: Option<u64>,
    pub prompt_cache_miss_tokens: Option<u64>,
    pub hit_rate: Option<f64>,
    pub gap_since_prev_s: Option<f64>,
    pub diagnosis: Option<String>,
}

/// Real-time JSONL logger. Each write is flushed immediately.
pub struct AgentLogger {
    writer: BufWriter<File>,
    log_path: PathBuf,
    iteration: u32,
}

impl AgentLogger {
    /// Create a new logger writing to `<work_dir>/agent_log.jsonl`.
    /// Appends to existing file if present (supports resume inspection).
    pub fn new(work_dir: &Path) -> Result<Self, String> {
        let log_path = work_dir.join("agent_log.jsonl");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| format!("Failed to open log file {}: {}", log_path.display(), e))?;

        Ok(Self {
            writer: BufWriter::new(file),
            log_path,
            iteration: 0,
        })
    }

    /// Write a log event as a single JSON line, flushed immediately.
    pub fn log(&mut self, event: &LogEvent) {
        let line = match serde_json::to_string(event) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[logger] Failed to serialize log event: {}", e);
                return;
            }
        };
        if let Err(e) = writeln!(self.writer, "{}", line) {
            eprintln!("[logger] Failed to write log: {}", e);
            return;
        }
        if let Err(e) = self.writer.flush() {
            eprintln!("[logger] Failed to flush log: {}", e);
        }
    }

    /// Log session start.
    #[allow(clippy::too_many_arguments)]
    pub fn log_session_start(
        &mut self,
        model: &str,
        work_dir: &str,
        thinking_mode: &str,
        reasoning_effort: &str,
        eval_mode: &str,
        scaffold_mode: &str,
        parent_work_dir: &str,
        batch_id: &str,
        run_id: &str,
        session_id: &str,
        cache_control_enabled: bool,
    ) {
        self.log(&LogEvent::SessionStart {
            model,
            work_dir,
            thinking_mode,
            reasoning_effort,
            eval_mode,
            scaffold_mode,
            parent_work_dir,
            batch_id,
            run_id,
            session_id,
            cache_control_enabled,
            timestamp: Utc::now().to_rfc3339(),
        });
    }

    /// Log an LLM request (before sending).
    pub fn log_llm_request(
        &mut self,
        message_count: usize,
        scaffold_phase: &str,
        tool_names: &[String],
        context_policy: &str,
        prefix: &RequestPrefixLog,
    ) {
        self.iteration += 1;
        self.log(&LogEvent::LlmRequest {
            iteration: self.iteration,
            message_count,
            scaffold_phase,
            tool_names: tool_names.to_vec(),
            tool_count: tool_names.len(),
            context_policy,
            messages_sha256: prefix.messages_sha256.clone(),
            tools_sha256: prefix.tools_sha256.clone(),
            extra_sha256: prefix.extra_sha256.clone(),
            prefix_match_prev: prefix.prefix_match_prev,
            tools_match_prev: prefix.tools_match_prev,
            extra_match_prev: prefix.extra_match_prev,
            timestamp: Utc::now().to_rfc3339(),
        });
    }

    /// Log an LLM response (after receiving).
    pub fn log_llm_response(
        &mut self,
        has_tool_calls: bool,
        tool_call_count: usize,
        content: Option<&str>,
        thinking_content: Option<&str>,
        duration_ms: u64,
        usage: &LlmUsageLog,
    ) {
        self.log(&LogEvent::LlmResponse {
            iteration: self.iteration,
            has_tool_calls,
            tool_call_count,
            content: content.map(|c| c.to_string()),
            thinking_content: thinking_content.map(|c| c.to_string()),
            duration_ms,
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            prompt_cache_hit_tokens: usage.prompt_cache_hit_tokens,
            prompt_cache_miss_tokens: usage.prompt_cache_miss_tokens,
            hit_rate: usage.hit_rate,
            gap_since_prev_s: usage.gap_since_prev_s,
            diagnosis: usage.diagnosis.clone(),
            timestamp: Utc::now().to_rfc3339(),
        });
    }

    /// Log a tool call (before execution).
    pub fn log_tool_call(&mut self, index: u32, tool: &str, arguments: &str, tool_call_id: &str) {
        self.log(&LogEvent::ToolCallEvent {
            index,
            tool,
            arguments,
            tool_call_id,
            timestamp: Utc::now().to_rfc3339(),
        });
    }

    /// Log a tool result (after execution).
    pub fn log_tool_result(
        &mut self,
        index: u32,
        tool: &str,
        tool_call_id: &str,
        result: &serde_json::Value,
        duration_ms: u64,
    ) {
        self.log(&LogEvent::ToolResultEvent {
            index,
            tool,
            tool_call_id,
            result: result.clone(),
            duration_ms,
            timestamp: Utc::now().to_rfc3339(),
        });
    }

    /// Log session end.
    pub fn log_session_end(
        &mut self,
        tool_calls_used: u32,
        tool_calls_total: u32,
        elapsed_secs: f64,
        reason: &str,
        session_id: &str,
        cache_control_enabled: bool,
    ) {
        self.log(&LogEvent::SessionEnd {
            tool_calls_used,
            tool_calls_total,
            elapsed_secs,
            reason,
            session_id,
            cache_control_enabled,
            timestamp: Utc::now().to_rfc3339(),
        });
    }

    /// Log an error event.
    pub fn log_error(&mut self, message: &str) {
        self.log(&LogEvent::Error {
            message: message.to_string(),
            timestamp: Utc::now().to_rfc3339(),
        });
    }

    /// Return the log file path.
    pub fn path(&self) -> &Path {
        &self.log_path
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("agent_logger_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_logger_creates_file() {
        let dir = temp_dir();
        let logger = AgentLogger::new(&dir).unwrap();
        assert!(logger.path().exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_start_writes_jsonl() {
        let dir = temp_dir();
        let mut logger = AgentLogger::new(&dir).unwrap();
        logger.log_session_start(
            "gpt-4o",
            "/tmp/work",
            "false",
            "medium",
            "default",
            "current",
            "",
            "",
            "",
            "gpt-4o-turn-1",
            false,
        );

        let content = std::fs::read_to_string(logger.path()).unwrap();
        let lines: Vec<&str> = content.trim().lines().collect();
        assert_eq!(lines.len(), 1);

        let v: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(v["event"], "session_start");
        assert_eq!(v["model"], "gpt-4o");
        assert_eq!(v["reasoning_effort"], "medium");
        assert_eq!(v["eval_mode"], "default");
        assert_eq!(v["session_id"], "gpt-4o-turn-1");
        assert_eq!(v["cache_control_enabled"], false);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multiple_events_append() {
        let dir = temp_dir();
        let mut logger = AgentLogger::new(&dir).unwrap();
        logger.log_session_start(
            "test",
            "/tmp",
            "false",
            "medium",
            "default",
            "current",
            "",
            "",
            "",
            "test-session",
            false,
        );
        logger.log_llm_request(
            3,
            "promoted",
            &["read_file".to_string()],
            "current",
            &RequestPrefixLog::default(),
        );
        logger.log_llm_response(true, 2, None, None, 150, &LlmUsageLog::default());
        logger.log_tool_call(1, "read_file", r#"{"path":"a.rs"}"#, "call_1");
        logger.log_tool_result(
            1,
            "read_file",
            "call_1",
            &serde_json::json!({"content": "ok"}),
            10,
        );
        logger.log_error("something went wrong");
        logger.log_session_end(5, 50, 30.0, "finished", "test-session", false);

        let content = std::fs::read_to_string(logger.path()).unwrap();
        let lines: Vec<&str> = content.trim().lines().collect();
        assert_eq!(lines.len(), 7);

        // Each line should be valid JSON
        for line in &lines {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert!(v.get("event").is_some());
            assert!(v.get("timestamp").is_some());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_iteration_increments() {
        let dir = temp_dir();
        let mut logger = AgentLogger::new(&dir).unwrap();
        logger.log_llm_request(
            1,
            "bootstrap",
            &["read_file".to_string()],
            "bootstrap",
            &RequestPrefixLog::default(),
        );
        logger.log_llm_request(
            2,
            "promoted",
            &["read_file".to_string()],
            "promoted",
            &RequestPrefixLog::default(),
        );

        let content = std::fs::read_to_string(logger.path()).unwrap();
        let lines: Vec<&str> = content.trim().lines().collect();
        let v1: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        let v2: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(v1["iteration"], 1);
        assert_eq!(v2["iteration"], 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_content_full_and_thinking() {
        let dir = temp_dir();
        let mut logger = AgentLogger::new(&dir).unwrap();
        let long_content = "x".repeat(1000);
        let thinking = "Let me think about this...";
        logger.log_llm_request(
            1,
            "promoted",
            &["read_file".to_string()],
            "current",
            &RequestPrefixLog::default(),
        );
        logger.log_llm_response(
            false,
            0,
            Some(&long_content),
            Some(thinking),
            50,
            &LlmUsageLog {
                prompt_tokens: Some(1000),
                completion_tokens: Some(20),
                prompt_cache_hit_tokens: Some(800),
                prompt_cache_miss_tokens: Some(200),
                hit_rate: Some(0.8),
                gap_since_prev_s: Some(12.5),
                diagnosis: Some("likely_stable_prefix".to_string()),
            },
        );

        let content = std::fs::read_to_string(logger.path()).unwrap();
        let lines: Vec<&str> = content.trim().lines().collect();
        let v: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        // Full content, no truncation
        let logged_content = v["content"].as_str().unwrap();
        assert_eq!(logged_content.len(), 1000);
        // Thinking content is present
        let logged_thinking = v["thinking_content"].as_str().unwrap();
        assert_eq!(logged_thinking, thinking);
        assert_eq!(v["prompt_tokens"], 1000);
        assert_eq!(v["prompt_cache_hit_tokens"], 800);
        assert_eq!(v["prompt_cache_miss_tokens"], 200);
        assert!((v["hit_rate"].as_f64().unwrap() - 0.8).abs() < 1e-9);
        assert_eq!(v["diagnosis"], "likely_stable_prefix");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
