// Prompt-cache observation and prefix-stability helpers.
//
// DeepSeek reports cache hits in usage.prompt_cache_hit_tokens /
// prompt_cache_miss_tokens. OpenAI-compatible gateways may instead put the
// hit count in usage.prompt_tokens_details.cached_tokens.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;

/// Requests at least this many seconds after the previous response are
/// grouped as "long gap" in eval_log summaries.
pub const LONG_GAP_SECS: f64 = 120.0;

/// OpenRouter caps `session_id` at 256 characters.
pub const SESSION_ID_MAX_LEN: usize = 256;

/// Case-insensitive substrings in MODEL_ID that enable Anthropic cache_control.
pub const ANTHROPIC_MODEL_KEYWORDS: &[&str] =
    &["anthropic", "claude", "sonnet", "fable", "opus", "haiku"];

/// True when the API model id looks like an Anthropic / Claude model.
pub fn is_anthropic_model(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    ANTHROPIC_MODEL_KEYWORDS
        .iter()
        .any(|keyword| lower.contains(keyword))
}

pub fn truncate_session_id(raw: &str) -> String {
    raw.chars().take(SESSION_ID_MAX_LEN).collect()
}

/// Resolve a stable session id: explicit CLI/env > resumed value > work_dir name.
pub fn resolve_session_id(cli: Option<&str>, work_dir: &Path, resumed: Option<&str>) -> String {
    if let Some(value) = cli.map(str::trim).filter(|value| !value.is_empty()) {
        return truncate_session_id(value);
    }
    if let Some(value) = resumed.map(str::trim).filter(|value| !value.is_empty()) {
        return truncate_session_id(value);
    }
    let from_dir = work_dir
        .file_name()
        .and_then(|name| name.to_str())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or("vector-db-bench");
    truncate_session_id(from_dir)
}

/// OpenRouter / Anthropic automatic cache breakpoint (5-minute ephemeral TTL).
pub fn cache_control_value() -> Value {
    serde_json::json!({ "type": "ephemeral" })
}

/// Insert gateway-only fields. Does not change model-visible messages.
pub fn apply_gateway_extra(
    extra: &mut BTreeMap<String, Value>,
    session_id: &str,
    session_id_enabled: bool,
    cache_control_enabled: bool,
) {
    if session_id_enabled {
        extra.insert("session_id".to_string(), Value::String(session_id.to_string()));
    }
    if cache_control_enabled {
        extra.insert("cache_control".to_string(), cache_control_value());
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: Option<u64>,
}

/// Token usage from a Chat Completions response. Missing fields stay null.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TokenUsage {
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub completion_tokens: Option<u64>,
    #[serde(default)]
    pub prompt_cache_hit_tokens: Option<u64>,
    #[serde(default)]
    pub prompt_cache_miss_tokens: Option<u64>,
    #[serde(default)]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

impl TokenUsage {
    /// DeepSeek official hit count, falling back to OpenAI cached_tokens.
    pub fn cache_hit_tokens(&self) -> Option<u64> {
        self.prompt_cache_hit_tokens.or_else(|| {
            self.prompt_tokens_details
                .as_ref()
                .and_then(|details| details.cached_tokens)
        })
    }

    pub fn cache_miss_tokens(&self) -> Option<u64> {
        if let Some(miss) = self.prompt_cache_miss_tokens {
            return Some(miss);
        }
        match (self.prompt_tokens, self.cache_hit_tokens()) {
            (Some(prompt), Some(hit)) if prompt >= hit => Some(prompt - hit),
            _ => None,
        }
    }

    pub fn hit_rate(&self) -> Option<f64> {
        let hit = self.cache_hit_tokens()?;
        let prompt = self.prompt_tokens.or_else(|| {
            let miss = self.cache_miss_tokens()?;
            Some(hit + miss)
        })?;
        if prompt == 0 {
            None
        } else {
            Some(hit as f64 / prompt as f64)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PrefixSnapshot {
    pub message_count: usize,
    pub messages_sha256: String,
    pub tools_sha256: String,
    pub extra_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PrefixCheck {
    pub snapshot: PrefixSnapshot,
    /// True when current messages[0..prev_len] serialize identically to the
    /// previous request's messages. None on the first request.
    pub prefix_match_prev: Option<bool>,
    /// True when the tools JSON is byte-identical to the previous request.
    pub tools_match_prev: Option<bool>,
    /// True when extra_body JSON is byte-identical to the previous request.
    pub extra_match_prev: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CacheSample {
    pub iteration: u32,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub prompt_cache_hit_tokens: Option<u64>,
    pub prompt_cache_miss_tokens: Option<u64>,
    pub hit_rate: Option<f64>,
    pub gap_since_prev_s: Option<f64>,
    pub messages_sha256: String,
    pub tools_sha256: String,
    pub extra_sha256: String,
    pub prefix_match_prev: Option<bool>,
    pub tools_match_prev: Option<bool>,
    pub extra_match_prev: Option<bool>,
    /// Automatic label for the next analysis pass.
    pub diagnosis: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheStats {
    pub samples: Vec<CacheSample>,
    #[serde(default)]
    pub last_prefix: Option<PrefixSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GapBucket {
    pub requests: u64,
    pub hit_tokens: u64,
    pub miss_tokens: u64,
    pub prompt_tokens: u64,
    pub hit_rate: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CacheSummary {
    pub cache_hit_tokens_total: u64,
    pub cache_miss_tokens_total: u64,
    pub prompt_tokens_total: u64,
    pub cache_hit_rate: Option<f64>,
    pub samples_with_usage: u64,
    pub prefix_mismatch_count: u64,
    pub tools_mismatch_count: u64,
    pub long_gap_threshold_s: f64,
    pub short_gap: GapBucket,
    pub long_gap: GapBucket,
    pub per_request: Vec<CacheSample>,
}

impl CacheStats {
    pub fn record(&mut self, sample: CacheSample, snapshot: PrefixSnapshot) {
        self.last_prefix = Some(snapshot);
        self.samples.push(sample);
    }

    pub fn summarize(&self) -> CacheSummary {
        summarize_samples(&self.samples)
    }
}

pub fn stable_json_sha256<T: Serialize + ?Sized>(value: &T) -> String {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    format!("{:x}", Sha256::digest(&bytes))
}

pub fn check_prefix(
    prev: Option<&PrefixSnapshot>,
    message_count: usize,
    messages_sha256: String,
    tools_sha256: String,
    extra_sha256: String,
    current_prefix_of_prev_sha256: Option<String>,
) -> PrefixCheck {
    let snapshot = PrefixSnapshot {
        message_count,
        messages_sha256,
        tools_sha256,
        extra_sha256,
    };
    let (prefix_match_prev, tools_match_prev, extra_match_prev) = match prev {
        Some(prev) => {
            let prefix_match = current_prefix_of_prev_sha256
                .as_deref()
                .map(|sha| sha == prev.messages_sha256)
                .unwrap_or(false);
            (
                Some(prefix_match),
                Some(snapshot.tools_sha256 == prev.tools_sha256),
                Some(snapshot.extra_sha256 == prev.extra_sha256),
            )
        }
        None => (None, None, None),
    };
    PrefixCheck {
        snapshot,
        prefix_match_prev,
        tools_match_prev,
        extra_match_prev,
    }
}

/// Hash of `messages[0..prev_len]` when current is at least that long.
pub fn messages_prefix_sha256<T: Serialize>(messages: &[T], prev_len: usize) -> Option<String> {
    if messages.len() < prev_len {
        return None;
    }
    Some(stable_json_sha256(&messages[..prev_len]))
}

pub fn diagnose_sample(
    is_first: bool,
    prefix_match_prev: Option<bool>,
    tools_match_prev: Option<bool>,
    hit_rate: Option<f64>,
    gap_since_prev_s: Option<f64>,
) -> String {
    if prefix_match_prev == Some(false) {
        return "prefix_mismatch".to_string();
    }
    if tools_match_prev == Some(false) {
        return "tools_mismatch".to_string();
    }
    if is_first {
        return "first_request".to_string();
    }
    let Some(rate) = hit_rate else {
        return "no_usage".to_string();
    };
    let long_gap = gap_since_prev_s
        .map(|gap| gap >= LONG_GAP_SECS)
        .unwrap_or(false);
    if long_gap && rate < 0.2 {
        return "likely_full_prefix_miss".to_string();
    }
    if rate >= 0.8 {
        return "likely_stable_prefix".to_string();
    }
    if rate < 0.2 {
        return "likely_prefix_break".to_string();
    }
    "suffix_miss".to_string()
}

pub fn summarize_samples(samples: &[CacheSample]) -> CacheSummary {
    let mut hit_total = 0u64;
    let mut miss_total = 0u64;
    let mut prompt_total = 0u64;
    let mut with_usage = 0u64;
    let mut prefix_mismatch = 0u64;
    let mut tools_mismatch = 0u64;
    let mut short = GapBucket {
        requests: 0,
        hit_tokens: 0,
        miss_tokens: 0,
        prompt_tokens: 0,
        hit_rate: None,
    };
    let mut long = short.clone();

    for sample in samples {
        if sample.prefix_match_prev == Some(false) {
            prefix_mismatch += 1;
        }
        if sample.tools_match_prev == Some(false) {
            tools_mismatch += 1;
        }
        let (Some(hit), Some(miss)) = (sample.prompt_cache_hit_tokens, sample.prompt_cache_miss_tokens)
        else {
            continue;
        };
        let prompt = sample.prompt_tokens.unwrap_or(hit + miss);
        with_usage += 1;
        hit_total += hit;
        miss_total += miss;
        prompt_total += prompt;

        let bucket = if sample
            .gap_since_prev_s
            .map(|gap| gap >= LONG_GAP_SECS)
            .unwrap_or(false)
        {
            &mut long
        } else {
            &mut short
        };
        bucket.requests += 1;
        bucket.hit_tokens += hit;
        bucket.miss_tokens += miss;
        bucket.prompt_tokens += prompt;
    }

    fn finish_bucket(bucket: &mut GapBucket) {
        bucket.hit_rate = if bucket.prompt_tokens == 0 {
            None
        } else {
            Some(bucket.hit_tokens as f64 / bucket.prompt_tokens as f64)
        };
    }
    finish_bucket(&mut short);
    finish_bucket(&mut long);

    CacheSummary {
        cache_hit_tokens_total: hit_total,
        cache_miss_tokens_total: miss_total,
        prompt_tokens_total: prompt_total,
        cache_hit_rate: if prompt_total == 0 {
            None
        } else {
            Some(hit_total as f64 / prompt_total as f64)
        },
        samples_with_usage: with_usage,
        prefix_mismatch_count: prefix_mismatch,
        tools_mismatch_count: tools_mismatch,
        long_gap_threshold_s: LONG_GAP_SECS,
        short_gap: short,
        long_gap: long,
        per_request: samples.to_vec(),
    }
}

pub fn build_sample(
    iteration: u32,
    usage: Option<&TokenUsage>,
    gap_since_prev_s: Option<f64>,
    prefix: &PrefixCheck,
) -> CacheSample {
    let is_first = prefix.prefix_match_prev.is_none();
    let hit = usage.and_then(TokenUsage::cache_hit_tokens);
    let miss = usage.and_then(TokenUsage::cache_miss_tokens);
    let hit_rate = usage.and_then(TokenUsage::hit_rate);
    CacheSample {
        iteration,
        prompt_tokens: usage.and_then(|u| u.prompt_tokens),
        completion_tokens: usage.and_then(|u| u.completion_tokens),
        prompt_cache_hit_tokens: hit,
        prompt_cache_miss_tokens: miss,
        hit_rate,
        gap_since_prev_s,
        messages_sha256: prefix.snapshot.messages_sha256.clone(),
        tools_sha256: prefix.snapshot.tools_sha256.clone(),
        extra_sha256: prefix.snapshot.extra_sha256.clone(),
        prefix_match_prev: prefix.prefix_match_prev,
        tools_match_prev: prefix.tools_match_prev,
        extra_match_prev: prefix.extra_match_prev,
        diagnosis: diagnose_sample(
            is_first,
            prefix.prefix_match_prev,
            prefix.tools_match_prev,
            hit_rate,
            gap_since_prev_s,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn deepseek_usage_fields_round_trip() {
        let json = r#"{
            "prompt_tokens": 1000,
            "completion_tokens": 20,
            "prompt_cache_hit_tokens": 800,
            "prompt_cache_miss_tokens": 200
        }"#;
        let usage: TokenUsage = serde_json::from_str(json).unwrap();
        assert_eq!(usage.cache_hit_tokens(), Some(800));
        assert_eq!(usage.cache_miss_tokens(), Some(200));
        assert!((usage.hit_rate().unwrap() - 0.8).abs() < 1e-9);
    }

    #[test]
    fn openai_cached_tokens_fallback() {
        let json = r#"{
            "prompt_tokens": 500,
            "completion_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 400}
        }"#;
        let usage: TokenUsage = serde_json::from_str(json).unwrap();
        assert_eq!(usage.cache_hit_tokens(), Some(400));
        assert_eq!(usage.cache_miss_tokens(), Some(100));
    }

    #[test]
    fn missing_usage_stays_none() {
        let usage: TokenUsage = serde_json::from_str("{}").unwrap();
        assert!(usage.cache_hit_tokens().is_none());
        assert!(usage.hit_rate().is_none());
    }

    #[test]
    fn btree_extra_body_is_byte_stable() {
        let mut a = BTreeMap::new();
        a.insert("thinking".to_string(), serde_json::json!({"type": "enabled"}));
        a.insert("reasoning_effort".to_string(), serde_json::json!("max"));
        let mut b = BTreeMap::new();
        b.insert("reasoning_effort".to_string(), serde_json::json!("max"));
        b.insert("thinking".to_string(), serde_json::json!({"type": "enabled"}));
        assert_eq!(stable_json_sha256(&a), stable_json_sha256(&b));
        let json = serde_json::to_string(&a).unwrap();
        assert!(json.find("reasoning_effort").unwrap() < json.find("thinking").unwrap());
    }

    #[test]
    fn prefix_match_detects_append_only_history() {
        let messages_v1 = vec!["system", "user"];
        let snap1 = PrefixSnapshot {
            message_count: 2,
            messages_sha256: stable_json_sha256(&messages_v1),
            tools_sha256: "tools-a".to_string(),
            extra_sha256: "extra-a".to_string(),
        };
        let messages_v2 = vec!["system", "user", "assistant", "tool"];
        let check = check_prefix(
            Some(&snap1),
            4,
            stable_json_sha256(&messages_v2),
            "tools-a".to_string(),
            "extra-a".to_string(),
            messages_prefix_sha256(&messages_v2, snap1.message_count),
        );
        assert_eq!(check.prefix_match_prev, Some(true));
        assert_eq!(check.tools_match_prev, Some(true));
    }

    #[test]
    fn prefix_mismatch_when_early_message_changes() {
        let prev_messages = vec!["system-a", "user"];
        let snap = PrefixSnapshot {
            message_count: 2,
            messages_sha256: stable_json_sha256(&prev_messages),
            tools_sha256: "tools-a".to_string(),
            extra_sha256: "extra-a".to_string(),
        };
        let current = vec!["system-b", "user", "assistant"];
        let check = check_prefix(
            Some(&snap),
            3,
            stable_json_sha256(&current),
            "tools-a".to_string(),
            "extra-a".to_string(),
            messages_prefix_sha256(&current, snap.message_count),
        );
        assert_eq!(check.prefix_match_prev, Some(false));
        assert_eq!(
            diagnose_sample(false, check.prefix_match_prev, check.tools_match_prev, Some(0.0), Some(1.0)),
            "prefix_mismatch"
        );
    }

    #[test]
    fn anthropic_model_detection() {
        assert!(is_anthropic_model("anthropic/claude-fable-5"));
        assert!(is_anthropic_model("Claude-Sonnet"));
        assert!(is_anthropic_model("openai/anthropic-proxy"));
        assert!(!is_anthropic_model("openai/gpt-5.4-pro"));
        assert!(!is_anthropic_model("deepseek-v4.1-flash"));
    }

    #[test]
    fn resolve_session_id_prefers_cli_then_resume_then_dir() {
        let dir = Path::new("/tmp/deepseek-v4.1-flash(max)-turn-1");
        assert_eq!(
            resolve_session_id(Some("cli-id"), dir, Some("resumed-id")),
            "cli-id"
        );
        assert_eq!(
            resolve_session_id(Some("  "), dir, Some("resumed-id")),
            "resumed-id"
        );
        assert_eq!(
            resolve_session_id(None, dir, None),
            "deepseek-v4.1-flash(max)-turn-1"
        );
        let long = "x".repeat(300);
        assert_eq!(resolve_session_id(Some(&long), dir, None).chars().count(), 256);
    }

    #[test]
    fn apply_gateway_extra_is_byte_stable() {
        let mut extra = BTreeMap::new();
        apply_gateway_extra(&mut extra, "run-1", true, true);
        let json = serde_json::to_string(&extra).unwrap();
        assert!(json.contains("\"session_id\":\"run-1\""));
        assert!(json.find("cache_control").unwrap() < json.find("session_id").unwrap());
        assert_eq!(extra["cache_control"], cache_control_value());

        let mut omitted = BTreeMap::new();
        apply_gateway_extra(&mut omitted, "run-1", false, true);
        assert!(omitted.get("session_id").is_none());
        assert_eq!(omitted["cache_control"], cache_control_value());
    }

    #[test]
    fn diagnose_long_gap_full_miss() {
        assert_eq!(
            diagnose_sample(false, Some(true), Some(true), Some(0.05), Some(530.0)),
            "likely_full_prefix_miss"
        );
        assert_eq!(
            diagnose_sample(false, Some(true), Some(true), Some(0.92), Some(30.0)),
            "likely_stable_prefix"
        );
        assert_eq!(
            diagnose_sample(false, Some(true), Some(true), Some(0.55), Some(40.0)),
            "suffix_miss"
        );
    }

    #[test]
    fn summarize_groups_short_and_long_gaps() {
        let samples = vec![
            sample(1, 0, 100, None, None, None, "first_request"),
            sample(2, 800, 200, Some(0.8), Some(20.0), Some(true), "likely_stable_prefix"),
            sample(3, 50, 950, Some(0.05), Some(500.0), Some(true), "likely_full_prefix_miss"),
        ];
        let summary = summarize_samples(&samples);
        assert_eq!(summary.cache_hit_tokens_total, 850);
        assert_eq!(summary.cache_miss_tokens_total, 1250);
        assert_eq!(summary.short_gap.requests, 2);
        assert_eq!(summary.short_gap.hit_tokens, 800);
        assert_eq!(summary.long_gap.requests, 1);
        assert_eq!(summary.long_gap.miss_tokens, 950);
        assert_eq!(summary.long_gap_threshold_s, 120.0);
    }

    fn sample(
        iteration: u32,
        hit: u64,
        miss: u64,
        hit_rate: Option<f64>,
        gap: Option<f64>,
        prefix_match: Option<bool>,
        diagnosis: &str,
    ) -> CacheSample {
        CacheSample {
            iteration,
            prompt_tokens: Some(hit + miss),
            completion_tokens: Some(10),
            prompt_cache_hit_tokens: Some(hit),
            prompt_cache_miss_tokens: Some(miss),
            hit_rate,
            gap_since_prev_s: gap,
            messages_sha256: "m".to_string(),
            tools_sha256: "t".to_string(),
            extra_sha256: "e".to_string(),
            prefix_match_prev: prefix_match,
            tools_match_prev: Some(true),
            extra_match_prev: Some(true),
            diagnosis: diagnosis.to_string(),
        }
    }
}
