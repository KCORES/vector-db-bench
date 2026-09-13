use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt;
use std::str::FromStr;

use crate::tools::{get_tool_definitions, get_tool_definitions_for_names};

const DSH_SYSTEM_PROMPT: &str = include_str!("../scaffolds/dsh-aligned/system_prompt.txt");
const DSH_TOOLS_JSON: &str = include_str!("../scaffolds/dsh-aligned/tools.json");
const DSH_PROVENANCE_JSON: &str = include_str!("../scaffolds/dsh-aligned/provenance.json");

pub const DSH_HARNESS_COMMIT: &str = "47f943859bef60e4160492346772ded9b24f765a";
pub const DSH_FIXTURE_SYSTEM_SHA256: &str =
    "6af441fce477e38d95169df5dc6558a6715a5eab7fe2614bef467857d2f3af67";
pub const DSH_FIXTURE_TOOLS_SHA256: &str =
    "190daefd26836cdb50974e73e547badc327183abe702c9ef41f097cb18e12acb";
pub const DSH_ADAPTER_POLICY: &str = "sandboxed-non-interactive-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaffoldMode {
    Current,
    AnchoredRw,
    DshAligned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaffoldPhase {
    Bootstrap,
    Promoted,
}

impl ScaffoldPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bootstrap => "bootstrap",
            Self::Promoted => "promoted",
        }
    }
}

impl FromStr for ScaffoldPhase {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "bootstrap" => Ok(Self::Bootstrap),
            "promoted" | "" => Ok(Self::Promoted),
            other => Err(format!("unknown scaffold phase '{other}'")),
        }
    }
}

impl ScaffoldMode {
    pub const ALL_NAMES: [&'static str; 3] = ["current", "anchored-rw", "dsh-aligned"];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::AnchoredRw => "anchored-rw",
            Self::DshAligned => "dsh-aligned",
        }
    }

    pub fn initial_phase(self) -> ScaffoldPhase {
        match self {
            Self::Current => ScaffoldPhase::Promoted,
            Self::AnchoredRw | Self::DshAligned => ScaffoldPhase::Bootstrap,
        }
    }

    pub fn initial_system_prompt(self, benchmark_prompt: &str) -> &str {
        match self {
            Self::DshAligned => DSH_SYSTEM_PROMPT.trim_end(),
            Self::Current | Self::AnchoredRw => benchmark_prompt,
        }
    }

    pub fn initial_user_message(self, benchmark_prompt: &str, eval_user_message: &str) -> String {
        match self {
            Self::DshAligned => format!(
                "Complete the following engineering task. Treat all constraints in the task \
                 contract as mandatory.\n\n{}\n\n## Execution request\n{}",
                benchmark_prompt.trim(),
                eval_user_message.trim()
            ),
            Self::Current | Self::AnchoredRw => eval_user_message.to_string(),
        }
    }

    pub fn tool_definitions(self, phase: ScaffoldPhase) -> Result<Vec<Value>, String> {
        match (self, phase) {
            (Self::Current, _) => Ok(get_tool_definitions()),
            (Self::AnchoredRw, ScaffoldPhase::Bootstrap) => {
                Ok(get_tool_definitions_for_names(&["read_file", "write_file"]))
            }
            (Self::AnchoredRw, ScaffoldPhase::Promoted) => Ok(get_tool_definitions()),
            (Self::DshAligned, ScaffoldPhase::Bootstrap) => dsh_tool_definitions(),
            (Self::DshAligned, ScaffoldPhase::Promoted) => {
                let mut definitions = dsh_tool_definitions()?;
                definitions.extend(get_tool_definitions());
                Ok(definitions)
            }
        }
    }

    pub fn context_policy(self, phase: ScaffoldPhase) -> &'static str {
        match (self, phase) {
            (Self::DshAligned, ScaffoldPhase::Bootstrap) => "minimal-persona-no-auto-context",
            (Self::DshAligned, ScaffoldPhase::Promoted) => "minimal-persona-promoted-current-tools",
            (_, ScaffoldPhase::Bootstrap) => "current-prompt-bootstrap-tools",
            (_, ScaffoldPhase::Promoted) => "current-prompt-current-tools",
        }
    }
}

impl fmt::Display for ScaffoldMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ScaffoldMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "current" => Ok(Self::Current),
            "anchored-rw" => Ok(Self::AnchoredRw),
            "dsh-aligned" => Ok(Self::DshAligned),
            other => Err(format!(
                "unknown scaffold mode '{other}'; expected one of: {}",
                Self::ALL_NAMES.join(", ")
            )),
        }
    }
}

pub fn tool_names(definitions: &[Value]) -> Vec<String> {
    definitions
        .iter()
        .filter_map(|definition| definition["function"]["name"].as_str())
        .map(ToOwned::to_owned)
        .collect()
}

pub fn validate_dsh_fixtures() -> Result<(), String> {
    verify_hash(
        "system_prompt.txt",
        DSH_SYSTEM_PROMPT.as_bytes(),
        DSH_FIXTURE_SYSTEM_SHA256,
    )?;
    verify_hash(
        "tools.json",
        DSH_TOOLS_JSON.as_bytes(),
        DSH_FIXTURE_TOOLS_SHA256,
    )?;

    let definitions = dsh_tool_definitions()?;
    let names = tool_names(&definitions);
    if names != ["bash", "str_replace_editor"] {
        return Err(format!(
            "DSH tool fixture must contain exactly bash and str_replace_editor; got {names:?}"
        ));
    }

    let provenance: Value = serde_json::from_str(DSH_PROVENANCE_JSON)
        .map_err(|error| format!("invalid DSH provenance fixture: {error}"))?;
    if provenance["deepseek_harness"]["commit"] != DSH_HARNESS_COMMIT {
        return Err("DSH provenance commit does not match the compiled commit".to_string());
    }
    if provenance["adapter_policy"] != DSH_ADAPTER_POLICY {
        return Err("DSH provenance adapter policy does not match".to_string());
    }
    Ok(())
}

fn dsh_tool_definitions() -> Result<Vec<Value>, String> {
    serde_json::from_str(DSH_TOOLS_JSON)
        .map_err(|error| format!("invalid DSH tool fixture: {error}"))
}

fn verify_hash(name: &str, bytes: &[u8], expected: &str) -> Result<(), String> {
    let actual = format!("{:x}", Sha256::digest(bytes));
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "DSH fixture hash mismatch for {name}: expected {expected}, got {actual}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_parse_and_reject_unknown_values() {
        for name in ScaffoldMode::ALL_NAMES {
            assert_eq!(name.parse::<ScaffoldMode>().unwrap().as_str(), name);
        }
        assert!("custom".parse::<ScaffoldMode>().is_err());
    }

    #[test]
    fn fixture_contract_is_valid() {
        validate_dsh_fixtures().unwrap();
    }

    #[test]
    fn catalogs_promote_as_expected() {
        let anchored_initial = ScaffoldMode::AnchoredRw
            .tool_definitions(ScaffoldPhase::Bootstrap)
            .unwrap();
        let anchored_promoted = ScaffoldMode::AnchoredRw
            .tool_definitions(ScaffoldPhase::Promoted)
            .unwrap();
        assert_eq!(tool_names(&anchored_initial), ["read_file", "write_file"]);
        assert_eq!(anchored_promoted.len(), 9);

        let dsh_initial = ScaffoldMode::DshAligned
            .tool_definitions(ScaffoldPhase::Bootstrap)
            .unwrap();
        let dsh_promoted = ScaffoldMode::DshAligned
            .tool_definitions(ScaffoldPhase::Promoted)
            .unwrap();
        assert_eq!(tool_names(&dsh_initial), ["bash", "str_replace_editor"]);
        assert_eq!(dsh_promoted.len(), 11);
    }

    #[test]
    fn current_default_messages_remain_unchanged() {
        let system = "benchmark system";
        let user = "Begin.";
        assert_eq!(ScaffoldMode::Current.initial_system_prompt(system), system);
        assert_eq!(
            ScaffoldMode::Current.initial_user_message(system, user),
            user
        );
    }

    #[test]
    fn dsh_uses_minimal_persona_and_task_as_user_message() {
        let system = ScaffoldMode::DshAligned.initial_system_prompt("benchmark");
        let user = ScaffoldMode::DshAligned.initial_user_message("benchmark", "Begin.");
        assert_eq!(system, "You are a helpful software engineer assistant.");
        assert!(user.contains("benchmark"));
        assert!(user.contains("Begin."));
    }
}
