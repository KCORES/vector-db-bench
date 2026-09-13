use std::fmt;
use std::str::FromStr;

pub const DEFAULT_USER_MESSAGE: &str = "Begin. Read the project files and start implementing.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalMode {
    Default,
    ContinuousOpt,
    IvfPq,
    Hnsw,
    FailureRecovery,
    BestPractices,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinueContextMode {
    Fresh,
    Full,
}

impl ContinueContextMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Full => "full",
        }
    }
}

impl fmt::Display for ContinueContextMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ContinueContextMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fresh" => Ok(Self::Fresh),
            "full" => Ok(Self::Full),
            other => Err(format!(
                "unknown continuation context mode '{other}'; expected fresh or full"
            )),
        }
    }
}

impl EvalMode {
    pub const ALL_NAMES: [&'static str; 6] = [
        "default",
        "continuous-opt",
        "ivfpq",
        "hnsw",
        "failure-recovery",
        "best-practices",
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::ContinuousOpt => "continuous-opt",
            Self::IvfPq => "ivfpq",
            Self::Hnsw => "hnsw",
            Self::FailureRecovery => "failure-recovery",
            Self::BestPractices => "best-practices",
        }
    }

    pub fn overlay(self) -> &'static str {
        match self {
            Self::Default => "",
            Self::ContinuousOpt => {
                include_str!("../eval_modes/continuous-opt.txt")
            }
            Self::IvfPq => include_str!("../eval_modes/ivfpq.txt"),
            Self::Hnsw => include_str!("../eval_modes/hnsw.txt"),
            Self::FailureRecovery => {
                include_str!("../eval_modes/failure-recovery.txt")
            }
            Self::BestPractices => {
                include_str!("../eval_modes/best-practices.txt")
            }
        }
    }

    pub fn initial_user_message(self) -> String {
        if self == Self::Default {
            return DEFAULT_USER_MESSAGE.to_string();
        }
        format!("{}\n\n{}", DEFAULT_USER_MESSAGE, self.overlay().trim())
    }

    pub fn continuation_user_message(self, parent_summary: &str) -> String {
        let mut message = String::from(
            "Continue optimizing this implementation as a new validation phase. \
             You have a fresh tool-call budget. Treat the inherited implementation \
             as a checkpoint, preserve its best known working state, and verify \
             changes with the available tools.",
        );
        if !parent_summary.trim().is_empty() {
            message.push_str("\n\nInherited result:\n");
            message.push_str(parent_summary.trim());
        }
        if !self.overlay().trim().is_empty() {
            message.push_str("\n\n");
            message.push_str(self.overlay().trim());
        }
        message
    }
}

impl fmt::Display for EvalMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EvalMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "default" => Ok(Self::Default),
            "continuous-opt" => Ok(Self::ContinuousOpt),
            "ivfpq" => Ok(Self::IvfPq),
            "hnsw" => Ok(Self::Hnsw),
            "failure-recovery" => Ok(Self::FailureRecovery),
            "best-practices" => Ok(Self::BestPractices),
            other => Err(format!(
                "unknown eval mode '{other}'; expected one of: {}",
                Self::ALL_NAMES.join(", ")
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_message_is_byte_for_byte_compatible() {
        assert_eq!(
            EvalMode::Default.initial_user_message(),
            DEFAULT_USER_MESSAGE
        );
    }

    #[test]
    fn all_registered_modes_parse() {
        for name in EvalMode::ALL_NAMES {
            assert_eq!(name.parse::<EvalMode>().unwrap().as_str(), name);
        }
    }

    #[test]
    fn unknown_mode_is_rejected() {
        let error = "custom-file".parse::<EvalMode>().unwrap_err();
        assert!(error.contains("unknown eval mode"));
    }

    #[test]
    fn continuation_context_modes_parse() {
        assert_eq!(
            "fresh".parse::<ContinueContextMode>().unwrap(),
            ContinueContextMode::Fresh
        );
        assert_eq!(
            "full".parse::<ContinueContextMode>().unwrap(),
            ContinueContextMode::Full
        );
        assert!("summary".parse::<ContinueContextMode>().is_err());
    }

    #[test]
    fn overlays_express_expected_constraints() {
        assert!(EvalMode::ContinuousOpt
            .overlay()
            .contains("two consecutive"));
        assert!(EvalMode::IvfPq.overlay().contains("ADC"));
        assert!(EvalMode::Hnsw.overlay().contains("diversity"));
        assert!(EvalMode::FailureRecovery.overlay().contains("retry"));
        assert!(EvalMode::BestPractices.overlay().contains("finish"));
    }

    #[test]
    fn continuation_includes_parent_summary_and_overlay() {
        let message = EvalMode::Hnsw.continuation_user_message("QPS: 100");
        assert!(message.contains("QPS: 100"));
        assert!(message.contains("HNSW"));
    }
}
