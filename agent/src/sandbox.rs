// 沙箱环境管理 - 文件操作、命令执行、权限控制

use crate::tools::ToolResult;
use std::fs;
use std::path::{Component, Path, PathBuf};
use tokio::process::Command;
use tokio::time::{timeout, Duration};

/// Allowed root paths for file access.
/// The model can only read/write/list within these prefixes.
/// `Cargo.toml` is additionally allowed for reading (but not writing).
const ALLOWED_PREFIXES: &[&str] = &["src/"];

/// Paths that are writable outside of the normal `src/` scope.
const EXTRA_WRITABLE: &[&str] = &["Cargo.toml"];

/// Paths that are readable outside of the normal `src/` scope.
const EXTRA_READABLE: &[&str] = &["Cargo.toml", "benchmarks/", "profiling/"];

/// Check whether a path is within the allowed `src/` scope.
/// Normalizes `./`, `\`, and rejects `..` traversal.
fn is_allowed_path(path: &str) -> bool {
    let normalized = path.replace('\\', "/");
    let normalized = normalized.trim_start_matches("./");

    // Reject any parent-directory traversal
    if normalized.contains("..") {
        return false;
    }

    // Check against allowed prefixes
    for prefix in ALLOWED_PREFIXES {
        if normalized.starts_with(prefix) || normalized == prefix.trim_end_matches('/') {
            return true;
        }
    }

    false
}

/// Check whether a path is allowed for reading.
/// Same as `is_allowed_path` but also permits `Cargo.toml`.
fn is_read_allowed(path: &str) -> bool {
    if is_allowed_path(path) {
        return true;
    }
    let normalized = path.replace('\\', "/");
    let normalized = normalized.trim_start_matches("./");
    for &extra in EXTRA_READABLE {
        if extra.ends_with('/') {
            if normalized.starts_with(extra) || normalized == extra.trim_end_matches('/') {
                return true;
            }
        } else if normalized == extra {
            return true;
        }
    }
    false
}

/// Readonly paths that the model is not allowed to modify.
/// Paths ending with '/' protect the entire directory.
const READONLY_PATHS: &[&str] = &[
    "src/main.rs",
    "src/api.rs",
    "benchmark/",
    "scripts/load_data.py",
];

/// Check whether a given path is readonly.
pub fn is_readonly(path: &str) -> bool {
    let normalized = path.replace('\\', "/");
    let normalized = normalized.trim_start_matches("./");
    for &ro in READONLY_PATHS {
        if ro.ends_with('/') {
            // Directory protection: any path under this prefix is readonly
            if normalized.starts_with(ro) || normalized == ro.trim_end_matches('/') {
                return true;
            }
        } else if normalized == ro {
            return true;
        }
    }
    false
}

/// Read a file relative to `base_dir` and return its content.
/// Only paths within `src/` (and `Cargo.toml`) are allowed.
pub fn read_file(base_dir: &Path, path: &str) -> ToolResult {
    if !is_read_allowed(path) {
        return ToolResult::Error {
            message: format!(
                "Access denied: '{}' is outside the allowed scope. You can only read files under src/ and Cargo.toml.",
                path
            ),
        };
    }
    let full_path = base_dir.join(path);
    match fs::read_to_string(&full_path) {
        Ok(content) => ToolResult::ReadFile { content },
        Err(e) => ToolResult::Error {
            message: format!("Failed to read file '{}': {}", path, e),
        },
    }
}

/// Write content to a file relative to `base_dir`.
/// Only paths within `src/` are allowed. Also checks the readonly list.
pub fn write_file(base_dir: &Path, path: &str, content: &str) -> ToolResult {
    let normalized = path.replace('\\', "/");
    let normalized = normalized.trim_start_matches("./");

    // Check if path is in the normal allowed scope or in extra writable list
    let writable = is_allowed_path(path) || EXTRA_WRITABLE.contains(&normalized);
    if !writable {
        return ToolResult::Error {
            message: format!(
                "Access denied: '{}' is outside the allowed scope. You can write files under src/ and Cargo.toml.",
                path
            ),
        };
    }

    if is_readonly(path) {
        return ToolResult::Error {
            message: format!("Permission denied: '{}' is read-only", path),
        };
    }

    let full_path = base_dir.join(path);

    // Create parent directories if needed
    if let Some(parent) = full_path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            return ToolResult::Error {
                message: format!("Failed to create directories for '{}': {}", path, e),
            };
        }
    }

    let bytes_written = content.len();
    match fs::write(&full_path, content) {
        Ok(()) => ToolResult::WriteFile {
            status: "ok".to_string(),
            bytes_written,
        },
        Err(e) => ToolResult::Error {
            message: format!("Failed to write file '{}': {}", path, e),
        },
    }
}

/// DSH-compatible editor adapter constrained to the existing benchmark scope.
#[allow(clippy::too_many_arguments)]
pub fn str_replace_editor(
    base_dir: &Path,
    command: &str,
    path: &str,
    file_text: Option<&str>,
    insert_line: Option<i64>,
    new_str: Option<&str>,
    old_str: Option<&str>,
    view_range: Option<&[i64]>,
) -> ToolResult {
    let relative = match adapter_relative_path(base_dir, path) {
        Ok(path) => path,
        Err(message) => return ToolResult::Error { message },
    };

    match command {
        "view" => editor_view(base_dir, &relative, view_range),
        "create" => {
            let full_path = base_dir.join(&relative);
            if full_path.exists() {
                return ToolResult::Error {
                    message: format!("File already exists: '{relative}'"),
                };
            }
            let Some(content) = file_text else {
                return ToolResult::Error {
                    message: "create requires 'file_text'".to_string(),
                };
            };
            write_file(base_dir, &relative, content)
        }
        "str_replace" => {
            let Some(old) = old_str else {
                return ToolResult::Error {
                    message: "str_replace requires 'old_str'".to_string(),
                };
            };
            let content = match read_allowed_text(base_dir, &relative) {
                Ok(content) => content,
                Err(message) => return ToolResult::Error { message },
            };
            let matches = content.match_indices(old).count();
            if matches != 1 {
                return ToolResult::Error {
                    message: format!(
                        "old_str must match exactly once in '{relative}'; found {matches} matches"
                    ),
                };
            }
            write_file(
                base_dir,
                &relative,
                &content.replacen(old, new_str.unwrap_or(""), 1),
            )
        }
        "insert" => {
            let Some(line) = insert_line else {
                return ToolResult::Error {
                    message: "insert requires 'insert_line'".to_string(),
                };
            };
            let Some(inserted) = new_str else {
                return ToolResult::Error {
                    message: "insert requires 'new_str'".to_string(),
                };
            };
            let content = match read_allowed_text(base_dir, &relative) {
                Ok(content) => content,
                Err(message) => return ToolResult::Error { message },
            };
            match insert_after_line(&content, line, inserted) {
                Ok(updated) => write_file(base_dir, &relative, &updated),
                Err(message) => ToolResult::Error { message },
            }
        }
        other => ToolResult::Error {
            message: format!(
                "Unknown editor command '{other}'; expected view, create, str_replace, or insert"
            ),
        },
    }
}

fn adapter_relative_path(base_dir: &Path, requested: &str) -> Result<String, String> {
    let requested_path = Path::new(requested);
    let relative: PathBuf = if requested_path.is_absolute() {
        requested_path
            .strip_prefix(base_dir)
            .map(Path::to_path_buf)
            .map_err(|_| {
                format!(
                    "Access denied: '{}' is outside the run workspace '{}'",
                    requested,
                    base_dir.display()
                )
            })?
    } else {
        requested_path.to_path_buf()
    };

    let mut normalized = PathBuf::new();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => normalized.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "Access denied: '{}' contains path traversal",
                    requested
                ));
            }
        }
    }
    let normalized = normalized.to_string_lossy().replace('\\', "/");
    if normalized.is_empty() || normalized == "." {
        Ok(".".to_string())
    } else {
        Ok(normalized)
    }
}

fn read_allowed_text(base_dir: &Path, relative: &str) -> Result<String, String> {
    if !is_read_allowed(relative) {
        return Err(format!(
            "Access denied: '{relative}' is outside the allowed read scope"
        ));
    }
    fs::read_to_string(base_dir.join(relative))
        .map_err(|error| format!("Failed to read file '{relative}': {error}"))
}

fn editor_view(base_dir: &Path, relative: &str, view_range: Option<&[i64]>) -> ToolResult {
    if relative == "." {
        return view_workspace_root(base_dir);
    }
    if !is_read_allowed(relative) {
        return ToolResult::Error {
            message: format!("Access denied: '{relative}' is outside the allowed read scope"),
        };
    }
    let full_path = base_dir.join(relative);
    if full_path.is_dir() {
        return view_directory(&full_path, relative);
    }
    let content = match fs::read_to_string(&full_path) {
        Ok(content) => content,
        Err(error) => {
            return ToolResult::Error {
                message: format!("Failed to read file '{relative}': {error}"),
            };
        }
    };
    let lines: Vec<&str> = content.lines().collect();
    let (start, end) = match view_range {
        None => (1usize, lines.len()),
        Some([start, end]) if *start >= 1 && (*end == -1 || *end >= *start) => {
            let end = if *end == -1 {
                lines.len()
            } else {
                (*end as usize).min(lines.len())
            };
            (*start as usize, end)
        }
        Some(_) => {
            return ToolResult::Error {
                message: "view_range must be [start, end], start >= 1, end >= start or -1"
                    .to_string(),
            };
        }
    };
    let numbered = if start > lines.len() {
        String::new()
    } else {
        lines[start - 1..end]
            .iter()
            .enumerate()
            .map(|(offset, line)| format!("{:>6}\t{}", start + offset, line))
            .collect::<Vec<_>>()
            .join("\n")
    };
    ToolResult::ReadFile { content: numbered }
}

fn view_workspace_root(base_dir: &Path) -> ToolResult {
    let mut entries = Vec::new();
    for name in ["Cargo.toml", "src", "benchmarks", "profiling"] {
        if base_dir.join(name).exists() {
            entries.push(name.to_string());
        }
    }
    ToolResult::ListFiles { files: entries }
}

fn view_directory(full_path: &Path, relative: &str) -> ToolResult {
    let mut files = Vec::new();
    let entries = match fs::read_dir(full_path) {
        Ok(entries) => entries,
        Err(error) => {
            return ToolResult::Error {
                message: format!("Failed to list directory '{relative}': {error}"),
            };
        }
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        files.push(name.clone());
        if entry.path().is_dir() {
            if let Ok(children) = fs::read_dir(entry.path()) {
                for child in children.flatten() {
                    let child_name = child.file_name().to_string_lossy().to_string();
                    if !child_name.starts_with('.') {
                        files.push(format!("{name}/{child_name}"));
                    }
                }
            }
        }
    }
    files.sort();
    ToolResult::ListFiles { files }
}

fn insert_after_line(content: &str, line: i64, inserted: &str) -> Result<String, String> {
    if line < 0 {
        return Err("insert_line must be zero or positive".to_string());
    }
    let mut lines: Vec<&str> = content.split('\n').collect();
    let index = line as usize;
    if index > lines.len() {
        return Err(format!(
            "insert_line {line} is past the file's {} lines",
            lines.len()
        ));
    }
    lines.insert(index, inserted);
    Ok(lines.join("\n"))
}

/// List files in a directory relative to `base_dir`.
/// Only paths within `src/` are allowed. Returns a sorted list of filenames.
pub fn list_files(base_dir: &Path, path: &str) -> ToolResult {
    if !is_read_allowed(path) {
        return ToolResult::Error {
            message: format!(
                "Access denied: '{}' is outside the allowed scope. You can list files under src/, benchmarks/, and profiling/.",
                path
            ),
        };
    }
    let full_path = base_dir.join(path);
    match fs::read_dir(&full_path) {
        Ok(entries) => {
            let mut files: Vec<String> = entries
                .filter_map(|entry| entry.ok())
                .filter_map(|entry| entry.file_name().into_string().ok())
                .collect();
            files.sort();
            ToolResult::ListFiles { files }
        }
        Err(e) => ToolResult::Error {
            message: format!("Failed to list directory '{}': {}", path, e),
        },
    }
}

/// Maximum bytes to keep from stdout/stderr to avoid blowing up context.
const OUTPUT_LIMIT: usize = 100 * 1024; // 100 KB

/// Truncate a string to at most `limit` bytes (on a char boundary) and append
/// a notice when truncation occurs.
fn truncate_output(s: String, limit: usize) -> String {
    if s.len() <= limit {
        return s;
    }
    // Find the last char boundary at or before `limit`
    let mut end = limit;
    while !s.is_char_boundary(end) && end > 0 {
        end -= 1;
    }
    let mut truncated = s[..end].to_string();
    truncated.push_str("\n... [truncated]");
    truncated
}

/// Execute a shell command inside `base_dir` with an optional timeout.
///
/// * Uses `sh -c` on unix and `cmd /C` on windows.
/// * Captures stdout, stderr, exit code and wall-clock duration.
/// * Kills the child process on timeout.
/// * Truncates stdout/stderr to 100 KB.
pub async fn run_command(base_dir: &Path, command: &str, timeout_secs: Option<u64>) -> ToolResult {
    let timeout_dur = Duration::from_secs(timeout_secs.unwrap_or(120));
    let start = std::time::Instant::now();

    #[cfg(unix)]
    let mut child = match Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(base_dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return ToolResult::Error {
                message: format!("Failed to spawn command: {}", e),
            };
        }
    };

    #[cfg(windows)]
    let mut child = match Command::new("cmd")
        .arg("/C")
        .arg(command)
        .current_dir(base_dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return ToolResult::Error {
                message: format!("Failed to spawn command: {}", e),
            };
        }
    };

    // Take stdout/stderr handles so we can still kill the child on timeout.
    let child_stdout = child.stdout.take();
    let child_stderr = child.stderr.take();

    match timeout(timeout_dur, child.wait()).await {
        Ok(Ok(status)) => {
            let duration_ms = start.elapsed().as_millis() as u64;
            let exit_code = status.code().unwrap_or(-1);

            let stdout_bytes = match child_stdout {
                Some(mut out) => {
                    let mut buf = Vec::new();
                    let _ = tokio::io::AsyncReadExt::read_to_end(&mut out, &mut buf).await;
                    buf
                }
                None => Vec::new(),
            };
            let stderr_bytes = match child_stderr {
                Some(mut err) => {
                    let mut buf = Vec::new();
                    let _ = tokio::io::AsyncReadExt::read_to_end(&mut err, &mut buf).await;
                    buf
                }
                None => Vec::new(),
            };

            let stdout = truncate_output(
                String::from_utf8_lossy(&stdout_bytes).into_owned(),
                OUTPUT_LIMIT,
            );
            let stderr = truncate_output(
                String::from_utf8_lossy(&stderr_bytes).into_owned(),
                OUTPUT_LIMIT,
            );

            ToolResult::RunCommand {
                exit_code,
                stdout,
                stderr,
                duration_ms,
            }
        }
        Ok(Err(e)) => ToolResult::Error {
            message: format!("Command execution error: {}", e),
        },
        Err(_) => {
            // Timeout – kill the child process
            let _ = child.kill().await;
            let duration_ms = start.elapsed().as_millis() as u64;
            ToolResult::Error {
                message: format!(
                    "Command timed out after {} seconds ({}ms elapsed)",
                    timeout_dur.as_secs(),
                    duration_ms
                ),
            }
        }
    }
}

/// Execute the DSH-aligned bash schema through a strict local-command adapter.
pub async fn run_dsh_bash(base_dir: &Path, command: &str, timeout_secs: Option<u64>) -> ToolResult {
    if let Err(message) = validate_dsh_bash_command(command) {
        return ToolResult::Error { message };
    }
    run_command(base_dir, command, timeout_secs).await
}

fn validate_dsh_bash_command(command: &str) -> Result<(), String> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return Err("bash command cannot be empty".to_string());
    }
    for marker in [
        "\n", "\r", ";", "&&", "||", "|", ">", "<", "`", "$(", "${", "&",
    ] {
        if trimmed.contains(marker) {
            return Err(format!(
                "bash adapter rejected shell control or expansion marker '{marker}'"
            ));
        }
    }

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    for token in &tokens {
        let unquoted = token.trim_matches(['\'', '"']);
        let path = unquoted.replace('\\', "/");
        if path == ".."
            || path.starts_with("../")
            || path.contains("/../")
            || path.starts_with('/')
            || path.starts_with('~')
            || (path.len() >= 2 && path.as_bytes()[1] == b':')
        {
            return Err(format!(
                "bash adapter rejected path outside the run workspace: '{unquoted}'"
            ));
        }
    }

    match tokens[0] {
        "pwd" | "ls" | "rg" | "wc" | "stat" | "file" => Ok(()),
        "cargo" => match tokens.get(1).copied() {
            Some("build" | "check" | "test" | "fmt" | "clippy") => Ok(()),
            _ => Err(
                "bash adapter allows only cargo build/check/test/fmt/clippy".to_string(),
            ),
        },
        "git" => match tokens.get(1).copied() {
            Some("status" | "diff") => Ok(()),
            _ => Err("bash adapter allows only git status/diff".to_string()),
        },
        other => Err(format!(
            "bash adapter rejected command '{other}'; use workspace inspection or Rust verification commands"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // ─── is_allowed_path / is_read_allowed tests ─────────────────────────────

    #[test]
    fn test_is_allowed_path_src_files() {
        assert!(is_allowed_path("src/db.rs"));
        assert!(is_allowed_path("src/distance.rs"));
        assert!(is_allowed_path("src/sub/mod.rs"));
        assert!(is_allowed_path("src"));
    }

    #[test]
    fn test_is_allowed_path_rejects_outside_src() {
        assert!(!is_allowed_path("Cargo.toml"));
        assert!(!is_allowed_path("target/release/binary"));
        assert!(!is_allowed_path("."));
        assert!(!is_allowed_path("benchmark/src/main.rs"));
        assert!(!is_allowed_path("hello.txt"));
    }

    #[test]
    fn test_is_allowed_path_rejects_traversal() {
        assert!(!is_allowed_path("src/../Cargo.toml"));
        assert!(!is_allowed_path("../etc/passwd"));
        assert!(!is_allowed_path("src/../../secret"));
    }

    #[test]
    fn test_is_allowed_path_dot_slash_prefix() {
        assert!(is_allowed_path("./src/db.rs"));
        assert!(!is_allowed_path("./Cargo.toml"));
    }

    #[test]
    fn test_is_read_allowed_cargo_toml() {
        assert!(is_read_allowed("Cargo.toml"));
        assert!(is_read_allowed("./Cargo.toml"));
        assert!(is_read_allowed("src/db.rs"));
        assert!(is_read_allowed("benchmarks/benchmark_001.json"));
        assert!(is_read_allowed("profiling/flamegraph_001.svg"));
        assert!(is_read_allowed("benchmarks"));
        assert!(is_read_allowed("profiling"));
        assert!(!is_read_allowed("target/debug/binary"));
        assert!(!is_read_allowed("."));
    }

    // ─── is_readonly tests ───────────────────────────────────────────────────

    #[test]
    fn test_is_readonly_exact_match() {
        assert!(is_readonly("src/main.rs"));
        assert!(is_readonly("src/api.rs"));
        assert!(is_readonly("scripts/load_data.py"));
    }

    #[test]
    fn test_is_readonly_directory_prefix() {
        assert!(is_readonly("benchmark/src/main.rs"));
        assert!(is_readonly("benchmark/Cargo.toml"));
        assert!(is_readonly("benchmark/"));
    }

    #[test]
    fn test_is_readonly_bare_directory_name() {
        assert!(is_readonly("benchmark"));
    }

    #[test]
    fn test_is_readonly_non_readonly_paths() {
        assert!(!is_readonly("src/db.rs"));
        assert!(!is_readonly("src/distance.rs"));
        assert!(!is_readonly("Cargo.toml"));
    }

    #[test]
    fn test_is_readonly_with_dot_slash_prefix() {
        assert!(is_readonly("./src/main.rs"));
        assert!(is_readonly("./benchmark/foo.rs"));
        assert!(!is_readonly("./src/db.rs"));
    }

    // ─── read_file tests ─────────────────────────────────────────────────────

    #[test]
    fn test_read_file_src() {
        let dir = tempdir();
        let src = dir.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("db.rs"), "fn main() {}").unwrap();

        match read_file(&dir, "src/db.rs") {
            ToolResult::ReadFile { content } => assert_eq!(content, "fn main() {}"),
            other => panic!("Expected ReadFile, got {:?}", other),
        }
    }

    #[test]
    fn test_read_file_cargo_toml() {
        let dir = tempdir();
        fs::write(dir.join("Cargo.toml"), "[package]").unwrap();

        match read_file(&dir, "Cargo.toml") {
            ToolResult::ReadFile { content } => assert_eq!(content, "[package]"),
            other => panic!("Expected ReadFile, got {:?}", other),
        }
    }

    #[test]
    fn test_read_file_blocked_outside_src() {
        let dir = tempdir();
        fs::write(dir.join("secret.txt"), "secret").unwrap();

        match read_file(&dir, "secret.txt") {
            ToolResult::Error { message } => {
                assert!(message.contains("Access denied"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    #[test]
    fn test_read_file_blocked_traversal() {
        let dir = tempdir();
        match read_file(&dir, "src/../Cargo.lock") {
            ToolResult::Error { message } => {
                assert!(message.contains("Access denied"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    #[test]
    fn test_read_file_nonexistent() {
        let dir = tempdir();
        fs::create_dir_all(dir.join("src")).unwrap();
        match read_file(&dir, "src/nope.rs") {
            ToolResult::Error { message } => {
                assert!(message.contains("nope.rs"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    // ─── write_file tests ────────────────────────────────────────────────────

    #[test]
    fn test_write_file_src() {
        let dir = tempdir();
        fs::create_dir_all(dir.join("src")).unwrap();
        match write_file(&dir, "src/db.rs", "fn db() {}") {
            ToolResult::WriteFile {
                status,
                bytes_written,
            } => {
                assert_eq!(status, "ok");
                assert_eq!(bytes_written, 10);
            }
            other => panic!("Expected WriteFile, got {:?}", other),
        }
        assert_eq!(
            fs::read_to_string(dir.join("src/db.rs")).unwrap(),
            "fn db() {}"
        );
    }

    #[test]
    fn test_write_file_creates_subdirs_in_src() {
        let dir = tempdir();
        match write_file(&dir, "src/sub/mod.rs", "mod sub;") {
            ToolResult::WriteFile {
                status,
                bytes_written,
            } => {
                assert_eq!(status, "ok");
                assert_eq!(bytes_written, 8);
            }
            other => panic!("Expected WriteFile, got {:?}", other),
        }
        assert_eq!(
            fs::read_to_string(dir.join("src/sub/mod.rs")).unwrap(),
            "mod sub;"
        );
    }

    #[test]
    fn test_write_file_cargo_toml_allowed() {
        let dir = tempdir();
        match write_file(&dir, "Cargo.toml", "[package]") {
            ToolResult::WriteFile {
                status,
                bytes_written,
            } => {
                assert_eq!(status, "ok");
                assert_eq!(bytes_written, 9);
            }
            other => panic!("Expected WriteFile, got {:?}", other),
        }
    }

    #[test]
    fn test_write_file_blocked_traversal() {
        let dir = tempdir();
        match write_file(&dir, "src/../evil.rs", "bad") {
            ToolResult::Error { message } => {
                assert!(message.contains("Access denied"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    #[test]
    fn test_write_file_readonly_exact() {
        let dir = tempdir();
        match write_file(&dir, "src/main.rs", "hacked") {
            ToolResult::Error { message } => {
                assert!(message.contains("read-only"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    #[test]
    fn test_write_file_readonly_api() {
        let dir = tempdir();
        match write_file(&dir, "src/api.rs", "hacked") {
            ToolResult::Error { message } => {
                assert!(message.contains("read-only"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    // ─── list_files tests ────────────────────────────────────────────────────

    #[test]
    fn test_list_files_src() {
        let dir = tempdir();
        let src = dir.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("db.rs"), "").unwrap();
        fs::write(src.join("api.rs"), "").unwrap();
        fs::write(src.join("main.rs"), "").unwrap();

        match list_files(&dir, "src") {
            ToolResult::ListFiles { files } => {
                assert_eq!(files, vec!["api.rs", "db.rs", "main.rs"]);
            }
            other => panic!("Expected ListFiles, got {:?}", other),
        }
    }

    #[test]
    fn test_list_files_blocked_root() {
        let dir = tempdir();
        match list_files(&dir, ".") {
            ToolResult::Error { message } => {
                assert!(message.contains("Access denied"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    #[test]
    fn test_list_files_blocked_parent() {
        let dir = tempdir();
        match list_files(&dir, "..") {
            ToolResult::Error { message } => {
                assert!(message.contains("Access denied"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    #[test]
    fn test_list_files_blocked_target() {
        let dir = tempdir();
        match list_files(&dir, "target") {
            ToolResult::Error { message } => {
                assert!(message.contains("Access denied"));
            }
            other => panic!("Expected Error, got {:?}", other),
        }
    }

    #[test]
    fn test_list_files_src_subdir() {
        let dir = tempdir();
        let sub = dir.join("src").join("utils");
        fs::create_dir_all(&sub).unwrap();
        fs::write(sub.join("helper.rs"), "").unwrap();

        match list_files(&dir, "src/utils") {
            ToolResult::ListFiles { files } => {
                assert_eq!(files, vec!["helper.rs"]);
            }
            other => panic!("Expected ListFiles, got {:?}", other),
        }
    }

    #[test]
    fn test_str_replace_editor_view_and_replace() {
        let dir = tempdir();
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("src/db.rs"), "one\ntwo\nthree\n").unwrap();

        match str_replace_editor(
            &dir,
            "view",
            "src/db.rs",
            None,
            None,
            None,
            None,
            Some(&[2, 3]),
        ) {
            ToolResult::ReadFile { content } => {
                assert!(content.contains("2\ttwo"));
                assert!(content.contains("3\tthree"));
            }
            other => panic!("Expected ReadFile, got {other:?}"),
        }

        let result = str_replace_editor(
            &dir,
            "str_replace",
            "src/db.rs",
            None,
            None,
            Some("TWO"),
            Some("two"),
            None,
        );
        assert!(matches!(result, ToolResult::WriteFile { .. }));
        assert_eq!(
            fs::read_to_string(dir.join("src/db.rs")).unwrap(),
            "one\nTWO\nthree\n"
        );
    }

    #[test]
    fn test_str_replace_editor_rejects_escape_and_readonly() {
        let dir = tempdir();
        assert!(matches!(
            str_replace_editor(&dir, "view", "../secret", None, None, None, None, None),
            ToolResult::Error { .. }
        ));
        assert!(matches!(
            str_replace_editor(
                &dir,
                "create",
                "src/main.rs",
                Some("bad"),
                None,
                None,
                None,
                None
            ),
            ToolResult::Error { .. }
        ));
    }

    #[test]
    fn test_dsh_bash_policy_accepts_local_checks() {
        assert!(validate_dsh_bash_command("pwd").is_ok());
        assert!(validate_dsh_bash_command("rg VectorDB src").is_ok());
        assert!(validate_dsh_bash_command("cargo test --release").is_ok());
        assert!(validate_dsh_bash_command("git diff -- src/db.rs").is_ok());
    }

    #[test]
    fn test_dsh_bash_policy_rejects_unsafe_commands() {
        for command in [
            "curl https://example.com",
            "rm -rf src",
            "cargo run",
            "ls ../",
            "ls /etc",
            "pwd && whoami",
            "echo hi > src/db.rs",
            "sleep 10 &",
        ] {
            assert!(
                validate_dsh_bash_command(command).is_err(),
                "command should be rejected: {command}"
            );
        }
    }

    // ─── run_command tests ──────────────────────────────────────────────────

    #[tokio::test]
    async fn test_run_command_echo() {
        let dir = tempdir();
        let cmd = "echo hello";
        match run_command(&dir, cmd, None).await {
            ToolResult::RunCommand {
                exit_code,
                stdout,
                stderr: _,
                duration_ms,
            } => {
                assert_eq!(exit_code, 0);
                assert_eq!(stdout.trim(), "hello");
                assert!(duration_ms < 10_000);
            }
            other => panic!("Expected RunCommand, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_run_command_captures_stderr() {
        let dir = tempdir();
        let cmd = if cfg!(windows) {
            "echo err 1>&2"
        } else {
            "echo err >&2"
        };
        match run_command(&dir, cmd, None).await {
            ToolResult::RunCommand {
                exit_code,
                stdout: _,
                stderr,
                duration_ms: _,
            } => {
                assert_eq!(exit_code, 0);
                assert_eq!(stderr.trim(), "err");
            }
            other => panic!("Expected RunCommand, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_run_command_nonzero_exit() {
        let dir = tempdir();
        let cmd = if cfg!(windows) {
            "exit /b 42"
        } else {
            "exit 42"
        };
        match run_command(&dir, cmd, None).await {
            ToolResult::RunCommand { exit_code, .. } => {
                assert_eq!(exit_code, 42);
            }
            other => panic!("Expected RunCommand, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_run_command_timeout() {
        let dir = tempdir();
        let cmd = if cfg!(windows) {
            "ping -n 60 127.0.0.1"
        } else {
            "sleep 60"
        };
        match run_command(&dir, cmd, Some(1)).await {
            ToolResult::Error { message } => {
                assert!(message.contains("timed out"));
            }
            other => panic!("Expected timeout Error, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_run_command_working_directory() {
        let dir = tempdir();
        fs::write(dir.join("marker.txt"), "found_it").unwrap();
        let cmd = if cfg!(windows) {
            "type marker.txt"
        } else {
            "cat marker.txt"
        };
        match run_command(&dir, cmd, None).await {
            ToolResult::RunCommand {
                exit_code, stdout, ..
            } => {
                assert_eq!(exit_code, 0);
                assert_eq!(stdout.trim(), "found_it");
            }
            other => panic!("Expected RunCommand, got {:?}", other),
        }
    }

    // ─── truncate_output tests ───────────────────────────────────────────────

    #[test]
    fn test_truncate_output_short() {
        let s = "hello".to_string();
        assert_eq!(truncate_output(s, 100), "hello");
    }

    #[test]
    fn test_truncate_output_long() {
        let s = "a".repeat(200);
        let result = truncate_output(s, 100);
        assert!(result.len() < 200);
        assert!(result.ends_with("... [truncated]"));
    }

    // ─── helper ──────────────────────────────────────────────────────────────

    fn tempdir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("sandbox_test_{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }
}
