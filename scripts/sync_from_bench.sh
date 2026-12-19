#!/usr/bin/env bash
# Pull leaderboard runs and results from the intranet bench machine.
#
# leaderboard/: copy only files that do not already exist locally
#               (--ignore-existing). Skip base_vectors_merged.json and the
#               Cargo target/ directory inside each entry.
# results/:     sync directory contents. Changed files are updated.
#               Local-only files are kept (no --delete).
#
# Usage:
#   bash scripts/sync_from_bench.sh
#   bash scripts/sync_from_bench.sh --dry-run
#   bash scripts/sync_from_bench.sh --host 10.0.6.21 --user karminski
#
# Environment overrides (flags take precedence):
#   SYNC_HOST, SYNC_USER, SYNC_REMOTE_ROOT
#
# Cygwin rsync cannot speak the rsync protocol through Windows OpenSSH
# (the connection closes after 0 bytes). When that combination is detected,
# this script re-executes itself inside WSL and uses the Windows id_rsa.
set -euo pipefail

HOST="${SYNC_HOST:-10.0.6.21}"
REMOTE_USER="${SYNC_USER:-karminski}"
REMOTE_ROOT="${SYNC_REMOTE_ROOT:-/data/repo/kcores.com/repo/vector-db-bench}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: bash scripts/sync_from_bench.sh [options]

Pull missing leaderboard data and results/ from the bench host via rsync.

Options:
  --host HOST          Remote host (default: 10.0.6.21, or $SYNC_HOST)
  --user USER          Remote user (default: karminski, or $SYNC_USER)
  --remote-root PATH   Remote repo root
                       (default: /data/repo/kcores.com/repo/vector-db-bench,
                        or $SYNC_REMOTE_ROOT)
  --dry-run, -n        Show what would transfer; do not write files
  -h, --help           Show this help

leaderboard/ copies only files missing locally, and skips
base_vectors_merged.json and target/ inside each entry.
results/ syncs new and changed files, and never deletes local files.

On Cygwin, if ssh is Windows OpenSSH, the transfer runs inside WSL.
EOF
}

# Cygwin rsync + Windows ssh.exe closes the protocol stream immediately.
needs_wsl_bridge() {
  if [[ "$(uname -o 2>/dev/null || true)" != "Cygwin" ]]; then
    return 1
  fi
  if [[ -x /usr/bin/ssh ]]; then
    return 1
  fi
  local ssh_path
  ssh_path="$(command -v ssh 2>/dev/null || true)"
  if [[ "${ssh_path}" == *.exe || "${ssh_path}" == /cygdrive/* ]]; then
    return 0
  fi
  return 1
}

reexec_in_wsl_if_needed() {
  if ! needs_wsl_bridge; then
    return 0
  fi

  local wsl_bin script_abs script_mixed key_mixed key_unix
  wsl_bin="$(command -v wsl.exe || command -v wsl || true)"
  if [[ -z "${wsl_bin}" ]]; then
    echo "error: Cygwin rsync cannot use Windows OpenSSH, and wsl.exe was not found." >&2
    echo "Install the Cygwin openssh package, or install WSL, then retry." >&2
    exit 1
  fi

  # BASH_SOURCE is relative when the script is started as scripts/sync_from_bench.sh.
  # A relative path must not be treated as a Windows drive path.
  script_abs="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  script_mixed="$(cygpath -m "${script_abs}")"
  key_mixed=""
  if [[ -n "${USERPROFILE:-}" ]]; then
    key_unix="$(cygpath -u "${USERPROFILE}")/.ssh/id_rsa"
    if [[ -f "${key_unix}" ]]; then
      key_mixed="$(cygpath -m "${key_unix}")"
    fi
  fi

  echo "Cygwin rsync cannot use Windows OpenSSH; continuing inside WSL." >&2

  # This string is an argument to wsl.exe. Keep it free of literal absolute
  # POSIX paths so Cygwin does not rewrite them into Windows paths.
  local bridge='
set -euo pipefail
to_wsl_path() {
  local src="$1" drive rest prefix
  src="${src//\\//}"
  drive="$(printf "%s" "$src" | cut -c1 | tr "[:upper:]" "[:lower:]")"
  rest="$(printf "%s" "$src" | cut -c3-)"
  prefix="$(printf "\057mnt")"
  printf "%s/%s%s" "$prefix" "$drive" "$rest"
}
script="$(to_wsl_path "$1")"
shift
if [[ -n "${SYNC_IDENTITY_FILE:-}" ]]; then
  export SYNC_IDENTITY_FILE="$(to_wsl_path "${SYNC_IDENTITY_FILE}")"
fi
exec bash "$script" "$@"
'

  if [[ -n "${key_mixed}" ]]; then
    exec "${wsl_bin}" -e env "SYNC_IDENTITY_FILE=${key_mixed}" bash -lc "${bridge}" bash "${script_mixed}" "$@"
  fi
  exec "${wsl_bin}" -e bash -lc "${bridge}" bash "${script_mixed}" "$@"
}

# Windows-mounted private keys are mode 0777, which OpenSSH refuses.
stage_identity_file() {
  local src="$1"
  local dest="${HOME}/.ssh/id_rsa_sync_from_bench"
  if [[ ! -f "${src}" ]]; then
    echo "error: identity file not found: ${src}" >&2
    exit 1
  fi
  mkdir -p "${HOME}/.ssh"
  cp "${src}" "${dest}"
  chmod 600 "${dest}"
  printf '%s\n' "${dest}"
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --user)
      REMOTE_USER="${2:?--user requires a value}"
      shift 2
      ;;
    --remote-root)
      REMOTE_ROOT="${2:?--remote-root requires a value}"
      shift 2
      ;;
    --dry-run|-n)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "${REMOTE_ROOT}" == *"'"* ]]; then
  echo "error: remote root must not contain single quotes" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REMOTE_ROOT="${REMOTE_ROOT%/}"
REMOTE="${REMOTE_USER}@${HOST}"

reexec_in_wsl_if_needed "${ORIG_ARGS[@]}"

if ! command -v rsync >/dev/null 2>&1; then
  echo "error: rsync not found in PATH (Git Bash, WSL, or a system rsync is required)" >&2
  exit 1
fi
if ! command -v ssh >/dev/null 2>&1; then
  echo "error: ssh not found in PATH" >&2
  exit 1
fi

mkdir -p "${LOCAL_ROOT}/leaderboard" "${LOCAL_ROOT}/results"

# -rlt keeps recursion, symlinks, and mtimes. Skip owner/group/perms so a
# Windows or drvfs destination does not fail on Unix permission bits.
SSH_CMD=(ssh -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new)
if [[ -n "${SYNC_IDENTITY_FILE:-}" ]]; then
  SSH_CMD+=(-i "$(stage_identity_file "${SYNC_IDENTITY_FILE}")" -o IdentitiesOnly=yes)
fi
printf -v RSYNC_RSH '%s ' "${SSH_CMD[@]}"
RSYNC_RSH="${RSYNC_RSH% }"

RSYNC_BASE=(
  rsync
  -rlt
  --partial
  --human-readable
  --stats
  -e "${RSYNC_RSH}"
)

if rsync --version 2>/dev/null | head -n 1 | grep -q 'version 3'; then
  RSYNC_BASE+=(--info=progress2)
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  RSYNC_BASE+=(--dry-run --verbose)
else
  RSYNC_BASE+=(--verbose)
fi

echo "Remote: ${REMOTE}:${REMOTE_ROOT}"
echo "Local:  ${LOCAL_ROOT}"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "Mode:   dry-run"
fi
echo

# perf.data is often root-owned on the bench host. A permission error there
# must not abort the script before results/ is synced.
echo "==> leaderboard/ (missing files only; skip base_vectors_merged.json, target/, perf.data)"
leaderboard_status=0
"${RSYNC_BASE[@]}" \
  --ignore-existing \
  --exclude 'base_vectors_merged.json' \
  --exclude 'target/' \
  --exclude 'perf.data' \
  --exclude 'perf.data.old' \
  "${REMOTE}:${REMOTE_ROOT}/leaderboard/" \
  "${LOCAL_ROOT}/leaderboard/" || leaderboard_status=$?

echo
echo "==> results/"
results_status=0
"${RSYNC_BASE[@]}" \
  "${REMOTE}:${REMOTE_ROOT}/results/" \
  "${LOCAL_ROOT}/results/" || results_status=$?

echo
if [[ "${leaderboard_status}" -ne 0 || "${results_status}" -ne 0 ]]; then
  echo "error: leaderboard rsync exit ${leaderboard_status}, results rsync exit ${results_status}" >&2
  exit 1
fi
echo "Done."
