#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_EVAL="${SCRIPT_DIR}/run_eval.sh"
LOCAL_CONFIG="${SCRIPT_DIR}/deepseek_v4_pro_0813_validation.local.env"

if [[ -f "${LOCAL_CONFIG}" ]]; then
    # shellcheck disable=SC1090
    source "${LOCAL_CONFIG}"
fi

MODEL_NAME="deepseek-v4-pro-0813"
MODEL_ID="deepseek-v4-pro"
USER_AGENT="vector-db-bench"
THINKING_MODE="deepseek"
REASONING_EFFORT="max"
API_INTERVAL_MS="10000"
MAX_TOOL_CALLS="50"
STAGGER_SECONDS="${STAGGER_SECONDS:-3}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-15}"
AUX_CPU_CORES="${AUX_CPU_CORES:-53-103}"
VALIDATION_ROOT="${VALIDATION_ROOT:-${PROJECT_ROOT}/validation-runs/${MODEL_NAME}}"
PARENT_TURN3="${PROJECT_ROOT}/leaderboard/deepseek-v4-pro-0813-turn-3"

DRY_RUN=false
RESUME_BATCH=false
BATCH_ID="${BATCH_ID:-$(date -u '+%Y%m%dT%H%M%SZ')}"

usage() {
    cat <<'EOF'
Usage:
  API_URL=https://... API_KEY=... \
    bash scripts/run_deepseek_v4_pro_0813_validation.sh [options]

Options:
  --dry-run             Print all 12 jobs without creating files or calling APIs.
  --batch-id ID         Use a specific new batch ID.
  --resume-batch ID     Resume incomplete jobs in an existing batch.
  -h, --help            Show this help.

API_URL and API_KEY may also be set in:
  scripts/deepseek_v4_pro_0813_validation.local.env
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --batch-id)
            [[ $# -ge 2 ]] || { echo "Missing value for --batch-id" >&2; exit 2; }
            BATCH_ID="$2"
            shift 2
            ;;
        --resume-batch)
            [[ $# -ge 2 ]] || { echo "Missing value for --resume-batch" >&2; exit 2; }
            BATCH_ID="$2"
            RESUME_BATCH=true
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[[ "${BATCH_ID}" =~ ^[A-Za-z0-9._-]+$ ]] \
    || { echo "BATCH_ID may contain only letters, digits, dot, underscore, and dash" >&2; exit 2; }

BATCH_DIR="${VALIDATION_ROOT}/${BATCH_ID}"
LOG_DIR="${BATCH_DIR}/logs"
MANIFEST_FILE="${BATCH_DIR}/manifest.tsv"
SUMMARY_FILE="${BATCH_DIR}/batch-summary.json"

MODES=(
    "continuous-opt" "continuous-opt" "continuous-opt"
    "ivfpq" "ivfpq"
    "hnsw" "hnsw"
    "failure-recovery" "failure-recovery"
    "best-practices" "best-practices" "best-practices"
)
REPETITIONS=(1 2 3 1 2 1 2 1 2 1 2 3)
CPU_SETS=(
    "4-7" "8-11" "12-15" "16-19" "20-23" "24-27"
    "28-31" "32-35" "36-39" "40-43" "44-47" "48-51"
)

job_name() {
    local index="$1"
    printf '%02d-%s-run-%s' "$((index + 1))" "${MODES[$index]}" "${REPETITIONS[$index]}"
}

print_manifest() {
    local index name parent
    printf '%-3s %-34s %-18s %-8s %s\n' "#" "RUN" "MODE" "CPU" "CONTINUE_FROM"
    for index in "${!MODES[@]}"; do
        name="$(job_name "${index}")"
        parent="-"
        if [[ "${MODES[$index]}" == "failure-recovery" ]]; then
            parent="${PARENT_TURN3}"
        fi
        printf '%-3d %-34s %-18s %-8s %s\n' \
            "$((index + 1))" "${name}" "${MODES[$index]}" "${CPU_SETS[$index]}" "${parent}"
    done
}

if [[ "${DRY_RUN}" == "true" ]]; then
    echo "DeepSeek V4 Pro validation batch (dry run)"
    echo "Batch: ${BATCH_ID}"
    echo "Output: ${BATCH_DIR}"
    echo "Auxiliary cores: ${AUX_CPU_CORES}; service cores: 4-51; reserved core: 52"
    echo "API_URL: ${API_URL:-<required at execution>}"
    echo "API_KEY: <redacted>"
    print_manifest
    echo
    echo "All workers: THINKING_MODE=deepseek REASONING_EFFORT=max"
    echo "All workers: SKIP_PREP=true SKIP_COLLECT=true WORK_DIR_POLICY=fail"
    exit 0
fi

: "${API_URL:?ERROR: set API_URL in the environment or local config}"
: "${API_KEY:?ERROR: set API_KEY in the environment or local config}"

command -v bash >/dev/null || { echo "bash is required" >&2; exit 1; }
command -v cargo >/dev/null || { echo "cargo is required" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 1; }
command -v taskset >/dev/null || { echo "taskset is required" >&2; exit 1; }
[[ -x "${RUN_EVAL}" || -f "${RUN_EVAL}" ]] || { echo "run_eval.sh not found" >&2; exit 1; }

if [[ "${RESUME_BATCH}" == "true" ]]; then
    [[ -d "${BATCH_DIR}" ]] || { echo "Batch does not exist: ${BATCH_DIR}" >&2; exit 1; }
else
    [[ ! -e "${BATCH_DIR}" ]] || {
        echo "Batch directory already exists; choose another ID or use --resume-batch: ${BATCH_DIR}" >&2
        exit 1
    }
    mkdir -p "${LOG_DIR}"
fi
mkdir -p "${LOG_DIR}"

write_manifest() {
    printf 'index\trun_id\tmode\tcpu\twork_dir\tcontinue_from\n' >"${MANIFEST_FILE}"
    local index name work_dir parent
    for index in "${!MODES[@]}"; do
        name="$(job_name "${index}")"
        work_dir="${BATCH_DIR}/${name}"
        parent=""
        if [[ "${MODES[$index]}" == "failure-recovery" ]]; then
            parent="${PARENT_TURN3}"
        fi
        printf '%d\t%s\t%s\t%s\t%s\t%s\n' \
            "$((index + 1))" "${name}" "${MODES[$index]}" \
            "${CPU_SETS[$index]}" "${work_dir}" "${parent}" >>"${MANIFEST_FILE}"
    done
}
write_manifest

echo "[batch] Preparing shared data and binaries..."
taskset -c "${AUX_CPU_CORES}" env \
    MODEL_NAME="${MODEL_NAME}" MODEL_ID="${MODEL_ID}" \
    API_URL="${API_URL}" API_KEY="${API_KEY}" USER_AGENT="${USER_AGENT}" \
    THINKING_MODE="${THINKING_MODE}" REASONING_EFFORT="${REASONING_EFFORT}" \
    bash "${RUN_EVAL}" --prepare-only

declare -a PIDS=()
declare -a RUN_NAMES=()
declare -a WORK_DIRS=()
declare -a START_TIMES=()
declare -a EXIT_CODES=()

cleanup() {
    local signal="${1:-TERM}"
    echo "[batch] Received ${signal}; stopping active workers..." >&2
    local pid
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill -TERM "${pid}" 2>/dev/null || true
        fi
    done
}
trap 'cleanup INT; exit 130' INT
trap 'cleanup TERM; exit 143' TERM

launch_job() {
    local index="$1"
    local name mode cpu work_dir stdout_log stderr_log policy
    name="$(job_name "${index}")"
    mode="${MODES[$index]}"
    cpu="${CPU_SETS[$index]}"
    work_dir="${BATCH_DIR}/${name}"
    stdout_log="${LOG_DIR}/${name}.stdout.log"
    stderr_log="${LOG_DIR}/${name}.stderr.log"
    policy="fail"

    if [[ -f "${work_dir}/eval_log.json" ]]; then
        echo "[batch] SKIP completed ${name}"
        PIDS[$index]=""
        RUN_NAMES[$index]="${name}"
        WORK_DIRS[$index]="${work_dir}"
        START_TIMES[$index]="$(date +%s)"
        EXIT_CODES[$index]="0"
        return
    fi

    local continuation_args=()
    if [[ -d "${work_dir}" ]]; then
        if [[ "${RESUME_BATCH}" != "true" ]]; then
            echo "[batch] ERROR: workdir already exists: ${work_dir}" >&2
            exit 1
        fi
        policy="resume"
    elif [[ "${mode}" == "failure-recovery" ]]; then
        continuation_args=(
            CONTINUE_FROM="${PARENT_TURN3}"
            CONTINUE_SOURCE="best"
            CONTINUE_CONTEXT="full"
        )
    fi

    echo "[batch] START ${name} mode=${mode} cpu=${cpu}"
    (
        taskset -c "${AUX_CPU_CORES}" env \
            MODEL_NAME="${MODEL_NAME}" MODEL_ID="${MODEL_ID}" \
            API_URL="${API_URL}" API_KEY="${API_KEY}" USER_AGENT="${USER_AGENT}" \
            THINKING_MODE="${THINKING_MODE}" REASONING_EFFORT="${REASONING_EFFORT}" \
            API_INTERVAL_MS="${API_INTERVAL_MS}" MAX_TOOL_CALLS="${MAX_TOOL_CALLS}" \
            CPU_CORES="${cpu}" WORK_DIR="${work_dir}" \
            EVAL_MODE="${mode}" BATCH_ID="${BATCH_ID}" RUN_ID="${name}" \
            WORK_DIR_POLICY="${policy}" SKIP_PREP="true" SKIP_COLLECT="true" \
            PRESERVE_WORK_DIR="true" \
            "${continuation_args[@]}" \
            bash "${RUN_EVAL}"
    ) >"${stdout_log}" 2>"${stderr_log}" &

    PIDS[$index]="$!"
    RUN_NAMES[$index]="${name}"
    WORK_DIRS[$index]="${work_dir}"
    START_TIMES[$index]="$(date +%s)"
    EXIT_CODES[$index]=""
}

for index in "${!MODES[@]}"; do
    launch_job "${index}"
    if [[ "${STAGGER_SECONDS}" -gt 0 && "${index}" -lt 11 ]]; then
        sleep "${STAGGER_SECONDS}"
    fi
done

render_progress() {
    local now
    now="$(date +%s)"
    python3 - "${MANIFEST_FILE}" "${now}" "${LOG_DIR}" "$@" <<'PY'
import json
import os
import sys

manifest_path, now, log_dir, *runtime = sys.argv[1:]
now = int(now)
runtime_by_index = {}
for item in runtime:
    index, pid, started, alive = item.split(":", 3)
    runtime_by_index[int(index)] = (pid, int(started), alive == "1")

print(f"{'#':>2} {'mode':<18} {'cpu':<7} {'status':<9} {'tools':<8} {'last tool':<20} {'elapsed':>8} {'429':>4}")
with open(manifest_path, encoding="utf-8") as handle:
    rows = [line.rstrip("\n").split("\t") for line in handle][1:]
for row in rows:
    index, run_id, mode, cpu, work_dir, _ = row
    idx = int(index)
    pid, started, alive = runtime_by_index.get(idx, ("-", now, False))
    status = "running" if alive else "waiting"
    used = total = 0
    context_path = os.path.join(work_dir, "session_context.json")
    eval_path = os.path.join(work_dir, "eval_log.json")
    if os.path.exists(eval_path):
        status = "done"
    elif os.path.isdir(work_dir) and not alive:
        status = "stopped"
    if os.path.exists(context_path):
        try:
            with open(context_path, encoding="utf-8") as handle:
                context = json.load(handle)
            used = context.get("tool_calls_used", 0)
            total = context.get("tool_calls_total", 0)
        except (OSError, json.JSONDecodeError):
            pass
    last_tool = "-"
    agent_log = os.path.join(work_dir, "agent_log.jsonl")
    if os.path.exists(agent_log):
        try:
            with open(agent_log, encoding="utf-8") as handle:
                for line in handle:
                    event = json.loads(line)
                    if event.get("event") == "tool_call":
                        last_tool = event.get("tool", "-")
        except (OSError, json.JSONDecodeError):
            pass
    error_log = os.path.join(log_dir, f"{run_id}.stderr.log")
    rate_limits = 0
    if os.path.exists(error_log):
        try:
            with open(error_log, encoding="utf-8", errors="replace") as handle:
                rate_limits = handle.read().count("429")
        except OSError:
            pass
    elapsed = max(0, now - started)
    print(f"{idx:>2} {mode:<18} {cpu:<7} {status:<9} {used:>2}/{total:<5} {last_tool:<20.20} {elapsed:>7}s {rate_limits:>4}")
PY
}

while true; do
    active=0
    progress_args=()
    for index in "${!MODES[@]}"; do
        pid="${PIDS[$index]:-}"
        alive=0
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            alive=1
            active=$((active + 1))
        fi
        progress_args+=("$((index + 1)):${pid:--}:${START_TIMES[$index]}:${alive}")
    done
    if [[ -t 1 ]]; then
        printf '\033[2J\033[H'
    fi
    echo "DeepSeek V4 Pro validation batch ${BATCH_ID}"
    render_progress "${progress_args[@]}"
    [[ "${active}" -gt 0 ]] || break
    sleep "${PROGRESS_INTERVAL}"
done

failures=0
for index in "${!MODES[@]}"; do
    pid="${PIDS[$index]:-}"
    if [[ -z "${pid}" ]]; then
        continue
    fi
    set +e
    wait "${pid}"
    code=$?
    set -e
    EXIT_CODES[$index]="${code}"
    if [[ "${code}" -ne 0 ]]; then
        failures=$((failures + 1))
    fi
done

python3 - "${MANIFEST_FILE}" "${SUMMARY_FILE}" "${BATCH_ID}" <<'PY'
import json
import os
import sys

manifest_path, output_path, batch_id = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as handle:
    rows = [line.rstrip("\n").split("\t") for line in handle][1:]
runs = []
for index, run_id, mode, cpu, work_dir, parent in rows:
    item = {
        "index": int(index),
        "run_id": run_id,
        "eval_mode": mode,
        "cpu_cores": cpu,
        "work_dir": work_dir,
        "parent_work_dir": parent or None,
        "status": "incomplete",
    }
    eval_path = os.path.join(work_dir, "eval_log.json")
    if os.path.exists(eval_path):
        try:
            with open(eval_path, encoding="utf-8") as handle:
                data = json.load(handle)
            best = data.get("best_benchmark") or data.get("last_benchmark") or {}
            item.update({
                "status": "complete",
                "tool_calls_used": data.get("tool_calls_used"),
                "tool_calls_total": data.get("tool_calls_total"),
                "qps": best.get("qps"),
                "recall": best.get("recall"),
                "recall_passed": best.get("recall_passed"),
            })
        except (OSError, json.JSONDecodeError):
            item["status"] = "invalid-eval-log"
    runs.append(item)
summary = {
    "batch_id": batch_id,
    "model_name": "deepseek-v4-pro-0813",
    "model_id": "deepseek-v4-pro",
    "thinking_mode": "deepseek",
    "reasoning_effort": "max",
    "diagnostic_parallel_run": True,
    "qps_comparable_to_leaderboard": False,
    "runs": runs,
}
with open(output_path, "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)
print(f"[batch] Summary written to {output_path}")
PY

completed="$(python3 -c "import json; d=json.load(open('${SUMMARY_FILE}')); print(sum(r['status']=='complete' for r in d['runs']))")"
echo "[batch] Complete: ${completed}/12; worker failures: ${failures}"
echo "[batch] Results: ${BATCH_DIR}"
exit "${failures}"
