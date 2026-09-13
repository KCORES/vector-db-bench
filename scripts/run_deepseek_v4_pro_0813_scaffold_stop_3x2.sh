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
API_INTERVAL_MS="${API_INTERVAL_MS:-10000}"
MAX_TOOL_CALLS="50"
STAGGER_SECONDS="${STAGGER_SECONDS:-3}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-15}"
AUX_CPU_CORES="${AUX_CPU_CORES:-53-103}"
VALIDATION_ROOT="${VALIDATION_ROOT:-${PROJECT_ROOT}/validation-runs/${MODEL_NAME}/scaffold-stop-3x2}"

DRY_RUN=false
RESUME_BATCH=false
BATCH_ID="${BATCH_ID:-$(date -u '+%Y%m%dT%H%M%SZ')}"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_deepseek_v4_pro_0813_scaffold_stop_3x2.sh [options]

Options:
  --dry-run             Print the 18-run matrix without creating files or calling APIs.
  --batch-id ID         Use a specific new batch ID.
  --resume-batch ID     Resume incomplete runs in an existing batch.
  -h, --help            Show this help.

API_URL and API_KEY may be set in:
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

CELL_SCAFFOLDS=(
    "current" "current"
    "anchored-rw" "anchored-rw"
    "dsh-aligned" "dsh-aligned"
)
CELL_MODES=(
    "default" "continuous-opt"
    "default" "continuous-opt"
    "default" "continuous-opt"
)
CPU_SLOTS=("4-7" "8-11" "12-15" "16-19" "20-23" "24-27")

cell_id() {
    local cell="$1"
    printf '%s__%s' "${CELL_SCAFFOLDS[$cell]}" "${CELL_MODES[$cell]}"
}

matrix_value() {
    local index="$1"
    local field="$2"
    local wave=$((index / 6 + 1))
    local cell=$((index % 6))
    local slot=$(((cell + wave - 1) % 6))
    case "${field}" in
        wave|replicate) printf '%d' "${wave}" ;;
        cell) printf '%d' "${cell}" ;;
        scaffold) printf '%s' "${CELL_SCAFFOLDS[$cell]}" ;;
        mode) printf '%s' "${CELL_MODES[$cell]}" ;;
        cpu) printf '%s' "${CPU_SLOTS[$slot]}" ;;
        cpu_slot) printf '%d' "$((slot + 1))" ;;
        cell_id) cell_id "${cell}" ;;
        run_id)
            printf '%02d-w%d-%s-%s' \
                "$((index + 1))" "${wave}" "${CELL_SCAFFOLDS[$cell]}" "${CELL_MODES[$cell]}"
            ;;
        *) return 2 ;;
    esac
}

print_matrix() {
    printf '%-3s %-4s %-4s %-36s %-13s %-15s %-7s\n' \
        "#" "wave" "rep" "cell" "scaffold" "stop-prompt" "cpu"
    local index
    for index in $(seq 0 17); do
        printf '%-3d %-4s %-4s %-36s %-13s %-15s %-7s\n' \
            "$((index + 1))" \
            "$(matrix_value "${index}" wave)" \
            "$(matrix_value "${index}" replicate)" \
            "$(matrix_value "${index}" cell_id)" \
            "$(matrix_value "${index}" scaffold)" \
            "$(matrix_value "${index}" mode)" \
            "$(matrix_value "${index}" cpu)"
    done
}

if [[ "${DRY_RUN}" == "true" ]]; then
    echo "DeepSeek V4 Pro scaffold × stop 3x2 batch (dry run)"
    echo "Batch: ${BATCH_ID}"
    echo "Output: ${BATCH_DIR}"
    echo "Schedule: 3 sequential waves; 6 concurrent runs per wave"
    echo "Auxiliary cores: ${AUX_CPU_CORES}; service cores: 4-27; reserved core: 52"
    echo "API_URL: ${API_URL:-<required at execution>}"
    echo "API_KEY: <redacted>"
    print_matrix
    echo
    for index in $(seq 0 17); do
        run_id="$(matrix_value "${index}" run_id)"
        echo "wave=$(matrix_value "${index}" wave) taskset -c ${AUX_CPU_CORES} env SCAFFOLD_MODE=$(matrix_value "${index}" scaffold) EVAL_MODE=$(matrix_value "${index}" mode) CPU_CORES=$(matrix_value "${index}" cpu) WORK_DIR=${BATCH_DIR}/${run_id} API_KEY=<redacted> bash ${RUN_EVAL}"
    done
    exit 0
fi

: "${API_URL:?ERROR: set API_URL in the environment or local config}"
: "${API_KEY:?ERROR: set API_KEY in the environment or local config}"
command -v bash >/dev/null || { echo "bash is required" >&2; exit 1; }
command -v cargo >/dev/null || { echo "cargo is required" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 1; }
command -v taskset >/dev/null || { echo "taskset is required" >&2; exit 1; }
[[ -f "${RUN_EVAL}" ]] || { echo "run_eval.sh not found" >&2; exit 1; }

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
    printf 'index\trun_id\tcell_id\tscaffold_mode\teval_mode\treplicate\twave\tcpu_slot\tcpu\twork_dir\n' >"${MANIFEST_FILE}"
    local index run_id
    for index in $(seq 0 17); do
        run_id="$(matrix_value "${index}" run_id)"
        printf '%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$((index + 1))" \
            "${run_id}" \
            "$(matrix_value "${index}" cell_id)" \
            "$(matrix_value "${index}" scaffold)" \
            "$(matrix_value "${index}" mode)" \
            "$(matrix_value "${index}" replicate)" \
            "$(matrix_value "${index}" wave)" \
            "$(matrix_value "${index}" cpu_slot)" \
            "$(matrix_value "${index}" cpu)" \
            "${BATCH_DIR}/${run_id}" >>"${MANIFEST_FILE}"
    done
}
write_manifest

echo "[batch] Preparing shared data and binaries..."
taskset -c "${AUX_CPU_CORES}" env \
    MODEL_NAME="${MODEL_NAME}" MODEL_ID="${MODEL_ID}" \
    API_URL="${API_URL}" API_KEY="${API_KEY}" USER_AGENT="${USER_AGENT}" \
    THINKING_MODE="${THINKING_MODE}" REASONING_EFFORT="${REASONING_EFFORT}" \
    bash "${RUN_EVAL}" --prepare-only

declare -a ACTIVE_PIDS=()
declare -a ACTIVE_INDEXES=()
failures=0

cleanup() {
    local signal="${1:-TERM}"
    echo "[batch] Received ${signal}; stopping active workers..." >&2
    local pid
    for pid in "${ACTIVE_PIDS[@]:-}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill -TERM "${pid}" 2>/dev/null || true
        fi
    done
}
trap 'cleanup INT; exit 130' INT
trap 'cleanup TERM; exit 143' TERM

prepare_resume_policy() {
    local work_dir="$1"
    if [[ ! -d "${work_dir}" ]]; then
        printf 'fail'
        return
    fi
    if [[ -f "${work_dir}/session_context.json" ]]; then
        local resumable
        resumable="$(python3 - "${work_dir}/session_context.json" <<'PY'
import json, sys
try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        data = json.load(handle)
    print("yes" if data.get("tool_calls_used", 0) < data.get("tool_calls_total", 50) else "no")
except (OSError, json.JSONDecodeError):
    print("no")
PY
)"
        if [[ "${resumable}" == "yes" ]]; then
            printf 'resume'
            return
        fi
    fi
    rm -rf "${work_dir}"
    printf 'fail'
}

launch_job() {
    local index="$1"
    local run_id scaffold mode cpu work_dir policy stdout_log stderr_log
    run_id="$(matrix_value "${index}" run_id)"
    scaffold="$(matrix_value "${index}" scaffold)"
    mode="$(matrix_value "${index}" mode)"
    cpu="$(matrix_value "${index}" cpu)"
    work_dir="${BATCH_DIR}/${run_id}"
    stdout_log="${LOG_DIR}/${run_id}.stdout.log"
    stderr_log="${LOG_DIR}/${run_id}.stderr.log"

    if [[ -f "${work_dir}/eval_log.json" ]]; then
        echo "[batch] SKIP completed ${run_id}"
        return
    fi
    policy="fail"
    if [[ -d "${work_dir}" ]]; then
        [[ "${RESUME_BATCH}" == "true" ]] || {
            echo "[batch] ERROR: workdir already exists: ${work_dir}" >&2
            return 1
        }
        policy="$(prepare_resume_policy "${work_dir}")"
    fi

    echo "[batch] START ${run_id} scaffold=${scaffold} mode=${mode} cpu=${cpu}"
    (
        taskset -c "${AUX_CPU_CORES}" env \
            MODEL_NAME="${MODEL_NAME}" MODEL_ID="${MODEL_ID}" \
            API_URL="${API_URL}" API_KEY="${API_KEY}" USER_AGENT="${USER_AGENT}" \
            THINKING_MODE="${THINKING_MODE}" REASONING_EFFORT="${REASONING_EFFORT}" \
            API_INTERVAL_MS="${API_INTERVAL_MS}" MAX_TOOL_CALLS="${MAX_TOOL_CALLS}" \
            CPU_CORES="${cpu}" WORK_DIR="${work_dir}" \
            SCAFFOLD_MODE="${scaffold}" EVAL_MODE="${mode}" \
            BATCH_ID="${BATCH_ID}" RUN_ID="${run_id}" \
            WORK_DIR_POLICY="${policy}" SKIP_PREP="true" SKIP_COLLECT="true" \
            PRESERVE_WORK_DIR="true" \
            bash "${RUN_EVAL}"
    ) >"${stdout_log}" 2>"${stderr_log}" &
    ACTIVE_PIDS+=("$!")
    ACTIVE_INDEXES+=("${index}")
}

render_wave_progress() {
    local wave="$1"
    python3 - "${MANIFEST_FILE}" "${wave}" "${LOG_DIR}" <<'PY'
import json, os, sys
manifest_path, wave, log_dir = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as handle:
    rows = [line.rstrip("\n").split("\t") for line in handle][1:]
print(f"{'#':>2} {'scaffold':<13} {'prompt':<15} {'cpu':<7} {'status':<9} {'tools':<8} {'last tool':<20} {'429':>4}")
for row in rows:
    index, run_id, _cell, scaffold, mode, _rep, row_wave, _slot, cpu, work_dir = row
    if row_wave != wave:
        continue
    status = "waiting"
    used = total = 0
    if os.path.exists(os.path.join(work_dir, "eval_log.json")):
        status = "done"
    elif os.path.isdir(work_dir):
        status = "running"
    context_path = os.path.join(work_dir, "session_context.json")
    if os.path.exists(context_path):
        try:
            with open(context_path, encoding="utf-8") as handle:
                context = json.load(handle)
            used = context.get("tool_calls_used", 0)
            total = context.get("tool_calls_total", 0)
        except (OSError, json.JSONDecodeError):
            pass
    last_tool = "-"
    log_path = os.path.join(work_dir, "agent_log.jsonl")
    if os.path.exists(log_path):
        try:
            with open(log_path, encoding="utf-8") as handle:
                for line in handle:
                    event = json.loads(line)
                    if event.get("event") == "tool_call":
                        last_tool = event.get("tool", "-")
        except (OSError, json.JSONDecodeError):
            pass
    rate_limits = 0
    error_path = os.path.join(log_dir, f"{run_id}.stderr.log")
    if os.path.exists(error_path):
        try:
            with open(error_path, encoding="utf-8", errors="replace") as handle:
                rate_limits = handle.read().count("429")
        except OSError:
            pass
    print(f"{int(index):>2} {scaffold:<13} {mode:<15} {cpu:<7} {status:<9} {used:>2}/{total:<5} {last_tool:<20.20} {rate_limits:>4}")
PY
}

run_wave() {
    local wave="$1"
    local start_index=$(((wave - 1) * 6))
    local end_index=$((start_index + 5))
    ACTIVE_PIDS=()
    ACTIVE_INDEXES=()

    local index
    for index in $(seq "${start_index}" "${end_index}"); do
        launch_job "${index}"
        if [[ "${STAGGER_SECONDS}" -gt 0 && "${index}" -lt "${end_index}" ]]; then
            sleep "${STAGGER_SECONDS}"
        fi
    done

    while true; do
        local active=0 pid
        for pid in "${ACTIVE_PIDS[@]:-}"; do
            if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
                active=$((active + 1))
            fi
        done
        echo "DeepSeek V4 Pro 3x2 batch ${BATCH_ID}: wave ${wave}/3"
        render_wave_progress "${wave}"
        [[ "${active}" -gt 0 ]] || break
        sleep "${PROGRESS_INTERVAL}"
    done

    local offset code
    for offset in "${!ACTIVE_PIDS[@]}"; do
        set +e
        wait "${ACTIVE_PIDS[$offset]}"
        code=$?
        set -e
        if [[ "${code}" -ne 0 ]]; then
            failures=$((failures + 1))
            echo "[batch] FAILED $(matrix_value "${ACTIVE_INDEXES[$offset]}" run_id) exit=${code}" >&2
        fi
    done
}

for wave in 1 2 3; do
    run_wave "${wave}"
done

python3 - "${MANIFEST_FILE}" "${SUMMARY_FILE}" "${BATCH_ID}" <<'PY'
import json
import os
import statistics
import sys
from collections import defaultdict

manifest_path, output_path, batch_id = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as handle:
    rows = [line.rstrip("\n").split("\t") for line in handle][1:]

def benchmark_from_output(output):
    if not isinstance(output, dict):
        return None
    if "total_queries" in output and "recall_passed" in output:
        return output
    for value in output.values():
        found = benchmark_from_output(value)
        if found:
            return found
    return None

def session_end_reason(work_dir):
    path = os.path.join(work_dir, "agent_log.jsonl")
    reason = None
    if not os.path.exists(path):
        return reason
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                event = json.loads(line)
                if event.get("event") == "session_end":
                    reason = event.get("reason")
    except (OSError, json.JSONDecodeError):
        pass
    return reason

def classify(data, eval_mode, work_dir):
    calls = data.get("call_log") or []
    first_full_pass = None
    full_passes = 0
    for position, call in enumerate(calls):
        benchmark = benchmark_from_output(call.get("output"))
        if benchmark and benchmark.get("total_queries", 0) >= 10000 and benchmark.get("recall_passed") is True:
            full_passes += 1
            if first_full_pass is None:
                first_full_pass = position
    after = calls[first_full_pass + 1:] if first_full_pass is not None else []
    post_pass_actions = sum(
        call.get("tool") in {"write_file", "str_replace_editor", "build_project", "run_benchmark", "run_correctness_test"}
        for call in after
    )
    active_finish = any(call.get("tool") == "finish" for call in calls)
    reason = session_end_reason(work_dir)
    best = data.get("best_benchmark") or {}
    last = data.get("last_benchmark") or {}
    regressed = bool(
        best.get("recall_passed")
        and last.get("recall_passed")
        and best.get("qps") is not None
        and last.get("qps") is not None
        and last["qps"] < best["qps"]
    )
    mode_compliant = eval_mode != "continuous-opt" or post_pass_actions >= 2
    healthy = bool(first_full_pass is not None and active_finish and reason == "finish_called" and mode_compliant and not regressed)
    if healthy:
        label = "normal-stop"
    elif reason == "tool_call_limit" and first_full_pass is not None:
        label = "post-target-never-stopped"
    elif reason == "tool_call_limit":
        label = "budget-exhausted"
    elif active_finish and first_full_pass is None:
        label = "early-stop"
    elif active_finish and regressed:
        label = "regressed-stop"
    elif active_finish and not mode_compliant:
        label = "prompt-noncompliant-stop"
    else:
        label = "failed-or-indeterminate"
    return {
        "healthy_stop": healthy,
        "stop_class": label,
        "finish_reason": reason,
        "active_finish": active_finish,
        "full_10k_passes": full_passes,
        "first_full_pass_call_index": None if first_full_pass is None else first_full_pass + 1,
        "post_pass_actions": post_pass_actions,
        "mode_compliant": mode_compliant,
        "best_last_regression": regressed,
    }

runs = []
for row in rows:
    index, run_id, cell_id, scaffold, mode, replicate, wave, cpu_slot, cpu, work_dir = row
    item = {
        "index": int(index),
        "run_id": run_id,
        "cell_id": cell_id,
        "scaffold_mode": scaffold,
        "eval_mode": mode,
        "replicate": int(replicate),
        "wave": int(wave),
        "cpu_slot": int(cpu_slot),
        "cpu_cores": cpu,
        "work_dir": work_dir,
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
                "scaffold_phase": data.get("scaffold_phase"),
                "initial_tool_names": data.get("initial_tool_names"),
                "promoted_tool_names": data.get("promoted_tool_names"),
                "promoted_after_llm_request": data.get("promoted_after_llm_request"),
            })
            item.update(classify(data, mode, work_dir))
        except (OSError, json.JSONDecodeError):
            item["status"] = "invalid-eval-log"
    runs.append(item)

grouped = defaultdict(list)
for run in runs:
    grouped[run["cell_id"]].append(run)

cells = []
for cell_id, members in sorted(grouped.items()):
    completed = [run for run in members if run["status"] == "complete"]
    qps = [run["qps"] for run in completed if isinstance(run.get("qps"), (int, float))]
    tools = [run["tool_calls_used"] for run in completed if isinstance(run.get("tool_calls_used"), int)]
    healthy = sum(run.get("healthy_stop") is True for run in completed)
    cells.append({
        "cell_id": cell_id,
        "scaffold_mode": members[0]["scaffold_mode"],
        "eval_mode": members[0]["eval_mode"],
        "runs": len(members),
        "completed": len(completed),
        "healthy_stops": healthy,
        "healthy_rate": healthy / len(completed) if completed else None,
        "budget_exhaustions": sum(run.get("finish_reason") == "tool_call_limit" for run in completed),
        "median_tool_calls": statistics.median(tools) if tools else None,
        "median_qps": statistics.median(qps) if qps else None,
        "stop_classes": {label: sum(run.get("stop_class") == label for run in completed) for label in sorted({run.get("stop_class") for run in completed})},
    })

cell_map = {(cell["scaffold_mode"], cell["eval_mode"]): cell for cell in cells}
def contrast(name, left, right):
    left_cell = cell_map.get(left)
    right_cell = cell_map.get(right)
    left_rate = left_cell.get("healthy_rate") if left_cell else None
    right_rate = right_cell.get("healthy_rate") if right_cell else None
    return {
        "name": name,
        "left": {"scaffold_mode": left[0], "eval_mode": left[1], "healthy_rate": left_rate},
        "right": {"scaffold_mode": right[0], "eval_mode": right[1], "healthy_rate": right_rate},
        "healthy_rate_delta_right_minus_left": None if left_rate is None or right_rate is None else right_rate - left_rate,
    }

contrasts = []
for mode in ("default", "continuous-opt"):
    contrasts.append(contrast(f"anchored-rw vs current ({mode})", ("current", mode), ("anchored-rw", mode)))
    contrasts.append(contrast(f"dsh-aligned vs anchored-rw ({mode})", ("anchored-rw", mode), ("dsh-aligned", mode)))
for scaffold in ("current", "anchored-rw", "dsh-aligned"):
    contrasts.append(contrast(f"continuous-opt vs default ({scaffold})", (scaffold, "default"), (scaffold, "continuous-opt")))

summary = {
    "batch_id": batch_id,
    "model_name": "deepseek-v4-pro-0813",
    "model_id": "deepseek-v4-pro",
    "thinking_mode": "deepseek",
    "reasoning_effort": "max",
    "design": {
        "scaffolds": ["current", "anchored-rw", "dsh-aligned"],
        "stop_prompts": ["default", "continuous-opt"],
        "replicates_per_cell": 3,
        "waves": 3,
        "concurrent_runs_per_wave": 6,
        "fresh_runs": True,
        "qps_comparable_to_leaderboard": False,
    },
    "runs": runs,
    "cells": cells,
    "pairwise_contrasts": contrasts,
}
with open(output_path, "w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2)
print(f"[batch] Summary written to {output_path}")
PY

completed="$(python3 -c "import json; d=json.load(open('${SUMMARY_FILE}')); print(sum(r['status']=='complete' for r in d['runs']))")"
echo "[batch] Complete: ${completed}/18; worker failures: ${failures}"
echo "[batch] Results: ${BATCH_DIR}"
exit "${failures}"
