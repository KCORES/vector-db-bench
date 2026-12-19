"""Build the `benchmark` block of a DOCUMENTS/modelRegistry.json entry.

usage: python registry_bench.py <repo_root> <model_prefix> <best_turn> [-o out.json]

Reads leaderboard/<model_prefix>-turn-{1,2,3}/eval_log.json and prints the
`benchmark` object (best turn metrics + per-turn qps/recall/queries/toolCallsUsed)
as UTF-8 JSON with 4-space indentation, ready to paste into the registry entry.
Turns without an eval_log.json or without a best_benchmark are skipped.
Read-only.
"""
import json
import os
import sys


def load(run_dir):
    path = os.path.join(run_dir, "eval_log.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv):
    out = None
    if "-o" in argv:
        i = argv.index("-o")
        out = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 3:
        sys.exit(__doc__)
    root, prefix, best_turn = argv[0], argv[1], int(argv[2])

    turns = []
    best = None
    for t in (1, 2, 3):
        log = load(os.path.join(root, "leaderboard", f"{prefix}-turn-{t}"))
        if not log or not log.get("best_benchmark"):
            continue
        b = log["best_benchmark"]
        turns.append({
            "turn": t,
            "qps": b["qps"],
            "recall": b["recall"],
            "queries": b["total_queries"],
            "toolCallsUsed": log.get("tool_calls_used"),
        })
        if t == best_turn:
            best = b
    if best is None:
        sys.exit(f"no best_benchmark for {prefix}-turn-{best_turn}")

    block = {
        "bestTurn": best_turn,
        "qps": best["qps"],
        "recall": best["recall"],
        "avgLatencyMs": best["avg_latency_ms"],
        "p99LatencyMs": best["p99_latency_ms"],
        "concurrency": best["concurrency"],
        "queries": best["total_queries"],
        "recallThreshold": best["recall_threshold"],
        "turns": turns,
    }
    text = json.dumps(block, ensure_ascii=False, indent=4) + "\n"
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(text)


if __name__ == "__main__":
    main(sys.argv[1:])
