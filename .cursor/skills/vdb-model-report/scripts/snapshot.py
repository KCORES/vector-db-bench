"""Deduplicated leaderboard snapshot (best passing run per model).

usage: python snapshot.py <repo_root> [--top N]

Scans <repo_root>/leaderboard/<model>-turn-N/eval_log.json, keeps the best
recall-passing best_benchmark per model ("(max)" suffix is merged), and prints TSV:
rank, model, turn, qps, recall, avg_ms, p99_ms, queries, algorithm label.
The algorithm label is taken from overview tables of existing final-report-*.md files
(newest report wins); it is empty when no report mentions that model/turn.
Read-only.
"""
import glob
import json
import os
import re
import sys

ROW = re.compile(r"^\|\s*\**(\d+)\**\s*\|\s*\**([^|*]+?)\**\s*\|\s*\**turn-(\d+)\**\s*\|.*\|\s*\**([^|]+?)\**\s*\|\s*$")


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    top = None
    if "--top" in args:
        i = args.index("--top")
        top = int(args[i + 1])
        del args[i:i + 2]
    sys.stdout.reconfigure(encoding="utf-8")
    lb = os.path.join(os.path.abspath(args[0]), "leaderboard")

    best = {}
    for d in sorted(os.listdir(lb)):
        m = re.match(r"(.+)-turn-(\d+)$", d)
        p = os.path.join(lb, d, "eval_log.json")
        if not m or not os.path.exists(p):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                b = json.load(fh).get("best_benchmark") or {}
        except (OSError, ValueError):
            continue
        if not b.get("recall_passed") or not b.get("qps"):
            continue
        model = m.group(1).replace("(max)", "")
        cur = best.get(model.lower())
        if cur is None or b["qps"] > cur["qps"]:
            best[model.lower()] = dict(model=model, turn=int(m.group(2)), qps=b["qps"], recall=b["recall"],
                                       avg=b.get("avg_latency_ms") or 0, p99=b.get("p99_latency_ms") or 0,
                                       q=b.get("total_queries"))

    labels = {}
    for f in sorted(glob.glob(os.path.join(lb, "*", "final-report-*.md")), key=os.path.getmtime):
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                mm = ROW.match(line.strip())
                if mm:
                    lab = mm.group(4).strip().strip("*")
                    if lab and lab != "—":
                        labels[(mm.group(2).strip().split(" (")[0].lower(), int(mm.group(3)))] = lab

    rows = sorted(best.values(), key=lambda r: -r["qps"])
    print(f"# {len(rows)} models")
    for i, r in enumerate(rows[:top] if top else rows, 1):
        lab = labels.get((r["model"].lower(), r["turn"]), "")
        print(f"{i}\t{r['model']}\tturn-{r['turn']}\t{r['qps']:.2f}\t{r['recall']:.4f}\t"
              f"{r['avg']:.2f}\t{r['p99']:.2f}\t{r['q']}\t{lab}")


if __name__ == "__main__":
    main()
