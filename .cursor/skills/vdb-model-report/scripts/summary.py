"""Per-turn summary for one or more models in leaderboard/.

usage: python summary.py <repo_root> [model_prefix ...]

For every `<model>-turn-N` directory matching a prefix (all when omitted), prints a TSV row:
dir, best qps, recall, queries, benchmark files, tool calls used, first bench call,
build fails, correctness fails, best call, route guess (from src/ and src_best_qps/).
Read-only.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_timeline import analyse  # noqa: E402

ROUTE_KEYS = [
    ("HNSW", re.compile(r"hnsw|ef_search|ef_construction|\bEF_C\b|\bEF_S\b|\bM0\b", re.I)),
    ("IVF", re.compile(r"nlist|nprobe|NCLUSTER|centroids|kmeans|k_means", re.I)),
    ("PQ", re.compile(r"codebook|product.quant|pq_codes|\bPQ_M\b|subspace", re.I)),
    ("SQ8/int8", re.compile(r"Vec<u8>|Vec<i8>|\[u8;|\[i8;|quantiz|sq8", re.I)),
    ("f16", re.compile(r"\bf16\b|half::", re.I)),
    ("rerank", re.compile(r"rerank|re_rank", re.I)),
]


def route(run_dir):
    found = {}
    for sub in ("src_best_qps", "src"):
        text = ""
        for f in glob.glob(os.path.join(run_dir, sub, "*.rs")):
            with open(f, encoding="utf-8", errors="replace") as fh:
                text += fh.read()
        if "todo!" in text and len(text) < 6000:
            found[sub] = "skeleton"
            continue
        tags = [k for k, rx in ROUTE_KEYS if rx.search(text)]
        if "HNSW" not in tags and "IVF" not in tags:
            tags.insert(0, "BruteForce?")
        found[sub] = "+".join(tags) if text else "-"
    return found


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    root = os.path.abspath(sys.argv[1])
    prefixes = sys.argv[2:]
    lb = os.path.join(root, "leaderboard")
    print("dir\tqps\trecall\tq\tbench_files\tcalls\tfirst_bench\tbuild_fail\tcorrect_fail\tbest_call\troute_best\troute_src")
    for d in sorted(os.listdir(lb)):
        if not re.search(r"-turn-\d+$", d):
            continue
        if prefixes and not any(d.startswith(p) for p in prefixes):
            continue
        rd = os.path.join(lb, d)
        if not os.path.exists(os.path.join(rd, "eval_log.json")):
            continue
        try:
            j, s, rows, mapped = analyse(rd)
        except Exception as e:  # malformed log
            print(f"{d}\tERROR {e}")
            continue
        b = j.get("best_benchmark") or {}
        r = route(rd)
        print("\t".join(str(x) for x in [
            d, f"{b.get('qps', 0):.2f}", f"{b.get('recall') or 0:.4f}", b.get("total_queries"),
            len(mapped), j.get("tool_calls_used", s["calls"]), s["first_bench"], s["build_fail"],
            s["correct_fail"], s["best_call"], r.get("src_best_qps", "-"), r.get("src", "-")]))


if __name__ == "__main__":
    main()
