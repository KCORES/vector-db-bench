"""Dump everything needed to write a report for one run directory.

usage: python extract.py <run_dir> [-o out_file]

Prints (UTF-8):
  META / BEST          model metadata and best_benchmark from eval_log.json
  benchmarks folder    every benchmark file with qps/recall/latency/duration
  profiling            raw profiling reports
  timeline             every tool call, with const/static diffs for writes,
                       benchmark params/results, build/correctness failures
  src vs src_best_qps  whether the two snapshots are identical
  best src matched     which write_file call produced each src_best_qps file
Read-only.
"""
import difflib
import glob
import json
import os
import re
import sys

CONST_RE = re.compile(r"^\s*(pub(\([a-z]+\))?\s+)?(const|static)\s+[A-Z_0-9]+\s*:.*=.*;")


def consts(text):
    return [l.strip() for l in text.splitlines() if CONST_RE.match(l)]


def short(o, n=400):
    s = json.dumps(o, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "..."


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def extract(d):
    with open(os.path.join(d, "eval_log.json"), encoding="utf-8") as fh:
        j = json.load(fh)
    out = []
    p = out.append
    meta = {k: j.get(k) for k in ("model_name", "reasoning_effort", "thinking_mode", "llm_requests_made",
                                   "tool_calls_total", "tool_calls_used", "cache_hit_rate")}
    p("META " + short(meta, 1000))
    p("BEST " + short(j.get("best_benchmark"), 1000))
    p("")
    p("== benchmarks folder ==")
    for f in sorted(glob.glob(os.path.join(d, "benchmarks", "*.json"))):
        with open(f, encoding="utf-8") as fh:
            b = json.load(fh)
        p(f"{os.path.basename(f)} qps={b.get('qps', 0):.2f} recall={b.get('recall', 0):.4f} "
          f"q={b.get('total_queries')} avg={b.get('avg_latency_ms', 0):.3f} p50={b.get('p50_latency_ms', 0):.3f} "
          f"p95={b.get('p95_latency_ms', 0):.3f} p99={b.get('p99_latency_ms', 0):.3f} "
          f"dur={b.get('duration_secs', 0):.3f} passed={b.get('recall_passed')}")
    p("")
    p("== profiling ==")
    for f in sorted(glob.glob(os.path.join(d, "profiling", "*.txt"))):
        p(f"--- {os.path.basename(f)}")
        p(read(f))
    p("== timeline ==")
    files = {}
    for c in j.get("call_log", []):
        t = c["tool"]
        inp = (c.get("input") or {}).get("params", {}) or {}
        res = c.get("output") or {}
        head = f"[{c['index']:02d}] {str(c.get('timestamp', ''))[:19]} {t} ({c.get('duration_ms')}ms)"
        if t in ("write_file", "edit_file"):
            path = inp.get("path")
            old = files.get(path, "")
            if t == "write_file":
                new = inp.get("content", "")
            else:
                o, n = inp.get("old_string") or inp.get("old_str"), inp.get("new_string") or inp.get("new_str")
                new = old.replace(o, n, 1) if o is not None and n is not None else old
            p(f"{head} {path} len={len(new)}")
            for l in difflib.unified_diff(consts(old), consts(new), lineterm="", n=0):
                if l.startswith(("+", "-")) and not l.startswith(("+++", "---")):
                    p("      " + l)
            files[path] = new
        elif t == "run_benchmark":
            p(f"{head} params={short(inp)} -> qps={res.get('qps')} recall={res.get('recall')} "
              f"q={res.get('total_queries')}")
            if "qps" not in res:
                p("      out=" + short(res, 600))
        elif t == "run_profiling":
            p(f"{head} -> {short(res.get('top_functions'), 800)}")
        elif t in ("build_project", "run_correctness_test"):
            ok = res.get("success", res.get("passed"))
            p(f"{head} ok={ok} {short(res, 300) if not ok else ''}")
        else:
            p(f"{head} {short(inp, 200)}")
    p("")
    p("== src vs src_best_qps ==")
    for f in sorted(glob.glob(os.path.join(d, "src_best_qps", "*.rs"))):
        a = os.path.join(d, "src", os.path.basename(f))
        sa = read(a) if os.path.exists(a) else ""
        sb = read(f)
        p(f"{os.path.basename(f)}: best_lines={sb.count(chr(10))} src_lines={sa.count(chr(10))} identical={sa == sb}")
    p("")
    p("== best src matched to write index ==")
    for f in sorted(glob.glob(os.path.join(d, "src_best_qps", "*.rs"))):
        sb = read(f)
        name = "src/" + os.path.basename(f)
        idx = [c["index"] for c in j.get("call_log", []) if c["tool"] == "write_file"
               and (c.get("input") or {}).get("params", {}).get("path") == name
               and c["input"]["params"].get("content") == sb]
        p(f"{name}: matches write idx {idx}")
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    out_file = None
    if "-o" in args:
        i = args.index("-o")
        out_file = args[i + 1]
        del args[i:i + 2]
    text = extract(os.path.abspath(args[0]))
    if out_file:
        with open(out_file, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
