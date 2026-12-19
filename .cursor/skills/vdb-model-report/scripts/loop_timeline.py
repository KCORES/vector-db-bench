"""Compressed Agent Loop timeline for one vector-db-bench run directory.

usage: python loop_timeline.py <run_dir> [--md] [-o out_file]

Prints (UTF-8, stdout):
  - STATS: call counts, first passing correctness / first benchmark call index,
    build / correctness failures, best benchmark call index
  - TIMELINE: one row per action; consecutive write_file/edit_file calls are merged
    and annotated with the changed `const`/`static` lines
  - BENCHMARKS: all benchmark files, with the call index of the interactive run
    (or "finish" when the file has no matching run_benchmark call)
  - XYCHART: a mermaid xychart-beta block for benchmark QPS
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


def first_line(msg, n=110):
    if not msg:
        return ""
    for l in str(msg).splitlines():
        l = l.strip()
        if l.startswith("error") or "error[" in l:
            return l[:n]
    return str(msg).strip().splitlines()[0][:n]


def load(run_dir):
    with open(os.path.join(run_dir, "eval_log.json"), encoding="utf-8") as fh:
        return json.load(fh)


def benchmarks(run_dir):
    out = []
    for f in sorted(glob.glob(os.path.join(run_dir, "benchmarks", "benchmark_*.json"))):
        with open(f, encoding="utf-8") as fh:
            b = json.load(fh)
        out.append((os.path.basename(f), b))
    return out


def analyse(run_dir):
    j = load(run_dir)
    calls = j.get("call_log", [])
    files = {}
    rows = []
    pending_writes = []
    stats = dict(calls=len(calls), build_fail=0, build_ok=0, correct_fail=0, correct_ok=0,
                 bench=0, profiling=0, writes=0, reads=0,
                 first_correct_ok=None, first_bench=None, best_call=None)
    bench_calls = []

    def flush():
        if not pending_writes:
            return
        idxs = [w[0] for w in pending_writes]
        changed = []
        notes = []
        for _, path, diff in pending_writes:
            if path not in changed:
                changed.append(path)
            notes.extend(diff)
        span = f"{idxs[0]}" if len(idxs) == 1 else f"{idxs[0]}-{idxs[-1]}"
        rows.append((span, "write", ", ".join(changed), "; ".join(dict.fromkeys(notes))[:300]))
        pending_writes.clear()

    for c in calls:
        t = c["tool"]
        idx = c["index"]
        inp = (c.get("input") or {}).get("params", {}) or {}
        out = c.get("output") or {}
        if t in ("write_file", "edit_file"):
            stats["writes"] += 1
            path = inp.get("path", "?")
            if t == "write_file":
                new = inp.get("content", "")
            else:
                new = files.get(path, "")
                old_s, new_s = inp.get("old_string") or inp.get("old_str"), inp.get("new_string") or inp.get("new_str")
                if old_s is not None and new_s is not None:
                    new = new.replace(old_s, new_s, 1)
            diff = [l for l in difflib.unified_diff(consts(files.get(path, "")), consts(new), lineterm="", n=0)
                    if l[:1] in "+-" and not l.startswith(("+++", "---"))]
            files[path] = new
            pending_writes.append((idx, path, diff))
            continue
        if t in ("read_file", "list_files", "get_status"):
            stats["reads"] += 1
            continue
        flush()
        if t == "build_project":
            ok = bool(out.get("success"))
            stats["build_ok" if ok else "build_fail"] += 1
            rows.append((str(idx), "build", "ok" if ok else "FAIL", "" if ok else first_line(out.get("message"))))
        elif t == "run_correctness_test":
            ok = out.get("passed")
            r = out.get("recall")
            if ok:
                stats["correct_ok"] += 1
                if stats["first_correct_ok"] is None:
                    stats["first_correct_ok"] = idx
            else:
                stats["correct_fail"] += 1
            res = f"recall={r:.4f}" if isinstance(r, (int, float)) else first_line(out.get("message"))
            rows.append((str(idx), "correctness", ("pass " if ok else "FAIL ") + res, ""))
        elif t == "run_benchmark":
            stats["bench"] += 1
            if stats["first_bench"] is None:
                stats["first_bench"] = idx
            q = out.get("qps")
            if q is None:
                rows.append((str(idx), "benchmark", "ERROR", first_line(out.get("message") or out.get("error"))))
                continue
            bench_calls.append((idx, out))
            rows.append((str(idx), "benchmark",
                         f"qps={q:.2f} recall={out.get('recall', 0):.4f} q={out.get('total_queries')}",
                         f"conc={inp.get('concurrency')} max_q={inp.get('max_queries')}"))
        elif t == "run_profiling":
            stats["profiling"] += 1
            tf = out.get("top_functions") or []
            top = f"{tf[0].get('function', '')[:70]} {tf[0].get('percentage')}%" if tf else ""
            rows.append((str(idx), "profiling", top, ""))
        elif t == "finish":
            rows.append((str(idx), "finish", "", ""))
        else:
            rows.append((str(idx), t, "", ""))
    flush()

    # map benchmark files to calls
    bfiles = benchmarks(run_dir)
    used = set()
    mapped = []
    for name, b in bfiles:
        hit = None
        for ci, out in bench_calls:
            if ci in used:
                continue
            if abs((out.get("qps") or 0) - (b.get("qps") or 0)) < 1e-6:
                hit = ci
                break
        if hit is not None:
            used.add(hit)
        mapped.append((name, b, hit))

    best = j.get("best_benchmark") or {}
    for name, b, ci in mapped:
        if best and abs((b.get("qps") or 0) - (best.get("qps") or 0)) < 1e-6:
            stats["best_call"] = ci if ci is not None else "finish"
    return j, stats, rows, mapped


def xychart(title, mapped):
    pts = [(f"#{i + 1:03d}" + ("F" if ci is None else ""), b.get("qps") or 0) for i, (_, b, ci) in enumerate(mapped)]
    if not pts:
        return ""
    ymax = max(p[1] for p in pts)
    top = int((ymax * 1.15) // 100 + 1) * 100 if ymax >= 100 else int(ymax * 1.2) + 1
    xs = ", ".join(f'"{p[0]}"' for p in pts)
    ys = ", ".join(f"{p[1]:.2f}" for p in pts)
    return "\n".join([
        "```mermaid",
        "xychart-beta",
        f'    title "{title}"',
        f"    x-axis [{xs}]",
        f'    y-axis "QPS" 0 --> {top}',
        f"    line [{ys}]",
        "```",
    ])


def main():
    args = sys.argv[1:]
    if "-o" in args:
        i = args.index("-o")
        sys.stdout = open(args[i + 1], "w", encoding="utf-8")
        del args[i:i + 2]
    else:
        sys.stdout.reconfigure(encoding="utf-8")
    run_dir = os.path.abspath(args[0])
    md = "--md" in args
    j, s, rows, mapped = analyse(run_dir)
    name = os.path.basename(run_dir)
    print(f"# {name}")
    print("STATS " + json.dumps(s, ensure_ascii=False))
    print()
    print("| 调用 | 动作 | 结果 | 说明 |" if md else "TIMELINE")
    if md:
        print("|------|------|------|------|")
    for r in rows:
        if md:
            print("| " + " | ".join(x.replace("|", "\\|") for x in r) + " |")
        else:
            print("  " + "\t".join(r))
    print()
    print("BENCHMARKS")
    for i, (fn, b, ci) in enumerate(mapped, 1):
        tag = f"call {ci}" if ci is not None else "finish"
        print(f"  #{i:03d} {fn} qps={b.get('qps', 0):.2f} recall={b.get('recall', 0):.4f} "
              f"q={b.get('total_queries')} avg={b.get('avg_latency_ms', 0):.3f} p99={b.get('p99_latency_ms', 0):.3f} [{tag}]")
    print()
    print(xychart(f"{name} QPS", mapped))


if __name__ == "__main__":
    main()
