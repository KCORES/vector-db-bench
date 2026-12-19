"""Sanity-check final reports against the run data.

usage: python verify.py <report.md> [<report.md> ...]

The run directory is the report's folder; the repo root is the parent of leaderboard/.
Checks:
  - file decodes as UTF-8 and has no U+FFFD
  - 8 top-level sections (## 一、 ... ## 八、) and subsections 1.3 / 1.4 / 1.5
  - best_benchmark qps / recall / avg / p99 appear in the text
  - every mermaid xychart `line [...]` matches the benchmark files of the run
  - every code reference ```a:b:path``` exists and its first/last lines match the source
Exit code 1 when any check fails. Read-only.
"""
import glob
import json
import os
import re
import sys

REF = re.compile(r"^```(\d+):(\d+):(\S+)\s*$")
LINE = re.compile(r"^\s*line \[([^\]]*)\]")
SECTIONS = "一二三四五六七八"


def check(path):
    errs = []
    run_dir = os.path.dirname(os.path.abspath(path))
    root = os.path.dirname(os.path.dirname(run_dir))
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        return [f"NOT UTF-8: {e}"]
    if "\ufffd" in text:
        errs.append(f"{text.count(chr(0xfffd))} replacement chars")
    lines = text.splitlines()

    heads = [l for l in lines if re.match(rf"^## [{SECTIONS}]、", l)]
    if len(heads) != 8:
        errs.append(f"top-level sections={len(heads)} (expected 8)")
    for sub in ("1.3", "1.4", "1.5"):
        if not any(l.startswith(f"### {sub} ") for l in lines):
            errs.append(f"missing ### {sub}")

    with open(os.path.join(run_dir, "eval_log.json"), encoding="utf-8") as fh:
        best = json.load(fh).get("best_benchmark") or {}
    for key, fmts in (("qps", ("{:.2f}",)), ("recall", ("{:.4f}",)),
                      ("avg_latency_ms", ("{:.2f}", "{:.3f}")), ("p99_latency_ms", ("{:.2f}", "{:.3f}"))):
        if best.get(key) is not None:
            forms = [f.format(best[key]) for f in fmts]
            if not any(s in text for s in forms):
                errs.append(f"best {key}={forms[0]} not mentioned")

    bench = []
    for f in sorted(glob.glob(os.path.join(run_dir, "benchmarks", "benchmark_*.json"))):
        with open(f, encoding="utf-8") as fh:
            bench.append(round(json.load(fh).get("qps") or 0, 2))
    for l in lines:
        m = LINE.match(l)
        if m:
            pts = [round(float(x), 2) for x in m.group(1).split(",") if x.strip()]
            if pts != bench:
                errs.append(f"mermaid line {pts} != benchmarks {bench}")

    for i, l in enumerate(lines):
        m = REF.match(l)
        if not m:
            continue
        a, b, p = int(m.group(1)), int(m.group(2)), m.group(3)
        src = os.path.join(root, p)
        if not os.path.exists(src):
            errs.append(f"ref file missing: {p}")
            continue
        with open(src, encoding="utf-8") as fh:
            sl = fh.read().splitlines()
        if b > len(sl):
            errs.append(f"ref {a}:{b} beyond EOF ({len(sl)}) in {p}")
            continue
        j = i + 1
        while j < len(lines) and not lines[j].startswith("```"):
            j += 1
        first, last = lines[i + 1].strip(), lines[j - 1].strip()
        if first != sl[a - 1].strip():
            errs.append(f"ref {a}:{b} {os.path.basename(p)} first line: report={first[:60]!r} src={sl[a - 1].strip()[:60]!r}")
        if not last.startswith("//") and last != sl[b - 1].strip():
            errs.append(f"ref {a}:{b} {os.path.basename(p)} last line: report={last[:60]!r} src={sl[b - 1].strip()[:60]!r}")
    return errs


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    bad = 0
    for p in sys.argv[1:]:
        errs = check(p)
        print(f"[{'OK' if not errs else 'FAIL'}] {p}")
        for e in errs:
            print("   - " + e)
        bad += bool(errs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
