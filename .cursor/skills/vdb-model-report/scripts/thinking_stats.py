"""Thinking-volume statistics across the leaderboard.

usage: python thinking_stats.py <repo_root> [--min-tokens N] [--runs | --best] [-o out]

--best prints a markdown table of each thinking model's best passing run (highest QPS),
sorted by estimated thinking tokens ascending.

Reads <repo_root>/leaderboard/<model>-turn-N/agent_log.jsonl (llm_response events) and
eval_log.json. Per run it measures the visible `thinking_content`:
  resp        LLM responses
  think_frac  share of responses with non-empty thinking
  chars       total thinking characters
  est_tok     estimated thinking tokens (CJK chars / 1.5 + other chars / 4)
  plan_tok    estimated tokens of the largest thinking block among the first 3 responses
              (the planning step that picks the algorithm)
  tok/call    est_tok per tool call used
  fw%         English function-word rate (the/a/an/is/are/...), a proxy for telegraphic style
  zlib        compressed/raw size of the thinking text (lower = more repetitive)
  qps         best passing QPS of the run (0 if none)

A model counts as a thinking model when the median think_frac over its turns is >= 0.5
and the median est_tok is >= --min-tokens (default 5000). Models with hidden or no
reasoning are listed at the end. "(max)" suffixes are merged. Read-only.
"""
import json
import os
import re
import statistics as st
import sys
import zlib

CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
WORD = re.compile(r"[A-Za-z']+")
FUNC = {"the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "that", "this",
        "it", "we", "i", "will", "would", "so", "then", "but", "in", "on", "for", "with"}


def est_tokens(text):
    cjk = len(CJK.findall(text))
    return cjk / 1.5 + (len(text) - cjk) / 4


def run_stats(path):
    log = os.path.join(path, "agent_log.jsonl")
    if not os.path.exists(log):
        return None
    resp, completion = [], []
    with open(log, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("event") == "llm_response":
                resp.append(r.get("thinking_content") or "")
                ct = str(r.get("completion_tokens", ""))
                if ct.isdigit():
                    completion.append(int(ct))
    if not resp:
        return None
    text = "\n".join(resp)
    words = [w.lower() for w in WORD.findall(text)]
    qps, recall, calls = 0.0, 0.0, 0
    ev = os.path.join(path, "eval_log.json")
    if os.path.exists(ev):
        try:
            with open(ev, encoding="utf-8") as fh:
                e = json.load(fh)
            b = e.get("best_benchmark") or {}
            if b.get("recall_passed"):
                qps = b.get("qps") or 0.0
                recall = b.get("recall") or 0.0
            calls = e.get("tool_calls_used") or len(e.get("call_log") or [])
        except (OSError, ValueError):
            pass
    tok = sum(est_tokens(t) for t in resp)
    raw = text.encode("utf-8")
    return dict(
        resp=len(resp),
        think_frac=sum(1 for t in resp if t.strip()) / len(resp),
        chars=len(text) - (len(resp) - 1),
        est_tok=tok,
        plan_tok=max(est_tokens(t) for t in resp[:3]),
        tok_call=tok / calls if calls else 0.0,
        fw=100 * sum(1 for w in words if w in FUNC) / len(words) if len(words) > 500 else float("nan"),
        zlib=len(zlib.compress(raw, 6)) / len(raw) if len(raw) > 2000 else float("nan"),
        qps=qps,
        recall=recall,
        calls=calls,
        completion=sum(completion) if completion else None,
    )


def fmt(x, nd=0):
    return "-" if x != x else f"{x:.{nd}f}"


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    out, min_tok, show_runs = None, 5000, False
    if "-o" in args:
        i = args.index("-o"); out = args[i + 1]; del args[i:i + 2]
    if "--min-tokens" in args:
        i = args.index("--min-tokens"); min_tok = int(args[i + 1]); del args[i:i + 2]
    if "--runs" in args:
        args.remove("--runs"); show_runs = True
    best_mode = "--best" in args
    if best_mode:
        args.remove("--best")
    lb = os.path.join(os.path.abspath(args[0]), "leaderboard")

    models = {}
    for d in sorted(os.listdir(lb)):
        m = re.match(r"(.+)-turn-(\d+)$", d)
        if not m:
            continue
        s = run_stats(os.path.join(lb, d))
        if s is None:
            continue
        name = m.group(1).replace("(max)", "")
        models.setdefault(name.lower(), {"name": name, "runs": []})["runs"].append((int(m.group(2)), s))

    keys = ["resp", "think_frac", "chars", "est_tok", "plan_tok", "tok_call", "fw", "zlib", "qps"]
    agg, excluded = [], []
    for v in models.values():
        runs = v["runs"]
        med = {k: st.median([s[k] for _, s in runs]) for k in ("think_frac", "est_tok")}
        a = {k: st.mean([s[k] for _, s in runs if s[k] == s[k]] or [float("nan")]) for k in keys}
        a.update(name=v["name"], turns=len(runs), best=max(s["qps"] for _, s in runs), runs=runs)
        (agg if med["think_frac"] >= 0.5 and med["est_tok"] >= min_tok else excluded).append(a)
    agg.sort(key=lambda a: -a["est_tok"])

    if best_mode:
        passing = sorted(((max(s["qps"] for _, s in v["runs"]), k) for k, v in models.items()
                          if max(s["qps"] for _, s in v["runs"]) > 0), reverse=True)
        qps_rank = {k: i for i, (_, k) in enumerate(passing, 1)}
        picked, no_pass = [], []
        for a in agg:
            t, s = max(a["runs"], key=lambda r: r[1]["qps"])
            (picked if s["qps"] > 0 else no_pass).append((a["name"], t, s))
        picked.sort(key=lambda p: p[2]["est_tok"])
        lines = [f"<!-- {len(picked)} thinking models with a passing run; {len(passing)} models pass overall -->",
                 "| 排名 | 模型 | 最佳轮次 | 估算思考 token | 思考字符数 | 开局规划 token | 每次工具调用思考 token | "
                 "completion_tokens | QPS | Recall | QPS 排名 | 每千思考 token 对应 QPS |",
                 "|------|------|----------|----------------|------------|----------------|------------------------|"
                 "-------------------|-----|--------|----------|--------------------------|"]
        for i, (name, t, s) in enumerate(picked, 1):
            comp = f"{s['completion']:,}" if s["completion"] else "—"
            lines.append(f"| {i} | {name} | turn-{t} | {s['est_tok']:,.0f} | {s['chars']:,} | {s['plan_tok']:,.0f} | "
                         f"{s['tok_call']:,.0f} | {comp} | {s['qps']:.2f} | {s['recall']:.4f} | "
                         f"{qps_rank[name.lower()]} | {1000 * s['qps'] / s['est_tok']:.1f} |")
        lines.append(f"<!-- thinking models without a passing run: "
                     + ", ".join(f"{n} (best turn-{t}, {s['est_tok']:,.0f} tok)" for n, t, s in no_pass) + " -->")
        lines.append(f"<!-- excluded (no or little visible thinking): "
                     + ", ".join(sorted(a["name"] for a in excluded)) + " -->")
        text = "\n".join(lines) + "\n"
        if out:
            with open(out, "w", encoding="utf-8") as fh:
                fh.write(text)
        else:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stdout.write(text)
        return

    lines = [f"# {len(agg)} thinking models (of {len(models)}); averages over turns; sorted by est_tok",
             "rank\tmodel\tturns\tresp\tthink_frac\tchars\test_tok\tplan_tok\ttok/call\tfw%\tzlib\tmean_qps\tbest_qps"]
    for i, a in enumerate(agg, 1):
        lines.append(f"{i}\t{a['name']}\t{a['turns']}\t{fmt(a['resp'])}\t{fmt(a['think_frac'], 2)}\t"
                     f"{fmt(a['chars'])}\t{fmt(a['est_tok'])}\t{fmt(a['plan_tok'])}\t{fmt(a['tok_call'])}\t"
                     f"{fmt(a['fw'], 1)}\t{fmt(a['zlib'], 3)}\t{fmt(a['qps'], 2)}\t{fmt(a['best'], 2)}")
        if show_runs:
            for t, s in sorted(a["runs"]):
                lines.append(f"\t  turn-{t}\t\t{s['resp']}\t{fmt(s['think_frac'], 2)}\t{s['chars']}\t"
                             f"{fmt(s['est_tok'])}\t{fmt(s['plan_tok'])}\t{fmt(s['tok_call'])}\t"
                             f"{fmt(s['fw'], 1)}\t{fmt(s['zlib'], 3)}\t{fmt(s['qps'], 2)}")
    lines.append(f"# excluded (no or little visible thinking): {len(excluded)}")
    lines.append("# " + ", ".join(f"{a['name']}(frac={a['think_frac']:.2f},tok={a['est_tok']:.0f})"
                                  for a in sorted(excluded, key=lambda a: a['name'].lower())))
    text = "\n".join(lines) + "\n"
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
