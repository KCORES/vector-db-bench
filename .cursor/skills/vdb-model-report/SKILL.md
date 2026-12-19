---
name: vdb-model-report
description: Analyzes vector-db-bench agent run logs (eval_log.json call_log, benchmarks/, profiling/, src/, src_best_qps/) for one model's three turns and writes the Chinese final report final-report-{model}.md in the Kimi-K3 8-section format, including the best-QPS Agent Loop timeline, mermaid QPS curve and three-turn comparison, then registers the model in DOCUMENTS/modelRegistry.json and syncs the data to the vector-db-bench.kcores.com site. Use when the user asks to generate, update or verify a model test report / 最终报告 / 测试报告 / 迭代过程 for a leaderboard/<model>-turn-N run.
---

# vdb-model-report

Write `leaderboard/<best-run>/final-report-<model-name>.md` for one model, from its three runs `leaderboard/<model>-turn-{1,2,3}`, and add (or update) the model's entry in `DOCUMENTS/modelRegistry.json`.

All scripts live in `scripts/`, take CLI args, are read-only, and print UTF-8. Run them from the repo root with `python .cursor/skills/vdb-model-report/scripts/<name>.py ...`. On Windows PowerShell, always use the `-o <file>` option (where available) instead of `>` / `Out-File`, which re-encodes Chinese text as GBK.

## Workflow

Copy this checklist and track progress:

```
- [ ] 1. Pick the best turn
- [ ] 2. Extract the best turn
- [ ] 3. Build the Agent Loop timeline
- [ ] 4. Leaderboard snapshot
- [ ] 5. Read the code
- [ ] 6. Write the report
- [ ] 7. Verify
- [ ] 8. Recompute every ratio
- [ ] 9. Register the model in DOCUMENTS/modelRegistry.json
- [ ] 10. Sync to the vector-db-bench.kcores.com site
```

**1. Pick the best turn**

```
python .cursor/skills/vdb-model-report/scripts/summary.py . <model-prefix>
```

One TSV row per turn: best qps / recall / queries, benchmark file count, tool calls, first benchmark call, build and correctness failures, the call that produced the best result (`finish` = the finish-phase 10K run), and a route guess for `src_best_qps/` and `src/`. The best turn is the highest `qps` among rows with recall ≥ 0.95. Rows with qps 0 / `skeleton` routes are empty runs; still list them in 1.5. The route guess is a regex heuristic: confirm it in step 5 before writing it down.

**2. Extract the best turn**

```
python .cursor/skills/vdb-model-report/scripts/extract.py leaderboard/<run> -o <tmp>/<run>.txt
```

Gives metadata, `best_benchmark`, every benchmark file (with latency percentiles and duration), raw profiling, a full call timeline with `const`/`static` diffs per write, and whether `src/` equals `src_best_qps/`.

**3. Build the Agent Loop timeline** (for all three turns)

```
python .cursor/skills/vdb-model-report/scripts/loop_timeline.py leaderboard/<run> --md -o <tmp>/<run>.loop.md
```

Output: `STATS` json, merged timeline table, benchmark list mapped to calls, and a ready-made mermaid `xychart-beta` block. Copy the chart block verbatim into 1.4. Curate the table for 1.3 (see [methodology.md](methodology.md)); never paste the raw table.

To see what a specific write changed:

```
python .cursor/skills/vdb-model-report/scripts/wdiff.py leaderboard/<run> src/db.rs <idxA> <idxB>
```

**4. Leaderboard snapshot**

```
python .cursor/skills/vdb-model-report/scripts/snapshot.py . --top 25
```

Deduplicated best passing run per model. Use it for the ranking table in section 一 and say how many models the snapshot covers.

**5. Read the code**

Read `src_best_qps/` (or `src/` if the best result is the finish run or the two are identical). Identify the algorithm, key constants, distance kernel, data layout, locking/concurrency, and anything left in the hot path. Every code citation must use `startLine:endLine:leaderboard/<run>/src.../file.rs` with exact line numbers.

**6. Write the report**

Follow [report-template.md](report-template.md) exactly: 8 top-level sections, with 1.1–1.5 in section 一. Chinese prose, UTF-8, full sentences, no invented numbers.

**7. Verify**

```
python .cursor/skills/vdb-model-report/scripts/verify.py leaderboard/<run>/final-report-<model>.md
```

Checks UTF-8, the 8 sections, 1.3/1.4/1.5, that best qps/recall/avg/p99 are mentioned, that every mermaid `line [...]` equals the benchmark files, and that every code reference's first/last lines match the source. Fix and re-run until `[OK]`.

**8. Recompute every ratio**

Write a throwaway Python list of `(name, computed, claimed)` for each percentage / "N 倍" in the report and check them. "比 X 高 n%" is `a/b-1`; "是 X 的 n 倍" is `a/b`; "变成原来的 n 倍" is the same as "是 X 的 n 倍"; avoid "涨了 n 倍" (ambiguous).

**9. Register the model** (always; a report is not finished until this is done)

```
python .cursor/skills/vdb-model-report/scripts/registry_bench.py . <model-prefix> <best-turn>
```

Prints the `benchmark` block from the three `eval_log.json` files. Add an entry for the model to `DOCUMENTS/modelRegistry.json` (or update it if the slug already exists) with that block plus `keyTech`, `vectorTech` and `techComparison` taken from the report. Field rules, the optimization-id vocabulary and the validation command are in [registry.md](registry.md).

**10. Sync to the site** (always, after step 9)

The website repo `vector-db-bench.kcores.com` sits next to this repo and keeps its own copies of the registry and leaderboard. Sync them with:

```
python .cursor/skills/vdb-model-report/scripts/sync_site.py . --check
python .cursor/skills/vdb-model-report/scripts/sync_site.py .
```

`--check` compares the two registries and validates every `vectorTech` id against the site's `src/data/vectorTechTaxonomy.json`. If it lists missing ids (any new id added in step 9), add them there as `"<id>": {"zh": "...", "en": "..."}` under `optimizations` (or `algorithms`), with a Python `json.load`/`json.dump(indent=2, ensure_ascii=False)` edit, then re-run. The second command copies `DOCUMENTS/modelRegistry.json`, `results/leaderboard.json` and the images, then runs the site's `scripts/generate-site-data.mjs`, which regenerates Technical Comparison / Top Solutions and copies the reports of the top 15 models only (a model ranked lower gets leaderboard data but no report page). It must end with `Generated 15 Technical Comparison entries and 15 model reports.`

Do not run the site's `bash scripts/sync-data.sh` from PowerShell: `bash` there is WSL without `node`, and that script does not copy the registry. Optionally confirm with `npm run build` in the site repo. Do not commit or deploy unless the user asks.

## Key facts about the harness

- `src_best_qps/` is backed up only when an interactive `run_benchmark` sets a new best. The finish phase runs a 10K benchmark on `src/`; that file has no matching `run_benchmark` call (shown as `finish` / `F`).
- If the best result is the finish run, the cited code is `src/`, and `src_best_qps/` may be an older snapshot. Say so explicitly.
- `run_benchmark` compiles the project itself; a compile error appears as a benchmark `ERROR`.
- 1K short tests and 10K long tests are not directly comparable; concurrency-1 runs or runs with a different concurrency are not comparable either. Mark them in tables and chart notes.
- A benchmark with recall < 0.95 does not count, however high its QPS.

## Additional resources

- Section-by-section template and wording rules: [report-template.md](report-template.md)
- How to read the logs, curate the timeline, and judge stability: [methodology.md](methodology.md)
- modelRegistry.json entry fields and vocabulary: [registry.md](registry.md)
