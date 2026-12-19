# Methodology

## Run directory layout

```
leaderboard/<model>-turn-N/
├── eval_log.json        # model meta, best_benchmark, call_log
├── agent_log.jsonl      # raw LLM transcript (rarely needed)
├── benchmarks/benchmark_NNN.json
├── profiling/report_NNN.txt
├── src/                 # final code (what the finish run used)
└── src_best_qps/        # snapshot at the last interactive new best
```

`call_log` entries: `{index, tool, input.params, output, timestamp, duration_ms}`.

| tool | useful output fields |
|------|----------------------|
| write_file / edit_file | `params.path`, `params.content` / `old_string`+`new_string` |
| build_project | `success`, `message` |
| run_correctness_test | `passed`, `recall`, `message` (timeouts appear here) |
| run_benchmark | `qps`, `recall`, `total_queries`; params `concurrency`, `max_queries`; compile error or timeout → no `qps` |
| run_profiling | `top_functions[].function / percentage` |
| finish | — |

## Mapping benchmarks to calls

Benchmark files are numbered in creation order. `loop_timeline.py` matches each file to a `run_benchmark` call by identical QPS; a file without a match is the finish-phase run (`F` in the chart). Benchmark calls that returned an error produce no file.

## Curating the 1.3 timeline

Start from the `.loop.md` table and compress it to 12–20 rows:

1. Merge the opening reads into one row (`1-5 | 读文件 | — | 阅读骨架`).
2. Merge "write → build → correctness → benchmark" for one idea into one row, labelled by the idea and showing the benchmark result `qps / recall`.
3. Keep every failure as its own row (or grouped if identical), with the error in plain words: borrow error, missing import, `f64: Ord`, `*const f32` not `Sync`, timeout after 600 s, Recall 0.1000.
4. Keep profiling rows with the top function and percentage.
5. Bold the best row. End with the finish row if a finish benchmark exists.
6. Before describing what a write did, check it with `wdiff.py` or the const diff; do not guess from the next result.

Then split the run into 2–4 phases (bootstrap / algorithm switch / quantization / tuning / failed tail), each with the call range and one sentence of judgement.

Useful derived facts:

- **First benchmark call**: how much budget was spent before any measurement. Under ~16 is fast; above ~25 means the model was stuck on correctness.
- **Failure count** (build + correctness) and whether the same failure repeats (same recall value twice means the fix missed the cause).
- **Benchmark count and size**: many tiny tests (200–400 queries) are cheap but noisy; consistent 10K tests are expensive but reliable.
- **Last write after last benchmark**: the final change was never validated; if the finish run is the best, call it a successful last gamble; if it collapsed, say how much was lost.

## Reading the QPS curve (1.4)

Describe the shape and attribute each big move:

- **Algorithm switch** (brute force → IVF / HNSW): usually the largest jump, 4–80×.
- **Data reduction** (SQ8 / int8 / f16 / PQ, fewer probes, smaller ef): tens of percent per step.
- **Kernel / layout work** (interleaving, prefetch, record layout): 5–35 %.
- **Self-inflicted fixes** (removing a clone, fixing missing upper-layer routing): big jumps that do not reflect skill.
- **Out-of-bound probes**: high QPS with recall < 0.95; note whether the model deliberately probed and then restored.
- **Non-comparable points**: concurrency 1, different concurrency, different query counts.

## Three-turn comparison (1.5)

For each turn, record best QPS / recall / query count, benchmark files, tool calls, algorithm route, and key failures. Confirm the route of non-best turns from their `src/` constants (`summary.py` route guess + a quick look at the code), and note empty or interrupted runs (few calls, no writes, skeleton code). Also check `results/` for extra runs of the same model that never produced a turn directory.

Judge stability by:

- **best / worst valid ratio**: ≈1.0–1.3× is stable; ≥2× means the outcome depends on the first algorithm choice or on debugging luck.
- **route consistency**: did all turns pick the same family?
- **cause of the gap**: algorithm choice, parameter tightness (recall margin left unused), or budget lost to correctness bugs.

## Comparability and ranking

- The snapshot ranks the best passing run per model across `leaderboard/`, merging `(max)` suffixes. Report the model count.
- Never compare a 1K short-test QPS with a 10K long-test QPS without saying so.
- Bandwidth sanity check for brute force: `qps × 512 MB` ≈ effective memory bandwidth.
- Lock sanity check: `qps × avg_latency_s ≈ concurrency` means requests are serialized.
