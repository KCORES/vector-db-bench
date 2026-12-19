# modelRegistry.json entry

Every finished report must be registered in `DOCUMENTS/modelRegistry.json`. The file is one JSON object keyed by slug; append the new entry at the end.

## Fields

| Field | Content |
|-------|---------|
| key / `slug` | Lowercase model name without the `(max)` suffix, e.g. `claude-fable-5.2`, `deepseek-v4.1-flash-1214` |
| `shortName` | Display name, e.g. `Claude Fable 5.2`, `GPT-6.3 Astra` |
| `reasoningEffort` | `eval_log.json` → `reasoning_effort` (omit if absent) |
| `color` | Hex color not used by any other entry; pick a shade close to the same vendor family |
| `reportFile` | `final-report-<model>.md` |
| `reportSourceDir` | Best run directory name, e.g. `claude-fable-5.2-turn-1` |
| `benchmark` | Output of `scripts/registry_bench.py` — never type the numbers by hand |
| `keyTech.zh` / `keyTech.en` | One line with the route, matching the report's 1.1 section; same style as existing entries (`HNSW分层近邻图(M=16/M0=32) + ... + 24候选f32精排`) |
| `vectorTech.algorithm` | One of the existing values: `hnsw`, `vamana`, `ivf-flat`, `ivf-sq8`, `ivf-pq`, `hierarchical-ivf`, `hierarchical-ivf-sq8`, `brute-force` |
| `vectorTech.optimizations` | List of `{ "id": ..., "value"?: ... }`; reuse existing ids where they fit (see below), add a new kebab-case id only for a genuinely new technique, and also define it in the site's `src/data/vectorTechTaxonomy.json` (SKILL.md step 10) |
| `techComparison` | `scanRatio` (% of the dataset scanned per query, 0 for graphs), `clusters`, `nprobe`, `kmeansIterations` (0 when not IVF), `fma`, `batchDistancePrefetch` (bools), and zh/en strings for `topkStrategy`, `dataLayout`, `searchParallel` |

Common optimization ids: `graph-degree` (value `M=16/M0=32` or `R=48`), `clusters`, `probes`, `kmeans-rounds`, `rerank-candidates` (value = count), `f32-rerank`, `f64-rerank`, `exact-distance`, `lossless-u8`, `sq8-navigation`, `sq8-coarse`, `u8-coarse`, `f16-navigation`, `pq-subspaces`, `adc`, `avx2`, `avx512`, `avx512bw`, `avx512-vnni`, `software-prefetch`, `batch-prefetch`, `neighbor-diversity`, `robust-prune` (value = alpha), `huge-pages`, `rayon-parallel`, `csr-layout`, `contiguous-layout`, `frozen-snapshot`, `insertion-sort`, `binary-heap`. List all current ids with:

```
python -c "import json,collections;d=json.load(open('DOCUMENTS/modelRegistry.json',encoding='utf-8'));print(collections.Counter(o['id'] for v in d.values() for o in v.get('vectorTech',{}).get('optimizations',[])))"
```

The site finds an entry for a leaderboard `model_name` by exact key, then the key without a `(...)` suffix, then case-insensitively, then via an optional `"aliases": [...]` list. If the leaderboard name differs from the key (e.g. `HunYuan3` vs `tencent/hunyuan3`), add the leaderboard name to `aliases` instead of creating a duplicate entry. `sync_site.py --check` lists leaderboard models that match no entry; each of those shows no Vector Tech on the site.

## Writing the entry

Edit with a small Python script (`json.load` → add key → `json.dump(d, f, ensure_ascii=False, indent=4)` plus a trailing newline, UTF-8, `\n` line endings) so the file stays valid and Chinese is not escaped. Do not use PowerShell redirection.

Then check:

```
python -c "import json,os;d=json.load(open('DOCUMENTS/modelRegistry.json',encoding='utf-8'));v=d['<slug>'];print(len(d),os.path.exists(os.path.join('leaderboard',v['reportSourceDir'],v['reportFile'])),v['benchmark']['qps'])"
```

The QPS must equal the report's headline QPS, and the report file must exist.
