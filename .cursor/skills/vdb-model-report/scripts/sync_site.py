"""Sync benchmark data from vector-db-bench into the vector-db-bench.kcores.com site.

Does what the site's scripts/sync-data.sh does, plus copies DOCUMENTS/modelRegistry.json,
without needing bash (on this machine `bash` is WSL, which has no node):

  1. DOCUMENTS/modelRegistry.json -> <site>/src/data/modelRegistry.json
  2. results/leaderboard.json     -> <site>/src/data/leaderboard.json
  3. assets/images/{cover.jpg,yes.svg,no.svg} -> <site>/public/images/
  4. node <site>/scripts/generate-site-data.mjs --source-dir <repo>
     (regenerates techComparison / modelReports and copies the top-N reports)

Before copying, checks that every vectorTech optimization id and algorithm is defined in
<site>/src/data/vectorTechTaxonomy.json; missing ids abort the sync and are listed.

Usage:
  python sync_site.py <repo_root> [--site <site_root>] [--check]

  --site   defaults to <repo_root>/../vector-db-bench.kcores.com
  --check  only validate, copy nothing
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def missing_taxonomy(registry, taxonomy):
    algos = taxonomy.get("algorithms", {})
    opts = taxonomy.get("optimizations", {})
    missing = []
    for slug, entry in registry.items():
        vt = entry.get("vectorTech") or {}
        algo = vt.get("algorithm")
        if algo and algo not in algos:
            missing.append(f"{slug}: algorithm '{algo}'")
        for o in vt.get("optimizations", []):
            if o.get("id") not in opts:
                missing.append(f"{slug}: optimization '{o.get('id')}'")
    return missing


def resolve_key(registry, name):
    """Mirror of resolveRegistryKey() in the site's src/lib/modelMeta.ts."""
    if name in registry:
        return name
    stripped = re.sub(r"\([^)]+\)$", "", name)
    if stripped != name and stripped in registry:
        return stripped
    for k in registry:
        if k.lower() in (name.lower(), stripped.lower()):
            return k
    for k, v in registry.items():
        for a in v.get("aliases") or []:
            if isinstance(a, str) and a.lower() in (name.lower(), stripped.lower()):
                return k
    return None


def unregistered_models(registry, leaderboard):
    best = {}
    for e in leaderboard:
        if e.get("recall_passed") and e.get("qps", 0) > best.get(e["model_name"], -1):
            best[e["model_name"]] = e["qps"]
    return [(n, q) for n, q in sorted(best.items(), key=lambda x: -x[1]) if not resolve_key(registry, n)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--site")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    repo = os.path.abspath(a.repo)
    site = os.path.abspath(a.site or os.path.join(repo, "..", "vector-db-bench.kcores.com"))
    data = os.path.join(site, "src", "data")
    if not os.path.isfile(os.path.join(site, "scripts", "generate-site-data.mjs")):
        sys.exit(f"error: site repo not found at {site} (use --site)")

    src_registry = os.path.join(repo, "DOCUMENTS", "modelRegistry.json")
    registry = load(src_registry)
    site_registry = load(os.path.join(data, "modelRegistry.json"))
    taxonomy = load(os.path.join(data, "vectorTechTaxonomy.json"))

    added = [k for k in registry if k not in site_registry]
    changed = [k for k in registry if k in site_registry and registry[k] != site_registry[k]]
    site_only = [k for k in site_registry if k not in registry]
    print(f"registry: repo={len(registry)} site={len(site_registry)}")
    print(f"  new: {added}")
    print(f"  changed: {changed}")
    if site_only:
        print(f"  WARNING site-only entries (would be dropped): {site_only}")

    missing = missing_taxonomy(registry, taxonomy)
    if missing:
        print("error: ids missing from src/data/vectorTechTaxonomy.json "
              "(add {\"zh\": ..., \"en\": ...} under optimizations/algorithms):")
        for m in missing:
            print("  -", m)
        sys.exit(1)
    print("taxonomy: OK")

    unreg = unregistered_models(registry, load(os.path.join(repo, "results", "leaderboard.json")))
    if unreg:
        print(f"WARNING {len(unreg)} leaderboard models have no registry entry (no Vector Tech on the site):")
        for n, q in unreg:
            print(f"  - {n} ({q:.2f} QPS)")
    else:
        print("leaderboard coverage: OK")

    if a.check:
        return
    if site_only:
        sys.exit("error: refusing to drop site-only registry entries; merge them into DOCUMENTS first")

    shutil.copyfile(src_registry, os.path.join(data, "modelRegistry.json"))
    shutil.copyfile(os.path.join(repo, "results", "leaderboard.json"),
                    os.path.join(data, "leaderboard.json"))
    img_dst = os.path.join(site, "public", "images")
    os.makedirs(img_dst, exist_ok=True)
    for name in ("cover.jpg", "yes.svg", "no.svg"):
        p = os.path.join(repo, "assets", "images", name)
        if os.path.isfile(p):
            shutil.copyfile(p, os.path.join(img_dst, name))
    print("copied: modelRegistry.json, leaderboard.json, images")

    proc = subprocess.run(
        ["node", os.path.join(site, "scripts", "generate-site-data.mjs"), "--source-dir", repo],
        cwd=site, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    for line in (proc.stdout + proc.stderr).splitlines():
        if line.startswith("[debug] report") or line.startswith("[debug] preferred"):
            continue
        print(line)
    if proc.returncode != 0:
        sys.exit(f"error: generate-site-data.mjs exited {proc.returncode}")


if __name__ == "__main__":
    main()
