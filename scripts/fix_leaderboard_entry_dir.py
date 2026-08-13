#!/usr/bin/env python3
"""
Fill missing/stale entry_dir fields in results/leaderboard.json.

Matching strategy (in order):
  1. Exact QPS + recall against eval_log best/last_benchmark of each leaderboard/ dir
  2. Exact QPS + recall against benchmarks/*.json of unused dirs
  3. Leave unmatched entries as-is and report them

Also clears entry_dir values that point to non-existent directories, then rematches.

Usage:
    python scripts/fix_leaderboard_entry_dir.py
    python scripts/fix_leaderboard_entry_dir.py --dry-run
    python scripts/fix_leaderboard_entry_dir.py --keep-unmatched
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_dir_index(leaderboard_dir: Path) -> list[dict]:
    """Index every entry dir with candidate (qps, recall) scores."""
    index: list[dict] = []
    for entry in sorted(leaderboard_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == "target":
            continue

        scores: list[tuple[float, float, str]] = []
        eval_log = entry / "eval_log.json"
        if eval_log.is_file():
            try:
                data = json.loads(eval_log.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
            for key in ("best_benchmark", "last_benchmark"):
                bench = data.get(key) or {}
                if "qps" in bench and "recall" in bench:
                    scores.append((float(bench["qps"]), float(bench["recall"]), key))

        bench_dir = entry / "benchmarks"
        if bench_dir.is_dir():
            for path in sorted(bench_dir.glob("benchmark_*.json")):
                try:
                    bench = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if "qps" in bench and "recall" in bench:
                    scores.append((float(bench["qps"]), float(bench["recall"]), path.name))

        # Deduplicate identical (qps, recall) while keeping first source.
        seen: set[tuple[float, float]] = set()
        unique_scores = []
        for qps, recall, source in scores:
            key = (qps, recall)
            if key in seen:
                continue
            seen.add(key)
            unique_scores.append({"qps": qps, "recall": recall, "source": source})

        index.append({"dir": entry.name, "scores": unique_scores})
    return index


def almost_equal(a: float, b: float, eps: float = 1e-9) -> bool:
    return abs(a - b) <= eps


def find_matches(
    qps: float,
    recall: float,
    index: list[dict],
    used_dirs: set[str],
) -> list[tuple[str, str]]:
    matches: list[tuple[str, str]] = []
    for item in index:
        if item["dir"] in used_dirs:
            continue
        for score in item["scores"]:
            if almost_equal(score["qps"], qps) and almost_equal(score["recall"], recall):
                matches.append((item["dir"], score["source"]))
                break
    return matches


def preferred_field_order(entry: dict) -> dict:
    order = [
        "model_name",
        "entry_dir",
        "qps",
        "recall",
        "recall_passed",
        "tool_calls_used",
        "result_source",
        "timestamp",
    ]
    ordered = {key: entry[key] for key in order if key in entry}
    for key, value in entry.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def fix_leaderboard(
    leaderboard_path: Path,
    leaderboard_dir: Path,
    dry_run: bool = False,
    keep_unmatched: bool = False,
) -> int:
    entries = json.loads(leaderboard_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        print("Error: leaderboard.json must be a JSON array", file=sys.stderr)
        return 1

    index = load_dir_index(leaderboard_dir)
    existing_dirs = {item["dir"] for item in index}

    used_dirs: set[str] = set()
    for entry in entries:
        entry_dir = entry.get("entry_dir")
        if isinstance(entry_dir, str) and entry_dir in existing_dirs:
            used_dirs.add(entry_dir)

    filled = 0
    cleared_stale = 0
    dropped = 0
    ambiguous: list[str] = []
    unmatched: list[str] = []
    kept: list[dict] = []

    for entry in entries:
        entry_dir = entry.get("entry_dir")
        if isinstance(entry_dir, str) and entry_dir not in existing_dirs:
            # Stale pointer; free it for rematch.
            del entry["entry_dir"]
            cleared_stale += 1
            entry_dir = None

        if entry.get("entry_dir"):
            kept.append(entry)
            continue

        qps = float(entry.get("qps") or 0.0)
        recall = float(entry.get("recall") or 0.0)
        matches = find_matches(qps, recall, index, used_dirs)

        label = (
            f"{entry.get('model_name')} qps={qps:.4f} recall={recall:.6f} "
            f"ts={str(entry.get('timestamp', ''))[:19]}"
        )

        if len(matches) == 1:
            entry["entry_dir"] = matches[0][0]
            used_dirs.add(matches[0][0])
            filled += 1
            kept.append(entry)
            print(f"  [FILL] {label} -> {matches[0][0]} ({matches[0][1]})")
        elif len(matches) > 1:
            dirs = ", ".join(m[0] for m in matches)
            ambiguous.append(f"{label} candidates=[{dirs}]")
            print(f"  [AMBIG] {label} candidates=[{dirs}]")
            if keep_unmatched:
                kept.append(entry)
        else:
            unmatched.append(label)
            if keep_unmatched:
                kept.append(entry)
                print(f"  [MISS] {label}")
            else:
                dropped += 1
                print(f"  [DROP] {label}")

    entries = [preferred_field_order(e) for e in kept]
    still_missing = sum(1 for e in entries if "entry_dir" not in e)

    print()
    print(f"Cleared stale entry_dir: {cleared_stale}")
    print(f"Filled missing entry_dir: {filled}")
    print(f"Dropped unmatched orphans: {dropped}")
    print(f"Ambiguous: {len(ambiguous)}")
    print(f"Unmatched kept: {len(unmatched) if keep_unmatched else 0}")
    print(f"Final entries: {len(entries)}")
    print(f"Still missing entry_dir: {still_missing}")

    if dry_run:
        print("Dry run only; no file written.")
        return 0 if still_missing == 0 and not ambiguous else 2

    leaderboard_path.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Updated {leaderboard_path}")
    return 0 if still_missing == 0 and not ambiguous else 2


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Fix missing entry_dir in leaderboard.json")
    parser.add_argument(
        "--input",
        default=str(repo_root / "results" / "leaderboard.json"),
        help="Path to leaderboard.json",
    )
    parser.add_argument(
        "--leaderboard-dir",
        default=str(repo_root / "leaderboard"),
        help="Path to leaderboard/ entry directories",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    parser.add_argument(
        "--keep-unmatched",
        action="store_true",
        help="Keep entries that cannot be matched to an existing leaderboard/ directory",
    )
    args = parser.parse_args()

    code = fix_leaderboard(
        Path(args.input),
        Path(args.leaderboard_dir),
        dry_run=args.dry_run,
        keep_unmatched=args.keep_unmatched,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
