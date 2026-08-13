#!/usr/bin/env python3
"""
Remove redundant artifacts under leaderboard/ entries (Rust benchmark runs).

For each direct subdirectory of leaderboard/ (same rules as rebuild_leaderboard:
skip hidden dirs and a top-level folder literally named "target"):

  - Deletes base_vectors_merged.json if present (generated benchmark data; gitignored)
  - Deletes the target/ directory if present (Cargo build output)

Default is dry-run. Pass --apply to actually remove paths.

Usage:
  python scripts/clean_leaderboard_artifacts.py
  python scripts/clean_leaderboard_artifacts.py --apply
  python scripts/clean_leaderboard_artifacts.py --leaderboard-dir ./leaderboard --apply
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

MERGED_VECTORS = "base_vectors_merged.json"
TARGET_DIR = "target"


def is_leaderboard_entry_dir(leaderboard_dir: str, entry_name: str) -> bool:
    path = os.path.join(leaderboard_dir, entry_name)
    if not os.path.isdir(path):
        return False
    if entry_name.startswith("."):
        return False
    if entry_name == TARGET_DIR:
        return False
    return True


def collect_removables(entry_dir: str) -> tuple[str | None, str | None]:
    """Returns (path to merged json or None, path to target dir or None)."""
    merged = os.path.join(entry_dir, MERGED_VECTORS)
    target = os.path.join(entry_dir, TARGET_DIR)
    merged_path = merged if os.path.isfile(merged) else None
    target_path = target if os.path.isdir(target) else None
    return merged_path, target_path


def remove_path(path: str, dry_run: bool) -> None:
    if dry_run:
        return
    if os.path.isfile(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean base_vectors_merged.json and target/ under leaderboard entries"
    )
    parser.add_argument(
        "--leaderboard-dir",
        default="./leaderboard",
        help="Path to leaderboard directory (default: ./leaderboard)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files and directories (default: dry-run only)",
    )
    args = parser.parse_args()

    leaderboard_dir = os.path.normpath(args.leaderboard_dir)
    dry_run = not args.apply

    if not os.path.isdir(leaderboard_dir):
        print(f"Error: not a directory: {leaderboard_dir}", file=sys.stderr)
        return 1

    if dry_run:
        print("Dry-run mode (no deletions). Use --apply to remove artifacts.\n")

    total_files = 0
    total_dirs = 0
    entries_touched = 0

    for entry_name in sorted(os.listdir(leaderboard_dir)):
        if not is_leaderboard_entry_dir(leaderboard_dir, entry_name):
            continue
        entry_dir = os.path.join(leaderboard_dir, entry_name)
        merged_path, target_path = collect_removables(entry_dir)
        if not merged_path and not target_path:
            continue

        entries_touched += 1
        print(f"[{entry_name}]")
        if merged_path:
            print(f"  file: {merged_path}")
            total_files += 1
            try:
                remove_path(merged_path, dry_run)
            except OSError as e:
                print(f"  ERROR removing file: {e}", file=sys.stderr)
                return 1
        if target_path:
            print(f"  dir:  {target_path}")
            total_dirs += 1
            try:
                remove_path(target_path, dry_run)
            except OSError as e:
                print(f"  ERROR removing directory: {e}", file=sys.stderr)
                return 1

    print()
    if entries_touched == 0:
        print("No matching artifacts found.")
    else:
        action = "Would remove" if dry_run else "Removed"
        print(
            f"{action}: {total_files} file(s), {total_dirs} target dir(s) "
            f"across {entries_touched} entr(ies)."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
