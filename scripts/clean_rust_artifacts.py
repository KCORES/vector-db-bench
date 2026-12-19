#!/usr/bin/env python3
"""
Clean Rust Cargo `target/` directories and leaderboard generated artifacts.

Removes:
  - Project crate build dirs: agent/target, benchmark/target, skeleton/target
    (plus any other top-level directory that contains Cargo.toml)
  - leaderboard/<entry>/target/
  - leaderboard/<entry>/base_vectors_merged.json

Default is dry-run. Pass --apply to actually delete.

Usage:
  python scripts/clean_rust_artifacts.py
  python scripts/clean_rust_artifacts.py --dry-run
  python scripts/clean_rust_artifacts.py --apply
  python scripts/clean_rust_artifacts.py --repo-root . --apply
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_CRATES = ("agent", "benchmark", "skeleton")
MERGED_VECTORS = "base_vectors_merged.json"
TARGET_DIR = "target"


@dataclass(frozen=True)
class Artifact:
    path: Path
    kind: str  # "dir" or "file"
    label: str
    size: int


def format_size(num_bytes: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def path_size(path: Path) -> int:
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0

    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _e: None):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def is_leaderboard_entry(path: Path) -> bool:
    return path.is_dir() and not path.name.startswith(".") and path.name != TARGET_DIR


def collect_project_crates(repo_root: Path) -> list[Path]:
    crates: list[Path] = []
    seen: set[Path] = set()

    for name in PROJECT_CRATES:
        crate = repo_root / name
        if crate.is_dir() and (crate / "Cargo.toml").is_file():
            crates.append(crate)
            seen.add(crate.resolve())

    for child in sorted(repo_root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name in ("leaderboard", "data", "results", "scripts"):
            continue
        if not (child / "Cargo.toml").is_file():
            continue
        resolved = child.resolve()
        if resolved not in seen:
            crates.append(child)
            seen.add(resolved)

    return crates


def collect_artifacts(repo_root: Path, leaderboard_dir: Path) -> list[Artifact]:
    artifacts: list[Artifact] = []

    for crate in collect_project_crates(repo_root):
        target = crate / TARGET_DIR
        if target.is_dir():
            artifacts.append(
                Artifact(
                    path=target,
                    kind="dir",
                    label=f"crate {crate.name}",
                    size=path_size(target),
                )
            )

    if leaderboard_dir.is_dir():
        for entry in sorted(leaderboard_dir.iterdir()):
            if not is_leaderboard_entry(entry):
                continue

            target = entry / TARGET_DIR
            if target.is_dir():
                artifacts.append(
                    Artifact(
                        path=target,
                        kind="dir",
                        label=f"leaderboard {entry.name}",
                        size=path_size(target),
                    )
                )

            merged = entry / MERGED_VECTORS
            if merged.is_file():
                artifacts.append(
                    Artifact(
                        path=merged,
                        kind="file",
                        label=f"leaderboard {entry.name}",
                        size=path_size(merged),
                    )
                )

    return artifacts


def remove_artifact(artifact: Artifact) -> None:
    if artifact.kind == "file":
        artifact.path.unlink()
    else:
        shutil.rmtree(artifact.path)


def relpath(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Clean Rust target/ build directories and "
            "leaderboard base_vectors_merged.json files"
        )
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--leaderboard-dir",
        default=None,
        help="Leaderboard directory (default: <repo-root>/leaderboard)",
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        help="Preview deletions without removing anything (default)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete the collected artifacts",
    )
    args = parser.parse_args()

    if args.dry_run and args.apply:
        print("Error: --dry-run and --apply cannot be used together", file=sys.stderr)
        return 2

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent
    leaderboard_dir = (
        Path(args.leaderboard_dir).resolve()
        if args.leaderboard_dir
        else repo_root / "leaderboard"
    )
    dry_run = not args.apply

    if not repo_root.is_dir():
        print(f"Error: not a directory: {repo_root}", file=sys.stderr)
        return 1

    artifacts = collect_artifacts(repo_root, leaderboard_dir)
    if dry_run:
        print("Dry-run mode (no deletions). Use --apply to remove artifacts.\n")

    if not artifacts:
        print("No matching artifacts found.")
        return 0

    dirs = 0
    files = 0
    total_size = 0
    for artifact in artifacts:
        kind = "dir " if artifact.kind == "dir" else "file"
        print(
            f"  {kind}  {format_size(artifact.size):>10}  "
            f"{relpath(artifact.path, repo_root)}  ({artifact.label})"
        )
        if artifact.kind == "dir":
            dirs += 1
        else:
            files += 1
        total_size += artifact.size

        if dry_run:
            continue
        try:
            remove_artifact(artifact)
        except OSError as e:
            print(f"  ERROR removing {artifact.path}: {e}", file=sys.stderr)
            return 1

    print()
    action = "Would remove" if dry_run else "Removed"
    print(
        f"{action}: {files} file(s), {dirs} target dir(s), "
        f"{format_size(total_size)} total."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
