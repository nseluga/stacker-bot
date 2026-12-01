"""
One-time move of a milestone's results folder from one flat folder to the layout
evaluate_agents.run_results_dir and CHECKS_SUBDIR expect (results reorg, stage 5 close):
  runs/<run>/   every file that scores one training run (curves, per-deal files, summaries,
                same-curve checks); the run name is the part of the file name before
                "_eval_dev_n" or "_same_curve_vs_"
  checks/       mutation records and the throughput, round-trip and early probe files
  top level     everything else: arm lists, plots, verdict and width tables
Tracked files move with git mv, so history follows them; untracked ones are renamed. Nothing is
overwritten: a destination that exists stops the script before anything moves.

Usage:
    .venv/bin/python scripts/reorg_results.py --dry-run
    .venv/bin/python scripts/reorg_results.py
"""

import argparse
import subprocess
from pathlib import Path

from evaluate_agents import CHECKS_SUBDIR, RESULTS_ROOT, run_results_dir

DEFAULT_RESULTS_DIR = RESULTS_ROOT / "specialist_explore"
# A run's file names start with the run name and then one of these.
RUN_MARKERS = ("_eval_dev_n", "_same_curve_vs_")
# File name starts of the checks: mutation records, throughput and round-trip probes, and the
# stage's first probe runs (their names are not training runs the arm lists read).
CHECK_PREFIXES = ("mutation_check", "4p1d_round_trip", "4p1d_throughput", "probe14_",
                  "probe_a24_")


def destination(results_dir, name):
    """
    Where one top-level file belongs. name: the file name.
    Returns the new path, or None for a file that stays at the top level.
    """
    for prefix in CHECK_PREFIXES:
        if name.startswith(prefix):
            return results_dir / CHECKS_SUBDIR / name
    for marker in RUN_MARKERS:
        if marker in name:
            run = name.split(marker)[0]
            return run_results_dir(results_dir, run) / name
    return None


def tracked_names(results_dir):
    """Names of the top-level files git tracks in results_dir; empty outside a git checkout."""
    listed = subprocess.run(["git", "ls-files", "."], cwd=results_dir, capture_output=True,
                            text=True)
    names = set()
    if listed.returncode != 0:
        return names
    for line in listed.stdout.splitlines():
        # A path with a slash is already inside a subfolder.
        if "/" not in line:
            names.add(line)
    return names


def count_files(results_dir):
    """Every file under results_dir, at any depth."""
    total = 0
    for path in results_dir.rglob("*"):
        if path.is_file():
            total += 1
    return total


def move_all(results_dir, dry_run):
    """
    Moves every top-level file of results_dir to its destination.
    Returns a list of (old path, new path). Raises SystemExit if a destination exists or the
    file count changes.
    """
    moves = []
    for path in sorted(results_dir.iterdir()):
        if not path.is_file():
            continue
        target = destination(results_dir, path.name)
        if target is not None:
            moves.append((path, target))
    # Check every destination before the first move, so a clash leaves the folder untouched.
    for old_path, new_path in moves:
        if new_path.exists():
            raise SystemExit(f"{new_path} exists; nothing moved")
    if dry_run:
        return moves

    tracked = tracked_names(results_dir)
    before = count_files(results_dir)
    for old_path, new_path in moves:
        new_path.parent.mkdir(parents=True, exist_ok=True)
        if old_path.name in tracked:
            subprocess.run(["git", "mv", old_path.name, str(new_path.relative_to(results_dir))],
                           cwd=results_dir, check=True)
        else:
            old_path.rename(new_path)
    after = count_files(results_dir)
    if after != before:
        raise SystemExit(f"file count changed: {before} before, {after} after")
    return moves


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="print the moves, move nothing")
    args = parser.parse_args()
    moves = move_all(args.results_dir, args.dry_run)
    for old_path, new_path in moves:
        print(f"{old_path.relative_to(args.results_dir)} -> "
              f"{new_path.relative_to(args.results_dir)}")
    print(f"files moved: {len(moves)}")


if __name__ == "__main__":
    main()
