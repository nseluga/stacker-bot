"""
Summarizes short throughput probes of stacker.dmc.train: per probe run, the median samples per
second, actors' wait and learner time per update, read from the run's log.jsonl.

Mechanism: the first updates of a run include process start-up and the first hands, so they
are skipped (SKIP_UPDATES); the median of the rest is robust to the odd slow update when the
shared box is busy. Used for the BR shared-frozen-net probes (decision log 2026-12-02).

Run from the repo root, after copying the probe runs into runs/specialist/:
    PYTHONPATH=src .venv/bin/python scripts/summarize_probe_logs.py OUT.json RUN [RUN ...]
Each RUN is a folder name under runs/specialist/. Writes OUT.json and prints one line per run.
"""

import json
import statistics
import sys
from pathlib import Path

from evaluate_agents import git_state

RUNS_ROOT = Path("runs/specialist")
# Updates dropped from the start of each log: start-up, not steady state.
SKIP_UPDATES = 5


def summarize(run_name):
    """
    Medians of one probe run's steady-state updates.
    run_name: folder under RUNS_ROOT holding log.jsonl.
    Returns a dict: updates logged, and the medians of samples_per_second, wait_seconds and
    learner_seconds over the updates after the first SKIP_UPDATES.
    """
    rows = []
    with open(RUNS_ROOT / run_name / "log.jsonl") as log_file:
        for line in log_file:
            rows.append(json.loads(line))
    steady = rows[SKIP_UPDATES:]
    if len(steady) == 0:
        raise SystemExit(f"{run_name}: only {len(rows)} updates, none past the start-up")

    rates = []
    waits = []
    learner_times = []
    for row in steady:
        rates.append(row["samples_per_second"])
        waits.append(row["wait_seconds"])
        learner_times.append(row["learner_seconds"])
    return {
        "updates_logged": len(rows),
        "median_samples_per_second": statistics.median(rates),
        "median_wait_seconds": statistics.median(waits),
        "median_learner_seconds": statistics.median(learner_times),
    }


def main():
    out_path = Path(sys.argv[1])
    runs = {}
    for run_name in sys.argv[2:]:
        runs[run_name] = summarize(run_name)
        summary = runs[run_name]
        print(
            f"{run_name}: {summary['median_samples_per_second']:.0f} samples/s, "
            f"wait {summary['median_wait_seconds']:.3f} s, "
            f"learner {summary['median_learner_seconds']:.3f} s, "
            f"{summary['updates_logged']} updates"
        )
    commit, uncommitted_changes = git_state()
    record = {
        "skip_updates": SKIP_UPDATES,
        "runs": runs,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as out_file:
        json.dump(record, out_file, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
