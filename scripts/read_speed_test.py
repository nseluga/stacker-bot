"""
Reads the transformer's speed test (stage plan `generalist_explore`, section 3, decision 2): does the
transformer train at least a third as fast as the W1024 MLP?

Both nets run the whole training loop, one after the other on the same box: players deal and play all
six configs while the learner updates the net. Speed is the samples trained on per second.

How it works: each run's log has one line per update, with the samples per second of that update. The
first third of the lines is left out, while the players start up. Speed is the samples of the rest
over the seconds of the rest. The average of the lines' own speeds would be too high: a fast update
would count as much as a slow one, though it lasts less time.

Rule: the transformer's speed over the MLP's is at least 1/3. Each run must last at least 10 minutes,
or there is no verdict.

Reported, not judged: the share of time the learner waits for samples (high: the players are the
limit; low: the learner is), and each config's share of the samples.

Run from the repo root, with the two run folders:
    PYTHONPATH=src .venv/bin/python scripts/read_speed_test.py --mlp-run DIR --transformer-run DIR
Output: results/generalist_explore/checks/speed_test.json
"""

import argparse
import json
from pathlib import Path

from evaluate_agents import RESULTS_ROOT, git_state

from stacker.dmc import NET_MLP, NET_TRANSFORMER

OUTPUT_PATH = RESULTS_ROOT / "generalist_explore" / "checks" / "speed_test.json"

# The lowest speed that passes, as a share of the MLP's (decision log 2026-12-30, speed floor).
SPEED_FLOOR = 1 / 3
# The MLP the floor is measured against is the long runs' net.
MLP_WIDTH = 1024
MIN_RUN_SECONDS = 600
SECONDS_PER_MINUTE = 60
# One part in this many, at the start of a log, is left out.
STARTUP_PARTS = 3
# What must be the same in both runs, or their speeds do not compare. The number of players and the
# hands each one holds may differ: each net runs with the layout that is fastest for it (lab notebook
# 2026-12-31, transformer speed).
SAME_SETTINGS = (
    "machine",
    "gpu_name",
    "device",
    "players",
    "samples_per_update",
    "learner_threads",
    "fast_actor",
    "actor_devices",
    "epsilon",
    "git_commit",
)


def run_speed(log_lines, samples_per_update):
    """
    The speed of one run after its start-up.
    log_lines: the run's log.jsonl, a list with one dict per update. samples_per_update: int.
    Returns a dict: samples_per_second and waiting_share after the first third, config_shares (config
      name to its share of those samples), and run_seconds, the whole run's length.
    """
    first_counted = len(log_lines) // STARTUP_PARTS
    run_seconds = 0.0
    counted_seconds = 0.0
    waiting_seconds = 0.0
    for line_index, line in enumerate(log_lines):
        update_seconds = samples_per_update / line["samples_per_second"]
        run_seconds += update_seconds
        if line_index >= first_counted:
            counted_seconds += update_seconds
            waiting_seconds += line["wait_seconds"]
    counted_samples = (len(log_lines) - first_counted) * samples_per_update

    # The log counts each config's samples from the start of the run, so the count at the last line
    # left out is taken off.
    config_shares = {}
    for name, samples_at_end in log_lines[-1]["samples_by_config"].items():
        samples_before = 0
        if first_counted > 0:
            samples_before = log_lines[first_counted - 1]["samples_by_config"][name]
        config_shares[name] = (samples_at_end - samples_before) / counted_samples
    return {
        "samples_per_second": counted_samples / counted_seconds,
        "waiting_share": waiting_seconds / counted_seconds,
        "config_shares": config_shares,
        "run_seconds": run_seconds,
    }


def read_speed_test(mlp_config, mlp_log, transformer_config, transformer_log):
    """
    Compares the two runs by the rule at the top of this file.
    mlp_config, transformer_config: each run's config.json, loaded.
    mlp_log, transformer_log: each run's log.jsonl, a list with one dict per update.
    Returns a dict with both runs' speeds, their ratio and the verdict: "passes", "fails" or
      "too short".
    Raises ValueError when the runs are not the two nets, or do not compare.
    """
    # Runs given in the wrong order would turn the ratio upside down and pass.
    if mlp_config.get("net", NET_MLP) != NET_MLP or mlp_config["width"] != MLP_WIDTH:
        raise ValueError(f"--mlp-run must be an MLP of width {MLP_WIDTH}")
    if transformer_config.get("net", NET_MLP) != NET_TRANSFORMER:
        raise ValueError("--transformer-run must be a transformer")
    for key in SAME_SETTINGS:
        if mlp_config.get(key) != transformer_config.get(key):
            raise ValueError(
                f"the runs differ in {key}: {mlp_config.get(key)} and {transformer_config.get(key)}"
            )

    mlp = run_speed(mlp_log, mlp_config["samples_per_update"])
    transformer = run_speed(transformer_log, transformer_config["samples_per_update"])
    for run, config in ((mlp, mlp_config), (transformer, transformer_config)):
        run["actors"] = config["actors"]
        run["actor_hands"] = config["actor_hands"]
    ratio = transformer["samples_per_second"] / mlp["samples_per_second"]
    if min(mlp["run_seconds"], transformer["run_seconds"]) < MIN_RUN_SECONDS:
        verdict = "too short"
    elif ratio >= SPEED_FLOOR:
        verdict = "passes"
    else:
        verdict = "fails"
    return {
        "mlp": mlp,
        "transformer": transformer,
        "ratio": ratio,
        "floor": SPEED_FLOOR,
        "verdict": verdict,
    }


def load_run(run_dir):
    """Returns (config, log_lines) of a run folder: its config.json and log.jsonl, loaded."""
    with open(run_dir / "config.json") as file:
        config = json.load(file)
    log_lines = []
    with open(run_dir / "log.jsonl") as file:
        for line in file:
            log_lines.append(json.loads(line))
    return config, log_lines


def main():
    parser = argparse.ArgumentParser(description="Reads the transformer's speed test.")
    parser.add_argument("--mlp-run", type=Path, required=True, help="folder of the MLP's run")
    parser.add_argument(
        "--transformer-run", type=Path, required=True, help="folder of the transformer's run"
    )
    args = parser.parse_args()

    mlp_config, mlp_log = load_run(args.mlp_run)
    transformer_config, transformer_log = load_run(args.transformer_run)
    record = read_speed_test(mlp_config, mlp_log, transformer_config, transformer_log)
    for name in ("mlp", "transformer"):
        run = record[name]
        print(
            f"{name}: {run['samples_per_second']:,.0f} samples/s with {run['actors']} players "
            f"of {run['actor_hands']} hands, "
            f"learner waiting {run['waiting_share']:.0%} of the time, "
            f"run of {run['run_seconds'] / SECONDS_PER_MINUTE:.1f} min"
        )
        for config, share in run["config_shares"].items():
            print(f"  {config}: {share:.1%} of samples")
    print(f"transformer / MLP: {record['ratio']:.3f} (floor {record['floor']:.3f})")
    print(f"verdict: {record['verdict']}")

    commit, uncommitted_changes = git_state()
    record["mlp_run"] = args.mlp_run.name
    record["transformer_run"] = args.transformer_run.name
    record["git_commit"] = commit
    record["uncommitted_changes"] = uncommitted_changes
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
