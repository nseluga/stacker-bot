"""
The best response's (BR) known-answer check (stage plan specialist, stage 2; decision log
2026-12-02, "the BR known-answer check plays greedy"): a BR of the M3 W1024 seed-20 net, trained
against three greedy seats, must beat that net's own edge against greedy.

Mechanism: both nets were scored 1v3 against greedy on the same 1,000 dev deals (seed 22) by
scripts/evaluate_checkpoints.py, which writes one paired difference per deal. Subtracting the
M3 net's difference from the BR's, deal by deal, cancels each deal's luck, so the spread left is
the two nets' play. The pass rule is fixed before the run: the final BR checkpoint passes if the
95% bootstrap CI of that per-deal gap is above 0. The earlier checkpoints are reported as the
trend only, never as the verdict.

Exploration only (rule 2): dev deals, no sealed deals.

Run from the repo root, after the BR run and its scoring:
    PYTHONPATH=src .venv/bin/python scripts/br_known_answer.py
Writes results/specialist/checks/br_known_answer.json: per BR checkpoint the mean gap and its
CI, the verdict on the final one, the input files and the git state. Exits 1 if it fails.
"""

import csv
import json
import random
import sys

from evaluate_agents import RESULTS_ROOT, git_state, run_results_dir
from evaluate_checkpoints import checkpoint_name_suffix

from stacker.evaluate import bootstrap_ci

FIELD = "greedy"
EVAL_NAME = "eval_dev_n1000_seed22"
# The net the BR attacks, and the checkpoint its edge was scored at.
BASE_RUN = "4p1d_dmc_teapot_a24_u37500_seed20_width1024-adam-lr3e-4"
BASE_SLUG = "specialist_explore"
BASE_CHECKPOINT = 37500
# The BR run (seed 33, 938 updates of 3,200 samples, about 3M) and its scored checkpoints.
BR_RUN = "4p1d_dmc_teapot_a24_u938_seed33_br-greedy_from-explore-w1024-seed20"
BR_SLUG = "specialist"
BR_CHECKPOINTS = (313, 626, 938)
FINAL_CHECKPOINT = 938
# Seeds the bootstrap, so a rerun prints the same CI.
BOOTSTRAP_SEED = 22
RESULTS_PATH = RESULTS_ROOT / "specialist/checks/br_known_answer.json"


def deals_path(slug, run, checkpoints):
    """The per-deal file evaluate_checkpoints.py wrote for these checkpoints of a run."""
    name = f"{run}_{EVAL_NAME}{checkpoint_name_suffix(checkpoints)}_deals.csv"
    return run_results_dir(RESULTS_ROOT / slug, run) / name


def differences_by_deal(path, checkpoint):
    """
    {deal_index: paired difference vs FIELD} at one checkpoint, from a _deals.csv file
    (columns checkpoint, field, deal_index, difference).
    """
    differences = {}
    with open(path) as file:
        for row in csv.DictReader(file):
            if int(row["checkpoint"]) == checkpoint and row["field"] == FIELD:
                differences[int(row["deal_index"])] = float(row["difference"])
    return differences


def main():
    base_path = deals_path(BASE_SLUG, BASE_RUN, (BASE_CHECKPOINT,))
    br_path = deals_path(BR_SLUG, BR_RUN, BR_CHECKPOINTS)
    base = differences_by_deal(base_path, BASE_CHECKPOINT)

    checkpoints = {}
    for checkpoint in BR_CHECKPOINTS:
        best_response = differences_by_deal(br_path, checkpoint)
        # A gap is only paired if both nets played exactly the same deals.
        if sorted(best_response) != sorted(base):
            raise SystemExit(f"checkpoint {checkpoint}: the BR and the base net played other deals")
        gaps = []
        for deal_index in sorted(base):
            gaps.append(best_response[deal_index] - base[deal_index])
        mean, low, high = bootstrap_ci(gaps, random.Random(BOOTSTRAP_SEED))
        checkpoints[checkpoint] = {
            "best_response_edge": sum(best_response.values()) / len(best_response),
            "gap_mean": mean,
            "gap_ci": [low, high],
        }
        print(f"checkpoint {checkpoint}: gap {mean:+.4f}, 95% CI [{low:+.4f}, {high:+.4f}]")

    # The verdict reads the final checkpoint only (pass rule fixed before the run).
    passed = checkpoints[FINAL_CHECKPOINT]["gap_ci"][0] > 0
    commit, uncommitted_changes = git_state()
    record = {
        "check": "BR known answer vs greedy (stage plan specialist, stage 2)",
        "field": FIELD,
        "base_net_edge": sum(base.values()) / len(base),
        "deals": len(base),
        "checkpoints": checkpoints,
        "final_checkpoint": FINAL_CHECKPOINT,
        "passed": passed,
        "inputs": [str(base_path), str(br_path)],
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"base net edge: {record['base_net_edge']:+.4f}")
    print(f"passed: {passed}")
    print(f"wrote {RESULTS_PATH}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
