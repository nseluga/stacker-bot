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

The same script scores the label-shuffle control of the BR path (M4 review, 2026-12-06): a BR
trained on returns shuffled inside each batch must NOT gain. With --expect-no-gain BOUND the
verdict flips: the final checkpoint passes if the gap's CI high is below BOUND (the real BR's CI
low at the same number of updates), so shuffled returns did not reproduce the real gain.

Exploration only (rule 2): dev deals, no sealed deals.

Run from the repo root, after the BR run and its scoring:
    PYTHONPATH=src .venv/bin/python scripts/br_known_answer.py
The label-shuffle control:
    PYTHONPATH=src .venv/bin/python scripts/br_known_answer.py \
      --br-run 4p1d_dmc_laptop_a6_u313_seed34_br-greedy-shuffled_from-explore-w1024-seed20 \
      --checkpoints 313 --output specialist/checks/br_label_shuffle.json --expect-no-gain 0.1125
Writes results/specialist/checks/br_known_answer.json: per BR checkpoint the mean gap and its
CI, the verdict on the final one, the input files and the git state. Exits 1 if it fails.
"""

import argparse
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
BR_CHECKPOINTS = "313,626,938"
# Seeds the bootstrap, so a rerun prints the same CI.
BOOTSTRAP_SEED = 22
RESULTS_NAME = "specialist/checks/br_known_answer.json"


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


def gap_passes(gap_ci, no_gain_bound):
    """
    The verdict on the final checkpoint's gap (BR edge minus base net edge, per deal).
    gap_ci: [low, high], its 95% bootstrap CI.
    no_gain_bound: None for the known-answer check, which passes if the CI is above 0 (the BR
    gained); a float for the label-shuffle control, which passes if the CI high is below it (the
    shuffled BR did not reach the real BR's gain).
    """
    low, high = gap_ci
    if no_gain_bound is None:
        return low > 0
    else:
        return high < no_gain_bound


def parse_arguments():
    """Command line; every default reproduces the known-answer check of 2026-12-02."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--br-run", default=BR_RUN, help="BR run name under runs/specialist/")
    parser.add_argument(
        "--checkpoints", default=BR_CHECKPOINTS, help="scored BR checkpoints; the last is the verdict"
    )
    parser.add_argument("--output", default=RESULTS_NAME, help="result path under results/")
    parser.add_argument(
        "--expect-no-gain",
        type=float,
        help="label-shuffle control: pass if the gap's CI high is below this bound",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    br_checkpoints = []
    for text in arguments.checkpoints.split(","):
        br_checkpoints.append(int(text))
    final_checkpoint = br_checkpoints[-1]
    results_path = RESULTS_ROOT / arguments.output

    base_path = deals_path(BASE_SLUG, BASE_RUN, (BASE_CHECKPOINT,))
    br_path = deals_path(BR_SLUG, arguments.br_run, tuple(br_checkpoints))
    base = differences_by_deal(base_path, BASE_CHECKPOINT)

    checkpoints = {}
    for checkpoint in br_checkpoints:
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
    passed = gap_passes(checkpoints[final_checkpoint]["gap_ci"], arguments.expect_no_gain)
    check_name = "BR known answer vs greedy (stage plan specialist, stage 2)"
    if arguments.expect_no_gain is not None:
        check_name = "BR label-shuffle control vs greedy (M4 review, 2026-12-06)"
    commit, uncommitted_changes = git_state()
    record = {
        "check": check_name,
        "field": FIELD,
        "base_net_edge": sum(base.values()) / len(base),
        "deals": len(base),
        "checkpoints": checkpoints,
        "final_checkpoint": final_checkpoint,
        "no_gain_bound": arguments.expect_no_gain,
        "passed": passed,
        "inputs": [str(base_path), str(br_path)],
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as file:
        json.dump(record, file, indent=2)
    print(f"base net edge: {record['base_net_edge']:+.4f}")
    print(f"passed: {passed}")
    print(f"wrote {results_path}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
