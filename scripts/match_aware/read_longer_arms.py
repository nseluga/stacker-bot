"""
Reads the match-aware arms B, E and F after 60M decisions, by the three rules set before they were
trained (stage plan `specialist_arms`, "3a, longer runs", piece 16; decision log 2026-12-26,
"Match-aware arm: B, E and F are trained to 60M").

At 32M no arm beat the control, but these three were still improving. This script asks whether more
training got them there, and gives one outcome.

How it works, in this order:
  1. Each arm is compared with the control at 60M, match by match, with the bar of the 32M arms
     (read_arms.py). If any arm is promising, up to two of them earn a recheck on a second training seed.
  2. If none is, an arm can still earn more training, to 120M. It must tie the control on match wins
     (the 95% interval includes 0), and its gap must be clearly smaller than at 32M: the 95% interval of
     the change is wholly above 0. If several arms do, the one with the most match wins goes on.
  3. Anything else closes the match-aware work.

The change is the gap at 60M minus the gap at 32M. The two tests used different deals, so match 7 of one
has nothing to do with match 7 of the other. Each test's matches are therefore resampled on their own.

Limit: the intervals cover luck in the matches, not luck in training. The 32M and 60M gaps also come
from separate runs of one recipe, so a change can hold training luck too.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/match_aware/read_longer_arms.py --matches 4000
Input: the .csv and .json files of play_matches.py, for the control and the arms, at 32M and at 60M.
Output: results/specialist/checks/match_arm_reading_60m.json
"""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import RESULTS_ROOT, git_state
from match_aware.play_matches import ARM_CHECKPOINTS, MATCH_SEED
from match_aware.read_arms import (
    ARM_BLENDS,
    BOTH_TABLES,
    CONTROL_BLEND,
    CONTROL_RUN,
    PROMISING,
    WINS,
    average_scores,
    gaps_to_control,
    match_by_match_gaps,
    pick_finalists,
    read_net,
    read_verdict,
)

from stacker.evaluate import BOOTSTRAP_RESAMPLES, QUANTILE_STEPS

OUTPUT_PATH = RESULTS_ROOT / "specialist" / "checks" / "match_arm_reading_60m.json"

# Each arm's two runs: the first stopped at 32M, the second started again and went to 60M.
ARM_RUNS_32M = {
    "B": "4p1d_dmc_teapot_a24_u10000_seed24_match-b",
    "E": "4p1d_dmc_teapot_a24_u10000_seed24_match-e",
    "F": "4p1d_dmc_teapot_a24_u10000_seed24_match-f",
}
ARM_RUNS_60M = {
    "B": "4p1d_dmc_teapot_a24_u18750_seed24_match-b",
    "E": "4p1d_dmc_teapot_a24_u18750_seed24_match-e",
    "F": "4p1d_dmc_teapot_a24_u18750_seed24_match-f",
}
# The checkpoints after 52M, 56M and 60M decisions, and the seed that names the 60M test's deals.
CHECKPOINTS_60M = (16250, 17500, 18750)
MATCH_SEED_60M = 52
# How much win counted in the loss of every arm, chosen by the loss weight test.
WIN_LOSS_WEIGHT = 1.0

RECHECK = "recheck on training seed 25"
TRAIN_TO_120M = "train to 120M"
CLOSE = "close match-aware"


def read_arm(run_name, num_matches, arm, checkpoints, match_seed):
    """
    One arm's scores at one test, as read_net returns them. arm: its letter, which says the blend the
    run must have. Raises ValueError if the run was trained with another win loss weight.
    """
    scores, win_loss_weight = read_net(
        run_name, num_matches, ARM_BLENDS[arm], checkpoints, match_seed
    )
    if win_loss_weight != WIN_LOSS_WEIGHT:
        raise ValueError(
            f"{run_name}: win loss weight is {win_loss_weight}, expected {WIN_LOSS_WEIGHT}"
        )
    return scores


def change_between_tests(early_gaps, late_gaps, rng):
    """
    How much an arm's gap to the control grew from one test to a later one.
    early_gaps, late_gaps: arm minus control per match, one list of floats per test. The lists share no
      deals, so they are never paired and may differ in length. rng: a random.Random; a seed replays it.
    Returns {"mean", "low", "high"}: late average minus early average, with its 95% interval. Above 0
      means the arm gained on the control.
    """
    # Each round draws a new set of matches for both tests, separately. The spread of the changes shows
    # how much the change would move on other deals.
    resampled_changes = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        early_resample = rng.choices(early_gaps, k=len(early_gaps))
        late_resample = rng.choices(late_gaps, k=len(late_gaps))
        early_mean = sum(early_resample) / len(early_resample)
        late_mean = sum(late_resample) / len(late_resample)
        resampled_changes.append(late_mean - early_mean)

    # The first and last cut points are the 2.5th and 97.5th percentiles.
    cut_points = statistics.quantiles(resampled_changes, n=QUANTILE_STEPS, method="inclusive")
    return {
        "mean": statistics.mean(late_gaps) - statistics.mean(early_gaps),
        "low": cut_points[0],
        "high": cut_points[-1],
    }


def decide(gaps_by_arm, changes_by_arm):
    """
    Applies the three rules in order.
    gaps_by_arm: {arm: gaps at 60M from gaps_to_control}.
    changes_by_arm: {arm: change in the match-win gap since 32M, from change_between_tests}.
    Returns (outcome, arms): RECHECK with one or two arms, TRAIN_TO_120M with one arm, or CLOSE with
      none.
    """
    # Rule 1: a promising arm goes to the recheck, whatever its change since 32M.
    promising_gaps = {}
    for arm, gaps in gaps_by_arm.items():
        if read_verdict(gaps) == PROMISING:
            promising_gaps[arm] = gaps
    if promising_gaps:
        return RECHECK, pick_finalists(promising_gaps)

    # Rule 2: an arm must be level with the control now and have clearly gained since 32M. Level alone
    # is not enough, because more training may add nothing. A gain alone can still leave it behind.
    best_arm = None
    for arm, gaps in gaps_by_arm.items():
        wins = gaps[BOTH_TABLES][WINS]
        ties_control = wins["low"] <= 0.0 <= wins["high"]
        clearly_gained = changes_by_arm[arm]["low"] > 0.0
        if ties_control and clearly_gained:
            # Every arm faces the same control, so the largest gap is also the most match wins.
            if best_arm is None or wins["mean"] > gaps_by_arm[best_arm][BOTH_TABLES][WINS]["mean"]:
                best_arm = arm
    if best_arm is not None:
        return TRAIN_TO_120M, [best_arm]

    # Rule 3.
    return CLOSE, []


def interval_text(interval):
    """An interval as text, such as +0.0050 [-0.0010, +0.0110]."""
    return f"{interval['mean']:+.4f} [{interval['low']:+.4f}, {interval['high']:+.4f}]"


def main():
    """Reads both tests, then prints and saves the gaps, the changes since 32M and the outcome."""
    parser = argparse.ArgumentParser(description="Read the match-aware arms at 60M.")
    parser.add_argument("--matches", type=int, required=True, help="matches played per table")
    args = parser.parse_args()

    # Every file is read and checked before the first interval, which takes much longer.
    control_32m, _ = read_net(CONTROL_RUN, args.matches, CONTROL_BLEND)
    control_60m, _ = read_net(
        CONTROL_RUN, args.matches, CONTROL_BLEND, CHECKPOINTS_60M, MATCH_SEED_60M
    )
    scores_32m = {}
    scores_60m = {}
    for arm in ARM_RUNS_60M:
        scores_32m[arm] = read_arm(
            ARM_RUNS_32M[arm], args.matches, arm, ARM_CHECKPOINTS, MATCH_SEED
        )
        scores_60m[arm] = read_arm(
            ARM_RUNS_60M[arm], args.matches, arm, CHECKPOINTS_60M, MATCH_SEED_60M
        )

    averages = {"control": average_scores(control_60m)}
    gaps_by_arm = {}
    changes_by_arm = {}
    verdicts = {}
    for arm in ARM_RUNS_60M:
        averages[arm] = average_scores(scores_60m[arm])
        gaps_by_arm[arm] = gaps_to_control(arm, scores_60m[arm], control_60m)
        verdicts[arm] = read_verdict(gaps_by_arm[arm])

        early_gaps = match_by_match_gaps(
            scores_32m[arm][BOTH_TABLES][WINS], control_32m[BOTH_TABLES][WINS]
        )
        late_gaps = match_by_match_gaps(
            scores_60m[arm][BOTH_TABLES][WINS], control_60m[BOTH_TABLES][WINS]
        )
        # The seed names the comparison, so the interval comes out the same on every run.
        rng = random.Random(f"longer-arms:{arm}:{WINS}")
        changes_by_arm[arm] = change_between_tests(early_gaps, late_gaps, rng)

        print(f"arm {arm} minus control at 60M: {verdicts[arm]}")
        for table, table_gaps in gaps_by_arm[arm].items():
            for measure, gap in table_gaps.items():
                print(f"  {table}, {measure}: {interval_text(gap)}")
        print(f"  change in wins since 32M: {interval_text(changes_by_arm[arm])}")

    outcome, chosen_arms = decide(gaps_by_arm, changes_by_arm)
    print(f"outcome: {outcome}")
    if chosen_arms:
        print(f"arms: {', '.join(chosen_arms)}")

    commit, uncommitted_changes = git_state()
    record = {
        "matches": args.matches,
        "match_seed": MATCH_SEED_60M,
        "checkpoints": CHECKPOINTS_60M,
        "match_seed_32m": MATCH_SEED,
        "checkpoints_32m": ARM_CHECKPOINTS,
        "control_run": CONTROL_RUN,
        "arm_runs": ARM_RUNS_60M,
        "arm_runs_32m": ARM_RUNS_32M,
        "averages": averages,
        "gaps": gaps_by_arm,
        "wins_change_since_32m": changes_by_arm,
        "verdicts": verdicts,
        "outcome": outcome,
        "chosen_arms": chosen_arms,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as output_file:
        json.dump(record, output_file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
