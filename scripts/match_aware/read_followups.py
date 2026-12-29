"""
Recomputes the follow-up comparisons on the five match-aware arms (stage plan `generalist_explore`,
piece 0; lab notebook 2026-12-27, "Match-aware arm: built, trained and closed").

The arms lost to the control at 32M decisions (read_arms.py). These comparisons ask why, from the match
rows already saved. No match is played here.

How it works:
  1. Every net played the same matches, so two nets are compared match by match: first minus second,
     for match wins and site Elo. Each match's two tables are averaged first.
  2. The arms are compared with the 300M net they all started from, to see if training made them worse.
     Arms D and E are also compared with themselves picking by their points guess alone, to separate the
     blend from the net underneath.
  3. The rise asks if a net was still getting better when training stopped. Matches took the 24M, 28M
     and 32M checkpoints in turn, so each checkpoint has its own third of the matches. The rise is the
     average gap at 32M minus the average gap over 24M and 28M.

The rise is taken on gaps, never on plain scores: the thirds hold different cards, and subtracting a
net that played the same cards removes most of that luck. It is measured against the 300M net, which
does not change, and against the control, which trained as long as the arms.

Limit: exploratory. The comparisons were chosen after the arms' results were read, with one training
seed per arm. The intervals cover luck in the matches, not luck in training.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/match_aware/read_followups.py
Input: the .csv and .json files of play_matches.py for the 300M net, the control and the arms.
Output: results/specialist/checks/match_arm_followups.json
"""

import json
import random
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
    ELO,
    WINS,
    match_by_match_gaps,
    read_net,
)
from match_aware.read_longer_arms import ARM_RUNS_32M, change_between_tests, interval_text

from stacker.evaluate import bootstrap_ci

OUTPUT_PATH = RESULTS_ROOT / "specialist" / "checks" / "match_arm_followups.json"

NUM_MATCHES = 4000
MEASURES = (WINS, ELO)

# The 300M net that every arm and the control started from. It is a plain net with one checkpoint.
START_RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
START_CHECKPOINTS = (93750,)
START_BLEND = None

# All five arms at 32M. read_longer_arms names only the three that trained on.
ARM_RUNS = {
    "B": ARM_RUNS_32M["B"],
    "C": "4p1d_dmc_teapot_a24_u10000_seed24_match-c",
    "D": "4p1d_dmc_teapot_a24_u10000_seed24_match-d",
    "E": ARM_RUNS_32M["E"],
    "F": ARM_RUNS_32M["F"],
}
# The arms that were also tested picking by their points guess alone.
POINTS_ONLY_ARMS = ("D", "E")

START = "300M net"
CONTROL = "control"


def gaps_at_checkpoint(match_gaps, checkpoint):
    """
    The gaps of the matches that one checkpoint played.
    match_gaps: list of floats, position i = match i. checkpoint: one of ARM_CHECKPOINTS, in updates.
    """
    # Checkpoints take turns in the order of ARM_CHECKPOINTS, so each one plays every third match.
    first_match = ARM_CHECKPOINTS.index(checkpoint)
    return match_gaps[first_match :: len(ARM_CHECKPOINTS)]


def rise_at_last_checkpoint(match_gaps, rng):
    """
    How much better a net did at its last checkpoint than at the earlier ones.
    match_gaps: the net minus a comparison net in each match, position i = match i. rng: a
      random.Random; a seed replays it.
    Returns {"mean", "low", "high"}: the average gap at the last checkpoint minus the average gap over
      the earlier ones, with its 95% interval. Above 0 means the net was still improving.
    """
    earlier_gaps = []
    for checkpoint in ARM_CHECKPOINTS[:-1]:
        earlier_gaps.extend(gaps_at_checkpoint(match_gaps, checkpoint))
    last_gaps = gaps_at_checkpoint(match_gaps, ARM_CHECKPOINTS[-1])
    # No match is in both groups, so each group is resampled on its own.
    return change_between_tests(earlier_gaps, last_gaps, rng)


def average_gap(match_gaps, rng):
    """The average of match_gaps with its 95% interval, as {"mean", "low", "high"}."""
    mean, low, high = bootstrap_ci(match_gaps, rng)
    return {"mean": mean, "low": low, "high": high}


def read_all_nets():
    """
    Every net's saved matches, both tables averaged.
    Returns {net name: {measure: list of floats, position i = match i}}. The names are START, CONTROL,
      the arms' letters, and points_only_name(arm) for the arms picking by points alone.
    """
    scores_by_net = {}
    start_scores, _ = read_net(START_RUN, NUM_MATCHES, START_BLEND, START_CHECKPOINTS)
    scores_by_net[START] = start_scores[BOTH_TABLES]
    control_scores, _ = read_net(CONTROL_RUN, NUM_MATCHES, CONTROL_BLEND)
    scores_by_net[CONTROL] = control_scores[BOTH_TABLES]
    for arm, run_name in ARM_RUNS.items():
        arm_scores, _ = read_net(run_name, NUM_MATCHES, ARM_BLENDS[arm])
        scores_by_net[arm] = arm_scores[BOTH_TABLES]
    for arm in POINTS_ONLY_ARMS:
        points_only_scores, _ = read_net(
            ARM_RUNS[arm], NUM_MATCHES, ARM_BLENDS[arm], points_only=True
        )
        scores_by_net[points_only_name(arm)] = points_only_scores[BOTH_TABLES]
    return scores_by_net


def points_only_name(arm):
    """The name of an arm that picks by its points guess alone."""
    return f"{arm} by points only"


def list_pairs():
    """
    The pairs of nets to compare. Returns two lists of (first net, second net), names as in
    read_all_nets: the pairs whose average gap is wanted, and the pairs whose rise is wanted.
    """
    average_pairs = [(START, CONTROL)]
    rise_pairs = [(CONTROL, START)]
    for arm in ARM_RUNS:
        average_pairs.append((arm, START))
        rise_pairs.append((arm, START))
        rise_pairs.append((arm, CONTROL))
    for arm in POINTS_ONLY_ARMS:
        average_pairs.append((arm, points_only_name(arm)))
        average_pairs.append((points_only_name(arm), CONTROL))
    return average_pairs, rise_pairs


def main():
    """Reads every net, then prints and saves the average gaps, the gaps at 32M and the rises."""
    # Every file is read and checked before the first interval, which takes much longer.
    scores_by_net = read_all_nets()
    average_pairs, rise_pairs = list_pairs()

    average_gaps = {}
    last_checkpoint_gaps = {}
    rises = {}
    for measure in MEASURES:
        average_gaps[measure] = {}
        last_checkpoint_gaps[measure] = {}
        rises[measure] = {}

        for first, second in average_pairs:
            pair_name = f"{first} minus {second}"
            match_gaps = match_by_match_gaps(
                scores_by_net[first][measure], scores_by_net[second][measure]
            )
            # The seed names the comparison, so each interval comes out the same on every run.
            rng = random.Random(f"match-followups:average:{pair_name}:{measure}")
            gap = average_gap(match_gaps, rng)
            average_gaps[measure][pair_name] = gap
            print(f"{measure}, all checkpoints, {pair_name}: {interval_text(gap)}", flush=True)

            # An arm changed while it trained, so its last checkpoint is also read alone.
            if first in ARM_RUNS and second == START:
                rng = random.Random(f"match-followups:last:{pair_name}:{measure}")
                gap = average_gap(gaps_at_checkpoint(match_gaps, ARM_CHECKPOINTS[-1]), rng)
                last_checkpoint_gaps[measure][pair_name] = gap
                print(f"{measure}, 32M only, {pair_name}: {interval_text(gap)}", flush=True)

        for first, second in rise_pairs:
            pair_name = f"{first} minus {second}"
            match_gaps = match_by_match_gaps(
                scores_by_net[first][measure], scores_by_net[second][measure]
            )
            rng = random.Random(f"match-followups:rise:{pair_name}:{measure}")
            rise = rise_at_last_checkpoint(match_gaps, rng)
            rises[measure][pair_name] = rise
            print(f"{measure}, rise at 32M, {pair_name}: {interval_text(rise)}", flush=True)

    commit, uncommitted_changes = git_state()
    record = {
        "status": "exploratory: comparisons chosen after the arms' results were read",
        "matches": NUM_MATCHES,
        "match_seed": MATCH_SEED,
        "checkpoints": ARM_CHECKPOINTS,
        "start_run": START_RUN,
        "control_run": CONTROL_RUN,
        "arm_runs": ARM_RUNS,
        "average_gaps": average_gaps,
        "last_checkpoint_gaps": last_checkpoint_gaps,
        "rises": rises,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as output_file:
        json.dump(record, output_file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
