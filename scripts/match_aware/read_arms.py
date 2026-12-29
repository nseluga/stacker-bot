"""
Reads the five match-aware arms by the rules set before any of them was tested (stage plan
`specialist_arms`, step 3a, piece 13; decision log 2026-12-25, "Match-aware arm: how the two tables
count").

play_matches.py has played each arm and the control through the same matches, at two tables: against
strong nets ("nets") and against bots with different styles ("styles"). This script compares them.

How it works:
  1. A match has the same cards for every net, so an arm and the control are compared match by match:
     arm minus control, for match wins, site Elo and points.
  2. Each match's two table results are averaged first. Whole matches are then resampled for the 95%
     interval, because the two tables of one match share cards and are not separate evidence.
  3. "Clearly" better or worse means the whole interval is above or below 0. An arm is promising if it
     is clearly better on wins or Elo, and clearly worse on neither. Clearly fewer wins at one table
     alone also fails it, so a gain against weak bots cannot hide a loss to strong nets.
  4. Up to two promising arms are finalists: the one with the most wins and the one with the most Elo.

Limit: the interval covers luck in the matches, not luck in training. Five arms with two chances each
can also give a false pass. So "promising" earns a recheck on a second seed and nothing more.

Run from the repo root, with the arms' run names in the order B C D E F:
    PYTHONPATH=src .venv/bin/python scripts/match_aware/read_arms.py \\
        --matches 4000 --arms <B> <C> <D> <E> <F>
Input: the .csv and .json files of play_matches.py for the control and the arms.
Output: results/specialist/checks/match_arm_reading.json
"""

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import RESULTS_ROOT, git_state
from match_aware.play_matches import ARM_CHECKPOINTS, MATCH_SEED, TABLES, result_path

from stacker.evaluate import bootstrap_ci

OUTPUT_PATH = RESULTS_ROOT / "specialist" / "checks" / "match_arm_reading.json"

# The ExIt control: plain self-play from the same start, seed and learning-rate ramp as the arms.
CONTROL_RUN = "4p1d_dmc_teapot_a24_u56250_seed24_exit-control"
# How much points, Elo and win count when each arm picks a move. A plain net has no blend.
ARM_BLENDS = {
    "B": [1 / 2, 0.0, 1 / 2],
    "C": [0.0, 1 / 2, 1 / 2],
    "D": [1 / 4, 0.0, 3 / 4],
    "E": [1 / 3, 1 / 3, 1 / 3],
    "F": [0.0, 1.0, 0.0],
}
CONTROL_BLEND = None

WINS = "wins"
ELO = "elo"
POINTS = "points"
# Points are reported and never judged.
MEASURES = (WINS, ELO, POINTS)
BOTH_TABLES = "both tables"

PROMISING = "promising"
NOT_PROMISING = "not promising"


def check_file(
    rows_path,
    run_name,
    table,
    num_matches,
    blend,
    checkpoints,
    match_seed,
    points_only,
    settings,
    rows,
):
    """
    Refuses a result that is not the one asked for. Raises ValueError.
    rows_path: named in the message. run_name, table, num_matches, blend, checkpoints, match_seed,
      points_only: what the file should hold.
    settings: its .json as a dict. rows: its .csv as a list of dicts of text.
    """
    expected_settings = {
        "run": run_name,
        "table": table,
        "matches": num_matches,
        "match_seed": match_seed,
        "checkpoints": list(checkpoints),
        "points_only": points_only,
        # Catches arms given in the wrong order, and a plain net given as an arm.
        "match_blend": blend,
    }
    for setting, expected in expected_settings.items():
        if settings[setting] != expected:
            raise ValueError(f"{rows_path}: {setting} is {settings[setting]}, expected {expected}")

    # Row i must be match i, played by the checkpoint whose turn it was. Otherwise a gap would compare
    # different cards, or nets of different ages.
    if len(rows) != num_matches:
        raise ValueError(f"{rows_path}: {len(rows)} rows, expected {num_matches}")
    for match_index, row in enumerate(rows):
        checkpoint = checkpoints[match_index % len(checkpoints)]
        if int(row["match"]) != match_index or int(row["checkpoint"]) != checkpoint:
            raise ValueError(f"{rows_path}: row {match_index} is not match {match_index}")


def read_net(
    run_name,
    num_matches,
    blend,
    checkpoints=ARM_CHECKPOINTS,
    match_seed=MATCH_SEED,
    points_only=False,
):
    """
    One net's result in every match, at each table and averaged over the two.
    run_name: the net's run. blend: the blend it must have been trained with, or None for a plain net.
    checkpoints, match_seed: which test to read, the 32M arms' test by default. checkpoints: the
      tested checkpoints in updates, in the order they took turns. match_seed: names the deals.
    points_only: True reads the matches where the net picked moves by its points guess alone, not by
      its blend. blend is still the one it was trained with.
    Returns (scores, win_loss_weight). scores[table][measure] is a list of num_matches floats, position
      i = match i; table is one of TABLES or BOTH_TABLES. win_loss_weight is None for a plain net.
    """
    scores = {}
    for table in TABLES:
        rows_path = result_path(
            run_name, checkpoints, table, match_seed, num_matches, points_only
        )
        with open(rows_path, newline="") as rows_file:
            rows = list(csv.DictReader(rows_file))
        with open(rows_path.with_suffix(".json")) as settings_file:
            settings = json.load(settings_file)
        check_file(
            rows_path,
            run_name,
            table,
            num_matches,
            blend,
            checkpoints,
            match_seed,
            points_only,
            settings,
            rows,
        )

        scores[table] = {}
        for measure in MEASURES:
            scores[table][measure] = []
            for row in rows:
                scores[table][measure].append(float(row[measure]))

    # Averaged inside each match, so the match stays the unit that is resampled.
    scores[BOTH_TABLES] = {}
    for measure in MEASURES:
        averages = []
        for match_index in range(num_matches):
            total = 0.0
            for table in TABLES:
                total += scores[table][measure][match_index]
            averages.append(total / len(TABLES))
        scores[BOTH_TABLES][measure] = averages
    return scores, settings["win_loss_weight"]


def match_by_match_gaps(arm_scores, control_scores):
    """
    Arm minus control in each match. Both are lists of floats, position i = match i: one table and one
    measure of the scores from read_net. Returns a list of the same length.
    """
    match_gaps = []
    for arm_score, control_score in zip(arm_scores, control_scores, strict=True):
        match_gaps.append(arm_score - control_score)
    return match_gaps


def gaps_to_control(arm, arm_scores, control_scores):
    """
    How much better an arm does than the control in the same matches.
    arm: its letter, which seeds the resampling. arm_scores, control_scores: scores from read_net.
    Returns gaps[table][measure] = {"mean", "low", "high"}: arm minus control per match, with its 95%
      interval. A gap above 0 means the arm is better.
    """
    gaps = {}
    for table in (*TABLES, BOTH_TABLES):
        gaps[table] = {}
        for measure in MEASURES:
            match_gaps = match_by_match_gaps(
                arm_scores[table][measure], control_scores[table][measure]
            )
            # The seed names the comparison, so each interval comes out the same on every run.
            rng = random.Random(f"match-arms:{arm}:{table}:{measure}")
            mean, low, high = bootstrap_ci(match_gaps, rng)
            gaps[table][measure] = {"mean": mean, "low": low, "high": high}
    return gaps


def read_verdict(gaps):
    """
    The bar every arm faces. gaps: from gaps_to_control. Returns PROMISING or NOT_PROMISING.
    """
    for table in TABLES:
        if gaps[table][WINS]["high"] < 0.0:
            return NOT_PROMISING

    wins = gaps[BOTH_TABLES][WINS]
    elo = gaps[BOTH_TABLES][ELO]
    if wins["high"] < 0.0 or elo["high"] < 0.0:
        return NOT_PROMISING
    if wins["low"] > 0.0 or elo["low"] > 0.0:
        return PROMISING
    else:
        return NOT_PROMISING


def pick_finalists(gaps_by_arm):
    """
    The arms that go to the recheck.
    gaps_by_arm: {arm: gaps from gaps_to_control} for the promising arms only.
    Returns a list of at most two arms: the most wins, then the most Elo. If one arm leads both, the
      second is the next on wins.
    """

    def wins_gap(arm):
        return gaps_by_arm[arm][BOTH_TABLES][WINS]["mean"]

    def elo_gap(arm):
        return gaps_by_arm[arm][BOTH_TABLES][ELO]["mean"]

    # Every arm is measured against the same control, so the largest gap is also the highest score.
    arms_by_wins = sorted(gaps_by_arm, key=wins_gap, reverse=True)
    if len(arms_by_wins) <= 1:
        return arms_by_wins

    most_wins = arms_by_wins[0]
    most_elo = max(gaps_by_arm, key=elo_gap)
    if most_elo == most_wins:
        return [most_wins, arms_by_wins[1]]
    else:
        return [most_wins, most_elo]


def average_scores(scores):
    """The average of every list in scores (from read_net), in the same nested shape."""
    averages = {}
    for table, table_scores in scores.items():
        averages[table] = {}
        for measure, match_scores in table_scores.items():
            averages[table][measure] = statistics.mean(match_scores)
    return averages


def parse_args():
    """The command line: the number of matches and the five arms' runs."""
    parser = argparse.ArgumentParser(description="Read the five match-aware arms.")
    parser.add_argument("--matches", type=int, required=True, help="matches played per table")
    parser.add_argument(
        "--arms", nargs=len(ARM_BLENDS), required=True, help="the run names of B C D E F, in order"
    )
    return parser.parse_args()


def main():
    """Reads the control and the arms, prints and saves the gaps, the verdicts and the finalists."""
    args = parse_args()

    # Every file is read and checked before the first interval, which takes much longer.
    control_scores, _ = read_net(CONTROL_RUN, args.matches, CONTROL_BLEND)
    scores_by_arm = {}
    win_loss_weights = {}
    for arm, run_name in zip(ARM_BLENDS, args.arms, strict=True):
        scores_by_arm[arm], win_loss_weights[arm] = read_net(
            run_name, args.matches, ARM_BLENDS[arm])
    # Arm B was trained at two weights and one was dropped. All five arms use the weight that was kept.
    if len(set(win_loss_weights.values())) != 1:
        raise ValueError(f"the arms were trained with different win loss weights: {win_loss_weights}")

    averages = {"control": average_scores(control_scores)}
    gaps_by_arm = {}
    verdicts = {}
    promising_gaps = {}
    for arm, arm_scores in scores_by_arm.items():
        averages[arm] = average_scores(arm_scores)
        gaps = gaps_to_control(arm, arm_scores, control_scores)
        gaps_by_arm[arm] = gaps
        verdicts[arm] = read_verdict(gaps)
        if verdicts[arm] == PROMISING:
            promising_gaps[arm] = gaps
        print(f"arm {arm} minus control: {verdicts[arm]}")
        for table, table_gaps in gaps.items():
            for measure, gap in table_gaps.items():
                print(
                    f"  {table}, {measure}: {gap['mean']:+.4f} [{gap['low']:+.4f}, {gap['high']:+.4f}]"
                )

    finalists = pick_finalists(promising_gaps)
    if finalists:
        print(f"finalists for the recheck: {', '.join(finalists)}")
    else:
        print("no arm is promising: stop and talk to Nate")

    commit, uncommitted_changes = git_state()
    record = {
        "matches": args.matches,
        "match_seed": MATCH_SEED,
        "checkpoints": ARM_CHECKPOINTS,
        "control_run": CONTROL_RUN,
        "arm_runs": dict(zip(ARM_BLENDS, args.arms, strict=True)),
        "arm_blends": ARM_BLENDS,
        "win_loss_weights": win_loss_weights,
        "averages": averages,
        "gaps": gaps_by_arm,
        "verdicts": verdicts,
        "finalists": finalists,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as output_file:
        json.dump(record, output_file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
