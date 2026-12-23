"""
Reads the bomb check (stage plan `bomb_timing`, piece B4): does v0.1 score more when it holds its bomb?

Each row of a run is one deal at one table, played once per rule. A rule's gain on a deal is its points
minus the normal game's points on that same deal, so the luck of the cards cancels. The best of the 8 hold
rules is picked on the "tune" hands and read on the "test" hands: the best of 8 looks good partly by
luck, and new hands do not share that luck. The rule for what happens next was set before the run
(decision log 2026-12-22).

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/bomb_timing/read_bomb_timing.py --run <run name>
Input: runs/bomb_timing/<run name>.{jsonl,json}. Output: results/bomb_timing/<run name>.json
"""

import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np

from bomb_timing.hold_rule import BOMBED, BROKE_UP, HELD
from error_tests.common import GAP, bin_of, mean_row
from mistake_replay.read_mistake_replay import HELD_OUT_TABLES, HOME_TABLES

from stacker.evaluate import bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "runs" / "bomb_timing"
RESULTS_DIR = REPO_ROOT / "results" / "bomb_timing"
BOOTSTRAP_SEED = 0

TUNE = "tune"
TEST = "test"
NORMAL = "normal"
ALWAYS_BOMB = "always bomb"
# The hold rules: name -> (card_limit, keep_four), as hold_rule.allowed_moves takes them.
CARD_LIMITS = (2, 4, 6, 8)
HOLD_RULES = {}
for card_limit in CARD_LIMITS:
    HOLD_RULES[f"hold until {card_limit}"] = (card_limit, False)
    HOLD_RULES[f"hold until {card_limit}, keep the four"] = (card_limit, True)

# The gain per bomb hand that makes bomb training worth planning.
GAIN_BAR = 0.10
PLAN_TRAINING = "plan bomb training"
SMALL_GAIN = "real but small: Nate decides"
NOT_CONFIRMED = "not confirmed against bots: no bomb training"
NATE_DECIDES = "Nate decides"

# The splits of the single choices, set before the run.
RIVAL_BINS = [(1, 3, "closest rival 1-3"), (4, 7, "closest rival 4-7"), (8, 13, "closest rival 8+")]
OWN_OTHER_BINS = [(0, 3, "other cards 0-3"), (4, 6, "other cards 4-6"), (7, 9, "other cards 7+")]
ALL_CHOICES = "all"


def table_gains(rows, hand_set, rule):
    """
    One rule's gain on every deal of one set of hands.
    rows: a run's rows. hand_set: TUNE or TEST. rule: a name in the rows' "scores".
    Returns a dict: table name -> {deal: points under the rule minus points of the normal game}.
    """
    gains = {}
    for row in rows:
        if row["hand_set"] == hand_set:
            table = row["table"]
            if table not in gains:
                gains[table] = {}
            gains[table][row["deal"]] = row["scores"][rule] - row["scores"][NORMAL]
    return gains


def home_gains(gains):
    """
    Averages a rule's gain over the home tables, deal by deal: a list of floats in deal order.
    gains: from table_gains. A deal is one entry however many tables played it, because its tables share
    its cards and so are not separate evidence.
    """
    averages = []
    for deal in sorted(gains[HOME_TABLES[0]]):
        total = 0.0
        for table in HOME_TABLES:
            total += gains[table][deal]
        averages.append(total / len(HOME_TABLES))
    return averages


def tune_means(rows):
    """The home average gain of every hold rule on the tune hands: rule name -> float."""
    means = {}
    for rule in HOLD_RULES:
        means[rule] = statistics.mean(home_gains(table_gains(rows, TUNE, rule)))
    return means


def best_rule(rows):
    """The hold rule with the highest home average on the tune hands; a tie goes to the first listed."""
    means = tune_means(rows)
    best = None
    for rule in HOLD_RULES:
        if best is None or means[rule] > means[best]:
            best = rule
    return best


def next_step(home_interval, table_intervals):
    """
    The rule set before the run (stage plan, "Reading rule").
    home_interval: (mean, low, high) of the home average. table_intervals: table name -> the same.
    """
    mean, low, high = home_interval
    a_table_loses = False
    for table_mean, table_low, table_high in table_intervals.values():
        if table_high < 0:
            a_table_loses = True

    if low > 0 and not a_table_loses:
        if mean >= GAIN_BAR:
            return PLAN_TRAINING
        else:
            return SMALL_GAIN
    elif low <= 0 <= high and high < GAIN_BAR:
        return NOT_CONFIRMED
    else:
        return NATE_DECIDES


def rule_intervals(rows, rule, rng):
    """One rule on the test hands: (home interval, table name -> interval), each (mean, low, high)."""
    gains = table_gains(rows, TEST, rule)
    home_interval = bootstrap_ci(home_gains(gains), rng)
    intervals = {}
    for table in HOME_TABLES + HELD_OUT_TABLES:
        intervals[table] = bootstrap_ci(list(gains[table].values()), rng)
    return home_interval, intervals


def choice_rows(rows, rng):
    """
    The single choices as table rows (error_tests.common.mean_row): the mean gap of each kind of choice,
    for all of them and for each split. rng: a numpy Generator, which mean_row draws from.
    A gap above 0 means the other kind of move scored more. The CI
    redraws whole deals, because one hand can hold many choices.
    """
    choices = []
    for row in rows:
        if row["hand_set"] == TEST and row["table"] in HOME_TABLES:
            for choice in row["choices"]:
                choices.append({**choice, "deal": row["deal"]})

    def gap_of(choice):
        return choice["gap"]

    table_rows = []
    for kind in (BOMBED, BROKE_UP, HELD):
        subsets = {ALL_CHOICES: []}
        for choice in choices:
            if choice["kind"] != kind:
                continue
            labels = [ALL_CHOICES]
            labels.append(bin_of(choice["rival_cards"], RIVAL_BINS))
            labels.append(bin_of(choice["own_other_cards"], OWN_OTHER_BINS))
            if kind == BOMBED:
                labels.append(f"landed on {choice['landed_on']}")
                if choice["normal_play_beats"]:
                    labels.append("a normal play was also legal")
                else:
                    labels.append("only a bomb was legal")
            for label in labels:
                if label not in subsets:
                    subsets[label] = []
                subsets[label].append(choice)
        for label in sorted(subsets):
            table_row = mean_row(kind, label, "home tables", GAP, subsets[label], gap_of, rng)
            if table_row is not None:
                # The single gaps stay in the raw file.
                del table_row["spot_values"]
                table_rows.append(table_row)
    return table_rows


def main(argv=None):
    """Reads one run, prints the reading and saves it."""
    parser = argparse.ArgumentParser(description="Reads the bomb check.")
    parser.add_argument("--run", required=True, help="run name, without its ending")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    rows = []
    with open(args.raw_dir / (args.run + ".jsonl")) as raw_file:
        for line in raw_file:
            rows.append(json.loads(line))
    run_config = json.loads((args.raw_dir / (args.run + ".json")).read_text())

    rng = random.Random(BOOTSTRAP_SEED)
    rule = best_rule(rows)
    home_interval, intervals = rule_intervals(rows, rule, rng)
    bomb_home_interval, bomb_intervals = rule_intervals(rows, ALWAYS_BOMB, rng)
    result = {
        "run": args.run,
        "run_config": run_config,
        "tune_gain_by_rule": tune_means(rows),
        "best_rule": rule,
        "home_gain": home_interval,
        "gain_by_table": intervals,
        "next_step": next_step(home_interval, intervals),
        "always_bomb_home_gain": bomb_home_interval,
        "always_bomb_gain_by_table": bomb_intervals,
        # The check passes when always bombing clearly loses points.
        "always_bomb_loses": bomb_home_interval[2] < 0,
        "single_choices": choice_rows(rows, np.random.default_rng(BOOTSTRAP_SEED)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / (args.run + ".json")
    result_path.write_text(json.dumps(result, indent=2) + "\n")

    for name, gain in result["tune_gain_by_rule"].items():
        print(f"tune, {name}: {gain:+.3f}")
    print(f"best rule: {rule}")
    print("home gain per bomb hand, new hands: {:+.3f} [{:+.3f}, {:+.3f}]".format(*home_interval))
    for table, interval in intervals.items():
        print("  {}: {:+.3f} [{:+.3f}, {:+.3f}]".format(table, *interval))
    print("always bomb, home: {:+.3f} [{:+.3f}, {:+.3f}]".format(*bomb_home_interval))
    print(f"next step: {result['next_step']}")
    for table_row in result["single_choices"]:
        print("{test}, {subset}: n={y}, gap {mean:+.3f} [{low:+.3f}, {high:+.3f}]".format(**table_row))
    print(f"saved: {result_path}")


if __name__ == "__main__":
    main()
