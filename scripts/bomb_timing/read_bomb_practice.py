"""
Reads the practice check (stage plan `bomb_timing`, piece C3): does more training shrink the points a net
wastes with its bombs?

A net's waste on a hand is what it gains from Check B's winning rule: its points under the rule minus its
points playing normally, averaged over the two home tables. The main number is the drop: the waste of one
training run at 120M decisions minus its waste at 300M, hand by hand, so the luck of the cards cancels. Two
other 120M nets show how much waste differs between training runs. The rule for what happens next was set
before the run (decision log 2026-12-23).

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/bomb_timing/read_bomb_practice.py --run <run name>
Input: runs/bomb_timing/<run name>.{jsonl,json}. Output: results/bomb_timing/<run name>.json
"""

import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np

from bomb_timing.hold_rule import BOMBED
from bomb_timing.read_bomb_timing import (
    BOOTSTRAP_SEED, NORMAL, RAW_DIR, RESULTS_DIR, TEST, choice_rows, home_gains, table_gains,
)
from error_tests.bomb_use import BOMBED_SINGLE_OTHER
from mistake_replay.read_mistake_replay import HOME_TABLES

from stacker.evaluate import bootstrap_ci

SEED_20_120M = "seed 20, 120M"
SEED_20_300M = "seed 20, 300M"
SEED_21_120M = "seed 21, 120M"
SEED_23_120M = "seed 23, 120M"
NETS_AT_120M = [SEED_20_120M, SEED_21_120M, SEED_23_120M]
NET_NAMES = NETS_AT_120M + [SEED_20_300M]

# The rule Check B picked. It stays fixed here, so no hands are needed to pick one.
PRACTICE_RULE = "hold until 2, keep the four"
# Half of the 0.069 points per bomb hand that v0.1 wasted in Check B.
MOSTLY_FIXED_BAR = 0.035
KEPT_SHARE = 0.5

LONGER_IS_ENOUGH = "longer training mostly fixes it: no bomb training, use the 300M net"
MORE_BOMB_HANDS = "practice helps, more is needed: plan training with extra bomb hands"
PRACTICE_IS_NOT_IT = "practice alone is not the fix: look at training against mixed styles"
NATE_DECIDES = "Nate decides"


def waste_by_net(rows):
    """
    Every net's waste on every hand: net name -> {deal: home average gain from the rule}.
    rows: a run's rows. Raises ValueError if two nets did not play the same deals.
    """
    waste = {}
    for net_name in NET_NAMES:
        net_rows = []
        for row in rows:
            if row["net"] == net_name:
                net_rows.append(row)
        gains = table_gains(net_rows, TEST, PRACTICE_RULE)
        # home_gains lists the deals in number order.
        deals = sorted(gains[HOME_TABLES[0]])
        waste[net_name] = dict(zip(deals, home_gains(gains)))
        if waste[net_name].keys() != waste[NET_NAMES[0]].keys():
            raise ValueError(f"{net_name} did not play the same deals as {NET_NAMES[0]}")
    return waste


def waste_drops(waste):
    """The waste of seed 20 at 120M minus its waste at 300M, one float per deal. Above 0: less waste at 300M."""
    drops = []
    for deal, waste_at_120m in waste[SEED_20_120M].items():
        drops.append(waste_at_120m - waste[SEED_20_300M][deal])
    return drops


def waste_over_half(waste):
    """
    The waste of seed 20 at 300M minus half of its waste at 120M, one float per deal. A mean above 0 says
    the 300M net kept more than half of the waste.
    """
    differences = []
    for deal, waste_at_120m in waste[SEED_20_120M].items():
        differences.append(waste[SEED_20_300M][deal] - KEPT_SHARE * waste_at_120m)
    return differences


def practice_next_step(waste_intervals, drop_interval, over_half_interval):
    """
    The rule set before the run (stage plan, "Practice check"); the first match wins.
    waste_intervals: net name -> (mean, low, high). drop_interval: the same for waste_drops.
    over_half_interval: the same for waste_over_half.
    """
    longer_mean, longer_low, longer_high = waste_intervals[SEED_20_300M]
    drop_low = drop_interval[1]
    over_half_low = over_half_interval[1]

    # Nets differ by chance, so a real drop should also put the 300M net under every 120M net.
    below_every_120m_net = True
    for net_name in NETS_AT_120M:
        if longer_mean >= waste_intervals[net_name][0]:
            below_every_120m_net = False

    if longer_high < MOSTLY_FIXED_BAR:
        return LONGER_IS_ENOUGH
    elif drop_low > 0 and below_every_120m_net and longer_low > 0:
        return MORE_BOMB_HANDS
    elif drop_low <= 0 and over_half_low > 0:
        return PRACTICE_IS_NOT_IT
    else:
        return NATE_DECIDES


def describe_net(rows, net_name, rng, numpy_rng):
    """
    The numbers that never decide, for one net: its normal score and its waste at each home table, and how
    often it bombs a single below a 2 (per game played) with the points that costs.
    rng: a random.Random. numpy_rng: a numpy Generator, for choice_rows.
    """
    net_rows = []
    for row in rows:
        if row["net"] == net_name:
            net_rows.append(row)

    gains = table_gains(net_rows, TEST, PRACTICE_RULE)
    normal_scores = {}
    table_waste = {}
    for table in HOME_TABLES:
        scores = []
        for row in net_rows:
            if row["table"] == table:
                scores.append(row["scores"][NORMAL])
        normal_scores[table] = statistics.mean(scores)
        table_waste[table] = bootstrap_ci(list(gains[table].values()), rng)

    single_bombs = {"per_game": 0.0, "cost": None}
    for table_row in choice_rows(net_rows, numpy_rng):
        if table_row["test"] == BOMBED and table_row["subset"] == f"landed on {BOMBED_SINGLE_OTHER}":
            single_bombs["per_game"] = table_row["y"] / len(net_rows)
            single_bombs["cost"] = (table_row["mean"], table_row["low"], table_row["high"])
    return {"normal_score": normal_scores, "waste_by_table": table_waste, "bombs_on_a_single_below_2": single_bombs}


def main(argv=None):
    """Reads one run, prints the reading and saves it."""
    parser = argparse.ArgumentParser(description="Reads the practice check.")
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
    waste = waste_by_net(rows)
    waste_intervals = {}
    for net_name in NET_NAMES:
        waste_intervals[net_name] = bootstrap_ci(list(waste[net_name].values()), rng)
    drop_interval = bootstrap_ci(waste_drops(waste), rng)
    over_half_interval = bootstrap_ci(waste_over_half(waste), rng)
    next_step = practice_next_step(waste_intervals, drop_interval, over_half_interval)

    numpy_rng = np.random.default_rng(BOOTSTRAP_SEED)
    descriptive = {}
    for net_name in NET_NAMES:
        descriptive[net_name] = describe_net(rows, net_name, rng, numpy_rng)
    result = {
        "run": args.run,
        "run_config": run_config,
        "waste": waste_intervals,
        "drop_120m_to_300m": drop_interval,
        "300m_waste_minus_half_of_120m_waste": over_half_interval,
        "next_step": next_step,
        "descriptive": descriptive,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / (args.run + ".json")
    result_path.write_text(json.dumps(result, indent=2) + "\n")

    for net_name, interval in waste_intervals.items():
        print("waste per bomb hand, {}: {:+.3f} [{:+.3f}, {:+.3f}]".format(net_name, *interval))
    print("drop from 120M to 300M: {:+.3f} [{:+.3f}, {:+.3f}]".format(*drop_interval))
    print("300M waste minus half the 120M waste: {:+.3f} [{:+.3f}, {:+.3f}]".format(*over_half_interval))
    print(f"next step: {next_step}")
    for net_name, numbers in descriptive.items():
        print(f"{net_name}: {json.dumps(numbers)}")
    print(f"saved: {result_path}")


if __name__ == "__main__":
    main()
