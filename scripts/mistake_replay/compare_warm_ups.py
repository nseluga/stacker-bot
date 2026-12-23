"""
Compares the ways to warm up a re-deal chain (stage plan `mistake_replay`, "Warm-up arms").

Each run of run_mistake_replay.py re-dealt the same positions with one warm-up. A warm-up is better when more
of its chains reach deals that match every rival move. This script counts those chains, and compares each arm
with a control on the same positions: `plain` at first, later the warm-up now in use. It never looks at what
the moves scored, so choosing a warm-up here cannot favour one that makes the net look better or worse.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/mistake_replay/compare_warm_ups.py
     --control <run name> --arms <run name> [<run name> ...] --output-name <name>
Input: runs/mistake_replay/<run name>.{jsonl,json}. Output: results/mistake_replay/<name>.json
"""

import argparse
import json
import random
from pathlib import Path

from mistake_replay.read_mistake_replay import (
    BOOTSTRAP_SEED,
    MIN_CHAIN_SHARE,
    MIN_DEALS_PER_CHAIN,
    PARTS,
    RAW_DIR,
    RESULTS_DIR,
    part_of_hand,
)

from stacker.evaluate import bootstrap_ci

# The settings that may differ between the runs compared. Any other difference would be mixed up with
# the warm-up's effect.
MAY_DIFFER = ("warm_up", "seconds")


def count_chains(record, num_chains):
    """
    How many of one position's chains found enough matching deals.
    record: one line of a run's .jsonl; only its match counts are read, not its scores.
    num_chains: chains that were run, including any that gave no matching deal.
    Returns a dict: key (home_table, deal, turn_index), deal, weight, part, chain_share (share of the
      chains with at least MIN_DEALS_PER_CHAIN matching deals), usable (at least MIN_CHAIN_SHARE of them).
    """
    deals_from_chain = [0] * num_chains
    for chain in record["chains"]:
        deals_from_chain[chain] += 1
    good_chains = 0
    for count in deals_from_chain:
        if count >= MIN_DEALS_PER_CHAIN:
            good_chains += 1
    chain_share = good_chains / num_chains
    return {
        "key": (record["home_table"], record["deal"], record["turn_index"]),
        "deal": record["deal"],
        "weight": record["weight"],
        "part": part_of_hand(record["unseen_cards"]),
        "chain_share": chain_share,
        "usable": chain_share >= MIN_CHAIN_SHARE,
    }


def weighted_share(positions, value_name):
    """
    Average of positions' value_name, each counted weight times; None when there are no positions.
    value_name: "chain_share", or "usable" (True counts as 1).
    """
    total_weight = 0.0
    total = 0.0
    for position in positions:
        total_weight += position["weight"]
        total += position["weight"] * position[value_name]
    if total_weight == 0.0:
        return None
    return total / total_weight


def paired_difference(control_positions, arm_positions, num_deals, rng):
    """
    The weighted share of good chains, arm minus control, with its 95% CI over deals.
    control_positions, arm_positions: lists from count_chains, the same positions in the same order.
    num_deals: deals played, including deals where no position was kept. rng: random.Random.
    Returns a dict: mean, low, high.

    Both runs re-dealt the same positions, so each position is compared with itself and hard positions
    cancel out. Positions of one deal share its luck, so whole deals are resampled. Dividing by the average
    weight per deal turns the average into a share. That average is held fixed, so the CI's width
    is approximate; whether it lies above 0 does not depend on it.
    """
    if len(control_positions) != len(arm_positions):
        raise ValueError("the runs hold different positions, so they cannot be paired")
    deal_totals = [0.0] * num_deals
    total_weight = 0.0
    for control, arm in zip(control_positions, arm_positions, strict=True):
        if control["key"] != arm["key"] or control["weight"] != arm["weight"]:
            raise ValueError(f"the runs hold different positions: {control['key']} and {arm['key']}")
        deal_totals[control["deal"]] += control["weight"] * (arm["chain_share"] - control["chain_share"])
        total_weight += control["weight"]

    weight_per_deal = total_weight / num_deals
    differences = []
    for deal_total in deal_totals:
        differences.append(deal_total / weight_per_deal)
    mean, low, high = bootstrap_ci(differences, rng)
    return {"mean": mean, "low": low, "high": high}


def pick_warm_up(arms, control_name, control_usable_share):
    """
    The pass rule set before the runs (Nate, 2026-12-21 and 2026-12-22).
    control_name, control_usable_share: the warm-up the arms are compared with, and its usable share.
    arms: dict, warm-up name -> dict with usable_share and difference (paired_difference).
    Returns the passing arm with the highest usable share, or control_name if none passes. An arm
    passes when the low end of its CI is above 0 and its usable share is not below the control's.
    """
    picked = control_name
    for name in arms:
        if arms[name]["difference"]["low"] > 0.0 and arms[name]["usable_share"] >= control_usable_share:
            if picked == control_name or arms[name]["usable_share"] > arms[picked]["usable_share"]:
                picked = name
    return picked


def load_run(raw_dir, run_name):
    """One run's (run_config, positions), the positions as count_chains gives them."""
    run_config = json.loads((raw_dir / (run_name + ".json")).read_text())
    # A stopped position saved no deals, so its good chains would be counted as failed.
    if run_config.get("stop_early", False):
        raise ValueError(f"{run_name} was made with --stop-early, so its chains cannot be counted")
    positions = []
    with open(raw_dir / (run_name + ".jsonl")) as raw_file:
        for line in raw_file:
            positions.append(count_chains(json.loads(line), run_config["chains"]))
    return run_config, positions


def describe_run(run_name, run_config, positions):
    """What is reported for every run, the control included: its shares, overall and by part of the hand."""
    parts = {}
    for part in PARTS:
        part_positions = []
        for position in positions:
            if position["part"] == part:
                part_positions.append(position)
        parts[part] = {
            "positions": len(part_positions),
            "chain_share": weighted_share(part_positions, "chain_share"),
            "usable_share": weighted_share(part_positions, "usable"),
        }
    return {
        "run": run_name,
        "positions": len(positions),
        "chain_share": weighted_share(positions, "chain_share"),
        "usable_share": weighted_share(positions, "usable"),
        "parts": parts,
        "seconds": run_config["seconds"],
        "run_config": run_config,
    }


def main(argv=None):
    """Compares each arm's run with the control's and writes the summary. Returns its path."""
    parser = argparse.ArgumentParser(description="Compare warm-ups by how many chains find matching deals.")
    parser.add_argument("--control", required=True, help="run name of the warm-up to beat")
    parser.add_argument("--arms", nargs="+", required=True, help="run names of the arms")
    parser.add_argument("--output-name", required=True)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    control_config, control_positions = load_run(args.raw_dir, args.control)
    control_name = control_config["warm_up"]
    control_summary = describe_run(args.control, control_config, control_positions)

    rng = random.Random(BOOTSTRAP_SEED)
    arms = {}
    for run_name in args.arms:
        arm_config, arm_positions = load_run(args.raw_dir, run_name)
        for setting in control_config:
            if setting not in MAY_DIFFER and arm_config[setting] != control_config[setting]:
                parser.error(f"{run_name} differs from the control in {setting}")
        warm_up = arm_config["warm_up"]
        if warm_up == control_name or warm_up in arms:
            parser.error(f"--arms needs one run per warm-up other than the control; {run_name} is {warm_up}")
        arms[warm_up] = describe_run(run_name, arm_config, arm_positions)
        arms[warm_up]["difference"] = paired_difference(
            control_positions, arm_positions, control_config["deals"], rng)

    picked = pick_warm_up(arms, control_name, control_summary["usable_share"])
    summary = {"picked": picked, "control_name": control_name, "control": control_summary, "arms": arms}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / (args.output_name + ".json")
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"positions: {len(control_positions)}")
    print(f"{control_name}: chains {control_summary['chain_share']:.3f}, "
          f"usable {control_summary['usable_share']:.3f}, {control_summary['seconds']:.0f} s")
    for name in arms:
        difference = arms[name]["difference"]
        print(f"{name}: chains {arms[name]['chain_share']:.3f}, usable {arms[name]['usable_share']:.3f}, "
              f"{arms[name]['seconds']:.0f} s, minus {control_name} {difference['mean']:+.3f} "
              f"[{difference['low']:+.3f}, {difference['high']:+.3f}]")
    print(f"picked: {picked}")
    print(f"output: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
