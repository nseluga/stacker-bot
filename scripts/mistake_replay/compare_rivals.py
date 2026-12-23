"""
Reads Check A (stage plan `mistake_replay`, "Check A"): does the gain hold when the re-dealing does not
know which bot sits where?

Step 1's re-deals knew each rival's bot exactly. A run made with --rivals six models every rival by the
same six bots instead. This script reads that run's points per hand, applies the rule set before the run
(decision log 2026-12-22), and sets it beside step 1 on the same choices. Only misses ("flagged"
choices) are read, and an unreadable choice adds 0.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/mistake_replay/compare_rivals.py
     --run <six-rivals run name> --known <step 1 run name>
Input: runs/mistake_replay/<run name>.{jsonl,json}. Output: results/mistake_replay/<run>_vs_known.json
"""

import argparse
import json
import random
import statistics
from pathlib import Path

from mistake_replay.read_mistake_replay import (
    BOOTSTRAP_SEED,
    GAIN,
    HELD_OUT_TABLES,
    HOME_TABLES,
    KNOWN_RIVALS,
    NO_GAIN,
    PARTS,
    RAW_DIR,
    RESULTS_DIR,
    SHARED_SETTINGS,
    SIX_RIVALS,
    load_runs,
    points_per_hand,
    position_summary,
    read_result,
    readable_weight_share,
)

# What each reading leads to.
PLAN_EXIT = "plan the ExIt arm with these re-deals"
NO_EXIT = "no ExIt: the gain needed knowing the rivals"
NATE_DECIDES = "Nate decides"


def next_step(reading):
    """What the rule says to do after a reading of read_result."""
    if reading == GAIN:
        return PLAN_EXIT
    elif reading == NO_GAIN:
        return NO_EXIT
    else:
        return NATE_DECIDES


def pair_positions(six_positions, known_positions, num_deals):
    """
    Matches every choice of the six-rivals run with the same choice of the known-rivals run.
    six_positions, known_positions: lists from position_summary. The known run may hold more: its
      unflagged choices and its deals from num_deals on are left out. num_deals: deals in the six run.
    Returns a list of dicts, one per choice: home_table, deal, weight, readable (always True, so that
      points_per_hand adds every one), six_gain and known_gain (0 where that run is unreadable),
      difference (six minus known) and both_readable.
    Raises ValueError when the two runs do not hold exactly the same choices.
    """
    known_by_choice = {}
    for position in known_positions:
        if position["flagged"] and position["deal"] < num_deals:
            known_by_choice[(position["home_table"], position["deal"], position["turn_index"])] = position
    if len(known_by_choice) != len(six_positions):
        raise ValueError(f"{len(six_positions)} choices against {len(known_by_choice)} in the known-rivals run")

    pairs = []
    for six in six_positions:
        choice = (six["home_table"], six["deal"], six["turn_index"])
        if choice not in known_by_choice:
            raise ValueError(f"the known-rivals run does not hold {choice}")
        known = known_by_choice[choice]
        gains = []
        for position in (six, known):
            if position["readable"]:
                gains.append(position["gain"])
            else:
                gains.append(0.0)
        six_gain, known_gain = gains
        pairs.append({
            "home_table": six["home_table"],
            "deal": six["deal"],
            "weight": six["weight"],
            "readable": True,
            "six_gain": six_gain,
            "known_gain": known_gain,
            "difference": six_gain - known_gain,
            "both_readable": six["readable"] and known["readable"],
        })
    return pairs


def describe_parts(positions, different_deals, num_deals, rng):
    """
    The six-rivals run by part of the hand. positions: list from position_summary. different_deals: list
    in the same order, how many of each choice's re-deals are not repeats. num_deals: deals played.
    Returns a dict, part -> choices, readable_share, gain (points_per_hand), median_different_deals
    (over readable choices; None without any).
    """
    parts = {}
    for part in PARTS:
        part_positions = []
        readable_counts = []
        for position, count in zip(positions, different_deals, strict=True):
            if position["part"] == part:
                part_positions.append(position)
                if position["readable"]:
                    readable_counts.append(count)
        if len(readable_counts) > 0:
            median_count = statistics.median(readable_counts)
        else:
            median_count = None
        parts[part] = {
            "choices": len(part_positions),
            "readable_share": readable_weight_share(part_positions),
            "gain": points_per_hand(part_positions, "gain", HOME_TABLES, num_deals, rng),
            "median_different_deals": median_count,
        }
    return parts


def interval_text(result):
    """A points_per_hand result as "mean [low, high]"."""
    return f"{result['mean']:+.4f} [{result['low']:+.4f}, {result['high']:+.4f}]"


def main(argv=None):
    """Reads the six-rivals run, compares it with the known-rivals run, writes the summary. Returns its path."""
    parser = argparse.ArgumentParser(description="Read Check A: re-deals that do not know the rivals.")
    parser.add_argument("--run", required=True, help="run name made with --rivals six --flagged-only")
    parser.add_argument("--known", required=True, help="run name of step 1, which knew the rivals")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    six_records, six_configs = load_runs([args.run], args.raw_dir)
    known_records, known_configs = load_runs([args.known], args.raw_dir)
    six_config = six_configs[0]
    known_config = known_configs[0]
    if six_config.get("rivals") != SIX_RIVALS or not six_config.get("flagged_only"):
        parser.error("--run must be made with --rivals six --flagged-only")
    # Runs saved before there was a choice all knew the rivals.
    if known_config.get("rivals", KNOWN_RIVALS) != KNOWN_RIVALS:
        parser.error("--known must be a run that knew the rivals")
    # Any other difference between the runs would be mixed up with the effect of not knowing the rivals.
    for setting in SHARED_SETTINGS:
        if six_config[setting] != known_config[setting]:
            parser.error(f"the runs differ in {setting}")
    num_deals = six_config["deals"]
    num_chains = six_config["chains"]

    six_positions = []
    different_deals = []
    for record in six_records:
        six_positions.append(position_summary(record, num_chains))
        different_deals.append(record["different_deals"])
    known_positions = []
    for record in known_records:
        known_positions.append(position_summary(record, num_chains))

    # The number the rule reads, then each table by itself, as in read_mistake_replay.
    rng = random.Random(BOOTSTRAP_SEED)
    main_result = points_per_hand(six_positions, "gain", HOME_TABLES, num_deals, rng)
    tables = {}
    for table in HOME_TABLES:
        tables[table] = points_per_hand(six_positions, "gain", (table,), num_deals, rng)
    for table in HELD_OUT_TABLES:
        tables[table] = points_per_hand(six_positions, table, HOME_TABLES, num_deals, rng)
    readable_share = readable_weight_share(six_positions)
    reading = read_result(main_result, list(tables.values()), readable_share)

    # Beside step 1 on the same choices. The second set leaves out choices only one run could read, so a
    # gain lost there comes from the re-deals and not from choices that became unreadable.
    pairs = pair_positions(six_positions, known_positions, num_deals)
    both_readable_pairs = []
    for pair in pairs:
        if pair["both_readable"]:
            both_readable_pairs.append(pair)
    comparisons = {}
    for name, compared_pairs in (("all_choices", pairs), ("readable_in_both", both_readable_pairs)):
        comparisons[name] = {"choices": len(compared_pairs)}
        for value_name in ("six_gain", "known_gain", "difference"):
            comparisons[name][value_name] = points_per_hand(compared_pairs, value_name, HOME_TABLES, num_deals, rng)

    summary = {
        "run": args.run,
        "known_run": args.known,
        "reading": reading,
        "next_step": next_step(reading),
        "recoverable_points_per_hand": main_result,
        "tables": tables,
        "choices": len(six_positions),
        "readable_share": readable_share,
        "comparisons": comparisons,
        "parts": describe_parts(six_positions, different_deals, num_deals, rng),
        "deals": num_deals,
        "run_configs": [six_config, known_config],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / (args.run + "_vs_known.json")
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"choices: {len(six_positions)}, readable share: {readable_share:.3f}")
    print(f"recoverable points per hand: {interval_text(main_result)}")
    for table in tables:
        print(f"{table}: {interval_text(tables[table])}")
    for name in comparisons:
        print(f"{name}: {comparisons[name]['choices']} choices, "
              f"known rivals {interval_text(comparisons[name]['known_gain'])}, "
              f"six minus known {interval_text(comparisons[name]['difference'])}")
    print(f"reading: {reading}")
    print(f"next: {next_step(reading)}")
    print(f"output: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
