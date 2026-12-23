"""
Reads the saved scores of a mistake replay run (stage plan `mistake_replay`, pieces 5, 6, 8 and 9).

run_mistake_replay.py saves, for each position, what the net's top 3 moves scored on every re-dealt
hand. This script turns those scores into one number, the points per hand the net could recover by
switching moves, and applies the reading rule set before the run (decision log 2026-12-21). It plays
no games, so a run can be read again without running it again.

  is_readable      do the re-deals agree with each other, so the position can be judged at all?
  split_half_gain  one half of the re-deals picks a move, the other half scores it.
  points_per_hand  adds the gains up per hand, with a 95% CI over deals.
  read_result      the reading rule.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/mistake_replay/read_mistake_replay.py --run <run name>
     --chains C reads only the first C chains, to see whether the gain still rises with more re-deals.
     --run A B joins a run and the run that carried it on (--first-deal), and reads them as one.
     --step 1 or 2 applies the main run's two-step rule (decision log 2026-12-22). Step 1 reads the flagged
       choices only and can only say "gain" or "go on to step 2". Step 2 reads every choice. Two looks give
       luck two chances to look like a gain, so each look must be 97.5% sure instead of 95%.
Input: runs/mistake_replay/<run name>.{jsonl,json}.
Output: results/mistake_replay/<last run name>[_c<C>][_step<S>].json
"""

import argparse
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np

from stacker.evaluate import QUANTILE_STEPS, bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "runs" / "mistake_replay"
RESULTS_DIR = REPO_ROOT / "results" / "mistake_replay"

# The four tables. The first two find positions and measure gains; the last two only finish the hands.
HOME_SELF = "home-self"
HOME_STYLES = "home-styles"
HELD_OUT_NETS = "held-out-nets"
HELD_OUT_NOISY = "held-out-noisy"
HOME_TABLES = (HOME_SELF, HOME_STYLES)
HELD_OUT_TABLES = (HELD_OUT_NETS, HELD_OUT_NOISY)

# What a run's re-dealing knew about the rivals: which bot sits where, or only that each is one of the six
# bots of the two home tables.
KNOWN_RIVALS = "known"
SIX_RIVALS = "six"
RIVAL_CHOICES = (KNOWN_RIVALS, SIX_RIVALS)

# is_readable: a chain counts with at least this many matching deals (2 for each of its halves), and at
# least this share of the chains must count.
MIN_DEALS_PER_CHAIN = 4
MIN_CHAIN_SHARE = 0.75
# The chains agree when split R-hat is at most this. 1.01 is advised for reporting one estimate precisely
# (Vehtari et al. 2021); here the gains of many positions are averaged (Nate, 2026-12-21).
MAX_R_HAT = 1.1

# The reading rule's bar in points per hand, and the share of choices that must be readable for a plain "no gain".
GAIN_BAR = 0.015
MIN_READABLE_SHARE = 0.80
GAIN = "gain"
STYLE_SPECIFIC = "style-specific"
NO_GAIN = "no gain"
NO_GAIN_WHERE_READABLE = "no gain where we could look"
UNCLEAR = "unclear"
GO_ON = "go on to step 2"
NOT_READ = "not read: the re-dealt scores do not match the real-deal scores"

# The two looks of the main run. Each uses a 97.5% CI for "is the gain above zero": 1/80 is left out at each
# end, so the two looks together keep the false-alarm chance at 5% (Bonferroni).
STEP_ONE = 1
STEP_TWO = 2
TWO_LOOK_QUANTILE_STEPS = 80
# Settings that must match before two runs may be read as one.
SHARED_SETTINGS = ("tested_net", "seed", "chains", "deals_per_chain", "warm_up_swaps", "spacing_swaps", "warm_up",
                   "keep_rate")

# Parts of the hand by unseen cards (39 at the start). 15 is as far as the sampler had settled in
# earlier work; the rest of the hand is cut in half.
LATE_MAX_UNSEEN = 15
MIDDLE_MAX_UNSEEN = 27
EARLY = "early"
MIDDLE = "middle"
LATE = "late"
PARTS = (EARLY, MIDDLE, LATE)

# Deals needed for 80% power to see a gain of GAIN_BAR in a two-sided 95% test: (2.8 * SD / bar) squared.
POWER_FACTOR = 2.8
BOOTSTRAP_SEED = 43
LISTED_MISTAKES = 20


def split_r_hat(first_halves, second_halves):
    """
    Split R-hat: how much more the chains differ from each other than each differs inside itself.
    first_halves, second_halves: float [C, n], n values from the start and the end of each of C chains.
    Returns a float: about 1 when all halves tell the same story, large when they do not.

    Each half counts as its own chain, so a chain that is still drifting disagrees with itself. The
    spread of the half means is added to the spread inside the halves and compared with the latter.
    """
    halves = np.concatenate([first_halves, second_halves])  # [2C, n]
    values_per_half = halves.shape[1]
    within_variance = np.mean(np.var(halves, axis=1, ddof=1))
    between_variance = np.var(np.mean(halves, axis=1), ddof=1)

    # No spread inside any half. Equal halves agree fully (e.g. a move that gains the same on every
    # possible deal); different halves are chains stuck in different places.
    if within_variance == 0.0:
        if between_variance == 0.0:
            return 1.0
        else:
            return math.inf
    total_variance = (values_per_half - 1) / values_per_half * within_variance + between_variance
    return float(math.sqrt(total_variance / within_variance))


def is_readable(chains, values, top_index, num_chains):
    """
    Whether the re-deals of one position can be trusted.
    chains: int [N], the chain each re-deal came from, in draw order. values: float [N, M], what each
      of the M moves scored on each re-deal. top_index: the column of the net's own move.
    num_chains: chains that were run, including any that gave no matching deal.
    Returns True or False. False means "can't tell", never "the miss was luck".

    Every chain starts from its own random deal, so chains that end up agreeing have forgotten where
    they started. What must agree is the number we use: how much each other move gains over the net's.
    """
    # Keep the chains that gave enough matching deals to be split in two.
    chain_values = []
    for chain in range(num_chains):
        one_chain = values[chains == chain]
        if len(one_chain) >= MIN_DEALS_PER_CHAIN:
            chain_values.append(one_chain)
    if len(chain_values) == 0 or len(chain_values) < MIN_CHAIN_SHARE * num_chains:
        return False

    # R-hat needs halves of one length, so the shortest chain sets it. Only this check drops deals.
    shortest = len(chain_values[0])
    for one_chain in chain_values:
        shortest = min(shortest, len(one_chain))
    half_length = shortest // 2

    for move in range(values.shape[1]):
        if move == top_index:
            continue
        first_halves = []
        second_halves = []
        for one_chain in chain_values:
            gains = one_chain[:, move] - one_chain[:, top_index]
            first_halves.append(gains[:half_length])
            second_halves.append(gains[-half_length:])
        if split_r_hat(np.array(first_halves), np.array(second_halves)) > MAX_R_HAT:
            return False
    return True


def split_half_gain(chains, pick_values, measure_values, top_index):
    """
    The gain from switching moves at one position, with luck kept out.
    chains: int [N], the chain each re-deal came from; at least 2 different chains.
    pick_values: float [N, M], the moves' scores at the home table, which choose the move.
    measure_values: float [N, M], the scores the chosen move is judged on: the same array for the home
      table, or a held-out table's scores on the same re-deals.
    top_index: the column of the net's own move. Returns a float in points for this one choice.

    The best of 3 noisy averages looks good partly by luck. So one half of the re-deals picks the move and
    the other half, which had no say, scores it. Then the halves swap roles and the two answers are
    averaged. The halves are whole chains, because neighbouring deals in a chain are alike and would
    carry the luck across. When the pick is wrong the gain can be negative, so this may understate the
    true gain but does not overstate it on average (van Hasselt 2010).
    """
    # Every other chain goes to the first half.
    chain_names = np.unique(chains)
    if len(chain_names) < 2:
        raise ValueError("split_half_gain needs re-deals from at least 2 chains")
    in_first_half = np.isin(chains, chain_names[::2])

    gains = []
    for picking in (in_first_half, ~in_first_half):
        move_means = np.mean(pick_values[picking], axis=0)
        best_move = int(np.argmax(move_means))
        # A tie is no reason to leave the net's own move.
        if move_means[best_move] == move_means[top_index]:
            best_move = top_index
        scoring = ~picking
        gains.append(np.mean(measure_values[scoring, best_move] - measure_values[scoring, top_index]))
    return float(np.mean(gains))


def points_per_hand(positions, value_name, home_tables, num_deals, rng, quantile_steps=QUANTILE_STEPS):
    """
    A per-choice value added up to points per hand, with its CI over deals (95% by default).
    positions: list of dicts with home_table, deal, weight, readable and value_name (position_summary).
    value_name: the entry to add up, e.g. "gain". home_tables: the home tables to average over.
    num_deals: deals played at each home table, including deals where no position was kept.
    rng: random.Random for the bootstrap. quantile_steps: the CI's width, as in bootstrap_ci.
    Returns a dict: mean, low, high, sd (of the per-deal totals).

    Each home table plays one hand per deal. A position counts weight times, since it stands for that
    many choices. An unreadable one adds 0: no gain was shown there. Positions of one deal share its
    luck, so whole deals are resampled.
    """
    # Start every deal at 0, so a deal with nothing to gain still pulls the average down.
    deal_totals = [0.0] * num_deals
    for position in positions:
        if position["home_table"] in home_tables and position["readable"]:
            deal_totals[position["deal"]] += position["weight"] * position[value_name] / len(home_tables)
    mean, low, high = bootstrap_ci(deal_totals, rng, quantile_steps)
    return {"mean": mean, "low": low, "high": high, "sd": statistics.stdev(deal_totals)}


def read_result(main_result, table_results, readable_share):
    """
    The reading rule set before the run (decision log 2026-12-21).
    main_result: points_per_hand over both home tables. table_results: one points_per_hand dict per
      table, home and held out. readable_share: share of choices, by weight, that are readable.
    Returns GAIN, STYLE_SPECIFIC, NO_GAIN, NO_GAIN_WHERE_READABLE or UNCLEAR.
    """
    # The whole interval is under the bar: any gain is too small to matter.
    if main_result["high"] < GAIN_BAR:
        if readable_share >= MIN_READABLE_SHARE:
            return NO_GAIN
        else:
            return NO_GAIN_WHERE_READABLE

    # The interval reaches the bar but does not rule out zero.
    if main_result["low"] <= 0.0:
        return UNCLEAR

    # A real gain on average. It is style-specific if any table clearly loses from the same switches.
    for table_result in table_results:
        if table_result["high"] < 0.0:
            return STYLE_SPECIFIC
    return GAIN


def part_of_hand(unseen_cards):
    """EARLY, MIDDLE or LATE, by how many cards the tested seat cannot see."""
    if unseen_cards <= LATE_MAX_UNSEEN:
        return LATE
    elif unseen_cards <= MIDDLE_MAX_UNSEEN:
        return MIDDLE
    else:
        return EARLY


def position_summary(record, num_chains):
    """
    One saved position turned into the values points_per_hand adds up.
    record: one line of the run's .jsonl (run_mistake_replay.replay_game). num_chains: read chains 0 to
      num_chains - 1 only. Returns the record's own fields without its raw scores, plus part, readable,
      matching_deals, and for a readable position: gain (home table), the gain of each held-out table
      under the table's name, and real_minus_redealt, the net's move on the real deal minus its
      average over the re-deals.
    """
    summary = {}
    for name in ("home_table", "deal", "seat", "turn_index", "unseen_cards", "flagged", "weight", "moves",
                 "top_index"):
        summary[name] = record[name]
    top_index = record["top_index"]
    summary["part"] = part_of_hand(record["unseen_cards"])

    chains = np.array(record["chains"], dtype=np.int64)
    used = chains < num_chains
    summary["matching_deals"] = int(np.sum(used))
    home_values = np.array(record["values"][record["home_table"]], dtype=np.float64)[used]
    summary["readable"] = is_readable(chains[used], home_values, top_index, num_chains)
    if summary["readable"]:
        summary["gain"] = split_half_gain(chains[used], home_values, home_values, top_index)
        for table in HELD_OUT_TABLES:
            table_values = np.array(record["values"][table], dtype=np.float64)[used]
            summary[table] = split_half_gain(chains[used], home_values, table_values, top_index)
        redealt_mean = float(np.mean(home_values[:, top_index]))
        summary["real_minus_redealt"] = record["real_values"][top_index] - redealt_mean
    return summary


def readable_weight_share(positions):
    """Share of choices, by weight, that are readable; None when there are no positions."""
    total_weight = 0.0
    readable_weight = 0.0
    for position in positions:
        total_weight += position["weight"]
        if position["readable"]:
            readable_weight += position["weight"]
    if total_weight == 0.0:
        return None
    return readable_weight / total_weight


def load_runs(run_names, raw_dir):
    """
    The saved lines of one run, or of a run and the runs that carried it on.
    run_names: list of run names in deal order. raw_dir: Path with their .jsonl and .json files.
    Returns (records, run_configs): the saved positions of all runs, and each run's saved arguments.
    Raises ValueError when the runs differ in a setting, or leave out or repeat a deal.
    """
    records = []
    run_configs = []
    next_deal = 0
    for run_name in run_names:
        run_config = json.loads((raw_dir / (run_name + ".json")).read_text())
        # Runs saved before --first-deal existed all start at deal 0.
        first_deal = run_config.get("first_deal", 0)
        if first_deal != next_deal:
            raise ValueError(f"{run_name} starts at deal {first_deal}, expected {next_deal}")
        next_deal = run_config["deals"]
        run_configs.append(run_config)
        for setting in SHARED_SETTINGS:
            # Runs saved before there was a choice of warm-up do not name one.
            if run_config.get(setting) != run_configs[0].get(setting):
                raise ValueError(f"{run_name} has a different {setting} from {run_names[0]}")

        with open(raw_dir / (run_name + ".jsonl")) as raw_file:
            for line in raw_file:
                records.append(json.loads(line))
    return records, run_configs


def read_step(step, main_result, strict_low, table_results, readable_share):
    """
    The two-step reading rule (decision log 2026-12-22).
    step: STEP_ONE (main_result and table_results cover flagged choices only) or STEP_TWO (every choice).
    strict_low: the low end of main_result's 97.5% CI. The other arguments are read_result's.
    Returns GAIN or GO_ON at step 1, and any reading of read_result at step 2.

    Only "is the gain above zero" uses the stricter CI. The bar and the table check keep the 95% CI.
    """
    reading = read_result({"low": strict_low, "high": main_result["high"]}, table_results, readable_share)
    # The flagged choices are only part of the hand, so step 1 can show a gain but never rule one out.
    if step == STEP_ONE and reading != GAIN:
        return GO_ON
    else:
        return reading


def main(argv=None):
    """Reads the saved scores, applies the reading rule, writes the summary. Returns its path."""
    parser = argparse.ArgumentParser(description="Read a mistake replay run.")
    parser.add_argument("--run", required=True, nargs="+", help="run names, as run_mistake_replay.py printed them, in deal order")
    parser.add_argument("--step", type=int, choices=(STEP_ONE, STEP_TWO), help="apply the two-step rule; default: one look")
    parser.add_argument("--chains", type=int, help="read only the first C chains; default all")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    records, run_configs = load_runs(args.run, args.raw_dir)
    # Misses alone are picked for bad luck on the real deal, so the real-deal check would always fail.
    for run_config in run_configs:
        if run_config.get("flagged_only", False):
            parser.error("a --flagged-only run is read by compare_rivals.py")
    # --deals counts from deal 0, so the last run's count covers them all.
    num_deals = run_configs[-1]["deals"]
    output_name = args.run[-1]
    num_chains = run_configs[0]["chains"]
    if args.chains is not None:
        if not 2 <= args.chains <= num_chains:
            parser.error(f"--chains must be 2 to {num_chains} for this run")
        # A stopped position saved no deals, though its first C chains alone might have been readable.
        for run_config in run_configs:
            if args.chains < num_chains and run_config.get("stop_early", False):
                parser.error("--chains cannot read fewer chains of a run made with --stop-early")
        num_chains = args.chains
        output_name = output_name + f"_c{num_chains}"
    if args.step is not None:
        output_name = output_name + f"_step{args.step}"

    positions = []
    for record in records:
        positions.append(position_summary(record, num_chains))

    # The choices whose gains are read. The checks further down always use every choice.
    gain_positions = []
    for position in positions:
        if args.step != STEP_ONE or position["flagged"]:
            gain_positions.append(position)

    # The main number, then each table by itself. A held-out table finishes the hands of both home tables.
    rng = random.Random(BOOTSTRAP_SEED)
    main_result = points_per_hand(gain_positions, "gain", HOME_TABLES, num_deals, rng)
    tables = {}
    for table in HOME_TABLES:
        tables[table] = points_per_hand(gain_positions, "gain", (table,), num_deals, rng)
    for table in HELD_OUT_TABLES:
        tables[table] = points_per_hand(gain_positions, table, HOME_TABLES, num_deals, rng)

    # The check that comes first: the real deal is one of the deals that fit, so on average the net's
    # move must score the same on it as on the re-deals. The weights undo the picking of flagged misses.
    real_deal_check = points_per_hand(positions, "real_minus_redealt", HOME_TABLES, num_deals, rng)
    check_passes = real_deal_check["low"] <= 0.0 <= real_deal_check["high"]
    readable_share = readable_weight_share(positions)
    # The same seed as main_result, so both CIs come from the same resamples.
    strict_result = points_per_hand(gain_positions, "gain", HOME_TABLES, num_deals, random.Random(BOOTSTRAP_SEED),
                                    TWO_LOOK_QUANTILE_STEPS)
    if not check_passes:
        reading = NOT_READ
    elif args.step is None:
        reading = read_result(main_result, list(tables.values()), readable_share)
    else:
        reading = read_step(args.step, main_result, strict_result["low"], list(tables.values()), readable_share)

    # How much of each part of the hand could be read.
    parts = {}
    for part in PARTS:
        part_positions = []
        for position in positions:
            if position["part"] == part:
                part_positions.append(position)
        parts[part] = {"positions": len(part_positions), "readable_share": readable_weight_share(part_positions)}

    # The largest mistakes that stick. Descriptive only: a few pass by chance.
    readable_positions = []
    for position in gain_positions:
        if position["readable"]:
            readable_positions.append(position)
    readable_positions.sort(key=lambda position: position["gain"], reverse=True)

    summary = {
        "runs": args.run,
        "step": args.step,
        "chains_read": num_chains,
        "reading": reading,
        "recoverable_points_per_hand": main_result,
        "recoverable_points_per_hand_97.5": strict_result,
        "tables": tables,
        "real_deal_check": real_deal_check,
        "real_deal_check_passes": check_passes,
        "positions": len(positions),
        "readable_share": readable_share,
        "parts": parts,
        "deals": num_deals,
        "deals_needed": math.ceil((POWER_FACTOR * main_result["sd"] / GAIN_BAR) ** 2),
        "largest_gains": readable_positions[:LISTED_MISTAKES],
        "run_configs": run_configs,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / (output_name + ".json")
    output_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"positions: {len(positions)}, readable share by weight: {readable_share}")
    print(f"real minus re-dealt: {real_deal_check['mean']:+.3f} "
          f"[{real_deal_check['low']:+.3f}, {real_deal_check['high']:+.3f}]")
    print(f"recoverable points per hand: {main_result['mean']:+.4f} "
          f"[{main_result['low']:+.4f}, {main_result['high']:+.4f}]")
    print(f"97.5% interval: [{strict_result['low']:+.4f}, {strict_result['high']:+.4f}]")
    print(f"reading: {reading}")
    print(f"output: {output_path}")
    return output_path


if __name__ == "__main__":
    main()
