"""
Reads the two 600M long runs side by side (stage plan `generalist_explore`, step 2; decision log
2026-12-31): one net trained on all six configs from scratch, one from the 300M specialist net.

Both play the same new dev deals, one seat against five kinds of opponent: random, greedy, the
heuristic, a mix of styles (heuristic, greedy, the 60M pilot net) and a table of learned nets. A score
is points per hand above an equal share. None of the five is gating: they are likely to disagree, and
Nate weighs them together. So this script names a direction for each gap and never an overall winner.

How it works: a net's score on a deal is its average over 3 checkpoints, which cancels part of the
luck of one. Two scores are always subtracted deal by deal, so the luck of the cards cancels too.

What it reports:
  starts      the 300M start minus scratch at 600M, per opponent, per config and averaged over the
              six configs, each config counting once
  equal       the 300M start at 300M minus scratch at 600M: both then have 600M samples behind them,
              because the 300M start was trained on 4p1d before its run began
  progress    each run's gain from 450M to 600M, per opponent, per config and averaged: climbing,
              no clear gain, or worse
  specialist  on 4p1d, the 300M specialist's own scores, and each long run at 600M minus them
  curve       every score at 150M, 300M, 450M and 600M

Limits: one training seed each, on dev deals, so a direction and not a claim. "No clear gain" can hide
a small gain. At the learned-nets table both long runs meet their own earlier self, from 148M, and the
specialist does not. That table has no 150M point, because those exact nets sit in it. The pilot was trained from the 300M net, so it may play more like the 300M start.

Run from the repo root, after the scoring:
    PYTHONPATH=src .venv/bin/python scripts/read_generalist_long_runs.py
Input: the _deals.csv files evaluate_checkpoints.py wrote for the two long runs and the specialist.
Output: results/generalist_explore/long_runs_reading.json
"""

import json
import random

from evaluate_agents import RESULTS_ROOT, git_state, run_results_dir
from evaluate_checkpoints import MIXED_PREFIX, checkpoint_name_suffix
from read_config_scores import (
    FIELDS,
    NET_CHECKPOINT,
    NET_RUN,
    TRAINED_PLAYERS,
    average_over_configs,
    interval_text,
    paired_gaps,
    score_with_ci,
)
from read_generalist_pilot import PILOT_RUN, read_scores

from stacker.cards import CONFIGS
from stacker.sealed import config_name

OUTPUT_PATH = RESULTS_ROOT / "generalist_explore" / "long_runs_reading.json"

NUM_DEALS = 1000
DEAL_SEED = 59

SCRATCH = "scratch"
FROM_300M = "from 300M"
SPECIALIST = "300M specialist"
# Each net's run name and the folder its score files are in.
RUNS = {
    SCRATCH: "mixed_dmc_teapot_a24_u187500_seed38_fast_long-from-scratch",
    FROM_300M: "mixed_dmc_teapot_a24_u187500_seed38_fast_long-from-300m",
    SPECIALIST: NET_RUN,
}
RESULTS_DIRS = {
    SCRATCH: run_results_dir(RESULTS_ROOT / "generalist_explore", RUNS[SCRATCH]),
    FROM_300M: run_results_dir(RESULTS_ROOT / "generalist_explore", RUNS[FROM_300M]),
    SPECIALIST: run_results_dir(RESULTS_ROOT / "specialist", NET_RUN),
}

# A checkpoint's number is the updates done, 3,200 samples each, saved every 1,250. Each point of the
# curve averages the last 3 checkpoints up to it; 150M and 450M fall between two, so they end at 148M
# and 448M.
CURVE_POINTS = {
    "150M": (43750, 45000, 46250),
    "300M": (91250, 92500, 93750),
    "450M": (137500, 138750, 140000),
    "600M": (185000, 186250, 187500),
}
NETS_TABLE_POINT = "150M"
# Where the 300M start has as many samples behind it as scratch has at the end.
EQUAL_TOTAL_POINT = "300M"
BEFORE_END = "450M"
END = "600M"
SPECIALIST_CHECKPOINTS = (NET_CHECKPOINT,)

# The two mixed tables, as the scorer names them. The pilot's net sits at the styles table, so that
# table's file name also says which net it was.
STYLES_FIELD = MIXED_PREFIX + "styles"
NETS_FIELD = MIXED_PREFIX + "generalist-nets"
STYLES_NET_CHECKPOINT = 18750
ALL_FIELDS = (*FIELDS, STYLES_FIELD, NETS_FIELD)

CLIMBING = "climbing"
NO_CLEAR_GAIN = "no clear gain"
WORSE = "worse"


def scored_points(field):
    """The points of the curve one kind of opponent was played at, in training order."""
    points = []
    for point in CURVE_POINTS:
        # The long runs' 148M nets sit at the nets table, so it cannot score that point.
        if field == NETS_FIELD and point == NETS_TABLE_POINT:
            continue
        points.append(point)
    return points


def deals_csv(net_name, config, field):
    """
    Path of one net's per-deal scores on one config against one kind of opponent.
    net_name: a key of RUNS. field: one of ALL_FIELDS.
    The three scripted bots share a file and each mixed table has its own. A long run's file holds
    every checkpoint of its curve, and the specialist's holds its one checkpoint.
    """
    if net_name == SPECIALIST:
        scored_checkpoints = SPECIALIST_CHECKPOINTS
    else:
        scored_checkpoints = []
        for point in scored_points(field):
            scored_checkpoints.extend(CURVE_POINTS[point])

    run = RUNS[net_name]
    name = f"{run}_eval_dev_n{NUM_DEALS}_seed{DEAL_SEED}_on-{config}"
    if field in (STYLES_FIELD, NETS_FIELD):
        name += f"_{field}"
    if field == STYLES_FIELD:
        name += f"_vs_{PILOT_RUN}_ckpt{STYLES_NET_CHECKPOINT}"
    name += checkpoint_name_suffix(scored_checkpoints)
    return RESULTS_DIRS[net_name] / (name + "_deals.csv")


def net_scores(net_name, config, field, point=END):
    """
    One net's score on every deal, averaged over the checkpoints of one point of the curve.
    point: one of scored_points(field). The specialist has one checkpoint, so the point does not
    matter for it.
    Returns a list of NUM_DEALS floats, position i = deal i.
    """
    if net_name == SPECIALIST:
        checkpoints = SPECIALIST_CHECKPOINTS
    else:
        checkpoints = CURVE_POINTS[point]
    return read_scores(deals_csv(net_name, config, field), field, checkpoints, NUM_DEALS)


def reading_rng(*names):
    """The random draws for one interval, named by what it is about, so a rerun gives the same one."""
    return random.Random("|".join([str(DEAL_SEED), *names]))


def direction(gap, above, unclear, below):
    """
    Puts one gap's 95% interval into words: `above` when all of it is above 0, `below` when all of it
    is below 0, `unclear` when it contains 0. gap: a score_with_ci dict.
    """
    if gap["low"] > 0.0:
        return above
    if gap["high"] < 0.0:
        return below
    return unclear


def read_starts(configs):
    """
    The 300M start minus scratch at 600M, against every kind of opponent.
    Returns {field: {"configs": {config: gap}, "average": gap}}, each gap a dict: mean, low, high,
    better (the better start, or "no clear difference").
    """
    starts = {}
    for field in ALL_FIELDS:
        gaps_by_config = {}
        config_summaries = {}
        for config in configs:
            gaps_by_config[config] = paired_gaps(
                net_scores(FROM_300M, config, field), net_scores(SCRATCH, config, field)
            )
            config_summaries[config] = score_with_ci(
                gaps_by_config[config], reading_rng("starts", field, config)
            )
        average = average_over_configs(gaps_by_config, reading_rng("starts", field, "average"))
        for gap in (*config_summaries.values(), average):
            gap["better"] = direction(gap, FROM_300M, "no clear difference", SCRATCH)
        starts[field] = {"configs": config_summaries, "average": average}
    return starts


def read_equal_training(configs):
    """
    The 300M start at 300M minus scratch at 600M, so that each net has 600M samples behind it in all.
    Added after the scores were read, so it explains the gap in read_starts and decides nothing.
    Returns {field: gap}, averaged over the six configs, each a dict: mean, low, high, better.
    """
    equal = {}
    for field in ALL_FIELDS:
        gaps_by_config = {}
        for config in configs:
            gaps_by_config[config] = paired_gaps(
                net_scores(FROM_300M, config, field, EQUAL_TOTAL_POINT),
                net_scores(SCRATCH, config, field, END),
            )
        gap = average_over_configs(gaps_by_config, reading_rng("equal", field))
        gap["better"] = direction(gap, FROM_300M, "no clear difference", SCRATCH)
        equal[field] = gap
    return equal


def read_progress(configs):
    """
    Each long run's gain from 450M to 600M, against every kind of opponent.
    Returns {net name: {field: {"configs": {config: gain}, "average": gain}}}, each gain a dict: mean,
    low, high, progress (CLIMBING, NO_CLEAR_GAIN or WORSE).
    """
    progress = {}
    for net_name in (SCRATCH, FROM_300M):
        progress[net_name] = {}
        for field in ALL_FIELDS:
            gains_by_config = {}
            config_summaries = {}
            for config in configs:
                gains_by_config[config] = paired_gaps(
                    net_scores(net_name, config, field, END),
                    net_scores(net_name, config, field, BEFORE_END),
                )
                config_summaries[config] = score_with_ci(
                    gains_by_config[config], reading_rng("progress", net_name, field, config)
                )
            average = average_over_configs(
                gains_by_config, reading_rng("progress", net_name, field, "average")
            )
            for gain in (*config_summaries.values(), average):
                gain["progress"] = direction(gain, CLIMBING, NO_CLEAR_GAIN, WORSE)
            progress[net_name][field] = {"configs": config_summaries, "average": average}
    return progress


def read_specialist():
    """
    On 4p1d, the one config the specialist trained on: its own scores, and each long run at 600M
    minus the specialist.
    Returns {"scores": {field: mean, low, high}, "gaps": {net name: {field: gap}}}, each gap a dict:
    mean, low, high, better.
    """
    config = config_name(TRAINED_PLAYERS)
    specialist_scores = {}
    for field in ALL_FIELDS:
        rng = reading_rng("specialist", field)
        specialist_scores[field] = score_with_ci(net_scores(SPECIALIST, config, field), rng)

    gaps_by_net = {}
    for net_name in (SCRATCH, FROM_300M):
        gaps_by_net[net_name] = {}
        for field in ALL_FIELDS:
            gaps = paired_gaps(
                net_scores(net_name, config, field), net_scores(SPECIALIST, config, field)
            )
            gap = score_with_ci(gaps, reading_rng("specialist", net_name, field))
            gap["better"] = direction(gap, net_name, "no clear difference", SPECIALIST)
            gaps_by_net[net_name][field] = gap
    return {"scores": specialist_scores, "gaps": gaps_by_net}


def read_curve(configs):
    """
    Each long run's score at every point of the curve, against every kind of opponent.
    Returns {net name: {field: {point: {config or "average": mean, low, high}}}}.
    """
    curve = {}
    for net_name in (SCRATCH, FROM_300M):
        curve[net_name] = {}
        for field in ALL_FIELDS:
            curve[net_name][field] = {}
            for point in scored_points(field):
                scores_by_config = {}
                summaries = {}
                for config in configs:
                    scores_by_config[config] = net_scores(net_name, config, field, point)
                    rng = reading_rng("curve", net_name, field, point, config)
                    summaries[config] = score_with_ci(scores_by_config[config], rng)
                rng = reading_rng("curve", net_name, field, point, "average")
                summaries["average"] = average_over_configs(scores_by_config, rng)
                curve[net_name][field][point] = summaries
    return curve


def main():
    """Reads every score file, prints the gaps and the curve, and saves everything."""
    configs = []
    for num_players in sorted(CONFIGS):
        configs.append(config_name(num_players))

    starts = read_starts(configs)
    print("300M start minus scratch, at 600M")
    for field, gaps in starts.items():
        average = gaps["average"]
        print(f"  {field}, average: {interval_text(average)} {average['better']}")
        for config, gap in gaps["configs"].items():
            print(f"    {config}: {interval_text(gap)} {gap['better']}")

    equal = read_equal_training(configs)
    print("300M start minus scratch, each with 600M samples behind it in all")
    for field, gap in equal.items():
        print(f"  {field}, average: {interval_text(gap)} {gap['better']}")

    progress = read_progress(configs)
    print("gain from 450M to 600M")
    for net_name, gains_by_field in progress.items():
        for field, gains in gains_by_field.items():
            average = gains["average"]
            print(f"  {net_name}, {field}, average: {interval_text(average)} {average['progress']}")
            for config, gain in gains["configs"].items():
                print(f"    {config}: {interval_text(gain)} {gain['progress']}")

    specialist = read_specialist()
    print("long run minus the 300M specialist, on 4p1d")
    for net_name, gaps in specialist["gaps"].items():
        for field, gap in gaps.items():
            print(f"  {net_name}, {field}: {interval_text(gap)} {gap['better']}")

    curve = read_curve(configs)
    print("score averaged over the six configs")
    for net_name, points_by_field in curve.items():
        for field, points in points_by_field.items():
            for point, summaries in points.items():
                print(f"  {net_name}, {field}, {point}: {interval_text(summaries['average'])}")

    commit, uncommitted_changes = git_state()
    record = {
        "runs": RUNS,
        "curve_points": CURVE_POINTS,
        "deals_per_config": NUM_DEALS,
        "deal_seed": DEAL_SEED,
        "starts": starts,
        "equal_training": equal,
        "progress": progress,
        "specialist_4p1d": specialist,
        "curve": curve,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
