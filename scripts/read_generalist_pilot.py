"""
Reads the mixed-config pilot by the rule set before it ran (stage plan `generalist_explore`, step 1,
part C): did 60M samples on all six configs make the 300M net better on the five it had never seen?

The pilot started as a copy of the 300M net, which trained on 4p1d only. The control is that net,
unchanged. Both played the same new dev deals, one seat against a table of one kind of opponent, and a
score is points per hand above an equal share.

How it works: the pilot's score on a deal is its average over its last 3 checkpoints, which cancels
part of the luck of one. The gap on a deal is the pilot's score minus the control's, against the
config's yardstick opponent (chosen in part A). The five new configs count equally, whatever their
number of deals.

Rule, on the average gap over the five new configs and its 95% interval:
  all above 0     learns: go on to the transformer
  contains 0      unclear: show the curves, Nate decides on one extension
  all below 0     fails: stop and check the training loop
A config whose own interval is all below 0 is flagged, even when the rule says learns.

Reported, not judged: every score against random, greedy and heuristic; the gap on 4p1d, where some
loss is expected; the gap at earlier checkpoints; and the saved exploit net's edge over the pilot beside
its edge over the 300M net, which it was trained to beat.

Limits: one training seed, on dev deals. The intervals cover luck in the deals, not luck in training.

Run from the repo root, after the scoring:
    PYTHONPATH=src .venv/bin/python scripts/read_generalist_pilot.py
Input: the _deals.csv files evaluate_checkpoints.py wrote for the pilot, the control and the exploit
net, and results/generalist_explore/existing_players.json for the yardsticks.
Output: results/generalist_explore/pilot_reading.json
"""

import json
import random
import statistics

from evaluate_agents import RESULTS_ROOT, git_state, run_results_dir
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
from read_config_scores import OUTPUT_PATH as YARDSTICKS_PATH
from read_exploit_cause import EXPLOIT_CHECKPOINTS, TARGET_DEAL_SEED, TARGET_DEALS, TARGET_FIELD
from read_exploit_climb import CONTINUED_RUN

from stacker.arms import end_scores
from stacker.cards import CONFIGS
from stacker.sealed import config_name

OUTPUT_PATH = RESULTS_ROOT / "generalist_explore" / "pilot_reading.json"

NUM_DEALS = 1000
DEAL_SEED = 58

# A checkpoint's number is the updates done, 3,200 samples each: 18,750 updates is 60M samples.
SAMPLES_PER_UPDATE = 3200
PILOT_RUN = "mixed_dmc_teapot_a24_u18750_seed37_from-300m"
CURVE_CHECKPOINTS = (3750, 7500, 11250, 15000, 16250, 17500, 18750)
END_CHECKPOINTS = (16250, 17500, 18750)
PILOT_RESULTS_DIR = run_results_dir(RESULTS_ROOT / "generalist_explore", PILOT_RUN)

CONTROL_CHECKPOINTS = (NET_CHECKPOINT,)
CONTROL_RESULTS_DIR = run_results_dir(RESULTS_ROOT / "specialist", NET_RUN)

EXPLOIT_RESULTS_DIR = run_results_dir(RESULTS_ROOT / "specialist", CONTINUED_RUN)

LEARNS = "learns: go on to the transformer, plan the long run"
UNCLEAR = "unclear: show the curves, Nate decides on one extension"
FAILS = "fails: stop, check the loop before any more training"


def checkpoint_part(checkpoints):
    """The end of a score file's name, which lists every checkpoint scored, e.g. "ckpt16250-17500"."""
    checkpoint_texts = []
    for checkpoint in checkpoints:
        checkpoint_texts.append(str(checkpoint))
    return "ckpt" + "-".join(checkpoint_texts)


def config_deals_csv(results_dir, run, config, scored_checkpoints):
    """Path of one net's per-deal scores on one config, on this reading's deals."""
    return results_dir / (
        f"{run}_eval_dev_n{NUM_DEALS}_seed{DEAL_SEED}_on-{config}"
        f"_{checkpoint_part(scored_checkpoints)}_deals.csv"
    )


def read_scores(deals_csv, field, checkpoints, num_deals):
    """
    One net's score on every deal against one field, averaged over the named checkpoints.
    Returns a list of num_deals floats, position i = deal i. Raises ValueError if the file does not
    hold deals 0 to num_deals - 1, because nets are paired by position.
    """
    deal_indices, scores = end_scores(deals_csv, field, checkpoints)
    if deal_indices != list(range(num_deals)):
        raise ValueError(f"{deals_csv}: does not hold deals 0 to {num_deals - 1}")
    return scores


def read_gaps(yardsticks, pilot_checkpoints):
    """
    The pilot minus the control on every deal of every config, against the config's yardstick.
    yardsticks: {config: field name}. pilot_checkpoints: the ones averaged into the pilot's score.
    Returns {config: list of NUM_DEALS floats}.
    """
    gaps_by_config = {}
    for config, yardstick in yardsticks.items():
        pilot_csv = config_deals_csv(PILOT_RESULTS_DIR, PILOT_RUN, config, CURVE_CHECKPOINTS)
        control_csv = config_deals_csv(CONTROL_RESULTS_DIR, NET_RUN, config, CONTROL_CHECKPOINTS)
        gaps_by_config[config] = paired_gaps(
            read_scores(pilot_csv, yardstick, pilot_checkpoints, NUM_DEALS),
            read_scores(control_csv, yardstick, CONTROL_CHECKPOINTS, NUM_DEALS),
        )
    return gaps_by_config


def new_config_average(gaps_by_config, label):
    """
    The average gap over the five configs the 300M net never trained on, each counting once.
    gaps_by_config: as read_gaps returns. label: names the comparison, so its interval comes out the
    same on every run.
    Returns a dict: mean, low, high.
    """
    new_config_gaps = {}
    for config, gaps in gaps_by_config.items():
        if config != config_name(TRAINED_PLAYERS):
            new_config_gaps[config] = gaps
    return average_over_configs(new_config_gaps, random.Random(f"{DEAL_SEED}|average|{label}"))


def read_outcome(average_gap):
    """The rule in the module docstring. average_gap: a dict with low and high, the 95% interval."""
    if average_gap["low"] > 0.0:
        return LEARNS
    if average_gap["high"] < 0.0:
        return FAILS
    return UNCLEAR


def judge_pilot(yardsticks):
    """
    Applies the rule to the score files.
    yardsticks: {config: field name}, all six configs.
    Returns a dict: gaps ({config: mean, low, high}), average_gap (the five new configs), outcome,
    and flagged (the configs whose whole interval is below 0).
    """
    gaps_by_config = read_gaps(yardsticks, END_CHECKPOINTS)
    config_gaps = {}
    flagged = []
    for config, gaps in gaps_by_config.items():
        config_gaps[config] = score_with_ci(gaps, random.Random(f"{DEAL_SEED}|{config}|gap"))
        if config_gaps[config]["high"] < 0.0:
            flagged.append(config)
    average_gap = new_config_average(gaps_by_config, "end")
    return {
        "gaps": config_gaps,
        "average_gap": average_gap,
        "outcome": read_outcome(average_gap),
        "flagged": flagged,
    }


def read_curve(yardsticks):
    """
    The pilot's gap at each scored checkpoint alone, so the progress over training can be seen.
    Returns {millions of samples: {"configs": {config: mean gap}, "average_gap": mean, low, high}}.
    """
    curve = {}
    for checkpoint in CURVE_CHECKPOINTS:
        gaps_by_config = read_gaps(yardsticks, (checkpoint,))
        config_means = {}
        for config, gaps in gaps_by_config.items():
            config_means[config] = statistics.fmean(gaps)
        millions = checkpoint * SAMPLES_PER_UPDATE // 1_000_000
        curve[millions] = {
            "configs": config_means,
            "average_gap": new_config_average(gaps_by_config, f"checkpoint {checkpoint}"),
        }
    return curve


def read_levels(yardsticks):
    """
    Each net's own score against every field on every config.
    Returns {config: {"pilot vs random": mean, low, high, ...}}.
    """
    levels = {}
    for config in yardsticks:
        levels[config] = {}
        nets = {
            "pilot": (
                config_deals_csv(PILOT_RESULTS_DIR, PILOT_RUN, config, CURVE_CHECKPOINTS),
                END_CHECKPOINTS,
            ),
            "control": (
                config_deals_csv(CONTROL_RESULTS_DIR, NET_RUN, config, CONTROL_CHECKPOINTS),
                CONTROL_CHECKPOINTS,
            ),
        }
        for net_name, (deals_csv, checkpoints) in nets.items():
            for field in FIELDS:
                scores = read_scores(deals_csv, field, checkpoints, NUM_DEALS)
                rng = random.Random(f"{DEAL_SEED}|{config}|{net_name}|{field}")
                levels[config][f"{net_name} vs {field}"] = score_with_ci(scores, rng)
    return levels


def read_exploit_edges():
    """
    The exploit net's edge on 4p1d over the pilot, and over the 300M net it was trained to beat, on the
    same deals. A bigger edge over the pilot can mean the pilot kept the hole or is just weaker here.
    Returns {"vs pilot", "vs 300M", "vs pilot minus vs 300M"}, each a dict: mean, low, high.
    """
    edges = {}
    targets = {
        "vs pilot": (PILOT_RUN, END_CHECKPOINTS[-1]),
        "vs 300M": (NET_RUN, NET_CHECKPOINT),
    }
    for name, (target_run, target_checkpoint) in targets.items():
        deals_csv = EXPLOIT_RESULTS_DIR / (
            f"{CONTINUED_RUN}_eval_dev_n{TARGET_DEALS}_seed{TARGET_DEAL_SEED}"
            f"_vs_{target_run}_ckpt{target_checkpoint}"
            f"_{checkpoint_part(EXPLOIT_CHECKPOINTS)}_deals.csv"
        )
        edges[name] = read_scores(deals_csv, TARGET_FIELD, EXPLOIT_CHECKPOINTS, TARGET_DEALS)
    edges["vs pilot minus vs 300M"] = paired_gaps(edges["vs pilot"], edges["vs 300M"])

    summary = {}
    for name, values in edges.items():
        summary[name] = score_with_ci(values, random.Random(f"{TARGET_DEAL_SEED}|exploit|{name}"))
    return summary


def main():
    """Judges the pilot, then prints and saves the outcome with everything reported beside it."""
    with open(YARDSTICKS_PATH) as file:
        existing_players = json.load(file)
    yardsticks = {}
    for num_players in sorted(CONFIGS):
        config = config_name(num_players)
        yardsticks[config] = existing_players["configs"][config]["yardstick"]

    judgement = judge_pilot(yardsticks)
    print("pilot minus 300M net, against the yardstick")
    for config, gap in judgement["gaps"].items():
        print(f"  {config}: {interval_text(gap)}")
    print(f"average over the five new configs: {interval_text(judgement['average_gap'])}")
    print(f"outcome: {judgement['outcome']}")
    print(f"flagged configs: {judgement['flagged']}")

    levels = read_levels(yardsticks)
    for config, scores in levels.items():
        print(config)
        for name, score in scores.items():
            print(f"  {name}: {interval_text(score)}")

    curve = read_curve(yardsticks)
    print("average gap by samples")
    for millions, point in curve.items():
        print(f"  {millions}M: {interval_text(point['average_gap'])}")

    exploit_edges = read_exploit_edges()
    print("exploit net on 4p1d")
    for name, edge in exploit_edges.items():
        print(f"  {name}: {interval_text(edge)}")

    commit, uncommitted_changes = git_state()
    record = {
        "pilot_run": PILOT_RUN,
        "pilot_checkpoints": END_CHECKPOINTS,
        "control_run": NET_RUN,
        "control_checkpoints": CONTROL_CHECKPOINTS,
        "deals_per_config": NUM_DEALS,
        "deal_seed": DEAL_SEED,
        "yardsticks": yardsticks,
        **judgement,
        "levels": levels,
        "curve_by_million_samples": curve,
        "exploit_deals": TARGET_DEALS,
        "exploit_deal_seed": TARGET_DEAL_SEED,
        "exploit_net_4p1d": exploit_edges,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
