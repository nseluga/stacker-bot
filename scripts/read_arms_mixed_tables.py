"""
Reads the round 2 arms at the mixed tables by the rule set before they were scored (stage plan
generalist_explore, section 4, "Round 2 nets at the mixed tables").

Every net played the same 300 dev deals of each config, from every seat and with every seating of
the opponents. A score is points per hand above an equal share, averaged over five saves, and the
six configs count equally.

Rule: the generalist-nets table decides. An arm beats base at 3e-4 only if the 95% interval of its
gap, taken deal by deal, is all above 0 and it is ahead at 4 or more of the 5 saves. If no arm beats
base, base goes on to long training. The styles table is read the same way, for information only.

Limits: one training seed per arm. The opponents trained longer than the arms, so a score can be
below 0; only the gaps are read.

Run from the repo root, after scripts/score_arms_mixed_tables.py:
    PYTHONPATH=src .venv/bin/python scripts/read_arms_mixed_tables.py
Output: results/generalist_explore/transformer_mixed_tables.json
"""

import json
import random

import score_arms_mixed_tables as scoring
from evaluate_agents import RESULTS_ROOT, git_state
from read_config_scores import average_over_configs, interval_text, paired_gaps
from read_generalist_pilot import read_scores
from read_round2_extra_saves import SAMPLES_IN_MILLIONS, average_over_saves, config_average
from read_transformer_round2 import BASE_ARM
from run_transformer_arms import MLP_RUN, SLUG

from stacker.cards import CONFIGS
from stacker.sealed import config_name

OUTPUT_NAME = "transformer_mixed_tables.json"
# Of the five saves, how many an arm must be ahead at.
SAVES_AHEAD_NEEDED = 4


def beats_base(gap):
    """
    The rule for one arm. gap: a dict with low, the lower end of the gap's 95% interval, and
    gap_at_each_save, a list of five floats. Returns True if the arm beats base.
    """
    saves_ahead = 0
    for save_gap in gap["gap_at_each_save"]:
        if save_gap > 0:
            saves_ahead += 1
    return gap["low"] > 0 and saves_ahead >= SAVES_AHEAD_NEEDED


def scores_by_save(run, table):
    """
    One run's score on every deal at each of its five saves, oldest first.
    Returns a list of five {number of players: list of floats, one per deal}.
    """
    saves = []
    for checkpoint in scoring.checkpoints_of(run):
        scores = {}
        for num_players in sorted(CONFIGS):
            path = scoring.scores_path(run, table, num_players)
            scores[num_players] = read_scores(
                path, f"mixed-{table}", (checkpoint,), scoring.NUM_DEALS
            )
        saves.append(scores)
    return saves


def interval_of(scores, label):
    """
    The average over the configs with its 95% interval: a dict of mean, low, high.
    label: names the comparison, so the interval comes out the same on every run.
    """
    return average_over_configs(scores, random.Random(f"{scoring.DEAL_SEED}|{label}"))


def read_table(table):
    """
    Every run's score at one table, and its gap to base and to the MLP.
    Returns {run: dict of score, curve, by_config, minus_base and minus_mlp}; a gap is a dict of
    mean, low, high and gap_at_each_save, or None for a run against itself.
    """
    averages = {}
    readings = {}
    for run in (*scoring.ARMS, MLP_RUN):
        saves = scores_by_save(run, table)
        averages[run] = average_over_saves(saves)
        curve = []
        for save in saves:
            curve.append(config_average(save))
        by_config = {}
        for num_players, scores in averages[run].items():
            by_config[config_name(num_players)] = sum(scores) / len(scores)
        readings[run] = {
            "score": interval_of(averages[run], f"{table}|{run}"),
            "curve": curve,
            "by_config": by_config,
        }

    for run, reading in readings.items():
        for key, other_run in (("minus_base", BASE_ARM), ("minus_mlp", MLP_RUN)):
            if run == other_run:
                reading[key] = None
                continue
            gaps = {}
            for num_players in sorted(CONFIGS):
                gaps[num_players] = paired_gaps(
                    averages[run][num_players], averages[other_run][num_players]
                )
            reading[key] = interval_of(gaps, f"{table}|{run}|{other_run}")
            gap_at_each_save = []
            for own_mean, other_mean in zip(reading["curve"], readings[other_run]["curve"]):
                gap_at_each_save.append(own_mean - other_mean)
            reading[key]["gap_at_each_save"] = gap_at_each_save
    return readings


def arms_that_beat_base(readings):
    """The arms the rule passes, best gap first. readings: as read_table returns."""
    gap_by_arm = {}
    for arm in scoring.ARMS:
        gap = readings[arm]["minus_base"]
        if gap is not None and beats_base(gap):
            gap_by_arm[arm] = gap["mean"]
    return sorted(gap_by_arm, key=gap_by_arm.get, reverse=True)


def main():
    """Prints both tables, applies the rule to the nets table, and saves it all."""
    tables = {}
    for table in scoring.ARMS_TABLES:
        tables[table] = read_table(table)
        print(f"{table}: points per hand above an equal share, average of five saves")
        for run, reading in tables[table].items():
            print(f"  {run}: {interval_text(reading['score'])}")
            for key in ("minus_base", "minus_mlp"):
                if reading[key] is not None:
                    gap_texts = []
                    for save_gap in reading[key]["gap_at_each_save"]:
                        gap_texts.append(f"{save_gap:+.3f}")
                    print(
                        f"    {key}: {interval_text(reading[key])}, each save "
                        f"{' '.join(gap_texts)}"
                    )
        print(f"  arms that beat base here: {arms_that_beat_base(tables[table])}")

    winners = arms_that_beat_base(tables[scoring.NETS_TABLE])
    if len(winners) > 0:
        print(f"by the rule, these beat base: {winners}")
    else:
        print("by the rule, no arm beats base: base goes on to long training")

    commit, uncommitted_changes = git_state()
    record = {
        "samples_in_millions": SAMPLES_IN_MILLIONS,
        "tables": tables,
        "deciding_table": scoring.NETS_TABLE,
        "arms_that_beat_base": winners,
        "deals_per_config": scoring.NUM_DEALS,
        "deal_seed": scoring.DEAL_SEED,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    output_path = RESULTS_ROOT / SLUG / OUTPUT_NAME
    with open(output_path, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
