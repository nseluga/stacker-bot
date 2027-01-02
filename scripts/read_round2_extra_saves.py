"""
Reads five late saves of round 2, not two: the nets at 84M, 88M, 92M, 96M and 100M samples of four
arms and the MLP (stage plan generalist_explore, section 4, "Three more saves").

A net's score moves by about 0.01 from one save to the next, so two saves are too few to rank close
arms. Every net played the same 1,000 dev deals of each config, one seat against heuristics.

Rule, set before the three new scores existed: whole hand minus base, averaged over the five saves
deal by deal. All of the 95% interval below 0: whole hand stays dropped. Otherwise it trains on.

Limits: the intervals cover luck in the deals. The gap at each save is printed too, because it shows
how much the gap moves while the nets train, which the intervals leave out.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/read_round2_extra_saves.py
Output: results/generalist_explore/transformer_round2_extra_saves.json
"""

import json

from evaluate_agents import RESULTS_ROOT, git_state
from read_config_scores import interval_text, paired_gaps
from read_generalist_pilot import read_scores
from read_transformer_round2 import (
    BASE_ARM,
    EIGHT_LAYERS_ARM,
    SETTINGS,
    WHOLE_HAND_ARM,
    average_score,
)
from run_transformer_arms import FIELD, MLP_RUN, SLUG, scores_path

from stacker.cards import CONFIGS

OUTPUT_PATH = RESULTS_ROOT / SLUG / "transformer_round2_extra_saves.json"
WIDTH_256_ARM = "round2-width256-lr3e-4"
ARMS = (WHOLE_HAND_ARM, BASE_ARM, WIDTH_256_ARM, EIGHT_LAYERS_ARM)
SAMPLES_IN_MILLIONS = (84, 88, 92, 96, 100)

# The new score files hold 84M, 88M and 92M. The MLP's updates count from its own start.
ARM_NEW_CHECKPOINTS = (20_000, 21_250, 22_500)
MLP_NEW_CHECKPOINTS = (26_250, 27_500, 28_750)
# The last two nets of the round 2 score files are 96M and 100M.
LATE_NETS = 2

# {name: (run, the run it is compared with)}.
COMPARISONS = {
    "whole hand minus base": (WHOLE_HAND_ARM, BASE_ARM),
    "width 256 minus base": (WIDTH_256_ARM, BASE_ARM),
    "8 layers minus base": (EIGHT_LAYERS_ARM, BASE_ARM),
    "width 256 minus 8 layers": (WIDTH_256_ARM, EIGHT_LAYERS_ARM),
    "whole hand minus MLP": (WHOLE_HAND_ARM, MLP_RUN),
    "base minus MLP": (BASE_ARM, MLP_RUN),
    "width 256 minus MLP": (WIDTH_256_ARM, MLP_RUN),
    "8 layers minus MLP": (EIGHT_LAYERS_ARM, MLP_RUN),
}


def scores_by_save(run):
    """
    One run's score on every deal at each of the five saves, oldest first.
    Returns a list of five {number of players: list of floats, one per deal}.
    """
    if run == MLP_RUN:
        new_checkpoints = MLP_NEW_CHECKPOINTS
        old_checkpoints = SETTINGS.mlp_checkpoints
    else:
        new_checkpoints = ARM_NEW_CHECKPOINTS
        old_checkpoints = SETTINGS.scored_checkpoints
    saves = []
    for file_checkpoints, wanted in (
        (new_checkpoints, new_checkpoints),
        (old_checkpoints, old_checkpoints[-LATE_NETS:]),
    ):
        for checkpoint in wanted:
            scores = {}
            for num_players in sorted(CONFIGS):
                path = scores_path(
                    run, num_players, file_checkpoints, SETTINGS.num_deals, SETTINGS.deal_seed
                )
                scores[num_players] = read_scores(
                    path, FIELD, (checkpoint,), SETTINGS.num_deals
                )
            saves.append(scores)
    return saves


def average_over_saves(saves):
    """The same shape as one save: each deal's score averaged over the saves."""
    averages = {}
    for num_players in sorted(CONFIGS):
        deal_scores = []
        for save in saves:
            deal_scores.append(save[num_players])
        averages[num_players] = []
        for scores_of_deal in zip(*deal_scores):
            averages[num_players].append(sum(scores_of_deal) / len(saves))
    return averages


def config_average(scores):
    """The mean score over the deals of each config, each config counting once."""
    total = 0.0
    for deal_scores in scores.values():
        total += sum(deal_scores) / len(deal_scores)
    return total / len(scores)


def main():
    """Prints each run's five saves and every comparison, applies the rule, and saves it all."""
    saves = {}
    averages = {}
    runs = {}
    for run in (*ARMS, MLP_RUN):
        saves[run] = scores_by_save(run)
        averages[run] = average_over_saves(saves[run])
        curve = []
        for save in saves[run]:
            curve.append(config_average(save))
        runs[run] = {"curve": curve, "average": average_score(averages[run], f"{run}|five")}
        print(f"{run}: {interval_text(runs[run]['average'])}")

    comparisons = {}
    for name, (run, other_run) in COMPARISONS.items():
        gaps = {}
        for num_players in sorted(CONFIGS):
            gaps[num_players] = paired_gaps(
                averages[run][num_players], averages[other_run][num_players]
            )
        gap_at_each_save = []
        gap_texts = []
        for own_mean, other_mean in zip(runs[run]["curve"], runs[other_run]["curve"]):
            gap_at_each_save.append(own_mean - other_mean)
            gap_texts.append(f"{own_mean - other_mean:+.3f}")
        comparisons[name] = average_score(gaps, name)
        comparisons[name]["gap_at_each_save"] = gap_at_each_save
        print(f"{name}: {interval_text(comparisons[name])}, each save {' '.join(gap_texts)}")

    whole_hand_stays_dropped = comparisons["whole hand minus base"]["high"] < 0
    print(f"whole hand stays dropped: {whole_hand_stays_dropped}")

    commit, uncommitted_changes = git_state()
    record = {
        "samples_in_millions": SAMPLES_IN_MILLIONS,
        "runs": runs,
        "comparisons": comparisons,
        "whole_hand_stays_dropped": whole_hand_stays_dropped,
        "deals_per_config": SETTINGS.num_deals,
        "deal_seed": SETTINGS.deal_seed,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
