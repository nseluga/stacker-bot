"""
Reads round 2 of the transformer search by the rule set before it ran (stage plan
generalist_explore, section 4): which 2 of the 7 arms are the candidates for round 3.

Every net played the same 1,000 dev deals of each of the six configs, one seat against heuristics.
A score is points per hand above an equal share, and the six configs count equally. An arm's late
score is its average over the nets saved at 96M and 100M samples in all.

Rule: the two best late scores are the candidates. An arm is named as a tie when its gap to the
second place, taken deal by deal, has a 95% interval that covers 0.

Also read, as the plan says:
    whole hand minus base at 3e-4   whether reading the whole hand helps; dropped if it is not ahead
    8 layers minus base at 3e-4     a trigger for the GTrXL gate if 8 layers are worse
    each arm minus the MLP          the same trigger if the best arm trails the MLP

Limits: one training seed per arm. The intervals cover luck in the deals, not luck in training.

Run from the repo root, after scripts/run_transformer_arms.py --round 2:
    PYTHONPATH=src .venv/bin/python scripts/read_transformer_round2.py
Output: results/generalist_explore/transformer_round2.json
"""

import json
import random

from evaluate_agents import RESULTS_ROOT, git_state
from read_config_scores import average_over_configs, interval_text, paired_gaps
from read_generalist_pilot import read_scores
from run_transformer_arms import FIELD, MLP_RUN, SLUG, scores_path, search_round

from stacker.cards import CONFIGS
from stacker.sealed import config_name

OUTPUT_PATH = RESULTS_ROOT / SLUG / "transformer_round2.json"
SETTINGS = search_round(2)

# The last two scored nets, 96M and 100M samples, make the late score.
LATE_NETS = 2
CANDIDATES = 2

BASE_ARM = "round2-base-lr3e-4"
WHOLE_HAND_ARM = "round2-whole-hand-lr3e-4"
EIGHT_LAYERS_ARM = "round2-layers8-lr3e-4"


def run_checkpoints(run):
    """The update numbers of a run's scored nets. The MLP's count from its own start."""
    if run == MLP_RUN:
        return SETTINGS.mlp_checkpoints
    else:
        return SETTINGS.scored_checkpoints


def scores_by_config(run, checkpoints):
    """
    One run's score on every deal of every config, averaged over the named checkpoints.
    Returns {number of players: list of floats, one per deal}.
    """
    scores = {}
    for num_players in sorted(CONFIGS):
        path = scores_path(
            run, num_players, run_checkpoints(run), SETTINGS.num_deals, SETTINGS.deal_seed
        )
        scores[num_players] = read_scores(path, FIELD, checkpoints, SETTINGS.num_deals)
    return scores


def average_score(scores, label):
    """
    The average over the configs in scores, each counting once, with its 95% interval.
    scores: as scores_by_config returns. label: names the comparison, so its interval comes out the
    same on every run. Returns a dict: mean, low, high.
    """
    return average_over_configs(scores, random.Random(f"{SETTINGS.deal_seed}|{label}"))


def gap_between(run, other_run, late_scores, player_counts):
    """
    The late score of run minus that of other_run, deal by deal, over the configs with these numbers
    of players. late_scores: {run: as scores_by_config returns}. Returns a dict: mean, low, high.
    """
    gaps = {}
    for num_players in player_counts:
        gaps[num_players] = paired_gaps(
            late_scores[run][num_players], late_scores[other_run][num_players]
        )
    return average_score(gaps, f"{run}|{other_run}|{sorted(player_counts)}")


def ties_with_second(ranked_arms, late_scores):
    """
    The arms whose gap to the second place cannot be told from 0, the first place included.
    ranked_arms: the arms, best late score first. Returns a list of arms.
    """
    second_arm = ranked_arms[CANDIDATES - 1]
    ties = []
    for arm in ranked_arms:
        if arm != second_arm:
            gap = gap_between(arm, second_arm, late_scores, sorted(CONFIGS))
            if gap["low"] <= 0 <= gap["high"]:
                ties.append(arm)
    return ties


def main():
    """Applies the rule, prints the table and the named gaps, and saves both."""
    readings = {}
    late_scores = {}
    for run in [*SETTINGS.arms, MLP_RUN]:
        checkpoints = run_checkpoints(run)
        curve = []
        # The arms and the MLP are at the same sample counts, so the MLP's numbers give them all.
        for checkpoint, mlp_checkpoint in zip(checkpoints, SETTINGS.mlp_checkpoints):
            score = average_score(scores_by_config(run, (checkpoint,)), f"{run}|{checkpoint}")
            score["updates_in_all"] = mlp_checkpoint
            curve.append(score)
        late_scores[run] = scores_by_config(run, checkpoints[-LATE_NETS:])
        late_by_config = {}
        for num_players, scores in late_scores[run].items():
            late_by_config[config_name(num_players)] = sum(scores) / len(scores)
        readings[run] = {
            "curve": curve,
            "late": average_score(late_scores[run], f"{run}|late"),
            "late_by_config": late_by_config,
        }

    late_means = {}
    for arm in SETTINGS.arms:
        late_means[arm] = readings[arm]["late"]["mean"]
        readings[arm]["late_minus_mlp"] = gap_between(arm, MLP_RUN, late_scores, sorted(CONFIGS))
    ranked_arms = sorted(late_means, key=late_means.get, reverse=True)
    candidates = ranked_arms[:CANDIDATES]
    ties = ties_with_second(ranked_arms, late_scores)

    print("points per hand above an equal share, against heuristics, late score")
    for arm in ranked_arms:
        note = ""
        if arm in candidates:
            note = ", candidate"
        if arm in ties:
            note += ", ties with the second place"
        print(
            f"{arm}: {interval_text(readings[arm]['late'])}, minus the MLP "
            f"{interval_text(readings[arm]['late_minus_mlp'])}{note}"
        )
    print(f"MLP generalist: {interval_text(readings[MLP_RUN]['late'])}")

    one_deck = []
    two_decks = []
    for num_players in sorted(CONFIGS):
        if CONFIGS[num_players].num_decks == 1:
            one_deck.append(num_players)
        else:
            two_decks.append(num_players)
    whole_hand_gaps = {
        "all": gap_between(WHOLE_HAND_ARM, BASE_ARM, late_scores, sorted(CONFIGS)),
        "one deck": gap_between(WHOLE_HAND_ARM, BASE_ARM, late_scores, one_deck),
        "two decks": gap_between(WHOLE_HAND_ARM, BASE_ARM, late_scores, two_decks),
    }
    for group, gap in whole_hand_gaps.items():
        print(f"whole hand minus 15 moves, {group}: {interval_text(gap)}")
    depth_gap = gap_between(EIGHT_LAYERS_ARM, BASE_ARM, late_scores, sorted(CONFIGS))
    print(f"8 layers minus 4, both at 3e-4: {interval_text(depth_gap)}")

    gaps_to_best = {}
    for arm in ranked_arms[1:]:
        gaps_to_best[arm] = gap_between(ranked_arms[0], arm, late_scores, sorted(CONFIGS))
        print(f"{ranked_arms[0]} minus {arm}: {interval_text(gaps_to_best[arm])}")

    commit, uncommitted_changes = git_state()
    record = {
        "runs": readings,
        "mlp_run": MLP_RUN,
        "ranked_arms": ranked_arms,
        "candidates": candidates,
        "ties_with_second_place": ties,
        "best_minus_other_arms": gaps_to_best,
        "whole_hand_minus_15_moves": whole_hand_gaps,
        "eight_layers_minus_four": depth_gap,
        "deals_per_config": SETTINGS.num_deals,
        "deal_seed": SETTINGS.deal_seed,
        "training_seed": SETTINGS.training_seed,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
