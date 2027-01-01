"""
Reads round 1 of the transformer search by the rule set before it ran (stage plan
generalist_explore, section 4): which 5 of the 11 arms go on.

Every arm played the same 300 dev deals of each of the six configs, one seat against heuristics. A
score is points per hand above an equal share, and the six configs count equally.
    late   the average over the nets saved at 16M and 20M samples
    early  the average over the nets saved at 8M and 12M samples

Rule: keep the 4 arms with the best late score, and of the rest the one that climbed most from early
to late. That last place protects a slow starter: large nets and low learning rates often look bad
early and win later.

Reported, not judged: each arm's 95% interval; each whole-hand arm minus the same arm with 15 moves
of history, deal by deal, also for one-deck and two-deck configs apart; and the MLP generalist at
the same sample counts.

Limits: one training seed per arm, and the best of 11 is partly luck. The intervals cover luck in
the deals, not luck in training.

Run from the repo root, after scripts/run_transformer_arms.py:
    PYTHONPATH=src .venv/bin/python scripts/read_transformer_arms.py
Output: results/generalist_explore/transformer_round1.json
"""

import json
import random

from evaluate_agents import RESULTS_ROOT, git_state
from read_config_scores import average_over_configs, interval_text, paired_gaps
from read_generalist_pilot import read_scores
from run_transformer_arms import (
    ARMS,
    DEAL_SEED,
    FIELD,
    MLP_RUN,
    NUM_DEALS,
    SCORED_CHECKPOINTS,
    SLUG,
    TRAINING_SEED,
    scores_path,
)

from stacker.cards import CONFIGS
from stacker.sealed import config_name

OUTPUT_PATH = RESULTS_ROOT / SLUG / "transformer_round1.json"

EARLY_CHECKPOINTS = SCORED_CHECKPOINTS[:2]
LATE_CHECKPOINTS = SCORED_CHECKPOINTS[2:]
KEPT_BY_LATE_SCORE = 4

# Each whole-hand arm and the arm that differs from it only in how much history it reads.
HISTORY_TWINS = {
    "round1-whole-hand-lr1e-4": "round1-base-lr1e-4",
    "round1-whole-hand-lr3e-4": "round1-base-lr3e-4",
}


def scores_by_config(run, checkpoints):
    """
    One run's score on every deal of every config, averaged over the named checkpoints.
    Returns {number of players: list of NUM_DEALS floats}.
    """
    scores = {}
    for num_players in sorted(CONFIGS):
        path = scores_path(run, num_players)
        scores[num_players] = read_scores(path, FIELD, checkpoints, NUM_DEALS)
    return scores


def average_score(scores, label):
    """
    The average over the configs in scores, each counting once, with its 95% interval.
    scores: as scores_by_config returns. label: names the comparison, so its interval comes out the
    same on every run. Returns a dict: mean, low, high.
    """
    return average_over_configs(scores, random.Random(f"{DEAL_SEED}|{label}"))


def arms_to_keep(early_means, late_means):
    """
    The rule in the module docstring.
    early_means, late_means: {arm: average score}, the same arms in both.
    Returns (by_late_score, by_climb): the list of KEPT_BY_LATE_SCORE arms, best first, and the arm
    that climbed most among the others.
    """
    ranked_arms = sorted(late_means, key=late_means.get, reverse=True)
    by_late_score = ranked_arms[:KEPT_BY_LATE_SCORE]
    climbs = {}
    for arm in ranked_arms[KEPT_BY_LATE_SCORE:]:
        climbs[arm] = late_means[arm] - early_means[arm]
    return by_late_score, max(climbs, key=climbs.get)


def history_gaps(whole_hand_arm, short_history_arm):
    """
    How much reading the whole hand changed the late score, paired deal by deal.
    Returns {"all" / "one deck" / "two decks": mean, low, high}.
    """
    long_scores = scores_by_config(whole_hand_arm, LATE_CHECKPOINTS)
    short_scores = scores_by_config(short_history_arm, LATE_CHECKPOINTS)
    gaps_by_group = {"all": {}, "one deck": {}, "two decks": {}}
    for num_players in long_scores:
        gaps = paired_gaps(long_scores[num_players], short_scores[num_players])
        gaps_by_group["all"][num_players] = gaps
        if CONFIGS[num_players].num_decks == 1:
            gaps_by_group["one deck"][num_players] = gaps
        else:
            gaps_by_group["two decks"][num_players] = gaps
    averages = {}
    for group, gaps in gaps_by_group.items():
        averages[group] = average_score(gaps, f"{whole_hand_arm}|{group}")
    return averages


def read_run(run):
    """One run's early and late average and its late score per config, as a dict."""
    late_scores = scores_by_config(run, LATE_CHECKPOINTS)
    late_by_config = {}
    for num_players, scores in late_scores.items():
        late_by_config[config_name(num_players)] = sum(scores) / len(scores)
    return {
        "early": average_score(scores_by_config(run, EARLY_CHECKPOINTS), f"{run}|early"),
        "late": average_score(late_scores, f"{run}|late"),
        "late_by_config": late_by_config,
    }


def main():
    """Applies the rule, prints the table and the history gaps, and saves both."""
    readings = {}
    early_means = {}
    late_means = {}
    for arm in ARMS:
        readings[arm] = read_run(arm)
        early_means[arm] = readings[arm]["early"]["mean"]
        late_means[arm] = readings[arm]["late"]["mean"]
    by_late_score, by_climb = arms_to_keep(early_means, late_means)

    print("points per hand above an equal share, against heuristics")
    for arm in sorted(ARMS, key=late_means.get, reverse=True):
        verdict = "dropped"
        if arm in by_late_score:
            verdict = "kept, late score"
        elif arm == by_climb:
            verdict = "kept, climbed most"
        print(
            f"{arm}: early {early_means[arm]:+.3f}, late {interval_text(readings[arm]['late'])}, "
            f"{verdict}"
        )

    # The arms are read even when the MLP was not scored: it is a comparison, not part of the rule.
    mlp_reading = None
    if scores_path(MLP_RUN, min(CONFIGS)).exists():
        mlp_reading = read_run(MLP_RUN)
        print(
            f"MLP generalist: early {mlp_reading['early']['mean']:+.3f}, "
            f"late {interval_text(mlp_reading['late'])}"
        )

    twin_gaps = {}
    for whole_hand_arm, short_history_arm in HISTORY_TWINS.items():
        twin_gaps[whole_hand_arm] = history_gaps(whole_hand_arm, short_history_arm)
        for group, gap in twin_gaps[whole_hand_arm].items():
            print(f"{whole_hand_arm} minus 15 moves, {group}: {interval_text(gap)}")

    commit, uncommitted_changes = git_state()
    record = {
        "arms": readings,
        "kept_by_late_score": by_late_score,
        "kept_by_climb": by_climb,
        "whole_hand_minus_15_moves": twin_gaps,
        "mlp_run": MLP_RUN,
        "mlp": mlp_reading,
        "early_checkpoints": EARLY_CHECKPOINTS,
        "late_checkpoints": LATE_CHECKPOINTS,
        "deals_per_config": NUM_DEALS,
        "deal_seed": DEAL_SEED,
        "training_seed": TRAINING_SEED,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
