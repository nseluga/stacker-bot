"""
Reads how well the existing players do on each of the six configs, before any generalist training
(stage plan generalist_explore, step 1 part A).

Every score is points per hand above an equal share, from one test seat against a table of one kind
of opponent. Every player scored here saw the same 1,000 deals of a config.

How it works:
  1. The yardstick. A config's yardstick is the opponent the generalist will be judged against there.
     It is the heuristic when the heuristic beats greedy (95% interval above 0), and greedy otherwise.
  2. The table. The 300M net, trained on 4p1d only, is scored against random, greedy and the
     heuristic on every config.
  3. The five-config average. Each new config counts once, however many deals it has. For the
     interval, each config's own deals are redrawn separately, because a 3p1d deal can never stand
     in for an 8p2d one.
  4. The net against the heuristic as a player. Both faced greedy on the same deals, so they are
     compared deal by deal: net minus heuristic.

This sets the bar for the pilot. It cannot pass or fail the approach. The intervals cover luck in the
deals, not luck in training: the net is one training seed.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/read_config_scores.py
Input: heuristic against greedy (evaluate_agents.py), results/generalist_explore/, and the 300M net's
  scores (evaluate_checkpoints.py --players), results/specialist/runs/<run>/. Deal seed 57.
Output: results/generalist_explore/existing_players.json
"""

import csv
import json
import random
import statistics

from evaluate_agents import RESULTS_ROOT, git_state, run_results_dir

from stacker.arms import end_scores
from stacker.cards import CONFIGS
from stacker.evaluate import BOOTSTRAP_RESAMPLES, QUANTILE_STEPS, bootstrap_ci
from stacker.sealed import config_name

AGENT_RESULTS_DIR = RESULTS_ROOT / "generalist_explore"
OUTPUT_PATH = AGENT_RESULTS_DIR / "existing_players.json"

NET_RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
NET_CHECKPOINT = 93750
NET_RESULTS_DIR = run_results_dir(RESULTS_ROOT / "specialist", NET_RUN)

NUM_DEALS = 1000
DEAL_SEED = 57
# The net trained here, so it is left out of the average over new configs.
TRAINED_PLAYERS = 4

HEURISTIC = "heuristic"
GREEDY = "greedy"
FIELDS = ("random", GREEDY, HEURISTIC)


def read_agent_scores(scores_csv):
    """
    One scripted player's score on every deal, from an evaluate_agents.py file.
    scores_csv: path to its .csv, rows (deal_index, difference).
    Returns a list of floats, position i = deal i. Raises ValueError if the rows are not deals 0, 1,
    2, ... in order, because players are paired by position.
    """
    scores = []
    with open(scores_csv) as file:
        for row in csv.DictReader(file):
            if int(row["deal_index"]) != len(scores):
                raise ValueError(f"{scores_csv}: deal {row['deal_index']} at row {len(scores)}")
            scores.append(float(row["difference"]))
    return scores


def pick_yardstick(heuristic_over_greedy):
    """
    The opponent a config is judged against (stage plan generalist_explore, part A).
    heuristic_over_greedy: the heuristic's score against greedy there, a score_with_ci dict.
    """
    if heuristic_over_greedy["low"] > 0.0:
        return HEURISTIC
    else:
        return GREEDY


def score_with_ci(scores, rng):
    """
    The mean of one float per deal and its 95% interval.
    scores: list of floats. rng: a random.Random, for the redraws.
    Returns a dict: mean, low, high.
    """
    mean, low, high = bootstrap_ci(scores, rng)
    return {"mean": mean, "low": low, "high": high}


def paired_gaps(first_scores, second_scores):
    """
    How much better the first player did on each deal: first minus second.
    first_scores, second_scores: one float per deal, position i = deal i.
    Returns a list of floats. Raises ValueError when they do not hold the same number of deals.
    """
    if len(first_scores) != len(second_scores):
        raise ValueError(f"{len(first_scores)} deals against {len(second_scores)}: cannot pair")
    gaps = []
    for first_score, second_score in zip(first_scores, second_scores):
        gaps.append(first_score - second_score)
    return gaps


def average_over_configs(values_by_config, rng):
    """
    The average over configs, each counting once, with a 95% interval.
    values_by_config: {config: list of floats, one per deal}, scores or paired gaps.
    rng: a random.Random, for the redraws.
    Returns a dict: mean, low, high.
    """
    config_means = []
    for values in values_by_config.values():
        config_means.append(statistics.fmean(values))

    # One redraw: every config's deals are redrawn from that config alone, then the config means
    # are averaged. The spread of these averages is the interval, as in bootstrap_ci.
    redrawn_averages = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        redrawn_means = []
        for values in values_by_config.values():
            redrawn_means.append(statistics.fmean(rng.choices(values, k=len(values))))
        redrawn_averages.append(statistics.fmean(redrawn_means))
    cut_points = statistics.quantiles(redrawn_averages, n=QUANTILE_STEPS, method="inclusive")
    return {"mean": statistics.fmean(config_means), "low": cut_points[0], "high": cut_points[-1]}


def interval_text(score):
    """A score_with_ci dict as text, e.g. "+0.254 [+0.239, +0.269]"."""
    return f"{score['mean']:+.3f} [{score['low']:+.3f}, {score['high']:+.3f}]"


def main():
    """Reads every config's scores, picks the yardsticks, prints and saves the table."""
    table = {}
    # Per deal, on the new configs only: the net's score against the yardstick, and the net minus
    # the heuristic when both faced greedy.
    yardstick_scores = {}
    gaps_over_heuristic = {}
    for num_players in sorted(CONFIGS):
        config = config_name(num_players)
        heuristic_csv = AGENT_RESULTS_DIR / (
            f"{config}_heuristic-vs-greedy_seats0_dev_n{NUM_DEALS}_seed{DEAL_SEED}.csv"
        )
        heuristic_scores = read_agent_scores(heuristic_csv)
        net_csv = NET_RESULTS_DIR / (
            f"{NET_RUN}_eval_dev_n{NUM_DEALS}_seed{DEAL_SEED}_on-{config}"
            f"_ckpt{NET_CHECKPOINT}_deals.csv"
        )
        net_scores = {}
        for field in FIELDS:
            deal_indices, net_scores[field] = end_scores(net_csv, field, (NET_CHECKPOINT,))
            if deal_indices != list(range(NUM_DEALS)):
                raise ValueError(f"{net_csv}: does not hold deals 0 to {NUM_DEALS - 1}")

        # The seed names the comparison, so each interval comes out the same on every run.
        row = {}
        row["heuristic_vs_greedy"] = score_with_ci(
            heuristic_scores, random.Random(f"{DEAL_SEED}|{config}|heuristic|greedy"))
        row["yardstick"] = pick_yardstick(row["heuristic_vs_greedy"])
        for field in FIELDS:
            row[f"net_vs_{field}"] = score_with_ci(
                net_scores[field], random.Random(f"{DEAL_SEED}|{config}|net|{field}"))
        gaps = paired_gaps(net_scores[GREEDY], heuristic_scores)
        row["net_minus_heuristic_vs_greedy"] = score_with_ci(
            gaps, random.Random(f"{DEAL_SEED}|{config}|net minus heuristic"))
        table[config] = row
        if num_players != TRAINED_PLAYERS:
            yardstick_scores[config] = net_scores[row["yardstick"]]
            gaps_over_heuristic[config] = gaps

        print(f"{config}: yardstick {row['yardstick']}")
        for name, value in row.items():
            if name != "yardstick":
                print(f"  {name}: {interval_text(value)}")

    new_config_averages = {
        "net_vs_yardstick": average_over_configs(
            yardstick_scores, random.Random(f"{DEAL_SEED}|average|yardstick")),
        "net_minus_heuristic_vs_greedy": average_over_configs(
            gaps_over_heuristic, random.Random(f"{DEAL_SEED}|average|net minus heuristic")),
    }
    print("average over the five new configs")
    for name, value in new_config_averages.items():
        print(f"  {name}: {interval_text(value)}")

    commit, uncommitted_changes = git_state()
    record = {
        "net_run": NET_RUN,
        "net_checkpoint": NET_CHECKPOINT,
        "deals_per_config": NUM_DEALS,
        "deal_seed": DEAL_SEED,
        "configs": table,
        "new_config_averages": new_config_averages,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
