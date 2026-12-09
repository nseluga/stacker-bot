"""
Hand control on dev deals (stage plan `specialist_analysis`, add-on `m45-addon-hand-control`).

Control asks how much better play earns with one hand. A hand is seat 0's 13 cards in a dev deal.
The other 39 cards are re-dealt at random K times. Each re-deal is played twice with the same
agent rng: once with the dev net in seat 0 and once with the heuristic in seat 0, both against the
same 3 opponents. The two games differ only in who plays the hand, so their points difference is
the better player's gain on that re-deal. Its mean over the K re-deals is the hand's control:
  control(hand) = mean over re-deals of (net points - heuristic points).
The heuristic is the fixed floor; the top end is the dev net named in the summary json.
The net-seat game also records each seat's opening Q (the net's best Q at that seat's first
decision), which gives the hand's blind strength, as stackerbot.org shows it, and the opponents'
strength by relative seat, for the card-interaction measures.
Dev deals only: there is no confirm path, so sealed deals are never loaded.
Run from the repo root, e.g. the 20-hand timing probe:
    PYTHONPATH=src:scripts .venv/bin/python scripts/build_hand_control.py --hands 20
Output: runs/specialist_analysis/hand_control_rows.jsonl (one row per re-deal, gitignored), and
results/specialist_analysis/hand_control/hand_control.csv (one row per hand) plus hand_control.json
(arguments, card-interaction measures, git commit, seconds).
--plot redraws the figures from those two files with no games: hand_control_vs_strength.png and
card_interaction.png, plus hand_control_vs_strength.json (correlations and the real-spread share).
--predictor fits control on strength plus card facts from the csv, with no games, and writes
control_predictor.json (cross-validated gain over strength alone, ship verdict, site weights).
--deal-predictor fits control on one deal from the hand and the opponents' opening Q, from the saved
rows with no games, and writes deal_control_predictor.json (nested models, gains, ship verdicts,
chosen model, site weights; pre-registered in the decision log, 2026-12-09).
--site writes control_site.json for web/: the chosen deal model's terms, weights and input
definitions, and a 1,001-point ruler of its predictions over the dev deals (score = percentile).
"""

import argparse
import csv
import functools
import json
import math
import multiprocessing
import random
import statistics
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

# Agg draws to files only; the runs have no screen.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from build_seed_agreement import DEV_NET_RUN, load_net
from evaluate_agents import git_state, select_deals

from stacker.cards import CONFIGS, RANK_NAMES, Card, deal_from_order
from stacker.dmc import checkpoint_agent
from stacker.decision_table import net_q_values
from stacker.game import HandState, play_out
from stacker.heuristic import heuristic_agent
from stacker.patterns import BOMB_MIN_SIZE
from stacker.evaluate import BOOTSTRAP_RESAMPLES
from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT, draw_deals

# The stage's dev deal seed (stage plan specialist_analysis), and the re-deals per hand Nate chose.
DEV_DEAL_SEED = 22
DEFAULT_REDEALS = 100
# Seeds the bootstrap's resampling, so a rerun gives the same CI.
BOOTSTRAP_SEED = 0
# One process per laptop performance core; each holds its own copy of the net.
DEFAULT_PROCESSES = 4
# One torch thread per process, so 4 processes do not fight over the same cores.
TORCH_THREADS = 1
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "specialist_analysis" / "hand_control"
ROWS_PATH = REPO_ROOT / "runs" / "specialist_analysis" / "hand_control_rows.jsonl"
TABLE_COLUMNS = ["hand", "redeals", "control", "control_low", "control_high", "strength_q",
                 "strength_percentile", "exposure", "top_mean", "floor_mean"]
# Every net here is a 4p1d specialist.
FOUR_PLAYERS = 4
# The hand under test: seat 0 holds the first 13 cards of the deck order.
HAND_SEAT = 0
HAND_SIZE = 13
# Opponents by relative seat. Play moves to seat + 1, so left acts right after the hand.
RELATIVE_SEATS = {1: "left", 2: "across", 3: "right"}
# A 95% normal interval spans 1.96 standard errors each side of the mean.
Z_95 = 1.96
# The seat fit's predictors, in column order after the intercept: the hand's own opening Q, then
# each opponent's by relative seat.
SEAT_FIT_TERMS = ["hand", "left", "across", "right"]
# Percentiles run 0-100, as the site's hand strength does.
PERCENT = 100
# Figure size in inches and the look of the per-hand scatter: many hands, so faint marks.
FIGURE_SIZE = (8, 5)
INTERACTION_FIGURE_SIZE = (11, 4.5)
DOT_SIZE = 8
DOT_ALPHA = 0.5
CI_BAR_ALPHA = 0.12


def redeal_orders(deck_order, hand_index, redeals):
    """
    The K deck orders that keep seat 0's hand and re-deal everything else.
    deck_order: list of Cards, one dev deal. hand_index: the deal's index; it names the shuffle
    rng, so each hand gets its own re-deals and a rerun gets the same ones.
    redeals: K, how many re-deals.
    Returns K lists of Cards: the same first 13 cards, then the other 39 in a new random order.
    """
    hand = list(deck_order[:HAND_SIZE])
    unseen = list(deck_order[HAND_SIZE:])
    shuffle_rng = random.Random(f"redeal:{hand_index}")

    orders = []
    for _redeal in range(redeals):
        rest = list(unseen)
        shuffle_rng.shuffle(rest)
        orders.append(hand + rest)
    return orders


def play_hand_seat(deck_order, seat_agent, field_agent, rng_name, q_scorer=None):
    """
    Plays one deal with seat_agent in seat 0 and field_agent in seats 1-3.
    deck_order: list of Cards. rng_name: names the agent rng, so two calls with the same name
    give both games the same random draws.
    q_scorer: q_scorer(observation, actions) -> one Q per action, or None. When given, it scores
    every seat's first decision; it only records and never changes a move.
    Returns (points, opening_q): points is seat 0's points (2 / 1 / 0); opening_q maps seat to
    the best Q at that seat's first decision (empty without a scorer).
    """
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, CONFIGS[FOUR_PLAYERS].num_decks, dealt.leader_seat,
                      dealt.opening_card, dealt.aside)
    opening_q = {}

    # Stands in for each seat's agent: on the seat's first decision the scorer records the best Q,
    # after the agent has chosen, so scoring cannot touch the rng the agent uses.
    def recording(agent):
        def seat_agent_with_record(observation, actions, rng):
            action = agent(observation, actions, rng)
            if q_scorer is not None and observation.seat not in opening_q:
                opening_q[observation.seat] = max(q_scorer(observation, actions))
            return action
        return seat_agent_with_record

    agents = [recording(seat_agent)]
    for _seat in range(1, FOUR_PLAYERS):
        agents.append(recording(field_agent))
    _trace, points = play_out(state, agents, random.Random(rng_name))
    return points[HAND_SEAT], opening_q


def hand_redeal_rows(deck_order, hand_index, redeals, top_agent, floor_agent, field_agent, q_scorer):
    """
    One row per re-deal of one hand: both players' points on it and the opening Qs.
    deck_order: list of Cards, one dev deal; seat 0's 13 cards are the hand.
    hand_index: the deal's index; names the re-deal shuffle and the agent rngs.
    redeals: K. top_agent: the better player (the dev net). floor_agent: the heuristic.
    field_agent: seats 1-3 in both games. q_scorer: as play_hand_seat; used in the top game only,
    so opening Qs come from one consistent game per re-deal.
    Returns K dicts: hand, redeal, top_points, floor_points, difference (top - floor),
    hand_q (the hand's opening best Q), and left_q / across_q / right_q.
    """
    rows = []
    orders = redeal_orders(deck_order, hand_index, redeals)
    for redeal in range(redeals):
        # The same rng name in both games: they differ only in who plays seat 0.
        rng_name = f"{hand_index}:{redeal}"
        top_points, opening_q = play_hand_seat(orders[redeal], top_agent, field_agent, rng_name, q_scorer)
        floor_points, _unused = play_hand_seat(orders[redeal], floor_agent, field_agent, rng_name)

        row = {
            "hand": hand_index,
            "redeal": redeal,
            "top_points": top_points,
            "floor_points": floor_points,
            "difference": top_points - floor_points,
            "hand_q": opening_q.get(HAND_SEAT),
        }
        for seat, name in RELATIVE_SEATS.items():
            row[f"{name}_q"] = opening_q.get(seat)
        rows.append(row)
    return rows


def percentile_below(value, sorted_values):
    """
    The site's percentile (web/server/strength.js percentile): the share of sorted_values strictly
    below value, times 100, rounded. sorted_values: the ruler, ascending.
    """
    below = 0
    for other in sorted_values:
        if other < value:
            below += 1
    return round(PERCENT * below / len(sorted_values))


# Card facts for the control predictor (piece 6a), counted from the 13 cards alone so the site can
# compute them too. A quad is a bomb in a 1-deck game; the lowest card (3♠) always leads first in
# 4p1d, since all 52 cards are dealt.
ONE_DECK = 1
QUAD_SIZE = BOMB_MIN_SIZE[ONE_DECK]
PAIR_SIZE = 2
TRIPLE_SIZE = 3
TWO_RANK = RANK_NAMES.index("2")
ACE_RANK = RANK_NAMES.index("A")
LOWEST_CARD = Card(rank=0, suit=0)
# No singletons count: singletons + 2 * pairs + 3 * triples + 4 * bombs = 13 for every hand, so with an
# intercept it adds no information and makes the fit's weights non-unique.
FEATURE_NAMES = ["bombs", "twos", "aces", "pairs", "triples", "longest_run", "leads_first"]


def hand_features(hand):
    """
    Cheap card facts about one hand, for predicting its control without playing it.
    hand: list of Cards (13 in 4p1d).
    Returns a dict keyed by FEATURE_NAMES:
      bombs, pairs, triples: ranks held exactly 4, 2 and 3 times, so a quad counts once as a bomb
        and never as pairs;
      twos, aces: cards of rank 2 and of rank A;
      longest_run: most consecutive ranks held at least once (no wrap from 2 to 3);
      leads_first: 1 if the hand holds the lowest card, so it opens the first round, else 0.
    """
    # How many cards the hand holds of each rank, 3 to 2.
    count_by_rank = []
    for _rank in RANK_NAMES:
        count_by_rank.append(0)
    for card in hand:
        count_by_rank[card.rank] += 1

    # Each rank goes in one bucket by how many copies the hand holds.
    features = {"bombs": 0, "pairs": 0, "triples": 0}
    for count in count_by_rank:
        if count == QUAD_SIZE:
            features["bombs"] += 1
        elif count == TRIPLE_SIZE:
            features["triples"] += 1
        elif count == PAIR_SIZE:
            features["pairs"] += 1
    features["twos"] = count_by_rank[TWO_RANK]
    features["aces"] = count_by_rank[ACE_RANK]

    # Longest stretch of held ranks, walking 3 up to 2; a missing rank restarts the count.
    longest_run = 0
    current_run = 0
    for count in count_by_rank:
        if count > 0:
            current_run += 1
        else:
            current_run = 0
        longest_run = max(longest_run, current_run)
    features["longest_run"] = longest_run

    if LOWEST_CARD in hand:
        features["leads_first"] = 1
    else:
        features["leads_first"] = 0
    return features


# The control predictor (piece 6b): control fit on blind strength plus the card facts, by least
# squares, scored by 5-fold cross-validation so each hand is scored by a fit that never saw it.
CV_FOLDS = 5
STRENGTH_ONLY_TERMS = ["intercept", "strength_q"]
PREDICTOR_TERMS = STRENGTH_ONLY_TERMS + FEATURE_NAMES


def out_of_fold_predictions(predictors, outcome, fold_of_row):
    """
    Least-squares predictions where each row comes from a fit on the other folds only.
    predictors [N, P]: N hands, P predictor columns (an intercept column of 1s included).
    outcome [N]: the value to predict, one per hand.
    fold_of_row [N]: each hand's fold, 0 to CV_FOLDS - 1.
    Returns [N] predictions. Scoring these, not the in-sample fit, keeps extra predictors from
    looking useful just because they can bend to the noise of the hands they were fit on.
    """
    predictions = np.zeros(len(outcome))
    for fold in range(CV_FOLDS):
        held_out = fold_of_row == fold
        kept = np.logical_not(held_out)
        weights = np.linalg.lstsq(predictors[kept], outcome[kept], rcond=None)[0]
        predictions[held_out] = predictors[held_out] @ weights
    return predictions


def r_squared(outcome, predictions):
    """Share of the outcome's spread the predictions explain: 1 - squared error / spread about the mean."""
    error = np.sum((outcome - predictions) ** 2)
    spread = np.sum((outcome - np.mean(outcome)) ** 2)
    return 1 - error / spread


def fit_control_predictor(strengths, features, controls, rng):
    """
    Does adding card facts to blind strength predict control better, on hands the fit never saw?
    strengths [N]: each hand's opening Q (strength_q). features [N, len(FEATURE_NAMES)]: hand_features
    in FEATURE_NAMES order. controls [N]: each hand's control. rng: a numpy Generator, for the folds
    and the bootstrap.
    Fits two least-squares models: strength alone, and strength plus the features. Each gets a
    cross-validated R², and the gain is full minus strength-only. CIs come from resampling hands and
    rescoring their held-out predictions, so the folds are fit once. The predictor ships only if the
    gain's CI is above 0. The weights for the site come from one fit of the full model on every hand.
    Returns a dict: r2_strength_only, r2_full, gain (each value, low, high), ships, weights by term.
    """
    strengths = np.asarray(strengths, dtype=float)
    controls = np.asarray(controls, dtype=float)
    hand_count = len(controls)

    # Columns: a 1 for the intercept, then strength, then (full model only) the features.
    strength_only = np.column_stack([np.ones(hand_count), strengths])
    full = np.column_stack([strength_only, np.asarray(features, dtype=float)])

    # Deal hands into folds of near-equal size at random: a shuffled 0..N-1, taken mod CV_FOLDS.
    fold_of_row = rng.permutation(hand_count) % CV_FOLDS
    strength_predictions = out_of_fold_predictions(strength_only, controls, fold_of_row)
    full_predictions = out_of_fold_predictions(full, controls, fold_of_row)

    # Both models are scored on the same resampled hands, so the gain's CI is paired.
    strength_draws = []
    full_draws = []
    gain_draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picked = rng.integers(0, hand_count, size=hand_count)
        strength_r2 = r_squared(controls[picked], strength_predictions[picked])
        full_r2 = r_squared(controls[picked], full_predictions[picked])
        strength_draws.append(strength_r2)
        full_draws.append(full_r2)
        gain_draws.append(full_r2 - strength_r2)

    summary = {}
    point_values = {"r2_strength_only": r_squared(controls, strength_predictions),
                    "r2_full": r_squared(controls, full_predictions)}
    point_values["gain"] = point_values["r2_full"] - point_values["r2_strength_only"]
    draws_by_name = {"r2_strength_only": strength_draws, "r2_full": full_draws, "gain": gain_draws}
    for name in draws_by_name:
        low = float(np.percentile(draws_by_name[name], CI_LOW_PERCENT))
        high = float(np.percentile(draws_by_name[name], CI_HIGH_PERCENT))
        summary[name] = (float(point_values[name]), low, high)
    summary["ships"] = summary["gain"][1] > 0

    # The site's weights: the full model fit once on every hand.
    all_hand_weights = np.linalg.lstsq(full, controls, rcond=None)[0]
    summary["weights"] = {}
    for term, weight in zip(PREDICTOR_TERMS, all_hand_weights):
        summary["weights"][term] = float(weight)
    return summary


# Deal control predictor: control on one deal from the hand and the three opponents' hands.
# Opponent columns: each opponent's opening Q on the deal, in RELATIVE_SEATS order.
OPPONENT_Q_TERMS = ["left_q", "across_q", "right_q"]
# Hand strength times the opponents' summed opening Q: does a strong hand keep its edge at a tough table?
INTERACTION_TERM = "strength_x_opponents"
# The three nested models, smallest first; each adds terms to the one before.
DEAL_MODELS = ["hand", "opponents", "interaction"]
DEAL_MODEL_TERMS = {
    "hand": PREDICTOR_TERMS,
    "opponents": PREDICTOR_TERMS + OPPONENT_Q_TERMS,
    "interaction": PREDICTOR_TERMS + OPPONENT_Q_TERMS + [INTERACTION_TERM],
}
# Where strength_q sits in the hand columns (after the intercept).
STRENGTH_COLUMN = PREDICTOR_TERMS.index("strength_q")


def folds_by_hand(hand_of_row, rng):
    """
    Each row's CV fold, with every row of a hand in the same fold.
    hand_of_row [N]: each deal row's hand, 0 to H - 1. rng: a numpy Generator.
    Returns [N] folds, 0 to CV_FOLDS - 1. A hand's re-deals share its cards, so splitting them
    across folds would let the fit see the test hand's cards in training.
    """
    hand_count = int(np.max(hand_of_row)) + 1
    fold_of_hand = rng.permutation(hand_count) % CV_FOLDS
    return fold_of_hand[hand_of_row]


def clustered_r_squared(times_picked, row_counts, outcome_sums, outcome_squares, error_sums):
    """
    R² over resampled hands, from per-hand sums, so no rows are copied per draw.
    times_picked [D, H]: how often each hand is picked in each of D draws.
    row_counts, outcome_sums, outcome_squares, error_sums [H]: per hand, its row count, sum of the
    outcome, sum of the outcome squared, and sum of squared prediction errors.
    Returns [D]. Same as r_squared on the picked hands' rows stacked: the spread about the mean is
    sum of squares minus (sum)² / count.
    """
    rows = times_picked @ row_counts
    sums = times_picked @ outcome_sums
    spread = times_picked @ outcome_squares - sums ** 2 / rows
    return 1 - (times_picked @ error_sums) / spread


def fit_deal_control_predictor(hand_terms, opponent_qs, hand_of_row, differences, rng):
    """
    Predicts control on one deal (net minus heuristic points) from the hand and the opponents' hands.
    hand_terms [N, len(PREDICTOR_TERMS)]: each deal row's hand columns (1, strength_q, card facts),
    the same for every re-deal of a hand. opponent_qs [N, 3]: each opponent's opening Q on the deal,
    OPPONENT_Q_TERMS order. hand_of_row [N]: the row's hand, 0 to H - 1. differences [N]: the deal's
    net minus heuristic points. rng: a numpy Generator, for the folds and the bootstrap.
    Fits the three nested DEAL_MODELS by least squares and scores each by cross-validated R², folds
    and bootstrap draws taken by hand. Pre-registered rule (decision log 2026-12-09): opponents ships
    over hand if its gain's CI is above 0; interaction ships over opponents by the same rule, checked
    only if opponents ships. Returns a dict: r2 and gains by model (value, low, high), ships by
    model, chosen (the largest model that ships), weights by model and term from full-data fits.
    """
    hand_terms = np.asarray(hand_terms, dtype=float)
    opponent_qs = np.asarray(opponent_qs, dtype=float)
    hand_of_row = np.asarray(hand_of_row)
    differences = np.asarray(differences, dtype=float)
    hand_count = int(np.max(hand_of_row)) + 1

    # Each model's columns, nested: hand, then the opponents' Qs, then strength x their sum.
    interaction = hand_terms[:, STRENGTH_COLUMN] * np.sum(opponent_qs, axis=1)
    designs = {"hand": hand_terms}
    designs["opponents"] = np.column_stack([designs["hand"], opponent_qs])
    designs["interaction"] = np.column_stack([designs["opponents"], interaction])

    # Held-out errors per model, summed per hand so the bootstrap can resample hands cheaply.
    fold_of_row = folds_by_hand(hand_of_row, rng)
    row_counts = np.bincount(hand_of_row, minlength=hand_count)
    outcome_sums = np.bincount(hand_of_row, weights=differences, minlength=hand_count)
    outcome_squares = np.bincount(hand_of_row, weights=differences ** 2, minlength=hand_count)
    error_sums = {}
    for model in DEAL_MODELS:
        predictions = out_of_fold_predictions(designs[model], differences, fold_of_row)
        error_sums[model] = np.bincount(hand_of_row, weights=(differences - predictions) ** 2,
                                        minlength=hand_count)

    # The data (every hand once) and the draws, scored on the same hands for every model: paired.
    data_weights = np.ones((1, hand_count))
    times_picked = draw_deals(hand_count, rng)
    point_r2 = {}
    draw_r2 = {}
    for model in DEAL_MODELS:
        point_r2[model] = clustered_r_squared(data_weights, row_counts, outcome_sums, outcome_squares,
                                              error_sums[model])[0]
        draw_r2[model] = clustered_r_squared(times_picked, row_counts, outcome_sums, outcome_squares,
                                             error_sums[model])

    summary = {"r2": {}, "gains": {}, "ships": {"hand": True}, "chosen": "hand", "weights": {}}
    for model in DEAL_MODELS:
        summary["r2"][model] = (float(point_r2[model]), float(np.percentile(draw_r2[model], CI_LOW_PERCENT)),
                                float(np.percentile(draw_r2[model], CI_HIGH_PERCENT)))

    # Nested ship rule: each bigger model is judged against the one before, and only if that one shipped.
    for model_index in range(1, len(DEAL_MODELS)):
        model = DEAL_MODELS[model_index]
        smaller = DEAL_MODELS[model_index - 1]
        gain_draws = draw_r2[model] - draw_r2[smaller]
        gain_low = float(np.percentile(gain_draws, CI_LOW_PERCENT))
        summary["gains"][model] = (float(point_r2[model] - point_r2[smaller]), gain_low,
                                   float(np.percentile(gain_draws, CI_HIGH_PERCENT)))
        if summary["ships"][smaller] and gain_low > 0:
            summary["ships"][model] = True
            summary["chosen"] = model
        else:
            summary["ships"][model] = False

    # Site weights: each model fit once on every deal.
    for model in DEAL_MODELS:
        model_weights = np.linalg.lstsq(designs[model], differences, rcond=None)[0]
        summary["weights"][model] = {}
        for term, weight in zip(DEAL_MODEL_TERMS[model], model_weights):
            summary["weights"][model][term] = float(weight)
    return summary


def control_table(rows):
    """
    One summary per hand from the re-deal rows of many hands.
    rows: dicts as hand_redeal_rows returns them, any number of hands, in any order.
    Returns one dict per hand, sorted by hand index:
      control: mean of (top - floor) over the hand's re-deals; control_low / control_high: its 95%
        interval, mean -/+ 1.96 sd / sqrt(K), sd taken over the paired differences;
      strength_q: mean opening best Q (the site's blind strength, before the ruler);
      strength_percentile: strength_q placed among all hands in rows, as the site places it;
      exposure: sd of the top player's points across re-deals, how much the other hands swing it;
      top_mean, floor_mean, redeals.
    """
    # Gather each hand's re-deals; rows of different hands may arrive interleaved.
    rows_by_hand = {}
    for row in rows:
        if row["hand"] not in rows_by_hand:
            rows_by_hand[row["hand"]] = []
        rows_by_hand[row["hand"]].append(row)

    table = []
    for hand_index in sorted(rows_by_hand):
        differences = []
        top_points = []
        floor_points = []
        hand_qs = []
        for row in rows_by_hand[hand_index]:
            differences.append(row["difference"])
            top_points.append(row["top_points"])
            floor_points.append(row["floor_points"])
            hand_qs.append(row["hand_q"])

        redeals = len(differences)
        control = statistics.mean(differences)
        # Paired: the interval comes from the spread of the differences, not of each player's points.
        half_width = Z_95 * statistics.stdev(differences) / math.sqrt(redeals)
        table.append({
            "hand": hand_index,
            "redeals": redeals,
            "control": control,
            "control_low": control - half_width,
            "control_high": control + half_width,
            "strength_q": statistics.mean(hand_qs),
            "exposure": statistics.stdev(top_points),
            "top_mean": statistics.mean(top_points),
            "floor_mean": statistics.mean(floor_points),
        })

    # The ruler is every hand's strength in this run, so the percentile needs all hands first.
    ruler = []
    for entry in table:
        ruler.append(entry["strength_q"])
    ruler.sort()
    for entry in table:
        entry["strength_percentile"] = percentile_below(entry["strength_q"], ruler)
    return table


def rows_with_every_q(rows):
    """The rows where every seat's opening Q was recorded; a seat that never acted has none."""
    complete = []
    for row in rows:
        has_every_q = row["hand_q"] is not None
        for name in RELATIVE_SEATS.values():
            if row[f"{name}_q"] is None:
                has_every_q = False
        if has_every_q:
            complete.append(row)
    return complete


def per_hand_fit_sums(rows, predictors_of_row, outcome_of_row):
    """
    Each hand's least-squares sums, so a bootstrap over hands only re-weights them.
    rows: re-deal rows. predictors_of_row: row -> list of P numbers (the intercept's 1 included).
    outcome_of_row: row -> the number being fitted.
    Returns (xtx [H, P, P], xty [H, P]): per hand, X^T X and X^T y over its rows, hands sorted by index.
    Least squares solves (sum of X^T X) beta = (sum of X^T y), so any re-weighting of whole hands is
    a weighted sum of these, with no refit over the raw rows.
    """
    rows_by_hand = {}
    for row in rows:
        if row["hand"] not in rows_by_hand:
            rows_by_hand[row["hand"]] = []
        rows_by_hand[row["hand"]].append(row)

    xtx = []
    xty = []
    for hand_index in sorted(rows_by_hand):
        predictors = []
        outcomes = []
        for row in rows_by_hand[hand_index]:
            predictors.append(predictors_of_row(row))
            outcomes.append(outcome_of_row(row))
        design = np.array(predictors, dtype=float)  # [rows of this hand, P]
        xtx.append(design.T @ design)
        xty.append(design.T @ np.array(outcomes, dtype=float))
    return np.array(xtx), np.array(xty)


def fit_with_bootstrap_ci(xtx, xty, rng):
    """
    Least-squares coefficients with 95% CIs from resampling whole hands.
    xtx [H, P, P], xty [H, P]: as per_hand_fit_sums returns them.
    rng: a numpy Generator, so a seed replays the CI.
    Returns P tuples (value, low, high), one per predictor column.
    Hands, not rows, are resampled: the re-deals of one hand share its cards, so they are not
    independent draws.
    """
    estimate = np.linalg.solve(xtx.sum(axis=0), xty.sum(axis=0))

    # times_picked [resamples, H]: how often each hand is drawn. Each draw's sums are weighted sums.
    times_picked = draw_deals(len(xtx), rng)
    resampled_xtx = np.einsum("rh,hij->rij", times_picked, xtx)
    resampled_xty = np.einsum("rh,hi->ri", times_picked, xty)
    resampled = np.linalg.solve(resampled_xtx, resampled_xty[:, :, None])[:, :, 0]  # [resamples, P]
    lows = np.percentile(resampled, CI_LOW_PERCENT, axis=0)
    highs = np.percentile(resampled, CI_HIGH_PERCENT, axis=0)

    coefficients = []
    for column in range(len(estimate)):
        coefficients.append((float(estimate[column]), float(lows[column]), float(highs[column])))
    return coefficients


def own_cards_share(hand_means, within_variances, redeals, times_picked):
    """
    The share of points variance that comes from the hand's own cards, for each weighting of hands.
    hand_means [H]: each hand's mean points. within_variances [H]: each hand's sample variance across
    its re-deals (the other players' cards; play is deterministic given the deal and rng).
    redeals: K, re-deals per hand. times_picked [D, H]: weights per draw; a row of ones is the data.
    Returns [D] shares.
    How (one-way random effects): the spread of hand means holds the own-cards variance plus the
    leftover noise of a K-re-deal mean, within / K; that noise is taken off. The share is
    own / (own + within). It can dip below 0 when own-card differences are smaller than the noise.
    """
    hand_count = times_picked.sum(axis=1)  # [D], always H
    weighted_mean = times_picked @ hand_means / hand_count
    mean_spread = (times_picked @ (hand_means ** 2) - hand_count * weighted_mean ** 2) / (hand_count - 1)
    within = times_picked @ within_variances / hand_count
    own = mean_spread - within / redeals
    return own / (own + within)


def card_interaction(rows, rng):
    """
    How the hand's points depend on its own cards and on each opponent's cards.
    rows: re-deal rows of many hands, each with the same K. rng: a numpy Generator for the CIs.
    Returns a dict:
      own_cards_share: (value, low, high), the share of the net's points variance from its own cards;
      seat_fit: {term: (value, low, high)}, net points fitted on the hand's and each opponent's
        opening Q (intercept, hand, left, across, right): a negative opponent coefficient means a
        stronger opponent in that seat costs the hand points;
      control_fit: {term: (value, low, high)}, the paired difference fitted on the opponents' summed
        opening Q (intercept, opponents): whether better play matters more against strong tables;
      rows_used, rows_skipped (rows with a seat that never acted).
    Every CI resamples whole hands, 95%.
    """
    complete = rows_with_every_q(rows)

    # Variance split, on the net's points per hand.
    points_by_hand = {}
    for row in complete:
        if row["hand"] not in points_by_hand:
            points_by_hand[row["hand"]] = []
        points_by_hand[row["hand"]].append(row["top_points"])
    hand_means = []
    within_variances = []
    redeal_counts = []
    for hand_index in sorted(points_by_hand):
        hand_means.append(statistics.mean(points_by_hand[hand_index]))
        within_variances.append(statistics.variance(points_by_hand[hand_index]))
        redeal_counts.append(len(points_by_hand[hand_index]))
    hand_means = np.array(hand_means, dtype=float)
    within_variances = np.array(within_variances, dtype=float)
    # Skipped rows can leave a hand a re-deal short; the typical K is close enough for the noise term.
    redeals = statistics.mean(redeal_counts)
    data_weights = np.ones((1, len(hand_means)))
    share = own_cards_share(hand_means, within_variances, redeals, data_weights)[0]
    draw_shares = own_cards_share(hand_means, within_variances, redeals, draw_deals(len(hand_means), rng))

    # Seat fit: the net's points on the hand's own opening Q and each opponent's.
    def seat_predictors(row):
        predictors = [1.0, row["hand_q"]]
        for name in RELATIVE_SEATS.values():
            predictors.append(row[f"{name}_q"])
        return predictors

    def top_points_of(row):
        return row["top_points"]

    seat_coefficients = fit_with_bootstrap_ci(*per_hand_fit_sums(complete, seat_predictors, top_points_of), rng)
    seat_fit = {"intercept": seat_coefficients[0]}
    for term_index in range(len(SEAT_FIT_TERMS)):
        seat_fit[SEAT_FIT_TERMS[term_index]] = seat_coefficients[term_index + 1]

    # Control fit: the paired difference on the three opponents' summed opening Q.
    def opponent_predictors(row):
        opponents_q = 0.0
        for name in RELATIVE_SEATS.values():
            opponents_q += row[f"{name}_q"]
        return [1.0, opponents_q]

    def difference_of(row):
        return row["difference"]

    control_coefficients = fit_with_bootstrap_ci(
        *per_hand_fit_sums(complete, opponent_predictors, difference_of), rng)

    return {
        "own_cards_share": (float(share), float(np.percentile(draw_shares, CI_LOW_PERCENT)),
                            float(np.percentile(draw_shares, CI_HIGH_PERCENT))),
        "seat_fit": seat_fit,
        "control_fit": {"intercept": control_coefficients[0], "opponents": control_coefficients[1]},
        "rows_used": len(complete),
        "rows_skipped": len(rows) - len(complete),
    }


def average_ranks(values):
    """
    Ranks 1..n of values [n], ties sharing the average of the ranks they span (Spearman's rule).
    Returns [n] float ranks. np.unique sorts the distinct values and counts each, so a value's
    ranks run from (count of smaller values + 1) to (that + its own count).
    """
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    last_rank = np.cumsum(counts)
    first_rank = last_rank - counts + 1
    return ((first_rank + last_rank) / 2)[inverse]


def correlation_with_bootstrap_ci(xs, ys, rng):
    """
    Pearson and Spearman correlation of xs and ys [n] (one value per hand), each with a 95% CI from
    resampling hands. rng: a numpy Generator. Returns {"pearson": (value, low, high), "spearman": ...}.
    Spearman is Pearson on the ranks, so it measures any steady rise, not only a straight line.
    A resample re-ranks its own draw, so repeated hands tie.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    pearson = float(np.corrcoef(xs, ys)[0, 1])
    spearman = float(np.corrcoef(average_ranks(xs), average_ranks(ys))[0, 1])

    pearson_draws = []
    spearman_draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        picked = rng.integers(0, len(xs), size=len(xs))
        pearson_draws.append(np.corrcoef(xs[picked], ys[picked])[0, 1])
        spearman_draws.append(np.corrcoef(average_ranks(xs[picked]), average_ranks(ys[picked]))[0, 1])

    return {
        "pearson": (pearson, float(np.percentile(pearson_draws, CI_LOW_PERCENT)),
                    float(np.percentile(pearson_draws, CI_HIGH_PERCENT))),
        "spearman": (spearman, float(np.percentile(spearman_draws, CI_LOW_PERCENT)),
                     float(np.percentile(spearman_draws, CI_HIGH_PERCENT))),
    }


def real_spread_share(table):
    """
    The share of the spread in control across hands that is real, not re-deal noise.
    table: control_table entries. Each hand's control is a K-re-deal mean, so even hands with the
    same true control differ by noise of size se (the standard error, read back from the CI half
    width / 1.96). The noise adds mean(se^2) to the variance across hands; taking it off leaves the
    true spread. Returns (variance across hands - mean se^2) / variance across hands: 1 means every
    difference is real, 0 means the differences are all noise.
    """
    controls = []
    squared_errors = []
    for entry in table:
        controls.append(entry["control"])
        standard_error = (entry["control_high"] - entry["control_low"]) / (2 * Z_95)
        squared_errors.append(standard_error ** 2)
    spread = statistics.variance(controls)
    return (spread - statistics.mean(squared_errors)) / spread


def read_control_table(csv_path):
    """The per-hand table back from its CSV, numbers as numbers."""
    table = []
    with open(csv_path) as csv_file:
        for row in csv.DictReader(csv_file):
            entry = {}
            for column in TABLE_COLUMNS:
                entry[column] = float(row[column])
            entry["hand"] = int(row["hand"])
            entry["redeals"] = int(row["redeals"])
            table.append(entry)
    return table


def write_control_vs_strength(table, summary, vs_strength, results_dir=RESULTS_DIR):
    """
    Scatter of each hand's control (with its 95% CI as a faint bar) against its strength percentile.
    table: control_table entries; summary: the run json; vs_strength: correlations and real share.
    Returns the png path.
    """
    percentiles = []
    controls = []
    lows = []
    highs = []
    for entry in table:
        percentiles.append(entry["strength_percentile"])
        controls.append(entry["control"])
        lows.append(entry["control"] - entry["control_low"])
        highs.append(entry["control_high"] - entry["control"])

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.errorbar(percentiles, controls, yerr=[lows, highs], fmt="none", ecolor="tab:blue", alpha=CI_BAR_ALPHA)
    axis.scatter(percentiles, controls, s=DOT_SIZE, color="tab:blue", alpha=DOT_ALPHA)
    axis.axhline(0, color="gray", linewidth=1)
    pearson = vs_strength["pearson"]
    spearman = vs_strength["spearman"]
    axis.set_title(f"Control vs hand strength, {summary['hands']} dev hands, K={summary['redeals']}\n"
                   f"Pearson {pearson[0]:+.2f} [{pearson[1]:+.2f}, {pearson[2]:+.2f}], "
                   f"Spearman {spearman[0]:+.2f} [{spearman[1]:+.2f}, {spearman[2]:+.2f}], "
                   f"real spread {vs_strength['real_spread_share']:.0%}", fontsize=10)
    axis.set_xlabel("Hand strength percentile (opening Q, as on stackerbot.org)")
    axis.set_ylabel("Control: net points - heuristic points")
    figure.tight_layout()
    png_path = results_dir / "hand_control_vs_strength.png"
    figure.savefig(png_path)
    plt.close(figure)
    return png_path


def write_card_interaction(summary, results_dir=RESULTS_DIR):
    """
    Two panels from the run json's card_interaction: left, the net's points variance split into own
    cards and others' cards; right, the seat-fit and control-fit coefficients with 95% CIs.
    Returns the png path.
    """
    interaction = summary["card_interaction"]
    figure, (split_axis, fit_axis) = plt.subplots(1, 2, figsize=INTERACTION_FIGURE_SIZE,
                                                  gridspec_kw={"width_ratios": [1, 3]})

    # Variance split: one stacked bar, own cards below, the rest is others' cards.
    own, own_low, own_high = interaction["own_cards_share"]
    split_axis.bar([0], [own], color="tab:blue", label="own cards")
    split_axis.bar([0], [1 - own], bottom=[own], color="tab:gray", label="others' cards")
    split_axis.errorbar([0], [own], yerr=[[own - own_low], [own_high - own]], color="black", capsize=4)
    split_axis.set_xticks([])
    split_axis.set_ylim(0, 1)
    split_axis.set_ylabel("Share of net points variance")
    split_axis.set_title("Whose cards decide the points")
    split_axis.legend(fontsize=8)

    # Coefficients: the seat fit on net points, then the control fit on the opponents' summed Q.
    labels = []
    values = []
    lows = []
    highs = []
    for term in SEAT_FIT_TERMS:
        value, low, high = interaction["seat_fit"][term]
        labels.append(f"points ~ {term} Q")
        values.append(value)
        lows.append(value - low)
        highs.append(high - value)
    value, low, high = interaction["control_fit"]["opponents"]
    labels.append("control ~ opponents' Q")
    values.append(value)
    lows.append(value - low)
    highs.append(high - value)
    positions = list(range(len(labels)))
    fit_axis.bar(positions, values, yerr=[lows, highs], capsize=4, color="tab:orange")
    fit_axis.axhline(0, color="gray", linewidth=1)
    fit_axis.set_xticks(positions)
    fit_axis.set_xticklabels(labels, fontsize=8)
    fit_axis.set_ylabel("Points per 1.0 of opening Q")
    fit_axis.set_title("How each seat's cards move the hand's points")

    figure.tight_layout()
    png_path = results_dir / "card_interaction.png"
    figure.savefig(png_path)
    plt.close(figure)
    return png_path


def write_figures(results_dir=RESULTS_DIR):
    """
    Reads the per-hand csv and run json, computes control's link to strength, writes both figures
    and hand_control_vs_strength.json. Returns the vs-strength dict.
    """
    table = read_control_table(results_dir / "hand_control.csv")
    summary = json.loads((results_dir / "hand_control.json").read_text())
    strengths = []
    controls = []
    for entry in table:
        strengths.append(entry["strength_q"])
        controls.append(entry["control"])
    vs_strength = correlation_with_bootstrap_ci(strengths, controls, np.random.default_rng(BOOTSTRAP_SEED))
    vs_strength["real_spread_share"] = real_spread_share(table)
    vs_strength["hands"] = len(table)
    (results_dir / "hand_control_vs_strength.json").write_text(json.dumps(vs_strength, indent=2) + "\n")
    write_control_vs_strength(table, summary, vs_strength, results_dir)
    write_card_interaction(summary, results_dir)
    return vs_strength


def write_control_predictor(results_dir=RESULTS_DIR):
    """
    Fits the control predictor on every hand in the per-hand csv and writes control_predictor.json:
    cross-validated R² for strength alone and for strength plus the card facts, the gain with its CI,
    the ship verdict, the full-data weights, and the real-spread ceiling (the most any predictor could
    explain, since the rest of control's spread is re-deal noise). The table's hand index is the dev
    deal index, so each hand's cards come from the same select_deals call the run used.
    Returns the summary dict.
    """
    table = read_control_table(results_dir / "hand_control.csv")
    deck_orders = select_deals(FOUR_PLAYERS, len(table), DEV_DEAL_SEED, confirm=False)

    strengths = []
    feature_rows = []
    controls = []
    for entry in table:
        hand = deal_from_order(deck_orders[entry["hand"]], FOUR_PLAYERS)[0][HAND_SEAT]
        features = hand_features(hand)
        feature_row = []
        for name in FEATURE_NAMES:
            feature_row.append(features[name])
        strengths.append(entry["strength_q"])
        feature_rows.append(feature_row)
        controls.append(entry["control"])

    summary = fit_control_predictor(strengths, feature_rows, controls, np.random.default_rng(BOOTSTRAP_SEED))
    summary["real_spread_ceiling"] = real_spread_share(table)
    summary["hands"] = len(table)
    summary["cv_folds"] = CV_FOLDS
    summary["bootstrap_resamples"] = BOOTSTRAP_RESAMPLES
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary["git_commit"] = commit
    summary["uncommitted_code"] = uncommitted_code
    (results_dir / "control_predictor.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def deal_predictor_inputs(results_dir=RESULTS_DIR, rows_path=ROWS_PATH):
    """
    The deal predictor's inputs from the saved re-deal rows. A row is one deal: the hand's 13 cards
    (dev deal index = the row's hand) with re-dealt opponents. The hand columns (strength_q from the
    per-hand csv, card facts from the same select_deals call the run used) are built once per hand
    and repeated over its rows. Returns hand_terms [N, len(PREDICTOR_TERMS)], opponent_qs [N, 3],
    hand_of_row [N], differences [N] (lists), plus the hand count and the rows skipped.
    """
    table = read_control_table(results_dir / "hand_control.csv")
    deck_orders = select_deals(FOUR_PLAYERS, len(table), DEV_DEAL_SEED, confirm=False)

    # One row of hand columns per hand, in PREDICTOR_TERMS order, keyed by the dev deal index.
    hand_terms_of_hand = {}
    for entry in table:
        hand = deal_from_order(deck_orders[entry["hand"]], FOUR_PLAYERS)[0][HAND_SEAT]
        features = hand_features(hand)
        hand_row = [1.0, entry["strength_q"]]
        for name in FEATURE_NAMES:
            hand_row.append(features[name])
        hand_terms_of_hand[entry["hand"]] = hand_row

    # Deal rows: the hand's columns, the three opponents' opening Q, and the paired difference.
    rows = []
    with open(rows_path) as rows_file:
        for line in rows_file:
            rows.append(json.loads(line))
    complete = rows_with_every_q(rows)
    hand_terms = []
    opponent_qs = []
    hand_of_row = []
    differences = []
    for row in complete:
        hand_terms.append(hand_terms_of_hand[row["hand"]])
        opponent_row = []
        for term in OPPONENT_Q_TERMS:
            opponent_row.append(row[term])
        opponent_qs.append(opponent_row)
        hand_of_row.append(row["hand"])
        differences.append(row["difference"])
    return hand_terms, opponent_qs, hand_of_row, differences, len(table), len(rows) - len(complete)


def write_deal_control_predictor(results_dir=RESULTS_DIR, rows_path=ROWS_PATH):
    """
    Fits the deal control predictor on every saved re-deal row and writes deal_control_predictor.json:
    cross-validated R² of the nested hand / opponents / interaction models, each gain with its CI,
    the ship verdicts and chosen model, and each model's full-data weights. Returns the summary dict.
    """
    hand_terms, opponent_qs, hand_of_row, differences, hand_count, rows_skipped = deal_predictor_inputs(
        results_dir, rows_path)
    summary = fit_deal_control_predictor(hand_terms, opponent_qs, hand_of_row, differences,
                                         np.random.default_rng(BOOTSTRAP_SEED))
    summary["terms"] = DEAL_MODEL_TERMS
    summary["hands"] = hand_count
    summary["deals"] = len(differences)
    summary["deals_skipped"] = rows_skipped
    summary["cv_folds"] = CV_FOLDS
    summary["bootstrap_resamples"] = BOOTSTRAP_RESAMPLES
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary["git_commit"] = commit
    summary["uncommitted_code"] = uncommitted_code
    (results_dir / "deal_control_predictor.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# The site's control ruler: this many evenly spaced quantiles (every 0.1 percentile, both ends kept)
# of the dev deals' predicted control, so a score is exact to 0.1 without shipping 100,000 values.
RULER_POINTS = 1001
# What the site computes for each input term, for the JS port.
SITE_INPUTS = {
    "intercept": "always 1",
    "strength_q": "the hand's blind strength Q, as web/server/strength.js computes it (before the percentile)",
    "bombs": "ranks held 4 times", "twos": "2s held", "aces": "aces held",
    "pairs": "ranks held exactly 2 times", "triples": "ranks held exactly 3 times",
    "longest_run": "most ranks in a row held at least once, 3 up to 2, no wrap",
    "leads_first": "1 if the hand holds 3♠",
    "left_q": "the net's best Q at the next seat's first decision of this deal",
    "across_q": "the same for the seat two after", "right_q": "the same for the seat three after",
}


def deal_control_ruler(predictions):
    """
    The ruler: RULER_POINTS evenly spaced quantiles of predictions [N], ascending, from the smallest
    to the largest. A score is percentile_below(prediction, ruler), the same rule as hand strength.
    """
    quantile_levels = np.linspace(0, 1, RULER_POINTS)
    ruler = []
    for value in np.quantile(np.asarray(predictions, dtype=float), quantile_levels):
        ruler.append(float(value))
    return ruler


def control_site(deal_summary, predictions):
    """
    The site file's contents: the chosen deal model's terms and weights (paired by name), the input
    definitions, and the ruler of predictions [N] over the dev deals.
    deal_summary: the dict deal_control_predictor.json holds. Returns a dict.
    """
    model = deal_summary["chosen"]
    weights = []
    for term in DEAL_MODEL_TERMS[model]:
        weights.append(deal_summary["weights"][model][term])
    inputs = {}
    for term in DEAL_MODEL_TERMS[model]:
        inputs[term] = SITE_INPUTS[term]
    return {
        "model": model,
        "terms": DEAL_MODEL_TERMS[model],
        "weights": weights,
        "inputs": inputs,
        "ruler": deal_control_ruler(predictions),
        "percentile_rule": "share of ruler values strictly below the prediction, times 100, rounded",
    }


def site_prediction(site, inputs_by_term):
    """Predicted control on one deal from the site file alone: the sum of weight x input, by term name."""
    total = 0.0
    for term, weight in zip(site["terms"], site["weights"]):
        total += weight * inputs_by_term[term]
    return total


def write_control_site(results_dir=RESULTS_DIR, rows_path=ROWS_PATH):
    """
    Writes control_site.json, the file the site ports: the chosen model from
    deal_control_predictor.json and a ruler of its predictions on every saved dev deal (dev data
    only; web/ never reads sealed deals). Returns the site dict.
    """
    deal_summary = json.loads((results_dir / "deal_control_predictor.json").read_text())
    hand_terms, opponent_qs, _, _, _, _ = deal_predictor_inputs(results_dir, rows_path)

    # Predictions with the chosen model's columns, built in its term order.
    model = deal_summary["chosen"]
    design = np.asarray(hand_terms, dtype=float)
    if model != "hand":
        design = np.column_stack([design, np.asarray(opponent_qs, dtype=float)])
    if model == "interaction":
        interaction = design[:, STRENGTH_COLUMN] * np.sum(np.asarray(opponent_qs, dtype=float), axis=1)
        design = np.column_stack([design, interaction])
    weights = []
    for term in DEAL_MODEL_TERMS[model]:
        weights.append(deal_summary["weights"][model][term])
    predictions = design @ np.array(weights)

    site = control_site(deal_summary, predictions)
    site["deals"] = len(predictions)
    site["source_commit"] = deal_summary["git_commit"]
    commit, uncommitted_code = git_state(REPO_ROOT)
    site["git_commit"] = commit
    site["uncommitted_code"] = uncommitted_code
    (results_dir / "control_site.json").write_text(json.dumps(site, indent=2, ensure_ascii=False) + "\n")
    return site


# Each worker process's agents, set once by load_worker so the net loads once per process.
WORKER = {}


def load_worker(deals, redeals):
    """
    Runs once in each worker process: loads the dev net and the dev deals into WORKER.
    deals: how many dev deals (seed DEV_DEAL_SEED); redeals: K.
    """
    torch.set_num_threads(TORCH_THREADS)
    net, history_window = load_net(DEV_NET_RUN)
    WORKER["net_agent"] = functools.partial(checkpoint_agent, net, history_window)
    WORKER["q_scorer"] = functools.partial(net_q_values, net, history_window)
    # confirm=False: dev shuffles from the seed; select_deals refuses a test seed (0-2).
    WORKER["deck_orders"] = select_deals(FOUR_PLAYERS, deals, DEV_DEAL_SEED, confirm=False)
    WORKER["redeals"] = redeals


def hand_rows_in_worker(hand_index):
    """One hand's re-deal rows: the dev net against the heuristic in seat 0, 3 dev nets as the field."""
    net_agent = WORKER["net_agent"]
    return hand_redeal_rows(WORKER["deck_orders"][hand_index], hand_index, WORKER["redeals"],
                            net_agent, heuristic_agent, net_agent, WORKER["q_scorer"])


def play_all_hands(deals, redeals, processes, rows_path):
    """
    Plays every hand's re-deals across worker processes, writing rows to rows_path as hands finish.
    deals: hands (seat 0 of dev deals 0..deals-1). redeals: K. processes: worker count.
    Returns all rows, in the order hands finished. The file is rewritten from scratch, one JSON per line.
    """
    rows = []
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    with rows_path.open("w") as rows_file:
        with multiprocessing.Pool(processes, initializer=load_worker, initargs=(deals, redeals)) as pool:
            for hand_rows in pool.imap_unordered(hand_rows_in_worker, range(deals)):
                for row in hand_rows:
                    rows_file.write(json.dumps(row) + "\n")
                rows.extend(hand_rows)
    return rows


def write_control_table(table, results_dir=RESULTS_DIR):
    """Writes the per-hand table to results_dir/hand_control.csv; returns its path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "hand_control.csv"
    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        for entry in table:
            writer.writerow(entry)
    return csv_path


def main(argv=None):
    """
    Parses the command line, plays N dev hands with K re-deals each, writes the rows, the per-hand
    table and the summary json, and prints the headline numbers. argv: arguments as a list; None
    reads the real command line. Returns the summary dict.
    """
    parser = argparse.ArgumentParser(description="Per-hand control, dev net vs heuristic, dev deals.")
    parser.add_argument("--hands", type=int, help="number of dev hands N (full run: 1000)")
    parser.add_argument("--redeals", type=int, default=DEFAULT_REDEALS, help="re-deals per hand K")
    parser.add_argument("--processes", type=int, default=DEFAULT_PROCESSES, help="worker processes")
    parser.add_argument("--plot", action="store_true", help="redraw the figures from the csv and json, no games")
    parser.add_argument("--predictor", action="store_true", help="fit the control predictor from the csv, no games")
    parser.add_argument("--deal-predictor", action="store_true",
                        help="fit the deal control predictor from the saved rows, no games")
    parser.add_argument("--site", action="store_true",
                        help="write control_site.json (chosen deal model + ruler) for web/, no games")
    args = parser.parse_args(argv)

    if args.predictor:
        predictor = write_control_predictor()
        print(f"control predictor: {predictor}")
        return predictor

    if args.site:
        site = write_control_site()
        print(f"control site: model {site['model']}, {len(site['ruler'])} ruler points, "
              f"ruler min {site['ruler'][0]:.3f} median {site['ruler'][RULER_POINTS // 2]:.3f} "
              f"max {site['ruler'][-1]:.3f}")
        return site

    if args.deal_predictor:
        deal_predictor = write_deal_control_predictor()
        print(f"deal control predictor: {deal_predictor}")
        return deal_predictor

    if args.plot:
        vs_strength = write_figures()
        print(f"vs strength: {vs_strength}")
        return vs_strength
    if args.hands is None:
        parser.error("--hands is required unless --plot")

    start = time.perf_counter()
    rows = play_all_hands(args.hands, args.redeals, args.processes, ROWS_PATH)
    play_seconds = time.perf_counter() - start

    table = control_table(rows)
    write_control_table(table)
    interaction = card_interaction(rows, np.random.default_rng(BOOTSTRAP_SEED))

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {
        "top": DEV_NET_RUN,
        "floor": "heuristic",
        "field": "3 x top",
        "hands": args.hands,
        "redeals": args.redeals,
        "seed": DEV_DEAL_SEED,
        "processes": args.processes,
        "play_seconds": play_seconds,
        "card_interaction": interaction,
        "git_commit": commit,
        "uncommitted_code": uncommitted_code,
    }
    (RESULTS_DIR / "hand_control.json").write_text(json.dumps(summary, indent=2) + "\n")

    controls = []
    for entry in table:
        controls.append(entry["control"])
    print(f"hand_control dev n{args.hands} K{args.redeals}: {play_seconds:.1f} s "
          f"({play_seconds / (args.hands * args.redeals):.3f} s per paired re-deal, {args.processes} processes)")
    print(f"mean control {statistics.mean(controls):+.3f}, sd across hands {statistics.stdev(controls):.3f}")
    print(f"own-cards share {interaction['own_cards_share']}")
    print(f"seat fit {interaction['seat_fit']}")
    print(f"control fit {interaction['control_fit']}; rows skipped {interaction['rows_skipped']}")
    return summary


if __name__ == "__main__":
    main()
