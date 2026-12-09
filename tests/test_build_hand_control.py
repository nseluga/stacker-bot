"""Tests for scripts/build_hand_control.py (stage plan `specialist_analysis`, add-on hand control)."""

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_hand_control import (DEAL_MODEL_TERMS, RULER_POINTS, control_site, deal_control_ruler, percentile_below, site_prediction, FEATURE_NAMES, INTERACTION_TERM, OPPONENT_Q_TERMS, clustered_r_squared,
                                fit_deal_control_predictor, folds_by_hand, r_squared, HAND_SEAT, FOUR_PLAYERS, HAND_SIZE, Z_95, card_interaction, control_table,
                                correlation_with_bootstrap_ci, fit_control_predictor, hand_features, hand_redeal_rows, real_spread_share, redeal_orders)
from evaluate_agents import select_deals

from stacker.agents import random_agent
from stacker.cards import deal_from_order, parse_cards

# A few dev deals and re-deals keep the test fast; seed 22 is the stage's dev seed.
TEST_DEALS = 3
TEST_REDEALS = 8
DEV_DEAL_SEED = 22
# Synthetic card-interaction data: enough hands and re-deals for a well-posed fit.
SYNTHETIC_HANDS = 40
SYNTHETIC_REDEALS = 10
# Control-predictor fits: hands per synthetic set, and the known weights the first test plants.
PREDICTOR_HANDS = 400
PREDICTOR_NOISE_HANDS = 100
PLANTED_INTERCEPT = 0.5
PLANTED_STRENGTH_WEIGHT = 2.0
PLANTED_BOMB_WEIGHT = -1.0
PLANTED_NOISE_SD = 0.1
WEIGHT_TOLERANCE = 0.05
# A small real bombs effect under unit noise, seed picked so the gain CI straddles 0.
SMALL_BOMB_WEIGHT = 0.15
STRADDLE_SEED = 0
# Deal-predictor fits: hands, re-deals per hand, and the planted interaction rule.
DEAL_HANDS = 300
DEAL_REDEALS = 20
PLANTED_OPPONENT_WEIGHT = -0.5
PLANTED_INTERACTION_WEIGHT = 0.8
# The planted rule leaves only the noise unexplained (R² about 0.998); one opponent short drops it to about 0.8.
PLANTED_FIT_R2 = 0.95
# Seed for the no-interaction set, picked so the useless term's gain CI reaches above 0.
NO_INTERACTION_SEED = 1
# Clustered R² known answer: 3 hands of 4 rows, hand 0 picked twice, hand 1 never, hand 2 once.
CLUSTER_HANDS = 3
CLUSTER_ROWS = 4
CLUSTER_PICKS = [2, 0, 1]
# Site file checks: predictions for the ruler, and deals recomputed from the file alone.
RULER_PREDICTIONS = 5000
SITE_DEALS = 1000
SITE_TOLERANCE = 1e-12
# Dealt dev hands for the full-rank check of the fit's design.
RANK_CHECK_HANDS = 200
# The variance known answer uses 4 re-deals per hand: points 0, 2, 0, 2.
SHARE_REDEALS = 4


def zero_scorer(observation, actions):
    """Stands in for the net's scorer: one Q per action, all 0."""
    scores = []
    for _action in actions:
        scores.append(0.0)
    return scores


# catches: the two games of a re-deal not paired (different re-deal or different agent rng). With
# the random agent in both slots, a paired re-deal replays the same game, so every difference is 0.
def test_same_agent_in_both_slots_gives_zero_difference():
    deck_orders = select_deals(FOUR_PLAYERS, TEST_DEALS, DEV_DEAL_SEED, confirm=False)
    for hand_index in range(TEST_DEALS):
        rows = hand_redeal_rows(deck_orders[hand_index], hand_index, TEST_REDEALS,
                                random_agent, random_agent, random_agent, zero_scorer)
        assert len(rows) == TEST_REDEALS
        for row in rows:
            assert row["difference"] == 0
            # Every seat acts at least once, so each gets an opening Q.
            assert row["hand_q"] == 0.0 and row["left_q"] == 0.0
            assert row["across_q"] == 0.0 and row["right_q"] == 0.0


# catches: the hand changing across re-deals, a card lost or duplicated in the shuffle, or re-deals
# that are all the same. Seat 0's cards stay fixed; seats 1-3 hold exactly the deal's other 39 cards.
def test_redeals_keep_the_hand_and_shuffle_the_rest():
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_DEAL_SEED, confirm=False)[0]
    orders = redeal_orders(deck_order, 0, TEST_REDEALS)

    rests = []
    for order in orders:
        assert order[:HAND_SIZE] == deck_order[:HAND_SIZE]
        assert Counter(order[HAND_SIZE:]) == Counter(deck_order[HAND_SIZE:])
        rests.append(tuple(order[HAND_SIZE:]))
    assert len(set(rests)) == TEST_REDEALS


def synthetic_row(hand, top_points, floor_points, hand_q):
    """One re-deal row with only the fields control_table reads."""
    return {"hand": hand, "top_points": top_points, "floor_points": floor_points,
            "difference": top_points - floor_points, "hand_q": hand_q}


# catches: rows grouped into the wrong hand, the sign flipped (floor - top), the interval taken from
# the wrong spread or without sqrt(K), and a percentile off the site's rule. Known answer, 2 hands,
# rows interleaved: hand 0 differences +1, -1, +1, -1 (control 0, sample sd sqrt(4/3), half width
# 1.96 * sqrt(4/3) / 2); hand 1 always top 0, floor 2 (control -2, no spread). Hand 0 is the stronger
# by Q, so it has 1 of 2 hands below it (50) and hand 1 none (0).
def test_control_table_known_answer():
    rows = [
        synthetic_row(0, 2, 1, 1.5), synthetic_row(1, 0, 2, 0.5),
        synthetic_row(0, 0, 1, 1.5), synthetic_row(1, 0, 2, 0.5),
        synthetic_row(0, 1, 0, 1.5), synthetic_row(1, 0, 2, 0.5),
        synthetic_row(0, 1, 2, 1.5), synthetic_row(1, 0, 2, 0.5),
    ]
    hand_zero, hand_one = control_table(rows)
    half_width = 1.96 * math.sqrt(4 / 3) / 2

    assert hand_zero["hand"] == 0 and hand_zero["redeals"] == 4
    assert math.isclose(hand_zero["control"], 0.0, abs_tol=1e-12)
    assert math.isclose(hand_zero["control_high"], half_width)
    assert math.isclose(hand_zero["control_low"], -half_width)
    assert hand_zero["strength_percentile"] == 50

    assert hand_one["control"] == -2
    assert hand_one["control_low"] == -2 and hand_one["control_high"] == -2
    assert hand_one["exposure"] == 0 and hand_one["strength_percentile"] == 0


# catches: opponent seats swapped or rotated (left read as across), the hand's own Q dropped or mixed
# with an opponent's, or the control fit on the wrong outcome. Exact synthetic rows: net points =
# 0.1 + 0.5 hand - 0.3 left - 0.1 across + 0.2 right, difference = 0.05 - 0.4 (left + across + right),
# no noise, so least squares must return those numbers and every CI must contain them.
def test_card_interaction_recovers_known_coefficients():
    generator = np.random.default_rng(0)
    rows = []
    for hand in range(SYNTHETIC_HANDS):
        for redeal in range(SYNTHETIC_REDEALS):
            hand_q, left_q, across_q, right_q = generator.normal(size=4)
            rows.append({
                "hand": hand, "redeal": redeal, "hand_q": hand_q,
                "left_q": left_q, "across_q": across_q, "right_q": right_q,
                "top_points": 0.1 + 0.5 * hand_q - 0.3 * left_q - 0.1 * across_q + 0.2 * right_q,
                "difference": 0.05 - 0.4 * (left_q + across_q + right_q),
            })
    result = card_interaction(rows, np.random.default_rng(0))

    expected_seat = {"intercept": 0.1, "hand": 0.5, "left": -0.3, "across": -0.1, "right": 0.2}
    for term, expected in expected_seat.items():
        value, low, high = result["seat_fit"][term]
        assert math.isclose(value, expected, abs_tol=1e-9)
        assert low - 1e-9 <= expected <= high + 1e-9
    assert math.isclose(result["control_fit"]["opponents"][0], -0.4, abs_tol=1e-9)
    assert math.isclose(result["control_fit"]["intercept"][0], 0.05, abs_tol=1e-9)
    assert result["rows_used"] == SYNTHETIC_HANDS * SYNTHETIC_REDEALS


# catches: own-cards and others'-cards variance swapped, or the K-re-deal noise not taken off the hand
# means. Each hand scores the same on every re-deal (no within-hand spread) but hands differ, so all
# variance is own cards: share 1. Every hand alternating 0 / 2 the same way has identical means, so
# own variance is 0 and the noise term makes the share -1/3: (0 - (4/3)/4) / (0 - 1/3 + 4/3).
# Random Qs only keep the two fits solvable; the share does not read them.
def test_own_cards_share_known_answers():
    generator = np.random.default_rng(0)
    fixed_rows = []
    swinging_rows = []
    for hand in range(SYNTHETIC_HANDS):
        for redeal in range(SHARE_REDEALS):
            hand_q, left_q, across_q, right_q = generator.normal(size=4)
            fixed = {"hand": hand, "redeal": redeal, "hand_q": hand_q, "left_q": left_q,
                     "across_q": across_q, "right_q": right_q, "top_points": hand % 3, "difference": 0}
            fixed_rows.append(fixed)
            swinging = dict(fixed)
            swinging["top_points"] = 2 * (redeal % 2)
            swinging_rows.append(swinging)

    fixed_share = card_interaction(fixed_rows, np.random.default_rng(0))["own_cards_share"][0]
    swinging_share = card_interaction(swinging_rows, np.random.default_rng(0))["own_cards_share"][0]
    assert math.isclose(fixed_share, 1.0)
    assert math.isclose(swinging_share, -1 / 3)


# catches: Spearman computed on raw values instead of ranks (it would equal Pearson here), or ranks
# that break ties wrongly. y = x^3 rises steadily but not in a straight line: Spearman 1, Pearson < 1.
def test_spearman_uses_ranks():
    xs = []
    ys = []
    for step in range(-10, 11):
        xs.append(float(step))
        ys.append(float(step) ** 3)
    result = correlation_with_bootstrap_ci(xs, ys, np.random.default_rng(0))
    assert math.isclose(result["spearman"][0], 1.0)
    assert result["pearson"][0] < 0.95
    assert math.isclose(result["spearman"][1], 1.0)


# catches: the noise term left in or squared twice, or the CI read as a half width of se.
# Controls -1, 1, -1, 1 vary by 4/3 across hands. If each hand's se^2 is also 4/3, all the spread
# is noise: share 0. With zero-width CIs, all of it is real: share 1.
def test_real_spread_share_known_answers():
    noisy_table = []
    exact_table = []
    half_width = Z_95 * math.sqrt(4 / 3)
    for hand in range(4):
        control = -1.0 + 2.0 * (hand % 2)
        noisy_table.append({"control": control, "control_low": control - half_width,
                            "control_high": control + half_width})
        exact_table.append({"control": control, "control_low": control, "control_high": control})
    assert math.isclose(real_spread_share(noisy_table), 0.0, abs_tol=1e-12)
    assert math.isclose(real_spread_share(exact_table), 1.0)


# catches: a quad counted as two pairs or as a triple; a run that skips the missing 7; holding a 3
# other than 3♠ flagged as leading first.
def test_hand_features_known_hand():
    # Quad 3s, singles 4 5 6 2, pair of 8s, triple 9s: 13 cards, runs 3-4-5-6 then 8-9.
    hand = parse_cards("3s 3c 3d 3h 4s 5d 6h 8c 8d 9s 9h 9d 2h")
    expected = {"bombs": 1, "twos": 1, "aces": 0, "pairs": 1, "triples": 1, "longest_run": 4,
                "leads_first": 1}
    assert hand_features(hand) == expected

    # The same shape without 3♠ (3♣ is the lowest card here) does not lead first.
    hand_without_lowest = parse_cards("3c 4s 5d 6h 8c 8d 9s 9h 9d 2h 2s Ah Ad")
    assert hand_features(hand_without_lowest)["leads_first"] == 0


def synthetic_predictor_inputs(hand_count, rng):
    """Random strengths [N] and features [N, len(FEATURE_NAMES)] for the predictor tests."""
    strengths = rng.normal(size=hand_count)
    features = rng.normal(size=(hand_count, len(FEATURE_NAMES)))
    return strengths, features


# catches: weights paired with the wrong term names (column order), or the intercept dropped. A
# planted rule control = 0.5 + 2 * strength - 1 * bombs must come back term by term, and the bombs
# term must show a real cross-validated gain over strength alone.
def test_fit_control_predictor_recovers_planted_weights():
    rng = np.random.default_rng(0)
    strengths, features = synthetic_predictor_inputs(PREDICTOR_HANDS, rng)
    bombs = features[:, FEATURE_NAMES.index("bombs")]
    noise = rng.normal(scale=PLANTED_NOISE_SD, size=PREDICTOR_HANDS)
    controls = PLANTED_INTERCEPT + PLANTED_STRENGTH_WEIGHT * strengths + PLANTED_BOMB_WEIGHT * bombs + noise

    summary = fit_control_predictor(strengths, features, controls, rng)
    weights = summary["weights"]
    assert abs(weights["intercept"] - PLANTED_INTERCEPT) < WEIGHT_TOLERANCE
    assert abs(weights["strength_q"] - PLANTED_STRENGTH_WEIGHT) < WEIGHT_TOLERANCE
    assert abs(weights["bombs"] - PLANTED_BOMB_WEIGHT) < WEIGHT_TOLERANCE
    for name in FEATURE_NAMES:
        if name != "bombs":
            assert abs(weights[name]) < WEIGHT_TOLERANCE
    assert summary["ships"]


# catches: R² scored in-sample instead of out of fold. With a pure-noise control, 10 predictor
# columns on 100 hands fit about 0.1 of the noise in-sample, but out of fold they explain nothing,
# so R² is at or below 0 and the predictor does not ship.
def test_fit_control_predictor_noise_target_explains_nothing():
    rng = np.random.default_rng(1)
    strengths, features = synthetic_predictor_inputs(PREDICTOR_NOISE_HANDS, rng)
    controls = rng.normal(size=PREDICTOR_NOISE_HANDS)

    summary = fit_control_predictor(strengths, features, controls, rng)
    assert summary["r2_full"][0] < 0
    assert not summary["ships"]


# catches: the ship rule read off the CI's high end (or the point gain) instead of its low end. A
# small planted bombs effect gives a gain whose CI straddles 0, so only the low end says no.
def test_fit_control_predictor_straddling_gain_does_not_ship():
    rng = np.random.default_rng(STRADDLE_SEED)
    strengths, features = synthetic_predictor_inputs(PREDICTOR_HANDS, rng)
    bombs = features[:, FEATURE_NAMES.index("bombs")]
    controls = strengths + SMALL_BOMB_WEIGHT * bombs + rng.normal(size=PREDICTOR_HANDS)

    summary = fit_control_predictor(strengths, features, controls, rng)
    gain, gain_low, gain_high = summary["gain"]
    # The setup must really straddle, with a point gain above 0, or the test proves nothing.
    assert gain_low < 0 < gain_high
    assert gain > 0
    assert not summary["ships"]


# catches: a card fact that is an exact mix of the others plus the intercept (as a singletons count
# was: singletons + 2 * pairs + 3 * triples + 4 * bombs = 13), which leaves the site weights non-unique.
def test_hand_features_have_full_rank_on_dealt_hands():
    deck_orders = select_deals(FOUR_PLAYERS, RANK_CHECK_HANDS, DEV_DEAL_SEED, confirm=False)
    design_rows = []
    for deck_order in deck_orders:
        hand = deal_from_order(deck_order, FOUR_PLAYERS)[0][HAND_SEAT]
        features = hand_features(hand)
        design_row = [1.0]
        for name in FEATURE_NAMES:
            design_row.append(features[name])
        design_rows.append(design_row)
    assert np.linalg.matrix_rank(np.array(design_rows)) == len(FEATURE_NAMES) + 1


# catches: folds drawn per deal row instead of per hand, which puts a hand's re-deals (same cards)
# in both training and test. Every hand's rows must land in one fold.
def test_folds_by_hand_keep_each_hand_in_one_fold():
    rng = np.random.default_rng(0)
    hand_of_row = np.repeat(np.arange(DEAL_HANDS), DEAL_REDEALS)
    fold_of_row = folds_by_hand(hand_of_row, rng)
    for hand_index in range(DEAL_HANDS):
        assert len(set(fold_of_row[hand_of_row == hand_index].tolist())) == 1


# catches: the bootstrap weighting rows instead of hands, or a wrong spread term in the per-hand
# shortcut. Picking hands (2, 0, 1 times) must give the same R² as stacking those hands' rows.
def test_clustered_r_squared_matches_stacked_rows():
    rng = np.random.default_rng(0)
    hand_of_row = np.repeat(np.arange(CLUSTER_HANDS), CLUSTER_ROWS)
    outcome = rng.normal(size=len(hand_of_row))
    predictions = outcome + rng.normal(size=len(hand_of_row))
    stacked_rows = []
    for hand_index in range(CLUSTER_HANDS):
        for _ in range(CLUSTER_PICKS[hand_index]):
            stacked_rows.extend(np.flatnonzero(hand_of_row == hand_index).tolist())
    expected = r_squared(outcome[stacked_rows], predictions[stacked_rows])

    times_picked = np.array([CLUSTER_PICKS], dtype=float)
    got = clustered_r_squared(times_picked, np.bincount(hand_of_row),
                              np.bincount(hand_of_row, weights=outcome),
                              np.bincount(hand_of_row, weights=outcome ** 2),
                              np.bincount(hand_of_row, weights=(outcome - predictions) ** 2))[0]
    assert abs(got - expected) < 1e-12


def planted_deal_inputs(interaction_weight, rng):
    """
    Synthetic deal rows: hand columns, opponents' Qs, each row's hand, and differences from a planted
    rule 0.5 + 2 * strength - 0.5 * opponents' sum + interaction_weight * strength * that sum + noise.
    """
    row_count = DEAL_HANDS * DEAL_REDEALS
    hand_of_row = np.repeat(np.arange(DEAL_HANDS), DEAL_REDEALS)
    strengths, features = synthetic_predictor_inputs(DEAL_HANDS, rng)
    hand_terms = np.column_stack([np.ones(DEAL_HANDS), strengths, features])[hand_of_row]
    opponent_qs = rng.normal(size=(row_count, len(OPPONENT_Q_TERMS)))
    opponents_sum = np.sum(opponent_qs, axis=1)
    row_strengths = strengths[hand_of_row]
    noise = rng.normal(scale=PLANTED_NOISE_SD, size=row_count)
    differences = (PLANTED_INTERCEPT + PLANTED_STRENGTH_WEIGHT * row_strengths
                   + PLANTED_OPPONENT_WEIGHT * opponents_sum
                   + interaction_weight * row_strengths * opponents_sum + noise)
    return hand_terms, opponent_qs, hand_of_row, differences


# catches: a dropped, mis-built or mis-named interaction column (e.g. strength x one opponent, or
# weights zipped to the wrong terms). A planted rule with a strength x summed-opponents term must
# come back term by term, nearly all of the spread explained, and the interaction model chosen.
def test_fit_deal_control_predictor_recovers_planted_interaction():
    rng = np.random.default_rng(0)
    inputs = planted_deal_inputs(PLANTED_INTERACTION_WEIGHT, rng)
    summary = fit_deal_control_predictor(*inputs, rng)
    weights = summary["weights"]["interaction"]
    assert abs(weights["intercept"] - PLANTED_INTERCEPT) < WEIGHT_TOLERANCE
    assert abs(weights["strength_q"] - PLANTED_STRENGTH_WEIGHT) < WEIGHT_TOLERANCE
    for term in OPPONENT_Q_TERMS:
        assert abs(weights[term] - PLANTED_OPPONENT_WEIGHT) < WEIGHT_TOLERANCE
    assert abs(weights[INTERACTION_TERM] - PLANTED_INTERACTION_WEIGHT) < WEIGHT_TOLERANCE
    assert summary["r2"]["interaction"][0] > PLANTED_FIT_R2
    assert summary["chosen"] == "interaction"


# catches: the nested ship rule reading the gain CI's high end (or the point), so a useless
# interaction ships. With no planted interaction the opponents model must be chosen; the guard
# checks the gain CI reaches above 0, so a high-end rule would ship it.
def test_fit_deal_control_predictor_useless_interaction_does_not_ship():
    rng = np.random.default_rng(NO_INTERACTION_SEED)
    inputs = planted_deal_inputs(0.0, rng)
    summary = fit_deal_control_predictor(*inputs, rng)
    assert summary["gains"]["interaction"][2] > 0
    assert summary["chosen"] == "opponents"


# catches: a ruler sorted high to low (the site may search it), or one that drops the ends. It must
# run from the smallest prediction to the largest, and the site's rule must give 0 for the lowest
# prediction, 50 for the median, 100 for the top.
def test_deal_control_ruler_places_ends_and_median():
    rng = np.random.default_rng(0)
    predictions = rng.normal(size=RULER_PREDICTIONS)
    ruler = deal_control_ruler(predictions)
    assert len(ruler) == RULER_POINTS
    assert ruler == sorted(ruler)
    assert ruler[0] == np.min(predictions) and ruler[-1] == np.max(predictions)
    assert percentile_below(np.min(predictions), ruler) == 0
    assert percentile_below(np.median(predictions), ruler) == 50
    assert percentile_below(np.max(predictions), ruler) == 100


# catches: the site file pairing weights with the wrong terms, or another model's term list (the
# contract the JS port must meet).
# Each deal recomputed from the file alone, inputs looked up by name, must equal the design-matrix
# prediction in the fit's column order.
def test_control_site_recomputes_predictions_by_name():
    rng = np.random.default_rng(0)
    terms = DEAL_MODEL_TERMS["opponents"]
    weights_by_term = {}
    for term in terms:
        weights_by_term[term] = float(rng.normal())
    deal_summary = {"chosen": "opponents", "weights": {"opponents": weights_by_term}}
    design = rng.normal(size=(SITE_DEALS, len(terms)))
    weight_vector = []
    for term in terms:
        weight_vector.append(weights_by_term[term])
    predictions = design @ np.array(weight_vector)

    site = control_site(deal_summary, predictions)
    assert len(site["terms"]) == len(site["weights"])
    for deal_index in range(SITE_DEALS):
        inputs_by_term = {}
        for column, term in enumerate(terms):
            inputs_by_term[term] = design[deal_index, column]
        assert abs(site_prediction(site, inputs_by_term) - predictions[deal_index]) < SITE_TOLERANCE
