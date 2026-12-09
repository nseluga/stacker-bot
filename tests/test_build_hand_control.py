"""Tests for scripts/build_hand_control.py (stage plan `specialist_analysis`, add-on hand control)."""

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_hand_control import (FOUR_PLAYERS, HAND_SIZE, Z_95, card_interaction, control_table,
                                correlation_with_bootstrap_ci, hand_redeal_rows, real_spread_share, redeal_orders)
from evaluate_agents import select_deals

from stacker.agents import random_agent

# A few dev deals and re-deals keep the test fast; seed 22 is the stage's dev seed.
TEST_DEALS = 3
TEST_REDEALS = 8
DEV_DEAL_SEED = 22
# Synthetic card-interaction data: enough hands and re-deals for a well-posed fit.
SYNTHETIC_HANDS = 40
SYNTHETIC_REDEALS = 10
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
