"""Tests for scripts/build_hand_agency.py (stage plan `specialist_analysis`, headroom H2)."""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_hand_agency import FOUR_PLAYERS, GAP, agency_table, seat_points_by_hand
from evaluate_agents import select_deals

from stacker.agents import greedy_agent
from stacker.cards import CONFIGS, deal_from_order
from stacker.game import HandState, play_out

# A few dev deals keep the test fast; seed 22 is the stage's dev seed.
TEST_DEALS = 20
DEV_DEAL_SEED = 22


# catches: a hand labelled with the wrong seat (rotation and seat mixed up). Greedy against 3 greedy
# uses no randomness, so every rotation is the same all-greedy game: each seat's points must match
# that game, played here directly.
def test_points_land_on_the_seat_that_scored_them():
    deck_orders = select_deals(FOUR_PLAYERS, TEST_DEALS, DEV_DEAL_SEED, confirm=False)
    rows = seat_points_by_hand({"greedy": greedy_agent}, deck_orders, greedy_agent, DEV_DEAL_SEED)

    for row in rows:
        dealt = deal_from_order(deck_orders[row["deal"]], FOUR_PLAYERS)
        state = HandState(dealt.hands, CONFIGS[FOUR_PLAYERS].num_decks, dealt.leader_seat,
                          dealt.opening_card, dealt.aside)
        _trace, seat_points = play_out(state, [greedy_agent] * FOUR_PLAYERS, random.Random(0))
        assert row["points"] == seat_points[row["seat"]]


# catches: the gap paired with the wrong hand (another seat or deal), or its sign flipped. 20 hands
# split into one decile per 2 hands: seat 0 holds the 10 weakest, seat 1 the 10 strongest. On seat 0
# the net scores 2 and the heuristic 0; on seat 1 both score 1. So the gap is exactly +2 in deciles
# 01–05 and 0 in 06–10; pairing a hand with the other seat would give 1 everywhere.
def test_gap_pairs_the_same_hand():
    decision_rows = []
    points_rows = []
    for deal in range(10):
        for seat in range(2):
            decision_rows.append({"deal": deal, "seat": seat, "turn_index": 0, "chosen_q": float(10 * seat + deal)})
            if seat == 0:
                heuristic_points = 0
                net_points = 2
            else:
                heuristic_points = 1
                net_points = 1
            points_rows.append({"agent": "heuristic", "deal": deal, "seat": seat, "points": heuristic_points})
            points_rows.append({"agent": "net", "deal": deal, "seat": seat, "points": net_points})

    table = agency_table(points_rows, decision_rows, np.random.default_rng(0))
    gaps = []
    for row in table:
        if row["agent"] == "net" and row["measure"] == GAP:
            gaps.append(row["value"])
    assert gaps == [2.0] * 5 + [0.0] * 5
