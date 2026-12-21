"""Tests for scripts/oracle_arms/run_weighted_guess.py (stage plan `specialist_levers`, stage 2c piece 12d)."""

import numpy as np
import torch

from evaluate_agents import select_deals
from oracle_arms.run_weighted_guess import ceiling_deal_rows, mixed_field_seats
from oracle_arms.weighted_guess import field_game_decisions
from oracle_arms.weighted_guess import FOUR_PLAYERS
from owner_probe.keep_true_scale import keep_true_equivalent

from stacker.dmc import HISTORY_WINDOW
from stacker.encode import CARD_GRID_SIZE
from stacker.net import QNet
from stacker.oracle import NOT_UNSEEN, owner_labels

DEV_SEED = 22
NET_SEED = 0
DEAL_INDEX = 0
TEST_SAMPLES = 4
# Every 5th decision: enough decisions to cover all four seats, few enough to stay fast.
TEST_STRIDE = 5
# The mixed table repeats every 12 deals (4 searcher seats x 3 rival orders).
TABLE_CYCLE = 12
PLAIN_EPSILON = 0.25


# catches: the wrong odds column read as the true owner's, or odds and labels taken from
# mismatched states. A guess that names every true owner with certainty must read p_eq exactly 1.
def test_certain_true_owners_read_p_eq_one():
    def true_owners(net, history_window, state, trace, deciding_seat, epsilon, rng):
        labels = owner_labels(state, deciding_seat)
        odds = np.zeros((CARD_GRID_SIZE, len(state.hands)))
        for cell in range(CARD_GRID_SIZE):
            if labels[cell] != NOT_UNSEEN:
                odds[cell, labels[cell]] = 1.0
        return odds, float(TEST_SAMPLES)

    torch.manual_seed(NET_SEED)
    net = QNet()
    net.eval()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    rows = ceiling_deal_rows(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, true_owners, TEST_STRIDE)

    unseen = (rows["labels"] != NOT_UNSEEN).astype(np.float64)
    unused_m, unused_u, p_equivalent = keep_true_equivalent(rows["card_losses"], rows["floor_losses"], unseen)
    assert p_equivalent == 1.0


def first_legal_move(observation, actions, rng):
    """A stand-in agent for the snapshot check: plays its first legal move."""
    return actions[0]


# catches: a rival type stuck in one place relative to the searcher (the rotation not applied), the
# searcher seated where the snapshots are not taken, or snapshots taken at a rival's turn.
def test_mixed_table_rotates_rivals_and_snapshots_only_the_searcher():
    rival_names = ["eps", "heuristic", "v0.1"]
    places_seen = set()
    for deal_index in range(TABLE_CYCLE):
        agents, searcher_seat = mixed_field_seats(deal_index, "searcher", rival_names)
        assert agents[searcher_seat] == "searcher"
        for offset in range(1, 4):
            places_seen.add((agents[(searcher_seat + offset) % 4], offset))
    # Every rival type in every place after the searcher: 3 types x 3 places.
    assert len(places_seen) == 9

    torch.manual_seed(NET_SEED)
    net = QNet()
    net.eval()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    seat_agents = [first_legal_move, first_legal_move, first_legal_move, first_legal_move]
    snapshots = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, PLAIN_EPSILON,
                                     seat_agents, [2])
    assert len(snapshots) > 0
    for snapshot in snapshots:
        assert snapshot["seat"] == 2
