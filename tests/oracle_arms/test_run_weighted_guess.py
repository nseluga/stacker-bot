"""Tests for scripts/oracle_arms/run_weighted_guess.py (stage plan `specialist_levers`, stage 2c piece 12d)."""

import numpy as np
import torch

from evaluate_agents import select_deals
from oracle_arms import run_weighted_guess
from oracle_arms.run_weighted_guess import ceiling_deal_rows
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


# catches: the wrong odds column read as the true owner's, or odds and labels taken from
# mismatched states. A guess that names every true owner with certainty must read p_eq exactly 1.
def test_certain_true_owners_read_p_eq_one(monkeypatch):
    def true_owners(net, history_window, state, trace, deciding_seat, epsilon, samples, rng):
        labels = owner_labels(state, deciding_seat)
        odds = np.zeros((CARD_GRID_SIZE, len(state.hands)))
        for cell in range(CARD_GRID_SIZE):
            if labels[cell] != NOT_UNSEEN:
                odds[cell, labels[cell]] = 1.0
        return odds, float(samples)

    monkeypatch.setattr(run_weighted_guess, "weighted_owner_odds", true_owners)
    torch.manual_seed(NET_SEED)
    net = QNet()
    net.eval()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    rows = ceiling_deal_rows(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, TEST_SAMPLES, TEST_STRIDE)

    unseen = (rows["labels"] != NOT_UNSEEN).astype(np.float64)
    unused_m, unused_u, p_equivalent = keep_true_equivalent(rows["card_losses"], rows["floor_losses"], unseen)
    assert p_equivalent == 1.0
