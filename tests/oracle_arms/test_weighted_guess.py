"""Tests for scripts/oracle_arms/weighted_guess.py (stage plan `specialist_levers`, stage 2c piece 12)."""

import torch

from evaluate_agents import select_deals
from oracle_arms.weighted_guess import (
    FIELD_EPSILON,
    FOUR_PLAYERS,
    IMPOSSIBLE,
    field_game_decisions,
    guess_log_likelihood,
)

from stacker.cards import CONFIGS, deal_from_order
from stacker.dmc import HISTORY_WINDOW
from stacker.game import HandState, apply_action
from stacker.net import QNet
from stacker.oracle import owner_labels

DEV_SEED = 22
NET_SEED = 0
DEAL_INDEX = 0


def untrained_net():
    """An untrained specialist-width net, weights fixed by NET_SEED."""
    torch.manual_seed(NET_SEED)
    net = QNet()
    net.eval()
    return net


# catches: a snapshot taken after its own move is applied (or with the wrong move list), which
# would hand the weighting a history that does not match the state it is scoring.
def test_replaying_each_trace_rebuilds_the_snapshot():
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshots = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)
    assert snapshots

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    for snapshot in snapshots:
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in snapshot["trace"]:
            apply_action(state, action)

        assert state.turn == snapshot["seat"]
        assert owner_labels(state, snapshot["seat"]).tolist() == snapshot["labels"].tolist()

        # Cards left per owner label: rivals in seat order after the acting seat, then the aside.
        expected_cards_left = []
        for rival_label in range(FOUR_PLAYERS - 1):
            rival_seat = (snapshot["seat"] + rival_label + 1) % FOUR_PLAYERS
            expected_cards_left.append(len(state.hands[rival_seat]))
        expected_cards_left.append(len(state.aside))
        assert snapshot["cards_left"] == expected_cards_left


# catches: start hands rebuilt without the cards each seat already played (or played cards added
# to the wrong seat), which makes real moves illegal and rules out the true deal.
def test_true_deal_is_never_ruled_out():
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshots = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    for snapshot in snapshots:
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in snapshot["trace"]:
            apply_action(state, action)

        log_likelihood = guess_log_likelihood(
            net, HISTORY_WINDOW, state, snapshot["trace"], snapshot["seat"], FIELD_EPSILON)
        assert log_likelihood > IMPOSSIBLE
