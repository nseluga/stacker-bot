"""Tests for scripts/oracle_arms/weighted_guess.py (stage plan `specialist_levers`, stage 2c piece 12)."""

import math
import random

import torch

from evaluate_agents import select_deals
from oracle_arms import weighted_guess
from oracle_arms.weighted_guess import (
    FIELD_EPSILON,
    FOUR_PLAYERS,
    IMPOSSIBLE,
    field_game_decisions,
    guess_log_likelihood,
    mcmc_owner_odds,
    swap_unseen_cards,
    weighted_owner_odds,
)

from stacker.cards import CONFIGS, deal_from_order
from stacker.dmc import HISTORY_WINDOW
from stacker.game import HandState, apply_action
from stacker.net import QNet
from stacker.oracle import NOT_UNSEEN, owner_labels

DEV_SEED = 22
NET_SEED = 0
DEAL_INDEX = 0
# Guesses drawn in the weighted_owner_odds tests, and their rng seed.
TEST_SAMPLES = 64
GUESS_SEED = 0
# A mid-game snapshot, so the seat has rivals with cards and a move list to explain.
MID_GAME_SNAPSHOT = 10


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



def mid_game_decision():
    """The real state, move list and seat at MID_GAME_SNAPSHOT of the test game."""
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshot = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)[MID_GAME_SNAPSHOT]
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, CONFIGS[FOUR_PLAYERS].num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    for unused_seat, action in snapshot["trace"]:
        apply_action(state, action)
    return state, snapshot["trace"], snapshot["seat"]


# catches: weights not applied (a plain share of guesses) or not scaled to sum to 1.
def test_only_guesses_that_explain_the_moves_count(monkeypatch):
    state, trace, seat = mid_game_decision()
    true_labels = owner_labels(state, seat)

    # Card X: the first card the seat cannot see. The stub keeps only guesses that put X with its
    # true owner, so the weighted odds must give that owner all of X.
    card_x = None
    for cell in range(len(true_labels)):
        if card_x is None and true_labels[cell] != NOT_UNSEEN:
            card_x = cell

    def keeps_card_x(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        if owner_labels(guess, deciding_seat)[card_x] == true_labels[card_x]:
            return 0.0
        else:
            return IMPOSSIBLE

    monkeypatch.setattr(weighted_guess, "guess_log_likelihood", keeps_card_x)
    odds, ess = weighted_owner_odds(None, HISTORY_WINDOW, state, trace, seat, FIELD_EPSILON,
                                    TEST_SAMPLES, random.Random(GUESS_SEED))
    assert abs(odds[card_x, true_labels[card_x]] - 1.0) < 1e-12
    assert ess < TEST_SAMPLES


# catches: a wrong ESS formula (inverted, or squares left out): equal weights must give K.
def test_equal_weights_give_ess_k(monkeypatch):
    state, trace, seat = mid_game_decision()

    def equal_weight(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        return 0.0

    monkeypatch.setattr(weighted_guess, "guess_log_likelihood", equal_weight)
    unused_odds, ess = weighted_owner_odds(None, HISTORY_WINDOW, state, trace, seat, FIELD_EPSILON,
                                           TEST_SAMPLES, random.Random(GUESS_SEED))
    assert abs(ess - TEST_SAMPLES) < 1e-9


# catches: a card dropped or duplicated by the swap, or two cards swapped within one place.
def test_swap_moves_two_cards_and_keeps_counts():
    state, unused_trace, seat = mid_game_decision()
    before = owner_labels(state, seat)
    rng = random.Random(GUESS_SEED)
    for unused_step in range(TEST_SAMPLES):
        after = owner_labels(swap_unseen_cards(state, seat, rng), seat)
        changed = 0
        for cell in range(len(before)):
            if before[cell] != after[cell]:
                changed = changed + 1
        assert changed == 2
        assert sorted(before.tolist()) == sorted(after.tolist())


# MCMC test sizes: enough steps that every chain reaches an explaining deal, enough chains for a
# tight known-answer check; the stub likelihoods are cheap, so this stays fast.
MCMC_TEST_CHAINS = 16
MCMC_TEST_STEPS = 400
KNOWN_ANSWER_CHAINS = 2000
KNOWN_ANSWER_STEPS = 200
# Likelihood ratio the stub gives a deal with card X held by rival A.
FAVOURED_RATIO = 2.0
STANDARD_ERRORS = 4.0


def first_unseen_cell(labels):
    """The first cell of an owner-label vector that the seat cannot see."""
    for cell in range(len(labels)):
        if labels[cell] != NOT_UNSEEN:
            return cell


# catches: a swap into a ruled-out deal being kept. Once a chain explains the moves it must stay
# explaining them, so every chain ends feasible (ESS = chains) and card X is always with its true
# owner; a chain that may step back out ends ruled out about as often as X sits elsewhere.
def test_mcmc_never_keeps_a_ruled_out_swap(monkeypatch):
    state, trace, seat = mid_game_decision()
    true_labels = owner_labels(state, seat)
    card_x = first_unseen_cell(true_labels)

    def keeps_card_x(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        if owner_labels(guess, deciding_seat)[card_x] == true_labels[card_x]:
            return 0.0
        else:
            return IMPOSSIBLE

    monkeypatch.setattr(weighted_guess, "guess_log_likelihood", keeps_card_x)
    odds, ess = mcmc_owner_odds(None, HISTORY_WINDOW, state, trace, seat, FIELD_EPSILON,
                                MCMC_TEST_CHAINS, MCMC_TEST_STEPS, random.Random(GUESS_SEED))
    assert ess == MCMC_TEST_CHAINS
    assert abs(odds[card_x, true_labels[card_x]] - 1.0) < 1e-12


# catches: a wrong acceptance ratio (inverted, or ignoring L_old).
# With L doubled whenever card X sits with rival A, and every count-consistent deal equally likely
# before that, X is with A with probability 2 n_A / (2 n_A + (N - n_A)) = 2 n_A / (n_A + N).
def test_mcmc_matches_the_known_posterior(monkeypatch):
    state, trace, seat = mid_game_decision()
    true_labels = owner_labels(state, seat)
    card_x = first_unseen_cell(true_labels)
    rival_a = 0
    cards_of_a = 0
    unseen_cards = 0
    for owner in true_labels:
        if owner != NOT_UNSEEN:
            unseen_cards = unseen_cards + 1
            if owner == rival_a:
                cards_of_a = cards_of_a + 1
    expected = FAVOURED_RATIO * cards_of_a / ((FAVOURED_RATIO - 1.0) * cards_of_a + unseen_cards)

    favoured_log_likelihood = math.log(FAVOURED_RATIO)

    def favours_a(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        if owner_labels(guess, deciding_seat)[card_x] == rival_a:
            return favoured_log_likelihood
        else:
            return 0.0

    monkeypatch.setattr(weighted_guess, "guess_log_likelihood", favours_a)
    odds, unused_ess = mcmc_owner_odds(None, HISTORY_WINDOW, state, trace, seat, FIELD_EPSILON,
                                       KNOWN_ANSWER_CHAINS, KNOWN_ANSWER_STEPS, random.Random(GUESS_SEED))
    standard_error = math.sqrt(expected * (1.0 - expected) / KNOWN_ANSWER_CHAINS)
    print(f"expected {expected:.3f}, measured {odds[card_x, rival_a]:.3f}, se {standard_error:.3f}")
    assert abs(odds[card_x, rival_a] - expected) < STANDARD_ERRORS * standard_error
