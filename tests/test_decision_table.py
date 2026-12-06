"""Tests for stacker.decision_table: one flat row per decision."""

import random

from stacker.decision_table import PASS_KIND, decision_row
from stacker.game import PASS, apply_action, legal_actions, new_hand, observe

FOUR_PLAYERS = 4
DEAL_SEED = 7
CARDS_PER_SEAT = 13  # 4 players, 1 deck: 52 cards, 13 each


def test_row_reads_position_for_the_seat_that_acts():
    # catches: a flipped lead/follow flag, or cards left / turn index read for the wrong seat
    state = new_hand(FOUR_PLAYERS, random.Random(DEAL_SEED))
    history = []

    # First decision of the hand: the leader leads, nothing played yet, full hands.
    first_seat = state.turn
    first_observation = observe(state, history)
    first_actions = legal_actions(state)
    first_row = decision_row(0, first_observation, first_actions, 0)
    assert first_row["seat"] == first_seat
    assert first_row["leading"] is True
    assert first_row["turn_index"] == 0
    assert first_row["passed_seats"] == 0
    for seat in range(FOUR_PLAYERS):
        assert first_row[f"cards_left_{seat}"] == CARDS_PER_SEAT

    # Play the first legal action, then look at the next seat's decision.
    first_play = first_actions[0]
    history.append((first_seat, first_play))
    apply_action(state, first_play)
    second_observation = observe(state, history)
    second_row = decision_row(0, second_observation, legal_actions(state), 0)
    assert second_row["seat"] == state.turn
    assert second_row["seat"] != first_seat
    assert second_row["leading"] is False
    assert second_row["turn_index"] == 1
    assert second_row["own_cards_left"] == CARDS_PER_SEAT
    assert second_row[f"cards_left_{first_seat}"] == CARDS_PER_SEAT - len(first_play.cards)


def test_q_fields_known_answer():
    # catches: gap measured from the chosen move instead of top-1 minus top-2, a wrong sort
    # direction, or chosen and best swapped
    state = new_hand(FOUR_PLAYERS, random.Random(DEAL_SEED))
    observation = observe(state, [])
    # Only the Q arithmetic is under test, so three stand-in actions do (the opening decision
    # can have fewer than three legal moves).
    actions = [PASS, PASS, PASS]
    row = decision_row(0, observation, actions, 2, q_values=[0.1, 0.5, 0.3])
    assert row["chosen_q"] == 0.3
    assert row["best_q"] == 0.5
    assert abs(row["q_gap"] - 0.2) < 1e-12
    assert row["q_values"] == [0.1, 0.5, 0.3]


def test_pass_row_has_pass_kind_and_no_pattern():
    # catches: code that reads .pattern on the PASS string
    state = new_hand(FOUR_PLAYERS, random.Random(DEAL_SEED))
    history = []
    first_play = legal_actions(state)[0]
    history.append((state.turn, first_play))
    apply_action(state, first_play)
    actions = legal_actions(state)
    assert PASS in actions

    row = decision_row(0, observe(state, history), actions, actions.index(PASS))
    assert row["action"] == PASS
    assert row["kind"] == PASS_KIND
    assert row["group_size"] is None
    assert row["num_cards"] == 0
