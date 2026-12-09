"""Tests for scripts/match_aware/rollouts.py (stage plan `specialist_levers`, stage 1)."""

import random
from collections import Counter

from match_aware.rollouts import finish_order_counts, redeal_rivals

from stacker.game import apply_action, legal_actions, new_hand

FOUR_PLAYERS = 4
# Moves played before the re-deal, so the hands have uneven counts and cards are on the history.
MOVES_BEFORE_REDEAL = 12
REDEALS = 5
TEST_SEED = 22


def mid_hand_state(rng):
    """A 4-player hand some moves in: every seat plays its first legal action (smallest play)."""
    state = new_hand(FOUR_PLAYERS, rng)
    for move_index in range(MOVES_BEFORE_REDEAL):
        apply_action(state, legal_actions(state)[0])
    return state


# catches: a re-deal that leaks or loses cards (played or own cards dealt to a rival, a card
# dropped or duplicated), changes a card count, touches the seat's own hand or the public state,
# or copies the hands without shuffling them.
def test_redeal_keeps_counts_own_hand_and_card_pool():
    rng = random.Random(TEST_SEED)
    state = mid_hand_state(rng)
    seat = state.turn

    rival_pool = Counter(state.aside)
    for other_seat in range(FOUR_PLAYERS):
        if other_seat != seat:
            rival_pool.update(state.hands[other_seat])

    any_hand_changed = False
    for redeal_index in range(REDEALS):
        redealt = redeal_rivals(state, seat, rng)

        assert redealt.hands[seat] == state.hands[seat]
        assert len(redealt.aside) == len(state.aside)
        new_pool = Counter(redealt.aside)
        for other_seat in range(FOUR_PLAYERS):
            assert len(redealt.hands[other_seat]) == len(state.hands[other_seat])
            if other_seat != seat:
                new_pool.update(redealt.hands[other_seat])
                if redealt.hands[other_seat] != state.hands[other_seat]:
                    any_hand_changed = True
        assert new_pool == rival_pool

        assert redealt.turn == state.turn
        assert redealt.table == state.table
        assert redealt.passed == state.passed
        assert redealt.finish_order == state.finish_order
    assert any_hand_changed


# Rollouts in the last-card test; every one must end the same way for the 1st place.
LAST_CARD_ROLLOUTS = 20


def last_card_state(rng):
    """
    A mid-hand state where the seat to act leads holding one card: plays continue as in
    mid_hand_state until a seat leads, then that seat's hand is cut to its lowest card and the
    rest go to the aside (so the card pool stays whole).
    """
    state = mid_hand_state(rng)
    while state.table is not None:
        apply_action(state, legal_actions(state)[0])
    seat = state.turn
    state.aside.extend(state.hands[seat][1:])
    state.hands[seat] = state.hands[seat][:1]
    return state


# catches: a rollout that drops the move (the leader would not go out first), or one that
# plays on without the move in the history the agents read (the net would see a wrong past).
def test_last_card_goes_out_first_and_history_holds_the_move():
    rng = random.Random(TEST_SEED)
    state = last_card_state(rng)
    seat = state.turn
    move = legal_actions(state)[0]
    real_trace = [("before", "real history")]

    # Every agent plays its first legal action and records the history it was shown.
    histories_seen = []

    def recording_agent(observation, actions, agent_rng):
        histories_seen.append(observation.history)
        return actions[0]

    seat_agents = [recording_agent] * FOUR_PLAYERS
    counts = finish_order_counts(state, real_trace, move, seat_agents, rng, LAST_CARD_ROLLOUTS)

    assert sum(counts.values()) == LAST_CARD_ROLLOUTS
    for first_seat, second_seat in counts:
        assert first_seat == seat
    for history in histories_seen:
        assert history[0] == ("before", "real history")
        assert history[1] == (seat, move)
