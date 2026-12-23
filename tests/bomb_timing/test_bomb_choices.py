"""Tests for bomb_timing.bomb_choices (stage plan `bomb_timing`, piece B3)."""

import pathlib
import random
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from bomb_timing.bomb_choices import OPENED_ROUND, other_move_index, play_and_compare
from bomb_timing.deal_bomb_hands import deal_bomb_hands
from bomb_timing.hold_rule import BOMBED, BROKE_UP, HELD, move_kind
from error_tests.common import quad_ranks

from stacker.agents import greedy_agent, random_agent
from stacker.cards import deal_from_order
from stacker.decision_table import replay_moves
from stacker.game import HandState, apply_action, legal_actions, observe, play_out

FOUR_PLAYERS = 4
ONE_DECK = 1
DEV_SEED = 22
BOMB_HANDS = 40


def fresh_state(deck_order):
    """The start of one deal."""
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    return HandState(dealt.hands, ONE_DECK, dealt.leader_seat, dealt.opening_card, dealt.aside)


def later_is_better(observation, actions):
    """A fixed ranking for the tests: the last listed move is best."""
    return list(range(len(actions)))


# catches: the wrong kind of move compared (a bomb with a second bomb, breaking up with a bomb).
def test_each_kind_is_compared_with_the_right_one():
    kinds = [HELD, BROKE_UP, HELD, BOMBED, BOMBED]
    q_values = [0.1, 0.5, 0.2, 0.9, 0.8]
    assert other_move_index(kinds, q_values, 4) == 1
    assert other_move_index(kinds, q_values, 1) == 2
    assert other_move_index(kinds, q_values, 0) == 3
    assert other_move_index([HELD, HELD], [0.1, 0.2], 0) is None


# catches: the gap's sign flipped, the wrong seat's points, a shifted rng, or a game changed by the
# comparing. Each recorded choice is found again in the finished game, and both moves are replayed there.
def test_gaps_equal_both_moves_replayed():
    gaps_seen = set()
    landings_seen = set()
    for deal_index, deck_order in deal_bomb_hands(BOMB_HANDS, DEV_SEED):
        tested_seat = deal_index % FOUR_PLAYERS
        # The random players draw from the rng, so a shifted rng changes the game.
        seat_agents = [random_agent] * FOUR_PLAYERS
        seat_agents[tested_seat] = greedy_agent
        seat_points, choices = play_and_compare(
            fresh_state(deck_order), seat_agents, tested_seat, later_is_better, random.Random(deal_index))
        plain_trace, plain_points = play_out(fresh_state(deck_order), seat_agents, random.Random(deal_index))
        assert seat_points == plain_points

        choice_at = {}
        for choice in choices:
            choice_at[choice["turn_index"]] = choice
        state = fresh_state(deck_order)
        rng = random.Random(deal_index)
        for turn_index, (seat, action) in enumerate(plain_trace):
            actions = legal_actions(state)
            observation = observe(state, plain_trace[:turn_index])
            seat_agents[seat](observation, actions, rng)
            if turn_index in choice_at:
                choice = choice_at[turn_index]
                assert seat == tested_seat and len(quad_ranks(observation.hand)) > 0
                kinds = []
                for candidate in actions:
                    kinds.append(move_kind(observation.hand, candidate))
                assert choice["kind"] == move_kind(observation.hand, action)
                other_index = other_move_index(kinds, later_is_better(observation, actions), actions.index(action))
                own_value, other_value = replay_moves(
                    state, plain_trace[:turn_index], [action, actions[other_index]], seat_agents, rng)
                assert choice["gap"] == other_value - own_value
                gaps_seen.add(choice["gap"])
                if choice["kind"] == BOMBED:
                    assert (choice["landed_on"] == OPENED_ROUND) == (state.table is None)
                    landings_seen.add(choice["landed_on"])
            apply_action(state, action)
    # Without gaps on both sides of 0 a flipped sign could pass.
    assert min(gaps_seen) < 0 < max(gaps_seen)
    assert len(landings_seen) > 0
