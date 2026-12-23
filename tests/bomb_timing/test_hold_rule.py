"""Tests for bomb_timing.hold_rule (stage plan `bomb_timing`, piece B2)."""

import pathlib
import random
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from bomb_timing.hold_rule import (
    BOMBED, BROKE_UP, HELD, allowed_moves, always_bomb_agent, closest_rival_cards, holding_agent, move_kind,
)

from stacker.cards import Card
from stacker.game import PASS, HandState, legal_actions, observe
from stacker.moves import Play
from stacker.patterns import classify

SUITS = 4
ONE_DECK = 1
FOUR_RANK = 5
RNG_SEED = 3


def cards_of(rank, count):
    """The first count cards of a rank."""
    cards = []
    for suit in range(count):
        cards.append(Card(rank, suit))
    return cards


def position(own_cards, rival_counts, table_cards=None):
    """
    Seat 0 to act, holding own_cards. rival_counts: cards held by seats 1 to 3 (the rule only counts them).
    table_cards: what seat 3 just played, or None when seat 0 leads.
    Returns (observation, legal actions).
    """
    hands = [sorted(own_cards)]
    for count in rival_counts:
        hands.append([Card(0, 0)] * count)
    state = HandState(hands, ONE_DECK, 0, None, [])
    if table_cards is not None:
        state.table = Play(tuple(table_cards), classify(table_cards, ONE_DECK, False))
        state.table_seat = 3
    return observe(state, []), legal_actions(state)


def kinds_allowed(observation, actions, card_limit, keep_four):
    """The set of move kinds among the moves the rule leaves open."""
    kinds = set()
    for index in allowed_moves(observation, actions, card_limit, keep_four):
        kinds.add(move_kind(observation.hand, actions[index]))
    return kinds


# catches: a wrong card count. The limit must look at the closest rival still in (a rival who is out has 0
# cards), and at the player's own cards after the bomb, not before it. Each limit is tried on both sides.
def test_the_card_limits():
    # Four 8s and six other cards: 6 are left after the bomb. Seat 1 is out.
    own_cards = cards_of(FOUR_RANK, SUITS) + cards_of(0, 2) + cards_of(2, 2) + cards_of(9, 2)
    observation, actions = position(own_cards, [0, 5, 9])
    assert closest_rival_cards(observation) == 5
    assert kinds_allowed(observation, actions, 4, True) == {HELD}
    assert kinds_allowed(observation, actions, 4, False) == {HELD, BROKE_UP}
    assert kinds_allowed(observation, actions, 5, True) == {HELD, BROKE_UP, BOMBED}

    # The rivals are far from done, so only the player's own 6 remaining cards count.
    observation, actions = position(own_cards, [9, 9, 9])
    assert BOMBED not in kinds_allowed(observation, actions, 5, True)
    assert BOMBED in kinds_allowed(observation, actions, 6, True)


# catches: a finishing bomb blocked, and a rule that leaves no legal move.
def test_the_player_can_always_move_and_finish():
    # Only the four is left. Bombing wins; breaking it up does not.
    observation, actions = position(cards_of(FOUR_RANK, SUITS), [9, 9, 9])
    allowed = allowed_moves(observation, actions, 0, True)
    assert len(allowed) == 1
    assert actions[allowed[0]].cards == tuple(cards_of(FOUR_RANK, SUITS))

    # Two fours and the lead: every play uses one of them, so nothing may be blocked.
    observation, actions = position(cards_of(FOUR_RANK, SUITS) + cards_of(9, SUITS), [9, 9, 9])
    assert allowed_moves(observation, actions, 2, True) == list(range(len(actions)))


# catches: a rule that changes moves it allows, picks a forbidden or low-Q move, or skips the normal
# agent's random draw (which would give the other players different luck than in the normal game).
def test_the_agents_step_in_only_when_they_must():
    own_cards = cards_of(FOUR_RANK, SUITS) + cards_of(0, 2) + cards_of(2, 2) + cards_of(9, 2)
    observation, actions = position(own_cards, [9, 9, 9], table_cards=[Card(1, 0)])
    bomb_index = None
    for index, action in enumerate(actions):
        if move_kind(observation.hand, action) == BOMBED:
            bomb_index = index
    pass_index = actions.index(PASS)
    wanted_index = actions.index(Play((Card(9, 1),), classify([Card(9, 1)], ONE_DECK, False)))

    def q_scorer(observation, actions):
        q_values = [0.0] * len(actions)
        q_values[bomb_index] = 3.0
        q_values[wanted_index] = 2.0
        return q_values

    def agent_playing(index):
        def agent(observation, actions, rng):
            rng.random()
            return actions[index]
        return agent

    expected_rng = random.Random(RNG_SEED)
    expected_rng.random()
    # (the rule's agent, the move that must come out)
    cases = [
        (lambda *turn: holding_agent(agent_playing(bomb_index), q_scorer, 2, True, *turn), wanted_index),
        (lambda *turn: holding_agent(agent_playing(pass_index), q_scorer, 2, True, *turn), pass_index),
        (lambda *turn: always_bomb_agent(agent_playing(pass_index), q_scorer, *turn), bomb_index),
    ]
    for agent, expected_index in cases:
        rng = random.Random(RNG_SEED)
        assert agent(observation, actions, rng) == actions[expected_index]
        assert rng.getstate() == expected_rng.getstate()
