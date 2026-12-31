"""
Tests for the transformer generalist (stage plan generalist_explore, section 3).

Every test runs on decisions from real dealt hands in all six configs, because table size, deck
count and hand length change which parts of the state are used.

Card facts: sort_cards' answer, turned back into cards, equals what the game itself says.
"""

import random

import pytest
import torch

from stacker.cards import CONFIGS, GOOD_DECK, build_deck
from stacker.encode import encode_state
from stacker.game import PASS, new_hand, play_out
from stacker.transformer_net import (
    CARD_MINE,
    CARD_PLAYED,
    CARD_UNSEEN,
    NO_OWNER,
    sort_cards,
)

# Dev seed for dealing hands and creating nets (rule 2: seeds >= 10 outside confirm runs).
DEV_SEED = 10
# Card grid sizes, written out here so a wrong layout in the code cannot also be in the test.
CARDS_PER_DECK = 52
CARDS_PER_SUIT = 13


def real_observations(num_players):
    """
    Plays one dev hand with random legal actions.
    Returns the Observation of every decision, in play order.
    """
    observations = []

    def recording_agent(observation, actions, rng):
        observations.append(observation)
        return rng.choice(actions)

    rng = random.Random(DEV_SEED)
    state = new_hand(num_players, rng)
    play_out(state, [recording_agent] * num_players, rng)
    return observations


def card_facts_from_game(observation):
    """
    Works out every card's facts from the game's own records, without encode.py.
    Returns a dict: Card -> (kind, owner slot, on the table now), one entry per card in the game.
    """
    num_players = len(observation.cards_left)

    # Start with every card unseen, then overwrite the ones I hold and the ones I saw played.
    facts = {}
    for card in build_deck(observation.num_decks):
        facts[card] = (CARD_UNSEEN, NO_OWNER, False)
    for card in observation.hand:
        facts[card] = (CARD_MINE, 0, False)
    for seat, action in observation.history:
        if action != PASS:
            for card in action.cards:
                slot = (seat - observation.seat) % num_players
                facts[card] = (CARD_PLAYED, slot, False)

    # The cards on the table were played too, so only their last fact changes.
    if observation.table is not None:
        for card in observation.table.cards:
            kind, slot, _ = facts[card]
            facts[card] = (kind, slot, True)
    return facts


def card_position(card):
    """Returns the card's column in the encoded card grid: good deck first, then suit, then rank."""
    position = card.suit * CARDS_PER_SUIT + card.rank
    if card.deck == GOOD_DECK:
        return position
    else:
        return CARDS_PER_DECK + position


@pytest.mark.parametrize("num_players", sorted(CONFIGS))
def test_sort_cards_matches_the_real_game(num_players):
    """
    catches: a wrong slice of the state, swapped decks, an owner off by one slot, my own played
    cards missing or given to someone else, bad-deck cards marked real in a 1-deck game.
    """
    observations = real_observations(num_players)
    states = []
    for observation in observations:
        states.append(torch.from_numpy(encode_state(observation)))
    exists, kind, owner, on_table = sort_cards(torch.stack(states))

    for row, observation in enumerate(observations):
        expected_facts = card_facts_from_game(observation)
        # Same number of real cards, so together with the loop below no extra card is marked real.
        assert exists[row].sum() == len(expected_facts)
        for card, expected in expected_facts.items():
            column = card_position(card)
            assert exists[row, column]
            found = (
                kind[row, column].item(),
                owner[row, column].item(),
                on_table[row, column].item(),
            )
            assert found == expected, f"decision {row}, card {card}"
