"""
Tests for the transformer generalist (stage plan generalist_explore, section 3).

Every test runs on decisions from real dealt hands in all six configs, because table size, deck
count and hand length change which parts of the state are used.

Card facts: sort_cards' answer, turned back into cards, equals what the game itself says.
Seat and table facts: sort_seats_and_table's numbers equal the game's own records, seat by seat.
"""

import random

import pytest
import torch

from stacker.cards import CONFIGS, GOOD_DECK, build_deck
from stacker.encode import encode_state
from stacker.game import PASS, new_hand, play_out
from stacker.patterns import BOMB, RUN, SET
from stacker.transformer_net import (
    CARD_MINE,
    CARD_PLAYED,
    CARD_UNSEEN,
    NO_OWNER,
    sort_cards,
    sort_seats_and_table,
)

# Dev seed for dealing hands and creating nets (rule 2: seeds >= 10 outside confirm runs).
DEV_SEED = 10
# Card grid sizes, written out here so a wrong layout in the code cannot also be in the test.
CARDS_PER_DECK = 52
CARDS_PER_SUIT = 13

# Hands dealt per config for the seat and table test. Random play makes few bombs: with this seed
# the first one in 8p2d comes in hand 29.
SEAT_TEST_HANDS = 30
# Where each fact starts in a seat row (21 numbers) and in the table row (40 numbers), written
# out from the spec for the same reason as the card grid sizes.
SEAT_SLOTS = 8
SEAT_ROW_SIZE = 21
SEAT_PASSED_COLUMN = 18
SEAT_FINISHED_COLUMN = 19
SEAT_OWNS_TABLE_COLUMN = 20
TABLE_ROW_SIZE = 40
TABLE_DECKS_START = 6
TABLE_BOMBS_START = 8
TABLE_LEADING_COLUMN = 15
TABLE_KIND_START = 16
TABLE_GROUP_START = 19
TABLE_SPAN_START = 27
FEWEST_PLAYERS = 3
MOST_BOMBS_COUNTED = 6


def real_observations(num_players, num_hands=1):
    """
    Plays num_hands dev hands with random legal actions.
    Returns the Observation of every decision, in play order.
    """
    observations = []

    def recording_agent(observation, actions, rng):
        observations.append(observation)
        return rng.choice(actions)

    rng = random.Random(DEV_SEED)
    for _ in range(num_hands):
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


def seat_facts_from_game(observation):
    """
    Writes the seat rows by hand from the game's own records.
    Returns (rows float [8, 21], real bool [8]); row k is the player k turns after me.
    """
    num_players = len(observation.cards_left)
    rows = torch.zeros(SEAT_SLOTS, SEAT_ROW_SIZE)
    real = torch.zeros(SEAT_SLOTS, dtype=torch.bool)
    for slot in range(num_players):
        seat = (observation.seat + slot) % num_players
        real[slot] = True
        rows[slot, observation.cards_left[seat]] = 1.0
        rows[slot, SEAT_PASSED_COLUMN] = float(observation.passed[seat])
        rows[slot, SEAT_FINISHED_COLUMN] = float(seat in observation.finish_order)
        rows[slot, SEAT_OWNS_TABLE_COLUMN] = float(seat == observation.table_seat)
    return rows, real


def table_facts_from_game(observation):
    """Writes the table row, float [40], by hand from the game's own records."""
    row = torch.zeros(TABLE_ROW_SIZE)
    row[len(observation.cards_left) - FEWEST_PLAYERS] = 1.0
    row[TABLE_DECKS_START + observation.num_decks - 1] = 1.0
    row[TABLE_BOMBS_START + min(bombs_played(observation), MOST_BOMBS_COUNTED)] = 1.0

    # With nothing on the table I lead, and there is no play to describe.
    if observation.table is None:
        row[TABLE_LEADING_COLUMN] = 1.0
    else:
        pattern = observation.table.pattern
        row[TABLE_KIND_START + (SET, RUN, BOMB).index(pattern.kind)] = 1.0
        row[TABLE_GROUP_START + pattern.group_size - 1] = 1.0
        row[TABLE_SPAN_START + pattern.num_ranks - 1] = 1.0
    return row


def bombs_played(observation):
    """Returns how many bombs have been played so far this hand."""
    count = 0
    for _, action in observation.history:
        if action != PASS and action.pattern.kind == BOMB:
            count += 1
    return count


@pytest.mark.parametrize("num_players", sorted(CONFIGS))
def test_sort_seats_and_table_matches_the_real_game(num_players):
    """
    catches: a wrong slice of the state, facts joined in the wrong order, seats in the wrong
    order, an empty seat marked real, a finished player marked empty.
    """
    observations = real_observations(num_players, SEAT_TEST_HANDS)
    states = []
    for observation in observations:
        states.append(torch.from_numpy(encode_state(observation)))
    seat_facts, is_real_seat, table_facts = sort_seats_and_table(torch.stack(states))

    # Which facts came up in these hands. One that never came up would be all 0 and untested.
    seen = set()
    for row, observation in enumerate(observations):
        expected_seats, expected_real = seat_facts_from_game(observation)
        assert torch.equal(seat_facts[row], expected_seats), f"decision {row}"
        assert torch.equal(is_real_seat[row], expected_real), f"decision {row}"
        assert torch.equal(table_facts[row], table_facts_from_game(observation)), f"decision {row}"

        if any(observation.passed):
            seen.add("pass")
        if len(observation.finish_order) > 0:
            seen.add("finished player")
        if bombs_played(observation) > 0:
            seen.add("bomb")
        if observation.table is None:
            seen.add("lead")
    assert seen == {"pass", "finished player", "bomb", "lead"}
