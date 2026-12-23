"""Tests for bomb_timing.deal_bomb_hands (stage plan `bomb_timing`, piece B1)."""

import pathlib
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from bomb_timing.deal_bomb_hands import FIRST_SHUFFLES, deal_bomb_hands
from bomb_timing.run_bomb_timing import TEST_SEED, TUNE_SEED
from error_tests.common import quad_ranks
from evaluate_agents import select_deals
from oracle_arms.run_weighted_guess import mixed_field_seats

from stacker.cards import deal_from_order

FOUR_PLAYERS = 4
# More than the first 1,000 shuffles hold (about 35), so the search has to draw more.
BOMB_HANDS = 60


# catches: the four in another seat than the one v0.1 plays, a deal skipped or renumbered. The tested seat
# comes from the seating function the games use, and the list is rebuilt from every shuffle in turn.
def test_the_tested_seat_holds_the_four():
    bomb_hands = deal_bomb_hands(BOMB_HANDS, TUNE_SEED)
    last_deal_index = bomb_hands[-1][0]
    assert last_deal_index > FIRST_SHUFFLES

    expected = []
    deck_orders = select_deals(FOUR_PLAYERS, last_deal_index + 1, TUNE_SEED, confirm=False)
    for deal_index, deck_order in enumerate(deck_orders):
        seats, tested_seat = mixed_field_seats(deal_index, "tested", ["a", "b", "c"])
        assert seats[tested_seat] == "tested"
        if len(quad_ranks(deal_from_order(deck_order, FOUR_PLAYERS).hands[tested_seat])) > 0:
            expected.append((deal_index, deck_order))
    assert bomb_hands == expected


# catches: tune and test hands drawn from the same shuffles, which would let the picked rule's luck through.
def test_the_two_sets_share_no_deal():
    tune_decks = set()
    for deal_index, deck_order in deal_bomb_hands(BOMB_HANDS, TUNE_SEED):
        tune_decks.add(tuple(deck_order))
    for deal_index, deck_order in deal_bomb_hands(BOMB_HANDS, TEST_SEED):
        assert tuple(deck_order) not in tune_decks
