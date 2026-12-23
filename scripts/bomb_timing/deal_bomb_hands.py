"""
Deals the hands for the bomb check (stage plan `bomb_timing`, piece B1): dev deals in which the tested
seat was dealt four of a kind, the only bomb in a one-deck game.

Only about 1 deal in 29 has one, so playing every deal would spend nearly all the games on hands where
a rule about bombs changes nothing.
"""

from error_tests.common import quad_ranks
from evaluate_agents import select_deals

from stacker.cards import deal_from_order

FOUR_PLAYERS = 4
# Shuffles drawn at first. 4,000 bomb hands take about 115,000, so this doubles a few times.
FIRST_SHUFFLES = 1000
GROWTH = 2


def deal_bomb_hands(count, seed):
    """
    The first count dev deals of a seed whose tested seat holds four of a kind.
    count: int, at least 1. seed: a dev deal seed (select_deals refuses a test seed).
    Returns a list of (deal_index, deck_order). deal_index is the deal's place among all the seed's
      shuffles, so mixed_field_seats seats the tested player in the seat checked here.

    The tested seat is deal_index mod 4, fixed before the cards are looked at. Moving the player to
    whichever seat has the bomb would count a deal with two bombs only once, and so tilt the sample.
    """
    shuffles = FIRST_SHUFFLES
    while True:
        # The first k deals of a seed are the same for any number of shuffles, so drawing more only adds.
        deck_orders = select_deals(FOUR_PLAYERS, shuffles, seed, confirm=False)
        bomb_hands = []
        for deal_index, deck_order in enumerate(deck_orders):
            tested_seat = deal_index % FOUR_PLAYERS
            tested_hand = deal_from_order(deck_order, FOUR_PLAYERS).hands[tested_seat]
            if len(quad_ranks(tested_hand)) > 0:
                bomb_hands.append((deal_index, deck_order))
                if len(bomb_hands) == count:
                    return bomb_hands
        shuffles = shuffles * GROWTH
