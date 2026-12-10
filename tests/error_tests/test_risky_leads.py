"""Tests for scripts/error_tests/risky_leads.py (T1, stage plan `specialist_analysis`, stage 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.risky_leads import lead_safety

from stacker.cards import parse_cards
from stacker.moves import Play
from stacker.patterns import classify

ONE_DECK = 1


def lead(text):
    """The Play of leading the cards in text, one deck."""
    cards = parse_cards(text)
    return Play(tuple(cards), classify(cards, ONE_DECK, True))


# catches: beaters counted the wrong way round (cards below the single). Only the unseen 2♥ beats a
# 2♦ single; the 3♠ and K♣ are below it, and no rank is held 4 times unseen.
def test_lead_safety_counts_one_beater_for_two_of_diamonds():
    hand = parse_cards("2d 4s 4c")
    unseen = parse_cards("2h 3s Kc")
    actions = [lead("2d"), lead("4s"), lead("4c"), lead("4s 4c")]
    safety = lead_safety(hand, unseen, ONE_DECK, actions, lead("2d"))
    assert safety["single_beaters"] == 1
    assert not safety["unseen_quad"]
    # The pair of 4s is safe: the unseen cards hold no pair and no bomb.
    assert safety["safe_leads"] == ["4♠ 4♣"]
