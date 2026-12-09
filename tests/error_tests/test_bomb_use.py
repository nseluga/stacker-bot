"""Tests for scripts/error_tests/bomb_use.py (T3, stage plan `specialist_analysis`, stage 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.bomb_use import BOMBED_SET, BOMBED_SINGLE_TWO, bombed_target

from stacker.cards import parse_cards
from stacker.moves import Play
from stacker.patterns import classify

ONE_DECK = 1


def lead(text):
    """The Play of leading the cards in text, one deck."""
    cards = parse_cards(text)
    return Play(tuple(cards), classify(cards, ONE_DECK, True))


# catches: the target read from the bomb instead of the play on the table, or a 2 not split out.
def test_bombed_target_splits_single_two_from_sets():
    assert bombed_target(lead("2s")) == BOMBED_SINGLE_TWO
    assert bombed_target(lead("9s 9c")) == BOMBED_SET
