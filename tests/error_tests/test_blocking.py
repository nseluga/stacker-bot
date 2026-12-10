"""Tests for scripts/error_tests/blocking.py (T2, stage plan `specialist_analysis`, stage 4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.blocking import is_likely_second


# catches: the nearest rival counted against the seat. Seat 0 has 5; the nearest rival has 1, the
# others 6 and 7: seat 0 is the favorite for second. With a third seat at 4 it is not.
def test_likely_second_skips_only_the_nearest_rival():
    row = {"seat": 0, "own_cards_left": 5, "cards_left_0": 5, "cards_left_1": 1, "cards_left_2": 6, "cards_left_3": 7}
    assert is_likely_second(row)
    row["cards_left_3"] = 4
    assert not is_likely_second(row)
