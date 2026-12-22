"""Tests for mistake_replay.find_positions: which choices are kept, and what each one stands for."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from mistake_replay.find_positions import find_positions  # noqa: E402

SAMPLING_SEED = 5


def choice_row(turn_index, chosen_index, playout_values):
    """The fields of a move_playout_values row that find_positions reads, plus turn_index to name it."""
    return {"turn_index": turn_index, "chosen_index": chosen_index, "playout_values": playout_values}


# catches: comparing against the wrong move (the first listed, not the one played), counting a tie as
# a miss, or tripping on the None of a move that was not played out.
def test_flags_only_choices_where_another_move_scored_more():
    rows = [
        choice_row(0, 1, [2, 0, None]),  # miss: move 0 scored 2, the net's move scored 0
        choice_row(1, 1, [1, 1, 0]),  # tie for best
        choice_row(2, 2, [None, 0, 2]),  # the other move is worse; the net's move is not listed first
        choice_row(3, 0, [0, None, None, 1]),  # miss, past the skipped moves
    ]
    # keep_rate 1 keeps every choice, so each flag can be read.
    kept_rows = find_positions(rows, random.Random(SAMPLING_SEED), keep_rate=1.0)
    flags = []
    for row in kept_rows:
        flags.append(row["flagged"])
    assert flags == [True, False, False, True]


# catches: wrong weights (flagged choices weighted up too, unflagged ones left at 1) or a flagged choice
# being dropped: either way the weighted counts stop matching the real ones.
def test_weighted_counts_match_the_true_counts():
    flagged_count = 4
    unflagged_count = 16
    keep_rate = 0.25
    draws = 4000
    rows = []
    for turn_index in range(flagged_count):
        rows.append(choice_row(turn_index, 0, [0, 1]))
    for turn_index in range(flagged_count, flagged_count + unflagged_count):
        rows.append(choice_row(turn_index, 0, [1, 0]))

    rng = random.Random(SAMPLING_SEED)
    unflagged_weight = 0.0
    for _ in range(draws):
        flagged_weight = 0.0
        for row in find_positions(rows, rng, keep_rate):
            if row["flagged"]:
                flagged_weight += row["weight"]
            else:
                unflagged_weight += row["weight"]
        # Flagged choices are never sampled, so their count is exact on every draw.
        assert flagged_weight == flagged_count

    # One draw's unflagged count has SD sqrt(16 * 3) = 6.9, so the mean of 4000 has SD 0.11:
    # 0.5 is over 4 SDs of luck and far below any wrong weight's error.
    assert unflagged_weight / draws == pytest.approx(unflagged_count, abs=0.5)
