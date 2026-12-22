"""Tests for scripts/mistake_replay/compare_warm_ups.py (stage plan `mistake_replay`, "Warm-up arms")."""

import pathlib
import random
import sys

import pytest

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from mistake_replay.compare_warm_ups import count_chains, paired_difference, pick_warm_up, weighted_share

NUM_CHAINS = 4
NUM_DEALS = 3


def saved_position(deal, turn_index, weight, deals_from_chain):
    """A saved record with only what the reader may use. deals_from_chain: matching deals of each chain."""
    chains = []
    for chain in range(len(deals_from_chain)):
        chains.extend([chain] * deals_from_chain[chain])
    return {"home_table": "home-self", "deal": deal, "turn_index": turn_index, "weight": weight,
            "unseen_cards": 30, "chains": chains}


def count_all(records):
    """count_chains of each record."""
    positions = []
    for record in records:
        positions.append(count_chains(record, NUM_CHAINS))
    return positions


# The same three positions under two warm-ups; deal 2 has none. Good chains (4 or more deals) out of 4:
# plain 2, 0, 4 and arm 3, 4, 3, with weights 1, 5, 2.
PLAIN_RECORDS = [
    saved_position(0, 5, 1.0, [8, 4, 3, 0]),
    saved_position(0, 9, 5.0, [0, 0, 0, 0]),
    saved_position(1, 7, 2.0, [8, 8, 8, 8]),
]
ARM_RECORDS = [
    saved_position(0, 5, 1.0, [4, 4, 4, 3]),
    saved_position(0, 9, 5.0, [8, 8, 8, 8]),
    saved_position(1, 7, 2.0, [8, 8, 8, 0]),
]


# catches: weights ignored, a chain with too few deals counted, a chain with none left out of the total, a
# subtraction the wrong way round, or a deal without positions dropped from the average.
def test_shares_match_a_table_worked_by_hand():
    plain = count_all(PLAIN_RECORDS)
    arm = count_all(ARM_RECORDS)
    # Plain: (1 * 2/4 + 5 * 0 + 2 * 1) / 8. Arm: (1 * 3/4 + 5 * 1 + 2 * 3/4) / 8.
    assert weighted_share(plain, "chain_share") == pytest.approx(2.5 / 8)
    assert weighted_share(arm, "chain_share") == pytest.approx(7.25 / 8)
    # Usable needs 3 good chains of 4: only the last position under plain, all three under the arm.
    assert weighted_share(plain, "usable") == pytest.approx(2 / 8)
    assert weighted_share(arm, "usable") == pytest.approx(1.0)

    difference = paired_difference(plain, arm, NUM_DEALS, random.Random(0))
    assert difference["mean"] == pytest.approx(4.75 / 8)
    # Resampling whole deals: a draw of deal 1 alone gives its loss of 2 * 1/4, three times over, and a draw of
    # deal 0 alone its gain of 1/4 + 5. Each is 1 draw in 27, more than the 2.5% cut off at each end.
    assert difference["low"] == pytest.approx(-0.5 / (8 / NUM_DEALS))
    assert difference["high"] == pytest.approx(5.25 / (8 / NUM_DEALS))


# catches: runs compared position by position although they hold different ones.
def test_runs_with_different_positions_are_refused():
    plain = count_all(PLAIN_RECORDS)
    other_turn = count_all([ARM_RECORDS[0], saved_position(0, 11, 5.0, [8, 8, 8, 8]), ARM_RECORDS[2]])
    for arm in (other_turn, count_all(ARM_RECORDS[:2])):
        with pytest.raises(ValueError):
            paired_difference(plain, arm, NUM_DEALS, random.Random(0))


# catches: a failing arm picked because its usable share is highest, or the wrong one of two that pass; an arm
# with fewer usable positions than the control passing; `plain` kept when the control is another warm-up.
def test_only_a_passing_arm_is_picked():
    arms = {
        "fails": {"usable_share": 0.9, "difference": {"low": 0.0}},
        "passes": {"usable_share": 0.7, "difference": {"low": 0.01}},
        "passes-better": {"usable_share": 0.8, "difference": {"low": 0.02}},
        "passes-worse": {"usable_share": 0.6, "difference": {"low": 0.3}},
    }
    assert pick_warm_up(arms, "aimed", 0.5) == "passes-better"
    assert pick_warm_up({"fails": arms["fails"]}, "aimed", 0.5) == "aimed"
    # The same usable share as the control is enough; a lower one is not.
    assert pick_warm_up({"passes": arms["passes"]}, "aimed", 0.7) == "passes"
    assert pick_warm_up({"passes": arms["passes"]}, "aimed", 0.71) == "aimed"
