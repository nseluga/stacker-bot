"""
Tests for scripts/match_aware/read_longer_arms.py (stage plan `specialist_arms`, step 3a, piece 16).
"""

import json
import random
import sys
from pathlib import Path

import pytest

# The tested script lives in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from match_aware import play_matches, read_longer_arms
from match_aware.read_arms import ARM_BLENDS, BOTH_TABLES, CONTROL_RUN, ELO, WINS
from match_aware.read_longer_arms import (
    ARM_RUNS_32M,
    ARM_RUNS_60M,
    CHECKPOINTS_60M,
    CLOSE,
    MATCH_SEED_60M,
    RECHECK,
    TRAIN_TO_120M,
    change_between_tests,
    decide,
)
from test_read_arms import NO_GAPS, NUM_MATCHES, gaps_at, save_result


def test_change_resamples_each_test_on_its_own():
    # catches: 32M and 60M swapped, or match i of one test paired with match i of the other.
    # Both tests have the same ups and downs, and the later one is half a win higher in every match.
    # Paired matches would cancel the ups and downs and leave an interval of no width.
    early_gaps = [-1.0, 1.0] * 200
    late_gaps = [-0.5, 1.5] * 200
    change = change_between_tests(early_gaps, late_gaps, random.Random(0))

    # Each gap is 1 away from its average, so each test's average has variance 1 / 400, and the change
    # has the sum of the two. 1.96 standard deviations each way is the 95% interval.
    expected_half_width = 1.96 * (1 / 400 + 1 / 400) ** 0.5
    assert change["mean"] == 0.5
    assert change["high"] - change["mean"] == pytest.approx(expected_half_width, rel=0.1)
    assert change["mean"] - change["low"] == pytest.approx(expected_half_width, rel=0.1)


def save_both_tests(changed_settings_of_b=None):
    """
    Writes the control's and the three arms' files at 32M and at 60M. In wins, every arm is a quarter
    behind the control at 32M. At 60M B is an eighth behind, E is level, and F is still a quarter behind.
    changed_settings_of_b: wrong entries for the .json files of arm B at 60M.
    """
    save_result(CONTROL_RUN, None, NO_GAPS)
    for arm, run_name in ARM_RUNS_32M.items():
        save_result(run_name, ARM_BLENDS[arm], gaps_at(-0.25, -0.25, 0.0, 0.0))

    # On the 60M deals every net wins half a match more. An arm compared with the control of the wrong
    # test is then off by that half.
    test_60m = {"checkpoints": CHECKPOINTS_60M, "match_seed": MATCH_SEED_60M}
    save_result(CONTROL_RUN, None, gaps_at(0.5, 0.5, 0.0, 0.0), **test_60m)
    save_result(
        ARM_RUNS_60M["B"],
        ARM_BLENDS["B"],
        gaps_at(0.375, 0.375, 0.0, 0.0),
        changed_settings_of_b,
        **test_60m,
    )
    save_result(ARM_RUNS_60M["E"], ARM_BLENDS["E"], gaps_at(0.5, 0.5, 0.0, 0.0), **test_60m)
    save_result(ARM_RUNS_60M["F"], ARM_BLENDS["F"], gaps_at(0.25, 0.25, 0.0, 0.0), **test_60m)


def run_main(tmp_path, monkeypatch):
    """Runs the script on the files under tmp_path and returns what it saved."""
    output_path = tmp_path / "reading.json"
    monkeypatch.setattr(read_longer_arms, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(sys, "argv", ["read_longer_arms", "--matches", str(NUM_MATCHES)])
    read_longer_arms.main()
    return json.loads(output_path.read_text())


def test_reads_both_tests_to_one_outcome(tmp_path, monkeypatch):
    # catches: an arm compared with the control of the other test, or the change read from the wrong
    # files.
    monkeypatch.setattr(play_matches, "RESULTS_DIR", tmp_path)
    save_both_tests()
    reading = run_main(tmp_path, monkeypatch)

    mean_gaps = {}
    mean_changes = {}
    for arm in ARM_RUNS_60M:
        mean_gaps[arm] = reading["gaps"][arm][BOTH_TABLES][WINS]["mean"]
        mean_changes[arm] = reading["wins_change_since_32m"][arm]["mean"]
    assert mean_gaps == {"B": -0.125, "E": 0.0, "F": -0.25}
    assert mean_changes == {"B": 0.125, "E": 0.25, "F": 0.0}
    assert reading["outcome"] == TRAIN_TO_120M
    assert reading["chosen_arms"] == ["E"]


def test_arm_from_another_recipe_is_refused(tmp_path, monkeypatch):
    # catches: an arm trained at win loss weight 0.7 read as one of the arms trained at 1.
    monkeypatch.setattr(play_matches, "RESULTS_DIR", tmp_path)
    save_both_tests(changed_settings_of_b={"win_loss_weight": 0.7})
    with pytest.raises(ValueError, match="win loss weight"):
        run_main(tmp_path, monkeypatch)


CLEARLY_AHEAD = {"mean": 0.02, "low": 0.01, "high": 0.03}
LEVEL = {"mean": 0.0, "low": -0.01, "high": 0.01}
LEVEL_BUT_HIGHER = {"mean": 0.005, "low": -0.005, "high": 0.015}
CLEARLY_BEHIND = {"mean": -0.02, "low": -0.03, "high": -0.01}
CLEARLY_GAINED = {"mean": 0.02, "low": 0.01, "high": 0.03}
UNCLEAR_GAIN = {"mean": 0.005, "low": -0.005, "high": 0.015}


@pytest.mark.parametrize(
    ("wins_and_change", "expected"),
    [
        # B is promising, so it is rechecked although only E clearly gained.
        (
            {
                "B": (CLEARLY_AHEAD, UNCLEAR_GAIN),
                "E": (LEVEL, CLEARLY_GAINED),
                "F": (LEVEL, UNCLEAR_GAIN),
            },
            (RECHECK, ["B"]),
        ),
        # B and E pass rule 2 and E wins more. F wins as much as E but did not clearly gain.
        (
            {
                "B": (LEVEL, CLEARLY_GAINED),
                "E": (LEVEL_BUT_HIGHER, CLEARLY_GAINED),
                "F": (LEVEL_BUT_HIGHER, UNCLEAR_GAIN),
            },
            (TRAIN_TO_120M, ["E"]),
        ),
        # The same two arms with their letters swapped, so the last one read does not win by position.
        (
            {
                "B": (LEVEL_BUT_HIGHER, CLEARLY_GAINED),
                "E": (LEVEL, CLEARLY_GAINED),
                "F": (LEVEL, UNCLEAR_GAIN),
            },
            (TRAIN_TO_120M, ["B"]),
        ),
        # Each arm passes only half of rule 2, or neither half.
        (
            {
                "B": (LEVEL, UNCLEAR_GAIN),
                "E": (CLEARLY_BEHIND, CLEARLY_GAINED),
                "F": (CLEARLY_BEHIND, UNCLEAR_GAIN),
            },
            (CLOSE, []),
        ),
    ],
)
def test_rules_in_order(wins_and_change, expected):
    # catches: rule 2 read before rule 1, an arm going on with only half of rule 2, or an arm with
    # fewer match wins sent to 120M.
    gaps_by_arm = {}
    changes_by_arm = {}
    for arm, (wins, change) in wins_and_change.items():
        gaps_by_arm[arm] = {
            "nets": {WINS: LEVEL},
            "styles": {WINS: LEVEL},
            BOTH_TABLES: {WINS: wins, ELO: LEVEL},
        }
        changes_by_arm[arm] = change
    assert decide(gaps_by_arm, changes_by_arm) == expected
