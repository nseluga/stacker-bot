"""Tests for scripts/mistake_replay/compare_rivals.py (stage plan `mistake_replay`, "Check A")."""

import json
import pathlib
import sys

import pytest

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from mistake_replay.compare_rivals import NATE_DECIDES, NO_EXIT, PLAN_EXIT, main, next_step
from mistake_replay.read_mistake_replay import (
    GAIN,
    HELD_OUT_NETS,
    HELD_OUT_NOISY,
    HOME_SELF,
    HOME_STYLES,
    NO_GAIN,
    NO_GAIN_WHERE_READABLE,
    STYLE_SPECIFIC,
    UNCLEAR,
)

CHAINS = 4
DEALS = 4


def saved_choice(home_table, deal, turn_index, gain, flagged=True):
    """
    One saved line where the 2nd move gains `gain` over the net's on every re-deal. gain None: no re-deals,
    so the choice is unreadable.
    """
    chains = []
    values = []
    if gain is not None:
        for chain in range(CHAINS):
            chains.extend([chain] * 4)
        values = [[0.0, gain]] * len(chains)
    weight = 1.0
    if not flagged:
        weight = 10.0
    return {
        "home_table": home_table, "deal": deal, "seat": 0, "turn_index": turn_index, "unseen_cards": 39,
        "flagged": flagged, "weight": weight, "moves": ["PASS", "3♦"], "top_index": 0, "real_values": [0.0, 1.0],
        "chains": chains, "different_deals": len(chains),
        "values": {home_table: values, HELD_OUT_NETS: values, HELD_OUT_NOISY: values},
    }


def write_run(raw_dir, name, deals, choices, **settings):
    """Saves a made-up run with these choices."""
    with open(raw_dir / (name + ".jsonl"), "w") as raw_file:
        for choice in choices:
            raw_file.write(json.dumps(choice) + "\n")
    run_config = {
        "tested_net": "net", "deals": deals, "seed": 44, "chains": CHAINS, "deals_per_chain": 4,
        "warm_up_swaps": 200, "spacing_swaps": 50, "warm_up": "plain", "keep_rate": 0.1,
    }
    run_config.update(settings)
    (raw_dir / (name + ".json")).write_text(json.dumps(run_config))


def compare(raw_dir):
    """Runs the reader on the runs "six" and "known" and returns its saved summary."""
    output_path = main(["--run", "six", "--known", "known", "--raw-dir", str(raw_dir), "--output-dir", str(raw_dir)])
    return json.loads(output_path.read_text())


# catches: choices paired in file order, step 1's unflagged choices or later deals counted, deals without a gain
# left out of the average, or an unreadable choice not counted as 0. Worked by hand over 4 deals, of which
# deal 1 has no choice.
def test_comparison_matches_a_hand_worked_table(tmp_path):
    write_run(tmp_path, "six", DEALS, [
        saved_choice(HOME_SELF, 0, 5, 1.0),
        saved_choice(HOME_SELF, 0, 9, 0.5),
        saved_choice(HOME_STYLES, 2, 5, None),
        saved_choice(HOME_STYLES, 3, 5, 0.5),
    ], rivals="six", flagged_only=True)
    # The same choices in another order, with extra ones that must be left out.
    write_run(tmp_path, "known", 10, [
        saved_choice(HOME_SELF, 0, 9, 2.0),
        saved_choice(HOME_SELF, 0, 7, 8.0, flagged=False),
        saved_choice(HOME_SELF, 0, 5, 1.0),
        saved_choice(HOME_STYLES, 3, 5, 1.5),
        saved_choice(HOME_STYLES, 2, 5, 3.0),
        saved_choice(HOME_STYLES, 7, 5, 4.0),
    ])
    summary = compare(tmp_path)

    # Each gain counts half, since it is made at one of the two home tables.
    assert summary["recoverable_points_per_hand"]["mean"] == pytest.approx((0.75 + 0.0 + 0.0 + 0.25) / DEALS)
    assert summary["readable_share"] == 0.75
    all_choices = summary["comparisons"]["all_choices"]
    assert all_choices["known_gain"]["mean"] == pytest.approx((1.5 + 0.0 + 1.5 + 0.75) / DEALS)
    assert all_choices["difference"]["mean"] == pytest.approx((-0.75 + 0.0 - 1.5 - 0.5) / DEALS)
    readable_in_both = summary["comparisons"]["readable_in_both"]
    assert readable_in_both["choices"] == 3
    assert readable_in_both["difference"]["mean"] == pytest.approx((-0.75 - 0.5) / DEALS)


# catches: two runs compared although they do not hold the same choices, or differ in another setting too.
def test_runs_that_cannot_be_paired_are_refused(tmp_path):
    write_run(tmp_path, "six", DEALS, [saved_choice(HOME_SELF, 0, 5, 1.0)], rivals="six", flagged_only=True)
    write_run(tmp_path, "known", DEALS, [saved_choice(HOME_SELF, 0, 6, 1.0)])
    with pytest.raises(ValueError):
        compare(tmp_path)
    write_run(tmp_path, "known", DEALS, [saved_choice(HOME_SELF, 0, 5, 1.0)], seed=45)
    with pytest.raises(SystemExit):
        compare(tmp_path)


# catches: a reading sent to the wrong next step.
def test_next_step_follows_the_rule():
    assert next_step(GAIN) == PLAN_EXIT
    assert next_step(NO_GAIN) == NO_EXIT
    for reading in (STYLE_SPECIFIC, NO_GAIN_WHERE_READABLE, UNCLEAR):
        assert next_step(reading) == NATE_DECIDES
