"""Tests of the pilot's reading rule (scripts/read_generalist_pilot.py), on hand-made score files."""

import csv
import sys
from pathlib import Path

import pytest

# The tested script lives in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import read_generalist_pilot as reading

NUM_DEALS = 40
CONFIG_NAMES = ("3p1d", "4p1d", "5p1d", "6p2d", "7p2d", "8p2d")
CONTROL_SCORE = 0.5
YARDSTICK = "heuristic"
# Rows the rule must not read. Any one of them, averaged in, would change the outcome.
WRONG_SCORE = 50.0


def write_deals(path, scores_by_field_and_checkpoint):
    """Writes a _deals.csv. scores_by_field_and_checkpoint: {(field, checkpoint): score per deal}."""
    with open(path, "w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["checkpoint", "field", "deal_index", "difference"])
        for (field, checkpoint), scores in scores_by_field_and_checkpoint.items():
            for deal_index, score in enumerate(scores):
                rows.writerow([checkpoint, field, deal_index, score])


@pytest.mark.parametrize(
    ("mean_gap", "spread", "outcome"),
    [
        (0.2, 0.1, reading.LEARNS),
        (0.02, 1.0, reading.UNCLEAR),
        (-0.02, 1.0, reading.UNCLEAR),
        (-0.2, 0.1, reading.FAILS),
    ],
)
def test_each_line_of_the_rule_on_hand_made_scores(tmp_path, monkeypatch, mean_gap, spread, outcome):
    """
    Catches: early checkpoints averaged in; another opponent or another deal seed read; 4p1d counted
    among the new configs; the gap's sign flipped; the outcome read off the mean, not the interval; a
    config that got clearly worse left unflagged.
    """
    monkeypatch.setattr(reading, "NUM_DEALS", NUM_DEALS)
    monkeypatch.setattr(reading, "PILOT_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(reading, "CONTROL_RESULTS_DIR", tmp_path)

    for config in CONFIG_NAMES:
        # 4p1d gets clearly worse in every case: it is flagged, and never enters the average.
        config_gap = mean_gap
        if config == "4p1d":
            config_gap = -WRONG_SCORE
        pilot_scores = []
        for deal_index in range(NUM_DEALS):
            # Half the deals sit above the mean and half below, so the interval has a known center.
            if deal_index % 2 == 0:
                pilot_scores.append(CONTROL_SCORE + config_gap + spread)
            else:
                pilot_scores.append(CONTROL_SCORE + config_gap - spread)

        wrong_scores = [WRONG_SCORE] * NUM_DEALS
        pilot_rows = {}
        for checkpoint in (3750, 7500, 11250, 15000):
            pilot_rows[(YARDSTICK, checkpoint)] = wrong_scores
        for checkpoint in (16250, 17500, 18750):
            pilot_rows[(YARDSTICK, checkpoint)] = pilot_scores
            pilot_rows[("greedy", checkpoint)] = wrong_scores
        control_rows = {
            (YARDSTICK, 93750): [CONTROL_SCORE] * NUM_DEALS,
            ("greedy", 93750): [0.0] * NUM_DEALS,
        }
        pilot_name = f"{reading.PILOT_RUN}_eval_dev_n{NUM_DEALS}_seed58_on-{config}"
        control_name = f"{reading.NET_RUN}_eval_dev_n{NUM_DEALS}_seed58_on-{config}"
        write_deals(
            tmp_path / f"{pilot_name}_ckpt3750-7500-11250-15000-16250-17500-18750_deals.csv",
            pilot_rows)
        write_deals(tmp_path / f"{control_name}_ckpt93750_deals.csv", control_rows)

    judgement = reading.judge_pilot(dict.fromkeys(CONFIG_NAMES, YARDSTICK))
    assert judgement["average_gap"]["mean"] == pytest.approx(mean_gap)
    assert judgement["outcome"] == outcome
    if outcome == reading.FAILS:
        assert judgement["flagged"] == list(CONFIG_NAMES)
    else:
        assert judgement["flagged"] == ["4p1d"]
