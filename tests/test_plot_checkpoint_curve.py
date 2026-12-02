"""
Gate for scripts/plot_checkpoint_curve.py (stage plan specialist, stage 1): several curve files
drawn on one figure keep every field, and files from different deal sets are refused.
"""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import plot_checkpoint_curve

RUN = "synthetic_run"
DEV_SEED = 22
NUM_DEALS = 20
# Three checkpoints, as the eval writes them: updates done and samples seen.
CHECKPOINTS = (0, 1250, 2500)
SAMPLES_PER_UPDATE = 3200
COLUMNS = ("checkpoint", "samples", "field", "mean", "ci_low", "ci_high", "standard_deviation",
           "seconds")


def write_curve(directory, name, fields, deals):
    """
    Writes a small curve file <name>.csv and its <name>.json the way evaluate_checkpoints.py does.
    fields: the field labels the file holds; deals: the deal count its summary records.
    Returns the .csv Path.
    """
    curve_path = directory / f"{name}.csv"
    with open(curve_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for checkpoint in CHECKPOINTS:
            for field in fields:
                writer.writerow((checkpoint, checkpoint * SAMPLES_PER_UPDATE, field, 0.1, 0.0,
                                 0.2, 0.3, 1.0))
    summary = {"run": RUN, "seed": DEV_SEED, "deals": deals}
    curve_path.with_suffix(".json").write_text(json.dumps(summary))
    return curve_path


def test_combined_plot_keeps_every_field(tmp_path):
    # catches: a later file's rows dropped, or a later file overwriting an earlier file's fields.
    fields_file = write_curve(tmp_path, "fields", ("heuristic", "greedy"), NUM_DEALS)
    nets_file = write_curve(tmp_path, "nets", ("mixed-nets",), NUM_DEALS)
    _, figure = plot_checkpoint_curve.plot_curve([fields_file, nets_file], tmp_path / "all.png")

    points_by_label = {}
    for line in figure.axes[0].get_lines():
        # The dashed zero line carries matplotlib's private label; only field lines count.
        if not line.get_label().startswith("_"):
            points_by_label[line.get_label()] = len(line.get_xdata())
    assert points_by_label == {
        "vs heuristic": len(CHECKPOINTS),
        "vs greedy": len(CHECKPOINTS),
        "vs mixed-nets": len(CHECKPOINTS),
    }


def test_different_deal_sets_are_refused(tmp_path):
    # catches: curves from different deal sets drawn on one chart without warning.
    fields_file = write_curve(tmp_path, "fields", ("heuristic", "greedy"), NUM_DEALS)
    nets_file = write_curve(tmp_path, "nets", ("mixed-nets",), 2 * NUM_DEALS)
    with pytest.raises(SystemExit):
        plot_checkpoint_curve.plot_curve([fields_file, nets_file], tmp_path / "all.png")
