"""
The T1-T5 results: verdicts, the table files and one figure per test (stage plan
`specialist_analysis`, stage 4).

Verdicts read only the gaps: a gap whose 95% CI is above 0 in all three fields is an error, in
some fields field-specific. Each test's figure has a panel of rates (the share of spots, 0 to 1)
and a panel of gaps (points per hand), one dot per row with its 95% CI, colored by field.
"""

import csv
import json

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from build_headroom import RESULTS_DIR as ANALYSIS_RESULTS_DIR
from error_tests.common import DIFFERENCE, FIELDS, GAP, HEURISTIC, RATE, SELF, SHIFT, STYLES, TABLE_COLUMNS

# The behavior tests' results folder, one of the error tests' folders.
RESULTS_DIR = ANALYSIS_RESULTS_DIR / "error_tests" / "behavior_tests"
# A sub-test name is "<test>: <part>" (bomb_use: spent); the figure file is named after <test>.
SUB_TEST_SEPARATOR = ":"
FIGURE_WIDTH = 9
ROW_HEIGHT = 0.22
PANEL_PADDING = 1.2
ERROR_BAR_CAP = 3
ZERO_COLOR = "#3a3630"
FIELD_COLORS = {SELF: "#c4532e", HEURISTIC: "#2f6f99", STYLES: "#5b8a3a"}
OTHER_COLOR = "#7a7065"
RATE_AXIS_LABEL = "share of spots"
GAP_AXIS_LABEL = "points per hand (above 0 = the alternative scores more than the net's move)"


def verdicts(table_rows):
    """
    The verdict of each gap or difference subset (T1-T4): "error" when its CI is above 0 in all
    three fields, "field-specific" when above 0 in some, else "no error". T5: "shift" when the shift
    vs self clears 0 the same way against the heuristic and the styles fields.
    Returns a list of dicts: test, subset, verdict, fields_above_zero.
    """
    above_by_subset = {}
    for row in table_rows:
        if row["type"] not in (GAP, DIFFERENCE) or row["field"] not in FIELDS or row["test"] == "pattern_bias":
            continue
        key = (row["test"], row["subset"])
        if key not in above_by_subset:
            above_by_subset[key] = []
        if row["low"] > 0:
            above_by_subset[key].append(row["field"])

    results = []
    for (test, subset), fields_above in above_by_subset.items():
        if len(fields_above) == len(FIELDS):
            verdict = "error"
        elif len(fields_above) > 0:
            verdict = "field-specific"
        else:
            verdict = "no error"
        results.append({"test": test, "subset": subset, "verdict": verdict, "fields_above_zero": fields_above})

    # T5: the sign each shift clears 0 with, per subset.
    signs_by_subset = {}
    for row in table_rows:
        if row["type"] != SHIFT:
            continue
        if row["subset"] not in signs_by_subset:
            signs_by_subset[row["subset"]] = []
        if row["low"] > 0:
            signs_by_subset[row["subset"]].append("+")
        elif row["high"] < 0:
            signs_by_subset[row["subset"]].append("-")
        else:
            signs_by_subset[row["subset"]].append("0")
    for subset, signs in signs_by_subset.items():
        if len(signs) == 2 and signs[0] == signs[1] and signs[0] != "0":
            verdict = f"shift {signs[0]}"
        else:
            verdict = "no shift"
        results.append({"test": "pattern_bias", "subset": subset, "verdict": verdict, "fields_above_zero": signs})
    return results


def figure_name(test):
    """The figure file a test's rows go to: the part of its name before SUB_TEST_SEPARATOR."""
    return test.split(SUB_TEST_SEPARATOR)[0]


def draw_panel(axis, title, rows, axis_label):
    """
    Draws one panel: each row as a dot with its 95% CI, labeled subset | field (n), colored by field.
    Gap panels get a line at 0, where the alternative and the net's move score the same.
    """
    labels = []
    for position, row in enumerate(rows):
        color = OTHER_COLOR
        if row["field"] in FIELD_COLORS:
            color = FIELD_COLORS[row["field"]]
        axis.errorbar(row["mean"], position, xerr=[[row["mean"] - row["low"]], [row["high"] - row["mean"]]],
                      fmt="o", color=color, capsize=ERROR_BAR_CAP)
        if row["type"] == RATE:
            labels.append(f"{row['subset']} | {row['field']} ({row['x']} of {row['y']})")
        else:
            labels.append(f"{row['subset']} | {row['field']} | {row['type']} (n={row['y']})")
    if rows[0]["type"] != RATE:
        axis.axvline(0, color=ZERO_COLOR, linewidth=1)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels(labels, fontsize=7)
    axis.invert_yaxis()
    axis.set_title(title, fontsize=9, loc="left")
    axis.set_xlabel(axis_label, fontsize=8)


def write_test_figure(name, rows, results_dir):
    """
    Writes <name>.png: for each sub-test in table order, a panel of its rates, then one of its gaps.
    rows: the table rows of one figure_name.
    """
    # Panels in table order, keyed by (sub-test, rate or not).
    panels = {}
    for row in rows:
        is_rate = row["type"] == RATE
        if is_rate:
            key = (row["test"], RATE_AXIS_LABEL)
        else:
            key = (row["test"], GAP_AXIS_LABEL)
        if key not in panels:
            panels[key] = []
        panels[key].append(row)

    heights = []
    for panel_rows in panels.values():
        heights.append(len(panel_rows) * ROW_HEIGHT + PANEL_PADDING)
    figure, axes = plt.subplots(len(panels), 1, figsize=(FIGURE_WIDTH, sum(heights)),
                                gridspec_kw={"height_ratios": heights}, squeeze=False)
    for axis, ((test, axis_label), panel_rows) in zip(axes[:, 0], panels.items()):
        if axis_label == RATE_AXIS_LABEL:
            title = f"{test}: rates"
        else:
            title = f"{test}: gaps"
        draw_panel(axis, title, panel_rows, axis_label)
    figure.tight_layout()
    figure.savefig(results_dir / f"{name}.png", dpi=150)
    plt.close(figure)


def write_behavior_tests(table_rows, verdict_rows, git, results_dir=RESULTS_DIR):
    """
    Writes behavior_tests.csv (every row), behavior_tests.json (rows, verdicts, git) and one figure
    per test (risky_leads.png, blocking.png, bomb_use.png, bomb_hand_value.png, pattern_bias.png).
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "behavior_tests.csv", "w", newline="") as table_file:
        writer = csv.DictWriter(table_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        for row in table_rows:
            writer.writerow(row)
    (results_dir / "behavior_tests.json").write_text(json.dumps(
        {"rows": table_rows, "verdicts": verdict_rows, "git": git}, indent=2))

    # The rows of each figure, in table order.
    rows_by_figure = {}
    for row in table_rows:
        name = figure_name(row["test"])
        if name not in rows_by_figure:
            rows_by_figure[name] = []
        rows_by_figure[name].append(row)
    for name, rows in rows_by_figure.items():
        write_test_figure(name, rows, results_dir)
