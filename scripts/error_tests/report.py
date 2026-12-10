"""
The T1-T5 results: verdicts, the table files and one figure per test (stage plan
`specialist_analysis`, stage 4).

Verdicts read only the gaps (see verdicts): a pooled gap whose 95% CI is above 0 is an error, a
gap above 0 in some fields only is field-specific. Each test's figure has one panel per row type
(rates, gaps, differences), each with its own axis unit, one dot per row with its 95% CI, colored
by field.
"""

import csv
import json

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from build_headroom import RESULTS_DIR as ANALYSIS_RESULTS_DIR
from error_tests.common import (BIAS, DIFFERENCE, FIELDS, GAP, HEURISTIC, POOLED, RATE, RATE_DIFFERENCE, SELF, SHIFT,
                                STYLES, TABLE_COLUMNS)

# The behavior tests' results folder, one of the error tests' folders.
RESULTS_DIR = ANALYSIS_RESULTS_DIR / "error_tests" / "behavior_tests"
# A sub-test name is "<test>: <part>" (bomb_use: spent); the figure file is named after <test>.
SUB_TEST_SEPARATOR = ":"
FIGURE_WIDTH = 9
ROW_HEIGHT = 0.22
PANEL_PADDING = 1.2
ERROR_BAR_CAP = 3
ZERO_COLOR = "#3a3630"
FIELD_COLORS = {SELF: "#c4532e", HEURISTIC: "#2f6f99", STYLES: "#5b8a3a", POOLED: "#4a4a4a"}
OTHER_COLOR = "#7a7065"
# One x-axis label per row type: what one unit on the panel means.
RATE_AXIS_LABEL = "share of spots"
AXIS_LABELS = {
    RATE: RATE_AXIS_LABEL,
    GAP: "hand points per spot (above 0 = the alternative scores more than the net's move)",
    RATE_DIFFERENCE: "share difference, near rival minus far rival",
    DIFFERENCE: "bias difference, points - Q (with a bomb minus without)",
    SHIFT: "shift in Q ranking vs the self field",
    BIAS: "relative Q error, points - Q vs the reference move (above 0 = Q underrates this move type)",
}


def verdicts(table_rows):
    """
    The verdict of each points gap subset (T1-T3), of each bias difference (T4) and of each T5 shift.
    Only GAP and DIFFERENCE rows whose field is one of the three fields (or POOLED) count; rate rows
    and rate differences (T2 pass rate near - far) never do, whatever their group is called.
    T1-T3: "error" when the pooled gap's CI is above 0 (fields pooled by deal, decision log
    2026-12-08), else "field-specific" when some field's CI is above 0, else "no error".
    T4 (a Q-calibration test, not a points gap): "bias" when the CI is above 0 in all three fields,
    "field-specific bias" in some, else "no bias".
    T5: "shift" when the shift vs self clears 0 the same way against the heuristic and the styles fields.
    Returns a list of dicts: test, subset, verdict, fields_above_zero, pooled (above / crosses 0 / None).
    """
    above_by_subset = {}
    pooled_by_subset = {}
    for row in table_rows:
        if row["type"] not in (GAP, DIFFERENCE):
            continue
        if row["field"] not in FIELDS and row["field"] != POOLED:
            continue
        key = (row["test"], row["subset"])
        if key not in above_by_subset:
            above_by_subset[key] = []
        if row["field"] == POOLED:
            if row["low"] > 0:
                pooled_by_subset[key] = "above 0"
            else:
                pooled_by_subset[key] = "crosses 0"
        elif row["low"] > 0:
            above_by_subset[key].append(row["field"])

    results = []
    for (test, subset), fields_above in above_by_subset.items():
        pooled = pooled_by_subset.get((test, subset))
        if test == "bomb_hand_value":
            if len(fields_above) == len(FIELDS):
                verdict = "bias"
            elif len(fields_above) > 0:
                verdict = "field-specific bias"
            else:
                verdict = "no bias"
        elif pooled == "above 0":
            verdict = "error"
        elif len(fields_above) > 0:
            verdict = "field-specific"
        else:
            verdict = "no error"
        results.append({"test": test, "subset": subset, "verdict": verdict, "fields_above_zero": fields_above,
                        "pooled": pooled})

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
        results.append({"test": "pattern_bias", "subset": subset, "verdict": verdict, "fields_above_zero": signs,
                        "pooled": None})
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
        elif row["type"] == GAP and row.get("small_n"):
            labels.append(f"{row['subset']} | {row['field']} (n={row['y']}, small n)")
        else:
            labels.append(f"{row['subset']} | {row['field']} (n={row['y']})")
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
    # Panels in table order, one per (sub-test, row type), so each panel has one unit on its axis.
    panels = {}
    for row in rows:
        key = (row["test"], AXIS_LABELS[row["type"]])
        if key not in panels:
            panels[key] = []
        panels[key].append(row)

    heights = []
    for panel_rows in panels.values():
        heights.append(len(panel_rows) * ROW_HEIGHT + PANEL_PADDING)
    figure, axes = plt.subplots(len(panels), 1, figsize=(FIGURE_WIDTH, sum(heights)),
                                gridspec_kw={"height_ratios": heights}, squeeze=False)
    for axis, ((test, axis_label), panel_rows) in zip(axes[:, 0], panels.items()):
        title = f"{test}: {panel_rows[0]['type']}"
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
