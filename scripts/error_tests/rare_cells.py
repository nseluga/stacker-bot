"""
Rare situations on dev deals (stage plan `specialist_analysis`, stage 4 piece 2, R1 and R2).

R1 asks whether the net errs more in situations it rarely meets. A3 read only cells with at least
MIN_DECISIONS decisions, so rare situations were never tested. Here every decision keeps its A3
cell (lead or follow, own cards bin, nearest rival bin, chosen pattern) and its A3 gaps (RUNNER_UP,
PASS_SWAP: alternative minus chosen, each move played out on the real deal). A cell is rare when
the net met it fewer than MIN_DECISIONS times in self-play, the field closest to what it trained
on; that one label is used in every field, so "rare" means rare for the net, not for an opponent.

Per field and gap kind: the mean gap in rare cells, and rare minus common with a CI from resampling
deals jointly (one draw of deals for both, so luck of the deal cancels out of the difference). A
rare − common gap above 0 in all three fields is the weakness confirmed; a rare gap alone above 0
in all three is an outright error. Limit: the cell grid is coarse, so "rare" here is rare by
these bins, not every unusual hand.

R2 asks whether the net's Q of its chosen move is further from the game's real points in rare
cells: bias (points − Q) and squared error ((points − Q)², a proper score for a predicted mean),
rare vs common with the same joint deal CI. A rare − common squared error above 0 in all three
fields is the weakness confirmed. Limit: rare cells may swing more, which alone raises squared
error, so a pass is checked against the spread of final points before it is called a weakness.

Inputs: runs/specialist_analysis/playouts_<field>_dev_n<N>_seed22.jsonl (build_playout_values.py).
Reads files on disk only (a minute or two on the laptop); run from the repo root:
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/rare_cells.py
Output: results/specialist_analysis/error_tests/rare_cells/rare_cells.{csv,png,json} (R1), rare_calibration.{csv,png,json} (R2).
"""

import csv
import json

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from build_headroom import BOOTSTRAP_SEED, FIELD_COLORS, PLAYOUT_FILES, PLAYOUTS_DIR, REPO_ROOT, RESULTS_DIR as ANALYSIS_RESULTS_DIR
from error_tests.error_cells import MIN_DECISIONS, PASS_SWAP, RUNNER_UP, cell_of, gap_rows
from evaluate_agents import git_state
from plot_value_profiles import read_all_rows

from stacker.style_profiles import share_difference_with_bootstrap_ci, share_with_bootstrap_ci

# This test's results folder, one of the error tests' folders.
RESULTS_DIR = ANALYSIS_RESULTS_DIR / "error_tests" / "rare_cells"

# The field whose decision counts decide which cells are rare.
RARITY_FIELD = "self"
# The three opponent fields; a verdict needs every one of them to agree.
RARE_FIELDS = ["self", "heuristic", "styles"]
# R2's two measures of the net's own guess (Q of the chosen move) against the game's real result.
BIAS = "bias"
SQUARED_ERROR = "squared error"
# The stage 3 playout runs plus the styles run (heuristic + greedy + a 60M net at the table).
RARE_PLAYOUT_FILES = PLAYOUT_FILES + ["playouts_styles_dev_n1000_seed22.jsonl"]

TABLE_COLUMNS = ["field", "gap", "n_rare", "n_common", "rare_gap", "rare_low", "rare_high",
                 "difference", "low", "high"]
CALIBRATION_COLUMNS = ["field", "measure", "n_rare", "n_common", "rare", "rare_low", "rare_high", "common",
                       "common_low", "common_high", "difference", "low", "high"]
FIELD_LABELS = {"self": "vs 3 nets", "heuristic": "vs 3 heuristics", "styles": "vs styles"}
# The styles field joins the two stage 3 field colours.
STYLES_COLOR = "#5b8c3a"
FIGURE_SIZE = (11, 4.5)
# Within a field, the two measures sit this far either side of the field's position.
MEASURE_OFFSET = 0.15
ERROR_BAR_CAP = 4
# R2's figure: per field, rare, common and rare − common sit at these offsets from the field's position.
CALIBRATION_OFFSETS = [-0.2, 0, 0.2]
ZERO_COLOR = "#3a3630"


def common_cells(playout_rows):
    """
    The cells the net met at least MIN_DECISIONS times in RARITY_FIELD (self-play).
    playout_rows: build_playout_values rows of any fields; only RARITY_FIELD rows are counted.
    Returns a set of cell_of keys. Every other cell, including one never seen in self-play, is rare.
    """
    # How often the net met each cell in self-play.
    self_counts = {}
    for row in playout_rows:
        if row["field"] != RARITY_FIELD:
            continue
        cell = cell_of(row)
        if cell not in self_counts:
            self_counts[cell] = 0
        self_counts[cell] += 1

    common = set()
    for cell, count in self_counts.items():
        if count >= MIN_DECISIONS:
            common.add(cell)
    return common


def rare_cell_gap_table(playout_rows, rng):
    """
    Mean gap in rare cells and rare − common gap per field and gap kind, with 95% deal-bootstrap CIs.
    playout_rows: build_playout_values rows of any fields (field, deal, seat, leading, own_cards_left,
      cards_left_0..3, move_patterns, net_rank, chosen_index, playout_values); must include RARITY_FIELD.
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (field, gap, n_rare, n_common, rare_gap, rare_low, rare_high, difference,
      low, high), one per field and gap kind with both rare and common rows.

    How: common_cells decides rarity from RARITY_FIELD; every other cell is rare in every field.
    Each decision adds one gap row per gap kind it has. Means are ratios of sums over rows; CIs
    resample whole deals.
    """
    common = common_cells(playout_rows)

    # One gap row per decision and gap kind, split into rare and common cells.
    rare_rows = []
    common_rows = []
    for row in playout_rows:
        if cell_of(row) in common:
            target = common_rows
        else:
            target = rare_rows
        for kind, gap in gap_rows(row):
            target.append({"deal": row["deal"], "group": (row["field"], kind), "gap": gap})

    def group_of(row):
        return row["group"]

    def gap_of(row):
        return row["gap"]

    rare_alone = share_with_bootstrap_ci(rare_rows, group_of, gap_of, rng)
    differences = share_difference_with_bootstrap_ci(rare_rows, common_rows, group_of, gap_of, rng)

    table = []
    for group in sorted(differences):
        n_rare, n_common, difference, low, high = differences[group]
        _n, rare_gap, rare_low, rare_high = rare_alone[group]
        field, kind = group
        table.append({"field": field, "gap": kind, "n_rare": n_rare, "n_common": n_common,
                      "rare_gap": float(rare_gap), "rare_low": rare_low, "rare_high": rare_high,
                      "difference": float(difference), "low": low, "high": high})
    return table


def rare_cell_calibration_table(playout_rows, rng):
    """
    R2: how far the net's Q of its chosen move is from the game's real points, rare vs common cells.
    playout_rows: build_playout_values rows of any fields (as rare_cell_gap_table, plus chosen_q
      and final_points); must include RARITY_FIELD.
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (field, measure, n_rare, n_common, rare, rare_low, rare_high, common,
      common_low, common_high, difference, low, high), one per field and measure with both sides.
      measure BIAS: mean of points − Q (above 0: Q guesses too low).
      measure SQUARED_ERROR: mean of (points − Q)², squared per decision before averaging.

    How: common_cells decides rarity, as in R1. Each decision adds one row per measure. Means are
    ratios of sums over rows; rare − common resamples deals jointly, so luck of the deal cancels.
    """
    common = common_cells(playout_rows)

    # One row per decision and measure, split into rare and common cells.
    rare_rows = []
    common_rows = []
    for row in playout_rows:
        if cell_of(row) in common:
            target = common_rows
        else:
            target = rare_rows
        error = row["final_points"] - row["chosen_q"]
        target.append({"deal": row["deal"], "group": (row["field"], BIAS), "value": error})
        target.append({"deal": row["deal"], "group": (row["field"], SQUARED_ERROR), "value": error * error})

    def group_of(row):
        return row["group"]

    def value_of(row):
        return row["value"]

    rare_alone = share_with_bootstrap_ci(rare_rows, group_of, value_of, rng)
    common_alone = share_with_bootstrap_ci(common_rows, group_of, value_of, rng)
    differences = share_difference_with_bootstrap_ci(rare_rows, common_rows, group_of, value_of, rng)

    table = []
    for group in sorted(differences):
        n_rare, n_common, difference, low, high = differences[group]
        _n, rare_value, rare_low, rare_high = rare_alone[group]
        _n, common_value, common_low, common_high = common_alone[group]
        field, measure = group
        table.append({"field": field, "measure": measure, "n_rare": n_rare, "n_common": n_common,
                      "rare": float(rare_value), "rare_low": rare_low, "rare_high": rare_high,
                      "common": float(common_value), "common_low": common_low, "common_high": common_high,
                      "difference": float(difference), "low": low, "high": high})
    return table

def rare_cell_verdicts(table):
    """
    The pass rule, per gap kind: does the weakness hold in every field?
    table: rare_cell_gap_table rows.
    Returns {gap kind: {"weakness": bool, "outright_error": bool}}.
      weakness: the rare − common CI sits above 0 in all of RARE_FIELDS (rare cells are worse).
      outright_error: the rare gap's own CI sits above 0 in all of RARE_FIELDS (the alternative
      beats the net's choice in rare cells).
    A field with no row for a kind does not clear, so a missing field can never pass the rule.
    """
    # How many fields clear 0 on each test, per gap kind.
    weakness_clears = {}
    error_clears = {}
    for row in table:
        kind = row["gap"]
        if kind not in weakness_clears:
            weakness_clears[kind] = 0
            error_clears[kind] = 0
        if row["field"] not in RARE_FIELDS:
            continue
        if row["low"] > 0:
            weakness_clears[kind] += 1
        if row["rare_low"] > 0:
            error_clears[kind] += 1

    verdicts = {}
    for kind in weakness_clears:
        verdicts[kind] = {"weakness": weakness_clears[kind] == len(RARE_FIELDS),
                          "outright_error": error_clears[kind] == len(RARE_FIELDS)}
    return verdicts


def calibration_verdict(table):
    """
    R2's pass rule: True when the rare − common squared error's CI sits above 0 in all of
    RARE_FIELDS (Q misses by more in rare cells). Bias rows do not count: a lean in Q is not a
    bigger miss. A field with no squared-error row does not clear.
    table: rare_cell_calibration_table rows.
    """
    clears = 0
    for row in table:
        if row["measure"] != SQUARED_ERROR or row["field"] not in RARE_FIELDS:
            continue
        if row["low"] > 0:
            clears += 1
    return clears == len(RARE_FIELDS)


def field_colors():
    """The stage 3 field colours plus the styles field's."""
    colors = dict(FIELD_COLORS)
    colors["styles"] = STYLES_COLOR
    return colors


def field_tick_labels():
    """The x tick labels of a per-field figure, in RARE_FIELDS order."""
    tick_labels = []
    for field in RARE_FIELDS:
        tick_labels.append(FIELD_LABELS[field])
    return tick_labels


def write_rare_cells(table, results_dir=RESULTS_DIR):
    """
    Writes rare_cells.csv and rare_cells.png: one panel per gap kind; per field, the rare cells'
    mean gap (circle) and rare − common (square), each with its 95% CI, and a line at 0 (above it:
    the alternative beats the net in rare cells, or rare cells are worse than common ones).
    table: rare_cell_gap_table rows.
    """
    with open(results_dir / "rare_cells.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    colors = field_colors()

    figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True)
    kinds = [RUNNER_UP, PASS_SWAP]
    for kind_index in range(len(kinds)):
        kind = kinds[kind_index]
        axis = axes[kind_index]
        for field_index in range(len(RARE_FIELDS)):
            field = RARE_FIELDS[field_index]
            for row in table:
                if row["field"] != field or row["gap"] != kind:
                    continue
                # Rare gap left of the field's position, rare − common right of it.
                axis.errorbar(field_index - MEASURE_OFFSET, row["rare_gap"],
                              yerr=[[row["rare_gap"] - row["rare_low"]], [row["rare_high"] - row["rare_gap"]]],
                              fmt="o", color=colors[field], capsize=ERROR_BAR_CAP)
                axis.errorbar(field_index + MEASURE_OFFSET, row["difference"],
                              yerr=[[row["difference"] - row["low"]], [row["high"] - row["difference"]]],
                              fmt="s", color=colors[field], capsize=ERROR_BAR_CAP)
                axis.text(field_index, row["rare_high"], f"n rare {row['n_rare']}", ha="center",
                          va="bottom", fontsize=7)

        axis.axhline(0, color=ZERO_COLOR, linewidth=1, linestyle="--")
        axis.set_xticks(range(len(RARE_FIELDS)))
        axis.set_xticklabels(field_tick_labels())
        axis.set_title(kind, fontsize=10)
    axes[0].set_ylabel("alternative − chosen playout, points (95% CI)")
    figure.suptitle(f"Rare cells (under {MIN_DECISIONS} self-play decisions), dev deals (seed 22): "
                    "circle = rare-cell gap, square = rare − common", fontsize=10)
    figure.tight_layout()
    figure.savefig(results_dir / "rare_cells.png", dpi=150)
    plt.close(figure)


def write_rare_calibration(table, results_dir=RESULTS_DIR):
    """
    Writes rare_calibration.csv and rare_calibration.png: one panel per measure (bias, squared
    error); per field, rare (circle), common (triangle) and rare − common (square), each with its
    95% CI, and a line at 0. table: rare_cell_calibration_table rows.
    """
    with open(results_dir / "rare_calibration.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CALIBRATION_COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    colors = field_colors()
    # Each point's (value key, low key, high key, marker), in CALIBRATION_OFFSETS order.
    points = [("rare", "rare_low", "rare_high", "o"), ("common", "common_low", "common_high", "^"),
              ("difference", "low", "high", "s")]

    figure, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE)
    measures = [BIAS, SQUARED_ERROR]
    for measure_index in range(len(measures)):
        measure = measures[measure_index]
        axis = axes[measure_index]
        for field_index in range(len(RARE_FIELDS)):
            field = RARE_FIELDS[field_index]
            for row in table:
                if row["field"] != field or row["measure"] != measure:
                    continue
                for point_index in range(len(points)):
                    value_key, low_key, high_key, marker = points[point_index]
                    value = row[value_key]
                    axis.errorbar(field_index + CALIBRATION_OFFSETS[point_index], value,
                                  yerr=[[value - row[low_key]], [row[high_key] - value]],
                                  fmt=marker, color=colors[field], capsize=ERROR_BAR_CAP)

        axis.axhline(0, color=ZERO_COLOR, linewidth=1, linestyle="--")
        axis.set_xticks(range(len(RARE_FIELDS)))
        axis.set_xticklabels(field_tick_labels())
        axis.set_title(measure, fontsize=10)
    axes[0].set_ylabel("points − Q, points (95% CI)")
    axes[1].set_ylabel("(points − Q)², points² (95% CI)")
    figure.suptitle(f"Q honesty in rare cells (under {MIN_DECISIONS} self-play decisions), dev deals (seed 22): "
                    "circle = rare, triangle = common, square = rare − common", fontsize=10)
    figure.tight_layout()
    figure.savefig(results_dir / "rare_calibration.png", dpi=150)
    plt.close(figure)


def main():
    """Reads the three playout tables, builds R1's and R2's tables and verdicts, writes the outputs."""
    playout_rows = []
    for file_name in RARE_PLAYOUT_FILES:
        for row in read_all_rows(PLAYOUTS_DIR / file_name):
            playout_rows.append(row)

    table = rare_cell_gap_table(playout_rows, np.random.default_rng(BOOTSTRAP_SEED))
    verdicts = rare_cell_verdicts(table)
    write_rare_cells(table)

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {"playout_files": RARE_PLAYOUT_FILES, "min_decisions": MIN_DECISIONS,
               "rarity_field": RARITY_FIELD, "verdicts": verdicts, "git_commit": commit,
               "uncommitted_code": uncommitted_code}
    (RESULTS_DIR / "rare_cells.json").write_text(json.dumps(summary, indent=2) + "\n")

    for row in table:
        print(f"{row['field']:9} {row['gap']:15} n rare {row['n_rare']:6} common {row['n_common']:6}  "
              f"rare {row['rare_gap']:+.3f} [{row['rare_low']:+.3f}, {row['rare_high']:+.3f}]  "
              f"rare-common {row['difference']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]")
    print(json.dumps(verdicts, indent=2))

    # R2: Q against real points, rare vs common, on the same rows and rarity.
    calibration = rare_cell_calibration_table(playout_rows, np.random.default_rng(BOOTSTRAP_SEED))
    weakness = calibration_verdict(calibration)
    write_rare_calibration(calibration)
    summary = {"playout_files": RARE_PLAYOUT_FILES, "min_decisions": MIN_DECISIONS,
               "rarity_field": RARITY_FIELD, "weakness": weakness, "git_commit": commit,
               "uncommitted_code": uncommitted_code}
    (RESULTS_DIR / "rare_calibration.json").write_text(json.dumps(summary, indent=2) + "\n")

    for row in calibration:
        print(f"{row['field']:9} {row['measure']:14} rare {row['rare']:+.3f} [{row['rare_low']:+.3f}, "
              f"{row['rare_high']:+.3f}]  common {row['common']:+.3f}  "
              f"rare-common {row['difference']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]")
    print(f"R2 weakness: {weakness}")


if __name__ == "__main__":
    main()
