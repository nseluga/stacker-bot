"""
Error cells on dev deals (stage plan `specialist_analysis`, stage 3 piece 6, A3).

A3 asks whether there is a kind of situation where the net is wrong on average. The stage 3
playout tables hold, for every choice the net faced, each legal move played out on the real deal.
Each decision gets a cell: lead or follow, own cards bin, nearest rival's cards bin (the stage 2
pressure cells, phase_cells) and the pattern of the move the net chose. Per decision, two gaps,
each "alternative minus chosen" on the same decision:
  RUNNER_UP  the net's rank-2 move's playout minus its rank-1 move's.
  PASS_SWAP  on follows only: where the net played, pass minus the move played; where it passed,
             its top-ranked non-pass move minus pass. (Not the best non-pass by playout: that max is
             picked in hindsight, so luck inflates it, as in H3.)
A mean gap above 0 means the alternative beats the net's choice in that cell on average; luck
averages out because each move meets the same hidden cards.

Many cells are tested, so some clear 0 by chance. A cell is flagged ERROR only when its CI sits
above 0 in both fields (vs 3 nets, vs 3 heuristics: different deals and opponents) with at least
MIN_DECISIONS decisions in each; clearing 0 in one field only is flagged ONE_FIELD, a lead on an
opponent-specific habit rather than an error.

Reads files on disk only (under a minute on the laptop); run from the repo root:
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/error_cells.py
Output: results/specialist_analysis/error_tests/error_cells/error_cells.{csv,png,json}.
"""

import csv
import json

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from build_headroom import BOOTSTRAP_SEED, PLAYOUT_FILES, PLAYOUTS_DIR, REPO_ROOT, RESULTS_DIR as ANALYSIS_RESULTS_DIR
from evaluate_agents import git_state
from plot_value_profiles import read_all_rows

from stacker.style_profiles import (BOMB, MULTI_RUN, OPPONENT_DANGER_BINS, OWN_CARDS_BINS, PAIR, PASS_LABEL,
                                    RUN, SINGLE, TRIPLE, phase_cells, share_with_bootstrap_ci)

# This test's results folder, one of the error tests' folders.
RESULTS_DIR = ANALYSIS_RESULTS_DIR / "error_tests" / "error_cells"

# The two gap kinds.
RUNNER_UP = "rank 2 - rank 1"
PASS_SWAP = "pass swap"
# The two opponent fields of the playout runs.
FIELDS = ["self", "heuristic"]
# A cell needs this many decisions in a field before its CI is read.
MIN_DECISIONS = 100
# Flags: an error in both fields, a lead in one, or neither.
ERROR = "error"
ONE_FIELD = "one field"
NO_FLAG = ""

TABLE_COLUMNS = ["field", "gap", "side", "own", "rival", "pattern", "n", "value", "low", "high", "flag"]
FIELD_LABELS = {"self": "vs 3 nets", "heuristic": "vs 3 heuristics"}
# Heatmap columns, the chosen move's pattern; rows, the situation, strongest pressure last.
PATTERN_ORDER = [PASS_LABEL, SINGLE, PAIR, TRIPLE, RUN, MULTI_RUN, BOMB]
SIDES = ["lead", "follow"]
# The colour scale runs from -COLOR_LIMIT (net's choice better) to +COLOR_LIMIT (alternative better).
COLOR_LIMIT = 0.5
FIGURE_SIZE = (14, 11)
# Flagged cells get a box in this colour.
FLAG_COLOR = "#3a3630"


def gap_rows(row):
    """
    The gap rows of one playout row: (kind, alternative − chosen) for RUNNER_UP, and for PASS_SWAP
    when the net was following with pass among its moves. net_rank[i] is move i's rank, 1 = top Q.
    """
    values = row["playout_values"]
    chosen_value = values[row["chosen_index"]]
    gaps = [(RUNNER_UP, values[row["net_rank"].index(2)] - values[row["net_rank"].index(1)])]

    # The pass swap needs pass among the moves: only a follow has it (a lead cannot pass).
    if PASS_LABEL not in row["move_patterns"]:
        return gaps
    pass_index = row["move_patterns"].index(PASS_LABEL)
    if row["chosen_index"] != pass_index:
        gaps.append((PASS_SWAP, values[pass_index] - chosen_value))
    else:
        # The net passed: its own top-ranked move that is not the pass.
        best_rank = None
        best_index = None
        for move_index in range(len(values)):
            if move_index == pass_index:
                continue
            if best_rank is None or row["net_rank"][move_index] < best_rank:
                best_rank = row["net_rank"][move_index]
                best_index = move_index
        gaps.append((PASS_SWAP, values[best_index] - chosen_value))
    return gaps


def cell_of(row):
    """A decision's cell: (lead or follow, own cards bin, nearest rival bin, chosen move's pattern)."""
    if row["leading"]:
        side = "lead"
    else:
        side = "follow"
    own_label, danger_label = phase_cells(row)
    return (side, own_label, danger_label, row["move_patterns"][row["chosen_index"]])


def error_cell_table(playout_rows, rng):
    """
    Mean gap (alternative − chosen) per field, gap kind and cell, with 95% CIs and the both-fields flag.
    playout_rows: build_playout_values rows of both fields (field, deal, seat, leading, own_cards_left,
      cards_left_0..3, move_patterns, net_rank, chosen_index, playout_values).
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (field, gap, side, own, rival, pattern, n, value, low, high, flag), one per
      field and (gap kind, cell) seen; flag is ERROR, ONE_FIELD or NO_FLAG, the same on both fields' rows.

    How: every decision adds one row per gap kind it has; CIs resample whole deals per field
    (share_with_bootstrap_ci). A cell's CI "clears" when its low end is above 0 and it holds at
    least MIN_DECISIONS decisions.
    """
    # One gap row per decision and gap kind, split by field.
    gaps_by_field = {}
    for field in FIELDS:
        gaps_by_field[field] = []
    for row in playout_rows:
        cell = cell_of(row)
        for kind, gap in gap_rows(row):
            gaps_by_field[row["field"]].append({"deal": row["deal"], "group": (kind,) + cell, "gap": gap})

    def group_of(row):
        return row["group"]

    def gap_of(row):
        return row["gap"]

    # Mean and CI per (gap kind, cell) in each field; note which groups clear 0.
    results = {}
    clears = {}
    for field in FIELDS:
        results[field] = share_with_bootstrap_ci(gaps_by_field[field], group_of, gap_of, rng)
        for group, (n, value, low, high) in results[field].items():
            if group not in clears:
                clears[group] = 0
            if n >= MIN_DECISIONS and low > 0:
                clears[group] += 1

    table = []
    for field in FIELDS:
        for group in sorted(results[field]):
            n, value, low, high = results[field][group]
            if clears[group] == len(FIELDS):
                flag = ERROR
            elif clears[group] > 0:
                flag = ONE_FIELD
            else:
                flag = NO_FLAG
            kind, side, own_label, rival_label, pattern = group
            table.append({"field": field, "gap": kind, "side": side, "own": own_label, "rival": rival_label,
                          "pattern": pattern, "n": n, "value": float(value), "low": low, "high": high,
                          "flag": flag})
    return table


def situation_rows():
    """The heatmap's row labels, (side, own bin, rival bin), in a fixed order: lead first, most cards first."""
    situations = []
    for side in SIDES:
        for _low, _high, own_label in OWN_CARDS_BINS:
            for _low, _high, rival_label in OPPONENT_DANGER_BINS:
                situations.append((side, own_label, rival_label))
    return situations


def write_error_cells(table, results_dir=RESULTS_DIR):
    """
    Writes error_cells.csv and error_cells.png: one heatmap per field and gap kind, rows = situation
    (lead/follow, own cards, nearest rival), columns = the chosen move's pattern, colour = mean gap
    (red: the alternative beats the net's choice; blue: the net's choice is better). Cells under
    MIN_DECISIONS decisions stay blank; flagged cells are boxed and labelled. table: error_cell_table rows.
    """
    with open(results_dir / "error_cells.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    situations = situation_rows()
    situation_labels = []
    for side, own_label, rival_label in situations:
        situation_labels.append(f"{side}, own {own_label}, rival {rival_label}")

    figure, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE, sharey=True)
    for field_index in range(len(FIELDS)):
        field = FIELDS[field_index]
        for gap_index in range(2):
            kind = [RUNNER_UP, PASS_SWAP][gap_index]
            axis = axes[field_index][gap_index]

            # The grid of mean gaps; NaN (blank) where a cell is missing or too small.
            grid = np.full((len(situations), len(PATTERN_ORDER)), np.nan)
            for row in table:
                if row["field"] != field or row["gap"] != kind or row["n"] < MIN_DECISIONS:
                    continue
                row_index = situations.index((row["side"], row["own"], row["rival"]))
                column_index = PATTERN_ORDER.index(row["pattern"])
                grid[row_index, column_index] = row["value"]
                if row["flag"] != NO_FLAG:
                    axis.add_patch(plt.Rectangle((column_index - 0.5, row_index - 0.5), 1, 1, fill=False,
                                                 edgecolor=FLAG_COLOR, linewidth=2))
                    axis.text(column_index, row_index, row["flag"], ha="center", va="center", fontsize=6)

            image = axis.imshow(grid, cmap="RdBu_r", vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT, aspect="auto")
            axis.set_xticks(range(len(PATTERN_ORDER)))
            axis.set_xticklabels(PATTERN_ORDER, fontsize=8)
            axis.set_yticks(range(len(situations)))
            axis.set_yticklabels(situation_labels, fontsize=7)
            axis.set_title(f"{FIELD_LABELS[field]}: {kind}", fontsize=10)
            if field_index == len(FIELDS) - 1:
                axis.set_xlabel("pattern of the move the net chose")

    figure.colorbar(image, ax=axes, shrink=0.6,
                    label="alternative − chosen playout, points (red: the alternative is better)")
    figure.suptitle("Error cells, dev deals (seed 22): mean gap per situation, blank under "
                    f"{MIN_DECISIONS} decisions;\nboxed = CI above 0 (error: both fields, one field: one only)",
                    fontsize=11)
    figure.savefig(results_dir / "error_cells.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    """Reads both playout tables, builds the error cell table, writes the CSV, figure and summary."""
    playout_rows = []
    for file_name in PLAYOUT_FILES:
        for row in read_all_rows(PLAYOUTS_DIR / file_name):
            playout_rows.append(row)

    table = error_cell_table(playout_rows, np.random.default_rng(BOOTSTRAP_SEED))
    write_error_cells(table)

    # Counts for the summary: cells read (enough decisions) and cells flagged, per field.
    counts = {}
    for field in FIELDS:
        counts[field] = {"cells": 0, "cells_read": 0, ERROR: 0, ONE_FIELD: 0}
    for row in table:
        counts[row["field"]]["cells"] += 1
        if row["n"] >= MIN_DECISIONS:
            counts[row["field"]]["cells_read"] += 1
        if row["flag"] != NO_FLAG:
            counts[row["field"]][row["flag"]] += 1

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {"playout_files": PLAYOUT_FILES, "min_decisions": MIN_DECISIONS, "counts": counts,
               "git_commit": commit, "uncommitted_code": uncommitted_code}
    (RESULTS_DIR / "error_cells.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
