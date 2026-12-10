"""
Rank value on dev deals (stage plan `specialist_analysis`, stage 3 piece 5, A2).

A2 asks whether the net's move ranking holds up: does its rank-1 move (highest Q) score more,
on average, than its rank-2, rank-3, ... moves? The stage 3 playout tables hold, for every choice
the net faced, each legal move played out on the real deal (every seat then plays on from its own
view). Per decision and rank r, the gap is the rank-r move's playout minus the rank-1 move's
playout on that same decision.

Why a mean and not a max: each move's playout meets the same hidden cards, and a lucky draw
favours one move as often as another, so over thousands of decisions luck averages out of the
mean gap. A gap whose CI sits above 0 is a repeatable error in the ranking; below 0 means rank 1
is right. Ranks 9 and deeper pool into one group: the top-8 pruning question.

Inputs: runs/specialist_analysis/playouts_<field>_dev_n<N>_seed22.jsonl (build_playout_values.py).
Reads files on disk only (under a minute on the laptop); run from the repo root:
    PYTHONPATH=src:scripts .venv/bin/python scripts/error_tests/rank_value.py
Output: results/specialist_analysis/error_tests/rank_value/rank_value.{csv,png,json}.
"""

import csv
import json

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from build_headroom import BOOTSTRAP_SEED, FIELD_COLORS, PLAYOUT_FILES, PLAYOUTS_DIR, REPO_ROOT, RESULTS_DIR as ANALYSIS_RESULTS_DIR
from evaluate_agents import git_state
from plot_value_profiles import legal_move_bin, read_all_rows

from stacker.style_profiles import share_with_bootstrap_ci

# This test's results folder, one of the error tests' folders.
RESULTS_DIR = ANALYSIS_RESULTS_DIR / "error_tests" / "rank_value"

# The bin that pools every legal-move bin.
ALL_BINS = "all"
# Ranks deeper than this pool into one group, labelled DEEP_RANKS.
LAST_SINGLE_RANK = 8
DEEP_RANKS = "9+"
# The net's own top move, every gap's reference.
TOP_RANK = 1

TABLE_COLUMNS = ["field", "legal_bin", "rank", "n", "value", "low", "high"]
FIGURE_SIZE = (8, 5)
BAND_ALPHA = 0.2
FIELD_LABELS = {"self": "vs 3 nets", "heuristic": "vs 3 heuristics"}
ZERO_COLOR = "#3a3630"


def rank_label(rank):
    """A rank's group label: "02" to "08", then DEEP_RANKS (labels sort in rank order)."""
    if rank > LAST_SINGLE_RANK:
        return DEEP_RANKS
    else:
        return f"{rank:02d}"


def rank_gap_rows(row):
    """
    One gap row per non-top move of a playout row: deal, legal_bin, rank (label), gap = that move's
    playout minus the rank-1 move's playout. net_rank[i] is move i's rank, 1 = highest Q.
    """
    top_value = row["playout_values"][row["net_rank"].index(TOP_RANK)]
    gaps = []
    for move_index in range(len(row["net_rank"])):
        rank = row["net_rank"][move_index]
        if rank == TOP_RANK:
            continue
        gaps.append({"deal": row["deal"], "legal_bin": legal_move_bin(row), "rank": rank_label(rank),
                     "gap": row["playout_values"][move_index] - top_value})
    return gaps


def rank_value_table(playout_rows, rng):
    """
    Mean gap (rank-r playout − rank-1 playout) per field, legal-move bin and rank, with 95% CIs.
    playout_rows: build_playout_values rows (field, deal, legal_moves, net_rank, playout_values),
      one per choice decision of the net. rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (field, legal_bin, rank, n, value, low, high); legal_bin ALL_BINS pools
      every bin. n counts the decisions holding that rank.

    How: every decision adds one gap row per rank it has (3 legal moves give ranks 2 and 3 only).
    CIs resample whole deals (share_with_bootstrap_ci), since a deal's decisions share its cards.
    """
    # Split by field: the gap rows of every decision.
    gaps_by_field = {}
    for row in playout_rows:
        if row["field"] not in gaps_by_field:
            gaps_by_field[row["field"]] = []
        for gap_row in rank_gap_rows(row):
            gaps_by_field[row["field"]].append(gap_row)

    def by_legal_bin(row):
        return (row["legal_bin"], row["rank"])

    def pooled(row):
        return (ALL_BINS, row["rank"])

    def gap_of(row):
        return row["gap"]

    # Mean and deal-bootstrap CI per (legal bin, rank), and per rank over every bin.
    table = []
    for field, gaps in gaps_by_field.items():
        for group_of in [by_legal_bin, pooled]:
            by_group = share_with_bootstrap_ci(gaps, group_of, gap_of, rng)
            for legal_bin, rank in sorted(by_group):
                n, value, low, high = by_group[(legal_bin, rank)]
                table.append({"field": field, "legal_bin": legal_bin, "rank": rank, "n": n,
                              "value": float(value), "low": low, "high": high})
    return table


def write_rank_value(table, results_dir=RESULTS_DIR):
    """
    Writes rank_value.csv and rank_value.png: the pooled mean gap (rank-r playout − rank-1 playout)
    against rank 2 to 9+, one line and 95% CI band per field, and a line at 0 (below it = rank 1 is
    the better move). table: rank_value_table rows.
    """
    with open(results_dir / "rank_value.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for field, color in FIELD_COLORS.items():
        # The pooled rows of this field, in rank order (labels sort as ranks do).
        ranks = []
        values = []
        lows = []
        highs = []
        for row in table:
            if row["field"] == field and row["legal_bin"] == ALL_BINS:
                ranks.append(row["rank"])
                values.append(row["value"])
                lows.append(row["low"])
                highs.append(row["high"])
        positions = list(range(len(ranks)))
        axis.plot(positions, values, color=color, marker="o", markersize=5, label=FIELD_LABELS[field])
        axis.fill_between(positions, lows, highs, color=color, alpha=BAND_ALPHA, linewidth=0)
        axis.set_xticks(positions)
        axis.set_xticklabels(ranks)

    axis.axhline(0, color=ZERO_COLOR, linewidth=1, linestyle="--")
    axis.text(0, 0.01, "above 0: that rank beats the net's pick", va="bottom", fontsize=8)
    axis.set_xlabel("the net's rank of the move (1 = its pick)")
    axis.set_ylabel("rank-r playout − rank-1 playout, points (95% CI)")
    axis.set_title("Does the net rank its moves right? Every legal move played out on the real deal,\n"
                   "dev deals (seed 22): vs 3 nets 1000 deals, vs 3 heuristics 500", fontsize=10)
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()
    figure.savefig(results_dir / "rank_value.png", dpi=150)
    plt.close(figure)


def main():
    """Reads both playout tables, builds the rank value table, writes the CSV, figure and summary."""
    playout_rows = []
    for file_name in PLAYOUT_FILES:
        for row in read_all_rows(PLAYOUTS_DIR / file_name):
            playout_rows.append(row)

    table = rank_value_table(playout_rows, np.random.default_rng(BOOTSTRAP_SEED))
    write_rank_value(table)

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {"playout_files": PLAYOUT_FILES, "git_commit": commit, "uncommitted_code": uncommitted_code}
    (RESULTS_DIR / "rank_value.json").write_text(json.dumps(summary, indent=2) + "\n")

    for row in table:
        print(f"{row['field']:9} {row['legal_bin']:>4} rank {row['rank']:>2}  n={row['n']:5}  "
              f"{row['value']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]")


if __name__ == "__main__":
    main()
