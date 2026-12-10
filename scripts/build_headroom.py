"""
Hindsight headroom on dev deals (stage plan `specialist_analysis`, headroom H3).

H3 asks how many points the net's own decisions leave on the table, at most. The stage 3 playout
tables already hold, for every choice the net faced, each legal move played out on the real deal
(every seat then plays on from its own view). A decision's headroom is the best move's playout
minus the chosen move's playout: never below 0, and 0 when the net picked a best move.

This is a ceiling, not a target. The best move is picked after seeing the real hidden cards, so
luck inflates it (the stage 3 plan never reads the max as a verdict on one decision). And each
decision is changed alone, the rest of the hand played as it was, so the per-hand sum of headrooms
overstates what one hand could gain: a loose upper bound. If even this ceiling is small, little
room is left above the net.

Inputs: runs/specialist_analysis/playouts_<field>_dev_n<N>_seed22.jsonl (build_playout_values.py)
and the stage 1 dev-net self-play table, for each hand's opening-strength decile (as in H2).
Reads files on disk only (about a minute on the laptop); run from the repo root:
    PYTHONPATH=src:scripts .venv/bin/python scripts/build_headroom.py
Output: results/specialist_analysis/headroom.{csv,png,json}.
"""

import csv
import functools
import json
from pathlib import Path

import matplotlib

# Draw to files only; no window opens.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from build_hand_agency import MAX_POINTS, POINTS, read_agency_table
from build_seed_agreement import DEV_NET_TABLE
from evaluate_agents import git_state
from plot_value_profiles import decile_edges, opening_decisions, q_decile, read_all_rows

from stacker.style_profiles import share_with_bootstrap_ci

# The two measures: mean headroom over choice decisions, and its sum over each hand dealt.
PER_DECISION = "headroom per decision"
PER_HAND = "headroom per hand (sum)"
# The bin that pools every decile.
ALL_BINS = "all"

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "specialist_analysis"
PLAYOUTS_DIR = REPO_ROOT / "runs" / "specialist_analysis"
# The full playout runs of stage 3, one per opponent field.
PLAYOUT_FILES = ["playouts_self_dev_n1000_seed22.jsonl", "playouts_heuristic_dev_n500_seed22.jsonl"]
# Seeds the bootstrap's resampling, so a rerun gives the same CI.
BOOTSTRAP_SEED = 0
TABLE_COLUMNS = ["field", "bin", "measure", "n", "value", "low", "high"]
FIGURE_SIZE = (8, 5)
BAND_ALPHA = 0.2
# Soft charcoal for the net's own points; a colour per headroom field.
NET_COLOR = "#3a3630"
FIELD_COLORS = {"self": "#c4532e", "heuristic": "#2f6f99"}
FIELD_LABELS = {"self": "headroom per hand, vs 3 nets", "heuristic": "headroom per hand, vs 3 heuristics"}


def headroom_of(row):
    """A playout row's headroom: best move's playout minus the chosen move's playout (≥ 0)."""
    return max(row["playout_values"]) - row["playout_values"][row["chosen_index"]]


def headroom_table(playout_rows, decision_rows, rng):
    """
    Mean hindsight headroom per field and opening-strength decile, per decision and per hand.
    playout_rows: build_playout_values rows (field, deal, seat, chosen_index, playout_values), one per
      choice decision of the net; forced turns are not in them (one legal move, headroom 0).
    decision_rows: the stage 1 dev-net self-play table on the same dev deals (deal numbers match).
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (field, bin, measure, n, value, low, high); bin "01" = weakest hands,
      "10" = strongest, ALL_BINS = every hand.

    How: a hand's decile is its opening Q, cut as in H2 (agency_table). Per hand, the headrooms of
    its decisions are summed; a hand dealt but with no choice decision sums to 0, so every hand of
    the field's deals counts. CIs resample whole deals (share_with_bootstrap_ci).
    """
    # The decile of every hand dealt, from its opening Q in self-play.
    opening_rows = opening_decisions(decision_rows)
    bin_of_opening = functools.partial(q_decile, decile_edges(opening_rows))
    decile_of_hand = {}
    for row in opening_rows:
        decile_of_hand[(row["deal"], row["seat"])] = bin_of_opening(row)

    def decile_of(row):
        return decile_of_hand[(row["deal"], row["seat"])]

    def all_bins(row):
        return ALL_BINS

    def value_of(row):
        return row["headroom"]

    # Split by field: one headroom row per decision, and the field's deals.
    decisions_by_field = {}
    deals_by_field = {}
    for row in playout_rows:
        field = row["field"]
        if field not in decisions_by_field:
            decisions_by_field[field] = []
            deals_by_field[field] = set()
        decisions_by_field[field].append({"deal": row["deal"], "seat": row["seat"], "headroom": headroom_of(row)})
        deals_by_field[field].add(row["deal"])

    table = []
    for field, decisions in decisions_by_field.items():
        # Every hand of the field's deals starts at 0, then adds its decisions' headroom.
        hand_sums = {}
        for row in opening_rows:
            if row["deal"] in deals_by_field[field]:
                hand_sums[(row["deal"], row["seat"])] = 0
        for row in decisions:
            hand_sums[(row["deal"], row["seat"])] += row["headroom"]
        hands = []
        for (deal, seat), total in hand_sums.items():
            hands.append({"deal": deal, "seat": seat, "headroom": total})

        # Mean and deal-bootstrap CI, per decile and pooled, for both measures.
        for measure, rows in [(PER_DECISION, decisions), (PER_HAND, hands)]:
            for group_of in [decile_of, all_bins]:
                by_bin = share_with_bootstrap_ci(rows, group_of, value_of, rng)
                for bin_name in sorted(by_bin):
                    n, value, low, high = by_bin[bin_name]
                    table.append({"field": field, "bin": bin_name, "measure": measure, "n": n,
                                  "value": float(value), "low": low, "high": high})
    return table


def deciles_of(table, keep):
    """The rows of a table that keep(row) accepts, sorted by decile, the pooled ALL_BINS row left out."""
    rows = []
    for row in table:
        if keep(row) and row["bin"] != ALL_BINS:
            rows.append(row)
    rows.sort(key=lambda row: int(row["bin"]))
    return rows


def write_headroom(table, agency_table_rows, results_dir=RESULTS_DIR):
    """
    Writes headroom.csv and headroom.png: per opening-strength decile, the net's points per hand vs 3
    heuristics (H2, dots with 95% CI) and each field's hindsight headroom per hand (lines with CI
    bands), on the 0-to-MAX_POINTS points axis, with a dashed line at the maximum.
    table: headroom_table rows. agency_table_rows: H2's table (read_agency_table).
    """
    with open(results_dir / "headroom.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)

    # The net's own points (H2), so the headroom reads against what the net already scores.
    def is_net_points(row):
        return row["agent"] == "net" and row["measure"] == POINTS

    net_rows = deciles_of(agency_table_rows, is_net_points)
    positions = []
    values = []
    errors = [[], []]
    for row in net_rows:
        positions.append(int(row["bin"]))
        values.append(row["value"])
        errors[0].append(row["value"] - row["low"])
        errors[1].append(row["high"] - row["value"])
    axis.errorbar(positions, values, yerr=errors, fmt="o", color=NET_COLOR, markersize=6, capsize=2,
                  label="net's points per hand, vs 3 heuristics (H2)")

    # One line and CI band per field: the loose hindsight ceiling summed over a hand.
    for field, color in FIELD_COLORS.items():
        def is_field_hand(row):
            return row["field"] == field and row["measure"] == PER_HAND

        field_rows = deciles_of(table, is_field_hand)
        positions = []
        values = []
        lows = []
        highs = []
        for row in field_rows:
            positions.append(int(row["bin"]))
            values.append(row["value"])
            lows.append(row["low"])
            highs.append(row["high"])
        axis.plot(positions, values, color=color, marker="s", markersize=4, label=FIELD_LABELS[field])
        axis.fill_between(positions, lows, highs, color=color, alpha=BAND_ALPHA, linewidth=0)

    axis.axhline(MAX_POINTS, color=NET_COLOR, linewidth=1, linestyle="--")
    axis.text(5.5, MAX_POINTS + 0.03, "most a hand can score", ha="center", va="bottom", fontsize=8)
    # No top cap: the per-hand sum can pass MAX_POINTS, and the figure must show that it does.
    axis.set_ylim(bottom=0)
    axis.set_xticks(range(1, 11))
    axis.set_xlabel("hand strength: decile of the dev net's opening Q (1 = weakest)")
    axis.set_ylabel("points per hand (95% CI)")
    axis.set_title("Hindsight headroom by hand strength, dev deals (seed 22)\n"
                   "headroom = sum over the hand of (best move − played move), each move played out on the "
                   "real deal:\na loose ceiling, not a reachable target", fontsize=10)
    axis.legend(frameon=False, loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(results_dir / "headroom.png", dpi=150)
    plt.close(figure)


def main():
    """Reads both playout tables, builds the headroom table, writes the CSV, figure and summary."""
    playout_rows = []
    for file_name in PLAYOUT_FILES:
        for row in read_all_rows(PLAYOUTS_DIR / file_name):
            playout_rows.append(row)

    table = headroom_table(playout_rows, read_all_rows(DEV_NET_TABLE), np.random.default_rng(BOOTSTRAP_SEED))
    write_headroom(table, read_agency_table(RESULTS_DIR / "hand_agency.csv"))

    commit, uncommitted_code = git_state(REPO_ROOT)
    summary = {"playout_files": PLAYOUT_FILES, "decile_table": DEV_NET_TABLE.name,
               "git_commit": commit, "uncommitted_code": uncommitted_code}
    (RESULTS_DIR / "headroom.json").write_text(json.dumps(summary, indent=2) + "\n")

    for row in table:
        print(f"{row['field']:9} {row['measure']:23} {row['bin']:>3}  n={row['n']:5}  "
              f"{row['value']:.3f} [{row['low']:.3f}, {row['high']:.3f}]")


if __name__ == "__main__":
    main()
