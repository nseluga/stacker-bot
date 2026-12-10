"""
Value figures for the `specialist_analysis` stage: how honest the net's Q is, and how reliable its
move ranking is.

Stage plan `specialist_analysis`, stage 3: N3 Q calibration, and the opening-strength add-on. A2 rank
value and A3 error cells live in scripts/error_tests/rank_value.py and error_tests/error_cells.py. Diagnostic only: dev deals (seed 22), no claims
about the confirm nets.

N3 mechanism. Q is trained on the hand's final points for the seat (2 for first out, 1 for second,
0 otherwise; dmc.py, Eq. 8), so an honest Q equals, on average, the points the seat goes on to
score. The reliability view (Guo et al. 2017, here for a predicted mean, not a class) sorts
decisions into Q deciles and puts each bin's mean Q beside its mean points; bias is points − Q, and
squared error is the proper score for a predicted mean (Gneiting & Raftery 2007). Every mean comes
with a 95% CI from resampling whole deals (style_profiles.share_with_bootstrap_ci with a numeric
value), because one deal's decisions share its cards and its final points.
Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/plot_value_profiles.py --figure calibration
    PYTHONPATH=src .venv/bin/python scripts/plot_value_profiles.py --figure opening-strength
"""

import argparse
import csv
import functools
import json
from pathlib import Path

import matplotlib

# Draw to files only, no window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plot_style_profiles import LEGAL_MOVE_BINS, NET_W1024, W1024_SEED_TABLES

from stacker.style_profiles import OWN_CARDS_BINS, bin_label, share_with_bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "runs" / "specialist_analysis"
RESULTS_DIR = REPO_ROOT / "results" / "specialist_analysis"

# The dev net (seed 20, W1024): the net M5 search uses, drawn beside the pooled confirm seeds.
DEV_NET = "dev net"
DEV_NET_TABLE = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4_dev_n1000_seed22.jsonl"
# The seed label of pooled rows (every seed together); per-seed rows carry "seed 0" ...
ALL_SEEDS = "all"

# Reliability bins: equal-count Q bins, so every bin holds a tenth of the decisions.
Q_BIN_COUNT = 10

# The four views of the table: Q deciles of choices, Q deciles of forced turns (decision log
# 2026-12-05: forced turns kept, split out), and bias by situation and by legal-move count.
CHOICE_DECILES = "choice Q decile"
FORCED_DECILES = "forced Q decile"
SITUATION = "situation"
LEGAL_MOVES = "legal moves"


# Figure. The two nets take the dataviz categorical slots 1 and 2; each W1024 seed is a small light
# dot in the pooled net's colour. Text stays in the charcoal ink.
GROUP_COLOURS = {DEV_NET: "#257de0", NET_W1024: "#f47230"}
INK = "#3a3630"
SEED_DOT_ALPHA = 0.45
SEED_DOT_SIZE = 3
GROUP_DOT_SIZE = 5
# Each group's bias dots sit a little above or below its cell's row, so the two never overlap.
GROUP_ROW_OFFSET = {DEV_NET: -0.15, NET_W1024: 0.15}
FIGURE_SIZE = (16, 5.5)
PANEL_FONT_SIZE = 9
SAVE_DPI = 150
# One bootstrap seed for the whole figure, so a rerun redraws the same CIs.
CALIBRATION_BOOTSTRAP_SEED = 3


def chosen_q(row):
    """The net's Q of the move it played: its predicted final points."""
    return row["chosen_q"]


def final_points(row):
    """The points the seat scored when the hand ended (2, 1 or 0)."""
    return row["final_points"]


def points_minus_q(row):
    """Bias of one decision: positive when the net scored more than it predicted."""
    return row["final_points"] - row["chosen_q"]


def squared_error(row):
    """Squared error of one decision's Q against the points scored."""
    return (row["final_points"] - row["chosen_q"]) ** 2


# Each measure is averaged per bin: Q and points for the reliability diagram, then bias and error.
MEASURES = {"Q": chosen_q, "points": final_points, "bias": points_minus_q, "squared error": squared_error}


def read_all_rows(table_path):
    """Every row of one decision table, forced turns included (N3 splits them out)."""
    rows = []
    with open(table_path) as table_file:
        for line in table_file:
            rows.append(json.loads(line))
    return rows


def load_value_groups(tables_dir=TABLES_DIR):
    """
    Reads the stage 1 tables the value figures draw, forced turns included.
    Returns {DEV_NET: rows, NET_W1024: rows of seeds 0-2 pooled, each tagged with seed_table}.
    """
    groups = {DEV_NET: read_all_rows(tables_dir / DEV_NET_TABLE)}
    pooled_rows = []
    for seed_label, table_name in W1024_SEED_TABLES.items():
        for row in read_all_rows(tables_dir / table_name):
            row["seed_table"] = seed_label
            pooled_rows.append(row)
    groups[NET_W1024] = pooled_rows
    return groups


def decile_edges(rows):
    """The Q_BIN_COUNT - 1 inner edges that split these rows' chosen Q into equal-count bins."""
    q_values = []
    for row in rows:
        q_values.append(row["chosen_q"])
    inner_steps = np.arange(1, Q_BIN_COUNT) / Q_BIN_COUNT
    return np.quantile(q_values, inner_steps)


def q_decile(edges, row):
    """The row's Q bin, "01" (lowest Q) to "10"; a Q equal to an edge goes to the bin above it."""
    bin_index = int(np.searchsorted(edges, row["chosen_q"], side="right")) + 1
    return f"{bin_index:02d}"


def situation_of(row):
    """Lead or follow, and the own-cards bin: e.g. "follow 1-3"."""
    if row["leading"]:
        side = "lead"
    else:
        side = "follow"
    return side + " " + bin_label(row["own_cards_left"], OWN_CARDS_BINS)


def legal_move_bin(row):
    """The legal-move bin of the row, as in the N5 figures (2, 3-4, 5-8, 9-16, 17+)."""
    return bin_label(row["legal_moves"], LEGAL_MOVE_BINS)


def view_bin_names():
    """Every view's bins in drawing order, so the table reads in a fixed order."""
    decile_names = []
    for bin_index in range(1, Q_BIN_COUNT + 1):
        decile_names.append(f"{bin_index:02d}")
    situation_names = []
    for side in ["lead", "follow"]:
        for _low, _high, own_label in OWN_CARDS_BINS:
            situation_names.append(side + " " + own_label)
    legal_names = []
    for _low, _high, legal_label in LEGAL_MOVE_BINS:
        legal_names.append(legal_label)
    return {CHOICE_DECILES: decile_names, FORCED_DECILES: decile_names, SITUATION: situation_names,
            LEGAL_MOVES: legal_names}


def seed_labels(rows):
    """ALL_SEEDS, then each seed_table label the rows carry (none for a single net)."""
    labels = [ALL_SEEDS]
    for row in rows:
        if "seed_table" in row and row["seed_table"] not in labels:
            labels.append(row["seed_table"])
    return labels


def calibration_table(groups, rng):
    """
    N3: the net's Q against the points it went on to score, per view and bin.
    groups: {group name: decision-table rows with chosen_q and final_points, forced turns
      included}; pooled seeds carry seed_table, which adds per-seed rows for the dots.
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (view, group, seed, bin, measure, n, value, low, high), one per
      (view, group, seed, bin, measure); measure is Q, points, bias (points − Q) or squared error.
    Raises ValueError if a view's bins do not hold each of its rows exactly once.

    Views: CHOICE_DECILES and FORCED_DECILES put choice and forced turns into equal-count Q bins
    (edges from the group's pooled rows, so each seed's dot sits in the same Q range as its bin);
    SITUATION and LEGAL_MOVES split choices by lead/follow × own cards and by legal-move count.
    """
    bin_names = view_bin_names()
    table = []
    for group, rows in groups.items():
        # Choices and forced turns never share a bin: a forced turn has no decision to judge.
        choice_rows = []
        forced_rows = []
        for row in rows:
            if row["forced"]:
                forced_rows.append(row)
            else:
                choice_rows.append(row)

        views = [
            (CHOICE_DECILES, choice_rows, functools.partial(q_decile, decile_edges(choice_rows))),
            (FORCED_DECILES, forced_rows, functools.partial(q_decile, decile_edges(forced_rows))),
            (SITUATION, choice_rows, situation_of),
            (LEGAL_MOVES, choice_rows, legal_move_bin),
        ]
        for view, view_rows, bin_of_row in views:
            for seed in seed_labels(rows):
                # The pooled rows, or one seed's rows of this view.
                seed_rows = []
                for row in view_rows:
                    if seed == ALL_SEEDS or row["seed_table"] == seed:
                        seed_rows.append(row)

                for measure, value_of_row in MEASURES.items():
                    by_bin = share_with_bootstrap_ci(seed_rows, bin_of_row, value_of_row, rng)

                    # Every row of the view lands in exactly one bin.
                    binned_rows = 0
                    for n, _value, _low, _high in by_bin.values():
                        binned_rows += n
                    if binned_rows != len(seed_rows):
                        raise ValueError(f"{view} {group} {seed}: {binned_rows} binned of {len(seed_rows)} rows")

                    for bin_name in bin_names[view]:
                        if bin_name not in by_bin:
                            continue
                        n, value, low, high = by_bin[bin_name]
                        table.append({"view": view, "group": group, "seed": seed, "bin": bin_name,
                                      "measure": measure, "n": n, "value": value, "low": low, "high": high})
    return table


# Add-on (Nate, 2026-12-07): how much the dealt hand decides the result. Points for going out first.
WIN_POINTS = 2
EXPLAINED_SHARE = "explained share"


def went_out_first(row):
    """True when the seat went out first (the win)."""
    return row["final_points"] == WIN_POINTS


def opening_decisions(rows):
    """Each (deal, seat)'s first decision of the deal (lowest turn_index): one row per hand dealt."""
    opening_by_seat = {}
    for row in rows:
        key = (row["deal"], row["seat"])
        if key not in opening_by_seat:
            opening_by_seat[key] = row
        elif row["turn_index"] < opening_by_seat[key]["turn_index"]:
            opening_by_seat[key] = row
    return list(opening_by_seat.values())


def opening_strength_table(rows, rng):
    """
    Add-on: how much the hand a seat is dealt decides its points, in dev-net self-play.
    rows: one decision table (stage 1 dev-net rows, forced turns included).
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (bin, measure, n, value, low, high): per opening-Q decile ("01" lowest),
      the mean opening Q, mean points and win share, each with a deal-bootstrap CI; then one
      EXPLAINED_SHARE row (bin "all", no CI): the share of the variance in points the deciles explain.

    How: a seat's opening strength is the net's Q at its first decision of the deal (lowest
    turn_index), the net's own read of its 13 cards before it has played a card. Seats go into
    equal-count deciles of that Q. The explained share (η²) is the between-decile sum of squares
    over the total sum of squares of points: 1 means the opening hand fixes the result, 0 means it
    tells nothing. Limits: the measure is the net's judgment, so a blind spot in the net is a blind
    spot here; a seat that acts after others has already seen up to 3 plays.
    """
    opening_rows = opening_decisions(rows)

    # Equal-count deciles of the opening Q (the same edges and bin names as N3).
    bin_of_row = functools.partial(q_decile, decile_edges(opening_rows))

    # Per decile: mean opening Q, mean points, win share, each with a deal-bootstrap CI.
    table = []
    for measure, value_of_row in [("Q", chosen_q), ("points", final_points), ("win share", went_out_first)]:
        by_bin = share_with_bootstrap_ci(opening_rows, bin_of_row, value_of_row, rng)
        for bin_name in sorted(by_bin):
            n, value, low, high = by_bin[bin_name]
            table.append({"bin": bin_name, "measure": measure, "n": n, "value": value, "low": low, "high": high})

    # η²: how far the decile means sit from the overall mean, against how far single seats do.
    points_by_bin = {}
    all_points = []
    for row in opening_rows:
        bin_name = bin_of_row(row)
        if bin_name not in points_by_bin:
            points_by_bin[bin_name] = []
        points_by_bin[bin_name].append(row["final_points"])
        all_points.append(row["final_points"])
    grand_mean = np.mean(all_points)
    total_squares = np.sum((np.array(all_points) - grand_mean) ** 2)
    between_squares = 0.0
    for bin_points in points_by_bin.values():
        between_squares += len(bin_points) * (np.mean(bin_points) - grand_mean) ** 2
    table.append({"bin": "all", "measure": EXPLAINED_SHARE, "n": len(opening_rows),
                  "value": float(between_squares / total_squares), "low": "", "high": ""})
    return table


def view_rows(table, view, group, seed, measure):
    """The table's rows for one view, group, seed and measure, keyed by bin, in drawing order."""
    rows_by_bin = {}
    for row in table:
        if (row["view"], row["group"], row["seed"], row["measure"]) == (view, group, seed, measure):
            rows_by_bin[row["bin"]] = row
    return rows_by_bin


def draw_reliability_panel(axes, table, view, groups):
    """
    One reliability diagram: each Q bin's mean Q (x) against its mean points (y), with the points'
    95% CI as a vertical bar; the dashed diagonal is a perfectly honest Q. Seeds are light dots.
    """
    for group in groups:
        q_by_bin = view_rows(table, view, group, ALL_SEEDS, "Q")
        points_by_bin = view_rows(table, view, group, ALL_SEEDS, "points")
        mean_q = []
        mean_points = []
        error_below = []
        error_above = []
        for bin_name, points_row in points_by_bin.items():
            mean_q.append(q_by_bin[bin_name]["value"])
            mean_points.append(points_row["value"])
            error_below.append(points_row["value"] - points_row["low"])
            error_above.append(points_row["high"] - points_row["value"])
        axes.errorbar(mean_q, mean_points, yerr=[error_below, error_above], fmt="o-", linewidth=1,
                      markersize=GROUP_DOT_SIZE, color=GROUP_COLOURS[group], label=group)

        # The per-seed dots: each seed's own mean Q and points in the pooled bins.
        for seed in seed_labels(groups[group])[1:]:
            seed_q_by_bin = view_rows(table, view, group, seed, "Q")
            seed_q = []
            seed_points = []
            for bin_name, points_row in view_rows(table, view, group, seed, "points").items():
                seed_q.append(seed_q_by_bin[bin_name]["value"])
                seed_points.append(points_row["value"])
            axes.plot(seed_q, seed_points, "o", markersize=SEED_DOT_SIZE, alpha=SEED_DOT_ALPHA,
                      color=GROUP_COLOURS[group])

    # The honest line, over the whole points range (0 to 2).
    axes.plot([0, 2], [0, 2], "--", linewidth=1, color=INK)
    axes.set_xlabel("mean Q (predicted points)", color=INK)
    axes.set_ylabel("mean points scored", color=INK)
    axes.set_title(view + "s (equal-count bins)", color=INK, fontsize=PANEL_FONT_SIZE + 1)
    axes.legend(frameon=False, fontsize=PANEL_FONT_SIZE)


def draw_bias_panel(axes, table, groups):
    """
    Bias (points − Q) by situation cell and by legal-move bin, one row per cell, each group a dot
    with its 95% CI; right of the 0 line the net scores more than it predicted.
    """
    bin_names = view_bin_names()
    cell_labels = []
    for view in [SITUATION, LEGAL_MOVES]:
        for bin_name in bin_names[view]:
            cell_labels.append((view, bin_name))

    for group in groups:
        rows_by_view = {SITUATION: view_rows(table, SITUATION, group, ALL_SEEDS, "bias"),
                        LEGAL_MOVES: view_rows(table, LEGAL_MOVES, group, ALL_SEEDS, "bias")}
        positions = []
        biases = []
        error_below = []
        error_above = []
        for position, (view, bin_name) in enumerate(cell_labels):
            if bin_name not in rows_by_view[view]:
                continue
            row = rows_by_view[view][bin_name]
            positions.append(position + GROUP_ROW_OFFSET[group])
            biases.append(row["value"])
            error_below.append(row["value"] - row["low"])
            error_above.append(row["high"] - row["value"])
        axes.errorbar(biases, positions, xerr=[error_below, error_above], fmt="o", linewidth=1,
                      markersize=GROUP_DOT_SIZE, color=GROUP_COLOURS[group], label=group)

    # Row labels: "legal moves 5-8" for the legal-move rows, the cell's own name for situations.
    tick_labels = []
    for view, bin_name in cell_labels:
        if view == LEGAL_MOVES:
            tick_labels.append("legal moves " + bin_name)
        else:
            tick_labels.append(bin_name)
    axes.set_yticks(range(len(cell_labels)))
    axes.set_yticklabels(tick_labels, fontsize=PANEL_FONT_SIZE)
    axes.invert_yaxis()
    axes.axvline(0, linestyle="--", linewidth=1, color=INK)
    axes.set_xlabel("bias: mean points − mean Q", color=INK)
    axes.set_title("bias by situation and legal moves (choices)", color=INK, fontsize=PANEL_FONT_SIZE + 1)
    axes.legend(frameon=False, fontsize=PANEL_FONT_SIZE)


def write_calibration(table, groups, results_dir=RESULTS_DIR):
    """
    Writes N3: calibration.csv (every row of the table) and calibration.png, three panels: the
    reliability diagram of choices, the one of forced turns, and bias by cell. groups is the dict
    calibration_table read, for the seed labels. Returns the PNG's path.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "calibration.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    figure, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE)
    draw_reliability_panel(axes[0], table, CHOICE_DECILES, groups)
    draw_reliability_panel(axes[1], table, FORCED_DECILES, groups)
    draw_bias_panel(axes[2], table, groups)
    figure.suptitle("N3: is Q honest? Q is trained on final points (2/1/0); dev deals, seed 22, "
                    "95% CI by deal; light dots are W1024 seeds 0-2", color=INK, fontsize=PANEL_FONT_SIZE + 2)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    png_path = results_dir / "calibration.png"
    figure.savefig(png_path, dpi=SAVE_DPI)
    plt.close(figure)
    return png_path


# Chance lines for one seat of four: 3 points per hand (2 + 1) shared by 4 seats, and 1 winner in 4.
MEAN_POINTS_PER_SEAT = 3 / 4
CHANCE_WIN_SHARE = 1 / 4
OPENING_FIGURE_SIZE = (12, 4.5)


def write_opening_strength(table, results_dir=RESULTS_DIR):
    """
    Writes the add-on: opening_strength.csv (every row of the table) and opening_strength.png, two
    panels by opening-Q decile (01 = the weakest tenth of opening hands): mean points with the
    net's mean opening Q beside it, and win share (first out), each with its 95% deal-bootstrap CI
    and a dashed line at the value a seat gets with no hand information.
    table: the rows of opening_strength_table. Returns the PNG's path.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "opening_strength.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    # Split the table into one line per measure, and pull out the explained share for the title.
    lines = {"Q": [], "points": [], "win share": []}
    explained_share = None
    for row in table:
        if row["measure"] == EXPLAINED_SHARE:
            explained_share = row["value"]
        else:
            lines[row["measure"]].append(row)

    figure, axes = plt.subplots(1, 2, figsize=OPENING_FIGURE_SIZE)
    colour = GROUP_COLOURS[DEV_NET]
    panels = [
        (axes[0], "points", MEAN_POINTS_PER_SEAT, "mean points scored (0, 1 or 2)", "average seat"),
        (axes[1], "win share", CHANCE_WIN_SHARE, "share of hands won (out first)", "1 in 4"),
    ]
    for panel, measure, chance_value, y_label, chance_label in panels:
        # Each decile's value with its CI as an error bar (distance from the value to each end).
        positions = []
        values = []
        errors = [[], []]
        for position, row in enumerate(lines[measure]):
            positions.append(position)
            values.append(row["value"])
            errors[0].append(row["value"] - row["low"])
            errors[1].append(row["high"] - row["value"])
        panel.errorbar(positions, values, yerr=errors, fmt="o-", linewidth=1, markersize=GROUP_DOT_SIZE,
                       color=colour, label=measure)
        panel.axhline(chance_value, linestyle="--", linewidth=1, color=INK, label=chance_label)
        panel.set_xticks(positions)
        tick_labels = []
        for row in lines[measure]:
            tick_labels.append(row["bin"])
        panel.set_xticklabels(tick_labels)
        panel.set_xlabel("opening hand strength decile (net's Q at first decision; 01 = weakest)", color=INK)
        panel.set_ylabel(y_label, color=INK)

    # The net's own opening Q beside the points it scored: hollow markers on the points panel.
    q_values = []
    for row in lines["Q"]:
        q_values.append(row["value"])
    axes[0].plot(range(len(q_values)), q_values, "o", markerfacecolor="none", markersize=GROUP_DOT_SIZE + 2,
                 color=INK, label="net's opening Q")
    for panel in axes:
        panel.legend(frameon=False, fontsize=PANEL_FONT_SIZE)

    figure.suptitle(f"Add-on: how much the dealt hand decides the result (opening-strength decile explains "
                    f"{explained_share:.0%} of the variance in points)\nDev-net self-play, 1,000 dev deals "
                    f"(seed 22) × 4 seats; 95% CI by deal", color=INK, fontsize=PANEL_FONT_SIZE + 2)
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    png_path = results_dir / "opening_strength.png"
    figure.savefig(png_path, dpi=SAVE_DPI)
    plt.close(figure)
    return png_path


# The figures main can build, both from the stage 1 tables: N3 and the add-on.
CALIBRATION = "calibration"
OPENING_STRENGTH = "opening-strength"


def main():
    """Builds one figure (--figure, see the choices) with one seeded bootstrap stream."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=[CALIBRATION, OPENING_STRENGTH],
                        default=CALIBRATION)
    figure = parser.parse_args().figure
    rng = np.random.default_rng(CALIBRATION_BOOTSTRAP_SEED)

    if figure == CALIBRATION:
        groups = load_value_groups()
        print(write_calibration(calibration_table(groups, rng), groups))
    else:
        print(write_opening_strength(opening_strength_table(read_all_rows(TABLES_DIR / DEV_NET_TABLE), rng)))


if __name__ == "__main__":
    main()
