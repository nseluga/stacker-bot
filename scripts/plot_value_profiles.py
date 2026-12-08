"""
Value figures for the `specialist_analysis` stage: how honest the net's Q is, and how reliable its
move ranking is.

Stage plan `specialist_analysis`, stage 3 (N3 Q calibration; later A2 ranking reliability and A3
systematic errors from the real-deal playouts). Diagnostic only: dev deals (seed 22), no claims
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
    PYTHONPATH=src .venv/bin/python scripts/plot_value_profiles.py --figure rank-value
    PYTHONPATH=src .venv/bin/python scripts/plot_value_profiles.py --figure error-cells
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

from stacker.style_profiles import OPPONENT_DANGER_BINS, OWN_CARDS_BINS, PASS_LABEL, bin_label, phase_cells, share_with_bootstrap_ci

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

# A2 reads the real-deal playout tables (scripts/build_playout_values.py), one per opponent field.
PLAYOUT_TABLES = {
    "self": "playouts_self_dev_n1000_seed22.jsonl",
    "heuristic": "playouts_heuristic_dev_n500_seed22.jsonl",
}
# The net's ranks shown one by one; every move ranked lower shares the last bin. Rank 1 holds only
# moves tied with the chosen one at the top Q.
LAST_SINGLE_RANK = 8
LOWER_RANKS = "9+"
# The A2 views: every choice together, then split by legal-move count.
ALL_CHOICES = "all choices"
# The A2 measures: the mean playout gap (move − chosen move), and the share of moves that scored
# strictly more than the chosen move in their playout.
GAP = "gap to chosen"
BEATS_CHOSEN = "beats chosen"

# A3 measures, each a paired playout gap (alternative − chosen move, points) where above 0 means the
# alternative scored more: the net's runner-up (2nd-highest Q) against its pick, and on follows the
# pass swap, split by which way the net went.
RUNNER_UP = "runner-up - chosen"
PLAYED_SHOULD_PASS = "pass - chosen play"
PASSED_SHOULD_PLAY = "top play - pass"
A3_MEASURES = [RUNNER_UP, PLAYED_SHOULD_PASS, PASSED_SHOULD_PLAY]
# A3 cells: the stage 2 situation grid (own cards × nearest rival's cards), and the pattern pair
# (what the net played → the alternative it passed over); both split by lead and follow.
SITUATION_CELL = "situation cell"
PATTERN_PAIR = "pattern pair"
# Agreement label when every field flags the same cell.
ALL_FIELDS = "both"
# A cell is flagged only with at least this many distinct deals: with few deals the deal bootstrap
# redraws the same few hands and its CI comes out far too narrow (one deal gives a zero-width CI).
# A rule of thumb, not a sourced cutoff (Nate, 2026-12-07).
MIN_CELL_DEALS = 20
# A3 figure: the situation panels drawn per field, as (measure, side); the gap colour scale in points
# is fixed so panels compare (red: the alternative scored more, an error; blue: the net's pick did).
A3_PANELS = [(RUNNER_UP, "lead"), (RUNNER_UP, "follow"), (PLAYED_SHOULD_PASS, "follow"), (PASSED_SHOULD_PLAY, "follow")]
GAP_COLOUR_LIMIT = 0.5
THIN_CELL_COLOUR = "#e8e6e3"
FLAG_LINE_WIDTH = 2.5
A3_PANEL_SIZE = (4.2, 4.2)
# Gaps this far from 0 sit on a dark cell, so their text is drawn light.
DARK_CELL_GAP = 0.3
LIGHT_TEXT = "#ffffff"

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
# A2 figure: one colour per opponent field (categorical slots 1 and 2); the legal-move panels use one
# hue, light (few moves) to dark (many), since the bins are ordered.
FIELD_COLOURS = {"self": "#257de0", "heuristic": "#f47230"}
LEGAL_RAMP_LIGHTEST = 0.35
LEGAL_RAMP_DARKEST = 0.95
RANK_VALUE_FIGURE_SIZE = (17, 5)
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


def rank_bin(rank):
    """The net's rank of a move as an A2 bin: "1" to "8", then LOWER_RANKS."""
    if rank > LAST_SINGLE_RANK:
        return LOWER_RANKS
    else:
        return str(rank)


def rank_bin_names():
    """The A2 rank bins in drawing order: "1" ... "8", "9+"."""
    names = []
    for rank in range(1, LAST_SINGLE_RANK + 1):
        names.append(str(rank))
    names.append(LOWER_RANKS)
    return names


def load_playout_rows(tables_dir=TABLES_DIR):
    """Reads the playout tables written so far: {field: rows} (a run in progress gives its finished deals)."""
    rows_by_field = {}
    for field, table_name in PLAYOUT_TABLES.items():
        rows_by_field[field] = read_all_rows(tables_dir / table_name)
    return rows_by_field


def move_gap_rows(choice_rows):
    """
    One row per move the net did not play: its deal, the choice's legal-move bin, the net's rank of
    the move as a bin, its playout gap (move − chosen move, points) and whether that gap is above 0.
    choice_rows: playout-table rows (net choices with net_rank, playout_values, chosen_index).
    """
    gap_rows = []
    for row in choice_rows:
        chosen_value = row["playout_values"][row["chosen_index"]]
        for move_index in range(len(row["playout_values"])):
            if move_index == row["chosen_index"]:
                continue
            gap = row["playout_values"][move_index] - chosen_value
            gap_rows.append({"deal": row["deal"], "legal_bin": legal_move_bin(row),
                             "rank_bin": rank_bin(row["net_rank"][move_index]), "gap": gap, "beats": gap > 0})
    return gap_rows


def rank_value_table(rows_by_field, rng):
    """
    A2: how much worse each move the net ranked lower really scored than the move it played.
    rows_by_field: {field: playout-table rows}, as load_playout_rows returns them.
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (field, view, bin, rank, measure, n, value, low, high): per field, for
      all choices (bin ALL_CHOICES) and per legal-move bin, per rank bin, the mean GAP and the
      BEATS_CHOSEN share, each with a 95% CI from resampling whole deals (all four rotations of a
      heuristic-field deal go together).

    Mechanism. Every legal move was played out from the same copy of the deal and rng, so a move's
    gap to the chosen move is a paired comparison on one deal: noisy one by one, unbiased averaged.
    The averages weight moves, not choices: a choice with many low-ranked moves adds each of them.
    """
    legal_names = view_bin_names()[LEGAL_MOVES]
    rank_names = rank_bin_names()
    measures = {GAP: lambda gap_row: gap_row["gap"], BEATS_CHOSEN: lambda gap_row: gap_row["beats"]}

    table = []
    for field, choice_rows in rows_by_field.items():
        gap_rows = move_gap_rows(choice_rows)
        for measure, value_of_row in measures.items():
            # All choices: grouped by rank alone.
            by_rank = share_with_bootstrap_ci(gap_rows, lambda gap_row: gap_row["rank_bin"], value_of_row, rng)
            for rank in rank_names:
                if rank in by_rank:
                    n, value, low, high = by_rank[rank]
                    table.append({"field": field, "view": ALL_CHOICES, "bin": ALL_CHOICES, "rank": rank,
                                  "measure": measure, "n": n, "value": value, "low": low, "high": high})

            # Per legal-move bin: grouped by (legal-move bin, rank), in one resampling stream.
            by_cell = share_with_bootstrap_ci(
                gap_rows, lambda gap_row: (gap_row["legal_bin"], gap_row["rank_bin"]), value_of_row, rng
            )
            for legal_name in legal_names:
                for rank in rank_names:
                    if (legal_name, rank) in by_cell:
                        n, value, low, high = by_cell[(legal_name, rank)]
                        table.append({"field": field, "view": LEGAL_MOVES, "bin": legal_name, "rank": rank,
                                      "measure": measure, "n": n, "value": value, "low": low, "high": high})
    return table


def highest_q_index(q_values, skipped_index):
    """The index of the highest Q, leaving out skipped_index (ties keep the first)."""
    best_index = None
    for index in range(len(q_values)):
        if index == skipped_index:
            continue
        if best_index is None or q_values[index] > q_values[best_index]:
            best_index = index
    return best_index


def choice_gap_rows(row):
    """
    The A3 gaps of one net choice, one dict per measure that applies: deal, measure, gap
    (alternative − chosen, points), side ("lead" or "follow"), the situation cell
    ("own 4-8 · rival 2-3") and the pattern pair ("single → pass").
    row: a playout-table row (q_values, playout_values, chosen_index, move_patterns, phase fields).

    The runner-up is the unchosen move with the highest Q, picked before any playout, so its mean
    gap is not inflated by luck the way the best playout would be. The pass swap applies only to
    follows where passing was legal: if the net played, the alternative is pass; if it passed, the
    alternative is its top-Q play.
    """
    values = row["playout_values"]
    patterns = row["move_patterns"]
    chosen = row["chosen_index"]
    if row["leading"]:
        side = "lead"
    else:
        side = "follow"
    own_bin, danger_bin = phase_cells(row)
    situation = f"own {own_bin} · rival {danger_bin}"

    # (measure, index of the alternative move) for each gap this choice has.
    alternatives = [(RUNNER_UP, highest_q_index(row["q_values"], chosen))]
    if side == "follow" and PASS_LABEL in patterns:
        pass_index = patterns.index(PASS_LABEL)
        if chosen == pass_index:
            alternatives.append((PASSED_SHOULD_PLAY, highest_q_index(row["q_values"], pass_index)))
        else:
            alternatives.append((PLAYED_SHOULD_PASS, pass_index))

    gap_rows = []
    for measure, alternative in alternatives:
        gap_rows.append({"deal": row["deal"], "measure": measure, "gap": values[alternative] - values[chosen],
                         "side": side, SITUATION_CELL: situation,
                         PATTERN_PAIR: patterns[chosen] + " → " + patterns[alternative]})
    return gap_rows


def cell_of(measure, view, gap_row):
    """The A3 group of a gap row: (side, cell) for the given measure and view, None for other measures."""
    if gap_row["measure"] != measure:
        return None
    return (gap_row["side"], gap_row[view])


def error_cell_table(rows_by_field, rng):
    """
    A3: where the net's pick scores systematically worse than an alternative it had.
    rows_by_field: {field: playout-table rows}, as load_playout_rows returns them.
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts (field, measure, view, side, cell, n, value, low, high, flagged,
      agreement, lost_per_game): per field, per A3 measure, per view (SITUATION_CELL, PATTERN_PAIR),
      per (side, cell), the mean gap with a 95% CI from resampling whole deals.
      deals: the distinct deals in the cell.
      flagged: the CI's low end is above 0 (the alternative really scored more on average) and the
        cell holds at least MIN_CELL_DEALS deals.
      agreement: ALL_FIELDS if every field flags this cell, "<field> only" if one does, "" if none.
      lost_per_game: mean gap × the cell's choices ÷ games played, so a common small error and a
        rare large one compare in points a fix would win back per game.
    """
    table = []
    for field, choice_rows in rows_by_field.items():
        # Gap rows of every choice, and the games they came from (a heuristic-field deal is 4 games).
        gap_rows = []
        games = set()
        for row in choice_rows:
            games.add((row["deal"], row["rotation"]))
            gap_rows.extend(choice_gap_rows(row))

        for measure in A3_MEASURES:
            for view in [SITUATION_CELL, PATTERN_PAIR]:
                group_of_row = functools.partial(cell_of, measure, view)
                by_cell = share_with_bootstrap_ci(gap_rows, group_of_row, lambda gap_row: gap_row["gap"], rng)

                # The distinct deals in each cell, for the MIN_CELL_DEALS rule.
                deals_in_cell = {}
                for gap_row in gap_rows:
                    key = group_of_row(gap_row)
                    if key is None:
                        continue
                    if key not in deals_in_cell:
                        deals_in_cell[key] = set()
                    deals_in_cell[key].add(gap_row["deal"])

                for (side, cell), (n, value, low, high) in by_cell.items():
                    deals = len(deals_in_cell[(side, cell)])
                    flagged = low > 0 and deals >= MIN_CELL_DEALS
                    table.append({"field": field, "measure": measure, "view": view, "side": side, "cell": cell,
                                  "n": n, "deals": deals, "value": value, "low": low, "high": high,
                                  "flagged": flagged, "agreement": "", "lost_per_game": value * n / len(games)})

    # Which fields flag each cell.
    flagging_fields = {}
    for table_row in table:
        key = (table_row["measure"], table_row["view"], table_row["side"], table_row["cell"])
        if key not in flagging_fields:
            flagging_fields[key] = []
        if table_row["flagged"]:
            flagging_fields[key].append(table_row["field"])
    for table_row in table:
        fields = flagging_fields[(table_row["measure"], table_row["view"], table_row["side"], table_row["cell"])]
        if len(fields) == len(rows_by_field) and len(fields) > 1:
            table_row["agreement"] = ALL_FIELDS
        elif len(fields) == 1:
            table_row["agreement"] = fields[0] + " only"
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


def situation_grid(table, field, measure, side):
    """
    One A3 situation panel as arrays laid out like stage 2's: rows are the nearest rival's cards
    (9-13 at the top, 1 at the bottom), columns own cards (9-13 left, 1-3 right).
    Returns values, deals and flagged, each [4, 3]; cells with no choices hold nan, 0, False.
    """
    danger_labels = []
    for _low, _high, label in OPPONENT_DANGER_BINS:
        danger_labels.append(label)
    own_labels = []
    for _low, _high, label in OWN_CARDS_BINS:
        own_labels.append(label)

    # The cell text choice_gap_rows writes, mapped to its (row, column).
    position_of_cell = {}
    for row_index, danger_label in enumerate(danger_labels):
        for column_index, own_label in enumerate(own_labels):
            position_of_cell[f"own {own_label} · rival {danger_label}"] = (row_index, column_index)

    values = np.full((len(danger_labels), len(own_labels)), np.nan)
    deals = np.zeros((len(danger_labels), len(own_labels)), dtype=int)
    flagged = np.zeros((len(danger_labels), len(own_labels)), dtype=bool)
    for row in table:
        if (row["field"], row["measure"], row["view"], row["side"]) != (field, measure, SITUATION_CELL, side):
            continue
        position = position_of_cell[row["cell"]]
        values[position] = row["value"]
        deals[position] = row["deals"]
        flagged[position] = row["flagged"]
    return values, deals, flagged


def write_error_cells(table, results_dir=RESULTS_DIR):
    """
    Writes A3: error_cells.csv (every cell), error_cells_ranked.csv (flagged cells only, most points
    lost per game first) and error_cells.png: per field, a heat map of each gap over the situation
    grid. Red means the alternative scored more (an error), blue that the net's pick did; cells under
    MIN_CELL_DEALS deals are grey with no colour, and flagged cells get a dark border.
    Returns (the PNG's path, the ranked rows).
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(table[0].keys())
    with open(results_dir / "error_cells.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    # Ranked list: the flagged cells of both views, largest points lost per game first.
    flagged_rows = []
    for row in table:
        if row["flagged"]:
            flagged_rows.append(row)
    ranked = sorted(flagged_rows, key=lambda row: row["lost_per_game"], reverse=True)
    with open(results_dir / "error_cells_ranked.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in ranked:
            writer.writerow(row)

    fields = []
    for row in table:
        if row["field"] not in fields:
            fields.append(row["field"])

    figure, axes = plt.subplots(len(fields), len(A3_PANELS), squeeze=False, layout="constrained",
                                figsize=(A3_PANEL_SIZE[0] * len(A3_PANELS), A3_PANEL_SIZE[1] * len(fields)))
    colour_map = plt.get_cmap("RdBu_r").copy()
    colour_map.set_bad(THIN_CELL_COLOUR)
    image = None
    for field_index, field in enumerate(fields):
        for panel_index, (measure, side) in enumerate(A3_PANELS):
            panel = axes[field_index, panel_index]
            values, deals, flagged = situation_grid(table, field, measure, side)

            # Cells under the deal minimum (or empty) get no colour.
            thin = deals < MIN_CELL_DEALS
            image = panel.imshow(np.ma.masked_where(thin, values), cmap=colour_map,
                                 vmin=-GAP_COLOUR_LIMIT, vmax=GAP_COLOUR_LIMIT)

            # Each cell: its gap and deal count; a dark border where the CI clears 0.
            for row_index in range(values.shape[0]):
                for column_index in range(values.shape[1]):
                    if deals[row_index, column_index] == 0:
                        continue
                    # Light text on a dark cell, ink elsewhere (thin cells are grey, so always ink).
                    text_colour = INK
                    if not thin[row_index, column_index] and abs(values[row_index, column_index]) > DARK_CELL_GAP:
                        text_colour = LIGHT_TEXT
                    panel.text(column_index, row_index,
                               f"{values[row_index, column_index]:+.2f}\n{deals[row_index, column_index]} deals",
                               ha="center", va="center", fontsize=PANEL_FONT_SIZE - 1, color=text_colour)
                    if flagged[row_index, column_index]:
                        panel.add_patch(plt.Rectangle((column_index - 0.5, row_index - 0.5), 1, 1, fill=False,
                                                      edgecolor=INK, linewidth=FLAG_LINE_WIDTH))

            own_labels = []
            for _low, _high, label in OWN_CARDS_BINS:
                own_labels.append(label)
            danger_labels = []
            for _low, _high, label in OPPONENT_DANGER_BINS:
                danger_labels.append(label)
            panel.set_xticks(range(len(own_labels)))
            panel.set_xticklabels(own_labels)
            panel.set_yticks(range(len(danger_labels)))
            panel.set_yticklabels(danger_labels)
            panel.set_xlabel("own cards", color=INK)
            panel.set_ylabel("nearest rival's cards", color=INK)
            panel.set_title(f"{field} field · {side}\n{measure}", color=INK, fontsize=PANEL_FONT_SIZE + 1)

    figure.colorbar(image, ax=axes, shrink=0.6, label="mean playout gap, alternative − chosen (points)")
    figure.suptitle(f"A3: where an alternative beat the net's pick on average. Real-deal playouts, dev deals "
                    f"(seed 22); border = 95% CI above 0 with ≥ {MIN_CELL_DEALS} deals; grey = fewer deals",
                    color=INK, fontsize=PANEL_FONT_SIZE + 2)
    png_path = results_dir / "error_cells.png"
    figure.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(figure)
    return png_path, ranked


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


def rank_gap_line(table, field, view, bin_name):
    """One line of the A2 figure: x positions, mean gaps and CI half-widths for the ranks present."""
    positions = []
    gaps = []
    error_below = []
    error_above = []
    rank_names = rank_bin_names()
    for row in table:
        if (row["field"], row["view"], row["bin"], row["measure"]) != (field, view, bin_name, GAP):
            continue
        positions.append(rank_names.index(row["rank"]))
        gaps.append(row["value"])
        error_below.append(row["value"] - row["low"])
        error_above.append(row["high"] - row["value"])
    return positions, gaps, [error_below, error_above]


def write_rank_value(table, results_dir=RESULTS_DIR):
    """
    Writes A2: rank_value.csv (every row of the table) and rank_value.png, three panels of mean
    playout gap (move − chosen move) by the net's rank of the move: both fields over all choices,
    then each field split by legal-move count. A line below 0 everywhere means the net's order is
    right on average; a rank near or above 0 marks where the net cannot tell moves apart.
    Returns the PNG's path.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "rank_value.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    # The fields in the table, and how many choices and deals each one's lines rest on.
    fields = []
    for row in table:
        if row["field"] not in fields:
            fields.append(row["field"])

    figure, axes = plt.subplots(1, 1 + len(fields), figsize=RANK_VALUE_FIGURE_SIZE, sharey=True)
    rank_names = rank_bin_names()

    # Left: every choice, one line per field.
    for field in fields:
        positions, gaps, errors = rank_gap_line(table, field, ALL_CHOICES, ALL_CHOICES)
        axes[0].errorbar(positions, gaps, yerr=errors, fmt="o-", linewidth=1, markersize=GROUP_DOT_SIZE,
                         color=FIELD_COLOURS[field], label=field)
    axes[0].set_title("all choices", color=INK, fontsize=PANEL_FONT_SIZE + 1)
    axes[0].set_ylabel("mean playout gap to the chosen move (points)", color=INK)

    # Then one panel per field, one line per legal-move bin, light to dark as the bins grow.
    legal_names = view_bin_names()[LEGAL_MOVES]
    ramp = plt.get_cmap("Blues")
    for panel_index, field in enumerate(fields):
        panel = axes[1 + panel_index]
        for legal_index, legal_name in enumerate(legal_names):
            positions, gaps, errors = rank_gap_line(table, field, LEGAL_MOVES, legal_name)
            if len(positions) == 0:
                continue
            shade = LEGAL_RAMP_LIGHTEST + (LEGAL_RAMP_DARKEST - LEGAL_RAMP_LIGHTEST) * legal_index / (len(legal_names) - 1)
            panel.errorbar(positions, gaps, yerr=errors, fmt="o-", linewidth=1, markersize=GROUP_DOT_SIZE - 1,
                           color=ramp(shade), label=legal_name + " legal moves")
        panel.set_title(field + " field, by legal moves", color=INK, fontsize=PANEL_FONT_SIZE + 1)

    for panel in axes:
        panel.axhline(0, linestyle="--", linewidth=1, color=INK)
        panel.set_xticks(range(len(rank_names)))
        panel.set_xticklabels(rank_names)
        panel.set_xlabel("net's rank of the move (1 = top Q)", color=INK)
        panel.legend(frameon=False, fontsize=PANEL_FONT_SIZE)
    figure.suptitle("A2: how much worse does a lower-ranked move really score? Real-deal playouts, dev net, "
                    "dev deals (seed 22), 95% CI by deal; averaged over moves", color=INK,
                    fontsize=PANEL_FONT_SIZE + 2)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    png_path = results_dir / "rank_value.png"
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


# The figures main can build: N3 and the add-on from the stage 1 tables, A2 and A3 from the playouts.
CALIBRATION = "calibration"
RANK_VALUE = "rank-value"
ERROR_CELLS = "error-cells"
OPENING_STRENGTH = "opening-strength"


def main():
    """Builds one figure (--figure, see the choices) with one seeded bootstrap stream."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=[CALIBRATION, RANK_VALUE, ERROR_CELLS, OPENING_STRENGTH],
                        default=CALIBRATION)
    figure = parser.parse_args().figure
    rng = np.random.default_rng(CALIBRATION_BOOTSTRAP_SEED)

    if figure == CALIBRATION:
        groups = load_value_groups()
        print(write_calibration(calibration_table(groups, rng), groups))
    elif figure == RANK_VALUE:
        print(write_rank_value(rank_value_table(load_playout_rows(), rng)))
    elif figure == OPENING_STRENGTH:
        print(write_opening_strength(opening_strength_table(read_all_rows(TABLES_DIR / DEV_NET_TABLE), rng)))
    else:
        png_path, ranked = write_error_cells(error_cell_table(load_playout_rows(), rng))
        print(png_path)
        for row in ranked:
            print(f"{row['field']} | {row['measure']} | {row['side']} {row['cell']} | {row['value']:+.2f} "
                  f"[{row['low']:+.2f}, {row['high']:+.2f}] | {row['deals']} deals | "
                  f"{row['lost_per_game']:.3f} per game | {row['agreement']}")


if __name__ == "__main__":
    main()
