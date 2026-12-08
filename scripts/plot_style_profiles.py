"""
Style figures for the `specialist_analysis` stage: what each agent plays, and when.

Stage plan `specialist_analysis`, stage 2 (N1 pattern shares and the situation figures, N2 card timing,
later N6 widths and N5 seed agreement). Reads the stage 1 decision tables in
runs/specialist_analysis/ (gitignored), keeps choice rows only (2 or more legal moves), groups them
into the bars every figure shares, and writes figures and their numbers to
results/specialist_analysis/. Diagnostic only: dev deals (seed 22) and the site copy, which is
never evidence; no claims about the confirm nets.
Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/plot_style_profiles.py
"""

import argparse
import csv
import functools
import json
from collections import Counter
from pathlib import Path

import matplotlib

# Draw to files only, no window (runs headless on teapot too).
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from stacker.cards import RANK_NAMES
from stacker.style_profiles import (
    BOMB,
    MULTI_RUN,
    OPPONENT_DANGER_BINS,
    OWN_CARDS_BINS,
    bin_label,
    PAIR,
    PASS_LABEL,
    RUN,
    SINGLE,
    TRIPLE,
    card_departures,
    pattern_label,
    phase_cells,
    RANK_GROUPS,
    plays_rank_in,
    share_difference_with_bootstrap_ci,
    share_with_bootstrap_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "runs" / "specialist_analysis"
RESULTS_DIR = REPO_ROOT / "results" / "specialist_analysis"

# The three W1024 confirm-config seeds, pooled as one net. The dev net (seed 20) is left out: it was
# the net dev tuning used, so it is not a fair seed among these; N5 compares it to them instead.
W1024_SEED_TABLES = {
    "seed 0": "4p1d_dmc_teapot_a24_u93750_seed0_w1024_dev_n1000_seed22.jsonl",
    "seed 1": "4p1d_dmc_teapot_a24_u93750_seed1_w1024_dev_n1000_seed22.jsonl",
    "seed 2": "4p1d_dmc_teapot_a24_u93750_seed2_w1024_dev_n1000_seed22.jsonl",
}
# The three W512 confirm-config seeds, pooled the same way, for N6 (--compare widths).
W512_SEED_TABLES = {
    "seed 0": "4p1d_dmc_teapot_a24_u93750_seed0_w512_dev_n1000_seed22.jsonl",
    "seed 1": "4p1d_dmc_teapot_a24_u93750_seed1_w512_dev_n1000_seed22.jsonl",
    "seed 2": "4p1d_dmc_teapot_a24_u93750_seed2_w512_dev_n1000_seed22.jsonl",
}
HEURISTIC_TABLE = "heuristic_dev_n1000_seed22.jsonl"
SITE_TABLE = "site_2026-12-05.jsonl"

# The groups every figure draws, in this order.
NET_W1024 = "net W1024"
NET_W512 = "net W512"
HEURISTIC = "heuristic"
SITE_ALL = "site, all people"
SITE_WITHOUT_TOP = "site, without top player"

# A decision is a lead (the table is empty) or a follow (it must beat the table or pass).
LEAD = "lead"
FOLLOW = "follow"
# The seed column of a row computed from all of a group's rows (every group has one).
ALL_SEEDS = "all"
# The patterns in the order the figure stacks them and the CSV lists them.
PATTERN_ORDER = [PASS_LABEL, SINGLE, PAIR, TRIPLE, RUN, MULTI_RUN, BOMB]
# How far a situation's pattern shares may stray from 1 (float rounding only).
SHARE_SUM_TOLERANCE = 1e-9

# Situation figures: the paired gap column (net and heuristic played the same dev deals; the site did
# not, so it gets no gap).
NET_MINUS_HEURISTIC = "net W1024 - heuristic"
W1024_MINUS_W512 = "net W1024 - net W512"

# A comparison names what one run of the figures draws: the agent panels in order, the paired gap
# (left minus right; both played the same dev deals), short names for the gap cells' two n's, and
# the prefix of every file written. N1/N2 compare the net with the heuristic and the site; N6
# (--compare widths) compares the two widths only.
NET_VS_HEURISTIC = {
    "agents": [NET_W1024, HEURISTIC, SITE_ALL, SITE_WITHOUT_TOP],
    "left": NET_W1024, "right": HEURISTIC, "gap": NET_MINUS_HEURISTIC,
    "left_short": "net", "right_short": "heur", "file_prefix": "",
}
W1024_VS_W512 = {
    "agents": [NET_W1024, NET_W512],
    "left": NET_W1024, "right": NET_W512, "gap": W1024_MINUS_W512,
    "left_short": "W1024", "right_short": "W512", "file_prefix": "width_",
}
COMPARISONS = {"heuristic": NET_VS_HEURISTIC, "widths": W1024_VS_W512}

# N1 figure. Pattern colours: pass is grey (the "did nothing" share), the six plays take the
# dataviz skill's categorical slots 1-6 in order (checked with its validator: CVD and normal-vision
# separation pass; four colours sit below 3:1 contrast, so every segment of 5% or more is labelled
# and the CSV is the table view).
PATTERN_COLOURS = {
    PASS_LABEL: "#c4c4c4",
    SINGLE: "#257de0",
    PAIR: "#f47230",
    TRIPLE: "#00b894",
    RUN: "#f2a600",
    MULTI_RUN: "#ee7fac",
    BOMB: "#008a17",
}
# Label ink per segment: white on the two dark fills, near-black on the rest.
DARK_FILLS = [SINGLE, BOMB]
LIGHT_INK = "#ffffff"
DARK_INK = "#1a1a1a"
MUTED_INK = "#6b6b6b"
# A segment narrower than this share prints no label (its number stays in the CSV).
MIN_LABELLED_SHARE = 0.05
# Bar thickness: a group's bar, and the thinner, lighter per-seed bars under the net's.
GROUP_BAR_HEIGHT = 0.8
SEED_BAR_HEIGHT = 0.45
SEED_BAR_ALPHA = 0.55
# A 2px gap of white between segments, so neighbouring fills never touch.
SEGMENT_GAP_WIDTH = 2
# Where each bar's n is printed, just past the bar's right end (share 1).
N_LABEL_X = 1.01
PANEL_FONT_SIZE = 8
FIGURE_SIZE = (18, 9)
SAVE_DPI = 150

# Situation figures. Columns: the comparison's agent panels, then the paired gap; rows: lead, then follow.
SITUATION_SIDES = [LEAD, FOLLOW]
# A play's share runs white to the play's own colour, 0 to the largest share of that play in its
# figure (shared by all its panels), so rare plays like bombs stay visible. Pass is a pale grey, so
# its ramp ends on a darker grey to keep the scale readable.
WHITE = "#ffffff"
PASS_RAMP_END = "#7a7a7a"
# The smallest scale top a figure uses, so a play nobody makes still gets a valid scale.
MIN_SCALE_TOP = 0.01
# Gap: orange where the net does it less, blue where more, grey at 0 (the dataviz diverging rule).
GAP_COLOURS = LinearSegmentedColormap.from_list("gap", ["#d6404e", "#ffffff", "#257de0"])
# A gap cell whose CI covers 0 is flat light grey, its number in muted ink.
GAP_COVERS_ZERO_FILL = "#e6e6e6"
# A cell with no rows stays white.
MISSING_CELL_FILL = "#ffffff"
# Fills darker than this (relative luminance) take light ink.
DARK_FILL_LUMINANCE = 0.45
# Width per panel column, never below the minimum (so a 3-column figure's gap cells fit their two
# n's), and height of the two-row figure.
SITUATION_COLUMN_WIDTH = 4
SITUATION_MIN_FIGURE_WIDTH = 20
SITUATION_FIGURE_HEIGHT = 9
# Top-play overview: lightness runs from pale at this share of the top play to full colour at that
# one; a top play below PALE still shows at TOP_PLAY_PALEST strength, so its hue stays readable.
TOP_PLAY_PALE_SHARE = 0.3
TOP_PLAY_FULL_SHARE = 0.8
TOP_PLAY_PALEST = 0.15
TOP_PLAY_FIGURE_SIZE = (18, 10)

# N2 card timing. A hand starts with this many cards, so own cards left runs 13 down to 1.
HAND_SIZE = 13
# Heatmap columns, left to right: own cards left from a full hand down to the last card (time runs right).
CARDS_LEFT_COLUMNS = list(range(HAND_SIZE, 0, -1))
# One colour per agent in the dot plot, with a marker shape each as the second cue (the palette's
# orange-green pair sits in the colourblind 6-8 band, legal only with a second encoding).
# W512 is a darker blue: a net like W1024, told apart by lightness and its own marker.
AGENT_COLOURS = {NET_W1024: "#257de0", HEURISTIC: "#f47230", SITE_ALL: "#2a9d6f", SITE_WITHOUT_TOP: "#8c6bb1",
                 NET_W512: "#123f73"}
AGENT_MARKERS = {NET_W1024: "o", HEURISTIC: "s", SITE_ALL: "^", SITE_WITHOUT_TOP: "D", NET_W512: "v"}
# Agents sit side by side around each rank in the dot plot, this far apart.
DOT_OFFSET = 0.18
DOT_SIZE = 8
# Heatmap cells are a rank's share at k cards left minus all ranks' share at k (the agent's own
# average), drawn on GAP_COLOURS: white = usual timing, blue = this rank leaves more often then,
# red = less often.
# Cells print their gap only from this size up, so the panels stay readable.
MIN_PRINTED_TIMING_GAP = 0.02
# A rank row with fewer cards than this is marked thin (some site ranks).
THIN_RANK_CARDS = 300
TIMING_CELL_FONT_SIZE = 6
# N2 pressure view: one situation figure per rank group, the share of choices spending a card in it.
# Pattern names carry a "ranks " prefix so they never clash with a play.
RANK_GROUP_PREFIX = "ranks "
RANK_GROUP_COLOUR = "#b8336a"
# Gap summary: how many of the largest gaps (CI clear of 0) it lists, and its size per row.
GAP_SUMMARY_COUNT = 40
GAP_SUMMARY_ROW_HEIGHT = 0.28
GAP_SUMMARY_WIDTH = 12
# The seed of every bootstrap in one run of main, so a rerun gives the same CIs.
STYLE_BOOTSTRAP_SEED = 22
CARD_TIMING_FIGURE_SIZE = (18, 11)


def read_choice_rows(table_path):
    """The rows of one decision table where the player had a choice (forced rows dropped)."""
    choice_rows = []
    with open(table_path) as table_file:
        for line in table_file:
            row = json.loads(line)
            if not row["forced"]:
                choice_rows.append(row)
    return choice_rows


def read_seed_tables(tables_dir, seed_tables):
    """
    One net's rows from its seed tables, pooled, each tagged with seed_table ("seed 0" ...) for the
    per-seed dots. The seeds played the same dev deals, so a deal number means one deal in every
    table: a bootstrap draw of a deal takes its rows from all seeds together (a paired draw).
    """
    net_rows = []
    for seed_label, table_name in seed_tables.items():
        for row in read_choice_rows(tables_dir / table_name):
            row["seed_table"] = seed_label
            net_rows.append(row)
    return net_rows


def load_style_groups(tables_dir=TABLES_DIR):
    """
    Reads the stage 1 tables into the groups the style figures draw, choice rows only.
    tables_dir: the folder holding the tables (a test passes its own).
    Returns {group name: list of rows}: NET_W1024, NET_W512, HEURISTIC, SITE_ALL, SITE_WITHOUT_TOP.
    Net rows carry a seed_table field ("seed 0" ...) for the per-seed dots.
    """
    groups = {}
    groups[NET_W1024] = read_seed_tables(tables_dir, W1024_SEED_TABLES)
    groups[NET_W512] = read_seed_tables(tables_dir, W512_SEED_TABLES)

    groups[HEURISTIC] = read_choice_rows(tables_dir / HEURISTIC_TABLE)

    # The site's top player, found from the data as the person with the most choices. A second site
    # bar without them shows whether "people" is mostly one person's style
    # (decision log 2026-12-05, "revisit if one person dominates").
    site_rows = read_choice_rows(tables_dir / SITE_TABLE)
    choices_per_person = Counter()
    for row in site_rows:
        choices_per_person[row["person"]] += 1
    top_person, top_choices = choices_per_person.most_common(1)[0]
    print(f"site top player: person {top_person}, {top_choices} of {len(site_rows)} choices "
          f"({top_choices / len(site_rows):.1%})")

    site_rows_without_top = []
    for row in site_rows:
        if row["person"] != top_person:
            site_rows_without_top.append(row)
    groups[SITE_ALL] = site_rows
    groups[SITE_WITHOUT_TOP] = site_rows_without_top
    return groups


def situation_of(row):
    """A row's N1 panel: (lead or follow, own-cards bin from OWN_CARDS_BINS)."""
    own_label, _danger_label = phase_cells(row)
    if row["leading"]:
        return LEAD, own_label
    else:
        return FOLLOW, own_label


def row_has_pattern(pattern, row):
    """True if the row's move has this pattern (pattern_label's names)."""
    return pattern_label(row) == pattern


def pattern_share_table(groups, rng):
    """
    The numbers behind N1: per bar and situation, the share of each pattern with its 95% CI.
    groups: {group name: choice rows}, from load_style_groups. Rows that carry seed_table (the net's)
    also get one set of rows per seed, for the per-seed dots.
    rng: a numpy Generator for the bootstrap.
    Returns a list of dicts with group, seed, situation, own_bin, pattern, n, share, low, high, in
    group, seed, situation and PATTERN_ORDER order; a pattern never played in a situation has share 0.
    Raises ValueError if a situation's shares do not add to 1.
    """
    table = []
    for group_name, rows in groups.items():
        # The row sets to compute: all of the group's rows, then each seed's own rows if it has seeds.
        row_sets = {ALL_SEEDS: rows}
        for row in rows:
            if "seed_table" in row:
                if row["seed_table"] not in row_sets:
                    row_sets[row["seed_table"]] = []
                row_sets[row["seed_table"]].append(row)

        for seed, seed_rows in row_sets.items():
            # One bootstrap per pattern, each grouping rows by situation the same way, so every
            # pattern has every situation the rows reach (share 0 where it was never played).
            shares_by_pattern = {}
            for pattern in PATTERN_ORDER:
                counts_as_pattern = functools.partial(row_has_pattern, pattern)
                shares_by_pattern[pattern] = share_with_bootstrap_ci(seed_rows, situation_of, counts_as_pattern, rng)

            # Lead panels first, then follow, each from early to late in the hand.
            for lead_or_follow in [LEAD, FOLLOW]:
                for _low, _high, own_label in OWN_CARDS_BINS:
                    situation = (lead_or_follow, own_label)
                    if situation not in shares_by_pattern[PASS_LABEL]:
                        continue
                    share_total = 0
                    for pattern in PATTERN_ORDER:
                        n, share, low, high = shares_by_pattern[pattern][situation]
                        table.append({
                            "group": group_name, "seed": seed, "situation": lead_or_follow,
                            "own_bin": own_label, "pattern": pattern,
                            "n": n, "share": share, "low": low, "high": high,
                        })
                        share_total += share

                    # Every choice has exactly one pattern, so a situation's shares must add to 1.
                    if abs(share_total - 1) > SHARE_SUM_TOLERANCE:
                        raise ValueError(f"{group_name} {seed} {situation}: pattern shares add to {share_total}")
    return table


def write_pattern_shares(table, comparison=NET_VS_HEURISTIC, results_dir=RESULTS_DIR):
    """
    Writes N1: pattern_shares.csv (every row of the table, CIs included) and pattern_shares.png, each
    name led by the comparison's file prefix.
    table: the rows from pattern_share_table.
    The figure is a 2 x 3 grid of panels, lead and follow by own-cards bin. Each panel holds one 100%
    stacked bar per group, split into the patterns in PATTERN_ORDER, with the net's three seeds as
    thin bars under it; segments of 5% or more print their share, and each bar ends with its n.
    Returns the PNG's path.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # The table view: one CSV line per (group, seed, situation, pattern).
    csv_name = f"{comparison['file_prefix']}pattern_shares.csv"
    csv_path = results_dir / csv_name
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    # Shares by bar: (group, seed, situation, own bin) -> {pattern: share}, plus each bar's n.
    shares_by_bar = {}
    n_by_bar = {}
    bar_order = []
    for row in table:
        bar = (row["group"], row["seed"])
        if bar not in bar_order:
            bar_order.append(bar)
        key = (row["group"], row["seed"], row["situation"], row["own_bin"])
        if key not in shares_by_bar:
            shares_by_bar[key] = {}
        shares_by_bar[key][row["pattern"]] = row["share"]
        n_by_bar[key] = row["n"]

    figure, axes = plt.subplots(2, len(OWN_CARDS_BINS), figsize=FIGURE_SIZE, sharey=True)
    for panel_row, lead_or_follow in enumerate([LEAD, FOLLOW]):
        for panel_column, (_low, _high, own_label) in enumerate(OWN_CARDS_BINS):
            panel = axes[panel_row][panel_column]

            # Bars run top to bottom in bar_order: each group, the net followed by its seeds.
            tick_positions = []
            tick_labels = []
            for bar_index, (group, seed) in enumerate(bar_order):
                y = -bar_index
                tick_positions.append(y)
                if seed == ALL_SEEDS:
                    tick_labels.append(group)
                    height = GROUP_BAR_HEIGHT
                    alpha = 1.0
                else:
                    tick_labels.append(f"    {seed}")
                    height = SEED_BAR_HEIGHT
                    alpha = SEED_BAR_ALPHA

                key = (group, seed, lead_or_follow, own_label)
                if key not in shares_by_bar:
                    continue

                # The bar's segments, left to right in PATTERN_ORDER, each starting where the last ended.
                left = 0
                for pattern in PATTERN_ORDER:
                    share = shares_by_bar[key][pattern]
                    if share == 0:
                        continue
                    panel.barh(y, share, left=left, height=height, color=PATTERN_COLOURS[pattern],
                               alpha=alpha, edgecolor="white", linewidth=SEGMENT_GAP_WIDTH)
                    # Group bars carry their segment shares; seed bars stay unlabelled (the CSV has them).
                    if seed == ALL_SEEDS and share >= MIN_LABELLED_SHARE:
                        if pattern in DARK_FILLS:
                            ink = LIGHT_INK
                        else:
                            ink = DARK_INK
                        panel.text(left + share / 2, y, f"{share:.0%}", ha="center", va="center",
                                   color=ink, fontsize=PANEL_FONT_SIZE)
                    left += share

                panel.text(N_LABEL_X, y, f"n {n_by_bar[key]:,}", va="center", color=MUTED_INK,
                           fontsize=PANEL_FONT_SIZE)

            panel.set_yticks(tick_positions)
            panel.set_yticklabels(tick_labels)
            panel.set_xlim(0, 1)
            panel.set_xticks([])
            panel.set_title(f"{lead_or_follow}, own cards {own_label}")
            for side in ["top", "right", "bottom", "left"]:
                panel.spines[side].set_visible(False)
            panel.tick_params(axis="y", length=0)

    # One legend for all panels, in stacking order.
    legend_handles = []
    for pattern in PATTERN_ORDER:
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color=PATTERN_COLOURS[pattern], label=pattern))
    figure.legend(handles=legend_handles, loc="lower center", ncol=len(PATTERN_ORDER), frameon=False)
    figure.suptitle("Pattern shares of choices, by lead or follow and own cards left "
                    f"(dev deals, seed 22; site copy not evidence; 95% CIs in {csv_name})")
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))

    png_path = results_dir / f"{comparison['file_prefix']}pattern_shares.png"
    figure.savefig(png_path, dpi=SAVE_DPI)
    plt.close(figure)
    return png_path



def follow_cell(row):
    """A follow's situation cell (own bin, danger bin); None for a lead."""
    if row["leading"]:
        return None
    return phase_cells(row)


def lead_cell(row):
    """A lead's situation cell (own bin, danger bin); None for a follow."""
    if not row["leading"]:
        return None
    return phase_cells(row)


def measure_name(side, pattern):
    """The measure label of one side and play, e.g. "follow pass"."""
    return f"{side} {pattern}"


def situation_measure_rows(groups, side, counts_toward_share, pattern, rng, comparison=NET_VS_HEURISTIC):
    """
    The rows of one situation measure (e.g. "follow pass"): for every group, the share of the side's
    choices that count, on the 12-cell grid of own cards (OWN_CARDS_BINS) by the nearest rival's cards
    (OPPONENT_DANGER_BINS), plus the comparison's paired gap (left minus right) on their shared dev deals.
    groups: {group name: choice rows}. side: LEAD or FOLLOW. counts_toward_share: row -> True if it
    counts. pattern: the name the rows carry (a play from PATTERN_ORDER, or a rank group name from
    rank_group_name). rng: a Generator. comparison: NET_VS_HEURISTIC or W1024_VS_W512.
    Returns a list of dicts with measure, side, pattern, group, own_bin, danger_bin, n, n_other, value,
    low, high, ci_covers_zero; n_other (the right side's n) and ci_covers_zero are filled on gap rows only.
    """
    cell_readers = {LEAD: lead_cell, FOLLOW: follow_cell}
    cell_of_row = cell_readers[side]
    measure = measure_name(side, pattern)
    rows_out = []
    for group_name, rows in groups.items():
        shares = share_with_bootstrap_ci(rows, cell_of_row, counts_toward_share, rng)
        for _own_low, _own_high, own_label in OWN_CARDS_BINS:
            for _danger_low, _danger_high, danger_label in OPPONENT_DANGER_BINS:
                cell = (own_label, danger_label)
                if cell not in shares:
                    continue
                n, share, low, high = shares[cell]
                rows_out.append({
                    "measure": measure, "side": side, "pattern": pattern, "group": group_name,
                    "own_bin": own_label, "danger_bin": danger_label, "n": n, "n_other": "",
                    "value": share, "low": low, "high": high, "ci_covers_zero": "",
                })

    # The paired gap, left minus right, on their shared dev deals.
    differences = share_difference_with_bootstrap_ci(
        groups[comparison["left"]], groups[comparison["right"]], cell_of_row, counts_toward_share, rng
    )
    for _own_low, _own_high, own_label in OWN_CARDS_BINS:
        for _danger_low, _danger_high, danger_label in OPPONENT_DANGER_BINS:
            cell = (own_label, danger_label)
            if cell not in differences:
                continue
            n_left, n_right, difference, low, high = differences[cell]
            rows_out.append({
                "measure": measure, "side": side, "pattern": pattern, "group": comparison["gap"],
                "own_bin": own_label, "danger_bin": danger_label, "n": n_left, "n_other": n_right,
                "value": difference, "low": low, "high": high, "ci_covers_zero": low <= 0 <= high,
            })
    return rows_out


def situation_share_table(groups, rng, comparison=NET_VS_HEURISTIC):
    """
    The numbers behind the situation figures: situation_measure_rows for each side (lead, follow) and
    play in PATTERN_ORDER. groups: {group name: choice rows}, the comparison's agents only.
    rng: a Generator. comparison: which pair the gap rows compare.
    Raises ValueError if a group's cell n's do not add to its lead (or follow) count, or if the plays'
    shares in one cell do not add to 1.
    """
    cell_readers = {LEAD: lead_cell, FOLLOW: follow_cell}
    table = []
    for side in SITUATION_SIDES:
        share_totals = {}
        for pattern in PATTERN_ORDER:
            counts_as_pattern = functools.partial(row_has_pattern, pattern)
            measure_rows = situation_measure_rows(groups, side, counts_as_pattern, pattern, rng, comparison)
            table.extend(measure_rows)

            # Every row of the side lands in exactly one cell, so a group's cell n's add to that count
            # (the n's are the same for every play, so the first play checks them).
            if pattern == PATTERN_ORDER[0]:
                for group_name, rows in groups.items():
                    rows_read = 0
                    for row in rows:
                        if cell_readers[side](row) is not None:
                            rows_read += 1
                    cell_total = 0
                    for measure_row in measure_rows:
                        if measure_row["group"] == group_name:
                            cell_total += measure_row["n"]
                    if cell_total != rows_read:
                        raise ValueError(f"{side} {group_name}: cells hold {cell_total} of {rows_read} rows")

            for measure_row in measure_rows:
                if measure_row["group"] == comparison["gap"]:
                    continue
                total_key = (measure_row["group"], measure_row["own_bin"], measure_row["danger_bin"])
                if total_key not in share_totals:
                    share_totals[total_key] = 0
                share_totals[total_key] += measure_row["value"]

        # Every choice has exactly one play, so a cell's play shares must add to 1.
        for total_key, share_total in share_totals.items():
            if abs(share_total - 1) > SHARE_SUM_TOLERANCE:
                raise ValueError(f"{side} {total_key}: play shares add to {share_total}")
    return table


def rank_group_name(lowest_rank_name, highest_rank_name):
    """The pattern name of one rank group, e.g. "ranks 3-5"."""
    return f"{RANK_GROUP_PREFIX}{lowest_rank_name}-{highest_rank_name}"


def rank_group_table(groups, rng, comparison=NET_VS_HEURISTIC):
    """
    N2's pressure view: for each rank group in RANK_GROUPS, the share of choices that spend a card in
    it (plays_rank_in), per side and situation, in the same rows as situation_share_table, for
    write_play_figure. Shares across groups need not add to 1 (a pass spends none, a run several).
    """
    table = []
    for lowest_rank_name, highest_rank_name in RANK_GROUPS:
        counts_rank_group = functools.partial(plays_rank_in, lowest_rank_name, highest_rank_name)
        pattern = rank_group_name(lowest_rank_name, highest_rank_name)
        for side in SITUATION_SIDES:
            table.extend(situation_measure_rows(groups, side, counts_rank_group, pattern, rng, comparison))
    return table


def cell_grid(table, measure, group):
    """
    One situation panel as arrays laid out like the picture: rows are the nearest rival's cards
    (OPPONENT_DANGER_BINS order, 9-13 at the top, 1 at the bottom), columns are own cards
    (OWN_CARDS_BINS order, 9-13 at the left).
    table: rows from situation_share_table. measure, group: which panel.
    Returns (values, ns, other_ns, covers_zero), each [danger bins, own bins]; a missing cell is NaN
    in values and 0 in the counts. other_ns and covers_zero are filled on the gap panel only.
    """
    shape = (len(OPPONENT_DANGER_BINS), len(OWN_CARDS_BINS))
    values = np.full(shape, np.nan)
    ns = np.zeros(shape, dtype=int)
    other_ns = np.zeros(shape, dtype=int)
    covers_zero = np.zeros(shape, dtype=bool)

    # Where each bin label sits on its axis.
    danger_index = {}
    for index, (_low, _high, label) in enumerate(OPPONENT_DANGER_BINS):
        danger_index[label] = index
    own_index = {}
    for index, (_low, _high, label) in enumerate(OWN_CARDS_BINS):
        own_index[label] = index

    for row in table:
        if row["measure"] != measure or row["group"] != group:
            continue
        cell = (danger_index[row["danger_bin"]], own_index[row["own_bin"]])
        values[cell] = row["value"]
        ns[cell] = row["n"]
        if row["n_other"] != "":
            other_ns[cell] = row["n_other"]
            covers_zero[cell] = row["ci_covers_zero"]
    return values, ns, other_ns, covers_zero


def ink_for_fill(fill):
    """Light ink on a dark fill, dark ink on a light one. fill: any matplotlib colour."""
    red, green, blue = to_rgb(fill)
    # Relative luminance with the usual sRGB weights (close enough to pick an ink).
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    if luminance < DARK_FILL_LUMINANCE:
        return LIGHT_INK
    else:
        return DARK_INK


def style_situation_panel(panel, title, first_column, bottom_row):
    """
    Axes for one 4 x 3 situation heatmap: own-cards bins along x, rival-card bins down y (labels on
    the first column only), white 2px lines between cells, no spines.
    """
    own_labels = []
    for _low, _high, label in OWN_CARDS_BINS:
        own_labels.append(label)
    danger_labels = []
    for _low, _high, label in OPPONENT_DANGER_BINS:
        danger_labels.append(label)

    panel.set_xticks(range(len(own_labels)))
    panel.set_xticklabels(own_labels)
    panel.set_yticks(range(len(danger_labels)))
    if first_column:
        panel.set_yticklabels(danger_labels)
        panel.set_ylabel("nearest rival's cards")
    else:
        panel.set_yticklabels([])
    if bottom_row:
        panel.set_xlabel("own cards left")
    panel.set_xticks(np.arange(-0.5, len(own_labels)), minor=True)
    panel.set_yticks(np.arange(-0.5, len(danger_labels)), minor=True)
    panel.grid(which="minor", color="white", linewidth=SEGMENT_GAP_WIDTH)
    panel.tick_params(which="both", length=0)
    for side in ["top", "right", "bottom", "left"]:
        panel.spines[side].set_visible(False)
    panel.set_title(title, fontsize=PANEL_FONT_SIZE + 2)


def write_play_figure(table, pattern, comparison=NET_VS_HEURISTIC, results_dir=RESULTS_DIR):
    """
    Writes situation_<pattern>.png (led by the comparison's file prefix): how often each agent makes
    this play in each situation.
    table: the rows from situation_share_table (or rank_group_table). pattern: one of PATTERN_ORDER, or
    a rank group name (choices that spend a card of those ranks, N2's pressure view).
    Two rows of panels (lead, follow; follow only for pass); columns are the comparison's agents, then
    its gap. In each panel x is own cards left
    (shrinking to the right) and y the nearest rival's cards (danger rising downward); each cell
    prints its share and n. Agent panels run white to the play's colour, 0 to the largest share of
    this play anywhere in the figure; the gap column is a symmetric red-white-blue scale, with
    cells whose 95% CI covers 0 drawn flat grey.
    Returns the PNG's path.
    """
    # The figure's two scales: the largest share of this play, and the largest gap either way.
    largest_share = MIN_SCALE_TOP
    largest_gap = MIN_SCALE_TOP
    for row in table:
        if row["pattern"] != pattern:
            continue
        if row["group"] == comparison["gap"]:
            largest_gap = max(largest_gap, abs(row["value"]))
        else:
            largest_share = max(largest_share, row["value"])

    # The ramp's full colour and how the colour bar names the measure.
    if pattern == PASS_LABEL:
        ramp_end = PASS_RAMP_END
        bar_label = f"share of choices that are a {pattern}"
        numbers_file = f"{comparison['file_prefix']}situation_shares.csv"
    elif pattern.startswith(RANK_GROUP_PREFIX):
        ramp_end = RANK_GROUP_COLOUR
        bar_label = f"share of choices that spend a card of {pattern}"
        numbers_file = f"{comparison['file_prefix']}situation_rank_groups.csv"
    else:
        ramp_end = PATTERN_COLOURS[pattern]
        bar_label = f"share of choices that are a {pattern}"
        numbers_file = f"{comparison['file_prefix']}situation_shares.csv"
    share_colours = LinearSegmentedColormap.from_list(pattern, [WHITE, ramp_end])
    share_colours.set_bad(MISSING_CELL_FILL)
    gap_colours = GAP_COLOURS.copy()
    gap_colours.set_bad(MISSING_CELL_FILL)

    # Columns: each agent panel, then the gap.
    columns = []
    for agent in comparison["agents"]:
        columns.append(agent)
    columns.append(comparison["gap"])

    # Nobody can pass on a lead, so the pass figure draws the follow row only.
    figure_width = SITUATION_COLUMN_WIDTH * len(columns)
    if figure_width < SITUATION_MIN_FIGURE_WIDTH:
        figure_width = SITUATION_MIN_FIGURE_WIDTH
    if pattern == PASS_LABEL:
        sides = [FOLLOW]
        figure_size = (figure_width, SITUATION_FIGURE_HEIGHT / 2)
    else:
        sides = SITUATION_SIDES
        figure_size = (figure_width, SITUATION_FIGURE_HEIGHT)
    # squeeze=False keeps axes 2-D even with one row.
    figure, axes = plt.subplots(len(sides), len(columns), figsize=figure_size, squeeze=False)
    share_axes = []
    for panel_row, side in enumerate(sides):
        measure = measure_name(side, pattern)
        for panel_column, group in enumerate(columns):
            panel = axes[panel_row][panel_column]
            values, ns, other_ns, covers_zero = cell_grid(table, measure, group)
            is_gap = group == comparison["gap"]
            if is_gap:
                colours = gap_colours
                low_limit = -largest_gap
                high_limit = largest_gap
            else:
                colours = share_colours
                low_limit = 0
                high_limit = largest_share
                share_axes.append(panel)
            image = panel.imshow(values, cmap=colours, vmin=low_limit, vmax=high_limit, aspect="auto")

            # Per cell: a grey patch over gap cells whose CI covers 0, then the value and n.
            for danger in range(values.shape[0]):
                for own in range(values.shape[1]):
                    value = values[danger, own]
                    if np.isnan(value):
                        panel.text(own, danger, "no rows", ha="center", va="center", color=MUTED_INK,
                                   fontsize=PANEL_FONT_SIZE)
                        continue
                    if is_gap and covers_zero[danger, own]:
                        panel.add_patch(plt.Rectangle((own - 0.5, danger - 0.5), 1, 1, color=GAP_COVERS_ZERO_FILL))
                        ink = MUTED_INK
                    else:
                        ink = ink_for_fill(colours(image.norm(value)))
                    if is_gap:
                        value_text = f"{value * 100:+.1f} pts"
                        # Two lines, so the pair of counts fits the narrow gap column.
                        n_text = (f"{comparison['left_short']} n {ns[danger, own]:,}\n"
                                  f"{comparison['right_short']} n {other_ns[danger, own]:,}")
                    else:
                        value_text = f"{value:.0%}"
                        n_text = f"n {ns[danger, own]:,}"
                    panel.text(own, danger, f"{value_text}\n{n_text}", ha="center", va="center",
                               color=ink, fontsize=PANEL_FONT_SIZE)

            style_situation_panel(panel, f"{side} · {group}", panel_column == 0, panel_row == len(sides) - 1)
            if is_gap:
                gap_bar = figure.colorbar(image, ax=panel, fraction=0.05)
                gap_bar.set_label(f"{comparison['left']} minus {comparison['right']} (grey: 95% CI covers 0)")
    share_bar = figure.colorbar(share_axes[0].images[0], ax=share_axes, fraction=0.02)
    share_bar.set_label(bar_label)

    figure.suptitle(f"{pattern}: share of choices by situation (full colour = {largest_share:.0%}, the largest "
                    f"here; dev deals, seed 22; site copy not evidence; 95% CIs in {numbers_file})")
    png_path = results_dir / f"{comparison['file_prefix']}situation_{pattern.replace(' ', '_')}.png"
    figure.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(figure)
    return png_path


def top_two_plays(shares_by_play):
    """
    The two most common plays in one cell, most common first.
    shares_by_play: {play: share}. Returns [(play, share), (play, share)]; ties keep PATTERN_ORDER.
    """
    ordered = []
    for pattern in PATTERN_ORDER:
        if pattern in shares_by_play:
            ordered.append((pattern, shares_by_play[pattern]))
    # sorted is stable, so equal shares stay in PATTERN_ORDER.
    ordered = sorted(ordered, key=lambda play_and_share: play_and_share[1], reverse=True)
    return ordered[:2]


def faded(colour, strength):
    """colour blended toward white; strength 1 is the full colour, 0 is white. Returns an RGB tuple."""
    red, green, blue = to_rgb(colour)
    return (1 - strength * (1 - red), 1 - strength * (1 - green), 1 - strength * (1 - blue))


def write_top_play_figure(table, results_dir=RESULTS_DIR):
    """
    Writes situation_top_play.png, the overview: in each situation cell, the hue is the most common
    play and the lightness how dominant it is (pale at TOP_PLAY_PALE_SHARE, full at
    TOP_PLAY_FULL_SHARE); each cell prints the top two plays' shares and n.
    table: the rows from situation_share_table. Two rows of panels (lead, follow) by NET_VS_HEURISTIC's agents.
    Returns the PNG's path.
    """
    # Where each bin label sits on its axis.
    danger_index = {}
    for index, (_low, _high, label) in enumerate(OPPONENT_DANGER_BINS):
        danger_index[label] = index
    own_index = {}
    for index, (_low, _high, label) in enumerate(OWN_CARDS_BINS):
        own_index[label] = index

    # Shares per panel and cell: (side, group) -> {(danger index, own index): {play: share}}, and n.
    shares_by_cell = {}
    n_by_cell = {}
    for row in table:
        if row["group"] == NET_VS_HEURISTIC["gap"]:
            continue
        panel_key = (row["side"], row["group"])
        cell = (danger_index[row["danger_bin"]], own_index[row["own_bin"]])
        if panel_key not in shares_by_cell:
            shares_by_cell[panel_key] = {}
            n_by_cell[panel_key] = {}
        if cell not in shares_by_cell[panel_key]:
            shares_by_cell[panel_key][cell] = {}
        shares_by_cell[panel_key][cell][row["pattern"]] = row["value"]
        n_by_cell[panel_key][cell] = row["n"]

    top_play_agents = NET_VS_HEURISTIC["agents"]
    figure, axes = plt.subplots(len(SITUATION_SIDES), len(top_play_agents), figsize=TOP_PLAY_FIGURE_SIZE)
    for panel_row, side in enumerate(SITUATION_SIDES):
        for panel_column, group in enumerate(top_play_agents):
            panel = axes[panel_row][panel_column]
            # The panel as an RGB image, white where a cell has no rows.
            pixels = np.ones((len(OPPONENT_DANGER_BINS), len(OWN_CARDS_BINS), 3))
            cell_texts = {}
            for cell, shares in shares_by_cell.get((side, group), {}).items():
                top_two = top_two_plays(shares)
                top_play, top_share = top_two[0]
                strength = (top_share - TOP_PLAY_PALE_SHARE) / (TOP_PLAY_FULL_SHARE - TOP_PLAY_PALE_SHARE)
                strength = min(max(strength, TOP_PLAY_PALEST), 1)
                pixels[cell] = faded(PATTERN_COLOURS[top_play], strength)
                lines = []
                for play, share in top_two:
                    lines.append(f"{play} {share:.0%}")
                lines.append(f"n {n_by_cell[(side, group)][cell]:,}")
                cell_texts[cell] = "\n".join(lines)
            panel.imshow(pixels, aspect="auto")

            for danger in range(pixels.shape[0]):
                for own in range(pixels.shape[1]):
                    if (danger, own) in cell_texts:
                        text = cell_texts[(danger, own)]
                        ink = ink_for_fill(tuple(pixels[danger, own]))
                    else:
                        text = "no rows"
                        ink = MUTED_INK
                    panel.text(own, danger, text, ha="center", va="center", color=ink, fontsize=PANEL_FONT_SIZE)
            style_situation_panel(panel, f"{side} · {group}", panel_column == 0,
                                  panel_row == len(SITUATION_SIDES) - 1)

    # One legend for the hues, in PATTERN_ORDER.
    legend_handles = []
    for pattern in PATTERN_ORDER:
        legend_handles.append(plt.Rectangle((0, 0), 1, 1, color=PATTERN_COLOURS[pattern], label=pattern))
    figure.legend(handles=legend_handles, loc="lower center", ncol=len(PATTERN_ORDER), frameon=False,
                  title="hue = most common play in the situation")
    figure.suptitle(f"Most common play by situation (lightness: pale at {TOP_PLAY_PALE_SHARE:.0%}, full at "
                    f"{TOP_PLAY_FULL_SHARE:.0%}+; dev deals, seed 22; site copy not evidence; per-play figures "
                    f"and CIs in situation_*.png, situation_shares.csv)")
    figure.tight_layout(rect=(0, 0.06, 1, 0.96))
    png_path = results_dir / "situation_top_play.png"
    figure.savefig(png_path, dpi=SAVE_DPI)
    plt.close(figure)
    return png_path


def write_situation_figures(table, comparison=NET_VS_HEURISTIC, results_dir=RESULTS_DIR):
    """
    Writes situation_shares.csv (every row of the table, CIs included) and one situation_<play>.png
    per play in PATTERN_ORDER, each led by the comparison's file prefix; for NET_VS_HEURISTIC also
    situation_top_play.png (two nets alone add nothing to the overview).
    table: the rows from situation_share_table. Returns the PNG paths.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{comparison['file_prefix']}situation_shares.csv"
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    png_paths = []
    for pattern in PATTERN_ORDER:
        png_paths.append(write_play_figure(table, pattern, comparison, results_dir))
    if comparison is NET_VS_HEURISTIC:
        png_paths.append(write_top_play_figure(table, results_dir))
    return png_paths


def departure_rank(record):
    """A card_departures record's group: its rank."""
    return record["rank"]


def departure_cards_left(record):
    """The number averaged per rank: own cards left when the card was played."""
    return record["own_cards_left"]


def card_timing_table(groups, rng, comparison=NET_VS_HEURISTIC):
    """
    N2 card timing: when each rank leaves each agent's hand.
    groups: {agent: choice rows}, from load_style_groups. rng: a numpy Generator for the CIs.
    comparison: whose agents get rows.
    Returns one row per (agent, rank), ranks 3 up to 2: n cards played, the mean own cards left when
    they were played with a 95% CI (whole deals resampled, as in N1), and left_<k> = how many of
    them were played with k cards in hand (the heatmap's counts, k = 13 ... 1).
    Raises ValueError if the cards counted differ from the num_cards summed over the plays.
    """
    table = []
    for agent in comparison["agents"]:
        rows = groups[agent]
        departures = card_departures(rows)

        # Stage check: every card the table says was played is counted once, no more.
        cards_in_table = 0
        for row in rows:
            cards_in_table += row["num_cards"]
        if len(departures) != cards_in_table:
            raise ValueError(f"{agent}: {len(departures)} cards counted, num_cards sums to {cards_in_table}")

        # The mean cards left per rank is a ratio of sums over deals (sum of cards left / cards played),
        # so the same deal bootstrap as the N1 shares gives its CI.
        means = share_with_bootstrap_ci(departures, departure_rank, departure_cards_left, rng)

        # Heatmap counts: rank x own cards left.
        counts = np.zeros((len(RANK_NAMES), HAND_SIZE + 1), dtype=int)
        for record in departures:
            counts[record["rank"], record["own_cards_left"]] += 1

        for rank, rank_name in enumerate(RANK_NAMES):
            table_row = {"group": agent, "rank": rank_name}
            if rank in means:
                n, mean, low, high = means[rank]
                table_row.update({"n": n, "mean_cards_left": mean, "low": low, "high": high})
            else:
                table_row.update({"n": 0, "mean_cards_left": np.nan, "low": np.nan, "high": np.nan})
            for cards_left in CARDS_LEFT_COLUMNS:
                table_row[f"left_{cards_left}"] = int(counts[rank, cards_left])
            table.append(table_row)
    return table


def timing_grid(table, agent):
    """
    One agent's heatmap: [ranks, CARDS_LEFT_COLUMNS], each cell the rank's share of its cards played at
    that many cards left minus the same share for all ranks pooled (the agent's own average timing).
    Rows of shares each add to 1, so each gap row adds to 0; a rank never played stays 0.
    Also returns the cards played per rank, [ranks].
    """
    counts = np.zeros((len(RANK_NAMES), len(CARDS_LEFT_COLUMNS)))
    ns = np.zeros(len(RANK_NAMES), dtype=int)
    for row in table:
        if row["group"] != agent:
            continue
        rank = RANK_NAMES.index(row["rank"])
        ns[rank] = row["n"]
        for column, cards_left in enumerate(CARDS_LEFT_COLUMNS):
            counts[rank, column] = row[f"left_{cards_left}"]

    # The average timing: every card of the agent pooled, whatever its rank.
    average_shares = counts.sum(axis=0) / counts.sum()

    grid = np.zeros(counts.shape)
    for rank in range(len(RANK_NAMES)):
        if ns[rank] > 0:
            grid[rank] = counts[rank] / ns[rank] - average_shares
    return grid, ns


def write_card_timing(table, comparison=NET_VS_HEURISTIC, results_dir=RESULTS_DIR):
    """
    Writes card_timing.csv (the table) and card_timing.png: top, one heatmap per agent (rank x own
    cards left; each cell is the rank's share minus the agent's average share at that many cards left,
    red-white-blue, one symmetric scale shared by all four); bottom, the mean own
    cards left when each rank is played, with 95% CIs, all agents on one axis (higher = played earlier).
    Both names are led by the comparison's file prefix.
    table: the rows from card_timing_table. Returns the PNG path.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    agents = comparison["agents"]
    csv_name = f"{comparison['file_prefix']}card_timing.csv"
    with open(results_dir / csv_name, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    # One symmetric scale for every heatmap, white at 0, out to the largest gap either way.
    grids = {}
    scale_top = MIN_SCALE_TOP
    for agent in agents:
        grids[agent] = timing_grid(table, agent)
        scale_top = max(scale_top, np.abs(grids[agent][0]).max())

    figure = plt.figure(figsize=CARD_TIMING_FIGURE_SIZE)
    layout = figure.add_gridspec(2, len(agents), height_ratios=[1.3, 1], wspace=0.35)

    # Top row: the heatmaps. Rank names carry each rank's card count, so thin site rows show.
    for column, agent in enumerate(agents):
        grid, ns = grids[agent]
        panel = figure.add_subplot(layout[0, column])
        image = panel.imshow(grid, cmap=GAP_COLOURS, vmin=-scale_top, vmax=scale_top, aspect="auto")

        # Print the larger gaps in points, so the main departures read without the colour bar.
        for rank in range(grid.shape[0]):
            for column in range(grid.shape[1]):
                gap = grid[rank, column]
                if abs(gap) < MIN_PRINTED_TIMING_GAP:
                    continue
                ink = ink_for_fill(GAP_COLOURS(image.norm(gap)))
                panel.text(column, rank, f"{gap * 100:+.0f}", ha="center", va="center", color=ink,
                           fontsize=TIMING_CELL_FONT_SIZE)
        panel.set_xticks(range(len(CARDS_LEFT_COLUMNS)))
        panel.set_xticklabels(CARDS_LEFT_COLUMNS, fontsize=PANEL_FONT_SIZE)
        rank_labels = []
        for rank, rank_name in enumerate(RANK_NAMES):
            if ns[rank] < THIN_RANK_CARDS:
                rank_labels.append(f"{rank_name}  n {ns[rank]:,} thin")
            else:
                rank_labels.append(f"{rank_name}  n {ns[rank]:,}")
        panel.set_yticks(range(len(RANK_NAMES)))
        panel.set_yticklabels(rank_labels, fontsize=PANEL_FONT_SIZE)
        panel.tick_params(length=0)
        panel.set_title(agent, fontsize=PANEL_FONT_SIZE + 2)
        panel.set_xlabel("own cards left when played")
        if column == 0:
            panel.set_ylabel("rank of card played")
    timing_bar = figure.colorbar(image, ax=figure.axes, fraction=0.015, location="right")
    timing_bar.set_label("rank's share minus the agent's average share at that many cards left (pts in cells)")

    # Bottom: the mean cards left per rank, agents side by side around each rank, CI as a line.
    dots = figure.add_subplot(layout[1, :])
    for agent_index, agent in enumerate(agents):
        offset = (agent_index - (len(agents) - 1) / 2) * DOT_OFFSET
        positions = []
        means = []
        below = []
        above = []
        for row in table:
            if row["group"] != agent or row["n"] == 0:
                continue
            positions.append(RANK_NAMES.index(row["rank"]) + offset)
            means.append(row["mean_cards_left"])
            below.append(row["mean_cards_left"] - row["low"])
            above.append(row["high"] - row["mean_cards_left"])
        dots.errorbar(positions, means, yerr=[below, above], fmt=AGENT_MARKERS[agent], markersize=DOT_SIZE,
                      color=AGENT_COLOURS[agent], label=agent, capsize=0, linewidth=2)
    dots.set_xticks(range(len(RANK_NAMES)))
    dots.set_xticklabels(RANK_NAMES)
    dots.set_xlabel("rank of card played (low to high)")
    dots.set_ylabel("mean own cards left when played")
    dots.grid(axis="y", color="#e3e3e3")
    dots.set_axisbelow(True)
    for side in ["top", "right"]:
        dots.spines[side].set_visible(False)
    dots.legend(frameon=False, ncol=len(agents), loc="upper right")

    figure.suptitle("N2 card timing: when each rank leaves the hand (dev deals, seed 22; site copy not "
                    f"evidence; choices only; 95% CIs resample whole deals; numbers in {csv_name})")
    png_path = results_dir / f"{comparison['file_prefix']}card_timing.png"
    figure.savefig(png_path, dpi=SAVE_DPI)
    plt.close(figure)
    return png_path


def write_rank_group_figures(table, comparison=NET_VS_HEURISTIC, results_dir=RESULTS_DIR):
    """
    Writes situation_rank_groups.csv (the table, CIs included) and one situation_ranks_<group>.png per
    rank group, each led by the comparison's file prefix: the share of choices spending a card of
    that group, by situation.
    table: the rows from rank_group_table. Returns the PNG paths.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / f"{comparison['file_prefix']}situation_rank_groups.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)
    png_paths = []
    for lowest_rank_name, highest_rank_name in RANK_GROUPS:
        pattern = rank_group_name(lowest_rank_name, highest_rank_name)
        png_paths.append(write_play_figure(table, pattern, comparison, results_dir))
    return png_paths


def largest_clear_gaps(table, count, gap_name=NET_MINUS_HEURISTIC):
    """
    The gap rows (group gap_name) whose 95% CI does not cover 0, largest size first (either sign),
    at most count of them. table: situation-style rows (situation_share_table, rank_group_table).
    """
    clear_gaps = []
    for row in table:
        if row["group"] == gap_name and not row["ci_covers_zero"]:
            clear_gaps.append(row)
    clear_gaps = sorted(clear_gaps, key=lambda gap_row: abs(gap_row["value"]), reverse=True)
    return clear_gaps[:count]


def write_gap_summary(table, comparison=NET_VS_HEURISTIC, results_dir=RESULTS_DIR):
    """
    Writes gap_summary.png (led by the comparison's file prefix): where the comparison's left agent
    plays most differently from its right one. The GAP_SUMMARY_COUNT largest paired gaps whose CI
    clears 0, over every situation measure (plays and rank groups), one dot with its 95% CI per row,
    largest at the top; blue = the left agent does it more.
    table: situation_share_table rows plus rank_group_table rows. Returns the PNG path.
    """
    gaps = largest_clear_gaps(table, GAP_SUMMARY_COUNT, comparison["gap"])
    figure, axes = plt.subplots(figsize=(GAP_SUMMARY_WIDTH, GAP_SUMMARY_ROW_HEIGHT * len(gaps) + 1.5))

    # One row per gap, top to bottom; colour by sign on the gap scale's two ends.
    labels = []
    for position, gap_row in enumerate(gaps):
        if gap_row["value"] > 0:
            colour = GAP_COLOURS(1.0)
        else:
            colour = GAP_COLOURS(0.0)
        axes.plot([gap_row["low"] * 100, gap_row["high"] * 100], [position, position], color=colour, linewidth=2)
        axes.plot(gap_row["value"] * 100, position, "o", color=colour, markersize=DOT_SIZE)
        labels.append(f"{gap_row['measure']} · own {gap_row['own_bin']} · rival {gap_row['danger_bin']}"
                      f"  (n {gap_row['n']:,} / {gap_row['n_other']:,})")
    axes.set_yticks(range(len(gaps)))
    axes.set_yticklabels(labels, fontsize=PANEL_FONT_SIZE)
    axes.invert_yaxis()
    axes.axvline(0, color=MUTED_INK, linewidth=1)
    axes.grid(axis="x", color="#e3e3e3")
    axes.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        axes.spines[side].set_visible(False)
    axes.tick_params(axis="y", length=0)
    axes.set_xlabel(f"{comparison['left']} minus {comparison['right']}, points of share "
                    f"(95% CI, paired on dev deals)")
    axes.set_title(f"The {len(gaps)} largest {comparison['gap']} gaps whose CI clears 0, every situation "
                   f"measure (blue: {comparison['left']} does it more; dev deals, seed 22)",
                   fontsize=PANEL_FONT_SIZE + 2)
    png_path = results_dir / f"{comparison['file_prefix']}gap_summary.png"
    figure.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(figure)
    return png_path


# N5 seed agreement (--compare seeds). The table build_seed_agreement.py writes: the dev net chose
# every move; each row holds every scorer's top move (top_<name>) and its top-1 minus top-2 Q margin.
SEED_AGREEMENT_TABLE = "seed_agreement_dev_n1000_seed22.jsonl"
SEEDS = "seeds"
# The three confirm seeds against each other, then the dev net (seed 20) against each of them.
SEED_PAIRS = [("seed0", "seed1"), ("seed0", "seed2"), ("seed1", "seed2")]
DEV_PAIRS = [("dev", "seed0"), ("dev", "seed1"), ("dev", "seed2")]
# The pair name of the chance rows: the share a random legal move would agree, the mean of 1/K.
CHANCE = "chance"
# Legal-move bins, (fewest, most, label) inclusive; the last has no real top.
NO_UPPER_LIMIT = 10_000
LEGAL_MOVE_BINS = [(2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 16, "9-16"), (17, NO_UPPER_LIMIT, "17+")]
# The dev net's top-2 margin is cut into this many equal-count bins (quintiles).
MARGIN_BIN_COUNT = 5
# The grouping holding every choice in one bin (the figure's headline).
ALL_CHOICES = "all choices"
# Pair styles: seed pairs filled, one colour each (the dot plot's palette, a marker each as the second
# cue); dev pairs hollow in one colour, the marker naming the seed.
PAIR_COLOURS = {"seed0-seed1": "#257de0", "seed0-seed2": "#f47230", "seed1-seed2": "#2a9d6f",
                "dev-seed0": "#8c6bb1", "dev-seed1": "#8c6bb1", "dev-seed2": "#8c6bb1"}
PAIR_MARKERS = {"seed0-seed1": "o", "seed0-seed2": "s", "seed1-seed2": "^",
                "dev-seed0": "o", "dev-seed1": "s", "dev-seed2": "^"}
# The six pairs sit side by side in each bin, this far apart; the chance dash spans the bin.
PAIR_OFFSET = 0.12
CHANCE_HALF_WIDTH = 0.4
SEED_AGREEMENT_FIGURE_SIZE = (16, 10)


def pair_name(pair):
    """'seed0-seed1' for ("seed0", "seed1")."""
    return f"{pair[0]}-{pair[1]}"


def tops_agree(first, second, row):
    """True if the two scorers' top moves are the same move."""
    return row[f"top_{first}"] == row[f"top_{second}"]


def chance_of_agreeing(row):
    """The chance two picks at random among the row's K legal moves agree: 1/K."""
    return 1 / row["legal_moves"]


def margin_bins(rows):
    """
    MARGIN_BIN_COUNT equal-count bins of the dev net's top-2 margin over the rows, as
    (low, high, label) for bin_label; an edge value falls into the lower bin.
    """
    margins = []
    for row in rows:
        margins.append(row["margin_dev"])
    edges = np.quantile(margins, np.linspace(0, 1, MARGIN_BIN_COUNT + 1))
    bins = []
    for index in range(MARGIN_BIN_COUNT):
        low = float(edges[index])
        high = float(edges[index + 1])
        bins.append((low, high, f"{low:.3f}-{high:.3f}"))
    return bins


def seed_agreement_groupings(rows):
    """
    The four ways N5 splits the choices, plus one bin holding all of them, as a list of
    (grouping name, row -> bin label, bin labels in drawing order).
    """
    legal_labels = []
    for _low, _high, label in LEGAL_MOVE_BINS:
        legal_labels.append(label)

    # Phase: lead or follow, then own cards left, early to late.
    phase_labels = []
    for side in SITUATION_SIDES:
        for _low, _high, own_label in OWN_CARDS_BINS:
            phase_labels.append(f"{side} {own_label}")

    def phase_of(row):
        side, own_label = situation_of(row)
        return f"{side} {own_label}"

    bins_of_margin = margin_bins(rows)
    margin_labels = []
    for _low, _high, label in bins_of_margin:
        margin_labels.append(label)

    groupings = []
    groupings.append((ALL_CHOICES, lambda row: ALL_CHOICES, [ALL_CHOICES]))
    groupings.append(("legal moves", lambda row: bin_label(row["legal_moves"], LEGAL_MOVE_BINS), legal_labels))
    groupings.append(("situation", phase_of, phase_labels))
    groupings.append(("dev net's top-2 Q margin (quintiles)", lambda row: bin_label(row["margin_dev"], bins_of_margin),
                      margin_labels))
    groupings.append(("move the dev net played", pattern_label, PATTERN_ORDER))
    return groupings


def seed_agreement_table(rows, rng):
    """
    N5: how often two nets pick the same move, per pair and bin, with a 95% CI from resampling deals.
    rows: choice rows (forced dropped) of the seed-agreement table; every scorer saw the position the
    dev net chose in, so a pair's share is agreement on the same decisions.
    rng: a numpy Generator, so a seed replays the CIs.
    Returns a list of dicts: grouping, bin, pair (or CHANCE), n, share, low, high; bins in drawing
    order. The chance row is the mean of 1/K over the bin's rows, not 1 over the mean K: a bin
    mixing 2-move and 20-move turns has chance near 0.28, not 0.09.
    Raises ValueError if a grouping's bins do not hold every row once (a row lost or doubled).
    """
    pairs = SEED_PAIRS + DEV_PAIRS
    table = []
    for grouping, group_of_row, bin_order in seed_agreement_groupings(rows):
        # Each pair's share, then the chance share, each {bin: (n, share, low, high)}.
        shares_by_pair = {}
        for pair in pairs:
            agree = functools.partial(tops_agree, pair[0], pair[1])
            shares_by_pair[pair_name(pair)] = share_with_bootstrap_ci(rows, group_of_row, agree, rng)
        shares_by_pair[CHANCE] = share_with_bootstrap_ci(rows, group_of_row, chance_of_agreeing, rng)

        # Every row lands in exactly one bin of the grouping.
        rows_in_bins = 0
        for n, _share, _low, _high in shares_by_pair[CHANCE].values():
            rows_in_bins += n
        if rows_in_bins != len(rows):
            raise ValueError(f"{grouping}: bins hold {rows_in_bins} rows, the table has {len(rows)}")

        for bin_name in bin_order:
            for name, shares in shares_by_pair.items():
                if bin_name not in shares:
                    continue
                n, share, low, high = shares[bin_name]
                table.append({"grouping": grouping, "bin": bin_name, "pair": name, "n": n,
                              "share": share, "low": low, "high": high})
    return table


def draw_agreement_panel(panel, table, grouping):
    """
    One N5 panel: per bin, a dot with its 95% CI for each pair, and a dashed line at chance.
    table: seed_agreement_table rows; grouping: which grouping's rows to draw.
    """
    bins = []
    n_by_bin = {}
    for row in table:
        if row["grouping"] == grouping and row["bin"] not in n_by_bin:
            bins.append(row["bin"])
            n_by_bin[row["bin"]] = row["n"]
    pair_names = []
    for pair in SEED_PAIRS + DEV_PAIRS:
        pair_names.append(pair_name(pair))

    for row in table:
        if row["grouping"] != grouping:
            continue
        x = bins.index(row["bin"])
        if row["pair"] == CHANCE:
            panel.plot([x - CHANCE_HALF_WIDTH, x + CHANCE_HALF_WIDTH], [row["share"], row["share"]],
                       linestyle="--", color=MUTED_INK, linewidth=1.5)
            continue
        # Pairs side by side, centred on the bin.
        position = pair_names.index(row["pair"])
        x = x + (position - (len(pair_names) - 1) / 2) * PAIR_OFFSET
        colour = PAIR_COLOURS[row["pair"]]
        if row["pair"].startswith("dev"):
            face = WHITE
        else:
            face = colour
        panel.plot([x, x], [row["low"], row["high"]], color=colour, linewidth=1.5)
        panel.plot(x, row["share"], PAIR_MARKERS[row["pair"]], color=colour, markerfacecolor=face,
                   markersize=DOT_SIZE - 2)

    labels = []
    for bin_name in bins:
        labels.append(f"{bin_name}\nn {n_by_bin[bin_name]:,}")
    panel.set_xticks(range(len(bins)))
    panel.set_xticklabels(labels, fontsize=PANEL_FONT_SIZE)
    panel.set_ylim(0, 1)
    panel.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    panel.grid(axis="y", color="#e3e3e3")
    panel.set_axisbelow(True)
    for side in ["top", "right"]:
        panel.spines[side].set_visible(False)
    panel.set_title(f"by {grouping}", fontsize=PANEL_FONT_SIZE + 2)


def write_seed_agreement(table, results_dir=RESULTS_DIR):
    """
    Writes N5: seed_agreement.csv (every row of the table) and seed_agreement.png, a 2 x 2 grid, one
    panel per grouping (legal moves, situation, dev margin, move played), the all-choices share in
    the title. Returns the PNG's path.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "seed_agreement.csv", "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    # The panels: every grouping but the all-choices one, in table order.
    groupings = []
    for row in table:
        if row["grouping"] != ALL_CHOICES and row["grouping"] not in groupings:
            groupings.append(row["grouping"])
    figure, axes = plt.subplots(2, 2, figsize=SEED_AGREEMENT_FIGURE_SIZE)
    for index, grouping in enumerate(groupings):
        draw_agreement_panel(axes[index // 2][index % 2], table, grouping)
    for row_axes in axes:
        row_axes[0].set_ylabel("share of choices where the two pick the same move")

    # Headline: each pair's all-choices share, and chance.
    headline = []
    for row in table:
        if row["grouping"] == ALL_CHOICES:
            headline.append(f"{row['pair']} {row['share']:.1%}")
    figure.suptitle("N5: do two nets pick the same move? The dev net plays; every net scores the same "
                    f"positions (dev deals, seed 22, choices only, 95% CI by deal)\nall choices: "
                    + ", ".join(headline), fontsize=PANEL_FONT_SIZE + 3)

    # Legend: the six pairs, then chance.
    handles = []
    for pair in SEED_PAIRS + DEV_PAIRS:
        name = pair_name(pair)
        if name.startswith("dev"):
            face = WHITE
        else:
            face = PAIR_COLOURS[name]
        handles.append(plt.Line2D([], [], linestyle="", marker=PAIR_MARKERS[name], color=PAIR_COLOURS[name],
                                  markerfacecolor=face, markersize=DOT_SIZE - 2, label=name))
    handles.append(plt.Line2D([], [], linestyle="--", color=MUTED_INK, label="chance (mean of 1/K)"))
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                  fontsize=PANEL_FONT_SIZE + 1)
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    png_path = results_dir / "seed_agreement.png"
    figure.savefig(png_path, dpi=SAVE_DPI)
    plt.close(figure)
    return png_path


def main():
    """
    Builds every N1 and N2 figure and table from the stage 1 tables, one seeded bootstrap stream.
    --compare heuristic (default): net W1024 vs heuristic and the site. --compare widths (N6): net
    W1024 vs net W512, files prefixed width_. --compare seeds (N5): seed_agreement.png and .csv only.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", choices=list(COMPARISONS) + [SEEDS], default="heuristic")
    compare = parser.parse_args().compare
    rng = np.random.default_rng(STYLE_BOOTSTRAP_SEED)

    # N5 reads its own table and writes only its own files.
    if compare == SEEDS:
        rows = read_choice_rows(TABLES_DIR / SEED_AGREEMENT_TABLE)
        print(write_seed_agreement(seed_agreement_table(rows, rng)))
        return
    comparison = COMPARISONS[compare]

    # Only the comparison's agents, so every per-group table and figure draws just those.
    all_groups = load_style_groups()
    groups = {}
    for agent in comparison["agents"]:
        groups[agent] = all_groups[agent]

    print(write_pattern_shares(pattern_share_table(groups, rng), comparison))
    situation_table = situation_share_table(groups, rng, comparison)
    for png_path in write_situation_figures(situation_table, comparison):
        print(png_path)
    rank_table = rank_group_table(groups, rng, comparison)
    for png_path in write_rank_group_figures(rank_table, comparison):
        print(png_path)
    print(write_gap_summary(situation_table + rank_table, comparison))
    print(write_card_timing(card_timing_table(groups, rng, comparison), comparison))


if __name__ == "__main__":
    main()
