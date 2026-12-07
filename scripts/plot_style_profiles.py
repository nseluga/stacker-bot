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

import csv
import functools
import json
from collections import Counter
from pathlib import Path

import matplotlib

# Draw to files only, no window (runs headless on teapot too).
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from stacker.style_profiles import (
    BOMB,
    MULTI_RUN,
    OPPONENT_DANGER_BINS,
    OWN_CARDS_BINS,
    PAIR,
    PASS_LABEL,
    RUN,
    SINGLE,
    TRIPLE,
    pattern_label,
    phase_cells,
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
HEURISTIC_TABLE = "heuristic_dev_n1000_seed22.jsonl"
SITE_TABLE = "site_2026-12-05.jsonl"

# The groups every figure draws, in this order.
NET_W1024 = "net W1024"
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

# Situation figures. Columns: the four agent panels, then the paired gap; rows: lead, then follow.
SITUATION_COLUMNS = [NET_W1024, HEURISTIC, SITE_ALL, SITE_WITHOUT_TOP, NET_MINUS_HEURISTIC]
SITUATION_AGENTS = [NET_W1024, HEURISTIC, SITE_ALL, SITE_WITHOUT_TOP]
SITUATION_SIDES = [LEAD, FOLLOW]
# A play's share runs white to the play's own colour, 0 to the largest share of that play in its
# figure (shared by all its panels), so rare plays like bombs stay visible. Pass is a pale grey, so
# its ramp ends on a darker grey to keep the scale readable.
WHITE = "#ffffff"
PASS_RAMP_END = "#7a7a7a"
# The smallest scale top a figure uses, so a play nobody makes still gets a valid scale.
MIN_SCALE_TOP = 0.01
# Gap: orange where the net does it less, blue where more, grey at 0 (the dataviz diverging rule).
GAP_COLOURS = LinearSegmentedColormap.from_list("gap", ["#f47230", "#e3e3e3", "#257de0"])
# A gap cell whose CI covers 0 is flat light grey, its number in muted ink.
GAP_COVERS_ZERO_FILL = "#f4f4f4"
# A cell with no rows stays white.
MISSING_CELL_FILL = "#ffffff"
# Fills darker than this (relative luminance) take light ink.
DARK_FILL_LUMINANCE = 0.45
SITUATION_FIGURE_SIZE = (20, 9)
# Top-play overview: lightness runs from pale at this share of the top play to full colour at that
# one; a top play below PALE still shows at TOP_PLAY_PALEST strength, so its hue stays readable.
TOP_PLAY_PALE_SHARE = 0.3
TOP_PLAY_FULL_SHARE = 0.8
TOP_PLAY_PALEST = 0.15
TOP_PLAY_FIGURE_SIZE = (18, 10)


def read_choice_rows(table_path):
    """The rows of one decision table where the player had a choice (forced rows dropped)."""
    choice_rows = []
    with open(table_path) as table_file:
        for line in table_file:
            row = json.loads(line)
            if not row["forced"]:
                choice_rows.append(row)
    return choice_rows


def load_style_groups(tables_dir=TABLES_DIR):
    """
    Reads the stage 1 tables into the groups the style figures draw, choice rows only.
    tables_dir: the folder holding the tables (a test passes its own).
    Returns {group name: list of rows}, in the order NET_W1024, HEURISTIC, SITE_ALL, SITE_WITHOUT_TOP.
    Net rows carry a seed_table field ("seed 0" ...) for the per-seed dots.
    """
    groups = {}

    # The three seeds played the same dev deals, so a deal number means one deal in every table:
    # a bootstrap draw of a deal takes its rows from all three seeds together (a paired draw).
    net_rows = []
    for seed_label, table_name in W1024_SEED_TABLES.items():
        for row in read_choice_rows(tables_dir / table_name):
            row["seed_table"] = seed_label
            net_rows.append(row)
    groups[NET_W1024] = net_rows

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


def write_pattern_shares(table, results_dir=RESULTS_DIR):
    """
    Writes N1: pattern_shares.csv (every row of the table, CIs included) and pattern_shares.png.
    table: the rows from pattern_share_table.
    The figure is a 2 x 3 grid of panels, lead and follow by own-cards bin. Each panel holds one 100%
    stacked bar per group, split into the patterns in PATTERN_ORDER, with the net's three seeds as
    thin bars under it; segments of 5% or more print their share, and each bar ends with its n.
    Returns the PNG's path.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # The table view: one CSV line per (group, seed, situation, pattern).
    csv_path = results_dir / "pattern_shares.csv"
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
                    "(dev deals, seed 22; site copy not evidence; 95% CIs in pattern_shares.csv)")
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))

    png_path = results_dir / "pattern_shares.png"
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


def situation_share_table(groups, rng):
    """
    The numbers behind the situation figures: for each side (lead, follow) and play in PATTERN_ORDER,
    the play's share of that side's choices on the 12-cell grid of own cards (OWN_CARDS_BINS) by the
    nearest rival's cards (OPPONENT_DANGER_BINS), per group, plus the paired net - heuristic gap.
    groups: {group name: choice rows}, from load_style_groups. rng: a numpy Generator.
    Returns a list of dicts with measure, side, pattern, group, own_bin, danger_bin, n, n_other, value,
    low, high, ci_covers_zero; n_other (the heuristic's n) and ci_covers_zero are filled on gap rows only.
    Raises ValueError if a group's cell n's do not add to its lead (or follow) count, or if the plays'
    shares in one cell do not add to 1.
    """
    cell_readers = {LEAD: lead_cell, FOLLOW: follow_cell}
    table = []
    for side in SITUATION_SIDES:
        cell_of_row = cell_readers[side]

        # Each play's share per group and cell, summed per cell to check they add to 1.
        share_totals = {}
        for pattern in PATTERN_ORDER:
            counts_as_pattern = functools.partial(row_has_pattern, pattern)
            measure = measure_name(side, pattern)
            for group_name, rows in groups.items():
                shares = share_with_bootstrap_ci(rows, cell_of_row, counts_as_pattern, rng)

                # Every row of the side lands in exactly one cell, so the cell n's add to that count
                # (the n's are the same for every play, so the first play checks them).
                if pattern == PATTERN_ORDER[0]:
                    rows_read = 0
                    for row in rows:
                        if cell_of_row(row) is not None:
                            rows_read += 1
                    cell_total = 0
                    for n, _share, _low, _high in shares.values():
                        cell_total += n
                    if cell_total != rows_read:
                        raise ValueError(f"{side} {group_name}: cells hold {cell_total} of {rows_read} rows")

                for _own_low, _own_high, own_label in OWN_CARDS_BINS:
                    for _danger_low, _danger_high, danger_label in OPPONENT_DANGER_BINS:
                        cell = (own_label, danger_label)
                        if cell not in shares:
                            continue
                        n, share, low, high = shares[cell]
                        table.append({
                            "measure": measure, "side": side, "pattern": pattern, "group": group_name,
                            "own_bin": own_label, "danger_bin": danger_label, "n": n, "n_other": "",
                            "value": share, "low": low, "high": high, "ci_covers_zero": "",
                        })
                        total_key = (group_name, cell)
                        if total_key not in share_totals:
                            share_totals[total_key] = 0
                        share_totals[total_key] += share

            # The paired gap, net minus heuristic, on their shared dev deals.
            differences = share_difference_with_bootstrap_ci(
                groups[NET_W1024], groups[HEURISTIC], cell_of_row, counts_as_pattern, rng
            )
            for _own_low, _own_high, own_label in OWN_CARDS_BINS:
                for _danger_low, _danger_high, danger_label in OPPONENT_DANGER_BINS:
                    cell = (own_label, danger_label)
                    if cell not in differences:
                        continue
                    n_net, n_heuristic, difference, low, high = differences[cell]
                    table.append({
                        "measure": measure, "side": side, "pattern": pattern, "group": NET_MINUS_HEURISTIC,
                        "own_bin": own_label, "danger_bin": danger_label, "n": n_net, "n_other": n_heuristic,
                        "value": difference, "low": low, "high": high, "ci_covers_zero": low <= 0 <= high,
                    })

        # Every choice has exactly one play, so a cell's play shares must add to 1.
        for (group_name, cell), share_total in share_totals.items():
            if abs(share_total - 1) > SHARE_SUM_TOLERANCE:
                raise ValueError(f"{side} {group_name} {cell}: play shares add to {share_total}")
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


def write_play_figure(table, pattern, results_dir=RESULTS_DIR):
    """
    Writes situation_<pattern>.png: how often each agent makes this play in each situation.
    table: the rows from situation_share_table. pattern: one of PATTERN_ORDER.
    Two rows of panels (lead, follow; follow only for pass) by SITUATION_COLUMNS. In each panel x is own cards left
    (shrinking to the right) and y the nearest rival's cards (danger rising downward); each cell
    prints its share and n. Agent panels run white to the play's colour, 0 to the largest share of
    this play anywhere in the figure; the gap column is a symmetric orange-grey-blue scale, with
    cells whose 95% CI covers 0 drawn flat grey.
    Returns the PNG's path.
    """
    # The figure's two scales: the largest share of this play, and the largest gap either way.
    largest_share = MIN_SCALE_TOP
    largest_gap = MIN_SCALE_TOP
    for row in table:
        if row["pattern"] != pattern:
            continue
        if row["group"] == NET_MINUS_HEURISTIC:
            largest_gap = max(largest_gap, abs(row["value"]))
        else:
            largest_share = max(largest_share, row["value"])

    if pattern == PASS_LABEL:
        ramp_end = PASS_RAMP_END
    else:
        ramp_end = PATTERN_COLOURS[pattern]
    share_colours = LinearSegmentedColormap.from_list(pattern, [WHITE, ramp_end])
    share_colours.set_bad(MISSING_CELL_FILL)
    gap_colours = GAP_COLOURS.copy()
    gap_colours.set_bad(MISSING_CELL_FILL)

    # Nobody can pass on a lead, so the pass figure draws the follow row only.
    if pattern == PASS_LABEL:
        sides = [FOLLOW]
        figure_size = (SITUATION_FIGURE_SIZE[0], SITUATION_FIGURE_SIZE[1] / 2)
    else:
        sides = SITUATION_SIDES
        figure_size = SITUATION_FIGURE_SIZE
    # squeeze=False keeps axes 2-D even with one row.
    figure, axes = plt.subplots(len(sides), len(SITUATION_COLUMNS), figsize=figure_size, squeeze=False)
    share_axes = []
    for panel_row, side in enumerate(sides):
        measure = measure_name(side, pattern)
        for panel_column, group in enumerate(SITUATION_COLUMNS):
            panel = axes[panel_row][panel_column]
            values, ns, other_ns, covers_zero = cell_grid(table, measure, group)
            is_gap = group == NET_MINUS_HEURISTIC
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
                        n_text = f"net n {ns[danger, own]:,}\nheur n {other_ns[danger, own]:,}"
                    else:
                        value_text = f"{value:.0%}"
                        n_text = f"n {ns[danger, own]:,}"
                    panel.text(own, danger, f"{value_text}\n{n_text}", ha="center", va="center",
                               color=ink, fontsize=PANEL_FONT_SIZE)

            style_situation_panel(panel, f"{side} · {group}", panel_column == 0, panel_row == len(sides) - 1)
            if is_gap:
                gap_bar = figure.colorbar(image, ax=panel, fraction=0.05)
                gap_bar.set_label("net minus heuristic (grey: 95% CI covers 0)")
    share_bar = figure.colorbar(share_axes[0].images[0], ax=share_axes, fraction=0.02)
    share_bar.set_label(f"share of choices that are a {pattern}")

    figure.suptitle(f"{pattern}: share of choices by situation (full colour = {largest_share:.0%}, the largest "
                    f"here; dev deals, seed 22; site copy not evidence; 95% CIs in situation_shares.csv)")
    png_path = results_dir / f"situation_{pattern}.png"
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
    table: the rows from situation_share_table. Two rows of panels (lead, follow) by SITUATION_AGENTS.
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
        if row["group"] == NET_MINUS_HEURISTIC:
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

    figure, axes = plt.subplots(len(SITUATION_SIDES), len(SITUATION_AGENTS), figsize=TOP_PLAY_FIGURE_SIZE)
    for panel_row, side in enumerate(SITUATION_SIDES):
        for panel_column, group in enumerate(SITUATION_AGENTS):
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


def write_situation_figures(table, results_dir=RESULTS_DIR):
    """
    Writes situation_shares.csv (every row of the table, CIs included), one situation_<play>.png per
    play in PATTERN_ORDER, and situation_top_play.png.
    table: the rows from situation_share_table. Returns the PNG paths.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "situation_shares.csv"
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(table[0].keys()))
        writer.writeheader()
        for row in table:
            writer.writerow(row)

    png_paths = []
    for pattern in PATTERN_ORDER:
        png_paths.append(write_play_figure(table, pattern, results_dir))
    png_paths.append(write_top_play_figure(table, results_dir))
    return png_paths
