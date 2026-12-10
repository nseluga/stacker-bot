"""Tests for scripts/plot_style_profiles.py (stage plan `specialist_analysis`, stage 2)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import plot_style_profiles
from plot_style_profiles import (
    cell_grid,
    HEURISTIC,
    NET_W1024,
    SITE_ALL,
    SITE_WITHOUT_TOP,
    NET_MINUS_HEURISTIC,
    largest_clear_gaps,
    load_style_groups,
    pattern_share_table,
    situation_share_table,
    top_two_plays,
)


def write_table(path, rows):
    """Writes rows as a decision table, one JSON object per line."""
    with open(path, "w") as table_file:
        for row in rows:
            table_file.write(json.dumps(row) + "\n")


def tiny_tables(tables_dir, site_rows):
    """
    Writes the tables load_style_groups reads: every agent table holds one forced and one choice
    row; the site table holds site_rows.
    """
    agent_rows = [{"deal": 0, "forced": True}, {"deal": 0, "forced": False}]
    for table_name in plot_style_profiles.W1024_SEED_TABLES.values():
        write_table(tables_dir / table_name, agent_rows)
    for table_name in plot_style_profiles.W512_SEED_TABLES.values():
        write_table(tables_dir / table_name, agent_rows)
    write_table(tables_dir / plot_style_profiles.HEURISTIC_TABLE, agent_rows)
    write_table(tables_dir / plot_style_profiles.SITE_TABLE, site_rows)


def site_row(person, forced):
    """A site row holding only the fields the loader reads."""
    return {"deal": 0, "person": person, "forced": forced}


# catches: forced turns counted in a share (the own 1-3 row would fill with passes nobody chose).
def test_only_choice_rows_are_kept(tmp_path):
    tiny_tables(tmp_path, [site_row(1, True), site_row(1, False)])
    groups = load_style_groups(tmp_path)
    for name in [NET_W1024, HEURISTIC, SITE_ALL]:
        assert len(groups[name]) > 0, name
        for row in groups[name]:
            assert row["forced"] is False, name


# catches: the wrong person dropped from the second site bar, or nobody dropped.
def test_site_bar_without_top_player(tmp_path):
    site_rows = []
    for _ in range(3):
        site_rows.append(site_row(5, False))
    site_rows.append(site_row(7, False))
    # Person 7's forced rows make them the most frequent overall, but not by choices.
    for _ in range(4):
        site_rows.append(site_row(7, True))
    tiny_tables(tmp_path, site_rows)

    people_left = []
    for row in load_style_groups(tmp_path)[SITE_WITHOUT_TOP]:
        people_left.append(row["person"])
    assert people_left == [7]


def decision(deal, leading, kind, group_size, num_ranks, seed_table=None):
    """A choice row early in the hand (every seat on 13 cards), holding the fields N1 reads."""
    row = {"deal": deal, "seat": 0, "turn_index": 0, "own_cards_left": 13, "leading": leading,
           "kind": kind, "group_size": group_size, "num_ranks": num_ranks}
    for seat in range(4):
        row[f"cards_left_{seat}"] = 13
    if seed_table is not None:
        row["seed_table"] = seed_table
    return row


def share_of(table, group, seed, situation, pattern):
    """The share in one row of a pattern_share_table result."""
    for row in table:
        if (row["group"], row["seed"], row["situation"], row["pattern"]) == (group, seed, situation, pattern):
            return row["share"]
    raise KeyError((group, seed, situation, pattern))


# catches: lead and follow rows swapped or merged.
def test_lead_and_follow_are_separate_panels():
    rows = [decision(0, True, "set", 1, 1), decision(1, False, "pass", None, None)]
    table = pattern_share_table({"g": rows}, np.random.default_rng(0))
    assert share_of(table, "g", "all", "lead", "single") == 1
    assert share_of(table, "g", "all", "follow", "pass") == 1


# catches: per-seed rows computed from the pooled rows.
def test_per_seed_rows_use_only_that_seed():
    rows = [
        decision(0, False, "set", 1, 1, "seed 0"),
        decision(1, False, "set", 1, 1, "seed 0"),
        decision(0, False, "pass", None, None, "seed 1"),
        decision(1, False, "pass", None, None, "seed 1"),
    ]
    table = pattern_share_table({"net": rows}, np.random.default_rng(0))
    assert share_of(table, "net", "seed 0", "follow", "single") == 1
    assert share_of(table, "net", "all", "follow", "single") == 0.5


def value_of(table, measure, group, own_bin, danger_bin):
    """The value in one row of a situation_share_table result."""
    for row in table:
        if (row["measure"], row["group"], row["own_bin"], row["danger_bin"]) == (measure, group, own_bin, danger_bin):
            return row["value"]
    raise KeyError((measure, group, own_bin, danger_bin))


def both_sides(rows):
    """The two groups situation_share_table always reads, here holding the same rows."""
    return {NET_W1024: rows, HEURISTIC: rows}


# catches: lead rows mixed into the follow shares, or follows into the lead shares.
def test_situation_sides_read_their_own_rows():
    rows = [decision(0, True, "set", 1, 1), decision(1, False, "pass", None, None)]
    table = situation_share_table(both_sides(rows), np.random.default_rng(0))
    assert value_of(table, "follow pass", NET_W1024, "9-13", "9-13") == 1
    assert value_of(table, "lead single", NET_W1024, "9-13", "9-13") == 1


# catches: own and danger axes swapped when the cell is unpacked (a mirrored map).
def test_situation_cell_axes():
    row = decision(0, False, "pass", None, None)
    row["own_cards_left"] = 10
    row["cards_left_0"] = 10
    row["cards_left_2"] = 2
    table = situation_share_table(both_sides([row]), np.random.default_rng(0))
    assert value_of(table, "follow pass", NET_W1024, "9-13", "2-3") == 1


# catches: the grid transposed or an axis reversed (the danger effect drawn on the wrong axis).
def test_cell_grid_puts_late_and_dangerous_bottom_right():
    table = [{"measure": "m", "group": "g", "own_bin": "1-3", "danger_bin": "1", "n": 4,
              "n_other": "", "value": 0.5, "low": 0, "high": 1, "ci_covers_zero": ""}]
    values, ns, _other_ns, _covers_zero = cell_grid(table, "m", "g")
    assert values.shape == (4, 3)
    assert values[3, 2] == 0.5
    assert ns[3, 2] == 4
    assert np.isnan(values).sum() == 11


# catches: sorting the wrong way (the two rarest plays printed as the top ones).
def test_top_two_plays_most_common_first():
    top_two = top_two_plays({"pass": 0.1, "single": 0.6, "pair": 0.3})
    assert top_two == [("single", 0.6), ("pair", 0.3)]


def gap_row(value, covers_zero):
    """A gap row holding only the fields largest_clear_gaps reads."""
    return {"group": NET_MINUS_HEURISTIC, "value": value, "ci_covers_zero": covers_zero}


# catches: sorting by signed gap (big negatives dropped), or CI-covering gaps kept.
def test_largest_clear_gaps_by_size_either_sign():
    table = [gap_row(0.05, False), gap_row(-0.30, False), gap_row(0.50, True), gap_row(0.10, False)]
    values = []
    for row in largest_clear_gaps(table, 2):
        values.append(row["value"])
    assert values == [-0.30, 0.10]


def agreement_row(deal, legal_moves, tops):
    """A seed-agreement choice row: a single led early in the hand, with each scorer's top move."""
    row = decision(deal, True, "set", 1, 1)
    row["legal_moves"] = legal_moves
    row["margin_dev"] = float(deal)
    for name, top in tops.items():
        row[f"top_{name}"] = top
    return row


def agreement_share(table, grouping, bin_name, pair):
    """One share from a seed_agreement_table result."""
    for row in table:
        if (row["grouping"], row["bin"], row["pair"]) == (grouping, bin_name, pair):
            return row["share"]
    raise KeyError((grouping, bin_name, pair))


# catches: chance taken as 1 over the mean K (1/3 here) instead of the mean of 1/K (0.375); a pair
# compared on the wrong columns (seed0 vs seed2 would read 1, not 0); a row put in the wrong K bin.
def test_seed_agreement_known_shares_and_chance():
    rows = [
        agreement_row(0, 2, {"dev": 0, "seed0": 0, "seed1": 0, "seed2": 1}),
        agreement_row(1, 4, {"dev": 1, "seed0": 1, "seed1": 1, "seed2": 0}),
    ]
    table = plot_style_profiles.seed_agreement_table(rows, np.random.default_rng(0))
    everything = plot_style_profiles.ALL_CHOICES
    assert agreement_share(table, everything, everything, "seed0-seed1") == 1
    assert agreement_share(table, everything, everything, "seed0-seed2") == 0
    assert agreement_share(table, everything, everything, "chance") == 0.375
    assert agreement_share(table, "legal moves", "2", "chance") == 0.5
    assert agreement_share(table, "legal moves", "3-4", "chance") == 0.25
