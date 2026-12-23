"""Tests for running and reading the bomb check (stage plan `bomb_timing`, piece B4)."""

import pathlib
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

import numpy as np
import pytest

from bomb_timing.deal_bomb_hands import deal_bomb_hands
from bomb_timing.read_bomb_timing import (
    ALWAYS_BOMB, HOLD_RULES, NATE_DECIDES, NORMAL, NOT_CONFIRMED, PLAN_TRAINING, SMALL_GAIN, TEST, TUNE,
    best_rule, choice_rows, home_gains, next_step, table_gains,
)
from bomb_timing.hold_rule import BOMBED, HELD
from bomb_timing.run_bomb_timing import list_jobs, play_deal
from mistake_replay.read_mistake_replay import HELD_OUT_TABLES, HOME_TABLES

from stacker.agents import greedy_agent, random_agent

DEV_SEED = 22
BOMB_HANDS = 30


def flat_scorer(observation, actions):
    """Every move is worth the same, so a rule takes the first move it allows."""
    return [0.0] * len(actions)


# catches: the normal game and a rule's game on different deals, seats or luck. A rule that never applies
# (no card limit is that high) must score exactly what the normal game scores, with random rivals.
def test_a_rule_that_never_applies_changes_nothing(monkeypatch):
    never_applies = "never applies"
    monkeypatch.setitem(HOLD_RULES, never_applies, (13, True))
    rivals = {}
    for table in HOME_TABLES + HELD_OUT_TABLES:
        rivals[table] = [random_agent, greedy_agent, random_agent]
    rules = [NORMAL, never_applies, ALWAYS_BOMB]
    jobs = list_jobs(TEST, deal_bomb_hands(BOMB_HANDS, DEV_SEED), DEV_SEED, HOME_TABLES + HELD_OUT_TABLES, rules)
    always_bomb_differs = False
    for job in jobs:
        row = play_deal(job, greedy_agent, flat_scorer, rivals)
        assert row["scores"][never_applies] == row["scores"][NORMAL]
        assert row["seat"] == row["deal"] % 4
        if row["scores"][ALWAYS_BOMB] != row["scores"][NORMAL]:
            always_bomb_differs = True
    # A run in which no rule could change a score would pass the check above for nothing.
    assert always_bomb_differs


def hand_row(hand_set, deal, table, scores_by_rule):
    """One saved row. Rules not named score the same as the normal game (1 point)."""
    scores = {NORMAL: 1}
    for rule in HOLD_RULES:
        scores[rule] = 1
    scores.update(scores_by_rule)
    return {"hand_set": hand_set, "deal": deal, "table": table, "scores": scores, "choices": []}


# catches: the best rule picked with the test hands, or scored on the tune hands; the sign of the gain; tables
# averaged in the wrong way. The tune hands favor one rule and the test hands another.
def test_the_rule_is_picked_and_scored_on_different_hands():
    tune_favorite, test_favorite = list(HOLD_RULES)[2:4]
    rows = []
    for deal in (5, 9):
        rows.append(hand_row(TUNE, deal, HOME_TABLES[0], {tune_favorite: 2}))
        rows.append(hand_row(TUNE, deal, HOME_TABLES[1], {tune_favorite: 2}))
        # Deal numbers repeat across the two sets, since each has its own seed.
        rows.append(hand_row(TEST, deal, HOME_TABLES[0], {tune_favorite: 0, test_favorite: 2}))
        rows.append(hand_row(TEST, deal, HOME_TABLES[1], {tune_favorite: 1, test_favorite: 2}))
        rows.append(hand_row(TEST, deal, HELD_OUT_TABLES[0], {tune_favorite: 2, test_favorite: 2}))
    assert best_rule(rows) == tune_favorite
    assert home_gains(table_gains(rows, TEST, tune_favorite)) == [-0.5, -0.5]


# catches: a choice counted under the wrong kind or split, or taken from the tune hands or a held-out table.
def test_single_choices_land_in_their_own_rows():
    bomb = {"kind": BOMBED, "gap": 2, "rival_cards": 8, "own_other_cards": 9, "landed_on": "run", "normal_play_beats": True}
    late_bomb = {"kind": BOMBED, "gap": 0, "rival_cards": 3, "own_other_cards": 9, "landed_on": "run", "normal_play_beats": False}
    hold = {"kind": HELD, "gap": -1, "rival_cards": 4, "own_other_cards": 3, "landed_on": None, "normal_play_beats": None}
    ignored = dict(bomb, gap=50)
    rows = []
    # (hand set, deal, table, its choices)
    for hand_set, deal, table, choices in [
        (TEST, 1, HOME_TABLES[0], [bomb]), (TEST, 2, HOME_TABLES[1], [late_bomb, hold]),
        (TUNE, 1, HOME_TABLES[0], [ignored]), (TEST, 1, HELD_OUT_TABLES[0], [ignored]),
    ]:
        row = hand_row(hand_set, deal, table, {})
        row["choices"] = choices
        rows.append(row)

    seen = {}
    for table_row in choice_rows(rows, np.random.default_rng(DEV_SEED)):
        seen[table_row["test"], table_row["subset"]] = (table_row["y"], table_row["mean"])
    assert seen == {
        (BOMBED, "all"): (2, 1.0),
        (BOMBED, "closest rival 8+"): (1, 2.0),
        (BOMBED, "closest rival 1-3"): (1, 0.0),
        (BOMBED, "other cards 7+"): (2, 1.0),
        (BOMBED, "landed on run"): (2, 1.0),
        (BOMBED, "a normal play was also legal"): (1, 2.0),
        (BOMBED, "only a bomb was legal"): (1, 0.0),
        (HELD, "all"): (1, -1.0),
        (HELD, "closest rival 4-7"): (1, -1.0),
        (HELD, "other cards 0-3"): (1, -1.0),
    }


# catches: swapped or overlapping outcomes. One case per branch of the rule set before the run.
@pytest.mark.parametrize("home_interval, table_high, expected", [
    ((0.15, 0.05, 0.25), 0.3, PLAN_TRAINING),
    ((0.05, 0.01, 0.12), 0.3, SMALL_GAIN),
    ((0.15, 0.05, 0.25), -0.1, NATE_DECIDES),
    ((0.02, -0.03, 0.08), 0.3, NOT_CONFIRMED),
    ((0.06, -0.03, 0.15), 0.3, NATE_DECIDES),
    ((-0.06, -0.09, -0.03), 0.3, NATE_DECIDES),
])
def test_next_step(home_interval, table_high, expected):
    # The first table's CI includes 0, which is not a loss.
    table_intervals = {HOME_TABLES[0]: (0.1, -0.1, 0.3), HOME_TABLES[1]: (table_high - 0.1, table_high - 0.2, table_high)}
    assert next_step(home_interval, table_intervals) == expected
