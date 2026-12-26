"""Tests for scripts/match_aware/mix_pricing.py (stage plan `specialist_arms`, step 3, piece 1)."""

import json
from pathlib import Path

import numpy as np
import pytest
from match_aware.compare import PERCENT, match_win_chance
from match_aware.mix_pricing import price_blends
from match_aware.report import counter_of

from stacker.match_model import START_SCORES, match_elo_table, match_win_table, score_visits

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "specialist_analysis" / "match_aware"
ROLLOUTS_NAME = "match_aware_rollouts_dev_n200_r512_every16_seed22"

# Three saved choices hold two moves with the same match chance. Scaling by the multiplier rounds
# them differently, so the other move wins the tie; that moves the cost by 0.0002 pp.
TIE_ROUNDING_PP = 0.001

NET_SEAT = 0
# Net at 4, nobody else above 3: 1st place (+2) ends the match at 6 alone.
TWO_POINTS_WIN = (4, 3, 1, 1)
# Move A: always 2nd behind seat 1, 1 point. Move B: 1st 8 times in 20, else out: 0.8 points.
SURE_SECOND = [[1, 0, 20]]
GAMBLE_FOR_FIRST = [[0, 1, 8], [1, 2, 12]]
POINTS_GAP = 0.2
EVERY = 8
SEATS = 4


# (points, elo, win) weights, as in mix_pricing.BLENDS.
ELO_ONLY = (0.0, 1.0, 0.0)
WIN_ONLY = (0.0, 0.0, 1.0)
HALF_POINTS_HALF_WIN = (0.5, 0.0, 0.5)

# Net at 1 and seat 1 at 5: the three goals pick three different moves here.
FAR_BEHIND = (1, 5, 3, 3)
# 1st 9 times in 20 (0.9 points). When it misses, move C lets seats 2 and 3 score, move D seats 1 and 2.
FIRST_ELSE_2_3 = [[0, 1, 9], [2, 3, 11]]
FIRST_ELSE_1_2 = [[0, 2, 9], [1, 2, 11]]
POINTS_OF_MOVES = [1.0, 0.9, 0.9]


def priced_blend(record, blend):
    """The entry of price_blends' output for one (points, elo, win) blend."""
    for priced in record["blends"]:
        if (priced["points_weight"], priced["elo_weight"], priced["win_weight"]) == blend:
            return priced
    raise KeyError(blend)


# catches: the wrong seat, wrong visit or sampling weights, the blend's weights in the wrong order, or
# picking and pricing on the same play-outs. Win only is the match pick, so report.py's saved number
# and CI must come back.
def test_win_only_returns_the_match_checks_saved_cost():
    rows = []
    for line in (RESULTS_DIR / f"{ROLLOUTS_NAME}.jsonl").read_text().splitlines():
        rows.append(json.loads(line))
    run_info = json.loads((RESULTS_DIR / f"{ROLLOUTS_NAME}.json").read_text())
    saved = json.loads((RESULTS_DIR / "summary.json").read_text())["held_out"]["cost_per_match_pp"]

    table = match_win_table()
    record = price_blends(rows, table, score_visits(table), run_info["every"], run_info["deals"])
    win_only = priced_blend(record, WIN_ONLY)["win_change_pp"]
    assert win_only["value"] == pytest.approx(saved["value"], abs=TIE_ROUNDING_PP)
    assert win_only["ci_low"] == pytest.approx(saved["ci_low"], abs=TIE_ROUNDING_PP)
    assert win_only["ci_high"] == pytest.approx(saved["ci_high"], abs=TIE_ROUNDING_PP)


# catches: the win multiplier missing or upside down, which win only cannot show, and points averaged
# to one hand instead of summed over the match. The gamble costs 0.2 points and gains less than 0.2 win
# chance, so an even blend on raw values would stay with points. At the start score the win gap is
# small, so the multiplier is large enough to switch at 4-3-1-1 only.
def test_even_blend_takes_the_gamble_only_where_the_match_hangs_on_it():
    table = match_win_table()
    visits = {TWO_POINTS_WIN: 1.0, START_SCORES: 1.0}
    moves = [SURE_SECOND, GAMBLE_FOR_FIRST]
    row = {"deal": 0, "seat": NET_SEAT, "counts_choose": moves, "counts_score": moves}

    gamble_chance = match_win_chance(counter_of(GAMBLE_FOR_FIRST), NET_SEAT, TWO_POINTS_WIN, table)
    safe_chance = match_win_chance(counter_of(SURE_SECOND), NET_SEAT, TWO_POINTS_WIN, table)
    win_gap = gamble_chance - safe_chance
    assert 0 < win_gap < POINTS_GAP

    # One deal, one choice, two scores each visited once, switched at one of them.
    record = price_blends([row], table, visits, EVERY, 1)
    even_blend = priced_blend(record, HALF_POINTS_HALF_WIN)
    assert even_blend["win_change_pp"]["value"] == pytest.approx(win_gap * PERCENT * EVERY / SEATS)
    assert even_blend["points_change"]["value"] == pytest.approx(-POINTS_GAP * EVERY / SEATS)


# catches: Elo and win swapped or read from the same table, and the Elo multiplier taken from win.
# At 1-5-3-3 points pick the first move, Elo the second and win the third.
def test_elo_only_picks_and_prices_by_elo():
    win_table = match_win_table()
    elo_table = match_elo_table(win_table)
    moves = [SURE_SECOND, FIRST_ELSE_2_3, FIRST_ELSE_1_2]
    row = {"deal": 0, "seat": NET_SEAT, "counts_choose": moves, "counts_score": moves}

    elo_values = []
    win_values = []
    for move in moves:
        elo_values.append(match_win_chance(counter_of(move), NET_SEAT, FAR_BEHIND, elo_table))
        win_values.append(match_win_chance(counter_of(move), NET_SEAT, FAR_BEHIND, win_table))
    assert np.argmax(elo_values) == 1
    assert np.argmax(win_values) == 2

    record = price_blends([row], win_table, {FAR_BEHIND: 1.0}, EVERY, 1)
    elo_only = priced_blend(record, ELO_ONLY)
    assert elo_only["elo_change"]["value"] == pytest.approx((elo_values[1] - elo_values[0]) * EVERY / SEATS)
    assert record["multipliers"]["elo"] == pytest.approx(np.std(POINTS_OF_MOVES) / np.std(elo_values))
