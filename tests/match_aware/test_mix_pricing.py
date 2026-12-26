"""Tests for scripts/match_aware/mix_pricing.py (stage plan `specialist_arms`, step 3, piece 1)."""

import json
from pathlib import Path

import pytest
from match_aware.compare import PERCENT, match_win_chance
from match_aware.match_model import START_SCORES, match_win_table, score_visits
from match_aware.mix_pricing import price_mixes
from match_aware.report import counter_of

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


def priced_mix(record, mix):
    """The entry of price_mixes' output for one mix."""
    for priced in record["mixes"]:
        if priced["mix"] == mix:
            return priced
    raise KeyError(mix)


# catches: the wrong seat, wrong visit or sampling weights, the mix applied the wrong way round, or
# picking and pricing on the same play-outs. Mix 1 is the match pick, so report.py's saved number and
# CI must come back.
def test_match_only_returns_the_match_checks_saved_cost():
    rows = []
    for line in (RESULTS_DIR / f"{ROLLOUTS_NAME}.jsonl").read_text().splitlines():
        rows.append(json.loads(line))
    run_info = json.loads((RESULTS_DIR / f"{ROLLOUTS_NAME}.json").read_text())
    saved = json.loads((RESULTS_DIR / "summary.json").read_text())["held_out"]["cost_per_match_pp"]

    table = match_win_table()
    record = price_mixes(rows, table, score_visits(table), run_info["every"], run_info["deals"])
    match_only = priced_mix(record, 1.0)["match_gain_pp_per_match"]
    assert match_only["value"] == pytest.approx(saved["value"], abs=TIE_ROUNDING_PP)
    assert match_only["ci_low"] == pytest.approx(saved["ci_low"], abs=TIE_ROUNDING_PP)
    assert match_only["ci_high"] == pytest.approx(saved["ci_high"], abs=TIE_ROUNDING_PP)


# catches: the multiplier missing or upside down, which mix 1 cannot show. The gamble costs 0.2
# points and gains less than 0.2 match chance, so an even mix on raw values would stay with points. At
# the start score the match gap is small, so the multiplier is large enough to switch at 4-3-1-1.
def test_even_mix_takes_the_gamble_only_where_the_match_hangs_on_it():
    table = match_win_table()
    visits = {TWO_POINTS_WIN: 0.5, START_SCORES: 0.5}
    moves = [SURE_SECOND, GAMBLE_FOR_FIRST]
    row = {"deal": 0, "seat": NET_SEAT, "counts_choose": moves, "counts_score": moves}

    gamble_chance = match_win_chance(counter_of(GAMBLE_FOR_FIRST), NET_SEAT, TWO_POINTS_WIN, table)
    safe_chance = match_win_chance(counter_of(SURE_SECOND), NET_SEAT, TWO_POINTS_WIN, table)
    match_gap = gamble_chance - safe_chance
    assert 0 < match_gap < POINTS_GAP

    # One deal, one choice, switched at one of the two equally visited scores.
    record = price_mixes([row], table, visits, EVERY, 1)
    even_mix = priced_mix(record, 0.5)
    assert even_mix["match_gain_pp_per_match"]["value"] == pytest.approx(0.5 * match_gap * PERCENT * EVERY / SEATS)
    assert even_mix["points_change_per_hand"]["value"] == pytest.approx(-0.5 * POINTS_GAP * EVERY / SEATS)
