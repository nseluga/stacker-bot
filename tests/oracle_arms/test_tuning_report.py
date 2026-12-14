"""Tests for scripts/oracle_arms/tuning_report.py (decision log 2026-12-14, sampler tuning)."""

import numpy as np

from oracle_arms.run_cheating_search import BOOTSTRAP_SEED
from oracle_arms.tuning_report import paired_step_difference, rows_at_or_below
from stacker.oracle import NOT_UNSEEN
from stacker.style_profiles import draw_deals

PLANTED_SEED = 0
CARDS = 30
DEALS = 12
DECISIONS_PER_DEAL = 5
UNSEEN_PER_ROW = 20
NUM_PLAYERS = 4
CUTOFF = 25


def planted_run(unseen_counts, rng):
    """
    A fake run_weighted_guess run: row r has unseen_counts[r] unseen cards, random owners and
    random losses. Rows are numbered (deal, decision) in order.
    Returns dict with labels, card_losses, floor_losses, deal, decision, ess.
    """
    row_count = len(unseen_counts)
    labels = np.full((row_count, CARDS), NOT_UNSEEN)
    for row in range(row_count):
        labels[row, :unseen_counts[row]] = rng.integers(0, NUM_PLAYERS, unseen_counts[row])
    deal = np.repeat(np.arange(row_count // DECISIONS_PER_DEAL + 1), DECISIONS_PER_DEAL)[:row_count]
    decision = np.tile(np.arange(DECISIONS_PER_DEAL), row_count // DECISIONS_PER_DEAL + 1)[:row_count]
    return {
        "labels": labels,
        "card_losses": rng.exponential(1.0, (row_count, CARDS)),
        "floor_losses": rng.exponential(1.0, (row_count, CARDS)),
        "deal": deal,
        "decision": decision,
        "ess": rng.integers(0, 17, row_count).astype(np.float64),
    }


def test_run_against_its_shuffled_self_changes_nothing():
    # catches: pairing the two runs by row index, not by (deal, decision).
    rng = np.random.default_rng(PLANTED_SEED)
    unseen_counts = np.full(DEALS * DECISIONS_PER_DEAL, UNSEEN_PER_ROW)
    run = planted_run(unseen_counts, rng)
    shuffle = rng.permutation(len(unseen_counts))
    shuffled = {}
    for field in run:
        shuffled[field] = run[field][shuffle]
    times_picked = draw_deals(DEALS, np.random.default_rng(BOOTSTRAP_SEED))

    change = paired_step_difference(run, shuffled, CUTOFF, times_picked)

    assert change["difference"] == 0.0
    assert change["difference_low"] == 0.0
    assert change["difference_high"] == 0.0


def test_cutoff_keeps_rows_at_or_below():
    # catches: an off-by-one or < in place of <= at the cutoff.
    rng = np.random.default_rng(PLANTED_SEED)
    run = planted_run(np.array([14, 18, 24, 15, 20, 26]), rng)

    assert rows_at_or_below(run, 15).tolist() == [True, False, False, True, False, False]
    assert rows_at_or_below(run, 20).tolist() == [True, True, False, True, True, False]
