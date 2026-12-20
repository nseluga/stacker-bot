"""Tests for scripts/oracle_arms/run_cheating_search.py (stage plan `specialist_levers`, stage 2c, piece 8)."""

import pytest

from oracle_arms import run_cheating_search
from oracle_arms.run_cheating_search import INCONCLUSIVE, LARGE, SMALL, cheating_summary, main

TOLERANCE = 1e-12


def records(gaps, searched_turns, overrides):
    """Deal records from three parallel lists."""
    built = []
    for index in range(len(gaps)):
        built.append({"gap": gaps[index], "searched_turns": searched_turns[index], "overrides": overrides[index]})
    return built


# catches: a flipped gap sign or reading, per-deal averaging of the override rate (would give
# (1/1 + 0/9) / 2 = 0.5, not 1/10), and the reading thresholds swapped.
def test_cheating_summary_known_answer():
    summary = cheating_summary(records([0.1, 0.1, 0.1], [1, 9, 0], [1, 0, 0]))
    assert summary["gap"] == pytest.approx(0.1, abs=TOLERANCE)
    assert summary["gap_low"] == pytest.approx(0.1, abs=TOLERANCE)
    assert summary["override_rate"] == pytest.approx(0.1, abs=TOLERANCE)
    assert summary["reading"] == LARGE

    assert cheating_summary(records([0.0, 0.0], [1, 1], [0, 0]))["reading"] == SMALL
    assert cheating_summary(records([0.0, 0.1], [1, 1], [0, 0]))["reading"] == INCONCLUSIVE


# A dev seed: select_deals must refuse it on sealed deals.
DEV_SEED_ON_CONFIRM = "41"
TEST_SEED = "0"


# catches: a confirm run on dev deals (a dev seed with --confirm), or one started from uncommitted
# code, whose recorded commit would not reproduce it. Both stop before any deal is played.
def test_confirm_refuses_dev_seeds_and_uncommitted_code(monkeypatch):
    confirm_args = ["--confirm", "--sampler", "mcmc", "--search-cutoff", "15", "--deals", "1"]

    monkeypatch.setattr(run_cheating_search, "git_state", lambda repo_root: ("commit", False))
    with pytest.raises(ValueError):
        main(confirm_args + ["--seed", DEV_SEED_ON_CONFIRM])

    monkeypatch.setattr(run_cheating_search, "git_state", lambda repo_root: ("commit", True))
    with pytest.raises(SystemExit):
        main(confirm_args + ["--seed", TEST_SEED])
