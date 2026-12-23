"""Tests for running and reading the practice check (stage plan `bomb_timing`, pieces C1 to C3)."""

import pathlib
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

import pytest

from bomb_timing import run_bomb_practice
from bomb_timing.deal_bomb_hands import deal_bomb_hands
from bomb_timing.read_bomb_practice import (
    LONGER_IS_ENOUGH, MORE_BOMB_HANDS, NATE_DECIDES, PRACTICE_IS_NOT_IT, PRACTICE_RULE, NET_NAMES, SEED_20_120M,
    SEED_20_300M, SEED_21_120M, SEED_23_120M, practice_next_step, waste_by_net, waste_drops,
    waste_over_half,
)
from bomb_timing.read_bomb_timing import NORMAL, TEST
from bomb_timing.run_bomb_timing import play_deal
from mistake_replay.read_mistake_replay import HOME_TABLES

from stacker.agents import greedy_agent, random_agent

DEV_SEED = 22
BOMB_HANDS = 20


def flat_scorer(observation, actions):
    """Every move is worth the same, so a rule takes the first move it allows."""
    return [0.0] * len(actions)


# catches: the wrong checkpoint file loaded under a net's name.
def test_a_wrong_checkpoint_is_refused(tmp_path, monkeypatch):
    wrong_file = tmp_path / "checkpoint_037500.pt"
    wrong_file.write_bytes(b"another net")
    expected_hash = run_bomb_practice.TESTED_NETS[SEED_20_300M][1]
    monkeypatch.setitem(run_bomb_practice.TESTED_NETS, SEED_20_300M, (wrong_file, expected_hash))
    with pytest.raises(ValueError, match="sha256"):
        run_bomb_practice.load_tested_net(SEED_20_300M)


# catches: nets getting different cards, seats or luck; rivals changing with the tested net; the job's net not
# the one that plays. Two names for one player must give the same rows, with random rivals.
def test_every_net_plays_the_same_hands(monkeypatch):
    rivals = {}
    for table in HOME_TABLES:
        rivals[table] = [random_agent, greedy_agent, random_agent]

    def fake_load_worker():
        run_bomb_practice.worker_agents["rivals"] = rivals

    def fake_load_tested_net(net_name):
        if net_name == SEED_20_300M:
            return random_agent, flat_scorer
        else:
            return greedy_agent, flat_scorer

    monkeypatch.setattr(run_bomb_practice, "worker_agents", {})
    monkeypatch.setattr(run_bomb_practice, "tested_players", {})
    monkeypatch.setattr(run_bomb_practice, "load_worker", fake_load_worker)
    monkeypatch.setattr(run_bomb_practice, "load_tested_net", fake_load_tested_net)
    run_bomb_practice.load_practice_worker()

    nets = [SEED_20_120M, SEED_21_120M, SEED_20_300M]
    jobs = run_bomb_practice.list_net_jobs(deal_bomb_hands(BOMB_HANDS, DEV_SEED), DEV_SEED, nets)
    assert len(jobs) == BOMB_HANDS * len(HOME_TABLES) * len(nets)
    rows = {}
    other_net_differs = False
    for job in jobs:
        row = run_bomb_practice.net_job(job)
        assert row.pop("net") == job["net"]
        rows[job["deal"], job["table"], job["net"]] = row
        if job["net"] == SEED_20_300M:
            greedy_row = rows[job["deal"], job["table"], SEED_20_120M]
            assert greedy_row == rows[job["deal"], job["table"], SEED_21_120M]
            assert greedy_row == play_deal(job, greedy_agent, flat_scorer, rivals)
            assert row == play_deal(job, random_agent, flat_scorer, rivals)
            if row["scores"] != greedy_row["scores"]:
                other_net_differs = True
    # If the two players always scored the same, the checks above could not tell them apart.
    assert other_net_differs


# catches: the check before the run letting a changed score through.
def test_a_changed_score_fails_the_replay():
    known_row = {"hand_set": TEST, "deal": 3, "table": HOME_TABLES[0], "seat": 3, "choices": [],
                 "scores": {NORMAL: 2, PRACTICE_RULE: -1}}
    run_bomb_practice.check_against_known([dict(known_row)], [known_row])
    for rule in (NORMAL, PRACTICE_RULE):
        changed_row = dict(known_row, scores=dict(known_row["scores"]))
        changed_row["scores"][rule] += 1
        with pytest.raises(ValueError, match="deal 3"):
            run_bomb_practice.check_against_known([changed_row], [known_row])


# catches: a flipped sign, hands paired by their place in the file instead of by deal, and nets mixed up. The
# 300M net wastes exactly 1 point less than the 120M net on every deal, while the waste itself varies by deal.
def test_the_drop_is_paired_by_deal():
    waste_at_120m = {4: 3, 7: -2, 9: 6}
    rows = []
    for net_name in NET_NAMES:
        deals = [4, 7, 9]
        waste_change = 0
        if net_name == SEED_20_300M:
            # The rows of one net come in another order.
            deals = [9, 4, 7]
            waste_change = -1
        elif net_name != SEED_20_120M:
            waste_change = 50
        for deal in deals:
            for table in HOME_TABLES:
                rows.append({"net": net_name, "hand_set": TEST, "deal": deal, "table": table, "choices": [],
                             "scores": {NORMAL: 10, PRACTICE_RULE: 10 + waste_at_120m[deal] + waste_change}})
    waste = waste_by_net(rows)
    assert waste[SEED_20_120M] == waste_at_120m
    assert waste_drops(waste) == [1, 1, 1]
    assert sorted(waste_over_half(waste)) == [-2, 0.5, 2]

    # catches: nets compared on different deals.
    with pytest.raises(ValueError, match="same deals"):
        waste_by_net(rows[:-len(HOME_TABLES)])


# catches: swapped or overlapping outcomes. One case per branch, and one per condition of the second.
@pytest.mark.parametrize("longer_waste, seed_21_waste, drop, over_half, expected", [
    ((0.010, -0.005, 0.025), 0.06, (0.06, 0.04, 0.08), (-0.025, -0.040, -0.010), LONGER_IS_ENOUGH),
    ((0.040, 0.026, 0.054), 0.06, (0.03, 0.01, 0.05), (0.005, -0.010, 0.020), MORE_BOMB_HANDS),
    # The 300M net is under its own 120M self but not under seed 21.
    ((0.040, 0.026, 0.054), 0.03, (0.03, 0.01, 0.05), (0.005, -0.010, 0.020), NATE_DECIDES),
    # The 300M net's waste is not clearly above 0.
    ((0.025, -0.001, 0.050), 0.06, (0.045, 0.02, 0.07), (-0.010, -0.030, 0.010), NATE_DECIDES),
    ((0.065, 0.051, 0.079), 0.06, (0.005, -0.015, 0.025), (0.030, 0.015, 0.045), PRACTICE_IS_NOT_IT),
    # No clear drop, but the 300M net might have lost half of the waste.
    ((0.050, 0.036, 0.064), 0.06, (0.018, -0.002, 0.038), (0.015, -0.001, 0.031), NATE_DECIDES),
    # A clear drop that still keeps over half, with seed 21 lower: not the third outcome.
    ((0.060, 0.046, 0.074), 0.05, (0.030, 0.010, 0.050), (0.015, 0.001, 0.029), NATE_DECIDES),
])
def test_practice_next_step(longer_waste, seed_21_waste, drop, over_half, expected):
    waste_intervals = {
        SEED_20_120M: (0.07, 0.055, 0.085),
        SEED_21_120M: (seed_21_waste, seed_21_waste - 0.014, seed_21_waste + 0.014),
        SEED_23_120M: (0.069, 0.055, 0.083),
        SEED_20_300M: longer_waste,
    }
    assert practice_next_step(waste_intervals, drop, over_half) == expected
