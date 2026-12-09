"""Tests for scripts/error_tests/seed_checks.py (stage plan `specialist_analysis`, stage 4, review Q2)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.seed_checks import ranked_pair, seed_scoring_agent


# catches: second rank taken as the lowest Q, or a later top move not pushing the old top to second.
# Q 0.2, 0.9, 0.5, 0.7: first is index 1, second index 3 (0.2 was second only until 0.9 came).
def test_ranked_pair_first_and_second():
    assert ranked_pair({"q_values": [0.2, 0.9, 0.5, 0.7]}) == (1, 3)


# catches: the seed's verdict changing the move played, or forced turns logged (they get no replay
# row, so the verdicts would fall out of step with the rows).
def test_seed_agent_plays_net_move_and_logs_only_choices():
    def net_agent(observation, actions, rng):
        return actions[0]

    def seed_scorer(observation, actions):
        scores = []
        for index in range(len(actions)):
            scores.append(float(index))
        return scores

    seed_tops = []
    agent = seed_scoring_agent(net_agent, {"seed0": seed_scorer}, seed_tops)
    assert agent(None, ["only"], None) == "only"
    assert seed_tops == []
    assert agent(None, ["pass", "pass"], None) == "pass"
    assert len(seed_tops) == 1
