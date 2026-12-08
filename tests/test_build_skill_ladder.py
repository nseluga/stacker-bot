"""Tests for scripts/build_skill_ladder.py (stage plan `specialist_analysis`, headroom H1)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_skill_ladder import FOUR_PLAYERS, ladder_edges
from evaluate_agents import select_deals

from stacker.agents import greedy_agent, random_agent
from stacker.heuristic import heuristic_agent

# A few dev deals keep the test fast; seed 22 is the stage's dev seed.
TEST_DEALS = 20
DEV_DEAL_SEED = 22


# catches: the field's share wrong (an agent against copies of itself must score exactly 0 on
# every deal). Greedy stands in for the dev net: both use no randomness (the heuristic breaks ties
# at random, so its 4 rotations are different games and need not sum to 0).
def test_agent_against_itself_is_zero():
    deck_orders = select_deals(FOUR_PLAYERS, TEST_DEALS, DEV_DEAL_SEED, confirm=False)
    rows = ladder_edges({"greedy": greedy_agent}, deck_orders, greedy_agent, DEV_DEAL_SEED,
                        random.Random(0))
    assert rows[0]["edge"] == 0.0
    assert (rows[0]["low"], rows[0]["high"]) == (0.0, 0.0)


# catches: the direction flipped (the field seated as the test agent): random alone against 3
# heuristics must come out below 0.
def test_weak_agent_in_the_test_seat_is_negative():
    deck_orders = select_deals(FOUR_PLAYERS, TEST_DEALS, DEV_DEAL_SEED, confirm=False)
    rows = ladder_edges({"random": random_agent}, deck_orders, heuristic_agent, DEV_DEAL_SEED,
                        random.Random(0))
    assert rows[0]["high"] < 0
