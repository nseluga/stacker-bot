"""
Tests for scripts/evaluate_llm.py and the stage check of stage plan llm_play: the LLM agent,
wired through make_llm_agent and played in parallel, gives the same numbers as the plain harness.
Fake backends stand in for the model, so no call leaves the laptop. Seeds start at 10.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_llm import NUM_PLAYERS, TEST_SEATS, deal_differences, fallback_rate  # noqa: E402
from evaluate_agents import select_deals  # noqa: E402

from stacker.agents import greedy_agent, random_agent  # noqa: E402
from stacker.evaluate import paired_differences  # noqa: E402
from stacker.llm_agent import make_llm_agent  # noqa: E402

# A few dev deals, and more threads than one, so the pool really runs deals at once.
DEV_SEED = 10
NUM_DEALS = 5
WORKERS = 4
TEST_SYSTEM_PROMPT = "home rules"
LOG_NAME = "replies.jsonl"


def first_move_agent(observation, actions, rng):
    """A field agent that always plays the first listed move, as the move-0 fake model does."""
    return actions[0]


def test_parallel_deals_match_the_plain_harness():
    """
    catches: threads returning deals out of order, or a deal played under the wrong deal_index
    (which names its rng), so a parallel run would not reproduce.
    """
    # The random agent draws from its rng, so a deal played under the wrong deal_index plays out
    # differently; a rule bot ignores rng and would hide that mistake.
    deck_orders = select_deals(NUM_PLAYERS, NUM_DEALS, DEV_SEED, False)
    parallel = deal_differences(deck_orders, random_agent, greedy_agent, DEV_SEED, WORKERS)
    plain = paired_differences(deck_orders, NUM_PLAYERS, random_agent, greedy_agent, TEST_SEATS, DEV_SEED)
    assert parallel == plain


def test_llm_playing_the_field_move_scores_exactly_zero(tmp_path):
    """
    catches: the LLM wiring changing which move is played (move i not mapped to actions[i], a
    forced turn mishandled). A model that always answers move 0, against a field that always
    plays the first move, is the same player in every seat, so every difference is exactly 0.0.
    """
    def move_zero_backend(system_prompt, user_prompt):
        return '{"reasoning": "x", "move": 0}'

    deck_orders = select_deals(NUM_PLAYERS, NUM_DEALS, DEV_SEED, False)
    llm_agent = make_llm_agent(move_zero_backend, TEST_SYSTEM_PROMPT, tmp_path / LOG_NAME)
    differences = deal_differences(deck_orders, llm_agent, first_move_agent, DEV_SEED, WORKERS)
    assert differences == [0.0] * NUM_DEALS
    assert fallback_rate(tmp_path / LOG_NAME) == 0.0


def test_garbage_replies_fall_back_on_every_call(tmp_path):
    """
    catches: a fallback rate that miscounts, or a fallback that is not greedy's move. Every reply
    is garbage, so every call falls back (rate 1.0) and the LLM plays exactly as greedy: zeros
    against a greedy field.
    """
    def garbage_backend(system_prompt, user_prompt):
        return "nonsense"

    deck_orders = select_deals(NUM_PLAYERS, NUM_DEALS, DEV_SEED, False)
    llm_agent = make_llm_agent(garbage_backend, TEST_SYSTEM_PROMPT, tmp_path / LOG_NAME)
    differences = deal_differences(deck_orders, llm_agent, greedy_agent, DEV_SEED, WORKERS)
    assert differences == [0.0] * NUM_DEALS
    assert fallback_rate(tmp_path / LOG_NAME) == 1.0
