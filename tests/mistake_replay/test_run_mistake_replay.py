"""Tests for scripts/mistake_replay/run_mistake_replay.py (stage plan `mistake_replay`, "Check A")."""

import pathlib
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_agents import select_deals
from mistake_replay.read_mistake_replay import (
    HELD_OUT_NETS,
    HELD_OUT_NOISY,
    HOME_SELF,
    HOME_STYLES,
    KNOWN_RIVALS,
    SIX_RIVALS,
)
from mistake_replay.run_mistake_replay import replay_game
from mistake_replay.warm_up import BEST_START_AIMED

from stacker.agents import greedy_agent

FOUR_PLAYERS = 4
DEV_SEED = 22
# Enough for nine misses among the choices kept.
DEALS = 15


def last_move_agent(observation, actions, rng):
    """Plays the last action listed: PASS whenever it may."""
    return actions[-1]


def first_move_scores(observation, actions):
    """Scores the first listed move highest, as greedy_agent would play it."""
    scores = []
    for index in range(len(actions)):
        scores.append(-float(index))
    return scores


def play(rivals, flagged_only):
    """Every record of DEALS small games at the styles table, with scripted bots in place of the nets."""
    scripted_rivals = {
        HOME_SELF: [greedy_agent] * 3,
        HOME_STYLES: [greedy_agent, last_move_agent, greedy_agent],
        HELD_OUT_NETS: [greedy_agent] * 3,
        HELD_OUT_NOISY: [last_move_agent] * 3,
    }
    deck_orders = select_deals(FOUR_PLAYERS, DEALS, DEV_SEED, confirm=False)
    records = []
    for deal_index in range(DEALS):
        job = {
            "deck_order": deck_orders[deal_index], "deal": deal_index, "seed": DEV_SEED, "home_table": HOME_STYLES,
            "keep_rate": 0.5, "chains": 2, "deals_per_chain": 2, "warm_up_swaps": 20, "spacing_swaps": 5,
            "warm_up": BEST_START_AIMED, "stop_early": False, "rivals": rivals, "flagged_only": flagged_only,
        }
        records.extend(replay_game(job, greedy_agent, first_move_scores, scripted_rivals))
    return records


# catches: --flagged-only changing which misses are kept or how they are re-dealt, so that they no longer pair
# with step 1; --rivals six ignored, or changing the choices or the real-deal scores.
def test_new_options_keep_the_same_choices():
    full_run = play(KNOWN_RIVALS, flagged_only=False)
    flagged_records = []
    for record in full_run:
        if record["flagged"]:
            flagged_records.append(record)
    assert 0 < len(flagged_records) < len(full_run)
    assert play(KNOWN_RIVALS, flagged_only=True) == flagged_records

    six_run = play(SIX_RIVALS, flagged_only=True)
    assert len(six_run) == len(flagged_records)
    different_redeals = 0
    for six, known in zip(six_run, flagged_records, strict=True):
        for name in ("deal", "turn_index", "weight", "moves", "top_index", "real_values"):
            assert six[name] == known[name]
        if six["values"] != known["values"]:
            different_redeals += 1
    assert different_redeals > 0
