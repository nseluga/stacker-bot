"""Tests for scripts/mistake_replay/remaining_mistakes.py (stage plan `specialist_arms`, step 1)."""

import pathlib
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_agents import select_deals
from mistake_replay.remaining_mistakes import pick_at_saved_choice

from stacker.agents import random_agent
from stacker.decision_table import move_playout_values

FOUR_PLAYERS = 4
DEV_SEED = 22
DEALS = 4
TESTED_SEAT = 0
HOME_TABLE = "home-self"
TOP_MOVES = 3


def last_move_agent(observation, actions, rng):
    """Plays the last action listed, which is also what later_is_better ranks first."""
    return actions[-1]


def later_is_better(observation, actions):
    """Scores each action by its place in the list, so the last one is the pick."""
    return list(range(len(actions)))


def earlier_is_better(observation, actions):
    """The opposite ranking: the first action listed is the pick."""
    scores = []
    for place in range(len(actions)):
        scores.append(-place)
    return scores


# catches: replaying another game than the saved one (the random rivals move by the rng alone, so a wrong
# seed or table name changes the game), reading the pick at the wrong place, and a pick outside the saved
# moves being given one of their prices.
def test_the_same_scorer_gets_its_own_move_back_and_an_unsaved_pick_has_no_price():
    deck_orders = select_deals(FOUR_PLAYERS, DEALS, DEV_SEED, confirm=False)
    seat_agents = [last_move_agent, random_agent, random_agent, random_agent]
    unsaved_picks = 0
    for deal_index in range(DEALS):
        rows, unused_points = move_playout_values(
            deck_orders[deal_index], deal_index, FOUR_PLAYERS, seat_agents, [TESTED_SEAT], later_is_better,
            DEV_SEED, rotation=HOME_TABLE, top_moves=TOP_MOVES)
        for row in rows:
            # The moves that were played out, as replay_game saves them.
            saved_moves = []
            for index in range(len(row["move_texts"])):
                if row["playout_values"][index] is not None:
                    saved_moves.append(row["move_texts"][index])
            record = {"deal": deal_index, "turn_index": row["turn_index"], "home_table": HOME_TABLE,
                      "moves": saved_moves}

            same = pick_at_saved_choice(record, deck_orders[deal_index], seat_agents, DEV_SEED, later_is_better)
            assert same["pick"] == row["move_texts"][row["chosen_index"]]
            assert same["saved_index"] == saved_moves.index(same["pick"])

            # With more than 3 moves the first one listed was not played out.
            other = pick_at_saved_choice(record, deck_orders[deal_index], seat_agents, DEV_SEED, earlier_is_better)
            assert other["pick"] == row["move_texts"][0]
            if len(row["move_texts"]) > TOP_MOVES:
                assert other["saved_index"] is None
                unsaved_picks += 1
    assert unsaved_picks > 0
