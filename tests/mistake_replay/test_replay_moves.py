"""Tests for decision_table.replay_moves (stage plan `mistake_replay`, piece 4)."""

import copy
import pathlib
import random
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_agents import select_deals
from mistake_replay.redeal_position import rebuild_position

from stacker.agents import greedy_agent, random_agent
from stacker.decision_table import action_text, move_playout_values, replay_moves
from stacker.game import legal_actions

FOUR_PLAYERS = 4
DEV_SEED = 22
DEALS = 6
TESTED_SEAT = 2
RNG_SEED = 7


def last_move_agent(observation, actions, rng):
    """Plays the last action listed."""
    return actions[-1]


def history_agent(observation, actions, rng):
    """Its move depends on how many moves came before, so a lost or shortened history changes its play."""
    return actions[len(observation.history) % len(actions)]


def listed_order(observation, actions):
    """Ranks moves in the order they are listed; these tests need only some fixed ranking."""
    return list(range(len(actions)))


# catches: the wrong agent in a seat, a lost history, or another seat's points returned. A different agent
# sits in every seat, and the moves really played must lead to the points really scored (play_out's own).
def test_original_agents_finish_the_real_game():
    seat_agents = [greedy_agent, last_move_agent, history_agent, history_agent]
    choices_checked = 0
    deck_orders = select_deals(FOUR_PLAYERS, DEALS, DEV_SEED, confirm=False)
    for deal_index in range(DEALS):
        rows, seat_points = move_playout_values(
            deck_orders[deal_index], deal_index, FOUR_PLAYERS, seat_agents, [TESTED_SEAT], listed_order,
            DEV_SEED, top_moves=1)
        for row in rows:
            state, trace = rebuild_position(
                deck_orders[deal_index], deal_index, FOUR_PLAYERS, seat_agents, DEV_SEED, 0, row["turn_index"])
            played_move = legal_actions(state)[row["chosen_index"]]
            assert action_text(played_move) == row["action"]
            # These agents ignore the rng, so any rng gives the real game.
            values = replay_moves(state, trace, [played_move], seat_agents, random.Random(RNG_SEED))
            assert values == [seat_points[TESTED_SEAT]]
            choices_checked += 1
    assert choices_checked > 0


# catches: one move's playout changing the deal, the history or the random draws the next move starts from.
# Trying the moves together must give what trying each alone gives, and leave the inputs as they were.
def test_moves_do_not_affect_each_other():
    seat_agents = [random_agent, random_agent, random_agent, random_agent]
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[0]
    rows, unused_points = move_playout_values(
        deck_order, 0, FOUR_PLAYERS, seat_agents, [TESTED_SEAT], listed_order, DEV_SEED, top_moves=1)
    seen_values = set()
    for row in rows:
        state, trace = rebuild_position(
            deck_order, 0, FOUR_PLAYERS, seat_agents, DEV_SEED, 0, row["turn_index"])
        moves = legal_actions(state)
        hands_before = copy.deepcopy(state.hands)
        trace_before = list(trace)
        rng = random.Random(RNG_SEED)
        rng_before = rng.getstate()

        together = replay_moves(state, trace, moves, seat_agents, rng)

        assert state.hands == hands_before
        assert trace == trace_before
        assert rng.getstate() == rng_before
        alone = []
        for move in moves:
            alone.extend(replay_moves(state, trace, [move], seat_agents, random.Random(RNG_SEED)))
        assert together == alone
        seen_values.update(together)
    # If every playout scored the same, the comparison above would show nothing.
    assert len(seen_values) > 1
