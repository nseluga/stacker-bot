"""Tests for scripts/mistake_replay/remaining_mistakes.py (stage plan `specialist_arms`, step 1)."""

import pathlib
import sys

import pytest

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_agents import select_deals
from mistake_replay.read_mistake_replay import HELD_OUT_NETS, HELD_OUT_NOISY
from mistake_replay.remaining_mistakes import close_cutoff, net_summary, pick_at_saved_choice, priced_choice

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


CHAINS = 4
DEALS_PER_CHAIN = 4


def saved_choice(deal, unseen_cards):
    """A saved line whose 3 moves score 0, 1 and 0.5 on every re-deal; v0.1 played the first."""
    chains = []
    for chain in range(CHAINS):
        chains.extend([chain] * DEALS_PER_CHAIN)
    values = [[0.0, 1.0, 0.5]] * len(chains)
    return {
        "home_table": HOME_TABLE, "deal": deal, "seat": 0, "turn_index": 5, "unseen_cards": unseen_cards,
        "flagged": True, "weight": 1.0, "moves": ["pass", "3♦", "4♦"], "top_index": 0,
        "real_values": [0.0, 1.0, 0.5], "chains": chains,
        "values": {HOME_TABLE: values, HELD_OUT_NETS: values, HELD_OUT_NOISY: values},
    }


# catches: pricing v0.1's move instead of the asked net's, charging a net that already plays the best move,
# and unpriced choices slipping into the total or missing from the "could still be wrong" total.
def test_remaining_gain_is_measured_from_the_asked_nets_own_move():
    choices = []
    # One deal each: v0.1's move (1 left), the best move (0 left), the middle one (0.5 left), no price.
    for deal, saved_index in ((0, 0), (1, 1), (2, 2), (3, None)):
        choices.append(priced_choice(saved_choice(deal, 10), {"saved_index": saved_index, "q_gap": 0.1}, CHAINS))
    summary = net_summary(choices, 4)
    # Two home tables, one of them empty here, so each gain counts half; then the mean of 4 deals.
    assert summary["remaining"]["mean"] == pytest.approx((1.0 + 0.0 + 0.5) / 2 / 4)
    assert summary["remaining_if_unpriced_unfixed"]["mean"] == pytest.approx((1.0 + 0.0 + 0.5 + 1.0) / 2 / 4)
    assert summary["priced"] == 3


# catches: taking the choices in the wrong order, and counting choices too early in the hand for ExIt.
def test_close_cutoff_covers_two_thirds_of_the_late_gain():
    choices = []
    # Three late choices with a gain of 1 each: two of the three are needed, so the 2nd smallest gap.
    # Counting the two early ones as well would need four choices, and return 0.4.
    for q_gap, unseen_cards in ((0.3, 25), (0.1, 10), (0.2, 10), (0.4, 26), (0.5, 26)):
        choices.append(priced_choice(saved_choice(0, unseen_cards), {"saved_index": 0, "q_gap": q_gap}, CHAINS))
    assert close_cutoff(choices) == 0.2
