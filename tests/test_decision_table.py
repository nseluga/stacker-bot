"""Tests for stacker.decision_table: one flat row per decision."""

import functools
import json
import random
import sys
from pathlib import Path

from test_net import seeded_net

from stacker.agents import random_agent
from stacker.cards import deal_from_order
from stacker.decision_table import (
    PASS_KIND,
    decision_row,
    net_q_values,
    play_deal_recording_decisions,
)
from stacker.dmc import checkpoint_agent
from stacker.encode import HISTORY_WINDOW
from stacker.game import PASS, HandState, apply_action, legal_actions, new_hand, observe, play_out
from stacker.heuristic import heuristic_agent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_decision_table  # noqa: E402
from evaluate_agents import select_deals  # noqa: E402

FOUR_PLAYERS = 4
DEAL_SEED = 7
CARDS_PER_SEAT = 13  # 4 players, 1 deck: 52 cards, 13 each
# Not the default window, so a function that ignores its window argument fails the test.
SHORT_HISTORY_WINDOW = 3
DEV_DEAL_SEED = 22  # the stage's dev deals
RUN_SEED = 22  # names the agent rng, as evaluation's seed does


def test_row_reads_position_for_the_seat_that_acts():
    # catches: a flipped lead/follow flag, or cards left / turn index read for the wrong seat
    state = new_hand(FOUR_PLAYERS, random.Random(DEAL_SEED))
    history = []

    # First decision of the hand: the leader leads, nothing played yet, full hands.
    first_seat = state.turn
    first_observation = observe(state, history)
    first_actions = legal_actions(state)
    first_row = decision_row(0, first_observation, first_actions, 0)
    assert first_row["seat"] == first_seat
    assert first_row["leading"] is True
    assert first_row["turn_index"] == 0
    assert first_row["passed_seats"] == 0
    for seat in range(FOUR_PLAYERS):
        assert first_row[f"cards_left_{seat}"] == CARDS_PER_SEAT

    # Play the first legal action, then look at the next seat's decision.
    first_play = first_actions[0]
    history.append((first_seat, first_play))
    apply_action(state, first_play)
    second_observation = observe(state, history)
    second_row = decision_row(0, second_observation, legal_actions(state), 0)
    assert second_row["seat"] == state.turn
    assert second_row["seat"] != first_seat
    assert second_row["leading"] is False
    assert second_row["turn_index"] == 1
    assert second_row["own_cards_left"] == CARDS_PER_SEAT
    assert second_row[f"cards_left_{first_seat}"] == CARDS_PER_SEAT - len(first_play.cards)


def test_q_fields_known_answer():
    # catches: gap measured from the chosen move instead of top-1 minus top-2, a wrong sort
    # direction, or chosen and best swapped
    state = new_hand(FOUR_PLAYERS, random.Random(DEAL_SEED))
    observation = observe(state, [])
    # Only the Q arithmetic is under test, so three stand-in actions do (the opening decision
    # can have fewer than three legal moves).
    actions = [PASS, PASS, PASS]
    row = decision_row(0, observation, actions, 2, q_values=[0.1, 0.5, 0.3])
    assert row["chosen_q"] == 0.3
    assert row["best_q"] == 0.5
    assert abs(row["q_gap"] - 0.2) < 1e-12
    assert row["q_values"] == [0.1, 0.5, 0.3]


def test_pass_row_has_pass_kind_and_no_pattern():
    # catches: code that reads .pattern on the PASS string
    state = new_hand(FOUR_PLAYERS, random.Random(DEAL_SEED))
    history = []
    first_play = legal_actions(state)[0]
    history.append((state.turn, first_play))
    apply_action(state, first_play)
    actions = legal_actions(state)
    assert PASS in actions

    row = decision_row(0, observe(state, history), actions, actions.index(PASS))
    assert row["action"] == PASS
    assert row["kind"] == PASS_KIND
    assert row["group_size"] is None
    assert row["num_cards"] == 0


def test_net_q_values_argmax_is_checkpoint_agents_pick():
    # catches: Q listed in a different order than actions, a wrong history window, or an
    # encoding that differs from the one checkpoint_agent plays by
    net = seeded_net()
    state = new_hand(FOUR_PLAYERS, random.Random(DEAL_SEED))
    history = []
    agent_rng = random.Random(DEAL_SEED)
    decisions_with_a_choice = 0
    while state.turn is not None:
        observation = observe(state, history)
        actions = legal_actions(state)
        q_values = net_q_values(net, SHORT_HISTORY_WINDOW, observation, actions)
        assert len(q_values) == len(actions)

        action = checkpoint_agent(net, SHORT_HISTORY_WINDOW, observation, actions, agent_rng)
        if len(actions) > 1:
            decisions_with_a_choice += 1
            best_index = 0
            for index in range(len(q_values)):
                if q_values[index] > q_values[best_index]:
                    best_index = index
            assert actions[best_index] == action

        history.append((state.turn, action))
        apply_action(state, action)
    assert decisions_with_a_choice > 0


def play_with_evaluate_rng(deck_order, deal_index, agent):
    """The same deal and rng rotation_scores uses at rotation 0, agent in every seat."""
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, 1, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agents = []
    for _seat in range(FOUR_PLAYERS):
        agents.append(agent)
    return play_out(state, agents, random.Random(f"{RUN_SEED}:{deal_index}:0"))


def test_rows_match_play_out_with_evaluations_rng():
    # catches: an rng stream that differs from evaluation's, points written to the wrong seat,
    # or a dropped or doubled decision. The random agent's every move comes from the rng, so any
    # other stream plays a different game (the heuristic barely draws, so it would not show this).
    deck_orders = select_deals(FOUR_PLAYERS, 3, DEV_DEAL_SEED, confirm=False)
    for deal_index in range(len(deck_orders)):
        rows, seat_points = play_deal_recording_decisions(
            deck_orders[deal_index], deal_index, FOUR_PLAYERS, random_agent, None, RUN_SEED
        )
        trace, expected_points = play_with_evaluate_rng(deck_orders[deal_index], deal_index, random_agent)
        assert tuple(seat_points) == tuple(expected_points)
        assert len(rows) == len(trace)
        for row_number in range(len(rows)):
            row = rows[row_number]
            assert row["seat"] == trace[row_number][0]
            assert row["final_points"] == expected_points[row["seat"]]
            assert row["q_values"] is None


def test_net_rows_record_the_move_the_net_plays():
    # catches: Q recorded for a different decision than the one chosen, or the wrapper changing
    # what the net plays
    net = seeded_net()
    agent = functools.partial(checkpoint_agent, net, HISTORY_WINDOW)
    q_scorer = functools.partial(net_q_values, net, HISTORY_WINDOW)
    deck_orders = select_deals(FOUR_PLAYERS, 2, DEV_DEAL_SEED, confirm=False)
    for deal_index in range(len(deck_orders)):
        rows, seat_points = play_deal_recording_decisions(
            deck_orders[deal_index], deal_index, FOUR_PLAYERS, agent, q_scorer, RUN_SEED
        )
        trace, expected_points = play_with_evaluate_rng(deck_orders[deal_index], deal_index, agent)
        assert tuple(seat_points) == tuple(expected_points)
        for row_number in range(len(rows)):
            row = rows[row_number]
            # Forced turns are scored too, so every row has one Q per legal move.
            assert len(row["q_values"]) == row["legal_moves"]
            if not row["forced"]:
                assert row["chosen_q"] == row["best_q"]
            assert row["seat"] == trace[row_number][0]


def test_build_script_writes_the_rows_play_deal_returns(tmp_path, monkeypatch):
    # catches: shifted or miscounted deals, a deal index not matching its deck order, a lost row,
    # or a field changed by writing it out (None as "None", a Q list as a string)
    monkeypatch.setattr(build_decision_table, "OUTPUT_DIR", tmp_path)
    table_path = build_decision_table.main(["--agent", "heuristic", "--deals", "2"])

    written_rows = []
    for line in table_path.read_text().splitlines():
        written_rows.append(json.loads(line))

    expected_rows = []
    deck_orders = select_deals(FOUR_PLAYERS, 2, DEV_DEAL_SEED, confirm=False)
    for deal_index in range(len(deck_orders)):
        rows, _seat_points = play_deal_recording_decisions(
            deck_orders[deal_index], deal_index, FOUR_PLAYERS, heuristic_agent, None, DEV_DEAL_SEED
        )
        for row in rows:
            expected_rows.append(row)
    assert written_rows == expected_rows

    summary = json.loads(table_path.with_suffix(".json").read_text())
    assert summary["rows"] == len(expected_rows)
