"""Tests for stacker.decision_table: one flat row per decision."""

import functools
import json
import random
import sys
from pathlib import Path

import pytest
from test_net import seeded_net

from stacker.agents import greedy_agent, random_agent
from stacker.cards import Card, deal_from_order
from stacker.decision_table import (
    move_playout_values,
    net_ranks,
    PASS_KIND,
    card_from_web,
    decision_row,
    net_q_values,
    play_deal_recording_decisions,
    seed_agreement_rows,
    site_hand_rows,
)
from stacker.dmc import checkpoint_agent
from stacker.encode import HISTORY_WINDOW
from stacker.game import PASS, HandState, apply_action, legal_actions, new_hand, observe, play_out
from stacker.heuristic import heuristic_agent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_decision_table  # noqa: E402
import build_seed_agreement  # noqa: E402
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


# catches: the replay drifting from stage 1's game (wrong deal, rng or chooser), or the scorers
# shown a different position than the chooser decided on (one net in every role must agree with
# itself on every choice).
def test_seed_agreement_script_replays_the_stage_one_game(tmp_path, monkeypatch):
    net = seeded_net()
    monkeypatch.setattr(build_seed_agreement, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(build_seed_agreement, "load_net", lambda run_name: (net, SHORT_HISTORY_WINDOW))
    table_path = build_seed_agreement.main(["--deals", "2"])

    written_rows = []
    for line in table_path.read_text().splitlines():
        written_rows.append(json.loads(line))

    agent = functools.partial(checkpoint_agent, net, SHORT_HISTORY_WINDOW)
    expected_moves = []
    deck_orders = select_deals(FOUR_PLAYERS, 2, DEV_DEAL_SEED, confirm=False)
    for deal_index in range(len(deck_orders)):
        rows, _seat_points = play_deal_recording_decisions(
            deck_orders[deal_index], deal_index, FOUR_PLAYERS, agent, None, DEV_DEAL_SEED
        )
        for row in rows:
            expected_moves.append((row["deal"], row["turn_index"], row["action"]))

    written_moves = []
    for row in written_rows:
        written_moves.append((row["deal"], row["turn_index"], row["action"]))
    assert written_moves == expected_moves

    agreeing, choices = build_seed_agreement.self_agreement(written_rows)
    assert choices > 0
    assert agreeing == choices


# Site-format helpers. The web card integer is rank * 8 + suit * 2 + deck (web/engine/cards.js),
# written out here from that formula so the test does not reuse the code under test.
WEB_RANK_STRIDE = 8
WEB_SUIT_STRIDE = 2
# People ids for the synthetic hands: seats 0 and 2 human, 1 and 3 bots.
SYNTHETIC_PEOPLE = [0, None, 7, None]
DEAL_INDEX = 0


def first_move_agent(observation, actions, rng):
    """Always plays the first legal action."""
    return actions[0]


def forward_scorer(observation, actions):
    """Ranks the first action best: Q falls with the action's index."""
    q_values = []
    for action_index in range(len(actions)):
        q_values.append(-float(action_index))
    return q_values


def backward_scorer(observation, actions):
    """Ranks the last action best: Q rises with the action's index."""
    q_values = []
    for action_index in range(len(actions)):
        q_values.append(float(action_index))
    return q_values


# catches: a scorer's verdict attached to the wrong row or the wrong move index (an off-by-one
# between the verdict list and the rows, or one scorer's result written under another's name).
def test_seed_agreement_rows_attach_each_scorers_verdict_to_its_row():
    deck_orders = select_deals(FOUR_PLAYERS, 1, DEV_DEAL_SEED, confirm=False)
    scorers = {"forward": forward_scorer, "backward": backward_scorer}
    rows = seed_agreement_rows(deck_orders[0], 0, FOUR_PLAYERS, first_move_agent, scorers, RUN_SEED)
    assert len(rows) > 0
    for row in rows:
        assert row["top_forward"] == 0
        assert row["top_backward"] == row["legal_moves"] - 1
        assert row["top_action_forward"] == row["action"]
        if row["forced"]:
            assert row["margin_forward"] is None
        else:
            assert row["margin_forward"] == 1.0


def web_card(card):
    """A Card as the web engine's integer."""
    return card.rank * WEB_RANK_STRIDE + card.suit * WEB_SUIT_STRIDE + card.deck


def synthetic_site_hand(deck_order, agents_by_seat, people):
    """
    Plays one dev deal in Python and writes it as one line of the site export would look.
    agents_by_seat: one agent per seat. Returns (site_hand, trace, points).
    """
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, 1, dealt.leader_seat, dealt.opening_card, dealt.aside)
    trace, seat_points = play_out(state, agents_by_seat, random.Random(f"{RUN_SEED}:{DEAL_INDEX}:0"))

    web_hands = []
    for hand in dealt.hands:
        web_hand = []
        for card in hand:
            web_hand.append(web_card(card))
        web_hands.append(web_hand)
    history = []
    for seat, action in trace:
        if action == PASS:
            history.append({"seat": seat, "action": PASS})
        else:
            web_cards = []
            for card in action.cards:
                web_cards.append(web_card(card))
            history.append({"seat": seat, "action": web_cards})
    record = {
        "numPlayers": FOUR_PLAYERS,
        "numDecks": 1,
        "hands": web_hands,
        "aside": [],
        "start": {"turn": dealt.leader_seat, "table": None, "tableSeat": None,
                  "passed": [False, False, False, False], "finishOrder": [],
                  "openingCard": web_card(dealt.opening_card)},
        "history": history,
    }
    site_hand = {"match": 3, "hand": 5, "people": people, "record": record, "points": list(seat_points)}
    return site_hand, trace, seat_points


def automatic_agent(observation, actions, rng):
    """The server's automatic move: pass when legal, else the first legal play."""
    if PASS in actions:
        return PASS
    return actions[0]


def test_card_from_web_known_answers():
    # catches: suit and deck bits swapped, or the rank shifted
    assert card_from_web(1) == Card(0, 0, 1)  # 3♠, 1 deck
    assert card_from_web(103) == Card(12, 3, 1)  # 2♥
    assert card_from_web(0) == Card(0, 0, 0)  # 3♠ bad copy


def test_site_rows_equal_python_rows_for_human_seats():
    # catches: rows for bot seats, a person put on the wrong seat, history replayed one step off
    deck_orders = select_deals(FOUR_PLAYERS, 1, DEV_DEAL_SEED, confirm=False)
    random_seats = [random_agent, random_agent, random_agent, random_agent]
    site_hand, _trace, seat_points = synthetic_site_hand(deck_orders[0], random_seats, SYNTHETIC_PEOPLE)
    site_rows = site_hand_rows(site_hand, DEAL_INDEX)

    python_rows, _points = play_deal_recording_decisions(
        deck_orders[0], DEAL_INDEX, FOUR_PLAYERS, random_agent, None, RUN_SEED
    )
    expected_rows = []
    for row in python_rows:
        if SYNTHETIC_PEOPLE[row["seat"]] is not None:
            expected_rows.append(row)

    assert len(site_rows) == len(expected_rows)
    for row_number in range(len(site_rows)):
        site_row = dict(site_rows[row_number])
        assert site_row.pop("person") == SYNTHETIC_PEOPLE[site_row["seat"]]
        assert site_row.pop("match") == 3
        assert site_row.pop("hand") == 5
        assert site_row == expected_rows[row_number]


def test_away_seat_dropped_and_wrong_points_refused():
    # catches: an inverted away rule, or a points mismatch accepted
    deck_orders = select_deals(FOUR_PLAYERS, 1, DEV_DEAL_SEED, confirm=False)
    # Seat 0 always takes the automatic move (away); seat 2 plays randomly (present).
    agents = [automatic_agent, random_agent, random_agent, random_agent]
    site_hand, trace, _points = synthetic_site_hand(deck_orders[0], agents, SYNTHETIC_PEOPLE)
    site_rows = site_hand_rows(site_hand, DEAL_INDEX)

    seats_with_rows = set()
    for row in site_rows:
        seats_with_rows.add(row["seat"])
    assert seats_with_rows == {2}

    site_hand["points"][0] += 1
    with pytest.raises(ValueError):
        site_hand_rows(site_hand, DEAL_INDEX)


def test_build_script_writes_the_site_rows(tmp_path, monkeypatch):
    # catches: the line index not passed as deal, a skipped (mid-game) hand crashing the writer or
    # writing a null, or a hand lost
    deck_orders = select_deals(FOUR_PLAYERS, 2, DEV_DEAL_SEED, confirm=False)
    random_seats = [random_agent, random_agent, random_agent, random_agent]
    site_hands = []
    for deck_order in deck_orders:
        site_hand, _trace, _points = synthetic_site_hand(deck_order, random_seats, SYNTHETIC_PEOPLE)
        site_hands.append(site_hand)
    # A set-up position (a play already on the table) sits between the two deals and gives no rows.
    setup_hand = json.loads(json.dumps(site_hands[0]))
    setup_hand["record"]["start"]["table"] = [1]
    site_hands.insert(1, setup_hand)

    export_path = tmp_path / "export.jsonl"
    with open(export_path, "w") as export_file:
        for site_hand in site_hands:
            export_file.write(json.dumps(site_hand) + "\n")
    monkeypatch.setattr(build_decision_table, "SITE_EXPORT", export_path)
    monkeypatch.setattr(build_decision_table, "OUTPUT_DIR", tmp_path)
    table_path = build_decision_table.main(["--agent", "site"])

    written_rows = []
    for line in table_path.read_text().splitlines():
        written_rows.append(json.loads(line))
    expected_rows = []
    for line_index in (0, 2):
        for row in site_hand_rows(site_hands[line_index], line_index):
            expected_rows.append(row)
    assert written_rows == expected_rows

    summary = json.loads(table_path.with_suffix(".json").read_text())
    assert summary["hands"] == 2
    assert summary["hands_skipped"] == 1


def index_scorer(observation, actions):
    """A stand-in q_scorer: Q is the move's index, so a test needs no net."""
    q_values = []
    for action_index in range(len(actions)):
        q_values.append(float(action_index))
    return q_values


# catches: a branch that changes the real state, history or rng (or starts from the wrong one), so
# the chosen move's playout is not the game that was played. The random agent draws every move from
# the rng, so any leak between branches plays a different game. Also: per-move text out of line with
# the moves (the chosen index would name another move).
def test_chosen_move_playout_equals_the_game():
    deck_orders = select_deals(FOUR_PLAYERS, 3, DEV_DEAL_SEED, confirm=False)
    seat_agents = [random_agent] * FOUR_PLAYERS
    for deal_index in range(len(deck_orders)):
        rows, seat_points = move_playout_values(deck_orders[deal_index], deal_index, FOUR_PLAYERS,
                                                seat_agents, range(FOUR_PLAYERS), index_scorer, RUN_SEED)
        _trace, expected_points = play_with_evaluate_rng(deck_orders[deal_index], deal_index, random_agent)
        assert tuple(seat_points) == tuple(expected_points)
        assert len(rows) > 0
        for row in rows:
            assert row["playout_values"][row["chosen_index"]] == row["final_points"]
            assert row["move_texts"][row["chosen_index"]] == row["action"]


def last_move_agent(_observation, actions, _rng):
    """Plays the move index_scorer ranks first, so the tested seat's agent and scorer agree."""
    return actions[-1]


# catches: top_moves playing out the wrong moves (the first 3 listed, the worst 3) or putting a value
# on the wrong move; and the wrong agent in a seat during the playouts, which needs a different
# agent in every seat to show (with one agent everywhere, any mix-up plays the same game).
def test_top_moves_plays_out_only_the_best_ranked_moves():
    top_moves = 3
    tested_seat = 1
    seat_agents = [random_agent, last_move_agent, greedy_agent, heuristic_agent]
    skipped_moves = 0
    deck_orders = select_deals(FOUR_PLAYERS, 5, DEV_DEAL_SEED, confirm=False)
    for deal_index in range(len(deck_orders)):
        full_rows, full_points = move_playout_values(deck_orders[deal_index], deal_index, FOUR_PLAYERS,
                                                     seat_agents, [tested_seat], index_scorer, RUN_SEED)
        top_rows, top_points = move_playout_values(deck_orders[deal_index], deal_index, FOUR_PLAYERS,
                                                   seat_agents, [tested_seat], index_scorer, RUN_SEED,
                                                   top_moves=top_moves)
        assert top_points == full_points
        assert len(top_rows) == len(full_rows)
        for full_row, top_row in zip(full_rows, top_rows):
            # index_scorer's Q is the move's index, so the best 3 moves are the last 3 listed.
            first_top_index = max(0, len(full_row["playout_values"]) - top_moves)
            expected_values = [None] * first_top_index + full_row["playout_values"][first_top_index:]
            assert top_row["playout_values"] == expected_values
            assert top_row["playout_values"][top_row["chosen_index"]] == top_row["final_points"]
            skipped_moves += first_top_index
    # With no choice of 4 or more moves, nothing would be skipped and the test would check nothing.
    assert skipped_moves > 0


# catches: ranks counted from the wrong end (rank 1 = lowest Q), or ties split.
def test_net_ranks_top_q_is_rank_one():
    assert net_ranks([0.2, 0.9, 0.5, 0.9]) == [4, 1, 3, 1]


# catches: chosen_rank counted for the wrong move (off by one in actions) or from the wrong end, or
# the site replay scoring a position other than the one the seat faced.
def test_site_rows_rank_the_nets_own_moves_first():
    deck_orders = select_deals(FOUR_PLAYERS, 1, DEV_DEAL_SEED, confirm=False)
    net = seeded_net()
    net_agent = functools.partial(checkpoint_agent, net, SHORT_HISTORY_WINDOW)
    net_seats = [net_agent, net_agent, net_agent, net_agent]
    site_hand, _trace, _points = synthetic_site_hand(deck_orders[0], net_seats, [0, 1, 2, 3])
    q_scorer = functools.partial(net_q_values, net, SHORT_HISTORY_WINDOW)

    rows = site_hand_rows(site_hand, DEAL_INDEX, q_scorer)
    choice_rows = []
    for row in rows:
        if not row["forced"]:
            choice_rows.append(row)
    assert len(choice_rows) > 0
    for row in choice_rows:
        assert row["chosen_rank"] == 1
