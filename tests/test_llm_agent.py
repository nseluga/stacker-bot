"""
Tests for the LLM agent's prompt text (stage plan llm_play, tracker step m46-s1-render).

Real hands are played with random agents, and every observation is rendered. The engine knows
exactly when a round ended (the seat to act leads, table is None) and who is out, so each
render is checked against the engine rather than against hand-written expectations.
Seeds start at 10: seeds 0-2 are kept for confirm runs.
"""

import json
import os
import random
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import stacker.llm_agent

from stacker.agents import greedy_agent, random_agent
from stacker.cards import BAD_DECK, Card
from stacker.game import PASS, Observation, new_hand, play_out
from stacker.llm_agent import (
    HOME_RULES_PROMPT,
    QWEN_MAX_TOKENS,
    REPLY_MOVE_FIELD,
    REPLY_REASONING_FIELD,
    claude_cli_complete,
    make_llm_agent,
    parse_reply,
    render_history,
    render_observation,
    vllm_complete,
)
from stacker.moves import Play
from stacker.patterns import classify

# The config the LLM plays, and how many seeded hands to sweep.
NUM_PLAYERS = 4
SWEEP_SEEDS = range(10, 40)

# Display names used only by these tests: absolute seat numbers, so a line names its seat.
TEST_SEAT_NAMES = ("S0", "S1", "S2", "S3")

# Markers that identify the two kinds of event line.
ROUND_MARKER = "won the round"
OUT_MARKER = " is out: "


def recorded_turns(seed):
    """
    Plays one random 4-player hand. Returns every (observation, actions) pair the agents were
    given, in play order.
    """
    rng = random.Random(seed)
    state = new_hand(NUM_PLAYERS, rng)
    turns = []

    def recording_agent(observation, actions, agent_rng):
        turns.append((observation, actions))
        return random_agent(observation, actions, agent_rng)

    agents = []
    for _ in range(NUM_PLAYERS):
        agents.append(recording_agent)
    play_out(state, agents, rng)
    return turns


def test_round_breaks_match_the_engine():
    """
    catches: a round break in the wrong place (off by one move, or a winner who went out and
    was given the lead). The last history line is a round break exactly when the engine has
    the seat to act leading a new round.
    """
    for seed in SWEEP_SEEDS:
        for observation, _actions in recorded_turns(seed):
            # The hand's first turn has no history to check.
            if len(observation.history) == 0:
                continue
            lines = render_history(observation, TEST_SEAT_NAMES)
            last_line_is_break = ROUND_MARKER in lines[-1]
            engine_says_leading = observation.table is None
            assert last_line_is_break == engine_says_leading, (seed, lines)

            # When a round just ended, the line names the seat the engine has to act: either the
            # winner leads itself, or the winner went out and the named seat leads instead.
            if engine_says_leading:
                leader_name = TEST_SEAT_NAMES[observation.seat]
                winner_leads = lines[-1] == "-- " + leader_name + " won the round and leads --"
                other_leads = lines[-1].endswith("; " + leader_name + " leads --")
                assert winner_leads or other_leads, (seed, lines)


def test_out_lines_match_finish_order():
    """
    catches: a missing or wrong finish line (wrong seat, place or points). Every seat in the
    engine's finish_order gets exactly one out line, in order, 1st scoring 2 points.
    """
    for seed in SWEEP_SEEDS:
        for observation, _actions in recorded_turns(seed):
            lines = render_history(observation, TEST_SEAT_NAMES)
            out_lines = []
            for line in lines:
                if OUT_MARKER in line:
                    out_lines.append(line)

            expected = []
            if len(observation.finish_order) > 0:
                first_out = TEST_SEAT_NAMES[observation.finish_order[0]]
                expected.append(first_out + " is out: 1st, 2 points")
            assert out_lines == expected, (seed, lines)


def relative_name(observation, seat):
    """The name the spec gives a seat: You for the actor, else P + places after the actor."""
    offset = (seat - observation.seat) % NUM_PLAYERS
    if offset == 0:
        return "You"
    else:
        return "P" + str(offset)


def test_card_text_keeps_ten_and_bad_copy_mark():
    """
    catches: wrong card text: 10 written as "T", or the bad-copy mark dropped, in the hand and
    in the move list.
    """
    ten_of_hearts = Card(7, 3)
    bad_three_of_spades = Card(0, 0, BAD_DECK)
    single_ten = Play((ten_of_hearts,), classify((ten_of_hearts,), 2, True))
    observation = Observation(
        seat=0,
        hand=(ten_of_hearts, bad_three_of_spades),
        num_decks=2,
        table=None,
        table_seat=None,
        passed=(False, False, False, False),
        cards_left=(2, 5, 5, 5),
        finish_order=(),
        opening_card=None,
        history=(),
    )
    text = render_observation(observation, [single_ten])
    assert "Your hand (2 cards): 3♠' 10♥" in text
    assert "  0: 10♥" in text


def test_seat_names_agree_across_sections():
    """
    catches: one section naming seats differently from another (absolute numbers, or an
    offset in the wrong direction). On real turns the table, cards-left and history lines
    all use the relative name of the seat they describe.
    """
    for seed in SWEEP_SEEDS:
        for observation, actions in recorded_turns(seed):
            text = render_observation(observation, actions)

            if observation.table is not None:
                table_name = relative_name(observation, observation.table_seat)
                assert "played by " + table_name in text, (seed, text)

            # Cards left, in turn order from the actor.
            count_texts = []
            for offset in range(NUM_PLAYERS):
                seat = (observation.seat + offset) % NUM_PLAYERS
                name = relative_name(observation, seat)
                count_texts.append(name + " " + str(observation.cards_left[seat]))
            assert "Cards left: " + ", ".join(count_texts) in text, (seed, text)

            # The first history line is always a move by the hand's first seat to act.
            if len(observation.history) > 0:
                first_seat = observation.history[0][0]
                first_line = "History, oldest first:\n  " + relative_name(observation, first_seat) + ": "
                assert first_line in text, (seed, text)


def test_move_numbers_match_actions():
    """
    catches: the numbered menu out of step with actions (sorted, PASS moved, or numbered from
    1), so the model's reply would pick a different move than it read.
    """
    for seed in SWEEP_SEEDS:
        for observation, actions in recorded_turns(seed):
            text = render_observation(observation, actions)
            menu = text.split("Legal moves:\n")[1].split("\n")
            assert len(menu) == len(actions), (seed, text)
            for index in range(len(actions)):
                action = actions[index]
                if action == PASS:
                    expected = "pass"
                else:
                    card_texts = []
                    for card in action.cards:
                        card_texts.append(str(card))
                    expected = " ".join(card_texts)
                assert menu[index] == "  " + str(index) + ": " + expected, (seed, text)


def test_history_keeps_every_pass():
    """
    catches: passes dropped from the history text. Each pass in the engine's history gets
    exactly one pass line.
    """
    for seed in SWEEP_SEEDS:
        for observation, _actions in recorded_turns(seed):
            lines = render_history(observation, TEST_SEAT_NAMES)
            pass_lines = 0
            for line in lines:
                if line.endswith(": pass"):
                    pass_lines += 1
            engine_passes = 0
            for _seat, action in observation.history:
                if action == PASS:
                    engine_passes += 1
            assert pass_lines == engine_passes, (seed, lines)


# A menu of 13 moves, numbered 0 to 12, for the parse_reply tests.
MENU_SIZE = 13


def test_parse_reply_reads_the_move_field():
    """catches: reading the wrong field or the wrong number from a valid reply."""
    reply = '{"reasoning": "keep the 2 for later", "move": 12}'
    assert parse_reply(reply, MENU_SIZE) == 12


def test_parse_reply_rejects_moves_off_the_menu():
    """
    catches: an off-by-one at the top of the menu (13 accepted when the last move is 12), or
    True accepted as the move 1.
    """
    assert parse_reply('{"reasoning": "x", "move": 13}', MENU_SIZE) is None
    assert parse_reply('{"reasoning": "x", "move": true}', MENU_SIZE) is None


def test_parse_reply_falls_back_instead_of_crashing():
    """catches: an exception on a malformed reply, where the agent needs None to fall back."""
    # Not JSON; JSON but not an object; an object with no move.
    assert parse_reply("I play 12", MENU_SIZE) is None
    assert parse_reply("12", MENU_SIZE) is None
    assert parse_reply('{"reasoning": "x"}', MENU_SIZE) is None


# Stand-in system prompt and log name for the make_llm_agent tests.
TEST_SYSTEM_PROMPT = "home rules"
LOG_NAME = "replies.jsonl"


def a_real_choice():
    """
    The first recorded turn of seed 10 with at least 3 legal moves: (observation, actions), with
    the moves in reverse order. The engine lists moves weakest first, so greedy nearly always
    picks actions[0] (all but 11 of 14,780 turns on seeds 10-209); reversed, greedy's move is no
    longer first, and the fallback test can tell "plays greedy" apart from "plays the first move".
    """
    for observation, actions in recorded_turns(10):
        if len(actions) >= 3:
            reversed_actions = list(reversed(actions))
            greedy_choice = greedy_agent(observation, reversed_actions, random.Random(0))
            if greedy_choice != reversed_actions[0]:
                return observation, reversed_actions
    raise AssertionError("seed 10 has no turn with 3 legal moves and a non-first greedy move")


def backend_that_must_not_be_called(system_prompt, user_prompt):
    """A backend for turns that should never reach the model."""
    raise AssertionError("the model was called")


def read_log(log_path):
    """Every record in a JSONL reply log, in order."""
    records = []
    with open(log_path, encoding="utf-8") as log_file:
        for line in log_file:
            records.append(json.loads(line))
    return records


def test_forced_turn_skips_the_model(tmp_path):
    """catches: a forced turn (one legal move) calling the model or writing a log line."""
    observation, actions = a_real_choice()
    log_path = tmp_path / LOG_NAME
    agent = make_llm_agent(backend_that_must_not_be_called, TEST_SYSTEM_PROMPT, log_path)
    assert agent(observation, [actions[0]], random.Random(0)) == actions[0]
    assert not log_path.exists()


def test_unusable_reply_plays_greedy_and_is_flagged(tmp_path):
    """catches: a fallback that is not greedy's move, or one not flagged in the log."""
    observation, actions = a_real_choice()
    log_path = tmp_path / LOG_NAME

    def garbage_backend(system_prompt, user_prompt):
        return "nonsense"

    agent = make_llm_agent(garbage_backend, TEST_SYSTEM_PROMPT, log_path)
    chosen = agent(observation, actions, random.Random(0))
    assert chosen == greedy_agent(observation, actions, random.Random(0))

    records = read_log(log_path)
    assert len(records) == 1
    assert records[0]["fallback"] is True
    assert records[0]["move"] is None


def test_logged_reply_is_replayed_not_recalled(tmp_path):
    """
    catches: move number i not mapping to actions[i]; a resumed agent calling the model again, or
    replaying a different move.
    """
    observation, actions = a_real_choice()
    log_path = tmp_path / LOG_NAME

    def backend_choosing_move_1(system_prompt, user_prompt):
        return '{"reasoning": "x", "move": 1}'

    first_agent = make_llm_agent(backend_choosing_move_1, TEST_SYSTEM_PROMPT, log_path)
    assert first_agent(observation, actions, random.Random(0)) == actions[1]

    # A fresh agent on the same log, as after a crash: it must replay, not call.
    resumed_agent = make_llm_agent(backend_that_must_not_be_called, TEST_SYSTEM_PROMPT, log_path)
    assert resumed_agent(observation, actions, random.Random(0)) == actions[1]
    assert len(read_log(log_path)) == 1


def install_fake_claude(tmp_path, monkeypatch, wrapper, exit_code):
    """
    Puts a fake `claude` first on PATH: it ignores its input, prints the given wrapper dict as
    JSON and exits with exit_code, the way the real CLI reports one call.
    """
    wrapper_path = tmp_path / "wrapper.json"
    wrapper_path.write_text(json.dumps(wrapper), encoding="utf-8")
    fake_path = tmp_path / "claude"
    fake_path.write_text("#!/bin/sh\ncat '" + str(wrapper_path) + "'\nexit " + str(exit_code) + "\n")
    fake_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])


def test_claude_backend_returns_the_model_reply(tmp_path, monkeypatch):
    """catches: the reply cut from the wrong field of the CLI's wrapper."""
    reply = '{"reasoning": "x", "move": 2}'
    install_fake_claude(tmp_path, monkeypatch, {"is_error": False, "result": reply, "type": "result"}, 0)
    assert claude_cli_complete(TEST_SYSTEM_PROMPT, "table") == reply


def test_claude_backend_raises_on_usage_limit(tmp_path, monkeypatch):
    """catches: a usage-limit failure returned as a reply, so a run quietly turns into greedy."""
    wrapper = {"is_error": True, "result": "Claude usage limit reached", "type": "result"}
    install_fake_claude(tmp_path, monkeypatch, wrapper, 1)
    with pytest.raises(RuntimeError):
        claude_cli_complete(TEST_SYSTEM_PROMPT, "table")


def test_claude_backend_safety_block_becomes_a_fallback(tmp_path, monkeypatch):
    """
    catches: a safety-filter block that raises, which would stop a resumed run at the same turn
    every time; it must come back as text that parse_reply rejects.
    """
    wrapper = {"is_error": True, "result": "API Error: Sonnet's safeguards flagged this message", "type": "result"}
    install_fake_claude(tmp_path, monkeypatch, wrapper, 1)
    reply = claude_cli_complete(TEST_SYSTEM_PROMPT, "table")
    assert parse_reply(reply, MENU_SIZE) is None


def start_fake_vllm(monkeypatch, status, reply_text):
    """
    Starts a local stand-in for the vLLM server on a free port and points vllm_complete at it.
    It answers every request with the given HTTP status and a chat reply holding reply_text.
    Returns the list where each request body it receives is appended (as parsed JSON).
    """
    received_bodies = []

    class FakeVllmHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            received_bodies.append(json.loads(self.rfile.read(length)))
            answer = {"choices": [{"message": {"role": "assistant", "content": reply_text}}]}
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode("utf-8"))

        def log_message(self, format, *args):
            pass

    # Port 0 asks the OS for any free port; the server runs in a background thread.
    server = HTTPServer(("localhost", 0), FakeVllmHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://localhost:" + str(server.server_port) + "/v1/chat/completions"
    monkeypatch.setattr(stacker.llm_agent, "VLLM_CHAT_URL", url)
    return received_bodies


def test_vllm_backend_sends_thinking_off_and_schema(monkeypatch):
    """
    catches: Qwen left thinking (the frozen format has the reasoning field as its only reasoning),
    the reply schema not sent (an unconstrained reply), no cap on reply length (a runaway reply
    hangs the run until it times out), or the reply text not extracted.
    """
    reply_text = '{"reasoning": "lowest single", "move": 0}'
    received_bodies = start_fake_vllm(monkeypatch, 200, reply_text)

    assert vllm_complete(TEST_SYSTEM_PROMPT, "table") == reply_text
    body = received_bodies[0]
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert body["response_format"]["json_schema"]["schema"]["required"] == [REPLY_REASONING_FIELD, REPLY_MOVE_FIELD]
    assert body["messages"][0] == {"role": "system", "content": TEST_SYSTEM_PROMPT}
    assert body["max_tokens"] == QWEN_MAX_TOKENS


def test_vllm_backend_raises_on_server_error(monkeypatch):
    """catches: a server error read as a reply, which would turn a broken run into silent greedy."""
    start_fake_vllm(monkeypatch, 500, '{"reasoning": "x", "move": 0}')
    with pytest.raises(urllib.error.HTTPError):
        vllm_complete(TEST_SYSTEM_PROMPT, "table")


def test_rules_prompt_names_the_reply_fields():
    """catches: the system prompt asking for fields that parse_reply does not read."""
    assert '"' + REPLY_REASONING_FIELD + '"' in HOME_RULES_PROMPT
    assert '"' + REPLY_MOVE_FIELD + '"' in HOME_RULES_PROMPT
