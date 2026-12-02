"""
Checks the site's net sidecar (net_bot.py): that it refuses a net exported with another encoder,
and that it reads the net's history window from the file. The nets here have small random
weights: what is checked does not depend on width or weight values, and a small net exports in
about a second.
"""

import json
import os
import random
import select
import subprocess
import sys
from pathlib import Path

import onnx
import pytest
import torch

from adapter import adapt
from export_onnx import export_onnx
from net_bot import ENCODER_FINGERPRINT_KEY, answer, load_net
from stacker.dmc import choose_action
from stacker.encode import encode_decision
from stacker.net import QNet
from test_adapter import node_messages

# Fixes the random weights, so a failure reproduces.
NET_SEED = 0
# Small, for speed; the export does not depend on width.
SMALL_WIDTH = 64
# Not the default window of 15, so a window hard-coded or read from the wrong place shows.
UNUSUAL_WINDOW = 7
DEFAULT_WINDOW = 15
# Stands in for the fingerprint of some other encode.py.
OTHER_FINGERPRINT = "0" * 64
# A 3 of spades (id 1) and an 8 of spades (id 41): two cards that make no pattern.
NOT_A_PLAY = [1, 41]
REQUEST_ID = 7
# The end-to-end test runs a net of the placeholder's width.
PLACEHOLDER_WIDTH = 1024
# choose_action at epsilon 0 is the move evaluation and the site both play.
GREEDY_EPSILON = 0.0
# How long to wait for one reply before calling the sidecar stuck. A move takes milliseconds.
REPLY_TIMEOUT_SECONDS = 10
# The sidecar runs as Python runs it on the droplet: net_bot.py beside adapter.py, the
# stacker package from src/.
NET_BOT = Path(__file__).resolve().parent / "net_bot.py"
SRC_DIR = Path(__file__).resolve().parents[2] / "src"


def export_small_net(path, history_window):
    torch.manual_seed(NET_SEED)
    export_onnx(QNet(width=SMALL_WIDTH), history_window, path)


def test_load_net_refuses_other_encoder(tmp_path):
    """
    Exports a net, overwrites its stored fingerprint with another encoder's, and expects
    load_net to refuse it.
    catches: the fingerprint check skipped, or compared against the wrong value.
    """
    path = tmp_path / "qnet.onnx"
    export_small_net(path, DEFAULT_WINDOW)
    model = onnx.load(path)
    onnx.helper.set_model_props(model, {ENCODER_FINGERPRINT_KEY: OTHER_FINGERPRINT})
    onnx.save(model, path)

    with pytest.raises(ValueError):
        load_net(path)


def test_load_net_reads_window_from_file(tmp_path):
    """
    Exports a net with a window of 7 and expects load_net to report 7.
    catches: the window hard-coded as the encoder's default 15, or read from the wrong axis of
    the history input (axis 2 would give the move width, 113).
    """
    path = tmp_path / "qnet.onnx"
    export_small_net(path, UNUSUAL_WINDOW)

    session, history_window = load_net(path)

    assert history_window == UNUSUAL_WINDOW


def test_bad_requests_get_error_replies(tmp_path):
    """
    Sends answer a request whose cards are not a play, and a line that is not JSON. Each must
    come back as an error reply, not an exception.
    catches: an exception escaping answer (on the site it would kill the sidecar); an error
    reply without its request's id (Node would wait for its timeout instead of falling back).
    """
    path = tmp_path / "qnet.onnx"
    export_small_net(path, DEFAULT_WINDOW)
    session, history_window = load_net(path)

    # A real opening position would do; only the bad action matters, and adapt reads actions
    # with the rest of the observation.
    observation = {
        "seat": 0, "hand": [1, 41], "numDecks": 1, "table": None, "tableSeat": None,
        "passed": [False, False, False, False], "cardsLeft": [13, 13, 13, 13],
        "finishOrder": [], "openingCard": 1, "history": [],
    }
    bad_cards = json.dumps({"id": REQUEST_ID, "observation": observation, "actions": [NOT_A_PLAY]})

    reply = json.loads(answer(bad_cards, session, history_window))
    assert reply["id"] == REQUEST_ID
    assert "error" in reply
    assert "index" not in reply

    reply = json.loads(answer("not json", session, history_window))
    assert reply["id"] is None
    assert "error" in reply


def test_piped_decisions_match_choose_action(tmp_path):
    """
    Starts the real sidecar on a random net and sends it Node's message for every 4-player
    fixture decision, one line at a time, waiting for each reply as Node will. Each reply must
    carry its request's id and the index choose_action picks with the same net in torch.
    The net uses window 7, not the default 15, so a window left out of the encoding shows.
    The reference adapts the same message: test_adapter showed adapt equals Python's own
    observe at every one of these decisions.
    catches: wrong ONNX input names or batch axis; the window not passed to the encoder; a reply
    not flushed (it times out); ids mixed up; adapt not wired in; the loop not ending when stdin
    closes.
    """
    messages = node_messages()
    torch.manual_seed(NET_SEED)
    net = QNet(width=PLACEHOLDER_WIDTH)
    path = tmp_path / "qnet.onnx"
    export_onnx(net, UNUSUAL_WINDOW, path)
    net.eval()

    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(SRC_DIR)
    sidecar = subprocess.Popen(
        [sys.executable, str(NET_BOT), str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=environment,
    )

    rng = random.Random(NET_SEED)
    for request_id in range(len(messages)):
        message = messages[request_id]
        message["id"] = request_id
        sidecar.stdin.write(json.dumps(message) + "\n")
        sidecar.stdin.flush()

        # Wait for this one reply before sending the next, so an unflushed reply shows as a
        # timeout instead of arriving later at exit.
        ready, _, _ = select.select([sidecar.stdout], [], [], REPLY_TIMEOUT_SECONDS)
        assert ready, f"no reply to request {request_id} within {REPLY_TIMEOUT_SECONDS} s"
        reply = json.loads(sidecar.stdout.readline())

        observation, actions = adapt(message["observation"], message["actions"])
        decision = encode_decision(observation, actions, window=UNUSUAL_WINDOW)
        expected_index = choose_action(net, decision, GREEDY_EPSILON, rng)
        assert reply == {"id": request_id, "index": expected_index}

    # Node going away closes stdin; the sidecar must then end by itself.
    sidecar.stdin.close()
    assert sidecar.wait(timeout=REPLY_TIMEOUT_SECONDS) == 0


def test_rank_request_returns_q_whose_argmax_is_the_index(tmp_path):
    """
    A request with "rank": true gets a Q per action besides the index.
    catches: q missing, of the wrong length, or not agreeing with the move the bot plays.
    """
    path = tmp_path / "qnet.onnx"
    export_small_net(path, DEFAULT_WINDOW)
    session, history_window = load_net(path)
    # Seat 0 holds the 3 of clubs and a pair of 4s: three singles and a pair to choose among.
    observation = {
        "seat": 0, "hand": [0, 4, 5], "numDecks": 1, "table": None, "tableSeat": None,
        "passed": [False, False, False, False], "cardsLeft": [3, 13, 13, 13],
        "finishOrder": [], "openingCard": 0, "history": [],
    }
    actions = [[0], [4], [5], [4, 5]]
    reply = json.loads(answer(json.dumps({"id": REQUEST_ID, "observation": observation, "actions": actions, "rank": True}), session, history_window))
    assert "error" not in reply, reply
    assert len(reply["q"]) == len(actions)
    assert reply["q"].index(max(reply["q"])) == reply["index"]
