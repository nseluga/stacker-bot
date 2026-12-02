"""
Checks the site's net sidecar (net_bot.py): that it refuses a net exported with another encoder,
and that it reads the net's history window from the file. The nets here have small random
weights: what is checked does not depend on width or weight values, and a small net exports in
about a second.
"""

import json

import onnx
import pytest
import torch

from export_onnx import export_onnx
from net_bot import ENCODER_FINGERPRINT_KEY, answer, load_net
from stacker.net import QNet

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
