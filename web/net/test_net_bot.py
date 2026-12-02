"""
Checks the site's net sidecar (net_bot.py): that it refuses a net exported with another encoder,
and that it reads the net's history window from the file. The nets here have small random
weights: what is checked does not depend on width or weight values, and a small net exports in
about a second.
"""

import onnx
import pytest
import torch

from export_onnx import export_onnx
from net_bot import ENCODER_FINGERPRINT_KEY, load_net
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
