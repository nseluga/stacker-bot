"""
The site's net sidecar (stage plan `dashboard`, piece 4): a long-running process that Node starts
once and asks for a net's moves. Each request is one JSON line on stdin, {id, observation,
actions}; each reply is one JSON line on stdout, {id, index}, the row of the chosen action.

A net only understands the numbers encode.py makes from a position. The .onnx file freezes the
net, but the encoder runs live from the deployed source, so a later edit to encode.py could feed
an old net numbers that mean something else, with no error anywhere. To catch that, the exporter
stores a fingerprint of encode.py inside the .onnx (encoder_fingerprint), and the sidecar refuses
a net whose fingerprint differs from the encoder it would run with.

Needs only numpy and onnxruntime, no torch: the droplet has no torch.
"""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime

import stacker.encode
from stacker.encode import encode_decision

# The name the encoder fingerprint is stored under in the .onnx file's metadata.
ENCODER_FINGERPRINT_KEY = "encoder_sha256"
# The ONNX file's input and output names (export_onnx.py), restated here because that file
# imports torch. The history input's shape is [1, H, MOVE_DIM]: axis 1 is the window H.
STATE_INPUT = "state"
HISTORY_INPUT = "history"
HISTORY_MASK_INPUT = "history_mask"
ACTIONS_INPUT = "actions"
ACTION_MASK_INPUT = "action_mask"
Q_OUTPUT = "q"
HISTORY_WINDOW_AXIS = 1
# The net scores one decision per call; the batch axis comes first.
BATCH_AXIS = 0
BATCH_SIZE = 1
# A forced turn has one legal action, at row 0.
FORCED_ACTIONS = 1
FORCED_INDEX = 0


def encoder_fingerprint():
    """
    Returns the SHA-256 hash of encode.py's bytes as a 64-character hex string. Any change to
    the file, even one character, gives a different hash. The file is the one Python imported,
    so on the droplet it is the deployed copy.
    """
    encoder_path = Path(stacker.encode.__file__)
    return hashlib.sha256(encoder_path.read_bytes()).hexdigest()


def load_net(path):
    """
    Opens an exported net for scoring and checks it fits the encoder in use.
    path: an .onnx file export_onnx.py wrote.
    Returns (session, history_window): the ONNX Runtime session and the window H the net was
    exported with, read from the shape of its history input.
    Raises ValueError if the file's encoder fingerprint is missing or differs from encode.py's.
    """
    session = onnxruntime.InferenceSession(path)

    # A missing fingerprint (an export from before fingerprints) is refused like a wrong one:
    # either way nothing says the net and this encoder agree.
    metadata = session.get_modelmeta().custom_metadata_map
    stored_fingerprint = metadata.get(ENCODER_FINGERPRINT_KEY)
    current_fingerprint = encoder_fingerprint()
    if stored_fingerprint != current_fingerprint:
        raise ValueError(
            f"{path} was exported with encoder {stored_fingerprint}, but encode.py is now "
            f"{current_fingerprint}; re-export the net with export_onnx.py"
        )

    history_window = None
    for net_input in session.get_inputs():
        if net_input.name == HISTORY_INPUT:
            history_window = net_input.shape[HISTORY_WINDOW_AXIS]
    return session, history_window


def choose_index(session, history_window, observation, actions):
    """
    Picks the net's move: the row of actions with the highest Q, as dmc.choose_action does at
    epsilon 0. observation: a Python Observation. actions: the legal actions, in engine order.
    Returns an int in [0, K). A forced turn returns 0 without running the net. On equal Q the
    lowest row wins, as with torch's argmax.
    """
    if len(actions) == FORCED_ACTIONS:
        return FORCED_INDEX

    # Encode, then give every array a batch axis of size 1. Every candidate is a real legal
    # action (no padding), so the action mask is all True.
    state, history, history_mask, action_matrix = encode_decision(
        observation, actions, window=history_window
    )
    feed = {
        STATE_INPUT: np.expand_dims(state, BATCH_AXIS),
        HISTORY_INPUT: np.expand_dims(history, BATCH_AXIS),
        HISTORY_MASK_INPUT: np.expand_dims(history_mask, BATCH_AXIS),
        ACTIONS_INPUT: np.expand_dims(action_matrix, BATCH_AXIS),
        ACTION_MASK_INPUT: np.ones((BATCH_SIZE, len(actions)), dtype=bool),
    }

    # q is [1, K]; argmax over the K actions of the one decision.
    q = session.run([Q_OUTPUT], feed)[0]
    return int(np.argmax(q[0]))
