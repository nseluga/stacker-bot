"""
The site's net sidecar (stage plan `dashboard`, piece 4): a long-running process that Node starts
once and asks for a net's moves. Each request is one JSON line on stdin, {id, observation,
actions}; each reply is one JSON line on stdout, {id, index}, the row of the chosen action.

A net only understands the numbers encode.py makes from a position. The .onnx file freezes the
net, but the encoder runs live from the deployed source, so a later edit to encode.py could feed
an old net numbers that mean something else, with no error anywhere. To catch that, the exporter
stores a fingerprint of encode.py inside the .onnx (encoder_fingerprint), and the sidecar refuses
a net whose fingerprint differs from the encoder it would run with.

stdout carries replies only, one line each, flushed at once so Node never waits on a buffer;
every log line goes to stderr, which systemd keeps (journalctl). A request that fails gets an
error reply and the process keeps running; a net that fails the fingerprint check stops it at
startup.

Needs only numpy and onnxruntime, no torch: the droplet has no torch.
Run from web/net:
    PYTHONPATH=../../src uv run --no-dev python net_bot.py <model .onnx>
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime

import stacker.encode
from adapter import adapt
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


def q_values(session, history_window, observation, actions):
    """
    The net's Q for every row of actions (any K, forced turns included). Returns a list of floats.
    """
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
    return [float(v) for v in session.run([Q_OUTPUT], feed)[0][0]]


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


def answer(line, session, history_window):
    """
    Answers one request line from Node. line: str, a JSON object {id, observation, actions} in
    the form adapter.adapt reads.
    Returns the reply as a JSON string: {"id": id, "index": i} with i the chosen row of actions
    (plus "q": [Q per row] when the request has "rank": true),
    or {"id": id, "error": "<type>: <message>"} if the request cannot be answered. A line that
    is not JSON has no id to answer to, so its reply's id is null.
    Never raises on a bad request: one bad line must not stop the sidecar.
    """
    # Parse first, apart from the rest, so a later failure can still reply under the right id.
    try:
        request = json.loads(line)
    except json.JSONDecodeError as error:
        print(f"net_bot error on an unreadable line: {error}", file=sys.stderr)
        return json.dumps({"id": None, "error": f"{type(error).__name__}: {error}"})

    request_id = request.get("id")
    try:
        observation, actions = adapt(request["observation"], request["actions"])
        # A rank request (the site's "Ask the bot") wants every action's Q; its pick is the first best
        # row, as choose_index's argmax would give, so the net runs once.
        if request.get("rank"):
            q = q_values(session, history_window, observation, actions)
            if not all(math.isfinite(v) for v in q):
                raise ValueError("non-finite Q")  # NaN is not JSON; reply with an error, not a hang
            index = q.index(max(q))
        else:
            q = None
            index = choose_index(session, history_window, observation, actions)
    except Exception as error:
        # Exception, not everything: Ctrl-C and normal shutdown still stop the process.
        print(f"net_bot error on request {request_id}: {type(error).__name__}: {error}", file=sys.stderr)
        return json.dumps({"id": request_id, "error": f"{type(error).__name__}: {error}"})
    if q is not None:
        return json.dumps({"id": request_id, "index": index, "q": q})
    return json.dumps({"id": request_id, "index": index})


def main():
    """
    Loads the net named on the command line, then answers request lines from stdin until stdin
    closes (Node exited), one reply line per request.
    """
    parser = argparse.ArgumentParser(description="Answer the site's net moves over stdin/stdout.")
    parser.add_argument("model", help="the .onnx file export_onnx.py wrote")
    arguments = parser.parse_args()

    # A refused net is not caught: the process exits with the reason, at startup, in the log.
    session, history_window = load_net(arguments.model)
    print(f"net_bot ready: {arguments.model}, window {history_window}", file=sys.stderr, flush=True)

    for line in sys.stdin:
        if line.strip() == "":
            continue
        print(answer(line, session, history_window), flush=True)


if __name__ == "__main__":
    main()
