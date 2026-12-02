"""
Probe, run once per new net before it goes on the site (stage plan `dashboard`, piece 2): how
much memory and time the site's sidecar needs to play the ONNX net, measured on the machine it
runs on.

The sidecar's whole job per move is: encode the decision with encode_decision, score it with
ONNX Runtime, pick the highest Q. This script does exactly that inside play_out, with the net in
all four seats, so the positions timed are the ones the net will face on the site.

Memory is peak RSS (the RAM the process actually holds), read at three points: after imports,
after the net loads, after all play. The peak only rises, so each reading shows what that stage
added. ONNX Runtime allocates its working memory on the first run, so the last reading counts.

Run from web/net (its uv env has numpy and onnxruntime):
    PYTHONPATH=../../src uv run python droplet_probe.py <model .onnx>
"""

import argparse
import random
import resource
import statistics
import sys
import time

import numpy as np
import onnxruntime

from stacker.encode import encode_decision
from stacker.game import new_hand, play_out

# The dev seed test_net uses; never the test seeds 0-2.
PROBE_SEED = 10
# About 900 decisions (921 at seed 10): enough that the slowest move means something, a few
# seconds of play.
PROBE_HANDS = 20
NUM_PLAYERS = 4
# The net scores one decision per call.
BATCH_AXIS = 0
# ru_maxrss is kilobytes on Linux and bytes on macOS.
KB_PER_MB = 1024
BYTES_PER_MB = 1024 * 1024
MS_PER_SECOND = 1000


def peak_memory_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak / BYTES_PER_MB
    else:
        return peak / KB_PER_MB


def main():
    """
    Loads one ONNX net, plays PROBE_HANDS 4-player hands with it in every seat, and prints
    peak memory at each stage plus the time per move (first, median, slowest after the first).
    """
    parser = argparse.ArgumentParser(description="Measure the sidecar's memory and move time.")
    parser.add_argument("model", help="the .onnx file export_onnx.py wrote")
    arguments = parser.parse_args()

    print(f"peak memory after imports: {peak_memory_mb():.0f} MB")

    # Default session options: what the sidecar will use.
    load_start = time.perf_counter()
    session = onnxruntime.InferenceSession(arguments.model)
    load_seconds = time.perf_counter() - load_start
    print(f"net load: {load_seconds:.2f} s, peak memory: {peak_memory_mb():.0f} MB")

    move_times_ms = []

    # One sidecar move: encode, add the batch axis, score, take the highest Q. Every candidate
    # is real (no padding), so the action mask is all True. Forced turns are timed too.
    def net_agent(observation, actions, rng):
        move_start = time.perf_counter()
        state, history, history_mask, action_matrix = encode_decision(observation, actions)
        action_mask = np.ones((1, len(actions)), dtype=bool)
        feed = {
            "state": np.expand_dims(state, BATCH_AXIS),
            "history": np.expand_dims(history, BATCH_AXIS),
            "history_mask": np.expand_dims(history_mask, BATCH_AXIS),
            "actions": np.expand_dims(action_matrix, BATCH_AXIS),
            "action_mask": action_mask,
        }
        q = session.run(None, feed)[0]
        index = int(np.argmax(q[0]))
        move_times_ms.append((time.perf_counter() - move_start) * MS_PER_SECOND)
        return actions[index]

    # The rng only deals; the net plays deterministically.
    rng = random.Random(PROBE_SEED)
    for hand in range(PROBE_HANDS):
        state = new_hand(NUM_PLAYERS, rng)
        agents = [net_agent] * NUM_PLAYERS
        play_out(state, agents, rng)

    print(f"decisions: {len(move_times_ms)}")
    print(f"first move: {move_times_ms[0]:.1f} ms")
    print(f"median move: {statistics.median(move_times_ms):.1f} ms")
    print(f"slowest move (after the first): {max(move_times_ms[1:]):.1f} ms")
    print(f"peak memory after play: {peak_memory_mb():.0f} MB")


if __name__ == "__main__":
    main()
