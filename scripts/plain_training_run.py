"""
One half of the "old code against new" gate in scripts/match_gates.py (stage plan specialist_arms,
step 3, piece 14b), which starts it twice: on today's src/ and on the src/ of an older commit.

It trains the plain 300M net for a few updates in one process, and prints a fingerprint of every
hand it played, every loss, and a fingerprint of the final weights. The same fingerprints from two
versions of the code mean the two versions play and train a plain net the same way. Training for
real uses many processes whose timing is random, so two real runs never match, whatever the code.

It imports only names that both versions have: anything newer would fail on the old code.

Usage (match_gates.py sets PYTHONPATH to the version under test):
    PYTHONPATH=<checkout>/src .venv/bin/python scripts/plain_training_run.py <checkpoint> <seed>
Prints one JSON object. Writes no files.
"""

import hashlib
import json
import sys
from pathlib import Path

import stacker.dmc
from stacker.dmc import (
    actor_loop,
    build_optimizer,
    learner_step,
    load_checkpoint_net,
    unpack_hand,
)

ACTOR = 0
# Small updates, so that many fit in a short run: about 300 hands in all.
UPDATES = 20
ROWS_PER_UPDATE = 640


class UpdatesDone(Exception):
    """Raised by FingerprintQueue to end actor_loop, which never returns by itself."""


class FingerprintQueue:
    """
    Stands in for the actors' sample queue. Each hand put on it is fingerprinted, and once enough
    rows have come in the net is trained on them, so later hands are played by the updated net.
    """

    def __init__(self, net, optimizer):
        self.net = net
        self.optimizer = optimizer
        self.waiting_rows = []
        self.hand_fingerprints = []
        self.losses = []

    def put(self, item):
        samples = unpack_hand(item[3])
        hand_hash = hashlib.sha256()
        for state_vector, history, history_mask, action, hand_return in samples:
            for array in (state_vector, history, history_mask, action):
                hand_hash.update(array.tobytes())
            hand_hash.update(repr(hand_return).encode())
        self.hand_fingerprints.append(hand_hash.hexdigest())

        self.waiting_rows += samples
        if len(self.waiting_rows) >= ROWS_PER_UPDATE:
            loss, _ = learner_step(self.net, self.optimizer, self.waiting_rows)
            self.losses.append(loss)
            self.waiting_rows = []
        if len(self.losses) == UPDATES:
            raise UpdatesDone


def weights_fingerprint(net):
    """A hash of every weight of the net, by name: one changed bit gives another hash."""
    weights_hash = hashlib.sha256()
    for name, weights in net.state_dict().items():
        weights_hash.update(name.encode())
        weights_hash.update(weights.numpy().tobytes())
    return weights_hash.hexdigest()


def main():
    checkpoint_path = Path(sys.argv[1])
    seed = int(sys.argv[2])
    with open(checkpoint_path.parent / "config.json") as file:
        config = json.load(file)
    net, history_window = load_checkpoint_net(checkpoint_path, config)
    start_weights = weights_fingerprint(net)

    optimizer = build_optimizer(net, config["optimizer"], config["learning_rate"])
    queue = FingerprintQueue(net, optimizer)
    try:
        actor_loop(ACTOR, seed, net, queue, config["epsilon"], history_window)
    except UpdatesDone:
        pass

    record = {
        # Which copy of the code ran, so the caller can check that it was the one it meant.
        "code": stacker.dmc.__file__,
        "hands": queue.hand_fingerprints,
        "losses": queue.losses,
        "start_weights": start_weights,
        "final_weights": weights_fingerprint(net),
    }
    print(json.dumps(record))


if __name__ == "__main__":
    main()
