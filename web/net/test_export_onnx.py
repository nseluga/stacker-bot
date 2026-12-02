"""
Checks that the ONNX file export_onnx writes scores moves like the torch net it came from.

Torch and ONNX Runtime run the same math in different code, so their Q values differ by float
rounding, about 1e-7 to 1e-6. A conversion bug (lost weights, swapped inputs, K frozen at its
sample size) moves Q by far more, so one tolerance between the two separates them. The net has
random weights: the conversion does not depend on weight values, and a random net needs no
checkpoint file, so the test runs on any machine.
"""

import onnxruntime
import torch

from export_onnx import EXPORT_SAMPLE_ACTIONS, export_onnx
from net_bot import ENCODER_FINGERPRINT_KEY, encoder_fingerprint
from stacker.encode import HISTORY_WINDOW
from stacker.net import QNet, collate_decisions
from test_net import real_decisions

# Largest Q difference as a fraction of the decision's largest |Q|. Rounding gives about 1e-6 of
# Q's size at any scale; a conversion bug (an LSTM matrix zeroed) gives about 4e-4. A fixed
# absolute limit would not do: rounding noise grows with Q, and the random net's Q is small.
PARITY_RELATIVE_TOLERANCE = 1e-5
# Fixes the random weights, so a failure reproduces.
NET_SEED = 0
# The placeholder's width (M3 final config); the other QNet settings are at their defaults, as
# they are in that run.
NET_WIDTH = 1024
# One 4-player hand gives every kind of decision the site will send.
NUM_PLAYERS = 4
# A forced turn has one legal action.
FORCED_ACTIONS = 1
# QNet.forward's arguments in order, restated here so a wrong name in export_onnx shows up as
# a mismatch instead of being copied into the test.
FORWARD_ARGUMENT_NAMES = ("state", "history", "history_mask", "actions", "action_mask")


def test_onnx_q_matches_torch_on_real_decisions(tmp_path):
    """
    Exports a random-weight QNet, then scores every decision of one played hand with torch and
    with ONNX Runtime. Fails if any decision's Q differs by PARITY_RELATIVE_TOLERANCE of its size or more.
    catches: K frozen at the export sample; inputs bound to the wrong names; LSTM weights lost
    or reordered in conversion; the no-history first decision handled differently; the encoder
    fingerprint missing from the file's metadata.
    """
    torch.manual_seed(NET_SEED)
    net = QNet(width=NET_WIDTH)
    path = tmp_path / "qnet.onnx"
    export_onnx(net, HISTORY_WINDOW, path)
    session = onnxruntime.InferenceSession(path)

    # The file carries the fingerprint of the encoder in use, for the sidecar to check.
    metadata = session.get_modelmeta().custom_metadata_map
    assert metadata[ENCODER_FINGERPRINT_KEY] == encoder_fingerprint()

    # The test data must reach the cases it is for: a forced turn (K = 1), and a K other than
    # the sample K the export traced with. The first decision has no history.
    decisions = real_decisions(NUM_PLAYERS)
    action_counts = []
    for decision in decisions:
        action_matrix = decision[3]
        action_counts.append(len(action_matrix))
    assert min(action_counts) == FORCED_ACTIONS
    assert max(action_counts) > EXPORT_SAMPLE_ACTIONS

    largest_difference = 0.0
    for index, decision in enumerate(decisions):
        batch = collate_decisions([decision])
        with torch.no_grad():
            torch_q = net(*batch).numpy()

        # ONNX Runtime takes numpy arrays, fed by input name.
        feed = {}
        for name, tensor in zip(FORWARD_ARGUMENT_NAMES, batch):
            feed[name] = tensor.numpy()
        onnx_q = session.run(None, feed)[0]

        # Scale the difference by this decision's Q size, so one limit fits any net.
        relative_difference = abs(torch_q - onnx_q).max() / abs(torch_q).max()
        assert relative_difference < PARITY_RELATIVE_TOLERANCE, (
            f"decision {index} (K = {action_counts[index]}): Q differs by "
            f"{relative_difference:.2e} of its size"
        )
        largest_difference = max(largest_difference, relative_difference)

    print(f"largest relative Q difference: {largest_difference:.2e}")
    print(f"decisions: {len(decisions)}, K from {min(action_counts)} to {max(action_counts)}")
