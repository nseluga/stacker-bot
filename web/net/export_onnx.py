"""
Exports a trained Q-net to one ONNX file, so the site's sidecar can score moves with ONNX Runtime
instead of torch (stage plan `dashboard`, decision log 2026-12-01).

An ONNX file holds a graph of tensor operations plus the weights they use. A torch model has no
such graph written down: its steps are the Python in QNet.forward. The exporter gets them by
tracing: it runs forward once on sample inputs and records every tensor operation that happens.
Python `if`s are not recorded, only the branch taken, which is right here: a net's history window
and output head are fixed, so each net takes the same branches on every decision.

The sample inputs only give shapes. One decision (batch 1) and the net's own history window are
fixed in the graph; the number of legal moves K is left free, since it changes every turn.
"""

import torch
from torch.export import Dim

from stacker.encode import ACTION_DIM, MOVE_DIM, STATE_DIM

# The sidecar scores one decision per call.
EXPORT_BATCH = 1
# K used for the sample run. The exporter fixes any axis whose sample size is 0 or 1 even when it
# is marked free, so the smallest sample that keeps K free is 2.
EXPORT_SAMPLE_ACTIONS = 2
# Names the sidecar feeds and reads by, in QNet.forward's argument order.
INPUT_NAMES = ["state", "history", "history_mask", "actions", "action_mask"]
OUTPUT_NAMES = ["q"]
# The free K axis, keyed by QNet.forward's argument names; None leaves every axis of that input
# fixed. Both K axes share one named dimension, which tells the exporter they always agree; q's K
# follows from them. This is the current exporter's own form: its translation of the older
# dynamic_axes form put the free axis on the wrong inputs.
NUM_ACTIONS = Dim("num_actions")
DYNAMIC_SHAPES = {
    "state": None,
    "history": None,
    "history_mask": None,
    "actions": {1: NUM_ACTIONS},
    "action_mask": {1: NUM_ACTIONS},
}


def export_onnx(net, history_window, path):
    """
    Writes net to path as one ONNX file, weights included.
    net: a QNet, as load_checkpoint_net returns it. history_window: int H, the window it was
    trained with. path: where the .onnx goes; its folder must exist.
    The file takes state [1, STATE_DIM], history [1, H, MOVE_DIM], history_mask bool [1, H],
    actions [1, K, ACTION_DIM] and action_mask bool [1, K] for any K >= 1, and returns
    q [1, K], the same Q values QNet.forward gives.
    """
    # Eval mode and no gradients: record the forward pass only, as it runs when playing.
    net.eval()

    # Zeros are enough: tracing reads shapes and dtypes, never values.
    state = torch.zeros(EXPORT_BATCH, STATE_DIM)
    history = torch.zeros(EXPORT_BATCH, history_window, MOVE_DIM)
    history_mask = torch.zeros(EXPORT_BATCH, history_window, dtype=torch.bool)
    actions = torch.zeros(EXPORT_BATCH, EXPORT_SAMPLE_ACTIONS, ACTION_DIM)
    action_mask = torch.zeros(EXPORT_BATCH, EXPORT_SAMPLE_ACTIONS, dtype=torch.bool)
    sample_inputs = (state, history, history_mask, actions, action_mask)

    # Trace forward and write graph and weights to one file (external_data=False), so deploy
    # ships a single file.
    with torch.no_grad():
        torch.onnx.export(
            net,
            sample_inputs,
            path,
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_shapes=DYNAMIC_SHAPES,
            external_data=False,
        )
