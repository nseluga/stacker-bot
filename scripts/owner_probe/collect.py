"""
Collects the owner probe's rows (stage plan `specialist_levers`, stage 2b).

The probe asks whether the specialist's hidden layers carry who holds each unseen card. To ask
it, every net decision in the stage 1 self-field dev games is replayed and the net's internal
values are recorded: z (the LSTM's summary of the recent moves) and the output of each hidden
layer of the MLP, for the move the net played. The MLP scores one candidate move at a time from
[z; state; move], so its hidden layers differ per candidate; the played move's row is the net's
own view of the position. The net is frozen: nothing here trains or changes it.
"""

import torch
from torch import nn

from stacker.encode import encode_decision
from stacker.net import collate_decisions


def layer_activations(net, history_window, observation, actions, chosen_index):
    """
    What each layer of the net computes for one decision, on the move at chosen_index.
    net, history_window: as dmc.load_checkpoint_net returns them (the net is not changed).
    observation, actions: one decision, as play_out passes them to an agent (K legal actions).
    chosen_index: int, the move whose MLP row is read (the move the net plays).
    Returns (history_summary, hidden_layers):
      history_summary: float32 numpy [history_hidden], z, which is the same for every move.
      hidden_layers: list of float32 numpy [width], one per hidden layer, first to last, each the
        layer's output after its ReLU (negative values set to 0), which is what the next layer reads.
    """
    # Encoded exactly as net_q_values encodes a decision, so the values match the net's real play.
    decision = encode_decision(observation, actions, history_window)
    state, history, history_mask, action_rows, action_mask = collate_decisions([decision])

    hidden_layers = []
    # no_grad: reading the net never trains it, so torch keeps no record for gradients.
    with torch.no_grad():
        history_summary = net.summarize_history(history, history_mask)  # [1, history_hidden]

        # The MLP's input for the chosen move, joined in the order head_outputs joins it:
        # history summary, then state, then the move.
        chosen_action = action_rows[:, chosen_index, :]  # [1, ACTION_DIM]
        values = torch.cat([history_summary, state, chosen_action], dim=-1)  # [1, MLP input]

        # Walk the MLP one layer at a time. Each hidden layer is a (Linear, ReLU) pair, so the
        # values just after a ReLU are one hidden layer's output. The last Linear (the head) has
        # no ReLU after it and is not recorded.
        for layer in net.mlp:
            values = layer(values)
            if isinstance(layer, nn.ReLU):
                hidden_layers.append(values[0].numpy().copy())

    return history_summary[0].numpy().copy(), hidden_layers
