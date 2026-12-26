"""
The M3 control Q-net (architecture plan §6; spec in docs/stage-plans/specialist_explore.md).

The net scores every legal action of a decision: it reads what the seat sees (state), the recent
moves (history) and one candidate action, and predicts the hand's final score if that action is
played. The pieces, in build order:

- The batch: collate_decisions stacks several decisions into rectangular tensors. Decisions have
  different numbers of legal actions, so the action lists are padded with zero rows at the back
  and a mask marks the real rows.
- The net's parts: QNet.__init__ creates an LSTM that will summarize the history and an MLP that
  will score one (history summary, state, action) vector. Sizes follow DouZero's control net
  (decision log, 2026-11-09).
- The scores: QNet.summarize_history turns a decision's recent moves into one vector, and
  QNet.forward joins it with the state and each action and returns one Q per action.
- The head: the MLP's last layer gives one number per action (head "mse", the control) or three.
  Head "classifier" (the set 9 arm, spec part 18) gives placement scores, and its Q is the
  expected score of its placement probabilities. Head "match" (the match-aware arm; spec in
  docs/stage-plans/specialist_arms.md, step 3) gives points, Elo and win, and its Q is a fixed
  blend of the three. forward returns one Q per action for every head.
- The match net's start: load_plain_weights copies a trained plain net into a match net, so the
  match-aware arms begin with that net's play.
- The loss: q_loss compares the Q of the action that was played with the score the hand really
  gave (mean squared error; decision log, 2026-11-12). The classifier's loss, placement_loss,
  is the cross-entropy between the taken action's placement probabilities and a smoothed label
  built from the return by hl_gauss_labels. The match head's loss, match_loss, adds the squared
  errors of its three outputs, each against its own target.
- The loss to beat: no_learning_loss is what a net scores if it only knows each target's average.
"""

import numpy as np
import torch
from torch import nn

from stacker.encode import ACTION_DIM, MATCH_SCORES_DIM, MOVE_DIM, STATE_DIM
from stacker.match_model import FIRST_PLACE_POINTS, NUM_SEATS, SECOND_PLACE_POINTS

# The control net's three sizes (decision log, 2026-11-09). They are the defaults of QNet, so
# QNet() is the control; the exploration arms pass other values (spec part 16).
# Size of the history summary z, the LSTM's output after the latest move.
DEFAULT_HISTORY_HIDDEN = 128
# Width of every hidden MLP layer, and how many of them there are before the output layer.
DEFAULT_MLP_WIDTH = 512
DEFAULT_HIDDEN_LAYERS = 5

# The three heads. "mse" is the control: one output, Q itself. "classifier" gives three placement
# logits per action, and Q is the expected score they imply (spec part 18). "match" also reads the
# match scores and gives three predictions per action; Q is their blend (specialist_arms, step 3).
HEAD_MSE = "mse"
HEAD_CLASSIFIER = "classifier"
HEAD_MATCH = "match"
# The classifier's classes. Each class's index is the score that placement gives (4p1d: 2 points
# for 1st, 1 for 2nd, 0 otherwise), so the label of a return r is class r.
CLASS_NEITHER = 0
CLASS_SECOND = 1
CLASS_FIRST = 2
PLACEMENT_CLASSES = 3
# The match head's outputs, by index: the hand's points, and the change over the hand in expected
# site rating and in match-win chance (both rescaled to the spread of points). A blend lists its
# weights in this order too.
OUTPUT_POINTS = 0
OUTPUT_ELO = 1
OUTPUT_WIN = 2
MATCH_OUTPUTS = 3
# How much the win output's squared error counts in match_loss; points and Elo always count 1. The
# loss weight test also trains one net at 0.7 (specialist_arms, step 3a).
DEFAULT_WIN_LOSS_WEIGHT = 1.0
# The average points per seat per hand, (2 + 1) / 4 = 0.75. Elo and win changes average 0, because
# one seat's gain is the others' loss.
MEAN_POINTS = (FIRST_PLACE_POINTS + SECOND_PLACE_POINTS) / NUM_SEATS
# Output units of the last layer for each head.
HEAD_OUTPUTS = {HEAD_MSE: 1, HEAD_CLASSIFIER: PLACEMENT_CLASSES, HEAD_MATCH: MATCH_OUTPUTS}
# HL-Gauss labels (spec part 18; Farebrother 2024 eq. 3.3). Each class is a bin one point wide,
# centred on its score; these are the bins' edges, lowest first. The label spreads a normal curve
# of this width, centred on the return, over the bins (sigma / bin width 0.75, the source's
# default; decision log 2026-11-25).
CLASS_EDGES = (-0.5, 0.5, 1.5, 2.5)
HL_GAUSS_SIGMA = 0.75


def collate_decisions(decisions):
    """
    Stacks B decisions into one batch, padding each action list to the longest one.
    decisions: list of B tuples (state, history, mask, action_matrix) from encode_decision, all
      encoded with the same history window H. Decision b has K_b actions.
    Returns (state, history, history_mask, actions, action_mask), all torch tensors:
      state float32 [B, S], S the decisions' state width (STATE_DIM, or more for an oracle
      or match arm); history float32 [B, H, MOVE_DIM]; history_mask bool [B, H];
      actions float32 [B, K, ACTION_DIM] with K = the largest K_b, zero rows after a decision's
      real actions; action_mask bool [B, K], True for real actions.
    Row k of actions[b] is still action k of decision b, so an index into the padded row indexes
    the same legal action.
    """
    states = []
    histories = []
    history_masks = []
    max_actions = 0
    for state, history, mask, action_matrix in decisions:
        states.append(state)
        histories.append(history)
        history_masks.append(mask)
        max_actions = max(max_actions, len(action_matrix))

    # Actions start as all zeros and all "not real"; each decision's real rows fill the front.
    batch_size = len(decisions)
    actions = np.zeros((batch_size, max_actions, ACTION_DIM), dtype=np.float32)
    action_mask = np.zeros((batch_size, max_actions), dtype=bool)
    for index, decision in enumerate(decisions):
        action_matrix = decision[3]
        num_actions = len(action_matrix)
        actions[index, :num_actions] = action_matrix
        action_mask[index, :num_actions] = True

    return (
        torch.from_numpy(np.stack(states)),
        torch.from_numpy(np.stack(histories)),
        torch.from_numpy(np.stack(history_masks)),
        torch.from_numpy(actions),
        torch.from_numpy(action_mask),
    )


class QNet(nn.Module):
    """
    Scores each candidate action of a decision with one Q value: the predicted final score of
    the hand if that action is played. The same weights read every config.
    """

    def __init__(
        self,
        width=DEFAULT_MLP_WIDTH,
        hidden_layers=DEFAULT_HIDDEN_LAYERS,
        history_hidden=DEFAULT_HISTORY_HIDDEN,
        head=HEAD_MSE,
        oracle_dim=0,
        match_blend=None,
    ):
        """
        Creates the two parts and their parameters; nothing is computed here.
        width: units in every hidden MLP layer (W in the spec).
        hidden_layers: number of (Linear, ReLU) layers before the output layer (L).
        history_hidden: size of the history summary z (D).
        head: HEAD_MSE (one output, Q), HEAD_CLASSIFIER (three placement logits; spec part 18) or
          HEAD_MATCH (points, Elo and win; the state it reads ends with the match scores).
        oracle_dim: extra state numbers an oracle-input arm appends (stacker.oracle.ORACLE_DIM),
          0 for every other run. The state the net reads is then STATE_DIM + oracle_dim wide.
        match_blend: HEAD_MATCH only, and required there: the three weights of Q, in the order
          OUTPUT_POINTS, OUTPUT_ELO, OUTPUT_WIN. (0.5, 0.0, 0.5) is half points, half win.
        The defaults are the control net, 2,323,457 parameters.
        history_lstm: reads history rows [B, H, MOVE_DIM] in order, gives [B, H, history_hidden].
        mlp: reads [..., history_hidden + state width + ACTION_DIM], gives [..., 1] or [..., 3]. The
          state width is STATE_DIM + oracle_dim, or STATE_DIM + MATCH_SCORES_DIM for HEAD_MATCH:
          hidden_layers layers of (Linear, ReLU), width wide, then one Linear to the head's
          outputs with no activation.
        """
        super().__init__()
        # A misspelt head would otherwise match neither branch of forward and fail later, or not
        # at all; it is refused here instead.
        if head not in HEAD_OUTPUTS:
            raise ValueError(f"head must be one of {list(HEAD_OUTPUTS)}, got {head!r}")
        self.head = head

        # A blend given to another head would be ignored without a word, and the arm would train as
        # a plain net. The oracle block and the match scores would both claim the end of the state.
        if head == HEAD_MATCH:
            if match_blend is None or len(match_blend) != MATCH_OUTPUTS:
                raise ValueError(f"the match head needs {MATCH_OUTPUTS} blend weights, got {match_blend!r}")
            if oracle_dim != 0:
                raise ValueError("the match head cannot be used with an oracle input")
            match_scores_dim = MATCH_SCORES_DIM
            # A buffer moves to the GPU with the net but is not a weight, so training never changes
            # it. persistent=False keeps it out of the saved weights: the run's config holds it.
            blend_weights = torch.tensor(match_blend, dtype=torch.float32)  # [3]
            self.register_buffer("match_blend", blend_weights, persistent=False)
        else:
            if match_blend is not None:
                raise ValueError(f"only the match head takes a blend, got head {head!r}")
            match_scores_dim = 0

        # The parts are created in a fixed order: the LSTM, then the MLP front to back. Each new
        # layer draws its starting weights from torch's one random stream, so a different order
        # would give the control different starting weights under the same seed.
        # batch_first: the batch is the first axis, [B, H, MOVE_DIM], as collate_decisions gives.
        self.history_lstm = nn.LSTM(MOVE_DIM, history_hidden, batch_first=True)

        # The MLP reads [history summary ; state ; action] joined end to end. Only the first
        # layer reads the joined input; every later layer reads the one before it.
        layers = []
        # An oracle arm's state carries the oracle block after the plain state, and a match arm's
        # carries the match scores there. With both widths 0 the first layer has the control's
        # shape and so its starting weights.
        state_width = STATE_DIM + oracle_dim + match_scores_dim
        layer_input_dim = history_hidden + state_width + ACTION_DIM
        for _ in range(hidden_layers):
            layers.append(nn.Linear(layer_input_dim, width))
            layers.append(nn.ReLU())
            layer_input_dim = width
        # The last layer is created last for every head, so the layers before it draw the same
        # starting weights, and QNet() draws exactly the control's.
        layers.append(nn.Linear(width, HEAD_OUTPUTS[head]))
        self.mlp = nn.Sequential(*layers)

    def summarize_history(self, history, history_mask):
        """
        Summarizes each decision's recent moves as one vector z (spec part 2, equations 1-2).
        history: float32 [B, H, MOVE_DIM], oldest move first, padded at the front.
        history_mask: bool [B, H], True for real moves.
        Returns z, float32 [B, history_hidden]. With H = 0 (the no-history arm) z is all 0.
        """
        # No rows (window 0): the LSTM's memory starts at 0 and, reading nothing, stays there, so
        # z is 0. The LSTM is skipped because it refuses a sequence of length 0. Running it on a
        # row of zeros instead would not give 0: its biases would leak a learned constant into z.
        # The LSTM's weights then get no gradient, by design.
        batch_size, num_rows, _ = history.shape
        if num_rows == 0:
            return history.new_zeros(batch_size, self.history_lstm.hidden_size)

        # Equation 1: a padded row is multiplied by 0 and a real row by 1, so whatever a padded
        # row holds cannot reach the LSTM. The new last axis lets [B, H] scale each row's values.
        masked_history = history * history_mask.unsqueeze(-1)

        # Equation 2: the LSTM reads the rows oldest to latest, updating its memory at each one.
        # No initial state is passed, so the memory starts at zero. It steps over padded rows too,
        # so z depends on how many there are, never on their content.
        step_outputs, _ = self.history_lstm(masked_history)  # [B, H, history_hidden]

        # Padding is at the front, so the last step is always the latest real move.
        return step_outputs[:, -1, :]

    def head_outputs(self, state, history, history_mask, actions):
        """
        The MLP's raw output for every candidate action of every decision (spec part 3,
        equations 3-4). forward turns it into Q; the classifier's learner reads it as logits.
        state: float32 [B, S]: STATE_DIM wide, then the oracle block or the match scores
          (MATCH_SCORES_DIM) if this net reads one.
        history: float32 [B, H, MOVE_DIM]. history_mask: bool [B, H], True for real moves.
        actions: float32 [B, K, ACTION_DIM], padded at the back.
        Returns float32 [B, K, 1] for HEAD_MSE; [B, K, PLACEMENT_CLASSES] for HEAD_CLASSIFIER, the
          placement logits in the order CLASS_NEITHER, CLASS_SECOND, CLASS_FIRST; or
          [B, K, MATCH_OUTPUTS] for HEAD_MATCH, in the order OUTPUT_POINTS, OUTPUT_ELO, OUTPUT_WIN.
          Padded slots hold whatever the MLP gives for a zero action; callers mask them.
        """
        history_summary = self.summarize_history(history, history_mask)  # [B, history_hidden]

        # A decision has one history summary and one state, but the MLP needs them beside each
        # action. The new middle axis is stretched to K; expand reads the same memory K times
        # and copies nothing.
        num_actions = actions.shape[1]
        summary_per_action = history_summary.unsqueeze(1).expand(-1, num_actions, -1)
        state_per_action = state.unsqueeze(1).expand(-1, num_actions, -1)

        # Equation 3: join end to end, in the order the first MLP layer expects.
        joined = torch.cat([summary_per_action, state_per_action, actions], dim=-1)

        # Equation 4: Linear layers work on the last axis, so one call scores all B x K rows.
        return self.mlp(joined)

    def forward(self, state, history, history_mask, actions, action_mask):
        """
        Scores every candidate action of every decision with Q, for any head.
        Takes head_outputs' inputs, plus action_mask: bool [B, K], True for real actions.
        Returns Q, float32 [B, K]. Q[b, k] is the predicted final score if decision b plays its
        action k; for the match head, the blend of its three predictions. A padded slot holds
        exactly 0, which is not a score: code that picks the best action must apply action_mask
        itself.
        """
        outputs = self.head_outputs(state, history, history_mask, actions)

        if self.head == HEAD_MSE:
            # The one output is Q itself.
            q_values = outputs.squeeze(-1)  # [B, K, 1] -> [B, K]
        elif self.head == HEAD_MATCH:
            # Each prediction times its weight, added up. Blending here means the code that picks
            # the best action still sees one number per action.
            q_values = (outputs * self.match_blend).sum(dim=-1)  # [B, K, 3] * [3] -> [B, K]
        else:
            # Spec part 18: softmax turns the three logits into placement probabilities that sum
            # to 1, and Q is the score they imply on average: 2 * P(1st) + 1 * P(2nd) + 0.
            probabilities = torch.softmax(outputs, dim=-1)  # [B, K, 3]
            q_values = (
                CLASS_FIRST * probabilities[..., CLASS_FIRST]
                + CLASS_SECOND * probabilities[..., CLASS_SECOND]
            )  # [B, K]
        return q_values * action_mask


def load_plain_weights(match_net, plain_net):
    """
    Copies a trained plain net into a match net, in place, so that the match net starts with the
    plain net's play whatever the match scores are (specialist_arms, step 3 spec, part 5).
    match_net: QNet with HEAD_MATCH. plain_net: QNet with HEAD_MSE and no oracle input, of the same
      width, depth and history size.
    Afterwards, for every action: points output = the plain net's Q; Elo and win outputs = that Q
    minus MEAN_POINTS.
    """
    if match_net.head != HEAD_MATCH or plain_net.head != HEAD_MSE:
        raise ValueError(f"need a match net and a plain net, got {match_net.head!r} and {plain_net.head!r}")
    if len(match_net.mlp) != len(plain_net.mlp):
        raise ValueError("the two nets have different numbers of layers")

    # Only the first and last MLP layers differ in shape. load_state_dict refuses a wrong shape.
    match_net.history_lstm.load_state_dict(plain_net.history_lstm.state_dict())
    for layer_index in range(1, len(plain_net.mlp) - 1):
        match_net.mlp[layer_index].load_state_dict(plain_net.mlp[layer_index].state_dict())

    # The first layer has one weight column per input number:
    #   plain net: [history summary ; state ; action]
    #   match net: [history summary ; state ; match scores ; action]
    # so the action columns move right by MATCH_SCORES_DIM.
    plain_first = plain_net.mlp[0]
    match_first = match_net.mlp[0]
    scores_start = plain_net.history_lstm.hidden_size + STATE_DIM
    scores_end = scores_start + MATCH_SCORES_DIM

    plain_last = plain_net.mlp[-1]
    match_last = match_net.mlp[-1]
    with torch.no_grad():
        match_first.weight[:, :scores_start] = plain_first.weight[:, :scores_start]
        # Zero weights: the scores change nothing at the start. Training can still move these
        # weights, because their gradient depends on the inputs and not on the weights.
        match_first.weight[:, scores_start:scores_end] = 0.0
        match_first.weight[:, scores_end:] = plain_first.weight[:, scores_start:]
        match_first.bias.copy_(plain_first.bias)

        # The last layer has one weight row and one bias per output. A move that is good for points
        # is usually good for Elo and winning too, so all three start as the points output.
        for output_index in range(MATCH_OUTPUTS):
            match_last.weight[output_index] = plain_last.weight[0]
            match_last.bias[output_index] = plain_last.bias[0]
        # The same shift for every action: the level becomes right and the ranking stays.
        match_last.bias[OUTPUT_ELO] -= MEAN_POINTS
        match_last.bias[OUTPUT_WIN] -= MEAN_POINTS


def q_loss(q_values, taken_index, returns):
    """
    Mean squared error between the taken action's Q and the hand's real return (spec part 4,
    equation 5).
    q_values: float32 [B, K] from QNet.forward.
    taken_index: int64 [B], the column of the action each decision played. It is always a real
      action, never a padded slot, so no action mask is needed here.
    returns: float32 [B], the hand's final score for the seat that decided (0, 1 or 2).
    Returns a scalar tensor: the squared error, averaged over the B decisions.
    """
    # gather reads one column per row: row b gives q_values[b, taken_index[b]]. It needs the
    # index to have as many axes as q_values, so [B] becomes [B, 1] and the result goes back
    # to [B].
    taken_q = q_values.gather(1, taken_index.unsqueeze(1)).squeeze(1)

    # Only the taken Q enters the loss, so the other K - 1 values of a row get no gradient from
    # this decision. mse_loss subtracts, squares and takes the mean over the batch.
    return nn.functional.mse_loss(taken_q, returns)


def hl_gauss_labels(returns):
    """
    The smoothed placement label for each return (spec part 18; Farebrother 2024 eq. 3.3).
    returns: float32 [B], each decision's final score (0, 1 or 2).
    Returns float32 [B, PLACEMENT_CLASSES]: per decision, the share of a normal curve centred on
      its return (width HL_GAUSS_SIGMA) that falls in each class's bin, rescaled to sum to 1.
      A return of 2 gives about [0.030, 0.308, 0.663] (neither, 2nd, 1st).
    """
    edges = torch.tensor(CLASS_EDGES, dtype=returns.dtype, device=returns.device)  # [4]

    # The normal curve's cumulative probability at every edge: ndtr is the standard normal CDF,
    # so each edge is first measured in sigmas from the return. [B, 1] against [4] gives [B, 4].
    edge_cdf = torch.special.ndtr((edges - returns.unsqueeze(1)) / HL_GAUSS_SIGMA)

    # A bin's share is the rise in the CDF between its two edges. The tails beyond the outer
    # edges fall in no bin, so the shares are divided by their total, which is what lies
    # between the outer edges, to make each row sum to 1.
    bin_mass = edge_cdf[:, 1:] - edge_cdf[:, :-1]  # [B, 3]
    inside_mass = edge_cdf[:, -1:] - edge_cdf[:, :1]  # [B, 1]
    return bin_mass / inside_mass


def placement_loss(logits, taken_index, returns):
    """
    Cross-entropy between the taken action's placement probabilities and its HL-Gauss label
    (spec part 18, eq. 5'); the classifier head's replacement for q_loss.
    logits: float32 [B, K, PLACEMENT_CLASSES] from QNet.head_outputs on a classifier net.
    taken_index: int64 [B], the column of the action each decision played (a real action).
    returns: float32 [B], the hand's final score for the seat that decided (0, 1 or 2).
    Returns a scalar tensor: the cross-entropy, averaged over the B decisions. Its lowest value
    is the labels' mean entropy, not 0, since a smoothed label is never one class.
    """
    # gather needs an index with as many axes as logits: [B] becomes [B, 1, 3], the same column
    # for all three classes, and the result [B, 1, 3] goes back to [B, 3].
    index = taken_index.view(-1, 1, 1).expand(-1, 1, PLACEMENT_CLASSES)
    taken_logits = logits.gather(1, index).squeeze(1)

    # With probabilities as targets, cross_entropy takes softmax of the logits itself and sums
    # -label * log(probability) over the three classes, then averages over the batch. Only the
    # taken action's logits enter, so the other K - 1 actions get no gradient (as in eq. 5).
    labels = hl_gauss_labels(returns)
    return nn.functional.cross_entropy(taken_logits, labels)


def match_loss(outputs, taken_index, targets, win_loss_weight=DEFAULT_WIN_LOSS_WEIGHT):
    """
    The match head's loss: the squared errors of its three outputs at the played action, added
    (specialist_arms, step 3, spec part 4).
    outputs: float32 [B, K, MATCH_OUTPUTS] from QNet.head_outputs on a match net.
    taken_index: int64 [B], the column of the action each decision played (a real action).
    targets: float32 [B, MATCH_OUTPUTS], what the hand really gave the seat that decided: its
      points, its Elo change and its win change, in the order of the outputs.
    win_loss_weight: float, how much the win error counts; points and Elo count 1.
    Returns a scalar tensor: the weighted sum of the three errors, averaged over the B decisions.
    """
    # The same column is read from all three outputs, as in placement_loss: [B] becomes [B, 1, 3]
    # for gather, and the result [B, 1, 3] goes back to [B, 3].
    index = taken_index.view(-1, 1, 1).expand(-1, 1, MATCH_OUTPUTS)
    taken_outputs = outputs.gather(1, index).squeeze(1)

    # The weight scales how hard win's error pulls on the layers the outputs share. It does not
    # change what the win output is asked to predict. The blend that picks moves is not used here.
    output_weights = torch.ones(MATCH_OUTPUTS, dtype=targets.dtype, device=targets.device)
    output_weights[OUTPUT_WIN] = win_loss_weight

    # Added over the outputs, then averaged over the batch. mse_loss would average over the
    # outputs too, which makes every update a third as strong.
    squared_errors = (taken_outputs - targets) ** 2  # [B, 3]
    return (squared_errors * output_weights).sum(dim=1).mean()


def no_learning_loss(returns, win_loss_weight=DEFAULT_WIN_LOSS_WEIGHT):
    """
    The squared-error loss of a net that has learned nothing about single hands (spec part 13).
    returns: float32 [B] for a net with one target, or [B, MATCH_OUTPUTS] for a match net.
    win_loss_weight: float, the same weight match_loss used; not read for [B] returns.
    Returns a float.
    """
    # Such a net can do no better than answer the batch's mean every time, and the mean squared
    # error of that answer is the variance. Dividing by B, not B - 1 (correction=0), is what makes
    # the two equal. dim=0 keeps a match net's three targets apart: each has its own mean.
    variances = returns.var(dim=0, correction=0)  # scalar, or [3] for a match net

    # A match net's loss adds its three errors, so its three variances are weighted and added.
    if returns.dim() == 2:
        variances[OUTPUT_WIN] = win_loss_weight * variances[OUTPUT_WIN]
    return float(variances.sum())
