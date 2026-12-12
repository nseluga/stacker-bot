"""
The cheating search player (stage plan `specialist_levers`, stage 2c, piece 8; decision log
2026-12-11).

Piece 7 showed that knowing every hand sharpens the specialist's value estimate but not its play.
This player asks what the same knowledge is worth to a player that plans with it. At each turn
with a choice it takes the specialist's top moves by Q, plays the rest of the hand out after each
one from the true cards, with the specialist in every seat, and keeps the move whose playout
scored its seat the most points. This is perfect-information Monte Carlo search (Long et al.
2010) with the net as the playout policy. The net plays greedily, so with every hand visible a
playout is deterministic and one per move is enough.

Its gain over the plain specialist is an upper bound on what a search over guessed hands
(belief_search) could gain with the same moves and playout policy.
"""

import copy
import random

from stacker.decision_table import net_q_values
from stacker.dmc import checkpoint_agent
from stacker.game import apply_action, legal_actions, observe, points

# How many of the specialist's best moves by Q the search tries.
DEFAULT_TOP_MOVES = 3
# The playout agents' rng: the specialist plays greedily, so its draws never change a move.
PLAYOUT_SEED = 0
# The noisy field's off-top moves: Q ranks 2 and 3 (indices 1 and 2 of the ranking).
NOISY_RANKS = (1, 2)


def ranked_move_indices(net, history_window, observation, actions):
    """
    Indices into actions, highest Q first. Equal Q keeps the lower index first, as the
    specialist's argmax does, so ranking[0] is always the specialist's own move.
    """
    q_values = net_q_values(net, history_window, observation, actions)
    return sorted(range(len(actions)), key=lambda index: (-q_values[index], index))


def noisy_specialist(net, history_window, epsilon):
    """
    A field agent: the specialist, except on a turn with a choice it plays its 2nd or 3rd best move
    by Q (each equally likely, of those that exist) with probability epsilon. A stand-in for an
    opponent the search's greedy playouts do not predict exactly (decision log 2026-12-11).
    Returns agent(observation, actions, rng) -> one of actions. Its noise comes from the game rng:
    one draw per turn with a choice, as checkpoint_agent, plus one more when it goes off-top.
    """
    def agent(observation, actions, rng):
        if len(actions) == 1:
            return actions[0]
        ranking = ranked_move_indices(net, history_window, observation, actions)
        if rng.random() >= epsilon:
            return actions[ranking[0]]

        # Off-top: the 2nd or 3rd best move, among those this turn has.
        off_top = []
        for rank in NOISY_RANKS:
            if rank < len(ranking):
                off_top.append(ranking[rank])
        return actions[rng.choice(off_top)]

    return agent


class CheatingSearchAgent:
    """
    Plays the move, among the specialist's top_moves by Q, whose playout from the true cards
    scores the acting seat the most points. Ties go to the move with the higher Q.
    net, history_window: the specialist, as dmc.load_checkpoint_net returns them; it ranks the
      moves and plays every seat in the playouts.
    top_moves: how many moves to try; 1 plays exactly the specialist's move.
    The evaluator binds the live HandState to true_state (evaluate.bind_true_state), as it does
    for OracleCheckpointAgent. The live state is never changed; playouts run on copies.
    last_values: this turn's (action index, playout points) per tried move, in Q order; empty
      when no search ran (a forced turn, or one candidate).
    searched_turns, overrides: running counts of turns with a search, and of those where the
      played move is not the top-Q move; the run script reads them per deal.
    Called as agent(observation, actions, rng) -> one of actions.
    """

    needs_true_state = True

    def __init__(self, net, history_window, top_moves=DEFAULT_TOP_MOVES):
        self.net = net
        self.history_window = history_window
        self.top_moves = top_moves
        self.true_state = None
        self.last_values = []
        self.searched_turns = 0
        self.overrides = 0

    def playout_points(self, observation, move):
        """
        The acting seat's points when it plays `move` and the specialist plays every seat after,
        all from the true cards. observation: the acting seat's Observation (its history is the
        hand's trace so far). Returns 0, 1 or 2.
        """
        branch_state = copy.deepcopy(self.true_state)
        branch_trace = list(observation.history)
        branch_trace.append((observation.seat, move))
        apply_action(branch_state, move)
        playout_rng = random.Random(PLAYOUT_SEED)

        # The hand loop of game.play_out, carrying the real history on, since the net reads it.
        while branch_state.turn is not None:
            branch_actions = legal_actions(branch_state)
            branch_observation = observe(branch_state, branch_trace)
            branch_action = checkpoint_agent(
                self.net, self.history_window, branch_observation, branch_actions, playout_rng
            )
            branch_trace.append((branch_state.turn, branch_action))
            apply_action(branch_state, branch_action)
        return points(branch_state)[observation.seat]

    def __call__(self, observation, actions, rng):
        if self.true_state is None:
            raise ValueError("a cheating search agent was called before a hand was bound to it")
        # Cleared first, so a forced turn never shows the last turn's values.
        self.last_values = []
        # A forced turn has nothing to search.
        if len(actions) == 1:
            return actions[0]
        # checkpoint_agent draws one number on a turn with a choice; drawing it here too keeps the
        # game rng in step, so a duplicate deal replays the same for every other seat.
        rng.random()

        ranked = ranked_move_indices(self.net, self.history_window, observation, actions)
        candidates = ranked[:self.top_moves]
        # One candidate leaves nothing to compare: the specialist's own move.
        if len(candidates) == 1:
            return actions[candidates[0]]

        # One playout per candidate. Strictly greater replaces, so a tie keeps the higher-Q move.
        best_index = candidates[0]
        best_points = None
        for index in candidates:
            move_points = self.playout_points(observation, actions[index])
            self.last_values.append((index, move_points))
            if best_points is None or move_points > best_points:
                best_index = index
                best_points = move_points

        self.searched_turns += 1
        if best_index != candidates[0]:
            self.overrides += 1
        return actions[best_index]
