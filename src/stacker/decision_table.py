"""
The decision table for the `specialist_analysis` stage: one flat row per decision an agent makes.

Stage plan `specialist_analysis`, stage 1. Each row records who acted and when, the public
position they faced (cards left per seat, lead or follow, passes this round, how many legal
moves), what they chose and its pattern, and for a net seat the Q it gave every legal move.
Later stages group and filter these rows (by phase, lead or follow, legal-move count, pattern)
to see what the nets like to play and how honest their Q is. Diagnostic only: dev deals, no claims.
"""

import random

import torch

from stacker.cards import CONFIGS, deal_from_order
from stacker.encode import encode_decision
from stacker.game import PASS, HandState, play_out
from stacker.net import collate_decisions

# The pattern kind written for a pass, so every row has a kind and passes can be counted with plays.
PASS_KIND = "pass"


def net_q_values(net, history_window, observation, actions):
    """
    The net's Q for every legal action of one decision: its predicted final points for the
    acting seat if that action is played.
    net, history_window: as dmc.load_checkpoint_net returns them.
    observation, actions: as play_out passes them to an agent.
    Returns a list of K floats, entry i scoring actions[i].
    Encoded the same way dmc.checkpoint_agent encodes a decision, so the argmax here is the move
    that agent plays. Unlike that agent, a forced turn (K = 1) is scored too, so the table
    has the net's value estimate at every position.
    """
    decision = encode_decision(observation, actions, history_window)
    # A batch of one decision has no padded action rows, so every output is a real action's Q.
    batch = collate_decisions([decision])
    # no_grad: scoring never trains, so torch keeps no record for gradients.
    with torch.no_grad():
        q_values = net(*batch)  # [1, K]
    return q_values[0].tolist()


def decision_row(deal_index, observation, actions, chosen_index, q_values=None):
    """
    Turns one decision into one flat table row (a dict).
    deal_index: which dev deal the hand came from.
    observation: the game.Observation the acting seat saw.
    actions: the legal actions it chose from, in the order the agent was given them.
    chosen_index: index into actions of the action it played.
    q_values: for a net seat, one Q per action in the same order; None for any other agent.
    Final points are not known yet at this point; play_deal_recording_decisions adds them.
    """
    chosen_action = actions[chosen_index]

    # Count the seats that have passed this round (a pass locks the seat until the round ends).
    passed_seats = 0
    for has_passed in observation.passed:
        if has_passed:
            passed_seats += 1

    row = {
        "deal": deal_index,
        "seat": observation.seat,
        # The history holds every move so far this hand, so its length is this move's index.
        "turn_index": len(observation.history),
        "own_cards_left": observation.cards_left[observation.seat],
        # Nothing on the table means this seat leads the round; otherwise it must beat the table.
        "leading": observation.table is None,
        "passed_seats": passed_seats,
        "legal_moves": len(actions),
        "forced": len(actions) == 1,
    }

    # Cards left in absolute seat order; a view relative to the acting seat can be derived later.
    for seat, count in enumerate(observation.cards_left):
        row[f"cards_left_{seat}"] = count

    # The chosen action and its shape. A play already carries its Pattern from the engine, so
    # nothing is classified again; a pass is the PASS string and has no pattern.
    if chosen_action == PASS:
        row["action"] = PASS
        row["kind"] = PASS_KIND
        row["group_size"] = None
        row["num_ranks"] = None
        row["num_cards"] = 0
    else:
        card_names = []
        for card in chosen_action.cards:
            card_names.append(str(card))
        row["action"] = " ".join(card_names)
        row["kind"] = chosen_action.pattern.kind
        row["group_size"] = chosen_action.pattern.group_size
        row["num_ranks"] = chosen_action.pattern.num_ranks
        row["num_cards"] = len(chosen_action.cards)

    # Q fields: blank for a seat without a net.
    row["q_values"] = None
    row["chosen_q"] = None
    row["best_q"] = None
    row["q_gap"] = None
    if q_values is not None:
        row["q_values"] = list(q_values)
        row["chosen_q"] = q_values[chosen_index]
        # Highest first, so the first two entries are the net's top-1 and top-2 scores.
        ranked_q = sorted(q_values, reverse=True)
        row["best_q"] = ranked_q[0]
        # The gap says how close a call the net thought it was; it needs at least two moves.
        if len(ranked_q) >= 2:
            row["q_gap"] = ranked_q[0] - ranked_q[1]

    return row


def play_deal_recording_decisions(deck_order, deal_index, num_players, agent, q_scorer, seed):
    """
    Plays one deal once with the same agent in every seat, recording a table row per decision.
    deck_order: list of Cards, the deal (a dev shuffle from evaluate_agents.select_deals).
    deal_index: its index in the deal list; goes in each row and names the agent rng.
    agent: agent(observation, actions, rng) -> one of actions; it alone decides every move.
    q_scorer: q_scorer(observation, actions) -> one Q per action (net_q_values with the net bound),
      or None for an agent without a net. It only records; it never changes a move.
    seed: the run seed; with deal_index it names the agent rng.
    Returns (rows, seat_points): rows in play order, each with final_points for its own seat;
      seat_points as play_out returns them.
    With one agent in all seats the four seat rotations would replay the same game, so one play
    covers every seat. The agent rng is evaluate.rotation_scores' rotation-0 rng, so this is the
    same game evaluation plays.
    """
    num_decks = CONFIGS[num_players].num_decks
    dealt = deal_from_order(deck_order, num_players)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    agent_rng = random.Random(f"{seed}:{deal_index}:0")

    rows = []

    # Stands in for the agent in every seat: the real agent chooses, then the decision is
    # recorded. Q is scored after the choice, so scoring cannot touch the rng the agent uses.
    def recording_agent(observation, actions, rng):
        action = agent(observation, actions, rng)
        q_values = None
        if q_scorer is not None:
            q_values = q_scorer(observation, actions)
        rows.append(decision_row(deal_index, observation, actions, actions.index(action), q_values))
        return action

    seats = []
    for _seat in range(num_players):
        seats.append(recording_agent)
    _trace, seat_points = play_out(state, seats, agent_rng)

    # Points are known only once the hand ends; each row gets its own seat's.
    for row in rows:
        row["final_points"] = seat_points[row["seat"]]
    return rows, seat_points
