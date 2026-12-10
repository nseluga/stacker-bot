"""
Hand outcomes of a move under re-dealt hidden cards (stage plan `specialist_levers`, stage 1).

At a real decision the game state knows every hand, but the seat to act knows only its own hand,
the cards played and how many cards each rival holds. To ask "what happens after this move" the
way the seat would have to, each rollout first re-deals what the seat cannot see: the rivals'
hands and the aside are pooled, shuffled and dealt back with every rival keeping its card count.
Everything public (table, passes, finish order, turn, history) stays as it is.
"""

import copy
from collections import Counter

from stacker.game import apply_action, legal_actions, observe


def redeal_rivals(state, seat, rng):
    """
    A copy of the state with the cards `seat` cannot see shuffled among the rivals and the aside.
    state: HandState of a real game in progress. Not changed.
    seat: the seat whose view is kept; its own hand is copied unchanged.
    rng: random.Random the caller owns, so one seed replays the same re-deal.
    Returns a new HandState. Each rival keeps its card count and the aside its size; only which
    unseen card sits where changes.

    The opening card needs no care: it is set only before the hand's first play, which the
    leader makes, so a seat acting while it is set is the leader and holds it in its own hand.
    """
    new_state = copy.deepcopy(state)

    # Pool every card the seat cannot see, noting how many each rival and the aside hold.
    pooled_cards = []
    rival_seats = []
    for other_seat in range(len(new_state.hands)):
        if other_seat != seat:
            rival_seats.append(other_seat)
            pooled_cards.extend(new_state.hands[other_seat])
    pooled_cards.extend(new_state.aside)
    rng.shuffle(pooled_cards)

    # Deal the shuffled pool back in the same sizes: rivals in seat order, then the aside.
    # Hands are kept sorted lowest first, as the deal leaves them.
    position = 0
    for other_seat in rival_seats:
        count = len(new_state.hands[other_seat])
        new_hand = pooled_cards[position:position + count]
        new_hand.sort()
        new_state.hands[other_seat] = new_hand
        position = position + count
    new_state.aside = pooled_cards[position:]
    return new_state


def finish_order_counts(state, trace, move, seat_agents, rng, rollouts):
    """
    How often each (first out, second out) pair ends the hand after the seat to act plays `move`.
    state: HandState at the decision, seat to act = state.turn. Not changed.
    trace: list of (seat, action) played so far this hand; the agents read it as the history.
    move: one of legal_actions(state).
    seat_agents: seat_agents[seat](observation, actions, rng) -> action, for every seat.
    rng: random.Random the caller owns; it drives the re-deals and the agents.
    rollouts: number of re-deals to play out.
    Returns a Counter: (first seat, second seat) -> rollouts that ended that way; counts sum to
    `rollouts`. The hand ends when the 2nd seat goes out, so these two seats fix every score.

    How: each rollout re-deals what the acting seat cannot see, plays the move, then runs the
    hand loop to its end with every seat acting from its own observation, carrying the real
    history on (as decision_table.move_playout_values does, since the net reads the history).
    """
    acting_seat = state.turn
    counts = Counter()
    for rollout_index in range(rollouts):
        branch_state = redeal_rivals(state, acting_seat, rng)
        branch_trace = list(trace)
        branch_trace.append((acting_seat, move))
        apply_action(branch_state, move)

        # The hand loop: whoever is to act picks from its own view until the 2nd seat is out.
        while branch_state.turn is not None:
            branch_actions = legal_actions(branch_state)
            branch_observation = observe(branch_state, branch_trace)
            branch_action = seat_agents[branch_state.turn](branch_observation, branch_actions, rng)
            branch_trace.append((branch_state.turn, branch_action))
            apply_action(branch_state, branch_action)

        first_seat = branch_state.finish_order[0]
        second_seat = branch_state.finish_order[1]
        counts[(first_seat, second_seat)] = counts[(first_seat, second_seat)] + 1
    return counts
