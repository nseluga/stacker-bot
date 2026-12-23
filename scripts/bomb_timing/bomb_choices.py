"""
Single bomb choices (stage plan `bomb_timing`, piece B3): each time the net holds four of a kind and has a
choice, what would its best move of another kind have scored on the same deal?

This shows where a gain from holding comes from. It never decides the check: each choice is changed on
its own while the net plays the rest of the hand as usual.
"""

from bomb_timing.hold_rule import BOMBED, BROKE_UP, HELD, closest_rival_cards, move_kind
from error_tests.bomb_use import bombed_target
from error_tests.common import QUAD_SIZE, quad_ranks, top_move_index

from stacker.decision_table import replay_moves
from stacker.game import PASS, apply_action, legal_actions, observe, points

# What a bomb landed on when it opened a round instead of beating a play.
OPENED_ROUND = "nothing (it opened the round)"


def other_move_index(kinds, q_values, chosen_index):
    """
    The move to compare the chosen one with: the highest-Q move of another kind.
    kinds, q_values: one entry per legal move, from move_kind and the net. chosen_index: the move played.
    A bomb is compared with any move that is not a bomb, breaking up the four with a move that holds it,
    and holding with a bomb. Returns None when there is no such move.
    """
    chosen_kind = kinds[chosen_index]

    def is_other_kind(index):
        if chosen_kind == BOMBED:
            return kinds[index] != BOMBED
        elif chosen_kind == BROKE_UP:
            return kinds[index] == HELD
        else:
            return kinds[index] == BOMBED

    return top_move_index({"q_values": q_values}, is_other_kind)


def play_and_compare(state, seat_agents, tested_seat, q_scorer, rng):
    """
    Plays one deal to its end and tries the other kind of move at each of the tested seat's choices.
    state: the fresh HandState (changed in place). seat_agents: one agent per seat.
    q_scorer: q_scorer(observation, actions) -> the tested net's Q per action. rng: random.Random.
    Returns (seat_points, choices): the points per seat, and one dict per choice made while holding a
      four with another kind of move open: turn_index; kind (what the net did); gap (points of the other
      move minus points of the net's own, so above 0 means the net's move was worse); rival_cards (the
      closest rival's); own_other_cards (the net's cards outside the four); landed_on and
      normal_play_beats (for a bomb: what it beat, and whether a play that is no bomb was also legal).
    """
    trace = []
    choices = []
    while state.turn is not None:
        seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)
        action = seat_agents[seat](observation, actions, rng)

        if seat == tested_seat and len(actions) >= 2 and len(quad_ranks(observation.hand)) > 0:
            kinds = []
            for candidate in actions:
                kinds.append(move_kind(observation.hand, candidate))
            chosen_index = actions.index(action)
            other_index = other_move_index(kinds, q_scorer(observation, actions), chosen_index)
            if other_index is not None:
                # Both moves are finished from the same cards, history and rng. The net's own move needs
                # no playout: it scores whatever this game ends with.
                other_points = replay_moves(state, trace, [actions[other_index]], seat_agents, rng)[0]
                choice = {
                    "turn_index": len(trace),
                    "kind": kinds[chosen_index],
                    "other_points": other_points,
                    "rival_cards": closest_rival_cards(observation),
                    "own_other_cards": len(observation.hand) - QUAD_SIZE,
                    "landed_on": None,
                    "normal_play_beats": None,
                }
                if kinds[chosen_index] == BOMBED:
                    if state.table is None:
                        choice["landed_on"] = OPENED_ROUND
                    else:
                        choice["landed_on"] = bombed_target(state.table)
                    choice["normal_play_beats"] = False
                    for candidate, kind in zip(actions, kinds):
                        if candidate != PASS and kind != BOMBED:
                            choice["normal_play_beats"] = True
                choices.append(choice)

        trace.append((seat, action))
        apply_action(state, action)

    seat_points = points(state)
    for choice in choices:
        choice["gap"] = choice.pop("other_points") - seat_points[tested_seat]
    return seat_points, choices
