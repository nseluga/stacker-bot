"""
The weighted-guess ceiling (stage plan `specialist_levers`, stage 2c piece 12; decision log
2026-12-12, "Pre-registered: reading rule for the weighted-guess ceiling").

How good can a guess about the rivals' hands get? The weighted guess is the best one possible
when the rivals' policy is known exactly: sample deals that fit everything the deciding seat has
seen, weight each by the product of the field's odds of every move the rivals actually made in it
(Policy Inference, Rebstock et al. 2019 §III), and read each card's owner odds as the weighted
share of deals that put it there. The field here is noisy_specialist at epsilon 0.25, the field
the honest search curve was run against, so the ceiling is generous: real opponents are never
known this well.

field_game_decisions (piece 12b) plays the games the ceiling is read on and snapshots every turn
with a choice. guess_log_likelihood (piece 12c-1) scores one guessed deal by how well it explains
the rivals' moves.
"""

import math
import random

from oracle_arms.cheating_search import field_move_probabilities, noisy_specialist

from stacker.cards import CONFIGS, deal_from_order, find_opening
from stacker.encode import STATE_UNSEEN, encode_decision
from stacker.game import PASS, HandState, apply_action, legal_actions, observe
from stacker.oracle import NOT_UNSEEN, owner_labels

FOUR_PLAYERS = 4
# The field's noise level: the honest search curve was run against epsilon 0.25 (piece 9).
FIELD_EPSILON = 0.25
# The game rng's label for these games, so a deal replays the same game and never shares draws
# with the self-field (label 0) or the search runs' games.
FIELD_GAME_LABEL = "weighted-guess-field"
# A turn with one legal move is forced: the seat does not choose, so it gives no snapshot.
MIN_CHOICES = 2
# The log-likelihood of a guess that cannot have produced the moves seen: weight exactly 0.
IMPOSSIBLE = -math.inf


def field_game_decisions(net, history_window, deck_order, deal_index, seed, epsilon):
    """
    Plays one dev game with noisy_specialist(net, history_window, epsilon) in all four seats, so
    every seat's rivals are exactly the field, and snapshots each turn with a choice.
    net, history_window: as dmc.load_checkpoint_net returns them.
    deck_order, deal_index, seed: the dev deal, as select_deals gives it.
    Returns a list of dicts, one per turn with at least MIN_CHOICES legal moves, in play order:
      seat: int, the acting seat;
      trace: list of (seat, action), every move before this turn (the public history);
      labels: int64 numpy [CARD_GRID_SIZE] from owner_labels, the true owner of each unseen card;
      cards_left: list of ints, cards held per owner label (rivals in label order, then the aside).
    Raises AssertionError if the labelled cells are not exactly the cells the seat cannot see.
    """
    field_agent = noisy_specialist(net, history_window, epsilon)

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    game_rng = random.Random(f"{seed}:{deal_index}:{FIELD_GAME_LABEL}")

    snapshots = []
    trace = []
    while state.turn is not None:
        acting_seat = state.turn
        actions = legal_actions(state)
        observation = observe(state, trace)

        # The snapshot is taken before the move is chosen or applied, so its trace and labels
        # describe the moment the seat decides.
        if len(actions) >= MIN_CHOICES:
            labels = owner_labels(state, acting_seat)

            # Self-check: the labelled cells are exactly the cells this seat's view marks unseen.
            encoded_state, unused_history, unused_mask, unused_actions = encode_decision(
                observation, actions, history_window)
            unseen_cells = encoded_state[STATE_UNSEEN] == 1.0
            assert (labels != NOT_UNSEEN).tolist() == unseen_cells.tolist()

            # Rival label j is the seat j + 1 places after the acting seat; the aside comes last.
            cards_left = []
            for rival_label in range(FOUR_PLAYERS - 1):
                rival_seat = (acting_seat + rival_label + 1) % FOUR_PLAYERS
                cards_left.append(len(state.hands[rival_seat]))
            cards_left.append(len(state.aside))

            snapshots.append({
                "seat": acting_seat,
                "trace": list(trace),
                "labels": labels,
                "cards_left": cards_left,
            })

        # The real game goes on with the field's move, drawn from the game rng.
        action = field_agent(observation, actions, game_rng)
        trace.append((acting_seat, action))
        apply_action(state, action)
    return snapshots


def guess_log_likelihood(net, history_window, guess, trace, deciding_seat, epsilon):
    """
    How well one guessed deal explains the rivals' moves: the log of the chance that the field,
    holding the guessed cards, would have made every rival move in the trace.
    net, history_window: the field's net, as dmc.load_checkpoint_net returns them.
    guess: HandState at the decision, with the deciding seat's real hand and guessed rival hands
      and aside (e.g. from partial_redeal). Not changed.
    trace: list of (seat, action), every move before the decision, in play order.
    deciding_seat: the seat whose view the guess fits; its own moves are skipped.
    epsilon: the field's noise level.
    Returns a float: the sum of log field odds over the rival moves, or IMPOSSIBLE when the guess
    cannot have produced the trace.

    The deciding seat's own moves are skipped because its hand is the same in every guess, so they
    multiply every guess's weight by the same factor, which cancels when weights are scaled to sum
    to 1. Logs are summed rather than odds multiplied, since a product of dozens of odds rounds to 0.
    """
    # Rebuild the guessed deal: each seat's start hand is what it holds now plus what it played.
    # Played cards are public and never in the guessed pool, so no card is counted twice.
    start_hands = []
    for seat in range(len(guess.hands)):
        start_hands.append(list(guess.hands[seat]))
    for seat, action in trace:
        if action != PASS:
            start_hands[seat].extend(action.cards)
    for hand in start_hands:
        hand.sort()

    # The guessed deal picks its own leader and opening card; the replay below rejects the guess
    # if they differ from the real game (wrong seat to act, or a first play that is now illegal).
    leader_seat, opening_card = find_opening(start_hands)
    state = HandState(start_hands, guess.num_decks, leader_seat, opening_card, guess.aside)

    log_likelihood = 0.0
    history = []
    for seat, action in trace:
        if state.turn != seat:
            return IMPOSSIBLE

        if seat != deciding_seat:
            actions = legal_actions(state)
            if action not in actions:
                return IMPOSSIBLE
            observation = observe(state, history)
            probabilities = field_move_probabilities(net, history_window, observation, actions, epsilon)
            move_probability = probabilities[actions.index(action)]
            # The field never plays a move below its top 3, so such a move rules the guess out.
            if move_probability == 0.0:
                return IMPOSSIBLE
            log_likelihood = log_likelihood + math.log(move_probability)

        history.append((seat, action))
        apply_action(state, action)
    return log_likelihood
