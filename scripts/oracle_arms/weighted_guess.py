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
the rivals' moves. weighted_owner_odds (piece 12c-2) turns K such guesses into owner odds per
card, with the effective sample size (ESS) that says how many guesses the answer really rests on.
"""

import math
import random

import numpy as np

from oracle_arms.cheating_search import field_move_probabilities, noisy_specialist, partial_redeal

from stacker.cards import CONFIGS, deal_from_order, find_opening
from stacker.encode import CARD_GRID_SIZE, STATE_UNSEEN, encode_decision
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
# keep_true 0 in partial_redeal: a uniform guess among the deals that fit the card counts.
UNIFORM_GUESS = 0.0
# ESS recorded when every guess is ruled out and the odds fall back to the card-count floor.
NO_EFFECTIVE_GUESSES = 0.0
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


def weighted_owner_odds(net, history_window, state, trace, deciding_seat, epsilon, samples, rng):
    """
    The weighted guess: owner odds for every card the deciding seat cannot see (Rebstock et al.
    2019, Alg. 1, with ESS added). Draws `samples` uniform guesses that fit the card counts,
    weights each by how well it explains the rivals' moves, and reads each card's odds of sitting
    with each owner as the weighted share of guesses that put it there.
    net, history_window: the field's net. epsilon: the field's noise level.
    state: HandState at the decision (the real game); not changed. Only the deciding seat's view of
      it reaches the odds: each guess re-deals every card that seat cannot see.
    trace: list of (seat, action), every move before the decision.
    deciding_seat: the seat to act. samples: K, the number of guesses. rng: random.Random.
    Returns (odds, ess):
      odds: float64 [CARD_GRID_SIZE, num_players]; row c is card cell c laid out as owner_labels,
        column j the odds that owner label j holds it (rivals, then the aside). Rows of cards the
        seat can see are all 0; rows of unseen cards sum to 1.
      ess: float, (sum of weights)^2 / sum of weights^2, in [1, K]; NO_EFFECTIVE_GUESSES when every
        guess is ruled out, in which case all guesses count equally (the card-count floor).
    """
    # Draw the guesses and score each. Each guess's labels record where it puts every unseen card.
    guess_labels = []
    log_likelihoods = []
    for unused_sample in range(samples):
        guess = partial_redeal(state, deciding_seat, UNIFORM_GUESS, rng)
        guess_labels.append(owner_labels(guess, deciding_seat))
        log_likelihoods.append(guess_log_likelihood(net, history_window, guess, trace, deciding_seat, epsilon))

    # Turn log-likelihoods into weights. Subtracting the best one first keeps exp from rounding
    # every weight to 0; it scales all weights by the same factor, which the sum to 1 removes.
    best_log_likelihood = max(log_likelihoods)
    weights = []
    if best_log_likelihood == IMPOSSIBLE:
        for unused_sample in range(samples):
            weights.append(1.0)
    else:
        for log_likelihood in log_likelihoods:
            weights.append(math.exp(log_likelihood - best_log_likelihood))
    total_weight = sum(weights)
    for index in range(samples):
        weights[index] = weights[index] / total_weight

    # Each guess adds its weight to the owner it gives each unseen card.
    odds = np.zeros((CARD_GRID_SIZE, len(state.hands)), dtype=np.float64)
    for index in range(samples):
        for cell in range(CARD_GRID_SIZE):
            owner = guess_labels[index][cell]
            if owner != NOT_UNSEEN:
                odds[cell, owner] = odds[cell, owner] + weights[index]

    # ESS: with weights summing to 1 it is 1 / sum of squared weights. Equal weights give K; one
    # guess holding all the weight gives 1.
    if best_log_likelihood == IMPOSSIBLE:
        ess = NO_EFFECTIVE_GUESSES
    else:
        sum_of_squares = 0.0
        for weight in weights:
            sum_of_squares = sum_of_squares + weight * weight
        ess = 1.0 / sum_of_squares
    return odds, ess
