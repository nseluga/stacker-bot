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

Uniform guesses almost never explain mid-game moves (decision log 2026-12-12, "uniform guessing
cannot read the ceiling"), so the guesses move to Markov chain Monte Carlo (MCMC): start from one
guess and change it a little at a time, keeping changes that explain the moves about as well.
swap_unseen_cards (piece 13a) is that small change; mcmc_owner_odds (piece 13b) runs independent
chains of it and reads owner odds from where they end.

Speedup 1b (cutoff dial; decision log 2026-12-14, "two-call guess scoring"): rival_log_likelihoods scores a
guess with two batched net calls over the rival turns, split by seat; guess_log_likelihood is its sum.
Speedup 1c: proposal_log_likelihoods rescores only the rivals an MCMC swap touched.

Dial 2a (cutoff dial, decision log 2026-12-12): mcmc_guessed_deals runs the chains and returns their
endpoints as full guessed deals, so the honest search can play out on them; mcmc_owner_odds reads
owner odds from the same endpoints, so the search and the ceiling sample the same way.

Softmax plan S1 (decision log 2026-12-20): the guesser's play model is an argument, play_model:
TopThree(epsilon), the hard model above (moves outside the top 3 rule a guess out), or
Softmax(temperature), which gives every legal move chance ∝ exp(Q / temperature), so only an
illegal or out-of-turn move rules a guess out. DEFAULT_PLAY_MODEL is the hard one, so earlier runs
replay unchanged. The field that plays the games (field_game_decisions) keeps its own epsilon.

Blended-style guesser (decision log 2026-12-21, plan): BotStyles asks real bots, instead of one
net's Q values, whether they would have made each rival move. Giving every seat the same three
bots makes one blended playstyle for all rivals; giving each seat its own bot is the yardstick
that knows who sits where.
"""

import copy
import math
import random
from typing import NamedTuple

import numpy as np
import torch

from oracle_arms.cheating_search import (
    ASIDE, TopThree, cards_at, noisy_specialist, partial_redeal, play_model_log_odds,
)

from stacker.cards import CONFIGS, deal_from_order, find_opening
from stacker.encode import CARD_GRID_SIZE, STATE_UNSEEN, encode_decision
from stacker.game import PASS, HandState, apply_action, legal_actions, observe
from stacker.net import collate_decisions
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
# The guesser's play model unless a run names another: the hard model at the field's epsilon.
DEFAULT_PLAY_MODEL = TopThree(FIELD_EPSILON)
# rival_log_likelihoods scores the first FIRST_CHUNK rival turns with a choice in one net call,
# then the rest in a second. In running MCMC chains every ruled-out proposal fails the top-3
# check, never legality, and at 20 to 25 unseen cards 62 to 91% fail within the first 4 rival
# moves. 2 was fastest of 1, 2, 3, 4, 6 in the profile (decision log 2026-12-14, "two-call guess
# scoring").
FIRST_CHUNK = 2
# rival_log_likelihoods' seats_to_score for "every rival": the full score of a guess.
ALL_RIVALS = None
# The seed of a bot's own rng when BotStyles asks for its move, the same at every question.
BOT_RNG_SEED = 0


class BotStyles(NamedTuple):
    """
    A play model made of real bots (decision log 2026-12-21, blended-style guesser plan).
    seat_bots: one entry per seat, the list of bots that model that seat's play. All seats sharing
      the same bots is one blended playstyle; a single bot per seat says exactly who sits there.
      Each bot is called as agent(observation, actions, rng) -> one of actions. The deciding
      seat's entry is never read.
    slip: float in (0, 1), the chance a bot makes a move other than its own choice. Without it one
      mismatched move would rule out a whole guess, and the chains could not climb towards better
      guesses one swap at a time.
    """

    seat_bots: list
    slip: float


def bot_style_log_odds(bots, slip, observation, actions, action):
    """
    The log chance that a rival modelled by bots plays action on this turn (BotStyles).
    bots: list of agents. slip: float in (0, 1).
    observation: the rival's own view, its hand taken from the guessed deal.
    actions: its K >= 2 legal moves. action: the move it really made, one of actions.
    Returns a finite float <= 0.

    Each bot is asked for its move with these cards. A bot that picks the played move gives it
    chance 1 - slip; any other bot gives it an equal part of its slip, slip / (K - 1). The bots'
    chances are averaged, so a move that two of three bots would make scores about 2/3.
    """
    total_chance = 0.0
    for bot in bots:
        # The heuristic estimates some odds by random deals. A fresh rng with a fixed seed makes
        # its answer depend only on the position, so rescoring a guess gives the same score.
        chosen_action = bot(observation, actions, random.Random(BOT_RNG_SEED))
        if chosen_action == action:
            total_chance = total_chance + 1.0 - slip
        else:
            total_chance = total_chance + slip / (len(actions) - 1)
    return math.log(total_chance / len(bots))


def remember_answers(bot):
    """
    Wraps a bot so it works out its move once per position and repeats that answer afterwards.
    bot: agent(observation, actions, rng) -> one of actions. Returns an agent with the same form.

    The chains keep coming back to the same rival hands, so most of BotStyles' questions are
    repeats. An Observation holds the hand, the table and every move so far, and the legal moves
    follow from it, so it names the position completely. The answer must not depend on where the
    rng stands: safe under bot_style_log_odds, which hands over a freshly seeded rng each time,
    not for a bot playing a real game.
    The memory lasts as long as the returned agent, so wrap the bots afresh for each deal.
    """
    answers = {}

    def remembering_bot(observation, actions, rng):
        if observation not in answers:
            answers[observation] = bot(observation, actions, rng)
        return answers[observation]

    return remembering_bot


def field_game_decisions(net, history_window, deck_order, deal_index, seed, epsilon, seat_agents=None,
                         snapshot_seats=None):
    """
    Plays one dev game with noisy_specialist(net, history_window, epsilon) in all four seats, so
    every seat's rivals are exactly the field, and snapshots each turn with a choice.
    net, history_window: as dmc.load_checkpoint_net returns them.
    deck_order, deal_index, seed: the dev deal, as select_deals gives it.
    seat_agents: None for the field above in every seat, or one agent per seat (softmax plan S3's
      mixed table, run_weighted_guess --field mixed); the game rng is the same either way.
    snapshot_seats: None to snapshot every seat's turns, or the seats whose turns are snapshotted
      (the mixed table's searcher seat, so every guess is of that mix of rivals).
    Returns a list of dicts, one per snapshotted turn with at least MIN_CHOICES legal moves, in play order:
      seat: int, the acting seat;
      trace: list of (seat, action), every move before this turn (the public history);
      labels: int64 numpy [CARD_GRID_SIZE] from owner_labels, the true owner of each unseen card;
      cards_left: list of ints, cards held per owner label (rivals in label order, then the aside).
    Raises AssertionError if the labelled cells are not exactly the cells the seat cannot see.
    """
    if seat_agents is None:
        field_agent = noisy_specialist(net, history_window, epsilon)
        seat_agents = [field_agent, field_agent, field_agent, field_agent]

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
        if snapshot_seats is None:
            snapshot_turn = True
        else:
            snapshot_turn = acting_seat in snapshot_seats
        if snapshot_turn and len(actions) >= MIN_CHOICES:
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

        # The real game goes on with the seat's own move, drawn from the game rng.
        action = seat_agents[acting_seat](observation, actions, game_rng)
        trace.append((acting_seat, action))
        apply_action(state, action)
    return snapshots


def guess_log_likelihood(net, history_window, guess, trace, deciding_seat, play_model):
    """
    How well one guessed deal explains the rivals' moves: the log of the chance that the field,
    holding the guessed cards, would have made every rival move in the trace.
    net, history_window: the field's net, as dmc.load_checkpoint_net returns them.
    guess: HandState at the decision, with the deciding seat's real hand and guessed rival hands
      and aside (e.g. from partial_redeal). Not changed.
    trace: list of (seat, action), every move before the decision, in play order.
    deciding_seat: the seat whose view the guess fits; its own moves are skipped.
    play_model: TopThree, Softmax or BotStyles, the guesser's model of how rivals choose a move.
    Returns a float: the sum of log field odds over the rival moves, or IMPOSSIBLE when the guess
    cannot have produced the trace. The sum over seats of rival_log_likelihoods.
    """
    return sum(rival_log_likelihoods(net, history_window, guess, trace, deciding_seat, play_model))


def rival_log_likelihoods(net, history_window, guess, trace, deciding_seat, play_model, seats_to_score=ALL_RIVALS):
    """
    guess_log_likelihood split by seat, scored with two batched net calls (speedup 1b, decision log
    2026-12-14 "two-call guess scoring"). Arguments as guess_log_likelihood, plus:
    seats_to_score: ALL_RIVALS, or a list of rival seats; only their moves get the legality check
      and the field odds (speedup 1c). Turn order is still checked on every move.
    Returns a list with one float per seat: the sum of log field odds over that seat's moves, 0.0
    for the deciding seat and for every seat not scored. When the guess cannot have produced the
    trace, every entry is IMPOSSIBLE.
    The split per seat lets an MCMC chain rescore only the rivals a swap touches (speedup 1c).

    The deciding seat's own moves are skipped because its hand is the same in every guess, so they
    multiply every guess's weight by the same factor, which cancels when weights are scaled to sum
    to 1. Logs are summed rather than odds multiplied, since a product of dozens of odds rounds to 0.

    The replay walks the trace under the guessed deal and rules the guess out at the first move
    that is out of turn or illegal. Each rival turn with a choice is encoded and kept; a forced turn
    has odds 1 (log 0) and needs no net call. Kept turns are scored in two batched net calls, the
    first FIRST_CHUNK turns and then the rest, rather than one call per rival move: on a single row
    nearly all of a net call's time is overhead (Dial 1a profile). One call for the whole trace
    would lose the early stop, since most ruled-out guesses fail the top-3 check in their first
    few moves and that check needs the net. BotStyles skips the batches and asks its bots at each
    turn; it only rules a guess out for an illegal or out-of-turn move.
    """
    num_seats = len(guess.hands)
    impossible = []
    for unused_seat in range(num_seats):
        impossible.append(IMPOSSIBLE)

    # Rebuild the guessed deal: each seat's start hand is what it holds now plus what it played.
    # Played cards are public and never in the guessed pool, so no card is counted twice.
    start_hands = []
    for seat in range(num_seats):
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

    log_likelihoods = []
    for unused_seat in range(num_seats):
        log_likelihoods.append(0.0)

    # The seats whose moves are scored: every rival, unless the caller names a subset.
    scored_seats = []
    if seats_to_score is ALL_RIVALS:
        for seat in range(num_seats):
            if seat != deciding_seat:
                scored_seats.append(seat)
    else:
        scored_seats = list(seats_to_score)

    # Replay. For each rival turn with a choice, keep the encoded decision (encoded here, while
    # the state is at that turn), the seat, and the index of the move it played. Once FIRST_CHUNK
    # turns are kept they are scored, so a guess the field rules out early stops after one small
    # net call instead of replaying and encoding the whole trace first.
    decisions = []
    decision_seats = []
    played_indices = []
    first_chunk_scored = False
    history = []
    for seat, action in trace:
        if state.turn != seat:
            return impossible

        if seat in scored_seats:
            actions = legal_actions(state)
            if action not in actions:
                return impossible
            if len(actions) > 1:
                observation = observe(state, history)
                if isinstance(play_model, BotStyles):
                    # The bots answer turn by turn, so nothing is kept for the batched net calls.
                    log_likelihoods[seat] = log_likelihoods[seat] + bot_style_log_odds(
                        play_model.seat_bots[seat], play_model.slip, observation, actions, action)
                else:
                    decisions.append(encode_decision(observation, actions, history_window))
                    decision_seats.append(seat)
                    played_indices.append(actions.index(action))

        history.append((seat, action))
        apply_action(state, action)

        if not first_chunk_scored and len(decisions) == FIRST_CHUNK:
            first_chunk_scored = True
            if not add_field_log_odds(net, decisions, decision_seats, played_indices, play_model, log_likelihoods):
                return impossible
            decisions = []
            decision_seats = []
            played_indices = []

    # Second call: every kept turn after the first chunk (or all of them, if there were fewer).
    if len(decisions) > 0:
        if not add_field_log_odds(net, decisions, decision_seats, played_indices, play_model, log_likelihoods):
            return impossible
    return log_likelihoods


def add_field_log_odds(net, decisions, decision_seats, played_indices, play_model, log_likelihoods):
    """
    Scores a batch of rival turns with one net call and adds each turn's log field odds to its
    seat's total in log_likelihoods (changed in place).
    decisions: list of B encode_decision tuples, each a rival turn with a choice.
    decision_seats, played_indices: per turn, the seat that moved and the index of its move.
    play_model: TopThree or Softmax (play_model_log_odds).
    Returns False if play_model gives any played move chance 0 (the guess is ruled out; only
    TopThree does, for a move outside the top 3), else True.
    """
    # collate_decisions pads each move list to the longest, so row b's first K_b Q values are
    # turn b's real moves, in actions order.
    batch = collate_decisions(decisions)
    # no_grad: scoring never trains, so torch keeps no record for gradients.
    with torch.no_grad():
        q_batch = net(*batch)  # [B, longest K]

    for row in range(len(decisions)):
        num_actions = len(decisions[row][3])
        q_values = q_batch[row, :num_actions].tolist()
        move_log_odds = play_model_log_odds(q_values, play_model)[played_indices[row]]
        # A move the play model never makes (TopThree: below the top 3) rules the guess out.
        if move_log_odds == IMPOSSIBLE:
            return False
        seat = decision_seats[row]
        log_likelihoods[seat] = log_likelihoods[seat] + move_log_odds
    return True


def proposal_log_likelihoods(net, history_window, guess, guess_totals, proposal, trace, deciding_seat, play_model):
    """
    rival_log_likelihoods of an MCMC proposal, rescoring only the rivals the swap touched
    (speedup 1c, decision log 2026-12-12 "the cutoff dial").
    guess: HandState, the chain's current guess; guess_totals: its rival_log_likelihoods.
    proposal: HandState, guess with two unseen cards swapped (swap_unseen_cards).
    Other arguments as guess_log_likelihood.
    Returns the proposal's per-seat list, equal to rival_log_likelihoods(proposal) up to float
    rounding in the batched net calls.

    Why reuse is exact: a swap changes only the hands of the places it touches (one or two rivals,
    or a rival and the aside). An untouched rival in the replay sees the same own hand, the same
    public moves and card counts (a swap keeps every count), and so the same unseen-card set: its
    legal moves, Q values and odds are unchanged. The leader cannot change either, since the
    opening card is played on the first move and so is never unseen.
    """
    # A ruled-out guess's totals do not say which seat broke, so its proposal is scored in full.
    # This only happens before a chain first reaches a deal that explains the moves.
    if guess_totals[0] == IMPOSSIBLE:
        return rival_log_likelihoods(net, history_window, proposal, trace, deciding_seat, play_model)

    # The rivals whose hand the swap changed (the aside has no moves to score).
    touched_seats = []
    for seat in range(len(proposal.hands)):
        if seat != deciding_seat and sorted(proposal.hands[seat]) != sorted(guess.hands[seat]):
            touched_seats.append(seat)

    touched_totals = rival_log_likelihoods(
        net, history_window, proposal, trace, deciding_seat, play_model, seats_to_score=touched_seats)
    if touched_totals[0] == IMPOSSIBLE:
        return touched_totals

    # Untouched rivals keep their totals; touched ones take the new ones.
    proposal_totals = list(guess_totals)
    for seat in touched_seats:
        proposal_totals[seat] = touched_totals[seat]
    return proposal_totals


def weighted_owner_odds(net, history_window, state, trace, deciding_seat, play_model, samples, rng):
    """
    The weighted guess: owner odds for every card the deciding seat cannot see (Rebstock et al.
    2019, Alg. 1, with ESS added). Draws `samples` uniform guesses that fit the card counts,
    weights each by how well it explains the rivals' moves, and reads each card's odds of sitting
    with each owner as the weighted share of guesses that put it there.
    net, history_window: the field's net. play_model: TopThree or Softmax, the guesser's model of the rivals.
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
        log_likelihoods.append(guess_log_likelihood(net, history_window, guess, trace, deciding_seat, play_model))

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


def swap_unseen_cards(guess, seat, rng):
    """
    One MCMC proposal: a copy of the guessed deal with two unseen cards in different places swapped.
    guess: HandState, a guessed deal; not changed. seat: the deciding seat; its hand is never touched.
    rng: random.Random the caller owns.
    Returns a new HandState. Every place (each rival, the aside) keeps its card count.

    The pair is drawn uniformly from all pairs of unseen cards in different places: draw two cards
    at random, and draw again if they share a place. A swap never changes how many cards each
    place holds, so the same pair is just as likely to be drawn from the new deal: the swap back
    is exactly as likely as the swap there. The MCMC acceptance rule relies on that symmetry.
    """
    new_guess = copy.deepcopy(guess)

    # The places an unseen card can sit: each rival in seat order, then the aside.
    places = []
    for other_seat in range(len(new_guess.hands)):
        if other_seat != seat:
            places.append(other_seat)
    places.append(ASIDE)

    # Every unseen card with its place, and how many places still hold cards.
    unseen_cards = []
    place_of_card = []
    places_with_cards = 0
    for place in places:
        if len(cards_at(new_guess, place)) > 0:
            places_with_cards = places_with_cards + 1
        for card in cards_at(new_guess, place):
            unseen_cards.append(card)
            place_of_card.append(place)

    # With every unseen card in one place there is no swap to make; the chain stays put.
    if places_with_cards < 2:
        return new_guess

    first = rng.randrange(len(unseen_cards))
    second = rng.randrange(len(unseen_cards))
    while place_of_card[first] == place_of_card[second]:
        first = rng.randrange(len(unseen_cards))
        second = rng.randrange(len(unseen_cards))

    # Move each card to the other's place, keeping hands sorted lowest first as the deal does.
    first_card = unseen_cards[first]
    second_card = unseen_cards[second]
    first_place = place_of_card[first]
    second_place = place_of_card[second]
    first_place_cards = list(cards_at(new_guess, first_place))
    second_place_cards = list(cards_at(new_guess, second_place))
    first_place_cards.remove(first_card)
    first_place_cards.append(second_card)
    first_place_cards.sort()
    second_place_cards.remove(second_card)
    second_place_cards.append(first_card)
    second_place_cards.sort()
    for place, new_cards in [(first_place, first_place_cards), (second_place, second_place_cards)]:
        if place == ASIDE:
            new_guess.aside = new_cards
        else:
            new_guess.hands[place] = new_cards
    return new_guess


def mcmc_guessed_deals(net, history_window, state, trace, deciding_seat, play_model, chains, steps, rng,
                       start_deal=None, propose_swap=swap_unseen_cards):
    """
    Guessed deals from MCMC chains (Metropolis-Hastings): where each chain ends after `steps` swaps.
    net, history_window: the field's net. play_model: TopThree or Softmax, the guesser's model of the rivals.
    state: HandState at the decision (the real game); not changed. Only the deciding seat's view of
      it reaches the guesses: each chain starts from a uniform re-deal of every card that seat cannot see.
    trace: list of (seat, action), every move before the decision. deciding_seat: whose view.
    chains: C independent chains. steps: S proposed swaps per chain. rng: random.Random the caller owns.
    start_deal: None to start each chain from its own uniform guess, or a HandState every chain starts
      from (not changed). Passing a chain's endpoint back in continues that chain, so one chain can
      give several deals (stage plan `mistake_replay`).
    propose_swap: propose_swap(deal, deciding_seat, rng) -> the deal to try next. The default is symmetric.
      One that is not (mistake_replay's aimed swaps) breaks the odds promised below, so use it only
      to find a start.
    Returns (feasible_deals, endpoint_deals):
      feasible_deals: list of HandStates, the endpoints that explain every rival move, in chain order;
        its length is the ESS (decision log 2026-12-12, "ESS and burn-in for the MCMC ceiling").
      endpoint_deals: list of C HandStates, every endpoint, feasible or not, in chain order.

    By default each chain starts from its own uniform guess, never the true deal, so it cannot start
    at the answer. Each step proposes propose_swap's deal and keeps it with probability
    min(1, L_new / L_old), L = the field's odds of every rival move in that deal. Because the swap
    is symmetric and every deal fitting the seat's view is equally likely before the moves are
    seen, this rule makes a long chain visit each deal in proportion to L: the weighted guess's
    answer, without wasting draws on deals the moves rule out. A swap that breaks a move has
    L_new = 0 and is never kept. A chain whose deal is still ruled out keeps every swap, so it
    can wander out.
    """
    feasible_deals = []
    endpoint_deals = []
    for unused_chain in range(chains):
        if start_deal is None:
            guess = partial_redeal(state, deciding_seat, UNIFORM_GUESS, rng)
        else:
            guess = start_deal
        # Per-seat totals of the current guess, so a proposal rescores only the rivals it touched.
        guess_totals = rival_log_likelihoods(net, history_window, guess, trace, deciding_seat, play_model)
        log_likelihood = sum(guess_totals)
        for unused_step in range(steps):
            proposal = propose_swap(guess, deciding_seat, rng)
            proposal_totals = proposal_log_likelihoods(
                net, history_window, guess, guess_totals, proposal, trace, deciding_seat, play_model)
            proposal_log_likelihood = sum(proposal_totals)

            # Keep the swap: always while ruled out; never into a ruled-out deal; else by the ratio.
            if log_likelihood == IMPOSSIBLE:
                keep = True
            elif proposal_log_likelihood == IMPOSSIBLE:
                keep = False
            elif proposal_log_likelihood >= log_likelihood:
                keep = True
            else:
                keep = rng.random() < math.exp(proposal_log_likelihood - log_likelihood)

            if keep:
                guess = proposal
                guess_totals = proposal_totals
                log_likelihood = proposal_log_likelihood

        endpoint_deals.append(guess)
        if log_likelihood != IMPOSSIBLE:
            feasible_deals.append(guess)
    return feasible_deals, endpoint_deals


def mcmc_owner_odds(net, history_window, state, trace, deciding_seat, play_model, chains, steps, rng):
    """
    Owner odds per unseen card from MCMC chains (mcmc_guessed_deals).
    Drop-in for weighted_owner_odds: same inputs, with chains and steps in place of samples.
    state: HandState at the decision; trace: the move list so far; deciding_seat: whose view.
    chains: C independent chains. steps: S proposed swaps per chain. rng: random.Random.
    Returns (odds, ess): odds float64 [CARD_GRID_SIZE, len(state.hands)], P(owner j) per cell, 0 on
    cells the seat can see; ess float, the number of chains that end on a deal explaining every
    rival move (decision log 2026-12-12, "ESS and burn-in for the MCMC ceiling").
    Each counted endpoint adds an equal share to the owner it gives each card. If no chain ends on
    an explaining deal, every endpoint counts equally (about the card-count floor) and ess is
    NO_EFFECTIVE_GUESSES, as in weighted_owner_odds.
    """
    feasible_deals, endpoint_deals = mcmc_guessed_deals(
        net, history_window, state, trace, deciding_seat, play_model, chains, steps, rng)

    # The endpoints that count: the explaining ones, or all of them if none explains the moves.
    if len(feasible_deals) > 0:
        counted_deals = feasible_deals
        ess = float(len(feasible_deals))
    else:
        counted_deals = endpoint_deals
        ess = NO_EFFECTIVE_GUESSES

    # Each counted endpoint adds an equal share to the owner it gives each unseen card.
    share = 1.0 / len(counted_deals)
    odds = np.zeros((CARD_GRID_SIZE, len(state.hands)), dtype=np.float64)
    for deal in counted_deals:
        labels = owner_labels(deal, deciding_seat)
        for cell in range(CARD_GRID_SIZE):
            owner = labels[cell]
            if owner != NOT_UNSEEN:
                odds[cell, owner] = odds[cell, owner] + share
    return odds, ess
