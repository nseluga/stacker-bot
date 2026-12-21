"""
The cheating search player and the honest search player (stage plan `specialist_levers`,
stage 2c pieces 8 and 9; decision log 2026-12-11).

Piece 7 showed that knowing every hand sharpens the specialist's value estimate but not its play.
The cheating search asks what the same knowledge is worth to a player that plans with it. At each
turn with a choice it takes the specialist's top moves by Q, plays the rest of the hand out after
each one from the true cards, with the specialist in every seat, and keeps the move whose playout
scored its seat the most points. This is perfect-information Monte Carlo search (Long et al.
2010) with the net as the playout policy. The net plays greedily, so with every hand visible a
playout is deterministic and one per move is enough.

The honest search (stage 2c piece 9) is the same player without the true cards: it scores each move by
its mean playout over several guessed deals. A guess keeps each unseen card with its true owner
with probability keep_true and shuffles the rest. keep_true 0 is a fair guess (only the seat's own
view is used); keep_true 1 is the cheating search. The points in between measure how good a guess
about the rivals' hands must be before search beats the plain specialist.

search_cutoff (late-only check A1, decision log 2026-12-12) limits either search to the late game:
the player searches only when at most search_cutoff cards are unseen by its seat (the rivals' hands
plus the aside, a count every seat can make from the cards played), and plays the specialist's own
move before that. Guesses about the hands are far better late (p_eq 0.47 to 0.87 at 15 or fewer
unseen cards in the MCMC ceiling), so this asks whether search pays where guessing is easy.

field_move_probabilities (stage 2c piece 12a) gives the noisy field's odds of each legal move, the
likelihood the weighted-guess ceiling multiplies over past rival moves (Rebstock et al. 2019).
"""

import copy
import math
import random
from typing import NamedTuple

from stacker.decision_table import net_q_values
from stacker.dmc import checkpoint_agent
from stacker.encode import unseen_cards
from stacker.game import apply_action, legal_actions, observe, points

# How many of the specialist's best moves by Q the search tries.
DEFAULT_TOP_MOVES = 3
# The playout agents' rng: the specialist plays greedily, so its draws never change a move.
PLAYOUT_SEED = 0
# The noisy field's off-top moves: Q ranks 2 and 3 (indices 1 and 2 of the ranking).
NOISY_RANKS = (1, 2)
# The honest search's own rng seed for guessed deals; the game rng is never drawn for guesses.
REDEAL_SEED = 0
# Guessed deals per turn: 16 is one of the budgets M5 belief_search ran (16x), and keeps a
# point near an estimated 70 worker-seconds a deal (scaled from a k=2 laptop smoke run).
DEFAULT_SAMPLES = 16
# search_cutoff's value for "search at every turn with a choice", the full-game search.
NO_CUTOFF = None
# partial_redeal's name for the aside among the places a hidden card can sit (seats are ints).
ASIDE = "aside"


def ranked_move_indices(net, history_window, observation, actions):
    """
    Indices into actions, highest Q first. Equal Q keeps the lower index first, as the
    specialist's argmax does, so ranking[0] is always the specialist's own move.
    """
    q_values = net_q_values(net, history_window, observation, actions)
    return rank_by_q(q_values)


def rank_by_q(q_values):
    """
    Indices into q_values (a list of K floats), highest Q first. Equal Q keeps the lower index
    first, as the specialist's argmax does. Shared by the field and the weighted-guess scorer, so
    both rank a turn's moves the same way.
    """
    return sorted(range(len(q_values)), key=lambda index: (-q_values[index], index))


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


def field_move_probabilities(net, history_window, observation, actions, epsilon):
    """
    The chance noisy_specialist(net, history_window, epsilon) plays each legal move here: the
    likelihood the weighted-guess ceiling multiplies over every past rival move (stage 2c piece
    12a; Rebstock et al. 2019 §III). It mirrors noisy_specialist step by step, ranking with the
    same rank_by_q, so a guessed deal is weighted by the field's real odds.
    observation, actions: as play_out passes them to the field seat.
    Returns a list of len(actions) floats, one per move in actions order, summing to 1.
    """
    # A forced turn draws nothing: the only move is played for sure, so no net call is needed.
    if len(actions) == 1:
        return [1.0]

    q_values = net_q_values(net, history_window, observation, actions)
    return field_odds_from_q(q_values, epsilon)


class TopThree(NamedTuple):
    """The hard play model: the top move by Q with probability 1 - epsilon, else the 2nd or 3rd."""

    epsilon: float


class Softmax(NamedTuple):
    """
    The soft play model (decision log 2026-12-20, softmax plan S1): every legal move with chance
    proportional to exp(Q / temperature). A small temperature trusts "they play the top move"
    more; a large one trusts it less. No move is ever impossible.
    """

    temperature: float


def soft_log_odds_from_q(q_values, temperature):
    """
    The Softmax play model's log chance of each move: log softmax(Q / temperature).
    q_values: list of K >= 2 floats, entry i the Q of move i (points). temperature: float > 0.
    Returns a list of K finite floats whose exps sum to 1.
    Worked in logs, and with the largest Q / temperature subtracted before exp, so a far-off
    move gets a large negative log (e.g. -40) instead of an exp that rounds to 0 or overflows.
    """
    scaled = []
    for q_value in q_values:
        scaled.append(q_value / temperature)
    largest = max(scaled)
    total = 0.0
    for value in scaled:
        total = total + math.exp(value - largest)
    log_total = largest + math.log(total)
    log_odds = []
    for value in scaled:
        log_odds.append(value - log_total)
    return log_odds


def play_model_log_odds(q_values, play_model):
    """
    The log chance of each move under play_model (TopThree or Softmax), on a turn with a choice.
    q_values: list of K >= 2 floats. Returns K floats; -inf for a move TopThree never plays.
    """
    if isinstance(play_model, Softmax):
        return soft_log_odds_from_q(q_values, play_model.temperature)
    log_odds = []
    for probability in field_odds_from_q(q_values, play_model.epsilon):
        if probability > 0.0:
            log_odds.append(math.log(probability))
        else:
            log_odds.append(-math.inf)
    return log_odds


def field_odds_from_q(q_values, epsilon):
    """
    noisy_specialist's odds of each move on a turn with a choice, given the net's Q for each move.
    q_values: list of K >= 2 floats, entry i the Q of move i. epsilon: the field's noise level.
    Returns a list of K floats summing to 1: the top move by Q gets 1 - epsilon, the 2nd and 3rd
    split epsilon, every other move 0. field_move_probabilities and the batched weighted-guess
    scorer both call it, so the likelihood always matches the field's real rule.
    """
    probabilities = []
    for unused_q in q_values:
        probabilities.append(0.0)

    # The top move by Q is played whenever the noise draw stays below 1 - epsilon.
    ranking = rank_by_q(q_values)
    probabilities[ranking[0]] = 1.0 - epsilon

    # Otherwise epsilon is split evenly over the 2nd and 3rd moves that exist on this turn,
    # so a turn with only two moves gives the 2nd all of epsilon.
    off_top = []
    for rank in NOISY_RANKS:
        if rank < len(ranking):
            off_top.append(ranking[rank])
    for index in off_top:
        probabilities[index] = probabilities[index] + epsilon / len(off_top)
    return probabilities


class CheatingSearchAgent:
    """
    Plays the move, among the specialist's top_moves by Q, whose playout from the true cards
    scores the acting seat the most points. Ties go to the move with the higher Q.
    net, history_window: the specialist, as dmc.load_checkpoint_net returns them; it ranks the
      moves and plays every seat in the playouts.
    top_moves: how many moves to try; 1 plays exactly the specialist's move.
    search_cutoff: search only when at most this many cards are unseen by the acting seat, and play
      the specialist's move otherwise; NO_CUTOFF searches every turn with a choice.
    The evaluator binds the live HandState to true_state (evaluate.bind_true_state), as it does
    for OracleCheckpointAgent. The live state is never changed; playouts run on copies.
    last_values: this turn's (action index, playout points) per tried move, in Q order; empty
      when no search ran (a forced turn, or one candidate).
    searched_turns, overrides: running counts of turns with a search, and of those where the
      played move is not the top-Q move; the run script reads them per deal.
    Called as agent(observation, actions, rng) -> one of actions.
    """

    needs_true_state = True

    def __init__(self, net, history_window, top_moves=DEFAULT_TOP_MOVES, search_cutoff=NO_CUTOFF):
        self.net = net
        self.history_window = history_window
        self.top_moves = top_moves
        self.search_cutoff = search_cutoff
        self.true_state = None
        self.last_values = []
        self.searched_turns = 0
        self.overrides = 0

    def searches_at(self, observation):
        """
        True if this turn is late enough to search: no cutoff, or at most search_cutoff cards
        unseen by the acting seat. The count uses only the seat's own view (whole deck minus its
        hand minus every card played), so an honest player could apply the same rule.
        """
        if self.search_cutoff is NO_CUTOFF:
            return True
        return len(unseen_cards(observation)) <= self.search_cutoff

    def playout_points(self, observation, move):
        """
        The acting seat's points when it plays `move` and the specialist plays every seat after,
        all from the true cards. observation: the acting seat's Observation (its history is the
        hand's trace so far). Returns 0, 1 or 2.
        """
        return self.playout_from(self.true_state, observation, move)

    def playout_from(self, start_state, observation, move):
        """
        The acting seat's points when it plays `move` from start_state (a HandState, not
        changed) and the specialist plays every seat after. The honest search passes guessed
        deals here; the cheating search passes the true one. Returns 0, 1 or 2.
        """
        branch_state = copy.deepcopy(start_state)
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
        # One candidate leaves nothing to compare, and before the cutoff the search stays out:
        # either way the specialist's own move, the top by Q.
        if len(candidates) == 1:
            return actions[candidates[0]]
        if not self.searches_at(observation):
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



def partial_redeal(state, seat, keep_true, rng):
    """
    A guessed deal for `seat`: a copy of the state in which each card the seat cannot see keeps
    its true place (a rival's hand or the aside) with probability keep_true, and the other unseen
    cards are shuffled into the places left free. Every rival keeps its card count and the aside
    its size, so the guess matches everything the seat can see.
    state: HandState of a game in progress; not changed.
    seat: the seat whose view is kept; its own hand is copied unchanged.
    keep_true: float in [0, 1]; 0 is a uniform re-deal, 1 returns the true deal.
    rng: random.Random the caller owns, so one seed replays the same guess.
    Returns a new HandState.
    """
    new_state = copy.deepcopy(state)

    # The places a hidden card can sit: each rival in seat order, then the aside.
    places = []
    for other_seat in range(len(new_state.hands)):
        if other_seat != seat:
            places.append(other_seat)
    places.append(ASIDE)

    # Where each unseen card truly sits. Cards carry their deck, so each card is in one place.
    true_place = {}
    for place in places:
        for card in cards_at(new_state, place):
            true_place[card] = place

    # Walk the unseen cards in sorted order, not by owner, so at keep_true 0 the rng draws (and
    # so the guess) cannot depend on who truly holds what. Each card stays put with chance
    # keep_true; the others go into one pool.
    kept_cards = {}
    for place in places:
        kept_cards[place] = []
    pooled_cards = []
    for card in sorted(true_place):
        if rng.random() < keep_true:
            kept_cards[true_place[card]].append(card)
        else:
            pooled_cards.append(card)

    # Shuffle the pool and fill each place's free spots from it, keeping hands sorted lowest
    # first as the deal leaves them.
    rng.shuffle(pooled_cards)
    position = 0
    for place in places:
        free_spots = len(cards_at(new_state, place)) - len(kept_cards[place])
        new_cards = kept_cards[place] + pooled_cards[position:position + free_spots]
        new_cards.sort()
        position = position + free_spots
        if place == ASIDE:
            new_state.aside = new_cards
        else:
            new_state.hands[place] = new_cards
    return new_state


def cards_at(state, place):
    """The cards at one place of partial_redeal: a seat's hand, or the aside."""
    if place == ASIDE:
        return state.aside
    else:
        return state.hands[place]


class HonestSearchAgent(CheatingSearchAgent):
    """
    The cheating search with guessed hands (stage plan `specialist_levers`, stage 2c piece 9): each of
    the specialist's top moves is scored by its mean playout over `samples` guessed deals
    (partial_redeal). keep_true 0 guesses uniformly from the seat's own view; keep_true above 0
    leaks part of the truth on purpose, to measure how good a guess must be for search to pay;
    keep_true 1 is the cheating search. Every move of a turn is scored on the same guesses
    (common random numbers). Ties keep the higher Q.
    Guesses come from the agent's own rng (seeded REDEAL_SEED and seed), so the game rng stays in
    step with the specialist's.
    """

    def __init__(self, net, history_window, top_moves=DEFAULT_TOP_MOVES, samples=DEFAULT_SAMPLES, seed=0,
                 keep_true=0.0, search_cutoff=NO_CUTOFF):
        super().__init__(net, history_window, top_moves, search_cutoff)
        self.samples = samples
        self.keep_true = keep_true
        # A string seed mixes REDEAL_SEED and the caller's seed into one deterministic stream.
        self.redeal_rng = random.Random(f"{REDEAL_SEED}:{seed}")
        self.sampled_states = []

    def sample_states(self, observation):
        """
        The turn's `samples` guessed deals for the acting seat (observation.seat), as a list of
        HandStates. Drawn once per turn and shared by every candidate move, so the moves differ
        only by the move played (common random numbers), not by luck of the guess. A subclass may
        read the rest of the observation (MCMCSearchAgent reads the move list).
        """
        guesses = []
        for _sample in range(self.samples):
            guesses.append(partial_redeal(self.true_state, observation.seat, self.keep_true, self.redeal_rng))
        return guesses

    def playout_points(self, observation, move):
        """The mean playout points of `move` over this turn's guessed deals (a float in [0, 2])."""
        total = 0
        for state in self.sampled_states:
            total += self.playout_from(state, observation, move)
        return total / len(self.sampled_states)

    def __call__(self, observation, actions, rng):
        """
        The honest search's move: the same interface and pick rule as the cheating search, with
        playouts run over this turn's guessed deals instead of the true one.
        """
        if self.true_state is None:
            raise ValueError("an honest search agent was called before a hand was bound to it")
        # Guess only on turns the base class will search (a choice with at least 2 candidates,
        # past the cutoff); cleared first, so a skipped turn never reuses the last turn's guesses.
        self.sampled_states = []
        if len(actions) > 1 and self.top_moves > 1 and self.searches_at(observation):
            self.sampled_states = self.sample_states(observation)
        return super().__call__(observation, actions, rng)
