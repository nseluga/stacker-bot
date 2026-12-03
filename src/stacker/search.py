"""
Belief search for the specialist net (milestone belief_search; stage plan
docs/stage-plans/belief_search.md, stage 1 "sampler and pimc").

Mechanism. The seat to act cannot see the opponents' cards. Search guesses them: it shuffles every
card the seat has not seen and deals the opponents exactly as many as each really holds. Each
guess is a complete deal that agrees with everything the seat has seen. For each legal move, search
plays the move on k guesses, plays each hand out with the net in every seat (each seat choosing
from its own view only), and plays the move with the best mean points. This is PIMC,
perfect-information Monte Carlo, used as rollout policy improvement (Tesauro & Galperin 1996;
Long et al. 2010 on when it works).
"""

from stacker.game import HandState
from stacker.heuristic import unseen_cards


def sample_hidden_hands(observation, rng):
    """
    One random guess of every hidden hand, consistent with what the seat has seen.
    observation: a game.Observation for the seat to act. rng: a random.Random.
    Returns (hands, aside): hands has one card list per seat, lowest first; the seat's own hand
    is unchanged, and every other seat gets cards_left[seat] cards. aside is the unseen cards
    nobody was dealt (always empty in 4p/1d, which sets no cards aside).
    Hard constraints kept: hand sizes and the cards already played (unseen_cards strikes those).
    The opening card adds none: its holder leads first, so it is played before anyone else acts.
    ponytail: uniform deals ignore what the play shows (a seat that passed on a single likely holds
    no higher single); weighting deals by how likely the net would have played that way is the
    upgrade, a later decision.
    """
    # Every card the seat has not seen, in random order, so every split is equally likely.
    pool = unseen_cards(observation)
    rng.shuffle(pool)

    # Deal consecutive slices of the shuffled pool, one per opponent, sized to its real hand.
    # Our own seat keeps its real hand; a seat already out has 0 cards and gets an empty hand.
    hands = []
    next_card = 0
    for seat in range(len(observation.cards_left)):
        if seat == observation.seat:
            hand = list(observation.hand)
        else:
            size = observation.cards_left[seat]
            hand = pool[next_card : next_card + size]
            next_card += size
        hand.sort()
        hands.append(hand)

    # Whatever no opponent was dealt is the aside: cards set aside in the real deal stay possible
    # holdings until the deal says otherwise, as in heuristic.beat_chance.
    aside = pool[next_card:]
    aside.sort()
    return hands, aside


def rebuild_state(observation, hands, aside):
    """
    A full HandState for one guessed deal, so the engine can play the hand on from here.
    observation: the game.Observation of the seat to act. hands, aside: one guess, as returned by
    sample_hidden_hands.
    Returns a HandState with the guessed hands and every public field of the observation: the seat
    to act, the table, who passed this round, who is already out, and the opening card.
    The history is not part of HandState; the caller keeps it, as play_out does.
    """
    # The constructor deals the hands and makes leader_seat the seat to act; passing our seat as
    # the leader puts the turn with us.
    state = HandState(hands, observation.num_decks, observation.seat, observation.opening_card, aside)

    # The constructor starts a fresh round, so copy the round in progress back in.
    state.table = observation.table
    state.table_seat = observation.table_seat
    state.passed = list(observation.passed)
    state.finish_order = list(observation.finish_order)
    return state
