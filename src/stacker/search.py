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

import torch

from stacker.dmc import EVAL_EPSILON, HandSlot, advance_slots
from stacker.encode import encode_decision
from stacker.game import HandState, apply_action, points
from stacker.heuristic import unseen_cards
from stacker.net import collate_decisions

# A turn with this many legal actions has nothing to choose, so it is not searched.
FORCED_TURN_ACTIONS = 1
# Most rollouts played at once in one turn's search. Every pass sends all unfinished rollouts
# through one net call, so GPU memory grows with this number: k=16's largest turn (16 x 126 =
# 2,016 rollouts) peaked at 4.8 GB per worker on teapot. 1,024 is k=64 at 16 legal moves, so
# only turns with more moves than that are split.
MAX_ROLLOUTS_PER_BATCH = 1024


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


def move_values(observation, actions, net, history_window, samples_per_move, rng, device):
    """
    Scores every legal move by rollouts: the mean points this seat ends the hand with when it plays
    the move and every seat then plays on with the net, over samples_per_move guessed deals.
    observation: the game.Observation of the seat to act. actions: legal_actions for it, in order.
    net, history_window: as dmc.load_checkpoint_net returns them, with net already on device.
    samples_per_move: k, the guessed deals each move is tried on.
    rng: a random.Random; it deals the guesses and draws the rollouts' picks.
    device: a torch.device, where net is.
    Returns (values, rollout_decisions): values[i] is the mean points of actions[i], between 0 and
      2; rollout_decisions counts the decisions made inside the rollouts, forced turns included.
    Every move is tried on the same k guesses, so two moves differ only by the move, not by which
    deals each happened to draw (common random numbers; PIMC solves each sampled world for every
    move, Long et al. 2010).
    The rollouts are played in groups of at most MAX_ROLLOUTS_PER_BATCH, one group to the end
    before the next, so a worker's GPU memory stays bounded at any k. Grouping cannot change a
    value: rollouts are greedy (EVAL_EPSILON = 0), and each still draws one rng number per decision.
    """
    # Guess the hidden hands once; every move is rolled out on these same k deals.
    guesses = []
    for _ in range(samples_per_move):
        guesses.append(sample_hidden_hands(observation, rng))

    # One rollout per (move, guess): rebuild the deal, play the move, and hand it to the actors.
    # totals[i] sums the points actions[i] earns for our seat over its k rollouts.
    totals = []
    slots = []
    # slot_moves[n] is the index of the move slot n rolls out; a slot's hand_index is its n.
    slot_moves = []
    for move_index in range(len(actions)):
        totals.append(0)
        for hands, aside in guesses:
            state = rebuild_state(observation, hands, aside)
            apply_action(state, actions[move_index])

            # A move that ends the hand (the second seat going out) has nothing left to roll out.
            if state.turn is None:
                totals[move_index] += points(state)[observation.seat]
            else:
                slot = HandSlot(len(slots), rng, state)
                # The rollout's history continues the real one, with our move appended.
                slot.trace = list(observation.history)
                slot.trace.append((observation.seat, actions[move_index]))
                slots.append(slot)
                slot_moves.append(move_index)

    # Play the rollouts to the end one group at a time, one decision per pass. Each pass scores
    # the group's decisions in one batched net call, and each seat picks from its own observation
    # only. A slot's hand_index is its place in the full slots list, so slot_moves credits it to
    # the right move whichever group it ran in.
    # ponytail: advance_slots also builds training records search never reads, and every group's
    # records live until this returns (about 1 GB per worker at k=64's largest turn, estimated);
    # drop them if the teapot probe shows they cost real time or memory.
    for group_start in range(0, len(slots), MAX_ROLLOUTS_PER_BATCH):
        rollout_group = slots[group_start : group_start + MAX_ROLLOUTS_PER_BATCH]
        rollouts_left = len(rollout_group)
        while rollouts_left > 0:
            finished = advance_slots(rollout_group, net, EVAL_EPSILON, history_window, device)
            for slot, _samples in finished:
                totals[slot_moves[slot.hand_index]] += points(slot.state)[observation.seat]
            rollouts_left -= len(finished)

    # Each slot kept one record per decision made in it: the rollouts' cost.
    rollout_decisions = 0
    for slot in slots:
        rollout_decisions += len(slot.records)

    values = []
    for total in totals:
        values.append(total / samples_per_move)
    return values, rollout_decisions


def search_agent(net, history_window, samples_per_move, device, search_log, observation, actions, rng):
    """
    Plays the legal action whose rollouts score best (move_values), and logs where the net itself
    ranked that action.
    net, history_window, samples_per_move, device: as move_values takes them.
    search_log: a list the caller owns; each searched turn appends (q_rank, number of legal
      actions, rollout decisions). q_rank is the chosen action's place in the net's own Q order,
      1 = the net's top action, ties counted in the chosen action's favour.
    The caller binds these five with functools.partial, since play_out calls an agent as
    agent(observation, actions, rng). observation, actions, rng: as play_out passes them.
    Returns one of actions. A forced turn returns its only action with no search and no log row.
    Equal rollout means go to the action the net scores higher, so search keeps the net's own move
    unless another move scores strictly better (rollout policy improvement, Tesauro & Galperin
    1996). Equal means and equal Q go to the lowest index, as choose_action breaks Q ties.
    """
    # A forced turn has nothing to choose, as in choose_action.
    if len(actions) == FORCED_TURN_ACTIONS:
        return actions[0]

    values, rollout_decisions = move_values(
        observation, actions, net, history_window, samples_per_move, rng, device
    )

    # The net's own score for every legal action, from the same view the raw net would act on.
    # It breaks rollout ties below and gives the Q-rank for the log.
    net_inputs = collate_decisions([encode_decision(observation, actions, history_window)])
    on_device = []
    for tensor in net_inputs:
        on_device.append(tensor.to(device))
    # no_grad: searching never trains, so torch keeps no record for gradients.
    with torch.no_grad():
        q_values = net(*on_device)[0]  # [K], one score per legal action

    # The best rollout mean wins. Rollout points are 0, 1 or 2, so with few samples many moves tie
    # (often all at 0); a tie goes to the higher net Q, and a strict > on both keeps the lowest
    # index when Q ties too. Means are a whole-number total over k, so == compares them exactly.
    best_index = 0
    for index in range(1, len(actions)):
        if values[index] > values[best_index]:
            best_index = index
        elif values[index] == values[best_index]:
            if q_values[index] > q_values[best_index]:
                best_index = index

    # Q-rank: 1 plus the number of actions the net scores strictly above the chosen one.
    q_rank = 1
    for index in range(len(actions)):
        if q_values[index] > q_values[best_index]:
            q_rank += 1

    search_log.append((q_rank, len(actions), rollout_decisions))
    return actions[best_index]
