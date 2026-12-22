"""Tests for scripts/oracle_arms/weighted_guess.py (stage plan `specialist_levers`, stage 2c piece 12)."""

import math
import random

import torch

from evaluate_agents import select_deals
from oracle_arms import weighted_guess
from oracle_arms.weighted_guess import (
    BotStyles,
    DEFAULT_PLAY_MODEL,
    FIELD_EPSILON,
    FOUR_PLAYERS,
    IMPOSSIBLE,
    bot_style_log_odds,
    field_game_decisions,
    guess_log_likelihood,
    mcmc_guessed_deals,
    mcmc_owner_odds,
    proposal_log_likelihoods,
    remember_answers,
    rival_log_likelihoods,
    swap_unseen_cards,
    weighted_owner_odds,
)

from oracle_arms.cheating_search import Softmax, field_move_probabilities, partial_redeal, soft_log_odds_from_q

from stacker.agents import greedy_agent
from stacker.cards import CONFIGS, deal_from_order, find_opening
from stacker.dmc import HISTORY_WINDOW, checkpoint_agent
from stacker.game import PASS, HandState, apply_action, legal_actions, observe
from stacker.heuristic import heuristic_agent
from stacker.net import QNet
from stacker.oracle import NOT_UNSEEN, owner_labels

DEV_SEED = 22
NET_SEED = 0
DEAL_INDEX = 0
# Guesses drawn in the weighted_owner_odds tests, and their rng seed.
TEST_SAMPLES = 64
GUESS_SEED = 0
# A mid-game snapshot, so the seat has rivals with cards and a move list to explain.
MID_GAME_SNAPSHOT = 10
# The batched-vs-one-call check: every STRIDE-th snapshot of the test game, and per snapshot the
# true deal, GUESSES_PER_KIND near-true guesses (keep each card with prob NEAR_TRUE) and as many
# uniform ones. A batched net call can differ from single calls by about 1e-7 in float.
SNAPSHOT_STRIDE = 3
GUESSES_PER_KIND = 4
NEAR_TRUE = 0.9
UNIFORM = 0.0
BATCH_TOLERANCE = 1e-6
# The reuse check: random swaps proposed from each feasible guess.
SWAPS_PER_GUESS = 20
# Softmax plan S1: a temperature for the known answer, one tiny enough that exp(Q / T) would
# overflow without the largest term taken out first, and a mid one for the rule-out check.
KNOWN_ANSWER_TEMPERATURE = 0.5
TINY_TEMPERATURE = 0.001
SOFT_TEMPERATURE = 0.1
LOG_TOLERANCE = 1e-9
# Blended-style guesser: the slip chance in its tests, and the seat whose view is guessed from.
TEST_SLIP = 0.1
SEARCHER_SEAT = 0
# Guessed deals scored with and without the bots' memory.
MEMORY_GUESSES = 6


def untrained_net():
    """An untrained specialist-width net, weights fixed by NET_SEED."""
    torch.manual_seed(NET_SEED)
    net = QNet()
    net.eval()
    return net


# catches: a snapshot taken after its own move is applied (or with the wrong move list), which
# would hand the weighting a history that does not match the state it is scoring.
def test_replaying_each_trace_rebuilds_the_snapshot():
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshots = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)
    assert snapshots

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    for snapshot in snapshots:
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in snapshot["trace"]:
            apply_action(state, action)

        assert state.turn == snapshot["seat"]
        assert owner_labels(state, snapshot["seat"]).tolist() == snapshot["labels"].tolist()

        # Cards left per owner label: rivals in seat order after the acting seat, then the aside.
        expected_cards_left = []
        for rival_label in range(FOUR_PLAYERS - 1):
            rival_seat = (snapshot["seat"] + rival_label + 1) % FOUR_PLAYERS
            expected_cards_left.append(len(state.hands[rival_seat]))
        expected_cards_left.append(len(state.aside))
        assert snapshot["cards_left"] == expected_cards_left


# catches: start hands rebuilt without the cards each seat already played (or played cards added
# to the wrong seat), which makes real moves illegal and rules out the true deal.
def test_true_deal_is_never_ruled_out():
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshots = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)

    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    for snapshot in snapshots:
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in snapshot["trace"]:
            apply_action(state, action)

        log_likelihood = guess_log_likelihood(
            net, HISTORY_WINDOW, state, snapshot["trace"], snapshot["seat"], DEFAULT_PLAY_MODEL)
        assert log_likelihood > IMPOSSIBLE



def mid_game_decision():
    """The real state, move list and seat at MID_GAME_SNAPSHOT of the test game."""
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshot = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)[MID_GAME_SNAPSHOT]
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    state = HandState(dealt.hands, CONFIGS[FOUR_PLAYERS].num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    for unused_seat, action in snapshot["trace"]:
        apply_action(state, action)
    return state, snapshot["trace"], snapshot["seat"]


# catches: weights not applied (a plain share of guesses) or not scaled to sum to 1.
def test_only_guesses_that_explain_the_moves_count(monkeypatch):
    state, trace, seat = mid_game_decision()
    true_labels = owner_labels(state, seat)

    # Card X: the first card the seat cannot see. The stub keeps only guesses that put X with its
    # true owner, so the weighted odds must give that owner all of X.
    card_x = None
    for cell in range(len(true_labels)):
        if card_x is None and true_labels[cell] != NOT_UNSEEN:
            card_x = cell

    def keeps_card_x(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        if owner_labels(guess, deciding_seat)[card_x] == true_labels[card_x]:
            return 0.0
        else:
            return IMPOSSIBLE

    monkeypatch.setattr(weighted_guess, "guess_log_likelihood", keeps_card_x)
    odds, ess = weighted_owner_odds(None, HISTORY_WINDOW, state, trace, seat, DEFAULT_PLAY_MODEL,
                                    TEST_SAMPLES, random.Random(GUESS_SEED))
    assert abs(odds[card_x, true_labels[card_x]] - 1.0) < 1e-12
    assert ess < TEST_SAMPLES


# catches: a wrong ESS formula (inverted, or squares left out): equal weights must give K.
def test_equal_weights_give_ess_k(monkeypatch):
    state, trace, seat = mid_game_decision()

    def equal_weight(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        return 0.0

    monkeypatch.setattr(weighted_guess, "guess_log_likelihood", equal_weight)
    unused_odds, ess = weighted_owner_odds(None, HISTORY_WINDOW, state, trace, seat, DEFAULT_PLAY_MODEL,
                                           TEST_SAMPLES, random.Random(GUESS_SEED))
    assert abs(ess - TEST_SAMPLES) < 1e-9


# catches: a card dropped or duplicated by the swap, or two cards swapped within one place.
def test_swap_moves_two_cards_and_keeps_counts():
    state, unused_trace, seat = mid_game_decision()
    before = owner_labels(state, seat)
    rng = random.Random(GUESS_SEED)
    for unused_step in range(TEST_SAMPLES):
        after = owner_labels(swap_unseen_cards(state, seat, rng), seat)
        changed = 0
        for cell in range(len(before)):
            if before[cell] != after[cell]:
                changed = changed + 1
        assert changed == 2
        assert sorted(before.tolist()) == sorted(after.tolist())


# MCMC test sizes: enough steps that every chain reaches an explaining deal, enough chains for a
# tight known-answer check; the stub likelihoods are cheap, so this stays fast.
MCMC_TEST_CHAINS = 16
MCMC_TEST_STEPS = 400
KNOWN_ANSWER_CHAINS = 2000
KNOWN_ANSWER_STEPS = 200
# Likelihood ratio the stub gives a deal with card X held by rival A.
FAVOURED_RATIO = 2.0
STANDARD_ERRORS = 4.0


def patch_chain_scorer(monkeypatch, stub):
    """
    Makes mcmc_owner_odds score every deal with stub(net, history_window, guess, trace, seat,
    epsilon) -> float. The chain scores a start guess with rival_log_likelihoods and each proposal
    with proposal_log_likelihoods; both become a one-entry list holding the stub's value, so the
    accept rule is tested on its own, apart from the per-seat reuse.
    """
    def start_scorer(net, history_window, guess, trace, deciding_seat, epsilon):
        return [stub(net, history_window, guess, trace, deciding_seat, epsilon)]

    def proposal_scorer(net, history_window, guess, guess_totals, proposal, trace, deciding_seat, epsilon):
        return [stub(net, history_window, proposal, trace, deciding_seat, epsilon)]

    monkeypatch.setattr(weighted_guess, "rival_log_likelihoods", start_scorer)
    monkeypatch.setattr(weighted_guess, "proposal_log_likelihoods", proposal_scorer)


def first_unseen_cell(labels):
    """The first cell of an owner-label vector that the seat cannot see."""
    for cell in range(len(labels)):
        if labels[cell] != NOT_UNSEEN:
            return cell


# catches: a swap into a ruled-out deal being kept. Once a chain explains the moves it must stay
# explaining them, so every chain ends feasible (ESS = chains) and card X is always with its true
# owner; a chain that may step back out ends ruled out about as often as X sits elsewhere.
def test_mcmc_never_keeps_a_ruled_out_swap(monkeypatch):
    state, trace, seat = mid_game_decision()
    true_labels = owner_labels(state, seat)
    card_x = first_unseen_cell(true_labels)

    def keeps_card_x(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        if owner_labels(guess, deciding_seat)[card_x] == true_labels[card_x]:
            return 0.0
        else:
            return IMPOSSIBLE

    patch_chain_scorer(monkeypatch, keeps_card_x)
    odds, ess = mcmc_owner_odds(None, HISTORY_WINDOW, state, trace, seat, DEFAULT_PLAY_MODEL,
                                MCMC_TEST_CHAINS, MCMC_TEST_STEPS, random.Random(GUESS_SEED))
    assert ess == MCMC_TEST_CHAINS
    assert abs(odds[card_x, true_labels[card_x]] - 1.0) < 1e-12


# catches: the start deal ignored, so a continued chain would restart from a fresh uniform guess.
def test_mcmc_starts_from_the_given_deal(monkeypatch):
    state, trace, seat = mid_game_decision()
    start_deal = partial_redeal(state, seat, UNIFORM, random.Random(GUESS_SEED))

    def every_deal_fits(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        return 0.0

    # With no swaps a chain ends where it starts, so both chains must return the start deal.
    patch_chain_scorer(monkeypatch, every_deal_fits)
    unused_feasible, endpoints = mcmc_guessed_deals(
        None, HISTORY_WINDOW, state, trace, seat, DEFAULT_PLAY_MODEL, chains=2, steps=0,
        rng=random.Random(GUESS_SEED + 1), start_deal=start_deal)
    assert len(endpoints) == 2
    for endpoint in endpoints:
        assert endpoint.hands == start_deal.hands


# catches: a wrong acceptance ratio (inverted, or ignoring L_old).
# With L doubled whenever card X sits with rival A, and every count-consistent deal equally likely
# before that, X is with A with probability 2 n_A / (2 n_A + (N - n_A)) = 2 n_A / (n_A + N).
def test_mcmc_matches_the_known_posterior(monkeypatch):
    state, trace, seat = mid_game_decision()
    true_labels = owner_labels(state, seat)
    card_x = first_unseen_cell(true_labels)
    rival_a = 0
    cards_of_a = 0
    unseen_cards = 0
    for owner in true_labels:
        if owner != NOT_UNSEEN:
            unseen_cards = unseen_cards + 1
            if owner == rival_a:
                cards_of_a = cards_of_a + 1
    expected = FAVOURED_RATIO * cards_of_a / ((FAVOURED_RATIO - 1.0) * cards_of_a + unseen_cards)

    favoured_log_likelihood = math.log(FAVOURED_RATIO)

    def favours_a(net, history_window, guess, guess_trace, deciding_seat, epsilon):
        if owner_labels(guess, deciding_seat)[card_x] == rival_a:
            return favoured_log_likelihood
        else:
            return 0.0

    patch_chain_scorer(monkeypatch, favours_a)
    odds, unused_ess = mcmc_owner_odds(None, HISTORY_WINDOW, state, trace, seat, DEFAULT_PLAY_MODEL,
                                       KNOWN_ANSWER_CHAINS, KNOWN_ANSWER_STEPS, random.Random(GUESS_SEED))
    standard_error = math.sqrt(expected * (1.0 - expected) / KNOWN_ANSWER_CHAINS)
    print(f"expected {expected:.3f}, measured {odds[card_x, rival_a]:.3f}, se {standard_error:.3f}")
    assert abs(odds[card_x, rival_a] - expected) < STANDARD_ERRORS * standard_error


def one_call_per_move_log_likelihoods(net, history_window, guess, trace, deciding_seat, epsilon):
    """
    Reference for rival_log_likelihoods: the pre-1b loop, one field_move_probabilities call (one
    net call) per rival move, totals kept per seat. Returns None when the guess is ruled out.
    """
    start_hands = []
    for seat in range(len(guess.hands)):
        start_hands.append(list(guess.hands[seat]))
    for seat, action in trace:
        if action != PASS:
            start_hands[seat].extend(action.cards)
    for hand in start_hands:
        hand.sort()
    leader_seat, opening_card = find_opening(start_hands)
    state = HandState(start_hands, guess.num_decks, leader_seat, opening_card, guess.aside)

    totals = []
    for unused_seat in range(len(guess.hands)):
        totals.append(0.0)
    history = []
    for seat, action in trace:
        if state.turn != seat:
            return None
        if seat != deciding_seat:
            actions = legal_actions(state)
            if action not in actions:
                return None
            probabilities = field_move_probabilities(net, history_window, observe(state, history), actions, epsilon)
            move_probability = probabilities[actions.index(action)]
            if move_probability == 0.0:
                return None
            totals[seat] = totals[seat] + math.log(move_probability)
        history.append((seat, action))
        apply_action(state, action)
    return totals


# catches: Q rows matched to the wrong turn after padding, a forced move dropped or counted twice,
# a different tie order from the field's, the deciding seat's own moves scored, a move credited to
# the wrong seat, or a rule-out check lost in the batched path.
def test_batched_score_matches_one_call_per_move():
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshots = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)
    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    rng = random.Random(GUESS_SEED)

    possible_guesses = 0
    ruled_out_guesses = 0
    for snapshot_index in range(0, len(snapshots), SNAPSHOT_STRIDE):
        snapshot = snapshots[snapshot_index]
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in snapshot["trace"]:
            apply_action(state, action)

        guesses = [state]
        for unused_guess in range(GUESSES_PER_KIND):
            guesses.append(partial_redeal(state, snapshot["seat"], NEAR_TRUE, rng))
            guesses.append(partial_redeal(state, snapshot["seat"], UNIFORM, rng))

        for guess in guesses:
            batched = rival_log_likelihoods(net, HISTORY_WINDOW, guess, snapshot["trace"], snapshot["seat"], DEFAULT_PLAY_MODEL)
            reference = one_call_per_move_log_likelihoods(
                net, HISTORY_WINDOW, guess, snapshot["trace"], snapshot["seat"], FIELD_EPSILON)
            if reference is None:
                ruled_out_guesses = ruled_out_guesses + 1
                assert batched == [IMPOSSIBLE] * FOUR_PLAYERS
            else:
                possible_guesses = possible_guesses + 1
                assert batched[snapshot["seat"]] == 0.0
                for seat in range(FOUR_PLAYERS):
                    assert abs(batched[seat] - reference[seat]) < BATCH_TOLERANCE

    # Both branches must have been exercised, or the check says nothing about one of them.
    assert possible_guesses > 0
    assert ruled_out_guesses > 0


# catches: an untouched rival whose score actually changed (an aside swap mapped to the wrong seat,
# or a rival's view that depends on another hand), a touched rival left out of the rescore, or
# totals carried over from the wrong guess.
def test_proposal_reuse_matches_a_fresh_score():
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshots = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)
    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    rng = random.Random(GUESS_SEED)

    feasible_proposals = 0
    ruled_out_proposals = 0
    for snapshot_index in range(0, len(snapshots), SNAPSHOT_STRIDE):
        snapshot = snapshots[snapshot_index]
        seat = snapshot["seat"]
        trace = snapshot["trace"]
        dealt = deal_from_order(deck_order, FOUR_PLAYERS)
        state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
        for unused_seat, action in trace:
            apply_action(state, action)

        # Start from the true deal, which always explains the moves, and walk a short chain of
        # swaps that keeps only explaining deals, so every proposal comes from a feasible guess.
        guess = state
        guess_totals = rival_log_likelihoods(net, HISTORY_WINDOW, guess, trace, seat, DEFAULT_PLAY_MODEL)
        for unused_swap in range(SWAPS_PER_GUESS):
            proposal = swap_unseen_cards(guess, seat, rng)
            reused = proposal_log_likelihoods(
                net, HISTORY_WINDOW, guess, guess_totals, proposal, trace, seat, DEFAULT_PLAY_MODEL)
            fresh = rival_log_likelihoods(net, HISTORY_WINDOW, proposal, trace, seat, DEFAULT_PLAY_MODEL)
            if fresh[0] == IMPOSSIBLE:
                ruled_out_proposals = ruled_out_proposals + 1
                assert reused == fresh
            else:
                feasible_proposals = feasible_proposals + 1
                for other_seat in range(FOUR_PLAYERS):
                    assert abs(reused[other_seat] - fresh[other_seat]) < BATCH_TOLERANCE
                guess = proposal
                guess_totals = reused

    # Both branches must have been exercised, or the check says nothing about one of them.
    assert feasible_proposals > 0
    assert ruled_out_proposals > 0


# catches: Q multiplied by T instead of divided, a missing normalization, or exp taken before the
# largest term is subtracted (overflow at a tiny T, or a far-off move rounded to probability 0).
def test_soft_log_odds_known_answer_and_never_zero():
    q_values = [1.0, 0.5, 0.0]
    # Q / T = 2, 1, 0, so the chances are e^2, e^1, e^0 over their sum.
    log_total = math.log(math.exp(2.0) + math.exp(1.0) + math.exp(0.0))
    expected = [2.0 - log_total, 1.0 - log_total, 0.0 - log_total]
    log_odds = soft_log_odds_from_q(q_values, KNOWN_ANSWER_TEMPERATURE)
    for index in range(len(q_values)):
        assert abs(log_odds[index] - expected[index]) < LOG_TOLERANCE

    tiny_log_odds = soft_log_odds_from_q(q_values, TINY_TEMPERATURE)
    for value in tiny_log_odds:
        assert math.isfinite(value)
    # The worst move is 1.0 point below the best: about -1 / T in logs, not -inf.
    assert abs(tiny_log_odds[2] - (-1.0 / TINY_TEMPERATURE)) < 1.0


# catches: the guesser still ruling guesses out by the top-3 rule when given Softmax (the play
# model ignored on the batched path), or Softmax dropping a guess the hard model keeps.
def test_softmax_keeps_guesses_the_top_three_model_rules_out():
    net = untrained_net()
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshot = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)[MID_GAME_SNAPSHOT]
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    for unused_seat, action in snapshot["trace"]:
        apply_action(state, action)
    rng = random.Random(GUESS_SEED)

    kept_by_softmax_only = 0
    for unused_guess in range(TEST_SAMPLES):
        guess = partial_redeal(state, snapshot["seat"], UNIFORM, rng)
        hard = guess_log_likelihood(net, HISTORY_WINDOW, guess, snapshot["trace"], snapshot["seat"], DEFAULT_PLAY_MODEL)
        soft = guess_log_likelihood(
            net, HISTORY_WINDOW, guess, snapshot["trace"], snapshot["seat"], Softmax(SOFT_TEMPERATURE))
        # Every guess the hard model keeps, the soft one keeps too.
        if hard != IMPOSSIBLE:
            assert soft != IMPOSSIBLE
        if hard == IMPOSSIBLE and soft != IMPOSSIBLE:
            kept_by_softmax_only = kept_by_softmax_only + 1
    assert kept_by_softmax_only > 0


# catches: asking the wrong seat's bot, or handing a bot the wrong hand, table or history. Greedy
# and the net play a position the same way every time, so on the true hands they must match every
# move they made: each choice adds exactly log(1 - slip).
def test_bot_styles_match_every_move_the_bots_made():
    net = untrained_net()

    def net_agent(observation, actions, rng):
        return checkpoint_agent(net, HISTORY_WINDOW, observation, actions, rng)

    seat_agents = [net_agent, heuristic_agent, greedy_agent, net_agent]
    seat_bots = []
    for agent in seat_agents:
        seat_bots.append([agent])
    play_model = BotStyles(seat_bots, TEST_SLIP)

    # The last turn of the searcher seat, so the move list is as long as possible.
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshot = field_game_decisions(
        net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON, seat_agents, [SEARCHER_SEAT])[-1]

    # Replay the true deal, counting each seat's turns with a choice.
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    choices = [0, 0, 0, 0]
    for seat, action in snapshot["trace"]:
        if len(legal_actions(state)) > 1:
            choices[seat] = choices[seat] + 1
        apply_action(state, action)

    totals = rival_log_likelihoods(net, HISTORY_WINDOW, state, snapshot["trace"], SEARCHER_SEAT, play_model)
    for seat in [2, 3]:
        assert choices[seat] > 0
        assert abs(totals[seat] - choices[seat] * math.log(1.0 - TEST_SLIP)) < LOG_TOLERANCE


# catches: slip shared over the wrong number of moves, or the bots' chances added, not averaged
# (either way the chances of a turn's moves stop summing to 1).
def test_blended_move_chances_sum_to_one():
    actions = ["first", "second", "third", "fourth"]

    def picks_first(observation, actions, rng):
        return actions[0]

    def picks_second(observation, actions, rng):
        return actions[1]

    bots = [picks_first, picks_first, picks_second]
    chances = []
    for action in actions:
        chances.append(math.exp(bot_style_log_odds(bots, TEST_SLIP, None, actions, action)))
    assert abs(sum(chances) - 1.0) < LOG_TOLERANCE
    # Two of three bots pick the first move; the third bot slips onto it with chance slip / 3.
    assert abs(chances[0] - (2 * (1.0 - TEST_SLIP) + TEST_SLIP / 3) / 3) < LOG_TOLERANCE


# catches: a bot's rng shared between questions, so the same guess scores differently each time
# and the chains keep or drop swaps on noise.
def test_a_random_bot_answers_the_same_position_the_same_way():
    actions = list(range(100))

    def random_bot(observation, actions, rng):
        return rng.choice(actions)

    first_answer = []
    second_answer = []
    for action in actions:
        first_answer.append(bot_style_log_odds([random_bot], TEST_SLIP, None, actions, action))
        second_answer.append(bot_style_log_odds([random_bot], TEST_SLIP, None, actions, action))
    assert first_answer == second_answer
    # Exactly one move is the bot's own pick, however many times it is asked.
    assert first_answer.count(max(first_answer)) == 1


# catches: an answer reused in a different position (a key missing the hand, the table or the
# history), which would change scores; and a memory that never recognises a repeat.
def test_remembered_answers_change_no_score():
    net = untrained_net()
    bot_calls = []

    def net_agent(observation, actions, rng):
        bot_calls.append(observation)
        return checkpoint_agent(net, HISTORY_WINDOW, observation, actions, rng)

    fresh_bots = [heuristic_agent, greedy_agent, net_agent]
    remembering_bots = []
    for bot in fresh_bots:
        remembering_bots.append(remember_answers(bot))
    fresh_model = BotStyles([fresh_bots] * FOUR_PLAYERS, TEST_SLIP)
    remembering_model = BotStyles([remembering_bots] * FOUR_PLAYERS, TEST_SLIP)

    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    snapshot = field_game_decisions(net, HISTORY_WINDOW, deck_order, DEAL_INDEX, DEV_SEED, FIELD_EPSILON)[-1]
    dealt = deal_from_order(deck_order, FOUR_PLAYERS)
    num_decks = CONFIGS[FOUR_PLAYERS].num_decks
    state = HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)
    for unused_seat, action in snapshot["trace"]:
        apply_action(state, action)

    # The true deal first (never ruled out), then random guesses, all through one shared memory.
    guesses = [state]
    rng = random.Random(GUESS_SEED)
    for unused_guess in range(MEMORY_GUESSES):
        guesses.append(partial_redeal(state, snapshot["seat"], UNIFORM, rng))
    for guess in guesses:
        fresh = rival_log_likelihoods(
            net, HISTORY_WINDOW, guess, snapshot["trace"], snapshot["seat"], fresh_model)
        remembered = rival_log_likelihoods(
            net, HISTORY_WINDOW, guess, snapshot["trace"], snapshot["seat"], remembering_model)
        assert remembered == fresh

    # Scoring the true deal again is all repeats, so the net bot is never asked.
    bot_calls.clear()
    rival_log_likelihoods(net, HISTORY_WINDOW, state, snapshot["trace"], snapshot["seat"], remembering_model)
    assert bot_calls == []
