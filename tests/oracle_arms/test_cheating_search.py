"""Tests for scripts/oracle_arms/cheating_search.py (stage plan `specialist_levers`, stage 2c, piece 8)."""

import copy
import random

import torch

from evaluate_agents import select_deals
from oracle_arms.cheating_search import CheatingSearchAgent, noisy_specialist, ranked_move_indices
from oracle_arms.run_cheating_search import paired_gap

from stacker.cards import CONFIGS, deal_from_order
from stacker.dmc import HISTORY_WINDOW, checkpoint_agent
from stacker.game import HandState, play_out
from stacker.net import QNet

NUM_PLAYERS = 4
DEV_SEED = 22
NET_SEED = 0
TEST_DEALS = 2
SEARCH_SEAT = 0


def untrained_net():
    """An untrained specialist-width net, weights fixed by NET_SEED."""
    torch.manual_seed(NET_SEED)
    net = QNet()
    net.eval()
    return net


def dealt_state(deck_order):
    """The fresh HandState of one 4-player deal."""
    dealt = deal_from_order(deck_order, NUM_PLAYERS)
    num_decks = CONFIGS[NUM_PLAYERS].num_decks
    return HandState(dealt.hands, num_decks, dealt.leader_seat, dealt.opening_card, dealt.aside)


def random_field_agent(observation, actions, rng):
    """A field seat that plays a random legal move from the game rng, so any rng drift shows."""
    return rng.choice(actions)


def play_deal(deck_order, deal_index, seat_zero_agent, on_seat_zero_turn=None):
    """
    Plays one deal with seat_zero_agent in SEARCH_SEAT and random_field_agent elsewhere.
    on_seat_zero_turn, if given, is called as (live state, actions, chosen action) after each
    seat-0 turn, before the move is applied. Returns play_out's trace.
    """
    state = dealt_state(deck_order)
    if getattr(seat_zero_agent, "needs_true_state", False):
        seat_zero_agent.true_state = state

    def seat_zero(observation, actions, rng):
        action = seat_zero_agent(observation, actions, rng)
        if on_seat_zero_turn is not None:
            on_seat_zero_turn(state, actions, action)
        return action

    seats = [seat_zero]
    for _seat in range(NUM_PLAYERS - 1):
        seats.append(random_field_agent)
    trace, unused_points = play_out(state, seats, random.Random(f"{DEV_SEED}:{deal_index}"))
    return trace


# catches: search changing the move when it has only one candidate, an index mismatch between the
# Q ranking and the move list, and the game rng falling out of step with the specialist's (the
# random field seats would then play different moves).
def test_one_candidate_plays_exactly_the_specialist():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)

    def specialist(observation, actions, rng):
        return checkpoint_agent(net, HISTORY_WINDOW, observation, actions, rng)

    for deal_index in range(TEST_DEALS):
        search_trace = play_deal(deals[deal_index], deal_index, CheatingSearchAgent(net, HISTORY_WINDOW, 1))
        specialist_trace = play_deal(deals[deal_index], deal_index, specialist)
        assert search_trace == specialist_trace


# catches: a playout changing the live hand (the real game would then go on from a corrupted
# state), picking the lowest-scoring move instead of the highest, and stale values or a wrong
# searched-turn count on forced turns.
def test_search_leaves_the_hand_alone_and_plays_the_best_playout():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    searched_turns = []
    counted_turns = 0

    for deal_index in range(TEST_DEALS):
        agent = CheatingSearchAgent(net, HISTORY_WINDOW)
        before = {}

        # Snapshot the live hand as the search seat starts to think, by wrapping its playouts.
        original_playout = agent.playout_points

        def checked_playout(observation, move):
            if "state" not in before:
                before["state"] = copy.deepcopy(agent.true_state)
            return original_playout(observation, move)

        agent.playout_points = checked_playout

        def after_turn(live_state, actions, chosen_action):
            if "state" in before:
                # Nothing has been applied yet: play_out applies the move after the agent returns.
                assert vars(live_state) == vars(before["state"])
                before.clear()
                searched_turns.append((list(agent.last_values), actions.index(chosen_action)))
            else:
                # No playout ran, so no search: the turn must leave no values behind.
                assert agent.last_values == []

        play_deal(deals[deal_index], deal_index, agent, after_turn)
        counted_turns += agent.searched_turns

    assert searched_turns
    # The agent's own count matches the turns that ran playouts.
    assert counted_turns == len(searched_turns)
    for values, chosen_index in searched_turns:
        best_points = values[0][1]
        chosen_points = None
        for index, move_points in values:
            if move_points > best_points:
                best_points = move_points
            if index == chosen_index:
                chosen_points = move_points
        assert chosen_points == best_points


# catches: noise applied at epsilon 0, and an index mismatch between the ranking and the moves.
def test_noisy_specialist_at_zero_is_the_specialist():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)

    def specialist(observation, actions, rng):
        return checkpoint_agent(net, HISTORY_WINDOW, observation, actions, rng)

    for deal_index in range(TEST_DEALS):
        noisy_trace = play_deal(deals[deal_index], deal_index, noisy_specialist(net, HISTORY_WINDOW, 0.0))
        specialist_trace = play_deal(deals[deal_index], deal_index, specialist)
        assert noisy_trace == specialist_trace


# catches: noise landing on the top move, or on ranks other than 2nd and 3rd.
def test_noisy_specialist_at_one_plays_only_ranks_two_and_three():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    noisy_agent = noisy_specialist(net, HISTORY_WINDOW, 1.0)
    choice_turns = []

    def checked_agent(observation, actions, rng):
        action = noisy_agent(observation, actions, rng)
        if len(actions) > 1:
            ranking = ranked_move_indices(net, HISTORY_WINDOW, observation, actions)
            choice_turns.append(ranking.index(actions.index(action)))
        return action

    for deal_index in range(TEST_DEALS):
        play_deal(deals[deal_index], deal_index, checked_agent)
    assert choice_turns
    for rank in choice_turns:
        assert rank == 1 or rank == 2


# catches: the two games of a pair drawing different field noise (the pairing would then add
# noise, or bias, instead of cancelling it).
def test_paired_gap_is_zero_for_the_specialist_against_itself():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    field_agent = noisy_specialist(net, HISTORY_WINDOW, 0.5)

    def specialist(observation, actions, rng):
        return checkpoint_agent(net, HISTORY_WINDOW, observation, actions, rng)

    for deal_index in range(TEST_DEALS):
        assert paired_gap(deals[deal_index], deal_index, DEV_SEED, specialist, specialist, field_agent) == 0.0
