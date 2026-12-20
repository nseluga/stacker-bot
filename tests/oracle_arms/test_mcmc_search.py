"""
Tests for scripts/oracle_arms/mcmc_search.py, the honest late-game MCMC search (cutoff dial,
Dial 2b; decision log 2026-12-12 "Decision: the cutoff dial").

Two things the Dial 5 eval relies on: the true rival hands never reach a pick (only the seat's
view does), and a turn searches over the explaining endpoints only, falling back to every endpoint
when none explains the moves.
"""

import copy
import random

from evaluate_agents import select_deals
from oracle_arms import mcmc_search
from oracle_arms.cheating_search import partial_redeal
from oracle_arms.mcmc_search import DEFAULT_CUTOFF, MCMCSearchAgent

from stacker.dmc import HISTORY_WINDOW, checkpoint_agent
from stacker.encode import unseen_cards
from stacker.game import apply_action, legal_actions, observe

from test_cheating_search import DEV_SEED, NUM_PLAYERS, dealt_state, untrained_net

# Small chains keep the test fast; the no-leak property does not depend on their size.
TEST_CHAINS = 4
TEST_STEPS = 20
# Seeds of the rngs the test owns: the game rng, the re-deal of the second true state, the agent.
TEST_RNG_SEED = 0
REDEAL_RNG_SEED = 1
AGENT_SEED = 0
DEAL_INDEX = 0
UNIFORM_GUESS = 0.0
# The guess-choice test: 4 chain endpoints, the first 2 of which explain the moves.
STUB_ENDPOINTS = ["deal_a", "deal_b", "deal_c", "deal_d"]
STUB_FEASIBLE = ["deal_a", "deal_b"]


def late_decision(net):
    """
    Plays dev deal DEAL_INDEX with the net in every seat until a seat must choose (2+ legal moves)
    with at most DEFAULT_CUTOFF cards unseen, so the agent will search there.
    Returns (state, trace, actions): the live HandState, the move list so far, the legal moves.
    """
    deck_order = select_deals(NUM_PLAYERS, DEAL_INDEX + 1, DEV_SEED, confirm=False)[DEAL_INDEX]
    state = dealt_state(deck_order)
    trace = []
    game_rng = random.Random(TEST_RNG_SEED)
    while state.turn is not None:
        actions = legal_actions(state)
        observation = observe(state, trace)
        if len(actions) > 1 and len(unseen_cards(observation)) <= DEFAULT_CUTOFF:
            return state, trace, actions
        action = checkpoint_agent(net, HISTORY_WINDOW, observation, actions, game_rng)
        trace.append((state.turn, action))
        apply_action(state, action)
    raise AssertionError("the test deal never reached a late decision")


# catches: any read of the true rival hands (a chain started from the true deal, the true state
# scored instead of a guess, keep_true above 0): two true states that differ only in who holds the
# unseen cards must give the same guesses, values and move.
def test_true_rival_hands_never_change_a_pick():
    net = untrained_net()
    state, trace, actions = late_decision(net)
    seat = state.turn

    # A second true state: every unseen card re-dealt, counts kept, public history unchanged.
    other_state = partial_redeal(state, seat, UNIFORM_GUESS, random.Random(REDEAL_RNG_SEED))
    assert other_state.hands != state.hands

    results = []
    for true_state in (state, other_state):
        agent = MCMCSearchAgent(net, HISTORY_WINDOW, seed=AGENT_SEED, chains=TEST_CHAINS, steps=TEST_STEPS)
        agent.true_state = true_state
        move = agent(observe(true_state, trace), actions, random.Random(TEST_RNG_SEED))
        # The guesses themselves are compared too: an untrained net's playouts can tie at 0
        # points and hide a leak in the values.
        guessed_deals = []
        for deal in agent.sampled_states:
            guessed_deals.append(vars(deal))
        results.append((move, agent.last_values, agent.feasible_counts, guessed_deals))
    print(f"feasible endpoints: {results[0][2]}, values: {results[0][1]}")
    assert agent.searched_turns == 1
    assert results[0] == results[1]


# catches: ruled-out endpoints averaged in beside explaining ones, or an empty or crashing search
# when no endpoint explains the moves.
def test_explaining_endpoints_first_then_every_endpoint(monkeypatch):
    stub_results = [(STUB_FEASIBLE, STUB_ENDPOINTS), ([], STUB_ENDPOINTS)]

    def stub_guessed_deals(net, history_window, state, trace, deciding_seat, epsilon, chains, steps, rng):
        return stub_results.pop(0)

    monkeypatch.setattr(mcmc_search, "mcmc_guessed_deals", stub_guessed_deals)
    net = untrained_net()
    state, trace, unused_actions = late_decision(net)
    agent = MCMCSearchAgent(net, HISTORY_WINDOW, chains=len(STUB_ENDPOINTS))
    agent.true_state = state
    observation = observe(state, trace)

    assert agent.sample_states(observation) == STUB_FEASIBLE
    assert agent.sample_states(observation) == STUB_ENDPOINTS
    assert agent.feasible_counts == [len(STUB_FEASIBLE), 0]
