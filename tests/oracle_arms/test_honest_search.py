"""
Tests for the honest search in scripts/oracle_arms/cheating_search.py: partial_redeal and
HonestSearchAgent (stage plan `specialist_levers`, stage 2c piece 9, the keep_true curve).

The honest search scores each of the specialist's top moves over guessed deals. These tests pin
the three things the curve relies on: a guess matches everything the seat can see; at keep_true 0
the true owners of unseen cards never reach a choice, and at keep_true 1 the player is exactly
the cheating search; every move of a turn is scored on the same guesses.
"""

import copy
import random

from evaluate_agents import select_deals
from oracle_arms.cheating_search import CheatingSearchAgent, HonestSearchAgent, partial_redeal

from stacker.dmc import HISTORY_WINDOW, checkpoint_agent
from stacker.game import legal_actions, observe

from test_cheating_search import DEV_SEED, NUM_PLAYERS, TEST_DEALS, dealt_state, play_deal, untrained_net

# Guesses per turn: 2 is the fewest that can show a mixing or averaging bug, and keeps tests fast.
SAMPLES = 2
# keep_true values: a uniform guess, a half-true guess, the true deal.
UNIFORM_GUESS = 0.0
HALF_TRUE_GUESS = 0.5
TRUE_DEAL = 1.0
# Seed of the rngs the tests hand to partial_redeal and to the agent as the game rng.
TEST_RNG_SEED = 0
# HandState fields a guess may change; every other field is public and must stay as it is.
HIDDEN_FIELDS = ("hands", "aside")


def unseen_cards(state, seat):
    """Every card `seat` cannot see in state (rivals' hands and the aside), sorted."""
    cards = []
    for other_seat in range(NUM_PLAYERS):
        if other_seat != seat:
            cards.extend(state.hands[other_seat])
    cards.extend(state.aside)
    cards.sort()
    return cards


def public_fields(state):
    """The HandState fields a guess must not change, as a dict."""
    fields = {}
    for name, value in vars(state).items():
        if name not in HIDDEN_FIELDS:
            fields[name] = value
    return fields


# catches: wrong averaging over guesses, or a mismatch between candidates and their scores: at
# keep_true 1 every guess is the true deal, so the honest search must play as the cheating search.
def test_keep_true_one_plays_as_the_cheating_search():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    for deal_index in range(TEST_DEALS):
        honest = HonestSearchAgent(net, HISTORY_WINDOW, samples=SAMPLES, keep_true=TRUE_DEAL)
        honest_trace = play_deal(deals[deal_index], deal_index, honest)
        cheating_trace = play_deal(deals[deal_index], deal_index, CheatingSearchAgent(net, HISTORY_WINDOW))
        assert honest_trace == cheating_trace
        # Guard: the deals must hold searched turns, or the equality above proves nothing.
        assert honest.searched_turns > 0


# catches: a guess that changes card counts, loses or duplicates a card, touches the seat's own
# hand or the public state; keep_true 1 not giving the true deal; keep_true below 1 never moving
# a card.
def test_partial_redeal_keeps_counts_cards_and_the_seat_view():
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    for deal_index in range(TEST_DEALS):
        state = dealt_state(deals[deal_index])
        seat = state.turn
        rng = random.Random(deal_index)

        # keep_true 1 is the true deal, field for field.
        assert vars(partial_redeal(state, seat, TRUE_DEAL, rng)) == vars(state)

        # Below 1, a guess keeps the seat's view: its own hand, the same unseen cards, every
        # place's card count, and the public state. It must also move at least one card.
        moved = False
        for keep_true in (UNIFORM_GUESS, HALF_TRUE_GUESS):
            guess = partial_redeal(state, seat, keep_true, rng)
            assert guess.hands[seat] == state.hands[seat]
            assert unseen_cards(guess, seat) == unseen_cards(state, seat)
            for other_seat in range(NUM_PLAYERS):
                assert len(guess.hands[other_seat]) == len(state.hands[other_seat])
            assert len(guess.aside) == len(state.aside)
            assert public_fields(guess) == public_fields(state)
            if guess.hands != state.hands:
                moved = True
        assert moved


# catches: the honest search at keep_true 0 reading who truly holds the unseen cards: two deals
# that differ only there must give the same guess, the same playout values and the same pick
# under the same seed.
def test_who_holds_the_unseen_cards_never_changes_a_pick():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    for deal_index in range(TEST_DEALS):
        # A second true deal: two rivals swap hands. At the start every hand holds 13 cards, so
        # the counts, and everything the seat sees, stay the same.
        state = dealt_state(deals[deal_index])
        seat = state.turn
        rivals = []
        for other_seat in range(NUM_PLAYERS):
            if other_seat != seat:
                rivals.append(other_seat)
        swapped = copy.deepcopy(state)
        swapped.hands[rivals[0]] = state.hands[rivals[1]]
        swapped.hands[rivals[1]] = state.hands[rivals[0]]
        assert swapped.hands != state.hands

        # The guesses themselves match.
        guess = partial_redeal(state, seat, UNIFORM_GUESS, random.Random(TEST_RNG_SEED))
        swapped_guess = partial_redeal(swapped, seat, UNIFORM_GUESS, random.Random(TEST_RNG_SEED))
        assert vars(guess) == vars(swapped_guess)

        # So do the search's values and pick on the seat's first turn.
        picks = []
        for true_state in (state, swapped):
            agent = HonestSearchAgent(net, HISTORY_WINDOW, samples=SAMPLES, seed=deal_index)
            agent.true_state = true_state
            actions = legal_actions(true_state)
            move = agent(observe(true_state, []), actions, random.Random(TEST_RNG_SEED))
            picks.append((move, agent.last_values))
        assert picks[0] == picks[1]


# catches: each candidate drawing its own guesses, which would add luck between the moves of one
# turn instead of cancelling it.
def test_every_candidate_of_a_turn_sees_the_same_guesses():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)
    agent = HonestSearchAgent(net, HISTORY_WINDOW, samples=SAMPLES)

    # Record which start state each playout ran from, tagged with the turn. searched_turns only
    # counts up after a turn's candidates are scored, so it names the turn during scoring.
    playout_starts = []
    original_playout_from = agent.playout_from

    def recording_playout_from(start_state, observation, move):
        playout_starts.append((agent.searched_turns, id(start_state)))
        return original_playout_from(start_state, observation, move)

    agent.playout_from = recording_playout_from
    play_deal(deals[0], 0, agent)

    starts_by_turn = {}
    for turn, state_id in playout_starts:
        if turn not in starts_by_turn:
            starts_by_turn[turn] = []
        starts_by_turn[turn].append(state_id)
    assert starts_by_turn

    # Candidates run one after another, each over the same SAMPLES guesses in the same order.
    for state_ids in starts_by_turn.values():
        assert len(state_ids) % SAMPLES == 0
        first_candidate = state_ids[:SAMPLES]
        assert len(set(first_candidate)) == SAMPLES
        candidates = len(state_ids) // SAMPLES
        assert state_ids == first_candidate * candidates


# catches: guesses drawing on the game rng (the field would then play differently), or a search
# running with one candidate.
def test_one_candidate_honest_search_plays_exactly_the_specialist():
    net = untrained_net()
    deals = select_deals(NUM_PLAYERS, TEST_DEALS, DEV_SEED, confirm=False)

    def specialist(observation, actions, rng):
        return checkpoint_agent(net, HISTORY_WINDOW, observation, actions, rng)

    for deal_index in range(TEST_DEALS):
        one_candidate_search = HonestSearchAgent(net, HISTORY_WINDOW, top_moves=1, samples=SAMPLES)
        honest_trace = play_deal(deals[deal_index], deal_index, one_candidate_search)
        assert honest_trace == play_deal(deals[deal_index], deal_index, specialist)
