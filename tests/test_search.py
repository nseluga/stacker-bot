"""
Tests for belief search (stage plan belief_search, stage 1).

Positions come from new_hand with a dev seed, played forward with the greedy agent so the
opponents hold different card counts. Dev seeds only: seeds 0-2 are kept for confirm runs.
"""

import random
from collections import Counter

from stacker.agents import greedy_agent
from stacker.cards import build_deck
from stacker.game import PASS, apply_action, legal_actions, new_hand, observe
from stacker.search import rebuild_state, sample_hidden_hands

# 4 players, 1 deck: the format the dev net plays.
NUM_PLAYERS = 4
# Dev seeds for the positions (confirm seeds 0-2 stay untouched).
POSITION_SEEDS = (10, 11, 12)
# Moves played before the position is frozen: enough that opponents hold unequal counts.
MOVES_BEFORE_POSITION = 9
# Guesses per position in the conservation test.
CONSERVATION_SAMPLES = 200
# Guesses for the uniform-deal test, and how far each share may drift from its expected value.
# At 20,000 samples one share's standard deviation is at most about 0.0035, so 0.015 is ~4 sd.
UNIFORM_SAMPLES = 20000
UNIFORM_TOLERANCE = 0.015
# Fixed seed for the sampler's rng, so both tests are deterministic.
SAMPLER_SEED = 13


def position_after(seed, moves):
    """
    Deals a 4p hand from seed, plays `moves` greedy moves, and returns the Observation of the seat
    to act next. Greedy ignores rng, so the position depends only on seed.
    """
    rng = random.Random(seed)
    state = new_hand(NUM_PLAYERS, rng)
    history = []
    for _ in range(moves):
        observation = observe(state, history)
        action = greedy_agent(observation, legal_actions(state), rng)
        history.append((state.turn, action))
        apply_action(state, action)
    return observe(state, history)


def played_cards(observation):
    """Every card played so far this hand, from the public history."""
    cards = []
    for _seat, action in observation.history:
        if action != PASS:
            for card in action.cards:
                cards.append(card)
    return cards


def test_sample_conserves_the_deck():
    """
    catches: wrong hand sizes, dealing our own or played cards, a card dealt twice or lost, a seat
    off by one.
    """
    sampler_rng = random.Random(SAMPLER_SEED)
    for seed in POSITION_SEEDS:
        observation = position_after(seed, MOVES_BEFORE_POSITION)
        full_deck = Counter(build_deck(observation.num_decks))
        for _ in range(CONSERVATION_SAMPLES):
            hands, aside = sample_hidden_hands(observation, sampler_rng)

            # Every seat holds exactly its public card count, and our hand is the real one.
            assert len(hands) == len(observation.cards_left)
            for seat in range(len(hands)):
                assert len(hands[seat]) == observation.cards_left[seat]
            assert hands[observation.seat] == list(observation.hand)

            # All hands, the aside and the played cards together make the deck exactly once.
            every_card = Counter(aside) + Counter(played_cards(observation))
            for hand in hands:
                every_card += Counter(hand)
            assert every_card == full_deck


def test_sample_deals_uniformly():
    """
    Each unseen card should land with each opponent at that opponent's share of the unseen cards.
    catches: a missing or partial shuffle, or dealing from a sorted pool, which would give each
    opponent fixed cards.
    """
    observation = position_after(POSITION_SEEDS[0], MOVES_BEFORE_POSITION)
    opponents = []
    for seat in range(len(observation.cards_left)):
        if seat != observation.seat:
            opponents.append(seat)
    # The position must give opponents unequal counts, or a seat mix-up would go unseen.
    opponent_sizes = set()
    for seat in opponents:
        opponent_sizes.add(observation.cards_left[seat])
    assert len(opponent_sizes) > 1

    # Count how often each (card, opponent) pair occurs over many guesses.
    sampler_rng = random.Random(SAMPLER_SEED)
    landed = Counter()
    for _ in range(UNIFORM_SAMPLES):
        hands, _aside = sample_hidden_hands(observation, sampler_rng)
        for seat in opponents:
            for card in hands[seat]:
                landed[(card, seat)] += 1

    # In 4p/1d nothing is set aside, so the unseen cards are exactly the opponents' cards.
    unseen_count = 0
    for seat in opponents:
        unseen_count += observation.cards_left[seat]
    seen = Counter(observation.hand) + Counter(played_cards(observation))
    for card in build_deck(observation.num_decks):
        if card in seen:
            continue
        for seat in opponents:
            expected_share = observation.cards_left[seat] / unseen_count
            observed_share = landed[(card, seat)] / UNIFORM_SAMPLES
            assert abs(observed_share - expected_share) < UNIFORM_TOLERANCE


def test_rebuilt_state_matches_the_observation():
    """
    At every decision of whole greedy hands, a state rebuilt from a guess must look exactly like
    the real one from the seat to act, and hold the guessed hands at the right seats.
    catches: a lost or reset table, table_seat, passed, finish_order or opening_card; the wrong
    seat to act; guessed hands put at the wrong seats; a dropped aside.
    """
    sampler_rng = random.Random(SAMPLER_SEED)
    for seed in POSITION_SEEDS:
        rng = random.Random(seed)
        state = new_hand(NUM_PLAYERS, rng)
        history = []
        # Play the whole hand, so the check covers the opening play, passes, a table in play and
        # a seat already out.
        while state.turn is not None:
            observation = observe(state, history)
            hands, aside = sample_hidden_hands(observation, sampler_rng)
            rebuilt = rebuild_state(observation, hands, aside)
            assert observe(rebuilt, history) == observation
            assert rebuilt.hands == hands
            assert rebuilt.aside == aside

            action = greedy_agent(observation, legal_actions(state), rng)
            history.append((state.turn, action))
            apply_action(state, action)
