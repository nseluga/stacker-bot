"""
Tests for belief search (stage plan belief_search, stage 1).

Positions come from new_hand with a dev seed, played forward with the greedy agent so the
opponents hold different card counts. Dev seeds only: seeds 0-2 are kept for confirm runs.
"""

import random
from collections import Counter
from functools import partial

import torch

from stacker.agents import greedy_agent
import stacker.search
from stacker.cards import Card, build_deck
from stacker.dmc import EVAL_EPSILON
from stacker.game import PASS, HandState, apply_action, legal_actions, new_hand, observe
from stacker.moves import legal_plays
from stacker.net import QNet
from stacker.search import move_values, rebuild_state, sample_hidden_hands, search_agent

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

# Endgame known answer: card ranks and suits (cards.RANK_NAMES, cards.SUIT_SYMBOLS indexes).
QUEEN = 9
KING = 10
ACE = 11
TWO = 12
SPADES = 0
CLUBS = 1
DIAMONDS = 2
# Guessed deals per move in the endgame test.
ENDGAME_SAMPLES = 4
# Rollout decisions per guess: after 2♠ two forced passes and our forced Q; after Q♠ one play.
DECISIONS_AFTER_TWO = 3
DECISIONS_AFTER_QUEEN = 1
# History length the stand-in net is encoded with (any value works: the stand-in ignores it).
STUB_HISTORY_WINDOW = 8
# The stand-in net ranks Q♠ first and 2♠ second, so search picking 2♠ overrides the net's choice.
TWO_Q_RANK = 2
HEARTS = 3
# Guessed deals per move in the rollout-spy tests: two, so a lost share between moves shows.
SPY_SAMPLES = 2
# Chunking test: a group cap small enough to split the rollouts into several groups, one far above
# any rollout count (one group, as before chunking), and a small untrained net whose fixed weights
# give the moves different values. Any sizes work; small keeps the test fast.
SMALL_ROLLOUT_GROUP = 3
ONE_ROLLOUT_GROUP = 1_000_000
TINY_NET_WIDTH = 32
TINY_NET_LAYERS = 1
TINY_NET_HISTORY_HIDDEN = 8
TINY_NET_SEED = 14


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


def legal_actions_for(observation):
    """
    The legal actions of the seat to act, rebuilt from its observation (any guess gives the same
    actions, since they depend only on our hand and the table).
    """
    hands, aside = sample_hidden_hands(observation, random.Random(SAMPLER_SEED))
    return legal_actions(rebuild_state(observation, hands, aside))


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


def first_action_net(state, history, history_mask, actions, action_mask):
    """
    A stand-in net: scores action 0 highest, then 1, and so on, so every seat plays its first
    legal action, and a play before a pass (legal_actions puts PASS last).
    Inputs as QNet.forward takes them; actions [B, K, ACTION_DIM]. Returns scores [B, K].
    """
    batch_size = actions.shape[0]
    num_actions = actions.shape[1]
    scores = -torch.arange(num_actions, dtype=torch.float32)
    return scores.expand(batch_size, num_actions)


def endgame_position():
    """
    The Q + 2 endgame: seat 1 is out; we, seat 0, lead holding Q♠ and 2♠; seats 2 and 3 hold one
    card each, K♣ and A♦, either of which beats the Q.
    Returns (observation, actions, queen, two) for seat 0.
    """
    queen = Card(QUEEN, SPADES)
    two = Card(TWO, SPADES)
    king = Card(KING, CLUBS)
    ace = Card(ACE, DIAMONDS)
    held = (queen, two, king, ace)

    # The true deal, with seat 1 already out; we lead a fresh round.
    state = HandState([[queen, two], [], [king], [ace]], 1, 0, None, [])
    state.finish_order = [1]
    # Every other card was played as a single by seat 1, so only K♣ and A♦ are unseen.
    history = []
    for card in build_deck(1):
        if card not in held:
            history.append((1, legal_plays([card], 1, None, None)[0]))
    observation = observe(state, history)
    actions = legal_actions(state)
    # A leader cannot pass, so the only moves are the two singles.
    assert len(actions) == 2
    return observation, actions, queen, two


def pair_endgame_position():
    """
    Seat 1 is out; we, seat 0, lead holding Q♠ and Q♥; seats 2 and 3 hold K♣ and A♦.
    Playing the pair takes our last cards, so we go out second and the hand ends on our move.
    Returns (observation, actions, pair): pair is the action that plays both queens.
    """
    queen_of_spades = Card(QUEEN, SPADES)
    queen_of_hearts = Card(QUEEN, HEARTS)
    king = Card(KING, CLUBS)
    ace = Card(ACE, DIAMONDS)
    held = (queen_of_spades, queen_of_hearts, king, ace)

    state = HandState([[queen_of_spades, queen_of_hearts], [], [king], [ace]], 1, 0, None, [])
    state.finish_order = [1]
    history = []
    for card in build_deck(1):
        if card not in held:
            history.append((1, legal_plays([card], 1, None, None)[0]))
    observation = observe(state, history)
    actions = legal_actions(state)

    pair = None
    for action in actions:
        if len(action.cards) == 2:
            pair = action
    assert pair is not None
    return observation, actions, pair


def test_move_values_endgame_known_answer():
    """
    Seat 1 is out. We, seat 0, lead holding Q♠ and 2♠; seats 2 and 3 hold one card each, K♣ and
    A♦, either of which beats the Q. Every seat in the rollouts plays its first legal action.
    2♠ is the top card: both opponents must pass, we lead the Q and go out second, 1 point.
    Q♠ is beaten at once by seat 2, which goes out second: 0 points for us.
    catches: scoring the wrong seat; dividing by the wrong count; values out of action order or
    the wrong move applied; rollout decisions miscounted.
    """
    observation, actions, queen, two = endgame_position()

    values, rollout_decisions = move_values(
        observation,
        actions,
        first_action_net,
        STUB_HISTORY_WINDOW,
        ENDGAME_SAMPLES,
        random.Random(SAMPLER_SEED),
        torch.device("cpu"),
    )

    # Look each move up by its card, so the check does not depend on the order of actions.
    for index in range(len(actions)):
        if actions[index].cards == (two,):
            assert values[index] == 1
        elif actions[index].cards == (queen,):
            assert values[index] == 0
        else:
            raise AssertionError(f"unexpected move {actions[index]}")
    assert len(values) == len(actions)
    assert rollout_decisions == ENDGAME_SAMPLES * (DECISIONS_AFTER_TWO + DECISIONS_AFTER_QUEEN)


def test_search_agent_overrides_the_net():
    """
    In the Q + 2 endgame the stand-in net prefers Q♠, but the rollouts score 2♠ higher, so search
    must play 2♠ and log it as the net's second choice.
    catches: picking by Q instead of by rollout means; a Q-rank off by one or reversed; the wrong
    action returned for the chosen index; a log row missing a field. (Q-rank and the action count
    are both 2 here, so swapping those two fields would pass.)
    """
    observation, actions, _queen, two = endgame_position()
    search_log = []
    agent = partial(
        search_agent,
        first_action_net,
        STUB_HISTORY_WINDOW,
        ENDGAME_SAMPLES,
        torch.device("cpu"),
        search_log,
    )

    action = agent(observation, actions, random.Random(SAMPLER_SEED))

    assert action.cards == (two,)
    expected_decisions = ENDGAME_SAMPLES * (DECISIONS_AFTER_TWO + DECISIONS_AFTER_QUEEN)
    assert search_log == [(TWO_Q_RANK, len(actions), expected_decisions)]


def last_action_net(state, history, history_mask, actions, action_mask):
    """
    A stand-in net that scores the last legal action highest, then the one before it, and so on,
    so the net's top move is never index 0. Inputs and output as first_action_net.
    """
    batch_size = actions.shape[0]
    num_actions = actions.shape[1]
    scores = torch.arange(num_actions, dtype=torch.float32)
    return scores.expand(batch_size, num_actions)


def test_rollout_tie_goes_to_the_net_move(monkeypatch):
    """
    Every move's rollouts score the same, so search must keep the net's own top move, here the
    last action, and log it as Q-rank 1.
    catches: a rollout tie that goes to index 0 instead of to the net's move.
    """
    observation, actions, _queen, _two = endgame_position()

    # Fix the rollout means so every move ties at 0 points.
    def tied_move_values(observation, actions, net, history_window, samples_per_move, rng, device):
        values = []
        for _ in actions:
            values.append(0.0)
        return values, 0

    monkeypatch.setattr(stacker.search, "move_values", tied_move_values)
    search_log = []
    agent = partial(
        search_agent, last_action_net, STUB_HISTORY_WINDOW, ENDGAME_SAMPLES, torch.device("cpu"), search_log
    )

    action = agent(observation, actions, random.Random(SAMPLER_SEED))

    assert action == actions[-1]
    assert search_log[0][0] == 1


def test_move_that_ends_the_hand_scores_at_once():
    """
    Playing the Q pair ends the hand with us second out: 1 point, no rollout needed. Either
    single leaves a Q that K♣ or A♦ beats, so the stand-in net's seats go out first: 0 points.
    catches: the branch for a move that ends the hand adding the wrong points (or none).
    """
    observation, actions, pair = pair_endgame_position()

    values, _rollout_decisions = move_values(
        observation,
        actions,
        first_action_net,
        STUB_HISTORY_WINDOW,
        ENDGAME_SAMPLES,
        random.Random(SAMPLER_SEED),
        torch.device("cpu"),
    )

    for index in range(len(actions)):
        if actions[index] == pair:
            assert values[index] == 1
        else:
            assert values[index] == 0


def test_rollouts_continue_the_real_history(monkeypatch):
    """
    Every rollout must start from the real public history with our move appended, since the net
    reads the history; and every rollout seat must play the net's top move, never a random one.
    catches: a rollout started with an empty or wrong history; our move left out of it; rollouts
    run with the training epsilon (or any nonzero epsilon) instead of EVAL_EPSILON.
    """
    observation = position_after(POSITION_SEEDS[0], MOVES_BEFORE_POSITION)
    actions = legal_actions_for(observation)

    # Record each slot's history the first time advance_slots sees it, before any rollout move.
    first_traces = {}
    real_advance_slots = stacker.search.advance_slots

    def recording_advance_slots(slots, net, epsilon, history_window, device):
        assert epsilon == EVAL_EPSILON
        for slot in slots:
            if id(slot) not in first_traces:
                first_traces[id(slot)] = list(slot.trace)
        return real_advance_slots(slots, net, epsilon, history_window, device)

    monkeypatch.setattr(stacker.search, "advance_slots", recording_advance_slots)
    move_values(
        observation,
        actions,
        first_action_net,
        STUB_HISTORY_WINDOW,
        SPY_SAMPLES,
        random.Random(SAMPLER_SEED),
        torch.device("cpu"),
    )

    # Each move's rollouts start with the real history, then that move by our seat.
    expected_starts = []
    for action in actions:
        expected = list(observation.history)
        expected.append((observation.seat, action))
        expected_starts.append(expected)
    assert len(first_traces) > 0
    for trace in first_traces.values():
        assert trace in expected_starts


def test_every_move_is_tried_on_the_same_guesses(monkeypatch):
    """
    All moves must be rolled out on the same k guessed deals (common random numbers), so two
    moves differ by the move, not by the deals each drew.
    catches: guesses drawn afresh for each move.
    """
    observation = position_after(POSITION_SEEDS[0], MOVES_BEFORE_POSITION)
    actions = legal_actions_for(observation)
    assert len(actions) > 1

    # Record the guess behind every rebuilt deal, in call order: move by move, k per move.
    rebuilt_guesses = []
    real_rebuild_state = stacker.search.rebuild_state

    def recording_rebuild_state(observation, hands, aside):
        rebuilt_guesses.append((hands, aside))
        return real_rebuild_state(observation, hands, aside)

    monkeypatch.setattr(stacker.search, "rebuild_state", recording_rebuild_state)
    move_values(
        observation,
        actions,
        first_action_net,
        STUB_HISTORY_WINDOW,
        SPY_SAMPLES,
        random.Random(SAMPLER_SEED),
        torch.device("cpu"),
    )

    assert len(rebuilt_guesses) == len(actions) * SPY_SAMPLES
    first_move_guesses = rebuilt_guesses[0:SPY_SAMPLES]
    for move_index in range(len(actions)):
        start = move_index * SPY_SAMPLES
        assert rebuilt_guesses[start : start + SPY_SAMPLES] == first_move_guesses


def test_chunked_rollouts_match_one_batch(monkeypatch):
    """
    Playing the rollouts in groups of 3 gives the same move values and rollout count as playing
    them all at once: grouping only bounds memory.
    catches: a rollout dropped (e.g. the partial last group skipped), counted twice, or credited
    to the wrong move at a group boundary (e.g. a group-local index used for slot_moves).
    """
    observation = position_after(POSITION_SEEDS[0], MOVES_BEFORE_POSITION)
    actions = legal_actions_for(observation)
    torch.manual_seed(TINY_NET_SEED)
    tiny_net = QNet(
        width=TINY_NET_WIDTH, hidden_layers=TINY_NET_LAYERS, history_hidden=TINY_NET_HISTORY_HIDDEN
    )
    tiny_net.eval()

    # The same position, guesses and net, once in one group and once in groups of 3.
    results = []
    for group_cap in (ONE_ROLLOUT_GROUP, SMALL_ROLLOUT_GROUP):
        monkeypatch.setattr(stacker.search, "MAX_ROLLOUTS_PER_BATCH", group_cap)
        results.append(
            move_values(
                observation,
                actions,
                tiny_net,
                STUB_HISTORY_WINDOW,
                SPY_SAMPLES,
                random.Random(SAMPLER_SEED),
                torch.device("cpu"),
            )
        )
    one_group_values, one_group_decisions = results[0]
    grouped_values, grouped_decisions = results[1]

    # The test can only see a misplaced rollout if the moves score differently, and only see a
    # skipped last group if one is partial (every move here needs a rollout: none ends the hand).
    assert len(set(one_group_values)) > 1
    assert (len(actions) * SPY_SAMPLES) % SMALL_ROLLOUT_GROUP != 0

    assert grouped_values == one_group_values
    assert grouped_decisions == one_group_decisions
