"""
Tests for the evaluation harness (stage plan harness, piece 11; check "Check that fails if the code
is wrong").

Information: an agent's Observation must not change when other seats' hands change, and an agent
is only ever handed an Observation, never the HandState with every hand in it.
Sealing: a set sealed into a temporary folder loads back as the same deck orders, and a deal swapped
inside the file is caught by the hash. The temporary folder runs the same code as the real sets
without decoding all 50,000 deals per config. One more test hashes the real tracked files (no
decode) so damage to data/sealed-deals/ is caught too.
Evaluation: with one deterministic agent as both test and field, every paired difference is exactly
0 in every format; the CI behaves at its two known answers; the same seed replays the same numbers.
Matches: one agent in every seat wins exactly 1 in 4; a strong bot wins far more; the cards do not
depend on the play, and every hand is played at the scores the hands before it left.
Seeds start at 10: seeds 0-2 are kept for confirm runs.
"""

import hashlib
import random

import pytest

from stacker.agents import greedy_agent, random_agent
from stacker.cards import CONFIGS, build_deck, deal_from_order
from stacker.evaluate import (
    bootstrap_ci,
    match_table_results,
    mixed_table_agents,
    mixed_table_differences,
    paired_differences,
    play_match,
)
from stacker.game import PASS, Observation, new_hand, observe, play_out
from stacker.heuristic import heuristic_agent
from stacker.sealed import (
    CHARS_PER_CARD,
    DEALS_FILE,
    HASH_FILE,
    SEALED_ROOT,
    config_name,
    load_sealed,
    write_sealed,
)

# Deals per config in the temporary seal: enough to cover many deck orders, fast to write and load.
SEAL_TEST_DEALS = 20

# The four formats (stage plan harness): 1v3, 2v2 adjacent, 2v2 opposite, 3v1 at 4 players. At other
# table sizes the same seat sets are used where they leave at least one field seat.
FORMATS = ((0,), (0, 1), (0, 2), (0, 1, 2))

# Deals per (config, format) in the exact-zero test: every rotation of every deal must give 0.
EXACT_ZERO_DEALS = 5

# Matches per match-level test, on the first dev seed kept for new tests (stage plan specialist_arms).
MATCH_TEST_MATCHES = 5
MATCH_TEST_SEED = 50
# The heuristic bot wins most matches against three random bots; an even result is 0.25.
STRONG_BOT_WIN_RATE = 0.6
# The heuristic bot is slow, and two matches (24 plays) already put its win rate far from even.
STRONG_BOT_MATCHES = 2
# About 1 match in 18 has a tie at 6 or more that plays on. This range holds three of them with
# random bots (70, 71 and 76); the test checks that it met one.
RUNNING_SCORE_MATCHES = range(60, 80)

EXACT_ZERO_CASES = []
for num_players in CONFIGS:
    for test_seats in FORMATS:
        if len(test_seats) < num_players:
            EXACT_ZERO_CASES.append((num_players, test_seats))


def dev_deck_orders(num_players, count, seed):
    """count shuffled deck orders for num_players, from one random.Random(seed)."""
    rng = random.Random(seed)
    deck_orders = []
    for _ in range(count):
        deck_order = build_deck(CONFIGS[num_players].num_decks)
        rng.shuffle(deck_order)
        deck_orders.append(deck_order)
    return deck_orders


@pytest.mark.parametrize("num_players", list(CONFIGS))
def test_observation_hides_other_hands(num_players):
    state = new_hand(num_players, random.Random(10))
    seat = state.turn
    opponents = []
    for other in range(num_players):
        if other != seat:
            opponents.append(other)
    first, second = opponents[0], opponents[1]
    before = observe(state, [])

    # Swap one card between two opponents: same card counts, different hidden hands.
    state.hands[first][0], state.hands[second][0] = state.hands[second][0], state.hands[first][0]
    assert observe(state, []) == before

    # Swap one card between the seat to act and an opponent: the seat's own hand changes.
    state.hands[seat][0], state.hands[first][0] = state.hands[first][0], state.hands[seat][0]
    assert observe(state, []) != before


@pytest.mark.parametrize("num_players", list(CONFIGS))
def test_agents_get_only_the_observation(num_players):
    seen_types = []

    def spy_agent(observation, actions, rng):
        seen_types.append(type(observation))
        return random_agent(observation, actions, rng)

    agents = []
    for _ in range(num_players):
        agents.append(spy_agent)
    play_out(new_hand(num_players, random.Random(10)), agents, random.Random(11))

    assert len(seen_types) > 0
    for seen_type in seen_types:
        assert seen_type is Observation


@pytest.mark.parametrize("num_players", list(CONFIGS))
def test_seal_round_trip(num_players, tmp_path):
    deck_orders = dev_deck_orders(num_players, SEAL_TEST_DEALS, seed=10)
    write_sealed(num_players, deck_orders, root=tmp_path)
    loaded = load_sealed(num_players, root=tmp_path)

    # The same deck orders in the same order, so a confirm's deal_index means the same deal.
    assert loaded == deck_orders

    # Each loaded deal hands out every card exactly once: hands plus aside are the whole deck.
    full_deck = sorted(build_deck(CONFIGS[num_players].num_decks))
    for deck_order in loaded:
        dealt = deal_from_order(deck_order, num_players)
        every_card = list(dealt.aside)
        for hand in dealt.hands:
            every_card.extend(hand)
        assert sorted(every_card) == full_deck


def test_seal_tamper_raises(tmp_path):
    num_players = 4
    write_sealed(num_players, dev_deck_orders(num_players, SEAL_TEST_DEALS, seed=10), root=tmp_path)
    deals_path = tmp_path / config_name(num_players) / DEALS_FILE

    # Swap the first two cards of the first deal. The line is still a valid deck, so only the hash
    # can tell that the deal changed (a broken line would also fail to decode, hiding a skipped check).
    lines = deals_path.read_text().splitlines()
    first_card = lines[0][:CHARS_PER_CARD]
    second_card = lines[0][CHARS_PER_CARD : 2 * CHARS_PER_CARD]
    lines[0] = second_card + first_card + lines[0][2 * CHARS_PER_CARD :]
    deals_path.write_text("\n".join(lines) + "\n")

    with pytest.raises(ValueError, match="changed since sealing"):
        load_sealed(num_players, root=tmp_path)


@pytest.mark.parametrize("num_players", list(CONFIGS))
def test_real_sealed_sets_match_their_hash(num_players):
    # Hash only, no decode: decoding 50,000 deals per config would blow the suite's time budget.
    directory = SEALED_ROOT / config_name(num_players)
    actual = hashlib.sha256((directory / DEALS_FILE).read_bytes()).hexdigest()
    stored = (directory / HASH_FILE).read_text().split()[0]
    assert actual == stored


def first_legal_agent(observation, actions, rng):
    """Always takes the first legal action, so it plays the same deal the same way every time."""
    return actions[0]


@pytest.mark.parametrize("num_players, test_seats", EXACT_ZERO_CASES)
def test_same_agent_gives_exactly_zero(num_players, test_seats):
    # Test and field are the same deterministic agent, so every rotation is the same game. The test
    # seats then cover each seat len(test_seats) times and collect exactly the field's share.
    # Any mismatch in rotations or in the field share shows up as a nonzero difference.
    deck_orders = dev_deck_orders(num_players, EXACT_ZERO_DEALS, seed=10)
    differences = paired_differences(
        deck_orders, num_players, first_legal_agent, first_legal_agent, test_seats, seed=10
    )
    assert differences == [0.0] * EXACT_ZERO_DEALS


def test_bootstrap_of_constant_has_zero_width():
    # Every resample of a constant list has the same mean, so the CI collapses onto it.
    assert bootstrap_ci([0.5] * 50, random.Random(10)) == (0.5, 0.5, 0.5)


def test_bootstrap_random_vs_random_covers_zero():
    # Random against itself has a true difference of 0, so its 95% CI should cover 0. Seeded, so the
    # outcome is fixed: these are the same 200 deals the script draws with --seed 10.
    deck_orders = dev_deck_orders(4, 200, seed=10)
    differences = paired_differences(deck_orders, 4, random_agent, random_agent, (0,), seed=10)
    _mean, low, high = bootstrap_ci(differences, random.Random("10:bootstrap"))
    assert low <= 0 <= high


def test_paired_differences_replay():
    deck_orders = dev_deck_orders(4, 20, seed=10)
    first = paired_differences(deck_orders, 4, random_agent, random_agent, (0, 2), seed=10)
    again = paired_differences(deck_orders, 4, random_agent, random_agent, (0, 2), seed=10)
    assert first == again


# Stand-in field styles for the mixed-table seating check: only identity matters there.
MIXED_STYLES = ["style_a", "style_b", "style_c"]


@pytest.mark.parametrize("num_players", [3, 4, 8])
def test_mixed_table_seats_each_style_once_per_field_seat(num_players):
    # catches: a shift that does not rotate the styles (one style keeps the seat after the test
    # agent), the test agent written over a field seat, or a seat left empty or a style left out
    # when the table has more or fewer field seats than there are styles.
    for test_seat in range(num_players):
        styles_by_seat = {}
        for shift in range(len(MIXED_STYLES)):
            agents = mixed_table_agents("test", MIXED_STYLES, test_seat, shift, num_players)
            assert len(agents) == num_players
            assert agents[test_seat] == "test"
            for seat in range(num_players):
                if seat != test_seat:
                    styles_by_seat.setdefault(seat, []).append(agents[seat])
        for seat in styles_by_seat:
            assert sorted(styles_by_seat[seat]) == MIXED_STYLES


@pytest.mark.parametrize("num_players", [3, 4, 8])
def test_mixed_table_same_agent_everywhere_gives_exactly_zero(num_players):
    # catches: the wrong fair share for the table size, the test agent's points read from the wrong seat, or a
    # test seat skipped. One deterministic agent in every seat plays the same game each time,
    # so the test seat covers every seat equally and collects exactly the fair share.
    deck_orders = dev_deck_orders(num_players, EXACT_ZERO_DEALS, seed=10)
    field_agents = [first_legal_agent, first_legal_agent, first_legal_agent]
    differences = mixed_table_differences(
        deck_orders, num_players, first_legal_agent, field_agents, 10
    )
    assert differences == pytest.approx([0.0] * EXACT_ZERO_DEALS, abs=1e-12)


def test_match_table_same_agent_everywhere_wins_one_in_four():
    # catches: the test agent not moved through every seat, or a win lost or counted twice. One
    # deterministic agent in every seat plays the same match each time, so over the seatings the
    # test agent collects exactly one win in four, and the four rating changes sum to 0.
    field_agents = [first_legal_agent, first_legal_agent, first_legal_agent]
    results = match_table_results(
        range(MATCH_TEST_MATCHES), first_legal_agent, field_agents, MATCH_TEST_SEED
    )
    assert len(results) == MATCH_TEST_MATCHES
    for result in results:
        assert result["wins"] == 0.25
        assert result["elo"] == pytest.approx(0.0, abs=1e-9)
        # A hand pays 3 match points in all, so an even share is 0.75 for each hand played.
        assert result["points"] == 0.75 * result["hands"]


def test_match_table_credits_the_strong_bots_wins_to_it():
    # catches: the win, the rating or the points read from a rival's seat.
    field_agents = [random_agent, random_agent, random_agent]
    results = match_table_results(
        range(STRONG_BOT_MATCHES), heuristic_agent, field_agents, MATCH_TEST_SEED
    )
    totals = {"wins": 0.0, "elo": 0.0, "points": 0.0, "hands": 0.0}
    for result in results:
        for measure in totals:
            totals[measure] += result[measure]
    assert totals["wins"] / STRONG_BOT_MATCHES > STRONG_BOT_WIN_RATE
    assert totals["elo"] > 0
    assert totals["points"] > 0.75 * totals["hands"]


def recorded_match(agent, match_index):
    """
    Plays one match with agent in every seat and writes down what the seats saw.
    Returns (openings, finishers, final_scores). openings: per hand, the leader's seat, its cards
    and the match scores it was shown. finishers: per hand, the seats that played their last card,
    in order.
    """
    openings = []
    finishers = []

    def recording_agent(observation, actions, rng):
        if len(observation.history) == 0:
            openings.append((observation.seat, observation.hand, observation.match_scores))
            finishers.append([])
        action = agent(observation, actions, rng)
        if action != PASS and len(action.cards) == len(observation.hand):
            finishers[-1].append(observation.seat)
        return action

    agents = [recording_agent, recording_agent, recording_agent, recording_agent]
    agent_rng = random.Random(MATCH_TEST_SEED)
    final_scores, _, hands_played = play_match(agents, MATCH_TEST_SEED, match_index, agent_rng)
    assert hands_played == len(openings)
    return openings, finishers, final_scores


def test_match_cards_do_not_depend_on_the_play():
    # catches: deals drawn from a stream the agents or the earlier hands also use, one deal
    # played for a whole match, or every match given the same deals.
    leader_hands = []
    for match_index in range(MATCH_TEST_MATCHES):
        greedy_openings, _, _ = recorded_match(greedy_agent, match_index)
        random_openings, _, _ = recorded_match(random_agent, match_index)
        # The two matches can differ in length; every hand that both reach has the same cards.
        for greedy_opening, random_opening in zip(greedy_openings, random_openings):
            assert greedy_opening[:2] == random_opening[:2]
        for opening in greedy_openings:
            leader_hands.append(opening[1])
    assert len(set(leader_hands)) == len(leader_hands)


def test_match_hands_are_played_at_the_running_scores():
    # catches: scores not shown to the agents, scores a hand out of date or given to the wrong
    # seat, or a match that ends too early (a tie at 6 or more included) or too late.
    ties_played_on = 0
    for match_index in RUNNING_SCORE_MATCHES:
        openings, finishers, final_scores = recorded_match(random_agent, match_index)
        scores = [0, 0, 0, 0]
        for hand_index in range(len(openings)):
            # A match that already has a lone leader on 6 or more has no next hand.
            ranked_scores = sorted(scores, reverse=True)
            assert ranked_scores[0] < 6 or ranked_scores[0] == ranked_scores[1]
            if ranked_scores[0] >= 6:
                ties_played_on += 1
            assert openings[hand_index][2] == tuple(scores)
            first_seat, second_seat = finishers[hand_index]
            scores[first_seat] += 2
            scores[second_seat] += 1
        ranked_scores = sorted(scores, reverse=True)
        assert ranked_scores[0] >= 6 and ranked_scores[0] > ranked_scores[1]
        assert final_scores == tuple(scores)
    assert ties_played_on > 0
