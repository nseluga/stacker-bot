"""Tests for scripts/mistake_replay/redeal_position.py (stage plan `mistake_replay`, piece 3)."""

import copy
import itertools
import pathlib
import random
import sys

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

import numpy as np
import pytest
from evaluate_agents import select_deals
from mistake_replay import redeal_position as redeal_module
from mistake_replay import warm_up as warm_up_module
from mistake_replay.read_mistake_replay import is_readable
from mistake_replay.redeal_position import CHAIN_SLIP, rebuild_position, redeal_position
from mistake_replay.warm_up import (
    AIMED,
    BEST_START,
    BEST_START_AIMED,
    TIGHTEN,
    WARM_UPS,
    aimed_swap,
    best_start_warm_up,
    cards_to_blame,
)
from oracle_arms.weighted_guess import (
    IMPOSSIBLE,
    BotStyles,
    guess_log_likelihood,
    mcmc_guessed_deals,
    remember_answers,
)

from stacker.agents import greedy_agent, random_agent
from stacker.cards import CONFIGS, find_opening, parse_cards
from stacker.decision_table import action_text, move_playout_values
from stacker.game import PASS, HandState, apply_action, legal_actions, observe

FOUR_PLAYERS = 4
DEV_SEED = 22
TESTED_SEAT = 0
ROTATION = 1
# A small endgame, found by search: seats 1 and 3 hold 5 and 4 unseen cards, 126 possible deals, of
# which 10 would have led the bots to the same 37 moves.
ENDGAME_DEAL = 217
ENDGAME_TURN = 37
ENDGAME_ALL_DEALS = 126
ENDGAME_MATCHING_DEALS = 10
# The frequency check: chains, deals from each, and the swaps before and between them.
CHAINS = 40
DEALS_PER_CHAIN = 50
WARM_UP_SWAPS = 100
# With several possible bots per rival the shares are uneven, so more chains are drawn.
SEVERAL_BOTS_CHAINS = 120
SPACING_SWAPS = 15
SAMPLE_SEED = 0
# How far a deal's share of the draws may sit from an equal share, as a fraction of that share.
SHARE_TOLERANCE = 0.35


def last_move_agent(observation, actions, rng):
    """Plays the last action listed: PASS whenever it may, so it keeps cards into the endgame."""
    return actions[-1]


def most_cards_agent(observation, actions, rng):
    """Plays the first of its plays with the most cards; passes only when it must."""
    best_action = actions[0]
    for action in actions:
        if action != PASS:
            if best_action == PASS or len(action.cards) > len(best_action.cards):
                best_action = action
    return best_action


def cautious_agent(observation, actions, rng):
    """Plays the last action listed while it holds a pair, else the first: its moves depend on hidden cards."""
    ranks = set()
    for card in observation.hand:
        ranks.add(card.rank)
    if len(ranks) < len(observation.hand):
        return actions[-1]
    else:
        return actions[0]


def second_move_agent(observation, actions, rng):
    """Plays the second action listed when there is one."""
    return actions[min(1, len(actions) - 1)]


def never_matching_agent(observation, actions, rng):
    """Stands for a bot that would have made none of the rivals' moves."""
    return None


def listed_order(observation, actions):
    """Ranks moves in the order they are listed; the replay tests need only some fixed ranking."""
    return list(range(len(actions)))


# catches: stopping a move early or late, or giving the agents different random draws. The random
# rivals move by the draws alone, so a wrong rng name leads to another game.
def test_rebuilt_position_matches_the_saved_row():
    deck_order = select_deals(FOUR_PLAYERS, 1, DEV_SEED, confirm=False)[0]
    seat_agents = [greedy_agent, random_agent, random_agent, random_agent]
    rows, unused_final_points = move_playout_values(
        deck_order, 0, FOUR_PLAYERS, seat_agents, [TESTED_SEAT], listed_order, DEV_SEED,
        rotation=ROTATION, top_moves=1)
    assert len(rows) > 1

    for row in rows:
        state, trace = rebuild_position(
            deck_order, 0, FOUR_PLAYERS, seat_agents, DEV_SEED, ROTATION, row["turn_index"])
        assert len(trace) == row["turn_index"]
        assert state.turn == row["seat"]
        move_texts = []
        for action in legal_actions(state):
            move_texts.append(action_text(action))
        assert move_texts == row["move_texts"]


def small_endgame():
    """The endgame named at the top: (state, trace, seat_agents), with bots that always play the same way."""
    deck_order = select_deals(FOUR_PLAYERS, ENDGAME_DEAL + 1, DEV_SEED, confirm=False)[ENDGAME_DEAL]
    seat_agents = [last_move_agent, greedy_agent, most_cards_agent, greedy_agent]
    state, trace = rebuild_position(
        deck_order, ENDGAME_DEAL, FOUR_PLAYERS, seat_agents, DEV_SEED, 0, ENDGAME_TURN)
    assert state.turn == TESTED_SEAT
    return state, trace, seat_agents


def bots_replay_the_moves(start_hands, trace, seat_agents):
    """True if the agents, dealt start_hands, make exactly the moves in trace, the tested seat's included."""
    seat_bots = []
    for agent in seat_agents:
        seat_bots.append([agent])
    return chance_of_the_moves(start_hands, trace, seat_bots) == 1.0


def chance_of_the_moves(start_hands, trace, seat_bots):
    """
    The share of a seat's bots that would make each move in trace, multiplied over the moves.
    start_hands: list of 4 dealt hands. seat_bots: one list of bots per seat, or None for a seat whose
      moves are not scored. Returns a float, 0 when some move cannot be explained.
    A plain replay that shares no code with the sampler, so the two can disagree.
    """
    leader_seat, opening_card = find_opening(start_hands)
    state = HandState(start_hands, CONFIGS[FOUR_PLAYERS].num_decks, leader_seat, opening_card, [])
    history = []
    chance = 1.0
    for seat, action in trace:
        actions = legal_actions(state)
        if state.turn != seat or action not in actions:
            return 0.0
        if seat_bots[seat] is not None:
            agreeing = 0
            for bot in seat_bots[seat]:
                if bot(observe(state, history), actions, None) == action:
                    agreeing += 1
            if agreeing == 0:
                return 0.0
            # A forced move says nothing about the hand, so the sampler does not score it.
            if len(actions) > 1:
                chance = chance * agreeing / len(seat_bots[seat])
        history.append((seat, action))
        apply_action(state, action)
    return chance


def every_deal(state, trace):
    """
    Every way to deal the unseen cards of the endgame to seats 1 and 3.
    Returns a dict: seat 1's hand, as a tuple, -> the 4 hands as first dealt. Seat 3 holds the rest, so
    seat 1's hand names the deal.
    """
    unseen_cards = sorted(state.hands[1] + state.hands[3])
    deals = {}
    for seat_1_hand in itertools.combinations(unseen_cards, len(state.hands[1])):
        start_hands = [list(state.hands[0]), list(seat_1_hand), [], []]
        for card in unseen_cards:
            if card not in seat_1_hand:
                start_hands[3].append(card)
        # Give each seat back the cards it has already played.
        for seat, action in trace:
            if action != PASS:
                start_hands[seat].extend(action.cards)
        for hand in start_hands:
            hand.sort()
        deals[seat_1_hand] = start_hands
    return deals


def list_matching_deals(state, trace, seat_agents):
    """(number of ways to deal the unseen cards, list of the seat 1 hands that explain the trace)."""
    deals = every_deal(state, trace)
    matching_hands = []
    for seat_1_hand in deals:
        if bots_replay_the_moves(deals[seat_1_hand], trace, seat_agents):
            matching_hands.append(seat_1_hand)
    return len(deals), matching_hands


# catches: wrong odds. Every deal that explains the moves must come up equally often, and no other
# deal at all. Also a chain label that does not name the chain a deal came from. Run on every warm-up,
# since one that saves deals drawn at a loose slip has the wrong odds.
@pytest.mark.parametrize("warm_up", WARM_UPS)
def test_redeals_match_the_full_list_of_possible_deals(warm_up):
    state, trace, seat_agents = small_endgame()
    ways, matching_hands = list_matching_deals(state, trace, seat_agents)
    assert ways == ENDGAME_ALL_DEALS
    assert len(matching_hands) == ENDGAME_MATCHING_DEALS

    remembering_agents = []
    for agent in seat_agents:
        remembering_agents.append(remember_answers(agent))
    deals = redeal_position(state, trace, TESTED_SEAT, remembering_agents, CHAINS, DEALS_PER_CHAIN,
                            WARM_UP_SWAPS, SPACING_SWAPS, random.Random(SAMPLE_SEED), warm_up=warm_up)

    times_drawn = {}
    for hand in matching_hands:
        times_drawn[hand] = 0
    deals_from_chain = [0] * CHAINS
    for chain, deal in deals:
        assert deal.hands[TESTED_SEAT] == state.hands[TESTED_SEAT]
        # A deal outside the full list raises KeyError here.
        times_drawn[tuple(deal.hands[1])] += 1
        deals_from_chain[chain] = deals_from_chain[chain] + 1

    equal_share = 1.0 / ENDGAME_MATCHING_DEALS
    for count in times_drawn.values():
        share = count / len(deals)
        print(f"share {share:.3f}, expected {equal_share:.3f}")
        assert abs(share - equal_share) < SHARE_TOLERANCE * equal_share
    print(f"kept {len(deals)} of {CHAINS * DEALS_PER_CHAIN}, per chain {deals_from_chain}")
    for count in deals_from_chain:
        assert 0 < count <= DEALS_PER_CHAIN


# catches: wrong odds when any of several bots may be the rival: every matching deal equally likely, one bot
# used for all of a rival's moves, or the seats' own bots still used. Here 7 deals should come up about 5% of
# the time each and 3 deals 22%; with known rivals all 10 would come up equally often.
def test_redeals_with_unknown_rivals_follow_the_weighted_list():
    state, trace, unused_agents = small_endgame()
    rival_bots = [remember_answers(greedy_agent), remember_answers(most_cards_agent),
                  remember_answers(cautious_agent)]
    weights = {}
    deals = every_deal(state, trace)
    for seat_1_hand in deals:
        # The tested seat's hand is the same in every deal, so its moves are not scored.
        weight = chance_of_the_moves(deals[seat_1_hand], trace, [None, rival_bots, rival_bots, rival_bots])
        if weight > 0.0:
            weights[seat_1_hand] = weight
    assert max(weights.values()) > 4 * min(weights.values())

    # The seats' own bots would explain nothing, so using them would give no deals.
    redeals = redeal_position(
        state, trace, TESTED_SEAT, [never_matching_agent] * FOUR_PLAYERS, SEVERAL_BOTS_CHAINS, DEALS_PER_CHAIN,
        WARM_UP_SWAPS, SPACING_SWAPS, random.Random(SAMPLE_SEED), warm_up=BEST_START_AIMED, rival_bots=rival_bots)
    times_drawn = {}
    for hand in weights:
        times_drawn[hand] = 0
    for unused_chain, deal in redeals:
        # A deal no mix of the bots explains raises KeyError here.
        times_drawn[tuple(deal.hands[1])] += 1
    for hand in weights:
        expected_share = weights[hand] / sum(weights.values())
        share = times_drawn[hand] / len(redeals)
        print(f"share {share:.3f}, expected {expected_share:.3f}")
        assert abs(share - expected_share) < SHARE_TOLERANCE * expected_share


# catches: the true deal thrown away because one bot in six explains each move, which costs it about 1.8 a
# move, or a wrong deal let through. The sampler is replaced by one that returns the deal being tested.
def test_a_long_game_with_one_right_bot_in_six_still_matches(monkeypatch):
    state, trace, unused_agents = small_endgame()
    wrong_deal, unused_trace, unused_model = deal_with_one_unexplained_move()
    rival_bots = [greedy_agent, most_cards_agent] + [never_matching_agent] * 4
    for deal, expected_matches in ((state, 1), (wrong_deal, 0)):
        monkeypatch.setattr(redeal_module, "mcmc_guessed_deals", lambda *unused, **options: ([], [deal]))
        redeals = redeal_position(
            state, trace, TESTED_SEAT, [None] * FOUR_PLAYERS, chains=1, deals_per_chain=1, warm_up_swaps=0,
            spacing_swaps=0, rng=random.Random(SAMPLE_SEED), rival_bots=rival_bots)
        assert len(redeals) == expected_matches


# catches: a chain started from the real deal, which would leak the hidden cards into the re-deals.
# With no swaps a chain returns its start. Random starts seldom explain the moves (10 of 126 deals),
# while the real deal always does, so a leak would keep every chain's deal.
@pytest.mark.parametrize("warm_up", WARM_UPS)
def test_chains_do_not_start_from_the_real_deal(warm_up):
    state, trace, seat_agents = small_endgame()
    deals = redeal_position(state, trace, TESTED_SEAT, seat_agents, CHAINS, deals_per_chain=1,
                            warm_up_swaps=0, spacing_swaps=0, rng=random.Random(SAMPLE_SEED), warm_up=warm_up)
    assert len(deals) < CHAINS / 2


# catches: a chain restarting for each draw, which would throw its warm-up away. With no swaps
# between draws, a chain that continues must give the same deal again.
def test_each_draw_continues_its_chain():
    state, trace, seat_agents = small_endgame()
    deals = redeal_position(state, trace, TESTED_SEAT, seat_agents, chains=2, deals_per_chain=2,
                            warm_up_swaps=WARM_UP_SWAPS, spacing_swaps=0, rng=random.Random(SAMPLE_SEED))
    assert len(deals) == 4
    for first, second in [(0, 1), (2, 3)]:
        assert deals[first][0] == deals[second][0]
        assert deals[first][1].hands == deals[second][1].hands


def record_stretches(monkeypatch, chains=1, **options):
    """
    Runs each chain to its first saved deal and notes every stretch of swaps the sampler made.
    options: extra arguments for redeal_position. Returns a list of (slip, swaps, start deal, end deal)
    in the order they ran; the start deal is None when the stretch began from a random deal.
    """
    stretches = []

    def recording_chain(net, window, state, trace, seat, play_model, chains, steps, rng, start_deal=None,
                        **swap_options):
        """The real sampler, with a note of what it was asked for."""
        feasible, endpoints = mcmc_guessed_deals(
            net, window, state, trace, seat, play_model, chains, steps, rng, start_deal=start_deal, **swap_options)
        stretches.append((play_model.slip, steps, start_deal, endpoints[0]))
        return feasible, endpoints

    monkeypatch.setattr(redeal_module, "mcmc_guessed_deals", recording_chain)
    monkeypatch.setattr(warm_up_module, "mcmc_guessed_deals", recording_chain)
    state, trace, seat_agents = small_endgame()
    redeal_position(state, trace, TESTED_SEAT, seat_agents, chains=chains, deals_per_chain=1,
                    warm_up_swaps=WARM_UP_SWAPS, spacing_swaps=0, rng=random.Random(SAMPLE_SEED), **options)
    return stretches


# catches: the default warm-up changing by accident. It must stay one plain stretch of swaps from a
# random deal, or runs made before there was a choice no longer compare.
def test_default_warm_up_is_one_plain_stretch(monkeypatch):
    stretches = record_stretches(monkeypatch)
    assert len(stretches) == 1
    slip, swaps, start_deal, unused_end_deal = stretches[0]
    assert slip == CHAIN_SLIP
    assert swaps == WARM_UP_SWAPS
    assert start_deal is None


# catches: stages out of order, a stage that restarts from a new deal, a settling stretch that is
# missing or loose, or an arm that gets more swaps than plain.
def test_tighten_runs_loose_to_tight_on_one_chain(monkeypatch):
    slips = []
    total_swaps = 0
    previous_end = None
    for slip, swaps, start_deal, end_deal in record_stretches(monkeypatch, warm_up=TIGHTEN):
        slips.append(slip)
        total_swaps = total_swaps + swaps
        assert start_deal is previous_end
        previous_end = end_deal
    assert slips == [0.3, 0.1, 0.03, CHAIN_SLIP]
    assert total_swaps == WARM_UP_SWAPS


# catches: the first, last or worst deal kept instead of the best; a crash or no deal when every one is
# impossible; too many or too few deals scored. The scores are made up, so the right answer is known.
@pytest.mark.parametrize("scores, best_index", [
    ([-9.0, IMPOSSIBLE, -2.0, -5.0, -30.0], 2),
    ([IMPOSSIBLE] * 5, 0),
])
def test_best_start_keeps_the_deal_with_the_highest_score(monkeypatch, scores, best_index):
    scored_deals = []

    def listed_score(net, window, deal, trace, seat, play_model):
        """Gives the next score on the list and notes which deal got it."""
        scored_deals.append(deal)
        return scores[len(scored_deals) - 1]

    monkeypatch.setattr(warm_up_module, "guess_log_likelihood", listed_score)
    state, trace, unused_agents = small_endgame()
    # A quarter of the warm-up goes to scoring, so 20 swaps' worth is 5 deals.
    best_deal = best_start_warm_up(state, trace, TESTED_SEAT, None, 20, random.Random(SAMPLE_SEED))
    assert len(scored_deals) == len(scores)
    assert best_deal is scored_deals[best_index]


# catches: chains sharing one start, which would make them agree for the wrong reason; the best deal
# found but not used; deals scored or swapped at another slip; or an arm that gets more than plain's budget.
def test_best_start_gives_each_chain_its_own_start(monkeypatch):
    scoring_slips = []

    def recording_score(net, window, deal, trace, seat, play_model):
        """The real score, with a note of the slip it was asked for."""
        scoring_slips.append(play_model.slip)
        return guess_log_likelihood(net, window, deal, trace, seat, play_model)

    monkeypatch.setattr(warm_up_module, "guess_log_likelihood", recording_score)
    stretches = record_stretches(monkeypatch, chains=2, warm_up=BEST_START)
    # Each of the two chains scores a quarter of its budget.
    assert len(scoring_slips) == 2 * 0.25 * WARM_UP_SWAPS
    assert set(scoring_slips) == {CHAIN_SLIP}
    assert len(stretches) == 2
    start_hands = []
    for slip, swaps, start_deal, unused_end_deal in stretches:
        assert slip == CHAIN_SLIP
        # The other quarter of the budget went to scoring deals.
        assert swaps == 0.75 * WARM_UP_SWAPS
        assert start_deal is not None
        start_hands.append(start_deal.hands)
    assert start_hands[0] != start_hands[1]


def one_bot_per_seat(seat_agents):
    """The agents as redeal_position hands them to the sampler."""
    seat_bots = []
    for agent in seat_agents:
        seat_bots.append([agent])
    return BotStyles(seat_bots, CHAIN_SLIP)


def deal_with_one_unexplained_move():
    """
    The endgame's trace and bots with a wrong deal: (deal, trace, play_model).
    Every move is explained but one: seat 3, a greedy bot, would have played the 10♠ it holds here.
    """
    state, trace, seat_agents = small_endgame()
    deal = copy.deepcopy(state)
    deal.hands[1] = parse_cards("4c 4d 7c 7d 9d")
    deal.hands[3] = parse_cards("6d 7s 8h 10s")
    assert sorted(deal.hands[1] + deal.hands[3]) == sorted(state.hands[1] + state.hands[3])
    return deal, trace, one_bot_per_seat(seat_agents)


# catches: moving a card of a rival whose moves are explained, or another card of the right rival; also a
# partner card that is always the same one.
def test_aimed_swap_moves_the_card_to_blame():
    deal, trace, play_model = deal_with_one_unexplained_move()
    ten_of_spades = parse_cards("10s")[0]
    assert cards_to_blame(deal, trace, TESTED_SEAT, play_model) == [(3, [ten_of_spades])]

    rng = random.Random(SAMPLE_SEED)
    cards_given_back = set()
    for unused_try in range(100):
        new_deal = aimed_swap(deal, trace, TESTED_SEAT, play_model, rng)
        assert ten_of_spades in new_deal.hands[1]
        for card in new_deal.hands[3]:
            if card not in deal.hands[3]:
                cards_given_back.add(card)
    assert cards_given_back == set(deal.hands[1])


# catches: with several bots, blaming a move that one of them explains, or taking the cards of only one bot.
def test_blame_with_several_bots():
    deal, trace, unused_model = deal_with_one_unexplained_move()
    # The greedy bot leaves seat 3's 10♦ unexplained, but the second bot would have played it.
    explained = BotStyles([[greedy_agent, second_move_agent]] * FOUR_PLAYERS, CHAIN_SLIP)
    assert cards_to_blame(deal, trace, TESTED_SEAT, explained) == []

    # Twice seat 3 played a single where these bots play a two-card and a five-card straight. The rival
    # still holds 6♦ and 7♠ of the first, and 6♦, 7♠ and 8♥ of the second.
    unexplained = BotStyles([[last_move_agent, most_cards_agent]] * FOUR_PLAYERS, CHAIN_SLIP)
    seat_3_cards = []
    for seat, cards in cards_to_blame(deal, trace, TESTED_SEAT, unexplained):
        if seat == 3:
            seat_3_cards.append(cards)
    assert parse_cards("6d 7s 8h") in seat_3_cards


# catches: no card to move when the bot would have passed, and aiming at a rival with no cards left. Both
# would crash or hang the chain. Here every bot always passes when it can, so the plays go unexplained.
def test_any_card_is_to_blame_when_the_bot_would_have_passed():
    state, trace, unused_agents = small_endgame()
    assert state.hands[2] == []
    blamed = cards_to_blame(state, trace, TESTED_SEAT, one_bot_per_seat([last_move_agent] * FOUR_PLAYERS))
    seats = set()
    whole_hands = 0
    for seat, cards in blamed:
        seats.add(seat)
        if cards == state.hands[seat]:
            whole_hands += 1
    # Seat 2 made moves these bots do not explain, but it is out of cards.
    assert seats == {1, 3}
    assert whole_hands > 0


# catches: a search without end for a swap when one rival holds every unseen card.
def test_aimed_swap_gives_up_when_no_card_can_move(monkeypatch):
    deal, trace, play_model = deal_with_one_unexplained_move()
    deal.hands[1] = []
    monkeypatch.setattr(warm_up_module, "cards_to_blame", lambda *unused: [(3, deal.hands[3])])
    assert aimed_swap(deal, trace, TESTED_SEAT, play_model, random.Random(SAMPLE_SEED)).hands == deal.hands


# catches: aimed swaps left on while the chain settles, which would give saved deals the wrong odds; a new
# deal after the warm-up; another slip; more swaps than plain; all of the swaps aimed, or none.
def test_aimed_swaps_stop_before_the_settling_swaps(monkeypatch):
    aimed_starts = []

    def recording_aimed_swap(deal, trace, seat, play_model, rng):
        """The real aimed swap, counted."""
        aimed_starts.append(deal)
        return aimed_swap(deal, trace, seat, play_model, rng)

    monkeypatch.setattr(warm_up_module, "aimed_swap", recording_aimed_swap)
    stretches = record_stretches(monkeypatch, warm_up=AIMED)
    assert len(stretches) == 2
    (first_slip, first_swaps, first_start, first_end), (last_slip, last_swaps, last_start, unused_end) = stretches
    assert first_slip == last_slip == CHAIN_SLIP
    assert first_start is None
    assert last_start is first_end
    assert first_swaps == 0.75 * WARM_UP_SWAPS
    assert last_swaps == 0.25 * WARM_UP_SWAPS
    # A coin flip for each of the 75 swaps: about 37 aimed.
    assert 22 < len(aimed_starts) < 53


# catches: the best deal found and then ignored; aimed swaps missing, or left on while the chain settles; a new
# deal between the stages; or a budget that is not plain's once the scored deals are counted.
def test_best_start_aimed_aims_from_the_best_deal(monkeypatch):
    best_deals = []
    aimed_starts = []

    def recording_best_start(*arguments):
        """The real best start, with a note of the deal it returned."""
        best_deals.append(best_start_warm_up(*arguments))
        return best_deals[-1]

    def recording_aimed_swap(deal, trace, seat, play_model, rng):
        """The real aimed swap, counted."""
        aimed_starts.append(deal)
        return aimed_swap(deal, trace, seat, play_model, rng)

    monkeypatch.setattr(redeal_module, "best_start_warm_up", recording_best_start)
    monkeypatch.setattr(warm_up_module, "aimed_swap", recording_aimed_swap)
    stretches = record_stretches(monkeypatch, warm_up=BEST_START_AIMED)
    assert len(best_deals) == 1
    assert len(stretches) == 2
    (first_slip, first_swaps, first_start, first_end), (last_slip, last_swaps, last_start, unused_end) = stretches
    assert first_slip == last_slip == CHAIN_SLIP
    assert first_start is best_deals[0]
    assert last_start is first_end
    # The first quarter of the budget went to scoring deals.
    assert first_swaps == 0.5 * WARM_UP_SWAPS
    assert last_swaps == 0.25 * WARM_UP_SWAPS
    # A coin flip for each of the 50 swaps: about 25 aimed.
    assert 13 < len(aimed_starts) < 37


# catches: the early stop changing a position that can be read, or running on for one that cannot. The
# reader's own is_readable decides which is which, so the two rules cannot drift apart.
def test_early_stop_drops_only_unreadable_positions():
    state, trace, seat_agents = small_endgame()
    remembering_agents = []
    for agent in seat_agents:
        remembering_agents.append(remember_answers(agent))

    # Chains this short fail often enough to give both kinds of position.
    chains = 8
    readable_count = 0
    stopped_count = 0
    for seed in range(20):
        results = []
        for stop_early in (False, True):
            deals = redeal_position(state, trace, TESTED_SEAT, remembering_agents, chains, deals_per_chain=5,
                                    warm_up_swaps=10, spacing_swaps=2, rng=random.Random(seed), stop_early=stop_early)
            plain_deals = []
            for chain, deal in deals:
                plain_deals.append((chain, deal.hands))
            results.append(plain_deals)
        all_deals, kept_deals = results

        # Equal scores everywhere: the chains agree, so only the number of good chains is judged.
        chain_of_deal = []
        for chain, unused_hands in all_deals:
            chain_of_deal.append(chain)
        same_scores = np.zeros((len(all_deals), 2))
        if is_readable(np.array(chain_of_deal), same_scores, 0, chains):
            readable_count += 1
            assert kept_deals == all_deals
        else:
            stopped_count += 1
            assert kept_deals == []
    print(f"readable {readable_count}, stopped {stopped_count}")
    assert readable_count > 0
    assert stopped_count > 0


# catches: stopping one failure early or late, or calling a chain failed at the wrong number of deals. A
# good chain here gives 4 matching deals of 8 and a failed one 3, the two sides of the reader's limit.
@pytest.mark.parametrize("failed_chains, chains_run, deals_kept", [
    ((0, 3, 7, 15), 16, 12 * 4 + 4 * 3),
    ((0, 3, 7, 9, 12), 13, 0),
])
def test_early_stop_waits_for_the_fifth_failed_chain(monkeypatch, failed_chains, chains_run, deals_kept):
    deals_per_chain = 8
    draws = []

    def same_deal(net, window, state, trace, seat, play_model, chains, steps, rng, start_deal=None):
        """Stands in for the swaps: the deal does not matter here."""
        return True, [state]

    def listed_match(net, window, deal, trace, seat, play_model):
        """Says which draws match: the first 4 of a good chain, the first 3 of a failed one."""
        chain = len(draws) // deals_per_chain
        draw = len(draws) % deals_per_chain
        draws.append(chain)
        if chain in failed_chains:
            matches = 3
        else:
            matches = 4
        if draw < matches:
            return 0.0
        else:
            return IMPOSSIBLE

    monkeypatch.setattr(redeal_module, "mcmc_guessed_deals", same_deal)
    monkeypatch.setattr(redeal_module, "guess_log_likelihood", listed_match)
    state, trace, seat_agents = small_endgame()
    deals = redeal_position(state, trace, TESTED_SEAT, seat_agents, 16, deals_per_chain, WARM_UP_SWAPS,
                            SPACING_SWAPS, random.Random(SAMPLE_SEED), stop_early=True)
    # A chain that starts always finishes.
    assert len(draws) == chains_run * deals_per_chain
    assert len(deals) == deals_kept
